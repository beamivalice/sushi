//! Comptime-exhaustive deterministic struct hasher for static-bill plan `EnvelopeKey` digests.
//! Recurses over every field of a struct (ints, floats, bools, enums, arrays, optionals, nested
//! structs, tagged unions) and compile-errors on pointers, slices, or untagged unions so no
//! `EnvelopeKey` field can ever be silently omitted and poison cached plan envelopes.
//! Pure host tier (`std` only); padding bytes are never read.
const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Feeds a length-prefixed domain label and every field of `value` into `digest`
/// (`*Sha256` or any `*T` exposing `pub fn update(*T, []const u8) void` or field `.h` with `update`).
pub fn hashStruct(digest: anytype, value: anytype) void {
    const T = @TypeOf(value);
    if (@typeInfo(T) != .@"struct") {
        @compileError("envelope_hash.hashStruct requires a struct, got " ++ @typeName(T));
    }
    hashValue(digest, value);
}

/// Computes a standalone 32-byte SHA-256 envelope hash for `arch` and every field of `value`.
pub fn envelopeHash(arch: []const u8, value: anytype) [32]u8 {
    var h = Sha256.init(.{});
    feedLenPrefixed(&h, "envelope_hash_v1");
    feedLenPrefixed(&h, arch);
    hashStruct(&h, value);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn feedBytes(digest: anytype, bytes: []const u8) void {
    const Ptr = @TypeOf(digest);
    const P = @typeInfo(Ptr);
    if (P != .pointer or P.pointer.size != .one) {
        @compileError("envelope_hash expects a single-item pointer to a hasher or Digest, got " ++ @typeName(Ptr));
    }
    const H = P.pointer.child;
    if (comptime @hasDecl(H, "update")) {
        digest.update(bytes);
    } else if (comptime @hasField(H, "h")) {
        digest.h.update(bytes);
    } else {
        @compileError("envelope_hash: unsupported digest type " ++ @typeName(H));
    }
}

fn feedLenPrefixed(digest: anytype, bytes: []const u8) void {
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, bytes.len, .little);
    feedBytes(digest, &len_buf);
    feedBytes(digest, bytes);
}

fn hashValue(digest: anytype, value: anytype) void {
    const T = @TypeOf(value);
    switch (@typeInfo(T)) {
        .void => feedBytes(digest, &.{0}),
        .bool => feedBytes(digest, &.{@intFromBool(value)}),
        .int => |info| {
            if (info.bits == 0) {
                feedBytes(digest, &.{0});
                return;
            }
            const nbytes = (info.bits + 7) / 8;
            const RawU = @Int(.unsigned, info.bits);
            const WideU = @Int(.unsigned, nbytes * 8);
            const raw: RawU = @bitCast(value);
            const wide: WideU = raw;
            var buf: [nbytes]u8 = undefined;
            std.mem.writeInt(WideU, &buf, wide, .little);
            feedBytes(digest, &buf);
        },
        .comptime_int => {
            var buf: [16]u8 = undefined;
            std.mem.writeInt(u128, &buf, @bitCast(@as(i128, value)), .little);
            feedBytes(digest, &buf);
        },
        .float => |info| {
            const norm: T = if (value == 0) 0 else value;
            if (std.math.isNan(norm)) {
                feedBytes(digest, &.{0xff});
            } else {
                feedBytes(digest, &.{0x01});
                const U = @Int(.unsigned, info.bits);
                hashValue(digest, @as(U, @bitCast(norm)));
            }
        },
        .@"enum" => hashValue(digest, @backingInt(value)),
        .optional => {
            if (value) |payload| {
                feedBytes(digest, &.{1});
                hashValue(digest, payload);
            } else {
                feedBytes(digest, &.{0});
            }
        },
        .array => |info| {
            if (info.child == u8) {
                feedBytes(digest, &value);
            } else {
                for (value) |elem| hashValue(digest, elem);
            }
        },
        .@"struct" => |info| {
            inline for (info.field_names) |name| {
                feedLenPrefixed(digest, name);
                hashValue(digest, @field(value, name));
            }
        },
        .@"union" => |info| {
            if (info.tag_type == null) {
                @compileError("envelope_hash: untagged union " ++ @typeName(T) ++ " is not supported");
            }
            hashValue(digest, @backingInt(value));
            switch (value) {
                inline else => |payload| hashValue(digest, payload),
            }
        },
        .pointer => @compileError("envelope_hash: pointer/slice type " ++ @typeName(T) ++ " cannot be hashed; pre-hash into a fixed [N]u8 array"),
        else => @compileError("envelope_hash: unsupported type " ++ @typeName(T)),
    }
}

test "envelope_hash: every field mutation changes hash across nested structs, enums, optionals, arrays, bools, ints, floats, and tagged unions" {
    const t = std.testing;
    const Mode = enum(u8) { off, fast, exact };
    const Quant = struct { bits: u8 = 8, group: u32 = 64 };
    const Nested = struct { layers: u32 = 12, quant: ?Quant = null, eps: f32 = 1e-5 };
    const Choice = union(enum) { none: void, count: u16, tag: Mode };
    const Key = struct {
        flag: bool = true,
        u_small: u8 = 3,
        u_wide: u64 = 0x1234_5678_9abc_def0,
        signed: i32 = -7,
        mode: Mode = .fast,
        opt_u32: ?u32 = null,
        opt_nested: ?Quant = .{ .bits = 4, .group = 32 },
        bytes: [4]u8 = .{ 'a', 'b', 'c', 'd' },
        nums: [3]u16 = .{ 10, 20, 30 },
        nested: Nested = .{},
        ratio: f64 = 0.5,
        choice: Choice = .{ .count = 5 },
    };

    const base: Key = .{};
    const h0 = envelopeHash("test-arch", base);
    try t.expectEqualSlices(u8, &h0, &envelopeHash("test-arch", base));
    try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("other-arch", base)));

    {
        var k = base;
        k.flag = false;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.u_small = 4;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.u_wide ^= 1;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.signed = -8;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.mode = .exact;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.opt_u32 = 0; // null vs Some(0) must differ
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
        var k2 = base;
        k2.opt_u32 = 1;
        try t.expect(!std.mem.eql(u8, &envelopeHash("test-arch", k), &envelopeHash("test-arch", k2)));
    }
    {
        var k = base;
        k.opt_nested = null;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
        var k2 = base;
        k2.opt_nested.?.group = 64;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k2)));
    }
    {
        var k = base;
        k.bytes[3] = 'e';
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.nums[1] = 21;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.nested.layers = 13;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.nested.quant = .{ .bits = 8, .group = 64 };
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.nested.eps = 1e-6;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.ratio = 0.25;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
    }
    {
        var k = base;
        k.choice = .none;
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k)));
        var k2 = base;
        k2.choice = .{ .count = 6 };
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k2)));
        var k3 = base;
        k3.choice = .{ .tag = .off };
        try t.expect(!std.mem.eql(u8, &h0, &envelopeHash("test-arch", k3)));
    }
    // Canonical zero: -0.0 and +0.0 hash identically.
    {
        var k_pos = base;
        k_pos.ratio = 0.0;
        var k_neg = base;
        k_neg.ratio = -0.0;
        try t.expectEqualSlices(u8, &envelopeHash("test-arch", k_pos), &envelopeHash("test-arch", k_neg));
    }
}

test "envelope_hash: deterministic across dirty struct padding bytes" {
    const t = std.testing;
    const Padded = struct {
        a: u8,
        b: u64,
        c: bool,
        e: ?u8,
    };
    try t.expect(@sizeOf(Padded) > @sizeOf(u8) + @sizeOf(u64) + @sizeOf(bool) + @sizeOf(?u8));

    var raw1: [@sizeOf(Padded)]u8 align(@alignOf(Padded)) = @splat(0xaa);
    var raw2: [@sizeOf(Padded)]u8 align(@alignOf(Padded)) = @splat(0x55);
    const p1: *Padded = @ptrCast(&raw1);
    const p2: *Padded = @ptrCast(&raw2);

    p1.a = 7;
    p1.b = 0xdead_beef_cafe_babe;
    p1.c = true;
    p1.e = null;

    p2.a = 7;
    p2.b = 0xdead_beef_cafe_babe;
    p2.c = true;
    p2.e = null;

    try t.expect(!std.mem.eql(u8, &raw1, &raw2));
    try t.expectEqualSlices(u8, &envelopeHash("pad", p1.*), &envelopeHash("pad", p2.*));

    // Also verify extern struct with interior padding bytes.
    const ExternPadded = extern struct { a: u8, b: u64, c: u8, d: u32 };
    try t.expect(@sizeOf(ExternPadded) > @sizeOf(u8) + @sizeOf(u64) + @sizeOf(u8) + @sizeOf(u32));
    var eraw1: [@sizeOf(ExternPadded)]u8 align(@alignOf(ExternPadded)) = @splat(0xcc);
    var eraw2: [@sizeOf(ExternPadded)]u8 align(@alignOf(ExternPadded)) = @splat(0x33);
    const ep1: *ExternPadded = @ptrCast(&eraw1);
    const ep2: *ExternPadded = @ptrCast(&eraw2);
    ep1.a = 1;
    ep1.b = 2;
    ep1.c = 3;
    ep1.d = 4;
    ep2.a = 1;
    ep2.b = 2;
    ep2.c = 3;
    ep2.d = 4;
    try t.expect(!std.mem.eql(u8, &eraw1, &eraw2));
    try t.expectEqualSlices(u8, &envelopeHash("epad", ep1.*), &envelopeHash("epad", ep2.*));

    // Also verify hashStruct works on a Digest-shaped wrapper holding `.h: Sha256`.
    const Wrap = struct { h: Sha256 = .init(.{}) };
    var w1: Wrap = .{};
    var w2: Wrap = .{};
    hashStruct(&w1, p1.*);
    hashStruct(&w2, p2.*);
    var d1: [32]u8 = undefined;
    var d2: [32]u8 = undefined;
    w1.h.final(&d1);
    w2.h.final(&d2);
    try t.expectEqualSlices(u8, &d1, &d2);
}
