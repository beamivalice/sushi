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
    if (comptime validateType(T)) |err| @compileError(err);
    feedLenPrefixed(digest, "envelope_hash_struct_v1");
    hashValue(digest, value);
}

/// Validates at comptime that every type reachable from `T` is hashable (no pointers, slices,
/// untagged unions, vectors, or other unsupported types, even inside zero-length arrays or
/// inactive optionals/union arms). Returns `null` when supported, or the compile-error message.
pub fn validateType(comptime T: type) ?[]const u8 {
    return switch (@typeInfo(T)) {
        .void, .bool, .int, .comptime_int, .float, .@"enum" => null,
        .optional => |info| validateType(info.child),
        .array => |info| validateType(info.child),
        .@"struct" => |info| {
            inline for (info.field_types) |F| {
                if (validateType(F)) |err| return err;
            }
            return null;
        },
        .@"union" => |info| {
            if (info.tag_type == null) {
                return "envelope_hash: untagged union " ++ @typeName(T) ++ " is not supported";
            }
            inline for (info.field_types) |F| {
                if (validateType(F)) |err| return err;
            }
            return null;
        },
        .pointer => "envelope_hash: pointer/slice type " ++ @typeName(T) ++ " cannot be hashed; pre-hash into a fixed [N]u8 array",
        else => "envelope_hash: unsupported type " ++ @typeName(T),
    };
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

noinline fn updateSha256(h: *Sha256, bytes: []const u8) void {
    h.update(bytes);
}

noinline fn feedLenPrefixedSha256(h: *Sha256, bytes: []const u8) void {
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, bytes.len, .little);
    h.update(&len_buf);
    h.update(bytes);
}

fn feedBytes(digest: anytype, bytes: []const u8) void {
    const Ptr = @TypeOf(digest);
    const P = @typeInfo(Ptr);
    if (P != .pointer or P.pointer.size != .one) {
        @compileError("envelope_hash expects a single-item pointer to a hasher or Digest, got " ++ @typeName(Ptr));
    }
    const H = P.pointer.child;
    if (comptime H == Sha256) {
        updateSha256(digest, bytes);
    } else if (comptime @hasDecl(H, "update")) {
        digest.update(bytes);
    } else if (comptime @hasField(H, "h")) {
        if (comptime @TypeOf(digest.h) == Sha256) {
            updateSha256(&digest.h, bytes);
        } else {
            digest.h.update(bytes);
        }
    } else {
        @compileError("envelope_hash: unsupported digest type " ++ @typeName(H));
    }
}

fn feedLenPrefixed(digest: anytype, bytes: []const u8) void {
    const H = @typeInfo(@TypeOf(digest)).pointer.child;
    if (comptime H == Sha256) {
        feedLenPrefixedSha256(digest, bytes);
        return;
    }
    if (comptime @hasField(H, "h") and !@hasDecl(H, "update")) {
        if (comptime @TypeOf(digest.h) == Sha256) {
            feedLenPrefixedSha256(&digest.h, bytes);
            return;
        }
    }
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
            if (std.math.isNan(value)) {
                feedBytes(digest, &.{0xff});
            } else {
                const norm: T = if (value == 0) 0 else value;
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

test "envelope_hash: non-byte ints, packed structs, NaN canonicalization, union padding, optionals, and comptime rejection" {
    const t = std.testing;

    // 1. Sub-byte packed struct with dirty unused upper bit in raw storage.
    const Packed7 = packed struct { a: u3, b: i4 };
    try t.expectEqual(@as(usize, 1), @sizeOf(Packed7));
    var pb1: u8 = 0x00;
    var pb2: u8 = 0x80; // dirty bit 7 (unused by 3+4=7 bits)
    const pk1: *Packed7 = @ptrCast(&pb1);
    const pk2: *Packed7 = @ptrCast(&pb2);
    pk1.a = 5;
    pk1.b = -3;
    pk2.a = 5;
    pk2.b = -3;
    try t.expect(pb1 != pb2);
    try t.expectEqualSlices(u8, &envelopeHash("pk", pk1.*), &envelopeHash("pk", pk2.*));
    pk2.b = -2;
    try t.expect(!std.mem.eql(u8, &envelopeHash("pk", pk1.*), &envelopeHash("pk", pk2.*)));

    // 2. Non-byte-sized signed/unsigned ints, u0, signed enum, u0 enum, single-variant union, and same-payload union tags.
    const OnlyEnum = enum { only };
    const SignedEnum = enum(i8) { neg = -5, zero = 0, pos = 5 };
    const SingleUnion = union(enum) { only: u16 };
    const SamePayload = union(enum) { first: u16, second: u16 };
    const Odd = struct {
        z: u0 = 0,
        b1: u1 = 1,
        s1: i1 = -1,
        u24v: u24 = 0x12_3456,
        i24v: i24 = -12345,
        u128v: u128 = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210,
        i128v: i128 = -1,
        only_e: OnlyEnum = .only,
        signed_e: SignedEnum = .neg,
        single_u: SingleUnion = .{ .only = 42 },
        same_u: SamePayload = .{ .first = 7 },
        opt_void: ?void = null,
        opt_arr: [2]?u8 = .{ null, 0 },
        half: f16 = 0.0,
        single: f32 = 0.0,
        double: f64 = 0.0,
    };
    const odd0: Odd = .{};
    const oh0 = envelopeHash("odd", odd0);
    {
        var x = odd0;
        x.s1 = 0;
        try t.expect(!std.mem.eql(u8, &oh0, &envelopeHash("odd", x)));
    }
    {
        var x = odd0;
        x.i24v = 12345;
        try t.expect(!std.mem.eql(u8, &oh0, &envelopeHash("odd", x)));
    }
    {
        var x = odd0;
        x.signed_e = .zero;
        try t.expect(!std.mem.eql(u8, &oh0, &envelopeHash("odd", x)));
    }
    {
        var x = odd0;
        x.same_u = .{ .second = 7 }; // same payload, distinct tag
        try t.expect(!std.mem.eql(u8, &oh0, &envelopeHash("odd", x)));
    }
    {
        var x = odd0;
        x.opt_void = {};
        try t.expect(!std.mem.eql(u8, &oh0, &envelopeHash("odd", x)));
    }
    {
        // [null, 0] vs [0, null] vs [null, null] vs [0, 0] must all differ.
        var a = odd0;
        a.opt_arr = .{ 0, null };
        var b = odd0;
        b.opt_arr = .{ null, null };
        var c = odd0;
        c.opt_arr = .{ 0, 0 };
        const ha = envelopeHash("odd", a);
        const hb = envelopeHash("odd", b);
        const hc = envelopeHash("odd", c);
        try t.expect(!std.mem.eql(u8, &oh0, &ha));
        try t.expect(!std.mem.eql(u8, &oh0, &hb));
        try t.expect(!std.mem.eql(u8, &oh0, &hc));
        try t.expect(!std.mem.eql(u8, &ha, &hb));
        try t.expect(!std.mem.eql(u8, &ha, &hc));
        try t.expect(!std.mem.eql(u8, &hb, &hc));
    }

    // 3. Float canonicalization across f16/f32/f64: -0.0 == +0.0, all NaNs equal, distinct from +-inf and 0.0.
    {
        var neg0 = odd0;
        neg0.half = -0.0;
        neg0.single = -0.0;
        neg0.double = -0.0;
        try t.expectEqualSlices(u8, &oh0, &envelopeHash("odd", neg0));

        var qnan1 = odd0;
        qnan1.single = std.math.nan(f32);
        var qnan2 = odd0;
        qnan2.single = -std.math.nan(f32);
        var snan = odd0;
        snan.single = @bitCast(@as(u32, 0x7f80_0001));
        var payload_nan = odd0;
        payload_nan.single = @bitCast(@as(u32, 0x7fc0_1234));
        const h_nan = envelopeHash("odd", qnan1);
        try t.expectEqualSlices(u8, &h_nan, &envelopeHash("odd", qnan2));
        try t.expectEqualSlices(u8, &h_nan, &envelopeHash("odd", snan));
        try t.expectEqualSlices(u8, &h_nan, &envelopeHash("odd", payload_nan));

        var hnan1 = odd0;
        hnan1.half = std.math.nan(f16);
        var hnan2 = odd0;
        hnan2.half = @bitCast(@as(u16, 0x7c01));
        try t.expectEqualSlices(u8, &envelopeHash("odd", hnan1), &envelopeHash("odd", hnan2));

        var dnan1 = odd0;
        dnan1.double = std.math.nan(f64);
        var dnan2 = odd0;
        dnan2.double = @bitCast(@as(u64, 0x7ff0_0000_0000_0001));
        try t.expectEqualSlices(u8, &envelopeHash("odd", dnan1), &envelopeHash("odd", dnan2));

        var pinf = odd0;
        pinf.single = std.math.inf(f32);
        var ninf = odd0;
        ninf.single = -std.math.inf(f32);
        try t.expect(!std.mem.eql(u8, &h_nan, &oh0));
        try t.expect(!std.mem.eql(u8, &h_nan, &envelopeHash("odd", pinf)));
        try t.expect(!std.mem.eql(u8, &h_nan, &envelopeHash("odd", ninf)));
        try t.expect(!std.mem.eql(u8, &envelopeHash("odd", pinf), &envelopeHash("odd", ninf)));
    }

    // 3b. Non-exhaustive enum, nested packed struct, empty struct, and zero-length value arrays.
    {
        const OpenEnum = enum(u8) { known = 1, _ };
        const NestedPacked = packed struct { inner: Packed7, hi: u1 };
        const Extra = struct {
            open: OpenEnum = .known,
            np: NestedPacked = .{ .inner = .{ .a = 2, .b = -1 }, .hi = 1 },
            empty: struct {} = .{},
            zbytes: [0]u8 = .{},
            zints: [0]u32 = .{},
        };
        const ex0: Extra = .{};
        const he0 = envelopeHash("extra", ex0);
        var ex1 = ex0;
        ex1.open = @fromBackingInt(@intCast(42));
        try t.expect(!std.mem.eql(u8, &he0, &envelopeHash("extra", ex1)));
        var ex2 = ex0;
        ex2.np.hi = 0;
        try t.expect(!std.mem.eql(u8, &he0, &envelopeHash("extra", ex2)));
    }

    // 4. Tagged union dirty inactive payload bytes must not leak into hash.
    const DirtyUnion = union(enum) { small: u8, big: u64 };
    const UnionWrap = struct { u: DirtyUnion };
    var uraw1: [@sizeOf(UnionWrap)]u8 align(@alignOf(UnionWrap)) = @splat(0xaa);
    var uraw2: [@sizeOf(UnionWrap)]u8 align(@alignOf(UnionWrap)) = @splat(0x55);
    const uw1: *UnionWrap = @ptrCast(&uraw1);
    const uw2: *UnionWrap = @ptrCast(&uraw2);
    uw1.u = .{ .small = 9 };
    uw2.u = .{ .small = 9 };
    try t.expect(!std.mem.eql(u8, &uraw1, &uraw2));
    try t.expectEqualSlices(u8, &envelopeHash("du", uw1.*), &envelopeHash("du", uw2.*));

    // 5. Comptime type validator rejects pointers, slices, zero-len pointer arrays, untagged unions, vectors, and error unions.
    try t.expect(comptime validateType(Odd) == null);
    try t.expect(comptime validateType(Packed7) == null);
    try t.expect(comptime validateType(*const u8) != null);
    try t.expect(comptime validateType([]const u8) != null);
    try t.expect(comptime validateType([*:0]const u8) != null);
    try t.expect(comptime validateType(?*const u8) != null);
    try t.expect(comptime validateType([0]*u8) != null);
    try t.expect(comptime validateType([2][]const u8) != null);
    try t.expect(comptime validateType(struct { ok: u32, bad: *const u8 }) != null);
    try t.expect(comptime validateType(union(enum) { ok: u32, bad: []const u8 }) != null);
    try t.expect(comptime validateType(union { a: u32, b: f32 }) != null);
    try t.expect(comptime validateType(extern union { a: u32, b: u32 }) != null);
    try t.expect(comptime validateType(@Vector(4, f32)) != null);
    try t.expect(comptime validateType(anyerror!u32) != null);
}
