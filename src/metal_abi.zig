//! Pure-std comptime ABI validator and MSL code generator for Zig<->Metal constant buffer structs.
//!
//! Eliminates silent Zig/MSL struct layout drift and implicit-padding traps at build time:
//! - `validateStruct(T)` enforces `extern struct`, `<= 4096` bytes (Metal `setBytes` limit),
//!   zero implicit internal or trailing padding bytes, and Metal-safe field types.
//! - `isAllowedConstantType(T)` gates `metal.Pass.constant`: allows non-structs (scalars, arrays
//!   of allowed elements, enums) or `extern struct`s explicitly tagged `pub const metal_abi: ParamsTag`
//!   that pass `validateStruct(T)`.
//! - `mslStruct(T, name)` comptime-generates the exact Metal C++ `struct <name> { ... };` plus
//!   `static_assert(sizeof(<name>) == ...)`, `static_assert(alignof(<name>) == ...)`, and
//!   per-field `static_assert(__builtin_offsetof(...))` checks verified by Apple's `metal` compiler
//!   when building `.metallib` or runtime shaders.
const std = @import("std");

/// Apple Metal `setBytes` / constant staging buffer limit (4 KiB).
pub const max_constant_bytes: usize = 4096;

/// Declares how a Metal constant parameter struct's MSL counterpart is maintained:
/// - `.generated`: MSL struct + `static_assert`s are spliced from `metal_abi.mslStruct(...)`.
/// - `.hand_verified`: MSL struct lives in an external/vendored header (e.g. MLX `params.h`)
///   whose layout has been verified against Zig `extern struct` offsets and zero implicit padding.
pub const ParamsTag = enum {
    generated,
    hand_verified,
};

fn isDisallowedHostWidthInt(comptime T: type) bool {
    return T == usize or T == isize or T == c_long or T == c_ulong or T == c_longlong or T == c_ulonglong;
}

fn scalarMslType(comptime T: type) ?[]const u8 {
    if (isDisallowedHostWidthInt(T)) return null;
    if (T == u8) return "uchar";
    if (T == i8) return "char";
    if (T == u16) return "ushort";
    if (T == i16) return "short";
    if (T == u32 or (T == c_uint and @bitSizeOf(c_uint) == 32)) return "uint";
    if (T == i32 or (T == c_int and @bitSizeOf(c_int) == 32)) return "int";
    if (T == u64) return "ulong";
    if (T == i64) return "long";
    if (T == f32) return "float";
    if (T == f16) return "half";
    return null;
}

fn shortStructName(comptime T: type) []const u8 {
    if (@hasDecl(T, "metal_abi_name")) return T.metal_abi_name;
    const full = @typeName(T);
    return if (std.mem.lastIndexOfScalar(u8, full, '.')) |dot| full[dot + 1 ..] else full;
}

fn fieldValidationError(comptime FieldT: type, comptime ctx: []const u8) ?[]const u8 {
    if (FieldT == bool) {
        return "metal_abi: " ++ ctx ++ " uses disallowed `bool` (use explicit `u32` or `u8` with explicit padding)";
    }
    if (isDisallowedHostWidthInt(FieldT)) {
        return "metal_abi: " ++ ctx ++ " uses disallowed host-width integer `" ++ @typeName(FieldT) ++ "` (use fixed-width `u32`/`i32`/`u64`/`i64`)";
    }
    if (scalarMslType(FieldT) != null) return null;

    switch (@typeInfo(FieldT)) {
        .@"enum" => |e| {
            if (e.mode != .exhaustive) {
                return "metal_abi: " ++ ctx ++ " uses non-exhaustive enum `" ++ @typeName(FieldT) ++ "`";
            }
            if (e.tag_type != u32 and e.tag_type != i32) {
                return "metal_abi: " ++ ctx ++ " enum `" ++ @typeName(FieldT) ++ "` must have tag type `u32` or `i32`";
            }
            return null;
        },
        .array => |a| {
            if (a.len == 0) {
                return "metal_abi: " ++ ctx ++ " uses zero-length array (invalid in Metal C++)";
            }
            if (a.sentinel_ptr != null) {
                return "metal_abi: " ++ ctx ++ " uses sentinel-terminated array (invalid in Metal ABI struct)";
            }
            return fieldValidationError(a.child, ctx ++ "[]");
        },
        .@"struct" => {
            return structValidationError(FieldT);
        },
        else => {
            return "metal_abi: " ++ ctx ++ " has disallowed Metal field type `" ++ @typeName(FieldT) ++ "`";
        },
    }
}

/// Returns `null` when `T` is a valid zero-padding Metal ABI `extern struct`,
/// or a descriptive compile-error string identifying the exact violation.
pub fn structValidationError(comptime T: type) ?[]const u8 {
    comptime {
        const info = @typeInfo(T);
        if (info != .@"struct") {
            return "metal_abi: `" ++ @typeName(T) ++ "` must be an `extern struct`";
        }
        const s = info.@"struct";
        if (s.layout != .@"extern") {
            return "metal_abi: `" ++ @typeName(T) ++ "` must use `extern struct` layout (not auto or packed)";
        }
        if (s.field_names.len == 0 or @sizeOf(T) == 0) {
            return "metal_abi: `" ++ @typeName(T) ++ "` must have at least one non-zero-sized field";
        }
        if (@sizeOf(T) > max_constant_bytes) {
            return std.fmt.comptimePrint(
                "metal_abi: `{s}` size {d} exceeds Metal {d}-byte constant buffer limit",
                .{ @typeName(T), @sizeOf(T), max_constant_bytes },
            );
        }

        var cursor: usize = 0;
        for (s.field_names, s.field_types, s.field_attrs) |fname, ftype, fattr| {
            if (fieldValidationError(ftype, @typeName(T) ++ "." ++ fname)) |err_msg| {
                return err_msg;
            }
            if (fattr.@"align") |explicit_align| {
                if (explicit_align != @alignOf(ftype)) {
                    return std.fmt.comptimePrint(
                        "metal_abi: `{s}.{s}` uses non-natural alignment {d} (natural is {d}); Metal MSL fields use natural alignment",
                        .{ @typeName(T), fname, explicit_align, @alignOf(ftype) },
                    );
                }
            }
            const off = @offsetOf(T, fname);
            if (off != cursor) {
                return std.fmt.comptimePrint(
                    "metal_abi: `{s}.{s}` has {d} byte(s) of implicit internal padding (expected offset {d}, got {d}); add explicit `_pad` field(s)",
                    .{ @typeName(T), fname, off - cursor, cursor, off },
                );
            }
            cursor = off + @sizeOf(ftype);
        }
        if (cursor != @sizeOf(T)) {
            return std.fmt.comptimePrint(
                "metal_abi: `{s}` has {d} byte(s) of implicit trailing padding (fields end at {d}, @sizeOf is {d}); add explicit `_pad` field(s)",
                .{ @typeName(T), @sizeOf(T) - cursor, cursor, @sizeOf(T) },
            );
        }
        return null;
    }
}

/// Comptime-validates that `T` is a Metal-safe, zero-implicit-padding `extern struct` `<= 4096` bytes.
pub fn validateStruct(comptime T: type) void {
    comptime {
        if (structValidationError(T)) |msg| @compileError(msg);
    }
}

/// Returns `null` when `T` is permitted as a `metal.Pass.constant` argument,
/// or a descriptive compile-error string explaining why it is rejected.
pub fn constantTypeError(comptime T: type) ?[]const u8 {
    comptime {
        if (@sizeOf(T) == 0) {
            return "metal.Pass.constant: zero-sized type `" ++ @typeName(T) ++ "` cannot be bound as constant bytes";
        }
        if (@sizeOf(T) > max_constant_bytes) {
            return std.fmt.comptimePrint(
                "metal.Pass.constant: `{s}` size {d} exceeds Metal {d}-byte constant buffer limit",
                .{ @typeName(T), @sizeOf(T), max_constant_bytes },
            );
        }
        switch (@typeInfo(T)) {
            .@"struct" => {
                if (!@hasDecl(T, "metal_abi") or @TypeOf(T.metal_abi) != ParamsTag) {
                    return "metal.Pass.constant: struct `" ++ @typeName(T) ++ "` must be an `extern struct` declaring `pub const metal_abi: metal_abi.ParamsTag` (`.generated` or `.hand_verified`)";
                }
                return structValidationError(T);
            },
            .int => |it| {
                if (it.bits != 8 and it.bits != 16 and it.bits != 32 and it.bits != 64) {
                    return "metal.Pass.constant: disallowed integer width `" ++ @typeName(T) ++ "` (Metal supports 8/16/32/64-bit integers)";
                }
                return null;
            },
            .float => |fl| {
                if (fl.bits != 16 and fl.bits != 32) {
                    return "metal.Pass.constant: disallowed float width `" ++ @typeName(T) ++ "` (Metal supports only `f16` and `f32`)";
                }
                return null;
            },
            .bool => return null,
            .@"enum" => |e| return constantTypeError(e.tag_type),
            .array => |a| {
                if (a.sentinel_ptr != null) {
                    return "metal.Pass.constant: sentinel-terminated array `" ++ @typeName(T) ++ "` is not allowed";
                }
                return constantTypeError(a.child);
            },
            else => {
                return "metal.Pass.constant: disallowed constant buffer type `" ++ @typeName(T) ++ "` (pointers, slices, optionals, and unions are rejected)";
            },
        }
    }
}

/// Gate checked by `metal.Pass.constant`: allows scalars, enums, arrays of allowed types,
/// or `extern struct`s declaring `pub const metal_abi: ParamsTag` that pass `validateStruct(T)`.
pub fn isAllowedConstantType(comptime T: type) bool {
    return comptime constantTypeError(T) == null;
}

fn mslBaseType(comptime T: type) []const u8 {
    if (scalarMslType(T)) |name| return name;
    return switch (@typeInfo(T)) {
        .@"enum" => |e| if (e.tag_type == u32) "uint" else "int",
        .array => |a| mslBaseType(a.child),
        .@"struct" => shortStructName(T),
        else => unreachable,
    };
}

fn mslArraySuffix(comptime T: type) []const u8 {
    return switch (@typeInfo(T)) {
        .array => |a| std.fmt.comptimePrint("[{d}]", .{a.len}) ++ mslArraySuffix(a.child),
        else => "",
    };
}

/// Comptime-generates the exact Metal C++ struct declaration plus `static_assert(sizeof(...))`,
/// `static_assert(alignof(...))`, and per-field `static_assert(__builtin_offsetof(...))` checks
/// verified by Apple's `metal` compiler.
pub fn mslStruct(comptime T: type, comptime msl_name: []const u8) []const u8 {
    comptime {
        validateStruct(T);
        if (msl_name.len == 0) @compileError("metal_abi.mslStruct: `msl_name` must be non-empty");
        const s = @typeInfo(T).@"struct";
        var out: []const u8 = "struct " ++ msl_name ++ " {\n";
        for (s.field_names, s.field_types) |fname, ftype| {
            out = out ++ "    " ++ mslBaseType(ftype) ++ " " ++ fname ++ mslArraySuffix(ftype) ++ ";\n";
        }
        out = out ++ "};\n";
        out = out ++ std.fmt.comptimePrint(
            "static_assert(sizeof({s}) == {d}, \"{s} size mismatch with Zig\");\n",
            .{ msl_name, @sizeOf(T), msl_name },
        );
        out = out ++ std.fmt.comptimePrint(
            "static_assert(alignof({s}) == {d}, \"{s} alignment mismatch with Zig\");\n",
            .{ msl_name, @alignOf(T), msl_name },
        );
        for (s.field_names) |fname| {
            out = out ++ std.fmt.comptimePrint(
                "static_assert(__builtin_offsetof({s}, {s}) == {d}, \"{s}.{s} offset mismatch with Zig\");\n",
                .{ msl_name, fname, @offsetOf(T, fname), msl_name, fname },
            );
        }
        return out;
    }
}

test "metal_abi: validateStruct and mslStruct cover scalars, enums, arrays, and nested structs" {
    const t = std.testing;
    const ModeU32 = enum(u32) { a = 0, b = 1 };
    const ModeI32 = enum(i32) { neg = -1, zero = 0 };
    const Inner = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        x: u32,
        y: f16,
        z: i16,
    };
    const Outer = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        a: u8,
        b: i8,
        c: u16,
        d: i16,
        _pad0: u16 = 0,
        e: u32,
        f: i32,
        g: u64,
        h: i64,
        scale: f32,
        mode_u: ModeU32,
        mode_i: ModeI32,
        _pad1: u32 = 0,
        mat: [2][3]f32,
        inner: [2]Inner,
    };

    comptime validateStruct(Inner);
    comptime validateStruct(Outer);
    try t.expect(comptime isAllowedConstantType(Inner));
    try t.expect(comptime isAllowedConstantType(Outer));

    const msl_inner = comptime mslStruct(Inner, "Inner");
    try t.expectEqualStrings(
        \\struct Inner {
        \\    uint x;
        \\    half y;
        \\    short z;
        \\};
        \\static_assert(sizeof(Inner) == 8, "Inner size mismatch with Zig");
        \\static_assert(alignof(Inner) == 4, "Inner alignment mismatch with Zig");
        \\static_assert(__builtin_offsetof(Inner, x) == 0, "Inner.x offset mismatch with Zig");
        \\static_assert(__builtin_offsetof(Inner, y) == 4, "Inner.y offset mismatch with Zig");
        \\static_assert(__builtin_offsetof(Inner, z) == 6, "Inner.z offset mismatch with Zig");
        \\
    , msl_inner);

    const msl_outer = comptime mslStruct(Outer, "Outer");
    try t.expect(std.mem.indexOf(u8, msl_outer, "    uchar a;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    char b;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    ushort c;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    short d;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    uint e;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    int f;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    ulong g;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    long h;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    float scale;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    uint mode_u;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    int mode_i;\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    float mat[2][3];\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "    Inner inner[2];\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "static_assert(sizeof(Outer) == 88, \"Outer size mismatch with Zig\");\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "static_assert(alignof(Outer) == 8, \"Outer alignment mismatch with Zig\");\n") != null);
    try t.expect(std.mem.indexOf(u8, msl_outer, "static_assert(__builtin_offsetof(Outer, inner) == 72, \"Outer.inner offset mismatch with Zig\");\n") != null);

    // Custom `metal_abi_name` overrides the nested struct name emitted in parent structs.
    const Renamed = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        pub const metal_abi_name: []const u8 = "custom_leaf";
        v: u32,
    };
    const Holder = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        leaf: Renamed,
    };
    const msl_holder = comptime mslStruct(Holder, "Holder");
    try t.expect(std.mem.indexOf(u8, msl_holder, "    custom_leaf leaf;\n") != null);
}

test "metal_abi: rejects implicit internal/trailing padding, disallowed types, non-extern structs, >4096 B, and untagged structs" {
    const t = std.testing;

    const InternalPad = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        a: u32,
        b: u64,
    };
    const TrailingPad = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        a: u64,
        b: u32,
    };
    const HasBool = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        flag: bool,
        pad0: u8 = 0,
        pad1: u16 = 0,
    };
    const HasUsize = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        n: usize,
    };
    const HasIsize = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        n: isize,
    };
    const HasPtr = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        p: *const u32,
    };
    const HasSlice = struct {
        pub const metal_abi: ParamsTag = .generated;
        s: []const u8,
    };
    const HasOpt = struct {
        pub const metal_abi: ParamsTag = .generated;
        v: ?u32,
    };
    const AutoStruct = struct {
        pub const metal_abi: ParamsTag = .generated;
        a: u32,
        b: u32,
    };
    const PackedStruct = packed struct {
        pub const metal_abi: ParamsTag = .generated;
        a: u32,
        b: u32,
    };
    const HasF64 = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        v: f64,
    };
    const NonExhEnum = enum(u32) { a = 0, _ };
    const HasNonExh = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        e: NonExhEnum,
    };
    const NarrowEnum = enum(u8) { a = 0, b = 1 };
    const HasNarrowEnum = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        e: NarrowEnum,
        p0: u8 = 0,
        p1: u16 = 0,
    };
    const TooLarge = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        words: [1025]u32,
    };
    const EmptyStruct = extern struct {
        pub const metal_abi: ParamsTag = .generated;
    };
    const UntaggedValid = extern struct {
        a: u32,
        b: u32,
    };
    const HandVerified = extern struct {
        pub const metal_abi: ParamsTag = .hand_verified;
        a: c_int,
        b: f32,
    };
    const OverAligned = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        a: u32 align(16),
        p1: u32 = 0,
        p2: u32 = 0,
        p3: u32 = 0,
    };
    const UnderAligned = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        a: u64 align(1),
    };
    const NaturalAligned = extern struct {
        pub const metal_abi: ParamsTag = .generated;
        a: u32 align(4),
        b: u32,
    };
    const WeirdEnum = enum(u3) { a = 0, b = 1 };
    const OkEnum = enum(u32) { a = 0, b = 1 };

    try t.expect(std.mem.indexOf(u8, comptime structValidationError(InternalPad).?, "implicit internal padding") != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(TrailingPad).?, "implicit trailing padding") != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(OverAligned).?, "non-natural alignment") != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(UnderAligned).?, "non-natural alignment") != null);
    try t.expect(comptime structValidationError(NaturalAligned) == null);
    try t.expect(comptime isAllowedConstantType(NaturalAligned));
    try t.expect(!comptime isAllowedConstantType(OverAligned));
    try t.expect(!comptime isAllowedConstantType(UnderAligned));
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(HasBool).?, "bool") != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(HasUsize).?, "usize") != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(HasIsize).?, "isize") != null);
    try t.expect(comptime structValidationError(HasPtr) != null);
    try t.expect(comptime structValidationError(HasSlice) != null);
    try t.expect(comptime structValidationError(HasOpt) != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(AutoStruct).?, "extern struct") != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(PackedStruct).?, "extern struct") != null);
    try t.expect(comptime structValidationError(HasF64) != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(HasNonExh).?, "non-exhaustive") != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(HasNarrowEnum).?, "u32") != null);
    try t.expect(std.mem.indexOf(u8, comptime structValidationError(TooLarge).?, "4096") != null);
    try t.expect(comptime structValidationError(EmptyStruct) != null);

    // Untagged structs pass `structValidationError` if valid, but are rejected by `isAllowedConstantType`.
    try t.expect(comptime structValidationError(UntaggedValid) == null);
    try t.expect(!comptime isAllowedConstantType(UntaggedValid));
    try t.expect(!comptime isAllowedConstantType([2]UntaggedValid));
    try t.expect(!comptime isAllowedConstantType(InternalPad));
    try t.expect(!comptime isAllowedConstantType(TrailingPad));
    try t.expect(!comptime isAllowedConstantType(*const u32));
    try t.expect(!comptime isAllowedConstantType([]const u8));
    try t.expect(!comptime isAllowedConstantType(?u32));
    try t.expect(!comptime isAllowedConstantType(f64));
    try t.expect(!comptime isAllowedConstantType(u128));
    try t.expect(!comptime isAllowedConstantType(i128));
    try t.expect(!comptime isAllowedConstantType(u24));
    try t.expect(!comptime isAllowedConstantType(WeirdEnum));

    // Scalars, enums, fixed scalar arrays, and tagged valid structs are allowed by `Pass.constant`.
    try t.expect(comptime isAllowedConstantType(u32));
    try t.expect(comptime isAllowedConstantType(i32));
    try t.expect(comptime isAllowedConstantType(c_int));
    try t.expect(comptime isAllowedConstantType(u64));
    try t.expect(comptime isAllowedConstantType(usize));
    try t.expect(comptime isAllowedConstantType(f16));
    try t.expect(comptime isAllowedConstantType(f32));
    try t.expect(comptime isAllowedConstantType(bool));
    try t.expect(comptime isAllowedConstantType(OkEnum));
    try t.expect(comptime isAllowedConstantType([2]u32));
    try t.expect(comptime isAllowedConstantType(HandVerified));
    try t.expect(comptime isAllowedConstantType([4]HandVerified));
}
