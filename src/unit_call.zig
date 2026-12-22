//! Generic C-ABI cross-unit call trampoline for `-Dunits` builds.
//!
//! Modeled on `mlx-serve`'s `modules/call.zig` and adapted for Sushi's `err_name.zig`
//! and `io_util.local`:
//! - Calling `call(prefix, fns, name, remote, args)`:
//!   - When `!remote` (`-Dunits=false`, tests, or inside the owning unit): direct call with zero overhead.
//!   - When `remote` (caller in another `.o` unit): invokes `@extern` symbol `prefix ++ name`,
//!     passing args/out by opaque pointer and marshaling any error by name (never raw `u16` `anyerror` ID).
//!   - Preserves concrete error sets (`Error!T`) without loss, and maps `anyerror` via `err_name.toError`.
//! - Calling `exportAll(prefix, fns)` inside the owning `.o` unit's `comptime` block exports every
//!   entry in `fns` under `prefix ++ name`, rebinding any `std.Io` parameter via `io_util.local`.
//!
//! IMPORTANT: Every function listed in `fns` MUST have an explicit return type (`T`, `Error!T`, or
//! `anyerror!T`) — never an inferred error set (`!T`), because inspecting `@TypeOf` of an inferred
//! error set forces Zig Sema to analyze the function body in caller units.

const std = @import("std");
pub const err_name = @import("err_name.zig");
const io_util = @import("io_util.zig");
const expectError = @import("test_expect.zig").expectError;

pub const Entry = *const fn (args: *const anyopaque, out: *anyopaque, err_ptr: *[*]const u8, err_len: *usize) callconv(.c) bool;

pub fn FnOf(comptime fns: type, comptime name: []const u8) type {
    return @TypeOf(@field(fns, name));
}

pub fn RetOf(comptime fns: type, comptime name: []const u8) type {
    return @typeInfo(FnOf(fns, name)).@"fn".return_type.?;
}

pub fn PayloadOf(comptime fns: type, comptime name: []const u8) type {
    return switch (@typeInfo(RetOf(fns, name))) {
        .error_union => |e| e.payload,
        else => RetOf(fns, name),
    };
}

inline fn decodeError(comptime E: type, comptime sym: []const u8, ename: []const u8) E {
    const es = @typeInfo(E).error_set;
    if (comptime es.error_names == null) {
        return err_name.toError(ename);
    } else {
        if (err_name.tryToErrorSet(E, ename)) |e| {
            if (comptime err_name.setHasEngineFailed(E)) {
                if (e == @field(E, "EngineFailed")) err_name.clearLast();
            }
            return e;
        }
        if (comptime err_name.setHasEngineFailed(E)) {
            err_name.setLast(ename);
            return @field(E, "EngineFailed");
        }
        std.debug.panic("unit_call: error '{s}' from {s} not in expected error set", .{ ename, sym });
    }
}

/// Calls `fns.<name>(args...)` directly when `!remote`, or across the C-ABI boundary via
/// `@extern(prefix ++ name)` when `remote`.
pub inline fn call(
    comptime prefix: []const u8,
    comptime fns: type,
    comptime name: []const u8,
    comptime remote: bool,
    args: std.meta.ArgsTuple(FnOf(fns, name)),
) RetOf(fns, name) {
    if (comptime !remote) return @call(.auto, @field(fns, name), args);
    const F = FnOf(fns, name);
    const Ret = RetOf(fns, name);
    const Payload = PayloadOf(fns, name);
    const Args = std.meta.ArgsTuple(F);
    const entry = @extern(Entry, .{ .name = prefix ++ name });

    var dummy_arg: u8 = 0;
    const args_ptr: *const anyopaque = if (comptime @sizeOf(Args) == 0)
        @ptrCast(&dummy_arg)
    else
        @ptrCast(&args);

    var out: Payload = undefined;
    var dummy_out: u8 = 0;
    const out_ptr: *anyopaque = if (comptime @sizeOf(Payload) == 0)
        @ptrCast(&dummy_out)
    else
        @ptrCast(&out);

    var e_ptr: [*]const u8 = "";
    var e_len: usize = 0;
    const ok = entry(args_ptr, out_ptr, &e_ptr, &e_len);

    if (comptime @typeInfo(Ret) == .error_union) {
        if (!ok) {
            return decodeError(@typeInfo(Ret).error_union.error_set, prefix ++ name, e_ptr[0..e_len]);
        }
    }
    return out;
}

/// Invokes a resolved C-ABI trampoline `entry` whose Zig function signature is `Fn`.
pub inline fn callEntry(
    comptime Fn: type,
    entry: Entry,
    comptime sym: []const u8,
    args: std.meta.ArgsTuple(Fn),
) @typeInfo(Fn).@"fn".return_type.? {
    const Ret = @typeInfo(Fn).@"fn".return_type.?;
    const Payload = switch (@typeInfo(Ret)) {
        .error_union => |e| e.payload,
        else => Ret,
    };
    const Args = std.meta.ArgsTuple(Fn);

    var dummy_arg: u8 = 0;
    const args_ptr: *const anyopaque = if (comptime @sizeOf(Args) == 0)
        @ptrCast(&dummy_arg)
    else
        @ptrCast(&args);

    var out: Payload = undefined;
    var dummy_out: u8 = 0;
    const out_ptr: *anyopaque = if (comptime @sizeOf(Payload) == 0)
        @ptrCast(&dummy_out)
    else
        @ptrCast(&out);

    var e_ptr: [*]const u8 = "";
    var e_len: usize = 0;
    const ok = entry(args_ptr, out_ptr, &e_ptr, &e_len);

    if (comptime @typeInfo(Ret) == .error_union) {
        if (!ok) {
            return decodeError(@typeInfo(Ret).error_union.error_set, sym, e_ptr[0..e_len]);
        }
    }
    return out;
}

/// Calls an already-exported C-ABI trampoline `sym` whose Zig function signature is `Fn`
/// without importing the callee module (keeps caller `.o` cache manifests completely isolated
/// from the callee's implementation files).
pub inline fn callTyped(
    comptime sym: []const u8,
    comptime Fn: type,
    args: std.meta.ArgsTuple(Fn),
) @typeInfo(Fn).@"fn".return_type.? {
    const entry = @extern(Entry, .{ .name = sym });
    return callEntry(Fn, entry, sym, args);
}

/// Comptime-checks that every declaration in `sigs` (a struct of `pub const <name> = fn (...) ...;`)
/// matches the exact `@TypeOf` of the corresponding implementation in `impls`.
pub fn verifySigs(comptime sigs: type, comptime impls: type) void {
    @setEvalBranchQuota(20000);
    inline for (comptime std.meta.declarations(sigs)) |decl_name| {
        if (!@hasDecl(impls, decl_name)) {
            @compileError("unit_call.verifySigs: missing impl for " ++ decl_name);
        }
        const Expected = @field(sigs, decl_name);
        const Actual = @TypeOf(@field(impls, decl_name));
        if (Expected != Actual) {
            @compileError("unit_call.verifySigs: signature mismatch for " ++ decl_name ++
                ": expected " ++ @typeName(Expected) ++ ", got " ++ @typeName(Actual));
        }
    }
}

fn fnvMixU64(h: *u64, v: u64) void {
    var x = v;
    for (0..8) |_| {
        h.* ^= @as(u8, @truncate(x));
        h.* *%= 0x100000001b3;
        x >>= 8;
    }
}

fn fnvMixBytes(h: *u64, bytes: []const u8) void {
    for (bytes) |b| {
        h.* ^= b;
        h.* *%= 0x100000001b3;
    }
    h.* ^= 0xff;
    h.* *%= 0x100000001b3;
}

/// Mixes a `@typeName` string after stripping CU-dependent module prefixes (`tensor_host.`, `root.`)
/// and per-CU Sema numeric suffixes (`__opaque_NNN`, `__struct_NNN`, `__union_NNN`, `__enum_NNN`,
/// `__anon_NNN`) so identical types across separate `.o` units hash identically.
fn fnvMixTypeName(h: *u64, name: []const u8) void {
    var i: usize = 0;
    while (i < name.len) {
        const ch = name[i];
        if ((ch == 't' or ch == 'r') and (i == 0 or switch (name[i - 1]) {
            '(', ',', ' ', '*', '?', ']', ':' => true,
            else => false,
        })) {
            if (ch == 't' and std.mem.startsWith(u8, name[i..], "tensor_host.")) {
                i += "tensor_host.".len;
                continue;
            }
            if (ch == 'r' and std.mem.startsWith(u8, name[i..], "root.")) {
                i += "root.".len;
                continue;
            }
        }
        if (ch == '_' and i + 1 < name.len and name[i + 1] == '_') {
            const rest = name[i..];
            const tag_len: usize = if (std.mem.startsWith(u8, rest, "__opaque_"))
                "__opaque_".len
            else if (std.mem.startsWith(u8, rest, "__struct_"))
                "__struct_".len
            else if (std.mem.startsWith(u8, rest, "__union_"))
                "__union_".len
            else if (std.mem.startsWith(u8, rest, "__enum_"))
                "__enum_".len
            else if (std.mem.startsWith(u8, rest, "__anon_"))
                "__anon_".len
            else
                0;
            if (tag_len != 0) {
                for (rest[0..tag_len]) |b| {
                    h.* ^= b;
                    h.* *%= 0x100000001b3;
                }
                i += tag_len;
                while (i < name.len and name[i] >= '0' and name[i] <= '9') : (i += 1) {}
                continue;
            }
        }
        h.* ^= ch;
        h.* *%= 0x100000001b3;
        i += 1;
    }
    h.* ^= 0xff;
    h.* *%= 0x100000001b3;
}

const max_abi_hash_depth: usize = 4;

fn hashAbiType(h: *u64, comptime T: type, comptime depth: usize, comptime follow_ptr_aggregates: bool) void {
    const info = @typeInfo(T);
    fnvMixU64(h, @intFromEnum(info));

    if (comptime T != anyopaque and info != .@"opaque" and info != .@"fn") {
        fnvMixU64(h, @sizeOf(T));
        fnvMixU64(h, @alignOf(T));
    }

    if (depth >= max_abi_hash_depth) {
        fnvMixTypeName(h, @typeName(T));
        return;
    }

    switch (info) {
        .bool, .void, .noreturn, .type, .comptime_int, .comptime_float, .undefined, .null, .enum_literal => {},
        .int => |i| {
            fnvMixU64(h, @intFromEnum(i.signedness));
            fnvMixU64(h, i.bits);
        },
        .float => |f| {
            fnvMixU64(h, f.bits);
        },
        .pointer => |p| {
            fnvMixU64(h, @intFromEnum(p.size));
            fnvMixU64(h, p.attrs.@"align" orelse 0);
            fnvMixU64(h, @intFromBool(p.attrs.@"const"));
            fnvMixU64(h, @intFromBool(p.attrs.@"volatile"));
            fnvMixU64(h, @intFromBool(p.attrs.@"allowzero"));
            fnvMixU64(h, @intFromBool(p.sentinel_ptr != null));
            const child_info = @typeInfo(p.child);
            if (comptime p.child == anyopaque or child_info == .@"opaque") {
                fnvMixTypeName(h, @typeName(p.child));
            } else if (comptime child_info == .@"struct" or child_info == .@"union") {
                if (follow_ptr_aggregates) {
                    hashAbiType(h, p.child, depth + 1, false);
                } else {
                    fnvMixTypeName(h, @typeName(p.child));
                    fnvMixU64(h, @sizeOf(p.child));
                    fnvMixU64(h, @alignOf(p.child));
                }
            } else {
                hashAbiType(h, p.child, depth + 1, follow_ptr_aggregates);
            }
        },
        .array => |a| {
            fnvMixU64(h, a.len);
            fnvMixU64(h, @intFromBool(a.sentinel_ptr != null));
            hashAbiType(h, a.child, depth + 1, follow_ptr_aggregates);
        },
        .vector => |v| {
            fnvMixU64(h, v.len);
            hashAbiType(h, v.child, depth + 1, follow_ptr_aggregates);
        },
        .optional => |o| {
            hashAbiType(h, o.child, depth + 1, follow_ptr_aggregates);
        },
        .@"struct" => |s| {
            fnvMixU64(h, @intFromEnum(s.layout));
            fnvMixU64(h, @intFromBool(s.is_tuple));
            fnvMixU64(h, s.field_names.len);
            inline for (s.field_names, s.field_types, s.field_attrs) |fname, ftype, fattr| {
                fnvMixBytes(h, fname);
                fnvMixU64(h, @intFromBool(fattr.@"comptime"));
                if (!fattr.@"comptime") {
                    if (s.layout != .@"packed") {
                        fnvMixU64(h, @offsetOf(T, fname));
                    } else {
                        fnvMixU64(h, @bitOffsetOf(T, fname));
                    }
                    fnvMixU64(h, fattr.@"align" orelse @alignOf(ftype));
                }
                hashAbiType(h, ftype, depth + 1, follow_ptr_aggregates);
            }
        },
        .@"union" => |u| {
            fnvMixU64(h, @intFromEnum(u.layout));
            fnvMixU64(h, @intFromBool(u.tag_type != null));
            if (u.tag_type) |Tag| hashAbiType(h, Tag, depth + 1, follow_ptr_aggregates);
            fnvMixU64(h, u.field_names.len);
            inline for (u.field_names, u.field_types, u.field_attrs) |fname, ftype, fattr| {
                fnvMixBytes(h, fname);
                fnvMixU64(h, fattr.@"align" orelse @alignOf(ftype));
                hashAbiType(h, ftype, depth + 1, follow_ptr_aggregates);
            }
        },
        .@"enum" => |e| {
            hashAbiType(h, e.tag_type, depth + 1, follow_ptr_aggregates);
            fnvMixU64(h, @intFromEnum(e.mode));
            fnvMixU64(h, e.field_names.len);
            inline for (e.field_names, e.field_values) |fname, fval| {
                fnvMixBytes(h, fname);
                fnvMixU64(h, @truncate(@as(u128, @bitCast(@as(i128, fval)))));
            }
        },
        .error_union => |eu| {
            hashAbiType(h, eu.payload, depth + 1, follow_ptr_aggregates);
            hashAbiType(h, eu.error_set, depth + 1, follow_ptr_aggregates);
        },
        .error_set => |es| {
            if (es.error_names) |list| {
                // Order-independent accumulation: Zig's `error_names` order depends on per-CU global error IDs.
                var sum_h: u64 = 0;
                var xor_h: u64 = 0;
                for (list) |ename| {
                    var eh: u64 = 0xcbf29ce484222325;
                    fnvMixBytes(&eh, ename);
                    sum_h +%= eh;
                    xor_h ^= eh;
                }
                fnvMixU64(h, 1);
                fnvMixU64(h, list.len);
                fnvMixU64(h, sum_h);
                fnvMixU64(h, xor_h);
            } else {
                fnvMixU64(h, 0);
            }
        },
        .@"fn" => |f| {
            fnvMixU64(h, @intFromEnum(std.meta.activeTag(f.attrs.@"callconv")));
            fnvMixU64(h, @intFromBool(f.attrs.varargs));
            fnvMixU64(h, f.param_types.len);
            inline for (f.param_types) |pt_opt| {
                if (pt_opt) |pt| hashAbiType(h, pt, depth + 1, false);
            }
            if (f.return_type) |rt| hashAbiType(h, rt, depth + 1, false);
        },
        .@"opaque", .frame, .@"anyframe", .spirv => {
            fnvMixTypeName(h, @typeName(T));
        },
    }
}

/// Structural 32-bit FNV-1a ABI signature fingerprint of `Fn` encoded as 8 lowercase hex characters.
/// Recursively hashes `Args` size/align, calling convention, parameter/return structural layouts
/// (signedness, pointer constness/size/align/sentinel/pointee, optionals, struct fields/offsets,
/// enum tags/variants, unions, arrays, vectors, and CU-invariant order-independent error sets)
/// so caller/callee ABI drift fails immediately at link time.
pub fn abiSigHex(comptime Fn: type) [8]u8 {
    return comptime blk: {
        @setEvalBranchQuota(500_000);
        const fi = @typeInfo(Fn).@"fn";
        const Ret = fi.return_type.?;
        const Args = std.meta.ArgsTuple(Fn);

        var h: u64 = 0xcbf29ce484222325;
        fnvMixU64(&h, @sizeOf(Args));
        fnvMixU64(&h, @alignOf(Args));
        fnvMixU64(&h, @intFromEnum(std.meta.activeTag(fi.attrs.@"callconv")));
        fnvMixU64(&h, @intFromBool(fi.attrs.varargs));
        fnvMixU64(&h, fi.param_types.len);
        for (fi.param_types) |pt_opt| {
            hashAbiType(&h, pt_opt.?, 0, true);
        }
        hashAbiType(&h, Ret, 0, true);

        const folded: u32 = @truncate(h ^ (h >> 32));
        const alphabet = "0123456789abcdef";
        var out: [8]u8 = undefined;
        for (0..8) |i| {
            const shift: u5 = @intCast((7 - i) * 4);
            out[i] = alphabet[@as(usize, @intCast((folded >> shift) & 0xf))];
        }
        break :blk out;
    };
}

/// Exports every declaration in `fns` under `prefix ++ name`. Call from the owning unit's
/// `comptime` block.
pub fn exportAll(comptime prefix: []const u8, comptime fns: type) void {
    @setEvalBranchQuota(20000);
    inline for (comptime std.meta.declarations(fns)) |decl_name| {
        @export(&Export(fns, decl_name).run, .{ .name = prefix ++ decl_name, .visibility = .hidden });
    }
}

/// Exports every declaration in `fns` under `prefix ++ name ++ "_" ++ abiSigHex(@TypeOf(fn))`.
/// Pairs with `callTyped(prefix ++ name ++ "_" ++ abiSigHex(Fn), Fn, args)` for link-time ABI
/// signature enforcement.
pub fn exportAllHashed(comptime prefix: []const u8, comptime fns: type) void {
    @setEvalBranchQuota(2_000_000);
    inline for (comptime std.meta.declarations(fns)) |decl_name| {
        const F = FnOf(fns, decl_name);
        @export(&Export(fns, decl_name).run, .{
            .name = prefix ++ decl_name ++ "_" ++ abiSigHex(F),
            .visibility = .hidden,
        });
    }
}

inline fn rebindIoArgIf(comptime enabled: bool, arg: anytype) @TypeOf(arg) {
    const T = @TypeOf(arg);
    if (comptime T == std.Io) return io_util.localIf(enabled, arg);
    if (comptime T == ?std.Io) return if (arg) |io| io_util.localIf(enabled, io) else null;
    if (comptime @typeInfo(T) == .@"struct") {
        const s = @typeInfo(T).@"struct";
        const has_io = comptime blk: {
            for (s.field_types) |ft| {
                if (ft == std.Io or ft == ?std.Io) break :blk true;
            }
            break :blk false;
        };
        if (comptime has_io) {
            var copy = arg;
            inline for (s.field_names, s.field_types) |fname, ftype| {
                if (comptime ftype == std.Io) {
                    @field(copy, fname) = io_util.localIf(enabled, @field(copy, fname));
                } else if (comptime ftype == ?std.Io) {
                    @field(copy, fname) = if (@field(copy, fname)) |io| io_util.localIf(enabled, io) else null;
                }
            }
            return copy;
        }
    }
    return arg;
}

fn Export(comptime fns: type, comptime name: []const u8) type {
    const F = FnOf(fns, name);
    const Ret = RetOf(fns, name);
    const Payload = PayloadOf(fns, name);
    const Args = std.meta.ArgsTuple(F);

    return struct {
        fn run(a: *const anyopaque, o: *anyopaque, err_ptr: *[*]const u8, err_len: *usize) callconv(.c) bool {
            var args: Args = if (comptime @sizeOf(Args) == 0)
                undefined
            else
                @as(*const Args, @ptrCast(@alignCast(a))).*;

            inline for (0..args.len) |i| {
                args[i] = rebindIoArgIf(comptime io_util.unitsEnabled(), args[i]);
            }

            if (comptime @typeInfo(Ret) == .error_union) {
                const res = @call(.auto, @field(fns, name), args) catch |e| {
                    const ename = err_name.format(e);
                    err_ptr.* = ename.ptr;
                    err_len.* = ename.len;
                    return false;
                };
                if (comptime @sizeOf(Payload) != 0) {
                    const out: *Payload = @ptrCast(@alignCast(o));
                    out.* = res;
                }
            } else {
                const res = @call(.auto, @field(fns, name), args);
                if (comptime @sizeOf(Payload) != 0) {
                    const out: *Payload = @ptrCast(@alignCast(o));
                    out.* = res;
                }
            }
            return true;
        }
    };
}

test "unit_call: call and callTyped return EngineFailed with preserved last_tls for unmapped errors when E includes EngineFailed" {
    const Callee = struct {
        pub fn runKnown() err_name.Known!void {
            return err_name.toError("DeepUnmappedArchError");
        }

        pub fn runLocal() (error{ AlphaFailure, EngineFailed })!void {
            return err_name.toErrorSet(error{AlphaFailure}, "LocalUnmappedUnitError");
        }
    };
    const Exporter = struct {
        comptime {
            exportAll("test_unit_call_repro_", Callee);
        }
    };
    _ = Exporter;

    err_name.clearLast();
    try expectError(error.EngineFailed, callTyped("test_unit_call_repro_runKnown", fn () err_name.Known!void, .{}));
    try std.testing.expectEqualStrings("DeepUnmappedArchError", err_name.last());

    err_name.clearLast();
    try expectError(error.EngineFailed, call("test_unit_call_repro_", Callee, "runLocal", true, .{}));
    try std.testing.expectEqualStrings("LocalUnmappedUnitError", err_name.last());
}

test "unit_call: abiSigHex discriminates signedness, pointers, constness, alignment, optionals, structs, enums, unions, and error sets" {
    const S1 = struct { a: u32, b: u64 };
    const S2 = struct { b: u64, a: u32 };
    const S3 = struct { a: f32, b: u64 };
    const E1 = extern struct { a: u8, b: u32 };
    const E2 = extern struct { a: u32, b: u8 };
    const En1 = enum(u8) { a = 0, b = 1 };
    const En2 = enum(u8) { b = 0, a = 1 };
    const EnS = enum(i32) { a = 0 };
    const EnU = enum(u32) { a = 0 };
    const U1 = union(enum) { a: u32, b: f32 };
    const U2 = union(enum) { b: f32, a: u32 };
    const SelfRef = struct { next: ?*@This() = null, val: u64 = 0 };

    // Determinism & self-referential pointer stability
    try std.testing.expectEqualStrings(&abiSigHex(fn (*SelfRef) void), &abiSigHex(fn (*SelfRef) void));
    // Order-independent error set hashing (CU-invariant)
    try std.testing.expectEqualStrings(&abiSigHex(fn () (error{ Alpha, Beta })!void), &abiSigHex(fn () (error{ Beta, Alpha })!void));

    // Signedness
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (u32) void), &abiSigHex(fn (i32) void)));
    // Pointer constness, size, alignment, sentinel, and pointee type
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (*u32) void), &abiSigHex(fn (*const u32) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (*u32) void), &abiSigHex(fn (*u64) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (*u8) void), &abiSigHex(fn ([*]u8) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (*u32) void), &abiSigHex(fn (*align(1) u32) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn ([*]const u8) void), &abiSigHex(fn ([*:0]const u8) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn ([]const u8) void), &abiSigHex(fn ([]const f32) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn ([]u8) void), &abiSigHex(fn ([]const u8) void)));
    // Optional pointers and optional primitives
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (?*u32) void), &abiSigHex(fn (?*const u32) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (?*u32) void), &abiSigHex(fn (?*u64) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (?u32) void), &abiSigHex(fn (?i32) void)));
    // Struct field order, padding, and field types
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (S1) void), &abiSigHex(fn (S2) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (S1) void), &abiSigHex(fn (S3) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (E1) void), &abiSigHex(fn (E2) void)));
    // Enum backing type & variant values
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (En1) void), &abiSigHex(fn (En2) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (EnS) void), &abiSigHex(fn (EnU) void)));
    // Tagged unions
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (U1) void), &abiSigHex(fn (U2) void)));
    // Arrays and vectors
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn ([4]u32) void), &abiSigHex(fn ([4]f32) void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn (@Vector(4, u32)) void), &abiSigHex(fn (@Vector(4, f32)) void)));
    // Error sets
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn () error{Alpha}!void), &abiSigHex(fn () error{Beta}!void)));
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn () error{Alpha}!void), &abiSigHex(fn () anyerror!void)));
    // Return pointer constness
    try std.testing.expect(!std.mem.eql(u8, &abiSigHex(fn () *u32), &abiSigHex(fn () *const u32)));
}

test "unit_call: decodeError clears stale last_tls when literal EngineFailed is returned" {
    err_name.clearLast();
    try std.testing.expectEqual(error.EngineFailed, err_name.toError("StalePreviousUnmappedErr"));
    try std.testing.expectEqualStrings("StalePreviousUnmappedErr", err_name.last());

    const LocalWithEf = error{ AlphaFailure, EngineFailed };
    const decoded = decodeError(LocalWithEf, "test_sym", "EngineFailed");
    try std.testing.expectEqual(error.EngineFailed, decoded);
    try std.testing.expectEqualStrings("", err_name.last());
    try std.testing.expectEqualStrings("EngineFailed", err_name.format(decoded));
}

test "unit_call: rebindIoArgIf rebinds direct std.Io, optional std.Io, and structs carrying std.Io fields" {
    const io = std.testing.io;
    var foreign_vt: std.Io.VTable = io.vtable.*;
    const foreign_io: std.Io = .{ .userdata = io.userdata, .vtable = &foreign_vt };

    const WithIo = struct { io: std.Io, opt_io: ?std.Io, tag: u32 };
    const rebound_direct = rebindIoArgIf(true, foreign_io);
    try std.testing.expectEqual(io.vtable, rebound_direct.vtable);

    const opt_in: ?std.Io = foreign_io;
    const rebound_opt = rebindIoArgIf(true, opt_in);
    try std.testing.expectEqual(io.vtable, rebound_opt.?.vtable);
    try std.testing.expectEqual(@as(?std.Io, null), rebindIoArgIf(true, @as(?std.Io, null)));

    const s_in: WithIo = .{ .io = foreign_io, .opt_io = foreign_io, .tag = 9 };
    const s_out = rebindIoArgIf(true, s_in);
    try std.testing.expectEqual(io.vtable, s_out.io.vtable);
    try std.testing.expectEqual(io.vtable, s_out.opt_io.?.vtable);
    try std.testing.expectEqual(@as(u32, 9), s_out.tag);
}
