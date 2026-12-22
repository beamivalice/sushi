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
        if (err_name.tryToErrorSet(E, ename)) |e| return e;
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

/// Fast, non-recursive 32-bit FNV-1a ABI signature fingerprint of `Fn` encoded as 8 lowercase hex
/// characters. Hashes `Args` size/align, parameter count, each parameter's type-kind/size/align,
/// return payload type-kind/size/align, and error-union bit so caller/callee signature drift or
/// copy-paste symbol typos fail immediately at link time.
pub fn abiSigHex(comptime Fn: type) [8]u8 {
    return comptime blk: {
        const fi = @typeInfo(Fn).@"fn";
        const Ret = fi.return_type.?;
        const is_err = @typeInfo(Ret) == .error_union;
        const Payload = switch (@typeInfo(Ret)) {
            .error_union => |e| e.payload,
            else => Ret,
        };
        const Args = std.meta.ArgsTuple(Fn);

        var h: u64 = 0xcbf29ce484222325;
        fnvMixU64(&h, @sizeOf(Args));
        fnvMixU64(&h, @alignOf(Args));
        fnvMixU64(&h, fi.param_types.len);
        for (fi.param_types) |pt_opt| {
            const P = pt_opt.?;
            fnvMixU64(&h, @intFromEnum(@typeInfo(P)));
            fnvMixU64(&h, @sizeOf(P));
            fnvMixU64(&h, @alignOf(P));
        }
        fnvMixU64(&h, @intFromBool(is_err));
        fnvMixU64(&h, @intFromEnum(@typeInfo(Payload)));
        fnvMixU64(&h, @sizeOf(Payload));
        fnvMixU64(&h, @alignOf(Payload));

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
    @setEvalBranchQuota(50_000);
    inline for (comptime std.meta.declarations(fns)) |decl_name| {
        const F = FnOf(fns, decl_name);
        @export(&Export(fns, decl_name).run, .{
            .name = prefix ++ decl_name ++ "_" ++ abiSigHex(F),
            .visibility = .hidden,
        });
    }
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
                if (@TypeOf(args[i]) == std.Io) {
                    args[i] = io_util.local(args[i]);
                }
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
