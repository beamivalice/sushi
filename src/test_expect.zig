//! Test assertions that stay cheap to compile.
const std = @import("std");

fn expectErrorInner(expected: anyerror, actual: anytype, comptime print_on_fail: bool) !void {
    if (actual) |_| {
        if (print_on_fail) {
            const Payload = @typeInfo(@TypeOf(actual)).error_union.payload;
            std.debug.print("expected error.{s}, found a {s}\n", .{ @errorName(expected), @typeName(Payload) });
        }
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        if (print_on_fail) {
            std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        }
        return error.TestUnexpectedError;
    }
}

/// `std.testing.expectError` that names a success payload's type instead of printing it:
/// `{any}` of an engine struct instantiates a printer of tens of KiB per payload type.
pub fn expectError(expected: anyerror, actual: anytype) !void {
    return expectErrorInner(expected, actual, true);
}

test "expectError passes on the expected error" {
    const S = struct {
        fn get(e: ?anyerror) anyerror!u32 {
            return if (e) |err| err else 7;
        }
    };
    try expectError(error.Wanted, S.get(error.Wanted));
}

test "expectError discards large struct payload without formatting it" {
    const Big = struct { bytes: [4096]u8 = @splat(0xab) };
    const S = struct {
        fn get(e: ?anyerror) anyerror!Big {
            return if (e) |err| err else .{};
        }
    };
    try expectError(error.Wanted, S.get(error.Wanted));
    try std.testing.expectEqual(@as(anyerror, error.TestExpectedError), blk: {
        expectErrorInner(error.Wanted, S.get(null), false) catch |err| break :blk err;
        break :blk error.DidNotFail;
    });
    try std.testing.expectEqual(@as(anyerror, error.TestUnexpectedError), blk: {
        expectErrorInner(error.Wanted, S.get(error.Other), false) catch |err| break :blk err;
        break :blk error.DidNotFail;
    });
}
