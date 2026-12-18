const std = @import("std");
fn expectError(expected: anyerror, actual: anytype) !void {
    if (actual) |_| {
        const Payload = @typeInfo(@TypeOf(actual)).error_union.payload;
        std.debug.print("expected error.{s}, found a {s}\n", .{ @errorName(expected), @typeName(Payload) });
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        return error.TestUnexpectedError;
    }
}

pub fn startDecode(
    decoding: *std.ArrayList(std.Thread),
    a: std.mem.Allocator,
    comptime spawn: anytype,
    comptime decode: anytype,
    args: anytype,
) !void {
    // After spawn, recording the handle must be infallible so teardown can join it.
    try decoding.ensureUnusedCapacity(a, 1);
    const thread = try spawn(.{}, decode, args);
    decoding.appendAssumeCapacity(thread);
}

test "convert: tracking OOM prevents decode spawn" {
    const Probe = struct {
        fn spawn(_: std.Thread.SpawnConfig, comptime _: anytype, _: anytype) !std.Thread {
            return error.UnexpectedSpawn;
        }
    };
    var decoding: std.ArrayList(std.Thread) = .empty;
    defer decoding.deinit(std.testing.failing_allocator);
    try expectError(error.OutOfMemory, startDecode(&decoding, std.testing.failing_allocator, Probe.spawn, {}, .{}));
    try std.testing.expectEqual(0, decoding.items.len);
}

test "convert: successful decode is tracked for joining" {
    const Job = struct {
        fn run(done: *bool) void {
            done.* = true;
        }
    };
    var done = false;
    var decoding: std.ArrayList(std.Thread) = .empty;
    defer decoding.deinit(std.testing.allocator);
    try startDecode(&decoding, std.testing.allocator, std.Thread.spawn, Job.run, .{&done});
    for (decoding.items) |thread| thread.join();
    try std.testing.expectEqual(1, decoding.items.len);
    try std.testing.expect(done);
}

test "convert: spawn failure after capacity reservation leaves decoding empty" {
    const FailSpawn = struct {
        fn spawn(_: std.Thread.SpawnConfig, comptime _: anytype, _: anytype) !std.Thread {
            return error.SystemResources;
        }
    };
    var decoding: std.ArrayList(std.Thread) = .empty;
    defer decoding.deinit(std.testing.allocator);
    try expectError(
        error.SystemResources,
        startDecode(&decoding, std.testing.allocator, FailSpawn.spawn, {}, .{}),
    );
    try std.testing.expectEqual(0, decoding.items.len);
}
