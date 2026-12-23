//! Fixed-capacity inline opaque storage for type-erased per-architecture value structs.
//!
//! Allows shared containers (`ModelConfig`, `Trunk`, `ForwardCtx`, `memory_bill.Options`)
//! to hold architecture-owned value state without statically importing any `src/<arch>/`
//! folder, preserving value-copy semantics and zero heap allocation (including in tests
//! that stack-allocate `Trunk` / `ForwardCtx` / `ModelConfig` without calling `init`).
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");

pub const typeIdentityHash = shared_cell.typeIdentityHash;

/// Fixed-capacity aligned value slot storing an optional type-erased `T` in place.
/// `type_hash` records `shared_cell.typeIdentityHash(T)` when populated so debug/safe builds
/// assert exact type identity on every typed read without recursive layout hashing.
pub fn OpaqueBox(comptime max_bytes: usize, comptime alignment: usize) type {
    return struct {
        const Self = @This();
        pub const capacity: usize = max_bytes;
        pub const align_bytes: usize = alignment;

        bytes: [max_bytes]u8 align(alignment) = @splat(0),
        present: bool = false,
        type_hash: u64 = 0,

        fn assertFits(comptime T: type) void {
            comptime {
                if (@sizeOf(T) > max_bytes) {
                    @compileError(std.fmt.comptimePrint(
                        "OpaqueBox({d}, {d}) too small for {s} ({d} bytes)",
                        .{ max_bytes, alignment, @typeName(T), @sizeOf(T) },
                    ));
                }
                if (@alignOf(T) > alignment) {
                    @compileError(std.fmt.comptimePrint(
                        "OpaqueBox({d}, {d}) under-aligned for {s} (align {d})",
                        .{ max_bytes, alignment, @typeName(T), @alignOf(T) },
                    ));
                }
            }
        }

        pub fn init(val: anytype) Self {
            var out: Self = .{};
            out.set(val);
            return out;
        }

        pub fn isSet(self: *const Self) bool {
            return self.present;
        }

        pub fn isType(self: *const Self, comptime T: type) bool {
            comptime assertFits(T);
            return self.present and self.type_hash == comptime shared_cell.typeIdentityHash(T);
        }

        /// Returns a const pointer to the stored `T`, or null when empty or holding another type.
        pub fn get(self: *const Self, comptime T: type) ?*const T {
            comptime assertFits(T);
            const expected = comptime shared_cell.typeIdentityHash(T);
            if (!self.present or self.type_hash != expected) return null;
            return @ptrCast(@alignCast(&self.bytes));
        }

        /// Returns a mutable pointer to the stored `T`, or null when empty or holding another type.
        pub fn getMut(self: *Self, comptime T: type) ?*T {
            comptime assertFits(T);
            const expected = comptime shared_cell.typeIdentityHash(T);
            if (!self.present or self.type_hash != expected) return null;
            return @ptrCast(@alignCast(&self.bytes));
        }

        /// Returns a mutable pointer to `T`, default-initializing `T{}` in place when empty.
        /// Fails closed in all build modes (including `ReleaseFast`) if the box holds another type.
        pub fn ensure(self: *Self, comptime T: type) *T {
            comptime assertFits(T);
            const expected = comptime shared_cell.typeIdentityHash(T);
            if (!self.present) {
                self.set(T{});
            } else if (self.type_hash != expected) {
                @panic("OpaqueBox.ensure: type mismatch");
            }
            return @ptrCast(@alignCast(&self.bytes));
        }

        /// Stores `val` by value inside the box.
        pub fn set(self: *Self, val: anytype) void {
            const T = @TypeOf(val);
            comptime assertFits(T);
            const dst: *T = @ptrCast(@alignCast(&self.bytes));
            dst.* = val;
            self.present = true;
            self.type_hash = comptime shared_cell.typeIdentityHash(T);
        }

        /// Clears the stored value (marks empty).
        pub fn clear(self: *Self) void {
            self.present = false;
            self.type_hash = 0;
        }

        /// Raw pointer to the backing bytes for type-erased vtable thunks.
        pub fn rawPtr(self: *Self) *anyopaque {
            return @ptrCast(&self.bytes);
        }

        /// Raw const pointer to the backing bytes for type-erased vtable thunks.
        pub fn rawConstPtr(self: *const Self) *const anyopaque {
            return @ptrCast(&self.bytes);
        }
    };
}

test "OpaqueBox: set, get, getMut, ensure, clear, and type mismatch safety" {
    const testing = std.testing;
    const A = struct { x: u32 = 7, y: u64 = 99 };
    const B = struct { z: i64 = -5 };

    var box: OpaqueBox(64, 16) = .{};
    try testing.expect(!box.isSet());
    try testing.expect(box.get(A) == null);

    const a_mut = box.ensure(A);
    try testing.expectEqual(@as(u32, 7), a_mut.x);
    try testing.expectEqual(@as(u64, 99), a_mut.y);
    a_mut.x = 42;
    try testing.expectEqual(@as(u32, 42), box.get(A).?.x);
    try testing.expect(box.get(B) == null);

    const copy = box;
    try testing.expectEqual(@as(u32, 42), copy.get(A).?.x);

    box.clear();
    try testing.expect(!box.isSet());
    try testing.expect(box.get(A) == null);

    box.set(B{ .z = 123 });
    try testing.expectEqual(@as(i64, 123), box.get(B).?.z);
    try testing.expect(box.get(A) == null);
}
