//! Arrays a module keeps for the process, one set for each side of the host (1 the engine's, 0 MLX's): an array belongs
//! to the side that made it. A cache keeps only an array that was made (an engine's maker can be refused and hand back
//! an empty handle), and its first put enrolls it, so the last model of a side gives back every cache's arrays of that
//! side (`dropAll`) with no list kept by hand. Inference thread only.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const expectError = @import("sushi_trellis_sources").test_expect.expectError;

const Node = extern struct {
    drop: ?*const fn (*Node, u8) callconv(.c) void = null,
    next: ?*Node = null,
    enrolled: bool = false,
};

fn enrolledHead() *?*Node {
    return @ptrCast(@alignCast(mlx.side_cache_enrolled_cell.get()));
}

/// Frees side `side`'s arrays in every cache that ever kept one.
pub fn dropAll(side: u1) void {
    var at = enrolledHead().*;
    while (at) |node| {
        const next = node.next;
        if (node.drop) |d| d(node, side);
        at = next;
    }
}

fn unenroll(node: *Node) void {
    if (!node.enrolled) return;
    var at = enrolledHead();
    while (at.*) |n| : (at = &n.next) if (n == node) {
        at.* = node.next;
        node.* = .{ .drop = node.drop };
        return;
    };
}

/// Up to `n` arrays a side, by `K`; when a side is full the least recently used goes. A handle from the cache is the
/// cache's: valid until its side drops or `n` other keys are put after it, never freed by the caller.
pub fn SideCache(comptime K: type, comptime n: usize) type {
    comptime {
        if (n == 0) @compileError("SideCache capacity n must be > 0");
    }
    return struct {
        const Self = @This();
        const Slot = struct { key: K, arr: mlx.mlx_array, tick: u64 };

        slots: [2][n]Slot = undefined,
        len: [2]usize = .{ 0, 0 },
        tick: u64 = 0,
        node: Node = .{},

        pub fn get(self: *Self, side: u1, key: K) ?mlx.mlx_array {
            for (self.slots[side][0..self.len[side]]) |*s| if (std.meta.eql(s.key, key)) {
                self.tick +%= 1;
                s.tick = self.tick;
                return s.arr;
            };
            return null;
        }

        /// Keeps `arr` for `key` on `side` and hands it back, or refuses an empty handle and keeps nothing.
        pub fn put(self: *Self, side: u1, key: K, arr: mlx.mlx_array) error{ HostArrayRefused, CacheFillDry }!mlx.mlx_array {
            // A miss while a forward records dry or runs inside a transient D97 arena: the entry is made at load
            // instead (docs/bill_redesign.md#caches); capturing an arena store here would leak past `arena.end()`.
            if (host_side.dry() or host_side.arenaActive()) {
                _ = mlx.mlx_array_free(arr);
                return error.CacheFillDry;
            }
            const kept = try host_side.made(arr);
            if (!self.node.enrolled) {
                self.node.drop = dropNode;
                const head = enrolledHead();
                self.node.next = head.*;
                self.node.enrolled = true;
                head.* = &self.node;
            }
            self.tick +%= 1;
            const side_slots = &self.slots[side];
            const len = &self.len[side];
            for (side_slots[0..len.*]) |*s| if (std.meta.eql(s.key, key)) {
                if (s.arr.ctx != kept.ctx) _ = mlx.mlx_array_free(s.arr);
                s.* = .{ .key = key, .arr = kept, .tick = self.tick };
                return kept;
            };
            if (len.* < n) {
                side_slots[len.*] = .{ .key = key, .arr = kept, .tick = self.tick };
                len.* += 1;
                return kept;
            }
            var oldest: usize = 0;
            for (side_slots, 0..) |s, i| if (s.tick < side_slots[oldest].tick) {
                oldest = i;
            };
            _ = mlx.mlx_array_free(side_slots[oldest].arr);
            side_slots[oldest] = .{ .key = key, .arr = kept, .tick = self.tick };
            return kept;
        }

        pub fn drop(self: *Self, side: u1) void {
            for (self.slots[side][0..self.len[side]]) |s| _ = mlx.mlx_array_free(s.arr);
            self.len[side] = 0;
        }

        /// A cache that does not live for the process (a test's) frees both sides and leaves the enrolled list, which
        /// would otherwise point into its dead frame.
        pub fn deinit(self: *Self) void {
            self.drop(0);
            self.drop(1);
            unenroll(&self.node);
        }

        fn dropNode(node: *Node, side: u8) callconv(.c) void {
            const self: *Self = @fieldParentPtr("node", node);
            self.drop(@intCast(side));
        }
    };
}

/// Int scalars by value, as kernels take their sizes (process-wide cell owned by `trellis.o`).
pub const ints_cell = mlx.shared_cell.SharedOwned(.trellis, SideCache(c_int, 256), "trellis_side_cache_ints", .{});

/// BF16 sigmoid LUT cache for `src/hc_prefill.zig` (process-wide cell owned by `trellis.o`).
pub const hc_sigmoid_cell = mlx.shared_cell.SharedOwned(.trellis, SideCache(void, 1), "trellis_side_cache_hc_sigmoid", .{});

/// SwiGLU sigmoid LUT cache for `src/affine_int8_nax.zig` (process-wide cell owned by `trellis.o`).
pub const swiglu_sig_tables_cell = mlx.shared_cell.SharedOwned(.trellis, SideCache(mlx.mlx_dtype, 2), "affine_int8_nax_swiglu_sig_tables", .{});

/// Attention kernel scalar & dummy-input caches for `src/attn_kernels.zig` (process-wide cells owned by `trellis.o`).
pub const attn_f32_scalars_cell = mlx.shared_cell.SharedOwned(.trellis, SideCache(u32, 8), "trellis_side_cache_attn_f32", .{});
pub const attn_i32_scalars_cell = mlx.shared_cell.SharedOwned(.trellis, SideCache(i32, 16), "trellis_side_cache_attn_i32", .{});
pub const attn_dummy_bools_cell = mlx.shared_cell.SharedOwned(.trellis, SideCache(void, 1), "trellis_side_cache_attn_dummy_bools", .{});
pub const attn_dummy_blocks_cell = mlx.shared_cell.SharedOwned(.trellis, SideCache(void, 1), "trellis_side_cache_attn_dummy_blocks", .{});

fn intWith(
    cache: *SideCache(c_int, 256),
    side: u1,
    v: c_int,
    refuse_fill: bool,
    make_int: *const fn (c_int) mlx.mlx_array,
) error{ HostArrayRefused, CacheFillDry }!mlx.mlx_array {
    if (cache.get(side, v)) |arr| return arr;
    // Refuse before allocating a Cooler scalar so a dry/arena miss never pollutes the D97 plan
    // recorder, advances an active arena bump cursor, or latches a host-write refusal.
    if (refuse_fill) return error.CacheFillDry;
    return cache.put(side, v, make_int(v));
}

/// A 0-d int32 scalar of `v` on `side`, the cache's.
pub fn int(side: u1, v: c_int) error{ HostArrayRefused, CacheFillDry }!mlx.mlx_array {
    return intWith(ints_cell.get(), side, v, host_side.dry() or host_side.arenaActive(), mlx.mlx_array_new_int);
}

const testing = std.testing;

test "a side cache refuses an empty handle and keeps nothing, and keeps a made one for its side alone" {
    var c: SideCache(u8, 2) = .{};
    defer c.deinit();
    try expectError(error.HostArrayRefused, c.put(0, 1, .{}));
    try testing.expect(c.get(0, 1) == null);
    const a = try c.put(0, 1, mlx.mlx_array_new_int(7));
    try testing.expectEqual(a.ctx, c.get(0, 1).?.ctx);
    try testing.expect(c.get(1, 1) == null);
}

test "a full side gives up its least recently used array, and a key put again replaces its array" {
    var c: SideCache(u8, 2) = .{};
    defer c.deinit();
    _ = try c.put(0, 1, mlx.mlx_array_new_int(1));
    _ = try c.put(0, 2, mlx.mlx_array_new_int(2));
    _ = c.get(0, 1);
    _ = try c.put(0, 3, mlx.mlx_array_new_int(3));
    try testing.expect(c.get(0, 2) == null);
    try testing.expect(c.get(0, 1) != null);
    const again = try c.put(0, 1, mlx.mlx_array_new_int(10));
    try testing.expectEqual(again.ctx, c.get(0, 1).?.ctx);
    try testing.expectEqual(@as(usize, 2), c.len[0]);
}

test "dropAll frees a side in every cache that kept an array, and leaves the other side" {
    const S = struct {
        var a: SideCache(u8, 1) = .{};
        var b: SideCache(u8, 1) = .{};
    };
    defer S.a.deinit();
    defer S.b.deinit();
    _ = try S.a.put(0, 1, mlx.mlx_array_new_int(1));
    _ = try S.a.put(1, 1, mlx.mlx_array_new_int(2));
    _ = try S.b.put(0, 1, mlx.mlx_array_new_int(3));
    dropAll(0);
    try testing.expect(S.a.get(0, 1) == null);
    try testing.expect(S.b.get(0, 1) == null);
    try testing.expect(S.a.get(1, 1) != null);
}

test "a full side never gives up the two arrays a call just took: a kernel holds its K and N scalars together" {
    var c: SideCache(c_int, 4) = .{};
    defer c.deinit();
    for (0..4) |i| _ = try c.put(0, @intCast(i), mlx.mlx_array_new_int(@intCast(i)));
    var v: c_int = 100;
    for (0..40) |_| {
        const k = c.get(0, v) orelse try c.put(0, v, mlx.mlx_array_new_int(v));
        const n = c.get(0, v + 1) orelse try c.put(0, v + 1, mlx.mlx_array_new_int(v + 1));
        try testing.expectEqual(k.ctx, c.get(0, v).?.ctx);
        try testing.expectEqual(n.ctx, c.get(0, v + 1).?.ctx);
        v += 2;
    }
}

fn enrolledCount() usize {
    var n: usize = 0;
    var at = enrolledHead().*;
    while (at) |node| : (at = node.next) n += 1;
    return n;
}

test "a cache that goes leaves the enrolled list, so dropAll never reaches a cache past its scope" {
    const before = enrolledCount();
    {
        var c: SideCache(u8, 1) = .{};
        defer c.deinit();
        _ = try c.put(0, 1, mlx.mlx_array_new_int(1));
        _ = try c.put(1, 1, mlx.mlx_array_new_int(2));
        try testing.expectEqual(before + 1, enrolledCount());
    }
    try testing.expectEqual(before, enrolledCount());
    dropAll(0);
}

test "exl3 host_side.making() returns 1 outside engine.enter() under zero-MLX so dropAll(1) releases Cooler buffers" {
    try testing.expectEqual(@as(u1, 1), host_side.making());
    try testing.expectEqual(@as(u1, 1), host_side.of(mlx.gpuStream()));
    var c: SideCache(u8, 2) = .{};
    defer c.deinit();
    const side = host_side.making();
    const arr = try c.put(side, 7, mlx.mlx_array_new_int(42));
    try testing.expect(arr.ctx != null);
    dropAll(1);
    try testing.expect(c.get(1, 7) == null);
}

test "SideCache.put self-replacement keeps handle live and Node uses cross-unit extern C ABI" {
    comptime {
        try testing.expectEqual(std.builtin.Type.ContainerLayout.@"extern", @typeInfo(Node).@"struct".layout);
        const drop_ptr = @typeInfo(@FieldType(Node, "drop")).optional.child;
        const drop_fn = @typeInfo(@typeInfo(drop_ptr).pointer.child).@"fn";
        try testing.expectEqual(std.builtin.CallingConvention.c, drop_fn.attrs.@"callconv");
    }
    var c: SideCache(u8, 2) = .{};
    defer c.deinit();
    const first = try c.put(1, 5, mlx.mlx_array_new_int(77));
    const same = try c.put(1, 5, first);
    try testing.expectEqual(first.ctx, same.ctx);
    try testing.expectEqual(first.ctx, c.get(1, 5).?.ctx);
    var out_val: c_int = 0;
    try testing.expectEqual(@as(c_int, 0), mlx.mlx_array_item_int32(&out_val, same));
    try testing.expectEqual(@as(c_int, 77), out_val);
}

test "side_cache.intWith refuses dry/arena miss before allocating scalar, while serving warm hits" {
    const Counter = struct {
        var calls: usize = 0;
        fn make(v: c_int) mlx.mlx_array {
            calls += 1;
            return mlx.mlx_array_new_int(v);
        }
    };
    Counter.calls = 0;
    var c: SideCache(c_int, 256) = .{};
    defer c.deinit();

    // Cache miss under dry/arena-active mode must fail before invoking the array allocator.
    try expectError(error.CacheFillDry, intWith(&c, 1, 99, true, Counter.make));
    try testing.expectEqual(@as(usize, 0), Counter.calls);

    // Warm fill outside dry/arena allocates once; subsequent hits under dry/arena serve cached handle.
    const warm = try intWith(&c, 1, 99, false, Counter.make);
    try testing.expectEqual(@as(usize, 1), Counter.calls);
    const hit = try intWith(&c, 1, 99, true, Counter.make);
    try testing.expectEqual(warm.ctx, hit.ctx);
    try testing.expectEqual(@as(usize, 1), Counter.calls);
}

test "isCompatibleType and hasIdenticalLayout catch sentinels, struct layout, tuple, packed backing, and alignment mismatches" {
    const types = @import("types.zig");
    comptime types.verifyCompatibilityPredicates();

    const AutoA = struct { a: u32, b: u32 };
    const ExternA = extern struct { a: u32, b: u32 };
    const PackedU16 = packed struct(u16) { a: u8, b: u8 };
    const PackedI16 = packed struct(i16) { a: u8, b: u8 };
    const Align4 = struct { a: u32 align(4), b: u32 };
    const Align8 = struct { a: u32 align(8), b: u32 };

    try testing.expect(!types.isCompatibleType([*:0]const u8, [*]const u8));
    try testing.expect(!types.isCompatibleType([4:0]u8, [4:1]u8));
    try testing.expect(!types.isCompatibleType(AutoA, ExternA));
    try testing.expect(!types.hasIdenticalLayout(PackedU16, PackedI16));
    try testing.expect(!types.isCompatibleType(Align4, Align8));
}
