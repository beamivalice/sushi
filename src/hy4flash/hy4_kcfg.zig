//! Hy4's kernel launch configs, made once per launch shape and kept: a decode forward launches each of its kernels at a
//! few shapes, so a launch rebuilds no config and Cooler finds the pipeline the config last named. A cache past `cap`
//! shapes (prefill chunks of many widths) starts again.
const std = @import("std");
const api = @import("../tensor/api.zig");

pub const Config = *api.KernelConfig;

const cap = 256;
const gpa = std.heap.c_allocator;

/// Total configs built across all caches (monotonically incremented on cache misses).
pub var builds: std.atomic.Value(u64) = .init(0);

pub fn Cache(comptime Key: type) type {
    return struct {
        map: std.AutoHashMapUnmanaged(Key, Config) = .empty,

        /// The config of `key`, made by `build(key)` the first time. The cache owns it.
        pub fn get(self: *@This(), key: Key, comptime build: fn (Key) anyerror!Config) !Config {
            if (self.map.get(key)) |c| return c;
            if (self.map.count() >= cap) self.clear();
            _ = builds.fetchAdd(1, .monotonic);
            const c = try build(key);
            self.map.put(gpa, key, c) catch |e| {
                api.freeKernelConfig(c);
                return e;
            };
            return c;
        }

        fn clear(self: *@This()) void {
            var it = self.map.valueIterator();
            while (it.next()) |c| api.freeKernelConfig(c.*);
            self.map.clearRetainingCapacity();
        }
    };
}

/// An f32 constant as a template int (its bits): the kernel reads it as `as_type<float>(NAME)`, a value fixed by the
/// model's geometry, so it never makes a second pipeline.
pub fn bits(v: f32) c_int {
    return @bitCast(v);
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

/// Config builds made by one call of `f`.
fn buildsOf(comptime f: anytype, args: anytype) !u64 {
    const before = builds.load(.monotonic);
    const out = try @call(.auto, f, args);
    const n = builds.load(.monotonic) - before;
    api.free(out);
    return n;
}

test "hy4 kcfg: a Hy4 kernel launched again at a shape it ran makes none of its config's calls (rope, norm)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const v: [144]f32 = @splat(0.5);
    const x = try api.newData(&v, &.{ 3, 1, 48 }, .float32);
    defer api.free(x);
    const rope = @import("hy4_rope.zig");
    const norm = @import("hy4_norm.zig");
    // A shape no other test launches, so the first call makes its config.
    const first = try buildsOf(rope.tail, .{ es, x, 16, 1234.5, 7, 1, .float32 });
    const again = try buildsOf(rope.tail, .{ es, x, 16, 1234.5, 8, 1, .float32 });
    try testing.expect(again < first);
    const r = try api.newData(&v, &.{ 1, 144 }, .float32);
    defer api.free(r);
    const w = try api.newData(&v, &.{144}, .float32);
    defer api.free(w);
    const n_first = try buildsOf(norm.rows, .{ es, r, null, w, 0.25, .float32 });
    const n_again = try buildsOf(norm.rows, .{ es, r, null, w, 0.25, .float32 });
    try testing.expect(n_again < n_first);
}
