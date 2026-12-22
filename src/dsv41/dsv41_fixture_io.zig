//! Lightweight test-fixture I/O helpers shared by DeepSeek-V4.1 GPU tests (`dsv41_model_test`,
//! `dsv41_contract`, `dsv41_pipelines`, `kld_capture`) without pulling `dsv41_model_test.zig`
//! into `dsv41.o`'s compile closure.
const std = @import("std");
const testing = std.testing;
const mlx = @import("../tensor.zig");
const model_weights = @import("../model_weights.zig");
const sc_mod = @import("dsv41_scope.zig");

const Scope = sc_mod.Scope;

pub fn fixtureDir() ![]const u8 {
    const raw = std.c.getenv("DSV41_TINY") orelse return error.SkipZigTest;
    return std.mem.span(raw);
}

pub fn loadFixture(dir: []const u8, name: []const u8) !model_weights.Weights {
    const path = try std.fmt.allocPrintSentinel(testing.allocator, "{s}/{s}", .{ dir, name }, 0);
    defer testing.allocator.free(path);
    var w = model_weights.Weights.init(testing.allocator);
    errdefer w.deinit();
    const s = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(s);
    try model_weights.loadSafetensorsFile(testing.allocator, &w, path.ptr, s, true);
    return w;
}

pub fn tokens(sc: *Scope, fx: *model_weights.Weights) ![]u32 {
    const ids = try sc_mod.hostI32(try sc.astype(fx.get("ids").?, .int32));
    const out = try testing.allocator.alloc(u32, ids.len);
    for (ids, out) |v, *o| o.* = @intCast(v);
    return out;
}
