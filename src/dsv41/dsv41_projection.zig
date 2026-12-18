//! Project only the new residual write. Hyper-connection expansion subsequently
//! transports the existing stream with its original comb matrix.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const mlx = @import("../mlx.zig");
const sc_mod = @import("dsv41_scope.zig");
const Active = @import("../ablation.zig").Active;
const Scope = sc_mod.Scope;
const A = sc_mod.A;

pub const Span = struct { active: ?Active, rows: usize };
pub const SharedState = struct {
    spans: []const Span = &.{},
};
pub const spans_tls = shared_cell.SharedThreadLocalOwned(.dsv41, SharedState, "dsv41_projection_spans", .{});
pub inline fn shared() *SharedState {
    return spans_tls.get();
}

pub fn any() bool {
    for (shared().spans) |s| if (s.active != null) return true;
    return false;
}

pub fn project(sc: *Scope, y: A, active: Active) !A {
    const sh = mlx.getShape(y);
    if (sh.len == 0 or sh[sh.len - 1] < 0 or @as(usize, @intCast(sh[sh.len - 1])) != active.direction.len)
        return error.Dsv41ProjectionShape;
    const dir = try sc.floats(active.direction, &.{@intCast(active.direction.len)});
    const x = try sc.astype(y, .float32);
    const dot = try sc.matmul(x, try sc.expand(dir, 1));
    const delta = try sc.mul(try sc.mul(dot, try sc.f(active.strength)), dir);
    return sc.astype(try sc.sub(x, delta), mlx.mlx_array_dtype(y));
}

pub fn write(sc: *Scope, y: A, scalar: ?Active) !A {
    const cur_spans = shared().spans;
    if (cur_spans.len == 0) return if (scalar) |a| project(sc, y, a) else y;
    const max_slots = @import("dsv41_store.zig").max_joined_slots;
    if (cur_spans.len > max_slots) return error.Dsv41ProjectionShape;
    const sh = mlx.getShape(y);
    if (sh.len == 0 or sh[0] < 0) return error.Dsv41ProjectionShape;
    var total_rows: usize = 0;
    for (cur_spans) |span| total_rows = std.math.add(usize, total_rows, span.rows) catch return error.Dsv41ProjectionShape;
    if (total_rows != @as(usize, @intCast(sh[0]))) return error.Dsv41ProjectionShape;
    if (!any()) return y;
    var slices: [max_slots]A = undefined;
    var row: usize = 0;
    for (cur_spans, slices[0..cur_spans.len]) |span, *dst| {
        const slice = try sc.slice(y, 0, row, row + span.rows);
        dst.* = if (span.active) |a| try project(sc, slice, a) else slice;
        row += span.rows;
    }
    return sc.concat(slices[0..cur_spans.len], 0);
}
