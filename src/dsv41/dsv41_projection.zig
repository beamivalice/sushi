//! Project only the new residual write. Hyper-connection expansion subsequently
//! transports the existing stream with its original comb matrix.
const mlx = @import("../mlx.zig");
const sc_mod = @import("dsv41_scope.zig");
const Active = @import("../ablation.zig").Active;
const Scope = sc_mod.Scope;
const A = sc_mod.A;

pub const Span = struct { active: ?Active, rows: usize };
pub threadlocal var spans: []const Span = &.{};

pub fn any() bool {
    for (spans) |s| if (s.active != null) return true;
    return false;
}

pub fn project(sc: *Scope, y: A, active: Active) !A {
    const dir = try sc.floats(active.direction, &.{@intCast(active.direction.len)});
    const x = try sc.astype(y, .float32);
    const dot = try sc.matmul(x, try sc.expand(dir, 1));
    const delta = try sc.mul(try sc.mul(dot, try sc.f(active.strength)), dir);
    return sc.astype(try sc.sub(x, delta), mlx.mlx_array_dtype(y));
}

pub fn write(sc: *Scope, y: A, scalar: ?Active) !A {
    if (spans.len == 0) return if (scalar) |a| project(sc, y, a) else y;
    if (!any()) return y;
    var slices: [@import("dsv41_store.zig").max_joined_slots]A = undefined;
    var row: usize = 0;
    for (spans, slices[0..spans.len]) |span, *dst| {
        const slice = try sc.slice(y, 0, row, row + span.rows);
        dst.* = if (span.active) |a| try project(sc, slice, a) else slice;
        row += span.rows;
    }
    return sc.concat(slices[0..spans.len], 0);
}

fn expandedOne(sc: *Scope, x: A, y: A, comb: A, a: Active) !A {
    const dir = try sc.floats(a.direction, &.{@intCast(a.direction.len)});
    const col = try sc.expand(dir, 1);
    const yf = try sc.astype(y, .float32);
    const d1 = try sc.matmul(try sc.astype(try sc.reshape(x, mlx.getShape(y)), .float32), col);
    const mixed = try sc.matmul(try sc.transpose(try sc.astype(comb, .float32), &.{ 0, 2, 1 }), d1);
    const share = try sc.mul(try sc.sub(try sc.matmul(yf, col), mixed), try sc.f(a.strength));
    return sc.astype(try sc.sub(yf, try sc.mul(share, dir)), mlx.mlx_array_dtype(y));
}

pub fn expanded(sc: *Scope, x: A, y: A, comb: A, active: ?Active) !A {
    if (spans.len == 0) return if (active) |a| expandedOne(sc, x, y, comb, a) else y;
    var slices: [@import("dsv41_store.zig").max_joined_slots]A = undefined;
    var row: usize = 0;
    for (spans, slices[0..spans.len]) |span, *dest| {
        const next = row + span.rows;
        const yi = try sc.slice(y, 0, row, next);
        dest.* = if (span.active) |a| try expandedOne(sc, try sc.slice(x, 0, row, next), yi, try sc.slice(comb, 0, row, next), a) else yi;
        row = next;
    }
    return sc.concat(slices[0..spans.len], 0);
}
