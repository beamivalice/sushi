//! Project only the new residual write. Hyper-connection expansion subsequently
//! transports the existing stream with its original comb matrix.
const std = @import("std");
const mlx = @import("../mlx.zig");
const sc_mod = @import("dsv41_scope.zig");
const kernels = @import("dsv41_kernels.zig");
const catalog = @import("../metallib_catalog.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const Active = @import("../ablation.zig").Active;
const Scope = sc_mod.Scope;
const A = sc_mod.A;

pub const Span = struct { active: ?Active, rows: usize };
pub threadlocal var spans: []const Span = &.{};

const DirEntry = struct {
    ptr: usize = 0,
    len: usize = 0,
    hash: u64 = 0,
    stream: ?*anyopaque = null,
    on_engine: bool = false,
    arr: A = .{ .ctx = null },
};

threadlocal var dir_cache: [4]DirEntry = @splat(.{});
threadlocal var dir_cache_next: usize = 0;

pub fn clearDirCache() void {
    for (&dir_cache) |*e| {
        if (e.arr.ctx != null) {
            _ = mlx.mlx_array_free(e.arr);
            e.* = .{};
        }
    }
    dir_cache_next = 0;
}

fn catalogDtype(dt: mlx.mlx_dtype) ?catalog.Dtype {
    return switch (dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        else => null,
    };
}

var abl_proj_ready_cache: [3]std.atomic.Value(u8) = @splat(.init(0));

fn ablProjReady(dt: mlx.mlx_dtype) bool {
    const idx: usize = switch (dt) {
        .bfloat16 => 0,
        .float16 => 1,
        .float32 => 2,
        else => return false,
    };
    const cached = abl_proj_ready_cache[idx].load(.acquire);
    if (cached != 0) return cached == 2;
    const odt = catalogDtype(dt) orelse return false;
    var r: catalog.Resolved = undefined;
    const ok = catalog.resolve(
        "dsv41_abl_proj",
        &.{
            .{ .name = "x", .dtype = odt },
            .{ .name = "dir", .dtype = .float32 },
            .{ .name = "cst", .dtype = .float32 },
        },
        &.{odt},
        &.{.{ .name = "OT", .value = .{ .dtype = odt } }},
        &r,
    );
    abl_proj_ready_cache[idx].store(if (ok) 2 else 1, .release);
    return ok;
}

/// Returns a scope-owned handle to `active.direction` `[D]` (f32) on GPU, caching immutable
/// loaded profiles (`hash != 0`) outside dry recording so residual writes avoid re-uploading 20 KB per call.
pub fn directionArray(sc: *Scope, active: Active) !A {
    const shape = [_]c_int{@intCast(active.direction.len)};
    if (active.hash == 0 or plan_api.session.mode == .dry) {
        return sc.floats(active.direction, &shape);
    }
    const ptr = @intFromPtr(active.direction.ptr);
    const len = active.direction.len;
    const on_engine = mlx.engine.isStream(sc.s);
    const sctx = sc.s.ctx;
    for (dir_cache) |e| {
        if (e.arr.ctx != null and e.ptr == ptr and e.len == len and e.hash == active.hash and e.stream == sctx and e.on_engine == on_engine) {
            return sc.share(e.arr);
        }
    }
    const owned = if (on_engine) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    const host = mlx.engine.enter(sc.s);
    defer host.end();
    const arr = try mlx.newData(active.direction.ptr, &shape, .float32);
    const slot = &dir_cache[dir_cache_next % dir_cache.len];
    dir_cache_next +%= 1;
    if (slot.arr.ctx != null) _ = mlx.mlx_array_free(slot.arr);
    slot.* = .{ .ptr = ptr, .len = len, .hash = active.hash, .stream = sctx, .on_engine = on_engine, .arr = arr };
    return sc.share(arr);
}

pub fn any() bool {
    for (spans) |s| if (s.active != null) return true;
    return false;
}

fn sameActive(a: ?Active, b: ?Active) bool {
    if (a == null and b == null) return true;
    const x = a orelse return false;
    const y = b orelse return false;
    return x.hash == y.hash and x.profile_idx == y.profile_idx and x.strength == y.strength and x.direction.ptr == y.direction.ptr and x.direction.len == y.direction.len;
}

fn projectOps(sc: *Scope, y: A, active: Active, dir: A) !A {
    const x = try sc.astype(y, .float32);
    const dot = try sc.matmul(x, try sc.expand(dir, 1));
    const delta = try sc.mul(try sc.mul(dot, try sc.f(active.strength)), dir);
    return sc.astype(try sc.sub(x, delta), mlx.mlx_array_dtype(y));
}

pub fn project(sc: *Scope, y: A, active: Active) !A {
    const sh = mlx.getShape(y);
    if (sh.len == 0 or sh[sh.len - 1] < 0 or @as(usize, @intCast(sh[sh.len - 1])) != active.direction.len)
        return error.Dsv41ProjectionShape;
    const dir = try directionArray(sc, active);
    const dt = mlx.mlx_array_dtype(y);
    const kernel_ok = mlx.streamIsGpu(sc.s) and
        (dt == .bfloat16 or dt == .float16 or dt == .float32) and
        (!mlx.engine.isStream(sc.s) or ablProjReady(dt));
    if (kernel_ok) {
        return kernels.ablProject(sc, y, dir, active.strength);
    }
    return projectOps(sc, y, active, dir);
}

pub fn write(sc: *Scope, y: A, scalar: ?Active) !A {
    if (spans.len == 0) return if (scalar) |a| project(sc, y, a) else y;
    const max_slots = @import("dsv41_store.zig").max_joined_slots;
    if (spans.len > max_slots) return error.Dsv41ProjectionShape;
    const sh = mlx.getShape(y);
    if (sh.len == 0 or sh[0] < 0) return error.Dsv41ProjectionShape;
    var total_rows: usize = 0;
    for (spans) |span| total_rows = std.math.add(usize, total_rows, span.rows) catch return error.Dsv41ProjectionShape;
    if (total_rows != @as(usize, @intCast(sh[0]))) return error.Dsv41ProjectionShape;
    if (!any()) return y;
    const first = spans[0].active;
    var uniform = true;
    for (spans[1..]) |span| {
        if (!sameActive(first, span.active)) {
            uniform = false;
            break;
        }
    }
    if (uniform) return if (first) |a| project(sc, y, a) else y;
    var slices: [max_slots]A = undefined;
    var row: usize = 0;
    for (spans, slices[0..spans.len]) |span, *dst| {
        const slice = try sc.slice(y, 0, row, row + span.rows);
        dst.* = if (span.active) |a| try project(sc, slice, a) else slice;
        row += span.rows;
    }
    return sc.concat(slices[0..spans.len], 0);
}
