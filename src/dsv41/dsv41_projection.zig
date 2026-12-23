//! Project only the new residual write. Hyper-connection expansion subsequently
//! transports the existing stream with its original comb matrix.
const std = @import("std");
const shared_cell = @import("../shared_cell.zig");
const build_options = @import("build_options");
const mlx = @import("../tensor.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const sc_mod = @import("dsv41_scope.zig");
const kernels = @import("dsv41_kernels.zig");
const catalog = @import("../metallib_resolve_abi.zig");
const Active = @import("../ablation.zig").Active;
const Scope = sc_mod.Scope;
const A = sc_mod.A;

pub const Span = struct { active: ?Active, rows: usize };
const DirEntry = struct {
    ptr: usize = 0,
    len: usize = 0,
    hash: u64 = 0,
    stream: ?*anyopaque = null,
    arr: A = .{ .ctx = null },
};
pub const SharedState = struct {
    spans: []const Span = &.{},
    dir_cache: [2][8]DirEntry = @splat(@splat(.{})),
    dir_cache_next: [2]usize = .{ 0, 0 },
};
pub const spans_tls = shared_cell.SharedThreadLocalOwned(.dsv41_forward, SharedState, "dsv41_projection_spans", .{});
pub inline fn shared() *SharedState {
    return spans_tls.get();
}

/// Frees side `side`'s cached direction arrays (0 = MLX, 1 = Cooler engine).
pub fn dropSide(side: u1) void {
    const st = shared();
    for (&st.dir_cache[side]) |*e| {
        if (e.arr.ctx != null) {
            _ = mlx.mlx_array_free(e.arr);
            e.* = .{};
        }
    }
    st.dir_cache_next[side] = 0;
}

pub fn clearDirCache() void {
    dropSide(0);
    dropSide(1);
}

pub fn dirCacheCountForTest(side: u1) usize {
    comptime if (!build_options.test_seams) @compileError("dirCacheCountForTest is test-only");
    var n: usize = 0;
    for (shared().dir_cache[side]) |e| if (e.arr.ctx != null) {
        n += 1;
    };
    return n;
}

var abl_proj_ready_cache: [3]std.atomic.Value(u8) = @splat(.init(0));

fn ablProjReady(dt: mlx.mlx_dtype) bool {
    const slot: struct { idx: usize, odt: catalog.Dtype } = switch (dt) {
        .bfloat16 => .{ .idx = 0, .odt = .bfloat16 },
        .float16 => .{ .idx = 1, .odt = .float16 },
        .float32 => .{ .idx = 2, .odt = .float32 },
        else => return false,
    };
    const cached = abl_proj_ready_cache[slot.idx].load(.acquire);
    if (cached != 0) return cached == 2;
    var r: catalog.Resolved = undefined;
    const ok = catalog.resolve(
        "dsv41_abl_proj",
        &.{
            .{ .name = "x", .dtype = slot.odt },
            .{ .name = "dir", .dtype = .float32 },
            .{ .name = "cst", .dtype = .float32 },
        },
        &.{slot.odt},
        &.{.{ .name = "OT", .value = .{ .dtype = slot.odt } }},
        &r,
    );
    abl_proj_ready_cache[slot.idx].store(if (ok) 2 else 1, .release);
    return ok;
}

fn lookupDir(side: u1, ptr: usize, len: usize, hash: u64, sctx: ?*anyopaque) ?A {
    for (shared().dir_cache[side]) |e| {
        if (e.arr.ctx != null and e.ptr == ptr and e.len == len and e.hash == hash and e.stream == sctx) {
            return e.arr;
        }
    }
    return null;
}

fn insertDir(s: mlx.mlx_stream, side: u1, on_engine: bool, active: Active) !A {
    const shape = [_]c_int{@intCast(active.direction.len)};
    const owned = if (on_engine) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    const host = mlx.engine.enter(s);
    defer host.end();
    const arr = try mlx.newData(active.direction.ptr, &shape, .float32);
    const st = shared();
    const slot = &st.dir_cache[side][st.dir_cache_next[side] % st.dir_cache[side].len];
    st.dir_cache_next[side] +%= 1;
    if (slot.arr.ctx != null) _ = mlx.mlx_array_free(slot.arr);
    slot.* = .{ .ptr = @intFromPtr(active.direction.ptr), .len = active.direction.len, .hash = active.hash, .stream = s.ctx, .arr = arr };
    return arr;
}

/// Pre-warms `dir_cache` for `active` outside an active plan so `.narrow`/`.wide` arena passes hit read-only.
pub fn warmDirection(s: mlx.mlx_stream, active: Active) !void {
    if (active.hash == 0 or mlx.engine.planActive()) return;
    const on_engine = mlx.engine.isStream(s) or mlx.engine.isActive();
    const side: u1 = @intFromBool(on_engine);
    if (lookupDir(side, @intFromPtr(active.direction.ptr), active.direction.len, active.hash, s.ctx) != null) return;
    _ = try insertDir(s, side, on_engine, active);
}

/// Returns a scope-owned handle to `active.direction` `[D]` (f32) on GPU, caching immutable
/// loaded profiles (`hash != 0`) outside active planning so residual writes avoid re-uploading 20 KB per call.
/// Under `.narrow`/`.wide` arena execution, cached entries are reused read-only without capturing arena stores;
/// under `.dry`/`.real` recording, the cache is bypassed to preserve dry/real ask parity.
pub fn directionArray(sc: *Scope, active: Active) !A {
    const shape = [_]c_int{@intCast(active.direction.len)};
    if (active.hash == 0 or plan_api.recording()) {
        return sc.floats(active.direction, &shape);
    }
    const ptr = @intFromPtr(active.direction.ptr);
    const len = active.direction.len;
    const on_engine = mlx.engine.isStream(sc.s) or mlx.engine.isActive();
    const side: u1 = @intFromBool(on_engine);
    if (lookupDir(side, ptr, len, active.hash, sc.s.ctx)) |cached| {
        return sc.share(cached);
    }
    if (plan_api.arenaActive() or mlx.engine.planActive()) {
        return sc.floats(active.direction, &shape);
    }
    const arr = try insertDir(sc.s, side, on_engine, active);
    return sc.share(arr);
}

pub fn any() bool {
    for (shared().spans) |s| if (s.active != null) return true;
    return false;
}

fn sameActive(a: ?Active, b: ?Active) bool {
    if (a == null and b == null) return true;
    const x = a orelse return false;
    const y = b orelse return false;
    return x.hash == y.hash and x.profile_idx == y.profile_idx and x.strength == y.strength and x.direction.ptr == y.direction.ptr and x.direction.len == y.direction.len;
}

fn projectWithDir(sc: *Scope, y: A, dir: A, strength: f32) !A {
    const dt = mlx.mlx_array_dtype(y);
    const kernel_ok = mlx.streamIsGpu(sc.s) and
        (dt == .bfloat16 or dt == .float16 or dt == .float32) and
        (!mlx.engine.isStream(sc.s) or ablProjReady(dt));
    if (kernel_ok) {
        return kernels.ablProject(sc, y, dir, strength);
    }
    const x = try sc.astype(y, .float32);
    const dot = try sc.matmul(x, try sc.expand(dir, 1));
    const delta = try sc.mul(try sc.mul(dot, try sc.f(strength)), dir);
    return sc.astype(try sc.sub(x, delta), dt);
}

pub fn project(sc: *Scope, y: A, active: Active) !A {
    const sh = mlx.getShape(y);
    if (sh.len == 0 or sh[sh.len - 1] < 0 or @as(usize, @intCast(sh[sh.len - 1])) != active.direction.len)
        return error.Dsv41ProjectionShape;
    const dir = try directionArray(sc, active);
    return projectWithDir(sc, y, dir, active.strength);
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
    const first = cur_spans[0].active;
    var uniform = true;
    for (cur_spans[1..]) |span| {
        if (!sameActive(first, span.active)) {
            uniform = false;
            break;
        }
    }
    if (uniform) return if (first) |a| project(sc, y, a) else y;
    const dim: usize = if (sh.len > 0 and sh[sh.len - 1] >= 0) @intCast(sh[sh.len - 1]) else return error.Dsv41ProjectionShape;
    const LocalDir = struct { ptr: usize, len: usize, hash: u64, arr: A };
    var local_dirs: [8]LocalDir = undefined;
    var local_n: usize = 0;
    var slices: [max_slots]A = undefined;
    var slice_n: usize = 0;
    var row: usize = 0;
    var i: usize = 0;
    while (i < cur_spans.len) {
        const cur = cur_spans[i].active;
        var run_rows = cur_spans[i].rows;
        i += 1;
        while (i < cur_spans.len and sameActive(cur, cur_spans[i].active)) : (i += 1) {
            run_rows += cur_spans[i].rows;
        }
        const slice = try sc.slice(y, 0, row, row + run_rows);
        if (cur) |a| {
            if (dim != a.direction.len) return error.Dsv41ProjectionShape;
            const ptr = @intFromPtr(a.direction.ptr);
            var dir_opt: ?A = null;
            for (local_dirs[0..local_n]) |ld| {
                if (ld.ptr == ptr and ld.len == a.direction.len and ld.hash == a.hash) {
                    dir_opt = ld.arr;
                    break;
                }
            }
            const dir = dir_opt orelse blk: {
                const d = try directionArray(sc, a);
                if (local_n < local_dirs.len) {
                    local_dirs[local_n] = .{ .ptr = ptr, .len = a.direction.len, .hash = a.hash, .arr = d };
                    local_n += 1;
                }
                break :blk d;
            };
            slices[slice_n] = try projectWithDir(sc, slice, dir, a.strength);
        } else {
            slices[slice_n] = slice;
        }
        slice_n += 1;
        row += run_rows;
    }
    return sc.concat(slices[0..slice_n], 0);
}
