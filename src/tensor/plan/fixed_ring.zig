//! Shared Cooler fixed-ring buffer ownership, sole-slot selection, and in-place retention primitives
//! across static-bill architectures and sample/cache arenas.
//!
//! All live outputs that must outlive `core.endNarrow()` / `core.endWide()` copy into pre-allocated
//! ring owners outside the scratch arena so no arena allocation escapes and sealed pools receive zero asks.
const std = @import("std");
const metal = @import("../../metal.zig");
const types = @import("../types.zig");
const error_latch = @import("../error_latch.zig");
const core = @import("../core.zig");
const route = @import("../route.zig");
const in_place = @import("in_place.zig");
const plan = @import("plan_api.zig");

const Arr = types.Array;

const CoolerBackend = struct {
    pub fn isOurs(a: Arr) bool {
        return core.isOurs(a);
    }
    pub fn isStream(s: types.Stream) bool {
        return core.isStream(s);
    }
    pub fn size(a: Arr) usize {
        return route.arraySize(a);
    }
    pub fn itemSize(a: Arr) usize {
        return route.arrayItemSize(a);
    }
    pub fn arrayFree(a: Arr) void {
        _ = route.mlx_array_free(a);
    }
    pub fn sliceUpdate(out: *Arr, dst: Arr, rows: Arr, start: []const c_int, stop: []const c_int, strides: []const c_int, s: types.Stream) !void {
        try error_latch.check(route.mlx_slice_update(out, dst, rows, start.ptr, start.len, stop.ptr, stop.len, strides.ptr, strides.len, s));
    }
    pub fn settleNow(a: Arr) !void {
        try route.settleNow(a);
    }
    pub fn roomFor(shape: []const c_int, dtype: types.DType) void {
        route.roomFor(shape, dtype);
    }
    pub fn zeros(out: *Arr, shape: []const c_int, dtype: types.DType, s: types.Stream) !void {
        try error_latch.check(route.mlx_zeros(out, shape.ptr, shape.len, dtype, s));
    }
};

/// Frees `slot.*` if present and resets it to `null`.
pub fn freeOne(slot: *?Arr) void {
    if (slot.*) |a| {
        _ = route.mlx_array_free(a);
        slot.* = null;
    }
}

/// Frees every non-null handle in `blocks` and resets each entry to `null`.
pub fn freeSlice(blocks: []?Arr) void {
    for (blocks) |*b| freeOne(b);
}

/// Ensures `slot.*` holds a flat `[>= cap, 1]` ring buffer of `dtype`, reusing an existing owner when
/// shape and dtype already cover `cap`. No-op when `cap <= 0`.
pub fn ensureCap(slot: *?Arr, cap: c_int, dtype: types.DType, s: types.Stream) !void {
    if (cap <= 0) return;
    if (slot.*) |b| {
        const sh = route.getShape(b);
        if (route.arrayDtype(b) == dtype and sh.len == 2 and sh[1] == 1 and sh[0] >= cap) return;
        _ = route.mlx_array_free(b);
        slot.* = null;
    }
    slot.* = (try in_place.ringBufferWith(CoolerBackend, &.{ cap, 1 }, dtype, s)).array;
}

/// Ensures every slot in `slots` holds a flat `[>= cap, 1]` ring buffer of `dtype`.
pub fn ensureSlice(slots: []?Arr, cap: c_int, dtype: types.DType, s: types.Stream) !void {
    for (slots) |*slot| try ensureCap(slot, cap, dtype, s);
}

/// Ensures `slot.*` holds a ring buffer with exact `shape` and `dtype`, reusing an existing owner when
/// both already match.
pub fn ensureShape(slot: *?Arr, shape: []const c_int, dtype: types.DType, s: types.Stream) !void {
    if (slot.*) |b| {
        if (route.arrayDtype(b) == dtype and std.mem.eql(c_int, route.getShape(b), shape)) return;
        _ = route.mlx_array_free(b);
        slot.* = null;
    }
    slot.* = (try in_place.ringBufferWith(CoolerBackend, shape, dtype, s)).array;
}

/// Ensures every slot in `slots` holds a ring buffer with exact `shape` and `dtype`.
pub fn ensureShapeSlice(slots: []?Arr, shape: []const c_int, dtype: types.DType, s: types.Stream) !void {
    for (slots) |*slot| try ensureShape(slot, shape, dtype, s);
}

fn headRows(buf: Arr, rows: usize, s: types.Stream) !Arr {
    const sh = route.getShape(buf);
    var out: Arr = .{};
    errdefer _ = route.mlx_array_free(out);
    try error_latch.check(route.mlx_slice(&out, buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(rows), sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return out;
}

/// Writes `value` over the fixed ring owner `buf` starting at origin 0 in place. Allocates or replaces
/// `buf.*` with a ring buffer of shape `full` (and `value`'s dtype) only when missing or mismatched.
pub fn writeFixed(buf: *?Arr, value: Arr, full: []const c_int, s: types.Stream) !void {
    if (value.ctx == null) return error.TensorShape;
    const sh = route.getShape(value);
    const start: [4]c_int = @splat(0);
    if (sh.len != full.len or sh.len > start.len) return error.TensorShape;
    for (sh, full) |d, f| {
        if (d < 0 or f < 0 or d > f) return error.TensorShape;
    }
    const dt = route.arrayDtype(value);
    try ensureShape(buf, full, dt, s);
    if (route.arraySize(value) == 0) return;
    const next = blk: {
        var up: Arr = .{};
        errdefer _ = route.mlx_array_free(up);
        break :blk try in_place.InPlace.adoptWith(CoolerBackend, buf.*.?, .ring).writeWith(CoolerBackend, &up, value, start[0..sh.len], sh, s);
    };
    _ = route.mlx_array_free(buf.*.?);
    buf.* = next.array;
    // The block holds the write from here: one that fails to land is still the block's to release.
    try next.landedWith(CoolerBackend, s);
}

/// Copies `value` into the first `size(value)` elements of flat `[>= cap_elems, 1]` ring owner `buf`
/// and returns a zero-copy view reshaped to `value`'s exact shape.
pub fn storeFixed(buf: *?Arr, value: Arr, cap_elems: c_int, s: types.Stream) !Arr {
    if (value.ctx == null or cap_elems < 0) return error.TensorShape;
    const sh = route.getShape(value);
    const n_usize = route.arraySize(value);
    if (n_usize > std.math.maxInt(c_int)) return error.TensorShape;
    const n: c_int = @intCast(n_usize);
    const target_cap = @max(cap_elems, n);
    const dt = route.arrayDtype(value);
    if (buf.*) |b| {
        const bsh = route.getShape(b);
        if (route.arrayDtype(b) != dt or bsh.len != 2 or bsh[1] != 1 or bsh[0] < target_cap) {
            _ = route.mlx_array_free(b);
            buf.* = null;
        }
    }
    const actual_cap = if (buf.*) |b| route.getShape(b)[0] else target_cap;
    if (n == 0) {
        if (buf.* == null) buf.* = (try in_place.ringBufferWith(CoolerBackend, &.{ actual_cap, 1 }, dt, s)).array;
        const head = try headRows(buf.*.?, 0, s);
        if (sh.len == 2 and sh[1] == 1) return head;
        defer _ = route.mlx_array_free(head);
        var out: Arr = .{};
        errdefer _ = route.mlx_array_free(out);
        try error_latch.check(route.mlx_reshape(&out, head, sh.ptr, sh.len, s));
        return out;
    }
    var cont: Arr = .{};
    defer _ = route.mlx_array_free(cont);
    try error_latch.check(route.mlx_contiguous(&cont, value, false, s));
    var flat: Arr = .{};
    defer _ = route.mlx_array_free(flat);
    try error_latch.check(route.mlx_reshape(&flat, cont, &[_]c_int{ n, 1 }, 2, s));
    try writeFixed(buf, flat, &.{ actual_cap, 1 }, s);
    const head = try headRows(buf.*.?, @intCast(n), s);
    if (sh.len == 2 and sh[1] == 1) return head;
    defer _ = route.mlx_array_free(head);
    var out: Arr = .{};
    errdefer _ = route.mlx_array_free(out);
    try error_latch.check(route.mlx_reshape(&out, head, sh.ptr, sh.len, s));
    return out;
}

/// Picks a sole slot in ring order from `blocks` starting at `turn_ptr.*`. Under a closed Cooler pool
/// (`core.poolGate() != .open`), `null` slots are skipped and `error.FixedBlocksHeld` is returned when
/// every pre-allocated slot is held by live external views.
pub fn pickSoleSlice(blocks: []?Arr, turn_ptr: *usize, s: types.Stream) !usize {
    const n = blocks.len;
    if (n == 0) return error.FixedBlocksHeld;
    const first = turn_ptr.* % n;
    if (route.isStream(s)) {
        for (0..n) |off| {
            const idx = (first + off) % n;
            const b = blocks[idx] orelse continue;
            if (!route.isOurs(b) or try route.sole(b)) {
                turn_ptr.* = (idx + 1) % n;
                return idx;
            }
        }
        if (core.poolGate() == .open) {
            for (0..n) |off| {
                const idx = (first + off) % n;
                if (blocks[idx] == null) {
                    turn_ptr.* = (idx + 1) % n;
                    return idx;
                }
            }
        }
        return error.FixedBlocksHeld;
    }
    turn_ptr.* = (first + 1) % n;
    return first;
}

/// Picks a sole slot from a rotating 2-slot pair, preferring `turn_ptr.*` and falling back to
/// `turn_ptr.* ^ 1` when another view retains the preferred slot. When `refuse_when_held` is true,
/// refuses with `error.FixedBlocksHeld` if no sole slot is available (and skips `null` slots while the
/// Cooler pool is sealed).
pub fn pickSolePair(blocks: *[2]?Arr, turn_ptr: *u1, s: types.Stream, refuse_when_held: bool) !u1 {
    const first = turn_ptr.*;
    if (route.isStream(s)) {
        const allow_null = core.poolGate() == .open or !refuse_when_held;
        for ([2]u1{ first, first ^ 1 }) |idx| {
            const b = blocks[idx] orelse {
                if (!allow_null) continue;
                turn_ptr.* = idx ^ 1;
                return idx;
            };
            if (!route.isOurs(b) or try route.sole(b)) {
                turn_ptr.* = idx ^ 1;
                return idx;
            }
        }
        if (refuse_when_held) return error.FixedBlocksHeld;
    }
    turn_ptr.* = first ^ 1;
    return first;
}

/// Writes `value` into whichever slot of `blocks` is sole, returning a view reshaped to `value`'s shape.
pub fn storeFixedPair(blocks: *[2]?Arr, turn_ptr: *u1, value: Arr, cap_elems: c_int, s: types.Stream) !Arr {
    const turn = try pickSolePair(blocks, turn_ptr, s, true);
    return storeFixed(&blocks[turn], value, cap_elems, s);
}

/// Copies a live transient tensor into a sole slot of a multi-slot fixed ring bank so it outlives
/// `endNarrow`/`endWide`, replacing `arr.*` with the fixed view and freeing the transient handle.
pub fn keepSlice(blocks: []?Arr, turn_ptr: *usize, arr: *Arr, min_cap: c_int, s: types.Stream) !void {
    if (arr.ctx == null) return;
    if (!route.isStream(s) or !route.isOurs(arr.*)) return;
    const n = std.math.cast(c_int, route.arraySize(arr.*)) orelse return error.TensorShape;
    const idx = try pickSoleSlice(blocks, turn_ptr, s);
    const cur_cap = if (blocks[idx]) |b| route.getShape(b)[0] else @max(min_cap, n);
    const fixed = try storeFixed(&blocks[idx], arr.*, @max(cur_cap, @max(min_cap, n)), s);
    _ = route.mlx_array_free(arr.*);
    arr.* = fixed;
}

/// Copies a live transient tensor into a sole slot of a 2-slot fixed ring pair, replacing `arr.*` with
/// the fixed view and freeing the transient handle.
pub fn keepPair(blocks: *[2]?Arr, turn_ptr: *u1, arr: *Arr, min_cap: c_int, s: types.Stream) !void {
    if (arr.ctx == null) return;
    if (!route.isStream(s) or !route.isOurs(arr.*)) return;
    const n = std.math.cast(c_int, route.arraySize(arr.*)) orelse return error.TensorShape;
    const cap: c_int = @max(min_cap, n);
    const fixed = try storeFixedPair(blocks, turn_ptr, arr.*, cap, s);
    _ = route.mlx_array_free(arr.*);
    arr.* = fixed;
}

/// Copies a live transient tensor into a single pre-allocated fixed ring slot, replacing `arr.*` with
/// the fixed view and freeing the transient handle.
pub fn keepOne(slot: *?Arr, arr: *Arr, min_cap: c_int, s: types.Stream) !void {
    if (arr.ctx == null) return;
    if (!route.isStream(s) or !route.isOurs(arr.*)) return;
    const n = std.math.cast(c_int, route.arraySize(arr.*)) orelse return error.TensorShape;
    const cap: c_int = @max(min_cap, n);
    const fixed = try storeFixed(slot, arr.*, cap, s);
    _ = route.mlx_array_free(arr.*);
    arr.* = fixed;
}

/// Writes rows `[start, stop)` of `joined` (`[total_rows, vocab]`) into the next sole logits block of
/// `blocks` (`[rows, vocab]`) and returns a `[1, stop - start, vocab]` view.
pub fn writeGroupBlock(blocks: *[2]?Arr, turn_ptr: *u1, joined: Arr, start: c_int, stop: c_int, rows: c_int, s: types.Stream) !Arr {
    const vocab: c_int = route.getShape(joined)[1];
    var row: Arr = .{};
    defer _ = route.mlx_array_free(row);
    try error_latch.check(route.mlx_slice(&row, joined, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
    const turn = try pickSolePair(blocks, turn_ptr, s, plan.planned());
    const block = &blocks[turn];
    try writeFixed(block, row, &.{ rows, vocab }, s);
    var view: Arr = .{};
    defer _ = route.mlx_array_free(view);
    try error_latch.check(route.mlx_slice(&view, block.*.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ stop - start, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var out: Arr = .{};
    errdefer _ = route.mlx_array_free(out);
    const shape = [3]c_int{ 1, stop - start, vocab };
    try error_latch.check(route.mlx_reshape(&out, view, &shape, 3, s));
    return out;
}

/// Copies `ids` (`i32` slice) as `u32` into pre-allocated `[1, max_rows]` u32 ring block `block` in place
/// and returns a `[1, ids.len]` zero-copy slice view.
pub fn idsInputU32(block: Arr, ids: []const i32, s: types.Stream) !Arr {
    const host = std.mem.bytesAsSlice(u32, try route.hostWritable(block));
    for (host[0..ids.len], ids) |*d, v| d.* = @bitCast(v);
    var view: Arr = .{};
    errdefer _ = route.mlx_array_free(view);
    try error_latch.check(route.mlx_slice(&view, block, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, @intCast(ids.len) }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return view;
}

test "fixed_ring: ensureCap and ensureSlice reuse matching capacity, grow on mismatch, and freeSlice clears slots" {
    const t = std.testing;
    try metal.requireGpu();
    const s = route.stream();
    const eng_was = route.enabled;
    route.enable();
    defer route.enabled = eng_was;
    const scope = route.enter(s);
    defer scope.end();

    var bank: [3]?Arr = @splat(null);
    defer freeSlice(&bank);

    {
        const w = core.widePhase();
        defer w.end();
        try ensureCap(&bank[0], 0, .float32, s);
        try t.expect(bank[0] == null);
        try ensureSlice(&bank, 16, .float32, s);
        const p0 = route.storePointer(bank[0].?);
        try ensureCap(&bank[0], 8, .float32, s);
        try t.expectEqual(p0, route.storePointer(bank[0].?));
        try ensureCap(&bank[0], 32, .float32, s);
        try t.expectEqual(@as(c_int, 32), route.getShape(bank[0].?)[0]);
        try ensureCap(&bank[1], 16, .bfloat16, s);
        try t.expectEqual(types.DType.bfloat16, route.arrayDtype(bank[1].?));
    }

    freeSlice(&bank);
    for (bank) |slot| try t.expect(slot == null);
}

test "fixed_ring: pickSoleSlice and keepSlice rotate sole slots and refuse null or held slots under sealed pool" {
    const t = std.testing;
    try metal.requireGpu();
    const s = route.stream();
    const eng_was = route.enabled;
    route.enable();
    defer route.enabled = eng_was;
    const scope = route.enter(s);
    defer scope.end();

    var empty: [0]?Arr = .{};
    var empty_turn: usize = 0;
    try t.expectError(error.FixedBlocksHeld, pickSoleSlice(&empty, &empty_turn, s));

    var bank: [3]?Arr = @splat(null);
    defer freeSlice(&bank);
    {
        const w = core.widePhase();
        defer w.end();
        try ensureSlice(bank[0..2], 8, .float32, s);
    }

    const src_vals = [_]f32{ 1.5, 2.5, 3.5, 4.5 };
    const src0 = route.mlx_array_new_data(&src_vals, &[_]c_int{ 2, 2 }, 2, .float32);
    try t.expect(src0.ctx != null);
    defer _ = route.mlx_array_free(src0);

    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.gatePool(prev_gate);

    var turn: usize = 0;
    var kept0: Arr = .{};
    try error_latch.check(route.mlx_array_set(&kept0, src0));
    defer _ = route.mlx_array_free(kept0);
    try keepSlice(&bank, &turn, &kept0, 1, s);
    try t.expectEqual(@as(usize, 1), turn);
    try t.expectEqualSlices(c_int, &.{ 2, 2 }, route.getShape(kept0));

    var kept1: Arr = .{};
    try error_latch.check(route.mlx_array_set(&kept1, src0));
    defer _ = route.mlx_array_free(kept1);
    try keepSlice(&bank, &turn, &kept1, 1, s);
    try t.expectEqual(@as(usize, 2), turn);

    // Slots 0 and 1 are both held; slot 2 is null and must NOT be allocated under a closed pool.
    var extra: Arr = .{};
    try error_latch.check(route.mlx_array_set(&extra, src0));
    defer _ = route.mlx_array_free(extra);
    try t.expectError(error.FixedBlocksHeld, keepSlice(&bank, &turn, &extra, 1, s));
    try t.expect(bank[2] == null);
    try t.expectError(error.FixedBlocksHeld, pickSoleSlice(&bank, &turn, s));

    // Releasing kept0 makes slot 0 sole again and reusable without touching the closed pool.
    _ = route.mlx_array_free(kept0);
    kept0 = .{ .ctx = null };
    try keepSlice(&bank, &turn, &extra, 1, s);
    try t.expectEqual(@as(usize, 1), turn);
    try error_latch.check(route.mlx_array_eval(extra));
    const got = route.data(f32, extra).?[0..4];
    try t.expectEqualSlices(f32, &src_vals, got);
}

test "fixed_ring: writeFixed, storeFixed, keepPair, keepOne validate shapes, preserve zero-size tensors, and rotate pairs" {
    const t = std.testing;
    try metal.requireGpu();
    const s = route.stream();
    const eng_was = route.enabled;
    route.enable();
    defer route.enabled = eng_was;
    const scope = route.enter(s);
    defer scope.end();

    var buf: ?Arr = null;
    defer freeOne(&buf);

    try t.expectError(error.TensorShape, writeFixed(&buf, .{ .ctx = null }, &.{ 2, 4 }, s));
    try t.expectError(error.TensorShape, storeFixed(&buf, .{ .ctx = null }, 8, s));

    const v5_data = [_]f32{1.0};
    const v5 = route.mlx_array_new_data(&v5_data, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, .float32);
    try t.expect(v5.ctx != null);
    defer _ = route.mlx_array_free(v5);
    try t.expectError(error.TensorShape, writeFixed(&buf, v5, &.{ 1, 1, 1, 1, 1 }, s));

    const v2_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const v2 = route.mlx_array_new_data(&v2_data, &[_]c_int{ 3, 2 }, 2, .float32);
    try t.expect(v2.ctx != null);
    defer _ = route.mlx_array_free(v2);
    try t.expectError(error.TensorShape, writeFixed(&buf, v2, &.{ 3, 2, 1 }, s));
    try t.expectError(error.TensorShape, writeFixed(&buf, v2, &.{ 2, 2 }, s));
    try t.expectError(error.TensorShape, writeFixed(&buf, v2, &.{ -1, 2 }, s));
    try t.expectError(error.TensorShape, storeFixed(&buf, v2, -1, s));

    {
        const w = core.widePhase();
        defer w.end();
        var z: Arr = .{};
        defer _ = route.mlx_array_free(z);
        try error_latch.check(route.mlx_zeros(&z, &[_]c_int{ 0, 2 }, 2, .float32, s));
        try writeFixed(&buf, z, &.{ 3, 2 }, s);
        try t.expect(buf != null);

        var sbuf: ?Arr = null;
        defer freeOne(&sbuf);
        const zview = try storeFixed(&sbuf, z, 8, s);
        defer _ = route.mlx_array_free(zview);
        try t.expect(sbuf != null);
        try t.expectEqualSlices(c_int, &.{ 8, 1 }, route.getShape(sbuf.?));
        try t.expectEqualSlices(c_int, &.{ 0, 2 }, route.getShape(zview));

        var sbuf0: ?Arr = null;
        defer freeOne(&sbuf0);
        const zview0 = try storeFixed(&sbuf0, z, 0, s);
        defer _ = route.mlx_array_free(zview0);
        try t.expect(sbuf0 != null);
        try t.expectEqualSlices(c_int, &.{ 0, 1 }, route.getShape(sbuf0.?));
        try t.expectEqualSlices(c_int, &.{ 0, 2 }, route.getShape(zview0));

        var z1: Arr = .{};
        defer _ = route.mlx_array_free(z1);
        try error_latch.check(route.mlx_zeros(&z1, &[_]c_int{ 0, 1 }, 2, .float32, s));
        const zview1 = try storeFixed(&sbuf, z1, 8, s);
        defer _ = route.mlx_array_free(zview1);
        try t.expectEqualSlices(c_int, &.{ 0, 1 }, route.getShape(zview1));

        var pair: [2]?Arr = .{ null, null };
        defer freeSlice(&pair);
        try ensureSlice(&pair, 8, .float32, s);
        var pturn: u1 = 0;

        var a0: Arr = .{};
        try error_latch.check(route.mlx_array_set(&a0, v2));
        defer _ = route.mlx_array_free(a0);
        try keepPair(&pair, &pturn, &a0, 6, s);
        try t.expectEqual(@as(u1, 1), pturn);

        var a1: Arr = .{};
        try error_latch.check(route.mlx_array_set(&a1, v2));
        defer _ = route.mlx_array_free(a1);
        try keepPair(&pair, &pturn, &a1, 6, s);
        try t.expectEqual(@as(u1, 0), pturn);

        var a2: Arr = .{};
        try error_latch.check(route.mlx_array_set(&a2, v2));
        defer _ = route.mlx_array_free(a2);
        try t.expectError(error.FixedBlocksHeld, keepPair(&pair, &pturn, &a2, 6, s));

        var single: ?Arr = null;
        defer freeOne(&single);
        try ensureCap(&single, 8, .float32, s);
        try keepOne(&single, &a2, 6, s);
        try error_latch.check(route.mlx_array_eval(a2));
        try t.expectEqualSlices(f32, &v2_data, route.data(f32, a2).?[0..6]);
    }
}
