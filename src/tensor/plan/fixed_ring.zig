//! Shared Cooler fixed-ring buffer ownership, sole-slot selection, and in-place retention primitives
//! across static-bill architectures and sample/cache arenas.
//!
//! All live outputs that must outlive `core.endNarrow()` / `core.endWide()` copy into pre-allocated
//! ring owners outside the scratch arena so no arena allocation escapes and sealed pools receive zero asks.
const std = @import("std");
const mlx = @import("../../mlx.zig");
const core = @import("../core.zig");
const mlx_pages = @import("../../mlx_pages.zig");
const plan = @import("plan_api.zig");
const expectError = @import("../../test_expect.zig").expectError;

const Arr = mlx.mlx_array;

/// Frees `slot.*` if present and resets it to `null`.
pub fn freeOne(slot: *?Arr) void {
    if (slot.*) |a| {
        _ = mlx.mlx_array_free(a);
        slot.* = null;
    }
}

/// Frees every non-null handle in `blocks` and resets each entry to `null`.
pub fn freeSlice(blocks: []?Arr) void {
    for (blocks) |*b| freeOne(b);
}

/// Ensures `slot.*` holds a flat `[>= cap, 1]` ring buffer of `dtype`, reusing an existing owner when
/// shape and dtype already cover `cap`. No-op when `cap <= 0`.
pub fn ensureCap(slot: *?Arr, cap: c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    if (cap <= 0) return;
    const fits = if (slot.*) |b| blk: {
        const sh = mlx.getShape(b);
        break :blk mlx.mlx_array_dtype(b) == dtype and sh.len == 2 and sh[1] == 1 and sh[0] >= cap;
    } else false;
    if (fits) return;
    if (plan.fixedWriteAction(mlx.engine.isStream(s), plan.arenaActive(), false, true) == .refuse_missing_in_arena) {
        core.setRefusal("fixed_ring.ensureCap: fixed block missing or undersized during an arena execution");
        return error.FixedBlocksHeld;
    }
    if (slot.*) |b| {
        _ = mlx.mlx_array_free(b);
        slot.* = null;
    }
    slot.* = (try mlx_pages.ringBuffer(&.{ cap, 1 }, dtype, s)).array;
}

/// Ensures every slot in `slots` holds a flat `[>= cap, 1]` ring buffer of `dtype`.
pub fn ensureSlice(slots: []?Arr, cap: c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    for (slots) |*slot| try ensureCap(slot, cap, dtype, s);
}

/// Ensures `slot.*` holds a ring buffer with exact `shape` and `dtype`, reusing an existing owner when
/// both already match.
pub fn ensureShape(slot: *?Arr, shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    const fits = if (slot.*) |b|
        mlx.mlx_array_dtype(b) == dtype and std.mem.eql(c_int, mlx.getShape(b), shape)
    else
        false;
    if (fits) return;
    if (plan.fixedWriteAction(mlx.engine.isStream(s), plan.arenaActive(), false, true) == .refuse_missing_in_arena) {
        core.setRefusal("fixed_ring.ensureShape: fixed block missing or mismatched during an arena execution");
        return error.FixedBlocksHeld;
    }
    if (slot.*) |b| {
        _ = mlx.mlx_array_free(b);
        slot.* = null;
    }
    slot.* = (try mlx_pages.ringBuffer(shape, dtype, s)).array;
}

/// Ensures every slot in `slots` holds a ring buffer with exact `shape` and `dtype`.
pub fn ensureShapeSlice(slots: []?Arr, shape: []const c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    for (slots) |*slot| try ensureShape(slot, shape, dtype, s);
}

fn headRows(buf: Arr, rows: usize, s: mlx.mlx_stream) !Arr {
    const sh = mlx.getShape(buf);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(rows), sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return out;
}

/// Writes `value` over the fixed ring owner `buf` starting at origin 0 in place. Allocates or replaces
/// `buf.*` with a ring buffer of shape `full` (and `value`'s dtype) only when missing or mismatched.
pub fn writeFixed(buf: *?Arr, value: Arr, full: []const c_int, s: mlx.mlx_stream) !void {
    if (value.ctx == null) return error.TensorShape;
    const sh = mlx.getShape(value);
    const start: [4]c_int = @splat(0);
    if (sh.len != full.len or sh.len > start.len) return error.TensorShape;
    for (sh, full) |d, f| {
        if (d < 0 or f < 0 or d > f) return error.TensorShape;
    }
    const dt = mlx.mlx_array_dtype(value);
    try ensureShape(buf, full, dt, s);
    if (mlx.mlx_array_size(value) == 0) return;
    const is_cooler = mlx.engine.isStream(s);
    if (is_cooler and plan.arenaActive()) {
        const b = buf.*.?;
        const is_sole = try mlx.engine.sole(b);
        if (plan.fixedWriteAction(true, true, true, is_sole) == .refuse_held) {
            core.setRefusal("fixed_ring.writeFixed: fixed block is held by another live view during an arena execution");
            return error.FixedBlocksHeld;
        }
    }
    const next = blk: {
        var up = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(up);
        break :blk try mlx_pages.InPlace.adopt(buf.*.?, .ring).write(&up, value, start[0..sh.len], sh, s);
    };
    _ = mlx.mlx_array_free(buf.*.?);
    buf.* = next.array;
    // The block holds the write from here: on a failed settle during an arena execution,
    // drop any unsettled pending update so the persistent slot never retains an arena ref.
    next.landed(s) catch |e| {
        if (is_cooler and plan.arenaActive()) mlx.engine.dropPending(next.array);
        return e;
    };
}

/// Copies `value` into the first `size(value)` elements of flat `[>= cap_elems, 1]` ring owner `buf`
/// and returns a zero-copy view reshaped to `value`'s exact shape.
pub fn storeFixed(buf: *?Arr, value: Arr, cap_elems: c_int, s: mlx.mlx_stream) !Arr {
    if (value.ctx == null or cap_elems < 0) return error.TensorShape;
    const sh = mlx.getShape(value);
    const n_usize = mlx.mlx_array_size(value);
    if (n_usize > std.math.maxInt(c_int)) return error.TensorShape;
    const n: c_int = @intCast(n_usize);
    const target_cap = @max(cap_elems, n);
    const dt = mlx.mlx_array_dtype(value);
    const is_cooler = mlx.engine.isStream(s);
    const arena_on = plan.arenaActive();
    const fits = if (buf.*) |b| blk: {
        const bsh = mlx.getShape(b);
        break :blk mlx.mlx_array_dtype(b) == dt and bsh.len == 2 and bsh[1] == 1 and bsh[0] >= target_cap;
    } else false;
    const is_sole = if (fits and n > 0 and is_cooler and arena_on) blk: {
        const b = buf.*.?;
        break :blk try mlx.engine.sole(b);
    } else true;
    switch (plan.fixedWriteAction(is_cooler, arena_on, fits, is_sole)) {
        .refuse_missing_in_arena => {
            core.setRefusal("fixed_ring.storeFixed: fixed block missing or undersized during an arena execution");
            return error.FixedBlocksHeld;
        },
        .refuse_held => {
            core.setRefusal("fixed_ring.storeFixed: fixed block is held by another live view during an arena execution");
            return error.FixedBlocksHeld;
        },
        .allocate => {
            if (buf.*) |b| {
                _ = mlx.mlx_array_free(b);
                buf.* = null;
            }
        },
        .in_place => {},
    }
    const actual_cap = if (buf.*) |b| mlx.getShape(b)[0] else target_cap;
    if (n == 0) {
        if (buf.* == null) buf.* = (try mlx_pages.ringBuffer(&.{ actual_cap, 1 }, dt, s)).array;
        const head = try headRows(buf.*.?, 0, s);
        if (sh.len == 2 and sh[1] == 1) return head;
        defer _ = mlx.mlx_array_free(head);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_reshape(&out, head, sh.ptr, sh.len, s));
        return out;
    }
    var cont = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cont);
    try mlx.check(mlx.mlx_contiguous(&cont, value, false, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, cont, &[_]c_int{ n, 1 }, 2, s));
    try writeFixed(buf, flat, &.{ actual_cap, 1 }, s);
    const head = try headRows(buf.*.?, @intCast(n), s);
    if (sh.len == 2 and sh[1] == 1) return head;
    defer _ = mlx.mlx_array_free(head);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, head, sh.ptr, sh.len, s));
    return out;
}

/// Picks a sole slot in ring order from `blocks` starting at `turn_ptr.*`. Under a closed Cooler pool
/// (`core.poolGate() != .open`), `null` slots are skipped and `error.FixedBlocksHeld` is returned when
/// every pre-allocated slot is held by live external views.
pub fn pickSoleSlice(blocks: []?Arr, turn_ptr: *usize, s: mlx.mlx_stream) !usize {
    const n = blocks.len;
    if (n == 0) return error.FixedBlocksHeld;
    const first = turn_ptr.* % n;
    if (mlx.engine.isStream(s)) {
        for (0..n) |off| {
            const idx = (first + off) % n;
            const b = blocks[idx] orelse continue;
            if (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) {
                turn_ptr.* = (idx + 1) % n;
                return idx;
            }
        }
        if (plan.fixedRingAllowsNull(core.poolGate() == .open, plan.arenaActive(), true)) {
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
/// Cooler pool is sealed or a transient D97 arena is active).
pub fn pickSolePair(blocks: *[2]?Arr, turn_ptr: *u1, s: mlx.mlx_stream, refuse_when_held: bool) !u1 {
    const first = turn_ptr.*;
    if (mlx.engine.isStream(s)) {
        const allow_null = plan.fixedRingAllowsNull(core.poolGate() == .open, plan.arenaActive(), refuse_when_held);
        for ([2]u1{ first, first ^ 1 }) |idx| {
            const b = blocks[idx] orelse {
                if (!allow_null) continue;
                turn_ptr.* = idx ^ 1;
                return idx;
            };
            if (!mlx.engine.isOurs(b) or try mlx.engine.sole(b)) {
                turn_ptr.* = idx ^ 1;
                return idx;
            }
        }
        if (refuse_when_held or plan.arenaActive()) return error.FixedBlocksHeld;
    }
    turn_ptr.* = first ^ 1;
    return first;
}

/// Writes `value` into whichever slot of `blocks` is sole, returning a view reshaped to `value`'s shape.
pub fn storeFixedPair(blocks: *[2]?Arr, turn_ptr: *u1, value: Arr, cap_elems: c_int, s: mlx.mlx_stream) !Arr {
    const turn = try pickSolePair(blocks, turn_ptr, s, true);
    return storeFixed(&blocks[turn], value, cap_elems, s);
}

/// Copies a live transient tensor into a sole slot of a multi-slot fixed ring bank so it outlives
/// `endNarrow`/`endWide`, replacing `arr.*` with the fixed view and freeing the transient handle.
pub fn keepSlice(blocks: []?Arr, turn_ptr: *usize, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    if (arr.ctx == null) return;
    if (!mlx.engine.isStream(s) or !mlx.engine.isOurs(arr.*)) return;
    const n = std.math.cast(c_int, mlx.mlx_array_size(arr.*)) orelse return error.TensorShape;
    const idx = try pickSoleSlice(blocks, turn_ptr, s);
    const cur_cap = if (blocks[idx]) |b| mlx.getShape(b)[0] else @max(min_cap, n);
    const fixed = try storeFixed(&blocks[idx], arr.*, @max(cur_cap, @max(min_cap, n)), s);
    _ = mlx.mlx_array_free(arr.*);
    arr.* = fixed;
}

/// Copies a live transient tensor into a sole slot of a 2-slot fixed ring pair, replacing `arr.*` with
/// the fixed view and freeing the transient handle.
pub fn keepPair(blocks: *[2]?Arr, turn_ptr: *u1, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    if (arr.ctx == null) return;
    if (!mlx.engine.isStream(s) or !mlx.engine.isOurs(arr.*)) return;
    const n = std.math.cast(c_int, mlx.mlx_array_size(arr.*)) orelse return error.TensorShape;
    const cap: c_int = @max(min_cap, n);
    const fixed = try storeFixedPair(blocks, turn_ptr, arr.*, cap, s);
    _ = mlx.mlx_array_free(arr.*);
    arr.* = fixed;
}

/// Copies a live transient tensor into a single pre-allocated fixed ring slot, replacing `arr.*` with
/// the fixed view and freeing the transient handle.
pub fn keepOne(slot: *?Arr, arr: *Arr, min_cap: c_int, s: mlx.mlx_stream) !void {
    if (arr.ctx == null) return;
    if (!mlx.engine.isStream(s) or !mlx.engine.isOurs(arr.*)) return;
    const n = std.math.cast(c_int, mlx.mlx_array_size(arr.*)) orelse return error.TensorShape;
    const cap: c_int = @max(min_cap, n);
    const fixed = try storeFixed(slot, arr.*, cap, s);
    _ = mlx.mlx_array_free(arr.*);
    arr.* = fixed;
}

/// Writes rows `[start, stop)` of `joined` (`[total_rows, vocab]`) into the next sole logits block of
/// `blocks` (`[rows, vocab]`) and returns a `[1, stop - start, vocab]` view.
pub fn writeGroupBlock(blocks: *[2]?Arr, turn_ptr: *u1, joined: Arr, start: c_int, stop: c_int, rows: c_int, s: mlx.mlx_stream) !Arr {
    const vocab: c_int = mlx.getShape(joined)[1];
    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    try mlx.check(mlx.mlx_slice(&row, joined, &[_]c_int{ start, 0 }, 2, &[_]c_int{ stop, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
    const turn = try pickSolePair(blocks, turn_ptr, s, plan.planned());
    const block = &blocks[turn];
    try writeFixed(block, row, &.{ rows, vocab }, s);
    var view = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, block.*.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ stop - start, vocab }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const shape = [3]c_int{ 1, stop - start, vocab };
    try mlx.check(mlx.mlx_reshape(&out, view, &shape, 3, s));
    return out;
}

/// Copies `ids` (`i32` slice) as `u32` into pre-allocated `[1, max_rows]` u32 ring block `block` in place
/// and returns a `[1, ids.len]` zero-copy slice view.
pub fn idsInputU32(block: Arr, ids: []const i32, s: mlx.mlx_stream) !Arr {
    const host = std.mem.bytesAsSlice(u32, try mlx.engine.hostWritable(block));
    for (host[0..ids.len], ids) |*d, v| d.* = @bitCast(v);
    var view = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(view);
    try mlx.check(mlx.mlx_slice(&view, block, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, @intCast(ids.len) }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return view;
}

test "fixed_ring: ensureCap and ensureSlice reuse matching capacity, grow on mismatch, and freeSlice clears slots" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var bank: [3]?Arr = @splat(null);
    defer freeSlice(&bank);

    {
        const w = core.widePhase();
        defer w.end();
        try ensureCap(&bank[0], 0, .float32, s);
        try t.expect(bank[0] == null);
        try ensureSlice(&bank, 16, .float32, s);
        const p0 = mlx.engine.storePointer(bank[0].?);
        try ensureCap(&bank[0], 8, .float32, s);
        try t.expectEqual(p0, mlx.engine.storePointer(bank[0].?));
        try ensureCap(&bank[0], 32, .float32, s);
        try t.expectEqual(@as(c_int, 32), mlx.getShape(bank[0].?)[0]);
        try ensureCap(&bank[1], 16, .bfloat16, s);
        try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(bank[1].?));
    }

    freeSlice(&bank);
    for (bank) |slot| try t.expect(slot == null);
}

test "fixed_ring: pickSoleSlice and keepSlice rotate sole slots and refuse null or held slots under sealed pool" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var empty: [0]?Arr = .{};
    var empty_turn: usize = 0;
    try expectError(error.FixedBlocksHeld, pickSoleSlice(&empty, &empty_turn, s));

    var bank: [3]?Arr = @splat(null);
    defer freeSlice(&bank);
    {
        const w = core.widePhase();
        defer w.end();
        try ensureSlice(bank[0..2], 8, .float32, s);
    }

    const src_vals = [_]f32{ 1.5, 2.5, 3.5, 4.5 };
    const src0 = try mlx.newData(&src_vals, &[_]c_int{ 2, 2 }, .float32);
    defer _ = mlx.mlx_array_free(src0);

    const prev_gate = core.poolGate();
    try core.closePool(.refuse);
    defer core.gatePool(prev_gate);

    var turn: usize = 0;
    var kept0 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&kept0, src0));
    defer _ = mlx.mlx_array_free(kept0);
    try keepSlice(&bank, &turn, &kept0, 1, s);
    try t.expectEqual(@as(usize, 1), turn);
    try t.expectEqualSlices(c_int, &.{ 2, 2 }, mlx.getShape(kept0));

    var kept1 = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&kept1, src0));
    defer _ = mlx.mlx_array_free(kept1);
    try keepSlice(&bank, &turn, &kept1, 1, s);
    try t.expectEqual(@as(usize, 2), turn);

    // Slots 0 and 1 are both held; slot 2 is null and must NOT be allocated under a closed pool.
    var extra = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_array_set(&extra, src0));
    defer _ = mlx.mlx_array_free(extra);
    try expectError(error.FixedBlocksHeld, keepSlice(&bank, &turn, &extra, 1, s));
    try t.expect(bank[2] == null);
    try expectError(error.FixedBlocksHeld, pickSoleSlice(&bank, &turn, s));

    // Releasing kept0 makes slot 0 sole again and reusable without touching the closed pool.
    _ = mlx.mlx_array_free(kept0);
    kept0 = .{ .ctx = null };
    try keepSlice(&bank, &turn, &extra, 1, s);
    try t.expectEqual(@as(usize, 1), turn);
    try mlx.check(mlx.mlx_array_eval(extra));
    const got = mlx.mlx_array_data_float32(extra).?[0..4];
    try t.expectEqualSlices(f32, &src_vals, got);
}

test "fixed_ring: writeFixed, storeFixed, keepPair, keepOne validate shapes, preserve zero-size tensors, and rotate pairs" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    var buf: ?Arr = null;
    defer freeOne(&buf);

    try expectError(error.TensorShape, writeFixed(&buf, .{ .ctx = null }, &.{ 2, 4 }, s));
    try expectError(error.TensorShape, storeFixed(&buf, .{ .ctx = null }, 8, s));

    const v5_data = [_]f32{1.0};
    const v5 = try mlx.newData(&v5_data, &[_]c_int{ 1, 1, 1, 1, 1 }, .float32);
    defer _ = mlx.mlx_array_free(v5);
    try expectError(error.TensorShape, writeFixed(&buf, v5, &.{ 1, 1, 1, 1, 1 }, s));

    const v2_data = [_]f32{ 1, 2, 3, 4, 5, 6 };
    const v2 = try mlx.newData(&v2_data, &[_]c_int{ 3, 2 }, .float32);
    defer _ = mlx.mlx_array_free(v2);
    try expectError(error.TensorShape, writeFixed(&buf, v2, &.{ 3, 2, 1 }, s));
    try expectError(error.TensorShape, writeFixed(&buf, v2, &.{ 2, 2 }, s));
    try expectError(error.TensorShape, writeFixed(&buf, v2, &.{ -1, 2 }, s));
    try expectError(error.TensorShape, storeFixed(&buf, v2, -1, s));

    {
        const w = core.widePhase();
        defer w.end();
        var z = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z);
        try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ 0, 2 }, 2, .float32, s));
        try writeFixed(&buf, z, &.{ 3, 2 }, s);
        try t.expect(buf != null);

        var sbuf: ?Arr = null;
        defer freeOne(&sbuf);
        const zview = try storeFixed(&sbuf, z, 8, s);
        defer _ = mlx.mlx_array_free(zview);
        try t.expect(sbuf != null);
        try t.expectEqualSlices(c_int, &.{ 8, 1 }, mlx.getShape(sbuf.?));
        try t.expectEqualSlices(c_int, &.{ 0, 2 }, mlx.getShape(zview));

        var sbuf0: ?Arr = null;
        defer freeOne(&sbuf0);
        const zview0 = try storeFixed(&sbuf0, z, 0, s);
        defer _ = mlx.mlx_array_free(zview0);
        try t.expect(sbuf0 != null);
        try t.expectEqualSlices(c_int, &.{ 0, 1 }, mlx.getShape(sbuf0.?));
        try t.expectEqualSlices(c_int, &.{ 0, 2 }, mlx.getShape(zview0));

        var z1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z1);
        try mlx.check(mlx.mlx_zeros(&z1, &[_]c_int{ 0, 1 }, 2, .float32, s));
        const zview1 = try storeFixed(&sbuf, z1, 8, s);
        defer _ = mlx.mlx_array_free(zview1);
        try t.expectEqualSlices(c_int, &.{ 0, 1 }, mlx.getShape(zview1));

        var pair: [2]?Arr = .{ null, null };
        defer freeSlice(&pair);
        try ensureSlice(&pair, 8, .float32, s);
        var pturn: u1 = 0;

        var a0 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&a0, v2));
        defer _ = mlx.mlx_array_free(a0);
        try keepPair(&pair, &pturn, &a0, 6, s);
        try t.expectEqual(@as(u1, 1), pturn);

        var a1 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&a1, v2));
        defer _ = mlx.mlx_array_free(a1);
        try keepPair(&pair, &pturn, &a1, 6, s);
        try t.expectEqual(@as(u1, 0), pturn);

        var a2 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&a2, v2));
        defer _ = mlx.mlx_array_free(a2);
        try expectError(error.FixedBlocksHeld, keepPair(&pair, &pturn, &a2, 6, s));

        var single: ?Arr = null;
        defer freeOne(&single);
        try ensureCap(&single, 8, .float32, s);
        try keepOne(&single, &a2, 6, s);
        try mlx.check(mlx.mlx_array_eval(a2));
        try t.expectEqualSlices(f32, &v2_data, mlx.mlx_array_data_float32(a2).?[0..6]);
    }
}

test "fixed_ring: writeFixed, storeFixed, keepOne, ensureCap, ensureShape refuse held or missing slots inside active arena without PlanEscape or poisoning" {
    const t = std.testing;
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    var single: ?Arr = null;
    defer freeOne(&single);
    var shape_slot: ?Arr = null;
    defer freeOne(&shape_slot);
    var partial_bank: [2]?Arr = .{ null, null };
    defer freeSlice(&partial_bank);
    {
        const w = core.widePhase();
        defer w.end();
        try ensureCap(&single, 8, .float32, s);
        try ensureShape(&shape_slot, &.{ 2, 2 }, .float32, s);
        try ensureCap(&partial_bank[0], 8, .float32, s);
    }
    const single_ptr0 = mlx.engine.storePointer(single.?);
    const shape_ptr0 = mlx.engine.storePointer(shape_slot.?);

    // Pin external views on `single`, `shape_slot`, and `partial_bank[0]`.
    var held_single = mlx.mlx_array_new();
    defer if (held_single.ctx != null) {
        _ = mlx.mlx_array_free(held_single);
    };
    var held_shape = mlx.mlx_array_new();
    defer if (held_shape.ctx != null) {
        _ = mlx.mlx_array_free(held_shape);
    };
    var held_bank0 = mlx.mlx_array_new();
    defer if (held_bank0.ctx != null) {
        _ = mlx.mlx_array_free(held_bank0);
    };
    try mlx.check(mlx.mlx_slice(&held_single, single.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 4, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try mlx.check(mlx.mlx_slice(&held_shape, shape_slot.?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 1, 2 }, 2, &[_]c_int{ 1, 1 }, 2, s));
    try mlx.check(mlx.mlx_slice(&held_bank0, partial_bank[0].?, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 4, 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));

    // Inside an active wide arena (even with an open pool gate), every held / missing / undersized /
    // mismatched fixed-ring write MUST refuse with `FixedBlocksHeld` WITHOUT mutating owners or
    // escaping any transient arena store (`endWide()` must succeed with 0 escaped stores!).
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const vals = [_]f32{ 10, 20, 30, 40 };
            var src = try mlx.newData(&vals, &[_]c_int{ 2, 2 }, .float32);
            defer _ = mlx.mlx_array_free(src);

            try expectError(error.FixedBlocksHeld, keepOne(&single, &src, 4, s));
            try expectError(error.FixedBlocksHeld, storeFixed(&single, src, 4, s));
            try expectError(error.FixedBlocksHeld, writeFixed(&shape_slot, src, &.{ 2, 2 }, s));

            // Null, undersized, and dtype-mismatched slots must refuse without clobbering existing owners.
            var empty_slot: ?Arr = null;
            defer freeOne(&empty_slot);
            try expectError(error.FixedBlocksHeld, ensureCap(&empty_slot, 8, .float32, s));
            try t.expect(empty_slot == null);
            try expectError(error.FixedBlocksHeld, ensureShape(&empty_slot, &.{ 2, 2 }, .float32, s));
            try t.expect(empty_slot == null);
            try expectError(error.FixedBlocksHeld, ensureCap(&single, 16, .float32, s));
            try expectError(error.FixedBlocksHeld, ensureCap(&single, 4, .bfloat16, s));
            try expectError(error.FixedBlocksHeld, ensureShape(&shape_slot, &.{ 4, 2 }, .float32, s));
            try expectError(error.FixedBlocksHeld, storeFixed(&empty_slot, src, 4, s));
            try t.expect(empty_slot == null);
            try expectError(error.FixedBlocksHeld, storeFixed(&single, src, 16, s));

            // Even with an open pool gate, pickSoleSlice / pickSolePair must never select null slots inside an arena.
            var bank_turn: usize = 0;
            var pair_turn: u1 = 0;
            try expectError(error.FixedBlocksHeld, pickSoleSlice(&partial_bank, &bank_turn, s));
            try expectError(error.FixedBlocksHeld, pickSolePair(&partial_bank, &pair_turn, s, false));
            try t.expect(partial_bank[1] == null);

            // Backing owners are completely intact (never replaced by transient arena stores).
            try t.expectEqual(single_ptr0, mlx.engine.storePointer(single.?));
            try t.expectEqual(shape_ptr0, mlx.engine.storePointer(shape_slot.?));

            // A non-donatable MLX array in a fixed slot must also refuse (never bypass sole() and CoW onto the arena).
            var mlx_slot: ?Arr = blk: {
                const makers = mlx.engine.makers(false);
                defer makers.end();
                break :blk try mlx.newData(&vals, &.{ 2, 2 }, .float32);
            };
            defer freeOne(&mlx_slot);
            var mlx_view = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mlx_view);
            try mlx.check(mlx.mlx_array_set(&mlx_view, mlx_slot.?));
            try t.expect(!mlx.engine.isOurs(mlx_slot.?));
            try expectError(error.FixedBlocksHeld, writeFixed(&mlx_slot, src, &.{ 2, 2 }, s));
            try t.expect(!mlx.engine.isOurs(mlx_slot.?));
            _ = core.takeRefusal();
        }
        try core.endWide();
    }

    // Release the held views and verify the next wide execution writes in place cleanly (no poison / no panic).
    _ = mlx.mlx_array_free(held_single);
    held_single = .{ .ctx = null };
    _ = mlx.mlx_array_free(held_shape);
    held_shape = .{ .ctx = null };
    _ = mlx.mlx_array_free(held_bank0);
    held_bank0 = .{ .ctx = null };

    const vals2 = [_]f32{ 5, 6, 7, 8 };
    const out_view = blk: {
        try core.beginWide();
        errdefer core.abortWide();
        var src2 = try mlx.newData(&vals2, &[_]c_int{ 2, 2 }, .float32);
        errdefer _ = mlx.mlx_array_free(src2);
        try writeFixed(&shape_slot, src2, &.{ 2, 2 }, s);
        try keepOne(&single, &src2, 4, s);
        try core.endWide();
        break :blk src2;
    };
    defer _ = mlx.mlx_array_free(out_view);
    try t.expectEqual(single_ptr0, mlx.engine.storePointer(single.?));
    try t.expectEqual(shape_ptr0, mlx.engine.storePointer(shape_slot.?));
    try mlx.check(mlx.mlx_array_eval(out_view));
    try t.expectEqualSlices(f32, &vals2, mlx.mlx_array_data_float32(out_view).?[0..4]);
    try mlx.check(mlx.mlx_array_eval(shape_slot.?));
    try t.expectEqualSlices(f32, &vals2, mlx.mlx_array_data_float32(shape_slot.?).?[0..4]);
}

test "fixed_ring.writeFixed and encode_media.writeRows drop unsettled pending refs on failed landed inside arena" {
    const t = std.testing;
    try mlx.requireGpu();
    const encode_media = @import("encode_media.zig");
    const s = mlx.engine.stream();
    const eng_was = mlx.engine.enabled;
    mlx.engine.enable();
    defer mlx.engine.enabled = eng_was;
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    // Create an escaped arena array from a deliberately aborted wide arena to force `next.landed(s)` to fail.
    const escaped_src: Arr = blk: {
        try core.beginWide();
        const vals = [_]f32{ 1, 2, 3, 4 };
        const arr = try mlx.newData(&vals, &[_]c_int{ 2, 2 }, .float32);
        core.abortWide();
        break :blk arr;
    };
    defer _ = mlx.mlx_array_free(escaped_src);

    var slot: ?Arr = null;
    defer freeOne(&slot);
    var media: Arr = .{ .ctx = null };
    defer if (media.ctx != null) {
        _ = mlx.mlx_array_free(media);
    };
    {
        const w = core.widePhase();
        defer w.end();
        try ensureShape(&slot, &.{ 2, 2 }, .float32, s);
        media = (try mlx_pages.ringBuffer(&.{ 1, 2, 2 }, .float32, s)).array;
    }
    const slot_ptr0 = mlx.engine.storePointer(slot.?);
    const media_ptr0 = mlx.engine.storePointer(media);
    var media_alias = mlx.mlx_array_new();
    defer if (media_alias.ctx != null) {
        _ = mlx.mlx_array_free(media_alias);
    };
    try mlx.check(mlx.mlx_array_set(&media_alias, media));

    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            // 1. writeFixed passes sole() check, then next.landed(s) fails on escaped_src: pending must be dropped.
            try expectError(error.PlanEscape, writeFixed(&slot, escaped_src, &.{ 2, 2 }, s));
            _ = core.takeRefusal();
            try t.expect(slot != null);
            try t.expectEqual(slot_ptr0, mlx.engine.storePointer(slot.?));

            // 2. encode_media.writeRows on non-sole media inside active arena refuses without leaving pending arena ref.
            const rvals = [_]f32{ 9, 8, 7, 6 };
            const rows = try mlx.newData(&rvals, &[_]c_int{ 1, 2, 2 }, .float32);
            defer _ = mlx.mlx_array_free(rows);
            try expectError(error.PlanEscape, encode_media.writeRows(&media, 0, rows, 2, s));
            _ = core.takeRefusal();
            try t.expectEqual(media_ptr0, mlx.engine.storePointer(media));
        }
        try core.endWide();
    }

    // Both persistent buffers remain clean and writable in subsequent executions.
    _ = mlx.mlx_array_free(media_alias);
    media_alias = .{ .ctx = null };
    const good_vals = [_]f32{ 11, 12, 13, 14 };
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const good = try mlx.newData(&good_vals, &[_]c_int{ 2, 2 }, .float32);
            defer _ = mlx.mlx_array_free(good);
            try writeFixed(&slot, good, &.{ 2, 2 }, s);
            const good3 = try mlx.newData(&good_vals, &[_]c_int{ 1, 2, 2 }, .float32);
            defer _ = mlx.mlx_array_free(good3);
            try encode_media.writeRows(&media, 0, good3, 2, s);
        }
        try core.endWide();
    }
    try mlx.check(mlx.mlx_array_eval(slot.?));
    try t.expectEqualSlices(f32, &good_vals, mlx.mlx_array_data_float32(slot.?).?[0..4]);
    try mlx.check(mlx.mlx_array_eval(media));
    try t.expectEqualSlices(f32, &good_vals, mlx.mlx_array_data_float32(media).?[0..4]);
}
