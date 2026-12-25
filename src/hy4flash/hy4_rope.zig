//! Hy4's rope in one launch: the leading dims of each row copied, the trailing `rope` dims rotated in consecutive pairs,
//! in place of `fwd.ropeScaled`'s slice, MLX's rope over a contiguous copy of the tail and the concat. Each rotated pair
//! is MLX's `rope_single` / `rope` arithmetic (`rope.metal`: `inv_freq = exp2(-(i / half) · log2 θ)`, the position
//! times the scale, `fast::cos` and `fast::sin`, the same two products and sum), so a row is the chain's bytes; the
//! output is written at the dtype a caller casts it to next.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const Rotary = @import("hy4_forward_types.zig").Rotary;
const kcfg = @import("hy4_row.zig");

const msl = @import("msl.zig").rope;
pub const source = msl.source;

var kernel: ?api.Kernel = null;

fn getKernel() !api.Kernel {
    if (kernel) |k| return k;
    // The input is read through its strides: a view (a slice of the latent projection, a transposed query) is no copy.
    // The row count is the grid's, never a template value: a chunk of any width takes the pipeline warmed once.
    const k = try api.createKernel("sushi_hy4_rope_tail", &.{ "x", "pos", "thw" }, &.{"out"}, source, "", false, false);
    kernel = k;
    return k;
}

/// Whether `tail` takes `x` [A, T, D] f32: a GPU stream and an even rope width within the row.
pub fn applies(s: api.Stream, x: Arr, rope_dims: c_int) bool {
    const sh = api.getShape(x);
    const dt = api.dtype(x);
    return api.streamIsGpu(s) and sh.len == 3 and (dt == .float32 or dt == .bfloat16) and @rem(rope_dims, 2) == 0 and
        rope_dims > 0 and rope_dims <= sh[2];
}

const Key = struct { a: c_int, t: c_int, nope: c_int, half: c_int, in_dt: api.Dtype, out_dt: api.Dtype, base: c_int, scale: c_int, row_major: bool = false, per_row: bool = false };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const out_sh = if (k.row_major) [3]c_int{ k.t, k.a, k.nope + 2 * k.half } else [3]c_int{ k.a, k.t, k.nope + 2 * k.half };
    try cfg.addOutput(&out_sh, k.out_dt);
    const width = k.nope + k.half;
    cfg.grid = .{ width, k.t, k.a };
    cfg.group = .{ @min(width, 256), 1, 1 };
    try cfg.addTemplate("T", .{ .dtype = k.in_dt });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    try cfg.addTemplate("NOPE", .{ .int = k.nope });
    try cfg.addTemplate("HALF", .{ .int = k.half });
    try cfg.addTemplate("BASE", .{ .int = k.base });
    try cfg.addTemplate("SCALE", .{ .int = k.scale });
    try cfg.addTemplate("ROW_MAJOR", .{ .boolean = k.row_major });
    try cfg.addTemplate("PER_ROW", .{ .boolean = k.per_row });
    return cfg;
}

/// `x` [A, T, D] with its trailing `rope_dims` rotated, row t at position `(pos0 + t) · step`, as `out_dt` [A, T, D]
/// (contiguous). The caller frees the result.
pub fn tail(s: api.Stream, x: Arr, rope_dims: c_int, theta: f32, pos0: c_int, step: c_int, out_dt: api.Dtype) !Arr {
    return mapped(s, x, rope_dims, theta, pos0, step, out_dt, false, .{});
}

/// `tail` over rows laid out row-major [T, H, d] (each row's heads together), in `out_dt`.
pub fn tailRows(s: api.Stream, x: Arr, rope_dims: c_int, theta: f32, pos0: c_int, step: c_int, out_dt: api.Dtype) !Arr {
    return mapped(s, x, rope_dims, theta, pos0, step, out_dt, true, .{});
}

pub fn mapped(s: api.Stream, x: Arr, rope_dims: c_int, theta: f32, pos0: c_int, step: c_int, out_dt: api.Dtype, row_major: bool, rotary: Rotary) !Arr {
    const pv = [_]i32{ pos0, rotary.total(), rotary.delta };
    return tailWith(s, x, rope_dims, theta, &pv, step, out_dt, row_major, false, rotary.table);
}

/// `tail` with row `t` rotated at its own `positions[t] · step`, as `out_dt` [A, T, D] (contiguous).
pub fn tailPerRow(s: api.Stream, x: Arr, rope_dims: c_int, theta: f32, positions: []const c_int, step: c_int, out_dt: api.Dtype) !Arr {
    return tailWith(s, x, rope_dims, theta, positions, step, out_dt, false, true, null);
}

/// `tailPerRow` laid out row-major [T, A, D], in `out_dt`.
pub fn tailRowsPerRow(s: api.Stream, x: Arr, rope_dims: c_int, theta: f32, positions: []const c_int, step: c_int, out_dt: api.Dtype) !Arr {
    return tailWith(s, x, rope_dims, theta, positions, step, out_dt, true, true, null);
}

fn tailWith(_: api.Stream, x: Arr, rope_dims: c_int, theta: f32, positions: []const c_int, step: c_int, out_dt: api.Dtype, row_major: bool, per_row: bool, table: ?Arr) !Arr {
    const sh = api.getShape(x);
    if (per_row and positions.len != @as(usize, @intCast(sh[1]))) return error.Hy4RowsPositionsLen;
    const half = @divExact(rope_dims, 2);
    const k = try getKernel();
    // The base and scale as MLX's rope takes them (log2 θ in f32, the step as a float), as the bits of template ints.
    const cfg = try cfgs.get(.{ .a = sh[0], .t = sh[1], .nope = sh[2] - rope_dims, .half = half, .in_dt = api.dtype(x), .out_dt = out_dt, .base = kcfg.bits(std.math.log2(theta)), .scale = kcfg.bits(@floatFromInt(step)), .row_major = row_major, .per_row = per_row }, build);
    const pos = try api.newData(positions.ptr, &.{@intCast(positions.len)}, .int32);
    defer api.free(pos);
    return api.launch1(k, &.{ x, pos, table orelse pos }, cfg);
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;
const fwd = @import("hy4_forward.zig");

fn hostBytes(o: *Ops, a: Arr) ![]const u8 {
    const c = try o.contiguous(a);
    try api.eval(c);
    return switch (api.dtype(c)) {
        .float32 => std.mem.sliceAsBytes(try api.data(f32, c)),
        else => std.mem.sliceAsBytes(try api.data(u16, c)),
    };
}

/// The kernel against the chain it replaces (`fwd.ropeScaled` with the kernel off, then the cast), over `x` as a view.
fn ropeCase(o: *Ops, x: Arr, rope_dims: c_int, theta: f32, pos0: c_int, step: c_int, out_dt: api.Dtype) !void {
    const want = try o.cast(try fwd.ropeScaled(o, x, rope_dims, theta, pos0, step), out_dt);
    const want_bytes = try hostBytes(o, want);
    try testing.expect(applies(o.s, x, rope_dims));
    try api.eval(x);
    const before = api.engine.stats().dispatches;
    const got = try o.own(try tail(o.s, x, rope_dims, theta, pos0, step, out_dt));
    try api.eval(got);
    try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
    try testing.expectEqual(out_dt, api.dtype(got));
    try testing.expectEqualSlices(c_int, api.getShape(x), api.getShape(got));
    try testing.expectEqualSlices(u8, want_bytes, try hostBytes(o, got));
}

fn randomRows(o: *Ops, shape: []const c_int, seed: u64) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(v);
    var r = std.Random.DefaultPrng.init(seed);
    for (v) |*d| d.* = @floatCast(r.random().floatNorm(f64) * 3);
    return o.own(try api.newData(v.ptr, shape, .float32));
}

test "hy4 rope: one launch gives the bytes of the slice, MLX's rope over the tail and the concat, f32 and BF16 out, at the release's query, key, indexer and group-key shapes, decode rows and a chunk, far positions" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    for ([_]c_int{ 70, 300_001, 1_048_000 }) |pos| {
        for ([_]c_int{ 1, 5 }) |t| {
            // The query [H, T, 256] as the projection gives it: [T, H, 256] transposed.
            const q = try o.transpose(try randomRows(&o, &.{ t, 64, 256 }, @intCast(pos)), &.{ 1, 0, 2 });
            try ropeCase(&o, q, 64, 1e4, pos, 1, .float32);
            try ropeCase(&o, q, 64, 1e7, pos, 1, .float32);
            // The key's rope part: a slice of the latent projection [T, 576].
            const ckv = try randomRows(&o, &.{ t, 576 }, @intCast(pos + 1));
            const k_pe = try o.reshape(try o.slice(ckv, 1, 512, 576), &.{ 1, t, 64 });
            try ropeCase(&o, k_pe, 64, 1e4, pos, 1, .bfloat16);
            try ropeCase(&o, k_pe, 64, 1e7, pos, 1, .float32);
            // The indexer's query [16, T, 128].
            const iq = try o.transpose(try randomRows(&o, &.{ t, 16, 128 }, @intCast(pos + 2)), &.{ 1, 0, 2 });
            try ropeCase(&o, iq, 64, 1e7, pos, 1, .float32);
        }
    }
    // The pooled group keys [1, G, 128] at their groups' first slots (step 4), and the tiny's widths.
    try ropeCase(&o, try randomRows(&o, &.{ 1, 4099, 128 }, 9), 64, 1e7, 0, 4, .float32);
    try ropeCase(&o, try o.transpose(try randomRows(&o, &.{ 3, 8, 48 }, 10), &.{ 1, 0, 2 }), 16, 1e4, 37, 1, .float32);
    try ropeCase(&o, try randomRows(&o, &.{ 1, 3, 16 }, 11), 16, 1e7, 37, 1, .bfloat16);
}

test "hy4 rope: a chunk of a new width takes the pipeline its first launch made" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const first = try o.own(try tail(es, try randomRows(&o, &.{ 4, 1, 48 }, 1), 16, 1e4, 3, 1, .float32));
    try api.eval(first);
    const before = api.engine.pipelinesMade().count;
    for ([_]c_int{ 2, 77, 300 }) |t| {
        const y = try o.own(try tail(es, try randomRows(&o, &.{ 4, t, 48 }, @intCast(t)), 16, 1e4, 3, 1, .float32));
        try api.eval(y);
    }
    try testing.expectEqual(before, api.engine.pipelinesMade().count);
}

test "hy4 rope: bf16 input widens in register and matches f32 input byte for byte in one launch" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const q_bf = try o.transpose(try o.cast(try randomRows(&o, &.{ 16, 32, 256 }, 77), .bfloat16), &.{ 1, 0, 2 });
    const q_f32 = try o.cast(q_bf, .float32);
    const want = try hostBytes(&o, try o.own(try tail(es, q_f32, 64, 1e4, 4096, 1, .float32)));
    try testing.expect(applies(es, q_bf, 64));
    try api.eval(q_bf);
    const before = api.engine.stats().dispatches;
    const got = try o.own(try tail(es, q_bf, 64, 1e4, 4096, 1, .float32));
    try api.eval(got);
    try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
    try testing.expectEqualSlices(u8, want, try hostBytes(&o, got));
}

test "hy4 rope: per-row positions match per-row single launches byte for byte (full and rope-only, heads-first and row-major)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const positions = [_]c_int{ 0, 511, 512, 4097, 2048, 100_003, 7, 65_535 };
    const t: c_int = positions.len;
    const raw = try randomRows(&o, &.{ t, 64, 256 }, 123);
    const q = try o.transpose(raw, &.{ 1, 0, 2 }); // [H, T, 256] strided view
    const q_tail = try o.slice(q, 2, 192, 256); // [H, T, 64] strided view
    try api.eval(raw);
    const b1 = api.engine.stats().dispatches;
    const got_hf = try o.own(try tailPerRow(es, q, 64, 1e4, &positions, 1, .float32));
    const got_rm = try o.own(try tailRowsPerRow(es, q_tail, 64, 1e4, &positions, 1, .float32));
    try api.eval(got_hf);
    try api.eval(got_rm);
    try testing.expectEqual(@as(u64, 2), api.engine.stats().dispatches - b1);
    for (positions, 0..) |pos, r| {
        const ri: c_int = @intCast(r);
        const want = try o.own(try tail(es, try o.slice(q, 1, ri, ri + 1), 64, 1e4, pos, 1, .float32));
        try testing.expectEqualSlices(u8, try hostBytes(&o, want), try hostBytes(&o, try o.slice(got_hf, 1, ri, ri + 1)));
        const want_pe = try o.transpose(try o.slice(want, 2, 192, 256), &.{ 1, 0, 2 });
        try testing.expectEqualSlices(u8, try hostBytes(&o, want_pe), try hostBytes(&o, try o.slice(got_rm, 0, ri, ri + 1)));
    }
}

test "hy4 M-RoPE: chunk and pooled keys select each axis by pair, decode keeps the delta" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const coords = [3][8]i32{
        .{ 0, 1, 1, 1, 1, 1, 1, 4 },
        .{ 0, 1, 1, 1, 2, 2, 2, 4 },
        .{ 0, 1, 2, 3, 1, 2, 3, 4 },
    };
    const table = try o.own(try api.newData(&coords, &.{ 3, 8 }, .int32));
    const x = try randomRows(&o, &.{ 1, 4, 64 }, 71);
    for ([_]c_int{ 1, 4 }) |step| {
        const start: c_int = if (step == 1) 5 else 0;
        const got = try o.own(try mapped(es, x, 64, 1e7, start, step, .float32, false, .{ .table = table, .delta = -3 }));
        try api.eval(got);
        const values = try api.data(f32, got);
        for (coords, 0..) |axis, a| {
            var positions: [4]c_int = undefined;
            for (&positions, 0..) |*p, j| {
                const physical = (start + @as(i32, @intCast(j))) * step;
                p.* = if (physical < 8) axis[@intCast(physical)] else physical - 3;
            }
            const ref = try o.own(try tailPerRow(es, x, 64, 1e7, &positions, 1, .float32));
            try api.eval(ref);
            const expected = try api.data(f32, ref);
            for (values, expected, 0..) |v, w, j| {
                const pair = j % 64 / 2;
                if (a == (if (pair < 30) pair % 3 else 0)) try testing.expectEqual(w, v);
            }
        }
    }
}
