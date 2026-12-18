//! STQ routed experts of a `bento pack-mistral5 --experts stq` pack. Each (token, expert) pair runs the indexed STQ
//! chain: `prepareIndexed` (input signs and rotation), the indexed gemv on its expert's tiles, `finishIndexedAs`
//! (inverse rotation and output scales). The `w1` product is rounded to BF16 and takes the clamped ReLU² with one
//! BF16 rounding, as the MXFP4 experts do; the `w2` product stays F32 for the weighted mix.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const exl3 = @import("sushi_exl3");
const mlp = @import("mistral5_mlp.zig");
const StqBank = @import("mistral5_weights.zig").StqBank;
const kernels = exl3.kernels;
const A = api.Arr;

fn project(o: *Ops, x: A, p: exl3.Proj, slots: A, out_dt: api.Dtype) !A {
    const prepared = try o.own(try kernels.prepareIndexed(o.s, x, p.suh, slots));
    const inner = try o.own(try kernels.indexedGemvCoopF16(o.s, prepared, p.trellis, slots));
    return kernels.finishIndexedAs(o.s, inner, p.svh, slots, out_dt);
}

/// Routed pairs from which the experts run as one GEMM per bank over the pairs sorted by expert.
pub const sorted_min_pairs: c_int = 64;

/// Every routed pair's expert output `[T*k, latent]` F32, pair `t*k + j` for `latent [T, L]` BF16 and `ids [T, k]`.
pub fn pairs(latent: A, ids: A, b: StqBank, clamp_scale: f32) !A {
    return pairsWith(latent, ids, b, clamp_scale, sorted_min_pairs);
}

fn pairsWith(latent: A, ids: A, b: StqBank, clamp_scale: f32, min_sorted: c_int) !A {
    const l_dims = api.getShape(latent);
    const i_dims = api.getShape(ids);
    if (l_dims.len != 2 or i_dims.len != 2 or i_dims[0] != l_dims[0]) return error.TensorShape;
    const t = l_dims[0];
    const k = i_dims[1];
    var o: Ops = .{ .s = api.stream() };
    defer o.deinit();
    kernels.setDecodeParams(b.dec);
    const slots = try o.contiguous(try o.reshape(ids, &.{t * k}));
    if (t == 1) {
        // One row broadcasts to every slot.
        const h = try o.own(try project(&o, try o.reshape(latent, &.{l_dims[1]}), b.gate, slots, .bfloat16));
        const act = try o.own(try mlp.activateScaled(h, clamp_scale));
        return project(&o, act, b.down, slots, .float32);
    }
    const rows = try o.own(try api.arange(0, @floatFromInt(t), 1, .uint32));
    const rep = try o.reshape(try o.broadcast(try o.reshape(rows, &.{ t, 1 }), &.{ t, k }), &.{t * k});
    if (t * k < min_sorted) {
        const x = try o.contiguous(try o.take(latent, rep, 0));
        const h = try o.own(try project(&o, x, b.gate, slots, .bfloat16));
        const act = try o.own(try mlp.activateScaled(h, clamp_scale));
        return project(&o, act, b.down, slots, .float32);
    }
    const order = try argsort(&o, slots);
    const eids = try o.contiguous(try o.take(slots, order, 0));
    const x = try o.contiguous(try o.take(latent, try o.take(rep, order, 0), 0));
    const win = kernels.gemmWindowRows();
    const aligned = kernels.gemmWindowAligned();
    const tab = try kernels.gemmWindowTable(o.s, eids, t * k, win, aligned);
    _ = try o.own(tab.starts);
    _ = try o.own(tab.nlives);
    const h = try o.own(try sortedProject(&o, x, b.gate, eids, win, aligned, tab, .bfloat16));
    const act = try o.own(try mlp.activateScaled(h, clamp_scale));
    const y = try o.own(try sortedProject(&o, act, b.down, eids, win, aligned, tab, .float32));
    return Ops.share(try o.take(y, try argsort(&o, order), 0));
}

fn argsort(o: *Ops, x: A) !A {
    const out = try o.slot();
    try mlx.check(mlx.mlx_argsort_axis(out, x, 0, o.s));
    return out.*;
}

fn sortedProject(o: *Ops, x: A, p: exl3.Proj, eids: A, win: c_int, aligned: bool, tab: kernels.WindowTable, out_dt: api.Dtype) !A {
    const prepared = try o.own(try kernels.prepareIndexed(o.s, x, p.suh, eids));
    const inner = try o.own(try kernels.innerGemmSortedTable(o.s, prepared, p.trellis, eids, win, aligned, tab));
    return kernels.finishIndexedAs(o.s, inner, p.svh, eids, out_dt);
}

const testing = std.testing;
const format = exl3.format;

const HostBank = struct { trellis: []u16, suh: []u16, svh: []u16, public: []f32 };

/// `experts` random `[in -> out]` banks at `rate`, each expert's public `[in, out]` weights decoded on the host.
fn hostBank(a: std.mem.Allocator, rnd: std.Random, experts: usize, in: usize, out: usize, rate: format.Rate, dec: format.Decode) !HostBank {
    const tiles = (in / 16) * (out / 16) * rate.n;
    const b: HostBank = .{
        .trellis = try a.alloc(u16, experts * tiles),
        .suh = try a.alloc(u16, experts * in),
        .svh = try a.alloc(u16, experts * out),
        .public = try a.alloc(f32, experts * in * out),
    };
    exl3.synth.randomWords(rnd, b.trellis);
    for (b.suh) |*v| v.* = format.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.5 + rnd.float(f32)) * 0.05);
    for (b.svh) |*v| v.* = format.f32ToF16Bits((if (rnd.boolean()) @as(f32, 1) else -1) * (0.5 + rnd.float(f32)));
    const bits = try a.alloc(u16, in * out);
    defer a.free(bits);
    for (0..experts) |e| {
        try format.reconstructPublic(a, b.trellis[e * tiles ..][0..tiles], b.suh[e * in ..][0..in], b.svh[e * out ..][0..out], in, out, rate, dec, bits);
        for (bits, b.public[e * in * out ..][0 .. in * out]) |x, *p| p.* = format.f16BitsToF32(x);
    }
    return b;
}

fn freeHostBank(a: std.mem.Allocator, b: HostBank) void {
    inline for (.{ b.trellis, b.suh, b.svh }) |s| a.free(s);
    a.free(b.public);
}

fn deviceProj(b: HostBank, experts: c_int, in: c_int, out: c_int, n: u32) !exl3.Proj {
    return .{
        .trellis = try api.newData(b.trellis.ptr, &.{ experts, @divExact(in, 16), @divExact(out, 16), @intCast(n) }, .uint16),
        .suh = try api.newData(b.suh.ptr, &.{ experts, in }, .float16),
        .svh = try api.newData(b.svh.ptr, &.{ experts, out }, .float16),
    };
}

test "mistral5 STQ pairs follow their decoded w1 and w2 through the clamped ReLU², per pair and sorted by expert" {
    try api.requireGpu();
    const a = testing.allocator;
    const experts = 6;
    const lat = 128;
    const hid = 256;
    const k = 3;
    const rate = format.Rate{ .n = 64 };
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = exl3.codebook_tables.indexOf("pair1-w16-v1") };
    var prng = std.Random.DefaultPrng.init(0x4d35_5354);
    const rnd = prng.random();
    const hg = try hostBank(a, rnd, experts, lat, hid, rate, dec);
    defer freeHostBank(a, hg);
    const hd = try hostBank(a, rnd, experts, hid, lat, rate, dec);
    defer freeHostBank(a, hd);

    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const bank: StqBank = .{ .gate = try deviceProj(hg, experts, lat, hid, rate.n), .down = try deviceProj(hd, experts, hid, lat, rate.n), .dec = dec };
    defer inline for (.{ bank.gate, bank.down }) |p| inline for (.{ p.trellis, p.suh, p.svh }) |arr| api.free(arr);

    // One row, four rows pair by pair, the same four sorted by expert, and 32 rows past the sorted threshold.
    for ([_][2]usize{ .{ 1, sorted_min_pairs }, .{ 4, sorted_min_pairs }, .{ 4, 1 }, .{ 32, sorted_min_pairs } }) |case| {
        const t_n = case[0];
        const x = try a.alloc(u16, t_n * lat);
        defer a.free(x);
        for (x) |*v| v.* = @intCast(@as(u32, @bitCast(mlp.bf(rnd.floatNorm(f32)))) >> 16);
        const ids = try a.alloc(u32, t_n * k);
        defer a.free(ids);
        for (ids, 0..) |*v, i| v.* = @intCast((i * 5 + i / k) % experts);
        const xa = try api.newData(x.ptr, &.{ @intCast(t_n), lat }, .bfloat16);
        defer api.free(xa);
        const ia = try api.newData(ids.ptr, &.{ @intCast(t_n), k }, .uint32);
        defer api.free(ia);
        const got = try pairsWith(xa, ia, bank, 16, @intCast(case[1]));
        defer api.free(got);
        try testing.expectEqualSlices(c_int, &.{ @intCast(t_n * k), lat }, api.getShape(got));
        const gv = try api.data(f32, got);
        var top: f32 = 0;
        var worst: f32 = 0;
        for (0..t_n * k) |pair| {
            const e = ids[pair];
            const row = x[(pair / k) * lat ..][0..lat];
            var act: [hid]f32 = undefined;
            for (&act, 0..) |*v, c| {
                var s: f32 = 0;
                for (row, 0..) |bits, r| s += @as(f32, @bitCast(@as(u32, bits) << 16)) * hg.public[(e * lat + r) * hid + c];
                const clamped = 16 * std.math.tanh(mlp.bf(s) / 16);
                v.* = if (clamped < 0) 0 else mlp.bf(clamped * clamped);
            }
            for (0..lat) |c| {
                var s: f32 = 0;
                for (act, 0..) |v, r| s += v * hd.public[(e * hid + r) * lat + c];
                top = @max(top, @abs(s));
                worst = @max(worst, @abs(s - gv[pair * lat + c]));
            }
        }
        // The kernels carry their products through f16 inner sums: about a part in a thousand of the row scale.
        try testing.expect(top > 0);
        try testing.expect(worst <= top * 1e-2);
    }
}

fn bf16Bits(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(mlp.bf(v))) >> 16);
}

/// NaN and zero counts of BF16 rows, for a failure that names which side broke.
fn census(v: []const u16) [2]usize {
    var c: [2]usize = .{ 0, 0 };
    for (v) |b| {
        c[0] += @intFromBool(b & 0x7f80 == 0x7f80);
        c[1] += @intFromBool(b & 0x7fff == 0);
    }
    return c;
}

test "mistral5 STQ routed latent past one wave equals its waves run alone, bit for bit" {
    try api.requireGpu();
    const moe = @import("mistral5_moe.zig");
    const a = testing.allocator;
    const experts = 6;
    const lat = 128;
    const hid = 256;
    const t_n = 1100;
    const rate = format.Rate{ .n = 64 };
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = exl3.codebook_tables.indexOf("pair1-w16-v1") };
    var prng = std.Random.DefaultPrng.init(0x4d35_5355);
    const rnd = prng.random();
    const hg = try hostBank(a, rnd, experts, lat, hid, rate, dec);
    defer freeHostBank(a, hg);
    const hd = try hostBank(a, rnd, experts, hid, lat, rate, dec);
    defer freeHostBank(a, hd);

    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const bank: StqBank = .{ .gate = try deviceProj(hg, experts, lat, hid, rate.n), .down = try deviceProj(hd, experts, hid, lat, rate.n), .dec = dec };
    defer inline for (.{ bank.gate, bank.down }) |p| inline for (.{ p.trellis, p.suh, p.svh }) |arr| api.free(arr);

    const x = try a.alloc(u16, t_n * lat);
    defer a.free(x);
    for (x) |*v| v.* = bf16Bits(rnd.floatNorm(f32));
    const logits = try a.alloc(f32, t_n * experts);
    defer a.free(logits);
    for (logits) |*v| v.* = rnd.floatNorm(f32);
    const bias: [experts]f32 = @splat(0);
    var norm: [lat]u16 = undefined;
    for (&norm) |*v| v.* = bf16Bits(1 + 0.1 * rnd.floatNorm(f32));
    const ba = try api.newData(&bias, &.{experts}, .float32);
    defer api.free(ba);
    const na = try api.newData(&norm, &.{lat}, .bfloat16);
    defer api.free(na);
    const opts: moe.RouteOpts = .{ .top_k = 3, .routed_scale = 1 };
    const run = struct {
        fn f(al: std.mem.Allocator, xs: []const u16, ls: []const f32, rows: usize, b: A, n: A, bk: StqBank, o: moe.RouteOpts) ![]u16 {
            const xa = try api.newData(xs.ptr, &.{ @intCast(rows), lat }, .bfloat16);
            defer api.free(xa);
            const la = try api.newData(ls.ptr, &.{ @intCast(rows), experts }, .float32);
            defer api.free(la);
            const y = try moe.routedLatent(xa, la, b, .{ .stq = bk }, n, 1e-5, o);
            defer api.free(y);
            try api.eval(y);
            return al.dupe(u16, try api.data(u16, y));
        }
    }.f;
    const got = try run(a, x, logits, t_n, ba, na, bank, opts);
    defer a.free(got);
    try testing.expectEqual(t_n * lat, got.len);
    const wave: usize = @intCast(moe.stq_chunk_rows);
    var start: usize = 0;
    while (start < t_n) : (start += wave) {
        const rows = @min(wave, t_n - start);
        const have = try run(a, x[start * lat ..][0 .. rows * lat], logits[start * experts ..][0 .. rows * experts], rows, ba, na, bank, opts);
        defer a.free(have);
        const want = got[start * lat .. (start + rows) * lat];
        try testing.expectEqual(.{ start, have.len, census(have), have[0] }, .{ start, want.len, census(want), want[0] });
        try testing.expectEqualSlices(u16, have, want);
    }
}
