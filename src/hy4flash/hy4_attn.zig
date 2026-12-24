//! Hy4-Flash's prefill attention core in one launch a span: the absorbed query's scores over a row's keys, the sink
//! softmax and the value sum, on the matrix units. A row's keys are a range of a key array (a sliding window, or every
//! key below the selection threshold) or the rows it picked from the layer's store, read where they lie: no gathered or
//! widened copy of them is made. The scores take the f32 query as three bf16 parts (f32's range and 24 bits), the value
//! sum the softmax weights P (in [0, 1]) as two; the keys are bf16, so exact; the softmax and the sums stay f32.
const std = @import("std");
const api = @import("../tensor/api.zig");
const metal_def = @import("../metal_def.zig");
const nax_gate = @import("../nax_gate.zig");
const kcfg = @import("hy4_row.zig");
const Arr = api.Arr;

/// Query columns of one matrix-unit fragment: the heads of a head block (padded past the layer's heads).
const hb = 16;
/// Keys a tile takes on NAX (`matrix_g17`).
const kt = 32;
/// Keys a tile takes on non-NAX SIMD (`simdgroup_float8x8`).
const simd_kt = 16;
/// Channels a latent simdgroup owns on NAX (one `sym_i8_gs16` group = 16 channels, or 4 groups = 64); the last simdgroup owns the rope channels.
const slice = 64;
/// Channels a latent simdgroup owns on non-NAX SIMD (`DT=4`, halving register footprint for high occupancy).
const simd_slice = 32;
const msl = @import("msl.zig").attn;
pub const header = msl.header;
pub const range_source = msl.range_source;
pub const picks_source = msl.picks_source;
pub const simd_header = msl.simd_header;
pub const simd_range_source = msl.simd_range_source;
pub const simd_picks_source = msl.simd_picks_source;

const Kind = enum { range, picks };

fn defOf(kind: Kind, nax: bool) *metal_def.Def {
    const S = struct {
        var range: metal_def.Def = .{ .name = "sushi_hy4_attn_range", .ins = &.{ "ql", "qp", "kc", "kp", "sink", "meta" }, .outs = &.{"out"}, .source = range_source, .header = header };
        var picks: metal_def.Def = .{ .name = "sushi_hy4_attn_picks", .ins = &.{ "ql", "qp", "kc", "kp", "rows", "keep", "sink", "meta" }, .outs = &.{"out"}, .source = picks_source, .header = header };
        var simd_range: metal_def.Def = .{ .name = "sushi_hy4_attn_simd_range", .ins = &.{ "ql", "qp", "kc", "kp", "sink", "meta" }, .outs = &.{"out"}, .source = simd_range_source, .header = simd_header };
        var simd_picks: metal_def.Def = .{ .name = "sushi_hy4_attn_simd_picks", .ins = &.{ "ql", "qp", "kc", "kp", "rows", "keep", "sink", "meta" }, .outs = &.{"out"}, .source = simd_picks_source, .header = simd_header };
    };
    return if (nax) switch (kind) {
        .range => &S.range,
        .picks => &S.picks,
    } else switch (kind) {
        .range => &S.simd_range,
        .picks => &S.simd_picks,
    };
}

/// The query, as the absorb leaves it: `q_lat` [H, T, latent] f32 and the rope part `q_pe` [H, T, rope] f32, a view of
/// the query's own rows where they are (read through its strides).
pub const Query = struct { lat: Arr, pe: Arr };

/// A layer's key rows: the latent `c` [N, latent] and the rotated rope rows `k_pe` [N, rope], both bf16 (a `sym_i8_gs16`
/// store is read to this width via `rangeSymI8`/`picksSymI8` or `hy4_latent.rangeBf16`).
pub const Keys = @import("hy4_forward_types.zig").AttnKeys;

/// Two-plane `sym_i8_gs16` sparse/SWA keys (`codes`: uint8 [N, latent], `scales`: float16 [N, latent/16], zero bias)
/// plus BF16 `k_pe` [N, rope].
pub const SymI8Keys = struct {
    codes: Arr,
    scales: Arr,
    k_pe: Arr,
    group_size: u32 = 16,
};

fn unpackSymI8Keys(s: api.Stream, keys: SymI8Keys) !Keys {
    const hy4_lat = @import("hy4_latent.zig");
    return .{
        .c = try hy4_lat.rangeBf16(s, keys.codes, keys.scales, keys.group_size),
        .k_pe = keys.k_pe,
    };
}

/// `range` directly over two-plane `sym_i8_gs16` keys (`char * f16_scale`, zero bias).
pub fn rangeSymI8(s: api.Stream, q: Query, keys: SymI8Keys, sinks: Arr, scale: f32, p0: c_int, window: c_int, row0: c_int, rows: c_int) !Arr {
    const u = try unpackSymI8Keys(s, keys);
    defer api.free(u.c);
    return range(s, q, u, sinks, scale, p0, window, row0, rows);
}

/// `picks` directly over two-plane `sym_i8_gs16` keys (`char * f16_scale`, zero bias).
/// Supports DFly2.1 (`dfly_attn_causal = true`): callers pass target picks concatenated with draft rows `0..6`
/// and causal `keep` bits without mutating committed target KV slots.
pub fn picksSymI8(s: api.Stream, q: Query, keys: SymI8Keys, rows_idx: Arr, keep: Arr, sinks: Arr, scale: f32, row0: c_int) !Arr {
    const u = try unpackSymI8Keys(s, keys);
    defer api.free(u.c);
    return picks(s, q, u, rows_idx, keep, sinks, scale, row0);
}

/// Whether the kernel serves a layer of `heads` heads with a `latent` and `rope` width and `sinks`, on stream `s`:
/// GPU stream (NAX on `matrix_g17`, `simdgroup_float8x8` SIMD arm otherwise), a latent matching a compiled `NSG` bucket
/// (`{64, 128, 256, 512}`), a rope of at most 64 (multiple of 4), f32 or bf16 sinks.
pub fn fits(s: api.Stream, heads: c_int, latent: c_int, rope: c_int, sinks: Arr) bool {
    if (!api.streamIsGpu(s)) return false;
    if (heads <= 0 or latent <= 0 or @rem(latent, slice) != 0 or rope <= 0 or rope > slice or @rem(rope, 4) != 0) return false;
    const nsg = @divExact(latent, slice) + 1;
    if (nsg != 2 and nsg != 3 and nsg != 5 and nsg != 9) return false;
    const sd = api.dtype(sinks);
    return (sd == .float32 or sd == .bfloat16) and api.getShape(sinks).len == 1 and api.getShape(sinks)[0] == heads;
}

/// Whether the kernel serves the query `q` over `keys`: the arrays' dtypes and shapes are the ones `fits` and the
/// stores take: f32 queries, bf16 latent and rope rows.
pub fn applies(s: api.Stream, q: Query, keys: Keys, sinks: Arr) bool {
    const ls = api.getShape(q.lat);
    const ps = api.getShape(q.pe);
    if (ls.len != 3 or ps.len != 3 or ls[0] != ps[0] or ls[1] != ps[1] or ls[1] <= 0) return false;
    if (!fits(s, ls[0], ls[2], ps[2], sinks)) return false;
    const latent = ls[2];
    const rope = ps[2];
    if (api.dtype(q.lat) != .float32 or api.dtype(q.pe) != .float32) return false;
    if (api.dtype(keys.k_pe) != .bfloat16 or api.getShape(keys.k_pe).len != 2 or api.getShape(keys.k_pe)[1] != rope) return false;
    const cs = api.getShape(keys.c);
    if (cs.len != 2) return false;
    return api.dtype(keys.c) == .bfloat16 and cs[1] == latent and api.getShape(keys.k_pe)[0] == cs[0];
}

/// The launches made, a test's count of who reaches the core.
pub var launched: u64 = 0;

const Key = struct { kind: Kind, nax: bool, heads: c_int, rows: c_int, latent: c_int, rope: c_int };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const nsg = if (k.nax) @divExact(k.latent, slice) + 1 else @divExact(k.latent, simd_slice);
    const blocks = @divTrunc(k.heads + hb - 1, hb);
    const tile_k: c_int = if (k.nax) kt else simd_kt;
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.heads, k.rows, k.latent }, .float32);
    // The softmax runs 16 threads a head of the block, so a narrow latent's few simdgroups are joined by idle ones.
    const threads = @max(nsg * 32, hb * 16);
    cfg.grid = .{ blocks * threads, k.rows, 1 };
    cfg.group = .{ threads, 1, 1 };
    for ([_]struct { []const u8, c_int }{ .{ "L", k.latent }, .{ "R", k.rope }, .{ "HB", hb }, .{ "KT", tile_k }, .{ "NSG", nsg } }) |t|
        try cfg.addTemplate(t[0], .{ .int = t[1] });
    return cfg;
}

var kernels: [2][2]?api.Kernel = @splat(@splat(null));

fn getKernel(kind: Kind, nax: bool) !api.Kernel {
    const slot = &kernels[@intFromBool(nax)][@backingInt(kind)];
    if (slot.*) |k| return k;
    const def = defOf(kind, nax);
    // The queries are read through their strides, the keys as row-major rows.
    var in_names: [8][]const u8 = undefined;
    for (def.ins, 0..) |name, i| in_names[i] = std.mem.span(name);
    var out_names: [2][]const u8 = undefined;
    for (def.outs, 0..) |name, i| out_names[i] = std.mem.span(name);
    const k = try api.createKernel(std.mem.span(def.name), in_names[0..def.ins.len], out_names[0..def.outs.len], def.source, def.header, false, false);
    slot.* = k;
    return k;
}

fn launch(_: api.Stream, kind: Kind, q: Query, keys: Keys, picked: ?struct { rows: Arr, keep: Arr }, sinks: Arr, scale: f32, p0: c_int, window: c_int, row0: c_int, rows: c_int) !Arr {
    const ls = api.getShape(q.lat);
    const n: c_int = api.getShape(keys.c)[0];
    const sel: c_int = if (picked) |p| api.getShape(p.rows)[1] else 0;
    const mv = [_]i32{ p0, window, n, sel, kcfg.bits(scale), row0, rows };
    const meta = try api.newData(&mv, &.{mv.len}, .int32);
    defer api.free(meta);
    const use_nax = nax_gate.verifyQmmNaxAvailable();
    const cfg = try cfgs.get(.{ .kind = kind, .nax = use_nax, .heads = ls[0], .rows = rows, .latent = ls[2], .rope = api.getShape(q.pe)[2] }, build);
    const k = try getKernel(kind, use_nax);
    launched += 1;
    var ins: [8]Arr = undefined;
    var ni: usize = 0;
    for ([_]Arr{ q.lat, q.pe, keys.c, keys.k_pe }) |a| {
        ins[ni] = a;
        ni += 1;
    }
    if (picked) |p| for ([_]Arr{ p.rows, p.keep }) |a| {
        ins[ni] = a;
        ni += 1;
    };
    ins[ni] = sinks;
    ins[ni + 1] = meta;
    ni += 2;
    return api.launch1(k, ins[0..ni], cfg);
}

/// The attended latent [H, rows, latent] f32 of query rows `row0..row0 + rows` of `q`, each over the keys `max(0,
/// pos - window + 1)..pos` of `keys` (every key up to `pos` when `window` is 0), `pos = p0 + i` for the launch's row `i`,
/// each head's `sinks` logit beside them. The scores are scaled by `scale`. The caller frees it.
pub fn range(s: api.Stream, q: Query, keys: Keys, sinks: Arr, scale: f32, p0: c_int, window: c_int, row0: c_int, rows: c_int) !Arr {
    return launch(s, .range, q, keys, null, sinks, scale, p0, window, row0, rows);
}

/// The attended latent [H, rows, latent] f32 of query rows `row0..row0 + rows` of `q`, each over the rows
/// `rows_idx[i, :]` of `keys` where `keep[i, :]` ([rows, S] uint32 and bool), the sinks beside them. The picks are read
/// where they lie, never gathered. The caller frees it.
pub fn picks(s: api.Stream, q: Query, keys: Keys, rows_idx: Arr, keep: Arr, sinks: Arr, scale: f32, row0: c_int) !Arr {
    const rows = api.getShape(rows_idx)[0];
    return launch(s, .picks, q, keys, .{ .rows = rows_idx, .keep = keep }, sinks, scale, 0, 0, row0, rows);
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;
const hy4_latent = @import("hy4_latent.zig");

/// How far the kernel's heads may sit from the f64 truth, as a fraction of the truth's peak, at a query of 4 sigma: three
/// bf16 parts hold the query to f32's own 24 bits over its whole range, two hold P (in [0, 1]) to 2^-18, and the sums are
/// f32. The op chain's own f32 sits 2e-6 to 7e-6 off the same truth, a query split in two bf16 parts 2e-5.
const bar = 5e-6;

fn hostF32(o: *Ops, a: Arr) ![]const f32 {
    const c = try o.contiguous(try o.cast(a, .float32));
    try api.eval(c);
    return (try api.data(f32, c))[0..api.size(c)];
}

/// `x` rounded to bf16 (nearest even), as f32.
fn bf16Round(x: f32) f32 {
    const u: u32 = @bitCast(x);
    return @bitCast((u +% 0x7fff +% ((u >> 16) & 1)) & 0xffff_0000);
}

/// The largest |got - want| over the largest |want|.
fn drift(got: []const f32, want: []const f64) f64 {
    var peak: f64 = 1e-30;
    var worst: f64 = 0;
    for (got, want) |g, w| {
        const e = @abs(@as(f64, g) - w);
        if (std.math.isNan(e)) return std.math.inf(f64);
        worst = @max(worst, e);
        peak = @max(peak, @abs(w));
    }
    return worst / peak;
}

fn trace() bool {
    return std.c.getenv("SUSHI_HY4_ATTN_TRACE") != null;
}

/// A case's host values: the query's latent and rope parts, the bf16 key rows and the sinks, as the arrays hold them.
const Host = struct {
    h: usize,
    t: usize,
    latent: usize,
    rope: usize,
    ql: []f32,
    qp: []f32,
    kc: []f32,
    kp: []f32,
    sinks: []f32,

    fn fillNorm(prng: *std.Random.DefaultPrng, dst: []f32, scale: f32) void {
        var i: usize = 0;
        const inv: f32 = 2.0 / 8388608.0;
        while (i < dst.len) {
            const b1 = prng.next();
            const b2 = prng.next();
            const u = @as(f32, @floatFromInt(b1 & 0x7fffff)) * inv - 1.0;
            const v = @as(f32, @floatFromInt(b2 & 0x7fffff)) * inv - 1.0;
            const s = u * u + v * v;
            if (s == 0 or s >= 1.0) continue;
            const m = @sqrt(-2.0 * @log(s) / s) * scale;
            dst[i] = u * m;
            i += 1;
            if (i < dst.len) {
                dst[i] = v * m;
                i += 1;
            }
        }
    }

    /// Random values: the query at `q_std`, the keys at 1, sinks at 1.5; `outlier` gives the keys' channel 3 30 times its
    /// size and the queries 4 times it, a dot product with one large term.
    fn init(rnd: std.Random, h: c_int, latent: c_int, rope: c_int, t: c_int, n: c_int, q_std: f32, outlier: bool) !Host {
        const a = testing.allocator;
        const hu: usize = @intCast(h);
        const tu: usize = @intCast(t);
        const lu: usize = @intCast(latent);
        const ru: usize = @intCast(rope);
        const nu: usize = @intCast(n);
        const x: Host = .{ .h = hu, .t = tu, .latent = lu, .rope = ru, .ql = try a.alloc(f32, hu * tu * lu), .qp = try a.alloc(f32, hu * tu * ru), .kc = try a.alloc(f32, nu * lu), .kp = try a.alloc(f32, nu * ru), .sinks = try a.alloc(f32, hu) };
        var local = std.Random.DefaultPrng.init(rnd.int(u64));
        fillNorm(&local, x.ql, q_std);
        fillNorm(&local, x.qp, q_std);
        fillNorm(&local, x.kc, 1.0);
        if (outlier) for (0..nu) |row| {
            x.kc[row * lu + 3] *= 30;
        };
        for (x.kc) |*e| e.* = bf16Round(e.*);
        fillNorm(&local, x.kp, 1.0);
        for (x.kp) |*e| e.* = bf16Round(e.*);
        fillNorm(&local, x.sinks, 1.5);
        if (outlier) for (0..hu * tu) |i| {
            x.ql[i * lu + 3] *= 4;
        };
        return x;
    }

    fn deinit(x: Host) void {
        for ([_][]f32{ x.ql, x.qp, x.kc, x.kp, x.sinks }) |v| testing.allocator.free(v);
    }

    /// The query and the keys as arrays; the rope part of the query is a view of a roped query three times as wide.
    fn arrays(x: Host, o: *Ops, wide_rope: bool) !struct { q: Query, keys: Keys, sinks: Arr } {
        const h: c_int = @intCast(x.h);
        const t: c_int = @intCast(x.t);
        const lat: c_int = @intCast(x.latent);
        const rp: c_int = @intCast(x.rope);
        const n: c_int = @intCast(x.kc.len / x.latent);
        const q_pe = if (wide_rope) blk: {
            // The rope part sits last in a roped query: the part's values at the tail, others unrelated.
            const wide = try testing.allocator.alloc(f32, x.h * x.t * 3 * x.rope);
            defer testing.allocator.free(wide);
            for (0..x.h * x.t) |i| {
                @memset(wide[i * 3 * x.rope ..][0 .. 2 * x.rope], 7);
                @memcpy(wide[i * 3 * x.rope + 2 * x.rope ..][0..x.rope], x.qp[i * x.rope ..][0..x.rope]);
            }
            break :blk try o.slice(try o.own(try api.newData(wide.ptr, &.{ h, t, 3 * rp }, .float32)), 2, 2 * rp, 3 * rp);
        } else try o.own(try api.newData(x.qp.ptr, &.{ h, t, rp }, .float32));
        return .{
            .q = .{ .lat = try o.own(try api.newData(x.ql.ptr, &.{ h, t, lat }, .float32)), .pe = q_pe },
            .keys = .{ .c = try o.cast(try o.own(try api.newData(x.kc.ptr, &.{ n, lat }, .float32)), .bfloat16), .k_pe = try o.cast(try o.own(try api.newData(x.kp.ptr, &.{ n, rp }, .float32)), .bfloat16) },
            .sinks = try o.own(try api.newData(x.sinks.ptr, &.{h}, .float32)),
        };
    }

    fn truthHeads(x: Host, scale: f64, keys: []const []u32, out: []f64, h0: usize, h1: usize, score: []f64) void {
        const V4f = @Vector(4, f32);
        const V4d = @Vector(4, f64);
        const lu = x.latent;
        const ru = x.rope;
        for (h0..h1) |hh| for (0..x.t) |l| {
            const ks = keys[l];
            const ql_row = x.ql[(hh * x.t + l) * lu ..][0..lu];
            const qp_row = x.qp[(hh * x.t + l) * ru ..][0..ru];
            var m: f64 = x.sinks[hh];
            for (ks, 0..) |j, ji| {
                const kc_row = x.kc[j * lu ..][0..lu];
                const kp_row = x.kp[j * ru ..][0..ru];
                var acc0: V4d = @splat(0);
                var acc1: V4d = @splat(0);
                var d: usize = 0;
                while (d + 8 <= lu) : (d += 8) {
                    const q0: V4d = @as(V4f, ql_row[d..][0..4].*);
                    const k0: V4d = @as(V4f, kc_row[d..][0..4].*);
                    const q1: V4d = @as(V4f, ql_row[d + 4 ..][0..4].*);
                    const k1: V4d = @as(V4f, kc_row[d + 4 ..][0..4].*);
                    acc0 += q0 * k0;
                    acc1 += q1 * k1;
                }
                var a: f64 = @reduce(.Add, acc0 + acc1);
                while (d < lu) : (d += 1) a += @as(f64, ql_row[d]) * kc_row[d];
                var racc: V4d = @splat(0);
                var rd: usize = 0;
                while (rd + 4 <= ru) : (rd += 4) {
                    const qr: V4d = @as(V4f, qp_row[rd..][0..4].*);
                    const kr: V4d = @as(V4f, kp_row[rd..][0..4].*);
                    racc += qr * kr;
                }
                a += @reduce(.Add, racc);
                while (rd < ru) : (rd += 1) a += @as(f64, qp_row[rd]) * kp_row[rd];
                score[ji] = a * scale;
                m = @max(m, score[ji]);
            }
            const o = out[(hh * x.t + l) * lu ..][0..lu];
            @memset(o, 0);
            var den: f64 = @exp(@as(f64, x.sinks[hh]) - m);
            for (ks, 0..) |j, ji| {
                const p = @exp(score[ji] - m);
                den += p;
                const pv: V4d = @splat(p);
                const kc_row = x.kc[j * lu ..][0..lu];
                var d: usize = 0;
                while (d + 4 <= lu) : (d += 4) {
                    const ov: V4d = o[d..][0..4].*;
                    const kv: V4d = @as(V4f, kc_row[d..][0..4].*);
                    o[d..][0..4].* = ov + pv * kv;
                }
                while (d < lu) : (d += 1) o[d] += p * kc_row[d];
            }
            const inv_den: f64 = 1.0 / den;
            const iv: V4d = @splat(inv_den);
            var d: usize = 0;
            while (d + 4 <= lu) : (d += 4) {
                const ov: V4d = o[d..][0..4].*;
                o[d..][0..4].* = ov * iv;
            }
            while (d < lu) : (d += 1) o[d] *= inv_den;
        };
    }

    /// The f64 truth of the attended latent [H, T, latent]: row `l` reads the key rows `keys[l]` and each head's sink logit
    /// beside them, the scores scaled by `scale`.
    fn truth(x: Host, scale: f64, keys: []const []u32) ![]f64 {
        const out = try testing.allocator.alloc(f64, x.h * x.t * x.latent);
        errdefer testing.allocator.free(out);
        var max_k: usize = 1;
        for (keys) |ks| max_k = @max(max_k, ks.len);
        const work = x.h * x.t * max_k;
        const n_threads: usize = if (work >= 65_536 and x.h >= 8) @min(x.h, 8) else 1;
        if (n_threads <= 1) {
            const score = try testing.allocator.alloc(f64, max_k);
            defer testing.allocator.free(score);
            x.truthHeads(scale, keys, out, 0, x.h, score);
            return out;
        }
        const Ctx = struct {
            x: Host,
            scale: f64,
            keys: []const []u32,
            out: []f64,
            h0: usize,
            h1: usize,
            score: []f64,
            fn run(ctx: *@This()) void {
                ctx.x.truthHeads(ctx.scale, ctx.keys, ctx.out, ctx.h0, ctx.h1, ctx.score);
            }
        };
        const scores = try testing.allocator.alloc(f64, n_threads * max_k);
        defer testing.allocator.free(scores);
        var ctxs: [8]Ctx = undefined;
        var threads: [7]std.Thread = undefined;
        var spawned: usize = 0;
        defer for (threads[0..spawned]) |th| th.join();
        const per = (x.h + n_threads - 1) / n_threads;
        for (0..n_threads) |ti| {
            const h0 = ti * per;
            const h1 = @min(x.h, h0 + per);
            ctxs[ti] = .{ .x = x, .scale = scale, .keys = keys, .out = out, .h0 = h0, .h1 = h1, .score = scores[ti * max_k ..][0..max_k] };
            if (ti + 1 < n_threads) {
                threads[spawned] = try std.Thread.spawn(.{}, Ctx.run, .{&ctxs[ti]});
                spawned += 1;
            }
        }
        ctxs[n_threads - 1].run();
        return out;
    }
};

fn freeLists(lists: [][]u32) void {
    for (lists) |l| testing.allocator.free(l);
    testing.allocator.free(lists);
}

const RangeCase = struct { h: c_int, latent: c_int, rope: c_int, t: c_int, n: c_int, p0: c_int, window: c_int, q_std: f32 = 4, outlier: bool = false, bar: f64 = bar };

fn rangeCells(es: api.Stream, check_simd: bool) !void {
    const device = @import("sushi_trellis").device;
    var prng = std.Random.DefaultPrng.init(0x4a77);
    const rnd = prng.random();
    for ([_]RangeCase{
        // A sliding span over S + 511 keys, a short last span, a sharp softmax, one large term, a query of 16 sigma.
        .{ .h = 64, .latent = 512, .rope = 64, .t = 32, .n = 543, .p0 = 511, .window = 512 },
        .{ .h = 64, .latent = 512, .rope = 64, .t = 22, .n = 533, .p0 = 511, .window = 512, .q_std = 1 },
        .{ .h = 64, .latent = 512, .rope = 64, .t = 16, .n = 527, .p0 = 511, .window = 512, .outlier = true },
        .{ .h = 64, .latent = 512, .rope = 64, .t = 16, .n = 527, .p0 = 511, .window = 512, .q_std = 16, .bar = 1.5e-5 },
        // A sparse layer below its selection threshold: every key to the row, the chunk's first rows and a later span.
        .{ .h = 32, .latent = 512, .rope = 64, .t = 20, .n = 980, .p0 = 960, .window = 0 },
        .{ .h = 32, .latent = 512, .rope = 64, .t = 20, .n = 20, .p0 = 0, .window = 0 },
        // The tiny: 4 and 2 heads (a head block of 16 padded), latent 64, rope 16, window 8.
        .{ .h = 4, .latent = 64, .rope = 16, .t = 50, .n = 50, .p0 = 0, .window = 0 },
        .{ .h = 2, .latent = 64, .rope = 16, .t = 50, .n = 50, .p0 = 0, .window = 8 },
        // The STQ tiny: 8 heads, latent 128 (two 64-channel groups), rope 16.
        .{ .h = 8, .latent = 128, .rope = 16, .t = 20, .n = 27, .p0 = 7, .window = 8 },
        .{ .h = 8, .latent = 128, .rope = 16, .t = 50, .n = 50, .p0 = 0, .window = 0 },
    }, 0..) |c, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const x = try Host.init(rnd, c.h, c.latent, c.rope, c.t, c.n, c.q_std, c.outlier);
        defer x.deinit();
        const arr = try x.arrays(&o, true);
        try testing.expect(applies(es, arr.q, arr.keys, arr.sinks));
        const scale = std.math.pow(f32, @floatFromInt(3 * c.rope), -0.5);
        const lists = try testing.allocator.alloc([]u32, x.t);
        defer freeLists(lists);
        for (lists, 0..) |*l, i| {
            const pos: usize = @as(usize, @intCast(c.p0)) + i;
            const c0: usize = if (c.window > 0 and pos + 1 > @as(usize, @intCast(c.window))) pos + 1 - @as(usize, @intCast(c.window)) else 0;
            const c1 = @min(pos, @as(usize, @intCast(c.n)) - 1);
            l.* = try testing.allocator.alloc(u32, c1 + 1 - c0);
            for (l.*, 0..) |*e, j| e.* = @intCast(c0 + j);
        }
        const want = try x.truth(scale, lists);
        defer testing.allocator.free(want);
        const passes: usize = if (check_simd) 2 else 1;
        for (0..passes) |pi| {
            const simd = if (pi == 1) device.withProfile(device.simdOnly()) else null;
            defer if (simd) |s| s.end();
            try testing.expect(applies(es, arr.q, arr.keys, arr.sinks));
            const got = try hostF32(&o, try o.own(try range(es, arr.q, arr.keys, arr.sinks, scale, c.p0, c.window, 0, c.t)));
            const d = drift(got, want);
            if (trace()) std.debug.print("hy4 attn range case {d} (simd={}): drift {e}\n", .{ ci, pi == 1, d });
            try testing.expect(d <= c.bar);
        }
    }
}

test "hy4 attn range: a sliding window and a dense causal range give the f64 truth's heads at the release's shapes and the tiny's, a query a view of the roped query, at a query of 4 and 16 sigma and with one large term" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    try rangeCells(es, nax_gate.verifyQmmNaxAvailable());
}

const PicksCase = struct { h: c_int, latent: c_int, rope: c_int, t: c_int, n: c_int, s: c_int, kv8: bool, q_std: f32 = 4 };

/// The store's rows as the model keeps them (`kv8`: `sym_i8_gs16` codes uint8 + f16 scales, zero bias) read to bf16
/// (`hy4_latent.rangeBf16`), the picks indexing them where they lie; the truth reads the same rows from the host.
fn picksCells(es: api.Stream, check_simd: bool) !void {
    const device = @import("sushi_trellis").device;
    var prng = std.Random.DefaultPrng.init(0x91c5);
    const rnd = prng.random();
    for ([_]PicksCase{
        // A sparse layer past its selection: 32 heads, 2,048 picked keys a row, kv8 as served, then the bf16 store.
        .{ .h = 32, .latent = 512, .rope = 64, .t = 16, .n = 9000, .s = 2048, .kv8 = true },
        .{ .h = 32, .latent = 512, .rope = 64, .t = 8, .n = 4096, .s = 2048, .kv8 = false, .q_std = 1 },
        // The tiny: 2 heads (a head block of 16 padded), 16 picks a row.
        .{ .h = 2, .latent = 64, .rope = 16, .t = 7, .n = 40, .s = 16, .kv8 = true },
        .{ .h = 2, .latent = 64, .rope = 16, .t = 7, .n = 40, .s = 16, .kv8 = false },
        // The STQ tiny: 8 heads, latent 128, 16 picks a row, plus odd non-multiple-of-32 S = 37.
        .{ .h = 8, .latent = 128, .rope = 16, .t = 16, .n = 60, .s = 16, .kv8 = true },
        .{ .h = 8, .latent = 128, .rope = 16, .t = 16, .n = 60, .s = 16, .kv8 = false },
        .{ .h = 16, .latent = 128, .rope = 32, .t = 5, .n = 50, .s = 37, .kv8 = false },
    }, 0..) |c, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const x = try Host.init(rnd, c.h, c.latent, c.rope, c.t, c.n, c.q_std, false);
        defer x.deinit();
        const arr = try x.arrays(&o, true);
        var qk8 = if (c.kv8) try hy4_latent.packSymI8(es, arr.keys.c, 16) else null;
        defer if (qk8) |*q| q.deinit();
        const keys: Keys = .{ .c = if (qk8) |q| try o.own(try hy4_latent.rangeBf16(es, q.codes, q.scales, 16)) else arr.keys.c, .k_pe = arr.keys.k_pe };
        // The truth reads the rows the kernel reads: the dequantized rows, at the width the store gives them.
        @memcpy(x.kc, try hostF32(&o, keys.c));
        const scale = std.math.pow(f32, @floatFromInt(3 * c.rope), -0.5);
        const n_picks: usize = @intCast(c.t * c.s);
        const idx = try testing.allocator.alloc(u32, n_picks);
        defer testing.allocator.free(idx);
        const kept = try testing.allocator.alloc(bool, n_picks);
        defer testing.allocator.free(kept);
        for (idx, kept) |*d, *k| {
            d.* = rnd.uintLessThan(u32, @intCast(c.n));
            k.* = rnd.uintLessThan(u32, 10) != 0;
        }
        // A row with no key picked at all, and one with only its last pick kept: the sink alone, a tile of masked picks.
        // Also populate masked entries with OOB/sentinel indices (`0xFFFFFFFF`, `N`, `N + 7`) to verify `pick_src` guards.
        @memset(kept[0..@intCast(c.s)], false);
        @memset(kept[@intCast(c.s)..@intCast(2 * c.s - 1)], false);
        for (idx, kept, 0..) |*d, k, pos| if (!k) {
            d.* = switch (pos % 3) {
                0 => 0xFFFF_FFFF,
                1 => @intCast(c.n),
                else => @intCast(c.n + 7),
            };
        };
        const rows_idx = try o.own(try api.newData(idx.ptr, &.{ c.t, c.s }, .uint32));
        const keep = try o.own(try api.newData(kept.ptr, &.{ c.t, c.s }, .bool_));
        const lists = try testing.allocator.alloc([]u32, x.t);
        defer freeLists(lists);
        for (lists, 0..) |*l, i| {
            var k: usize = 0;
            l.* = try testing.allocator.alloc(u32, @intCast(c.s));
            for (0..@as(usize, @intCast(c.s))) |j| if (kept[i * @as(usize, @intCast(c.s)) + j]) {
                l.*[k] = idx[i * @as(usize, @intCast(c.s)) + j];
                k += 1;
            };
            l.* = try testing.allocator.realloc(l.*, k);
        }
        const want = try x.truth(scale, lists);
        defer testing.allocator.free(want);
        const passes: usize = if (check_simd) 2 else 1;
        for (0..passes) |pi| {
            const simd = if (pi == 1) device.withProfile(device.simdOnly()) else null;
            defer if (simd) |s| s.end();
            try testing.expect(applies(es, arr.q, keys, arr.sinks));
            const got = try hostF32(&o, try o.own(try picks(es, arr.q, keys, rows_idx, keep, arr.sinks, scale, 0)));
            const d = drift(got, want);
            if (trace()) std.debug.print("hy4 attn picks case {d} (simd={}): drift {e}\n", .{ ci, pi == 1, d });
            try testing.expect(d <= bar);
        }
    }
}

test "hy4 attn picks: the picked rows read from the kv8 or bf16 store give the f64 truth's heads, at the release's 32 heads of 2,048 picks and the tiny's, with rows that keep none or one" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    try picksCells(es, nax_gate.verifyQmmNaxAvailable());
}

fn outlierCells(es: api.Stream, check_simd: bool) !void {
    const device = @import("sushi_trellis").device;
    const fwd = @import("hy4_forward.zig");
    var prng = std.Random.DefaultPrng.init(0x0071_1e75);
    const rnd = prng.random();
    const Case = struct {
        name: []const u8,
        h: c_int,
        t: c_int,
        n: c_int,
        p0: c_int,
        window: c_int,
        q_std: f32,
        k_std: f32,
        q_out: f32,
        k_out_scale: f32,
        neg_k_out: bool,
        rope_out: f32,
        sink_bias: f32,
        bar: f64,
    };
    for ([_]Case{
        .{ .name = "sliding-sink-collapse", .h = 64, .t = 16, .n = 527, .p0 = 511, .window = 512, .q_std = 4, .k_std = 1, .q_out = 32896.0, .k_out_scale = 0.001, .neg_k_out = true, .rope_out = 0, .sink_bias = 2.0, .bar = 2e-5 },
        .{ .name = "sliding-mixed-outlier", .h = 64, .t = 16, .n = 527, .p0 = 511, .window = 512, .q_std = 4, .k_std = 1, .q_out = 50048.0, .k_out_scale = 0.001, .neg_k_out = false, .rope_out = 40064.0, .sink_bias = 0, .bar = 2e-5 },
        .{ .name = "sliding-small-q", .h = 64, .t = 16, .n = 527, .p0 = 511, .window = 512, .q_std = 1e-8, .k_std = 1e8, .q_out = 0, .k_out_scale = 0, .neg_k_out = false, .rope_out = 0, .sink_bias = 0, .bar = 2e-5 },
        .{ .name = "sparse-outlier", .h = 32, .t = 16, .n = 1000, .p0 = 984, .window = 0, .q_std = 4, .k_std = 1, .q_out = 32896.0, .k_out_scale = 0.001, .neg_k_out = true, .rope_out = 0, .sink_bias = 2.0, .bar = 2e-5 },
    }) |c| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const x = try Host.init(rnd, c.h, 512, 64, c.t, c.n, c.q_std, false);
        defer x.deinit();
        if (c.k_std != 1) {
            for (x.kc) |*e| e.* = bf16Round(e.* * c.k_std);
            for (x.kp) |*e| e.* = bf16Round(e.* * c.k_std);
        }
        if (c.q_out != 0) {
            for (0..x.h * x.t) |i| x.ql[i * x.latent + 7] = c.q_out;
            for (0..@as(usize, @intCast(c.n))) |i| {
                const v = @abs(rnd.floatNorm(f32)) * c.k_out_scale + c.k_out_scale * 0.25;
                x.kc[i * x.latent + 7] = bf16Round(if (c.neg_k_out) -v else if (i % 2 == 0) v else -v);
            }
        }
        if (c.rope_out != 0) {
            for (0..x.h * x.t) |i| x.qp[i * x.rope + 5] = c.rope_out;
            for (0..@as(usize, @intCast(c.n))) |i| x.kp[i * x.rope + 5] = bf16Round(rnd.floatNorm(f32) * c.k_out_scale);
        }
        if (c.sink_bias != 0) for (x.sinks) |*sv| {
            sv.* += c.sink_bias;
        };
        const arr = try x.arrays(&o, true);
        const scale: f32 = 1.0 / 16.0;
        const g: fwd.AttnGeometry = .{ .heads = c.h, .nope = 192, .rope = 64, .v = 256, .latent = 512, .theta = 1e4, .eps = 1e-5 };
        const w: fwd.Attn = .{ .q_a = undefined, .q_a_norm = undefined, .q_b = undefined, .kv_a = undefined, .kv_a_norm = undefined, .kv_b = undefined, .gate = undefined, .o = undefined, .post_norm = undefined, .sinks = arr.sinks };
        const chain_got = try hostF32(&o, try fwd.causalLatent(&o, arr.q.lat, arr.q.pe, arr.keys.c, arr.keys.k_pe, w, g, .{ .causal = .{ .p0 = c.p0, .window = c.window } }));
        const lists = try testing.allocator.alloc([]u32, x.t);
        defer freeLists(lists);
        for (lists, 0..) |*l, i| {
            const pos: usize = @as(usize, @intCast(c.p0)) + i;
            const c0: usize = if (c.window > 0 and pos + 1 > @as(usize, @intCast(c.window))) pos + 1 - @as(usize, @intCast(c.window)) else 0;
            const c1 = @min(pos, @as(usize, @intCast(c.n)) - 1);
            l.* = try testing.allocator.alloc(u32, c1 + 1 - c0);
            for (l.*, 0..) |*e, j| e.* = @intCast(c0 + j);
        }
        const want = try x.truth(scale, lists);
        defer testing.allocator.free(want);
        const d_chain = drift(chain_got, want);
        const passes: usize = if (check_simd) 2 else 1;
        for (0..passes) |pi| {
            const simd = if (pi == 1) device.withProfile(device.simdOnly()) else null;
            defer if (simd) |s| s.end();
            const got = try hostF32(&o, try o.own(try range(es, arr.q, arr.keys, arr.sinks, scale, c.p0, c.window, 0, c.t)));
            const d_core = drift(got, want);
            if (trace()) std.debug.print("hy4 attn outliers {s} (simd={}): core {e} chain {e}\n", .{ c.name, pi == 1, d_core, d_chain });
            if (!(d_core <= c.bar and d_core <= @max(d_chain * 2.0, bar))) {
                std.debug.print("hy4 attn outliers {s}: core {e} > bar {e} (chain {e})\n", .{ c.name, d_core, c.bar, d_chain });
                return error.TestUnexpectedResult;
            }
        }
    }
}

test "hy4 attn outliers: release shapes with large query outliers, constant-sign key channels, sinks and small queries stay within the chain's f64 error" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    try outlierCells(es, nax_gate.verifyQmmNaxAvailable());
}

test "hy4 attn: non-NAX SIMD and NAX picks stay finite when sink is -inf and tile 0 is fully masked" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const runCheck = struct {
        fn check(s: api.Stream) !void {
            var prng = std.Random.DefaultPrng.init(0x51ad_0001);
            const rnd = prng.random();
            var o: Ops = .{ .s = s };
            defer o.deinit();
            // 32 pick slots: tile 0 (0..15) all masked, tile 1 (16..31) valid; plus a second case with all 32 masked.
            const h: c_int = 16;
            const lat: c_int = 512;
            const rope_d: c_int = 64;
            const t: c_int = 2;
            const n: c_int = 32;
            const x = try Host.init(rnd, h, lat, rope_d, t, n, 1.0, false);
            defer x.deinit();
            for (x.sinks) |*sv| sv.* = -std.math.inf(f32);
            const arr = try x.arrays(&o, true);
            var rows_data: [64]u32 = undefined;
            var keep_data: [64]bool = undefined;
            for (0..32) |j| {
                // Row 0: tile 0 (0..15) masked, tile 1 (16..31) kept. Row 1: all masked.
                rows_data[j] = @intCast(j);
                keep_data[j] = j >= 16;
                rows_data[32 + j] = @intCast(j);
                keep_data[32 + j] = false;
            }
            const rows_arr = try o.own(try api.newData(rows_data[0..].ptr, &.{ t, 32 }, .uint32));
            const keep_arr = try o.own(try api.newData(keep_data[0..].ptr, &.{ t, 32 }, .bool_));
            const got = try hostF32(&o, try o.own(try picks(s, arr.q, arr.keys, rows_arr, keep_arr, arr.sinks, 1.0 / 16.0, 0)));
            for (got) |v| try testing.expect(!std.math.isNan(v) and !std.math.isInf(v));
            // Row 1 (all masked with -inf sink) must be exactly zero.
            const hl: usize = @intCast(h);
            const lu: usize = @intCast(lat);
            for (0..hl) |hi| {
                const off = (hi * 2 + 1) * lu;
                for (got[off .. off + lu]) |v| try testing.expectEqual(@as(f32, 0.0), v);
            }
        }
    }.check;
    try runCheck(es);
    if (nax_gate.verifyQmmNaxAvailable()) {
        const device = @import("sushi_trellis").device;
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        try runCheck(es);
    }
}

test "splithunt3: hy4 attn NAX and SIMD must guard non-finite +Inf sink instead of returning NaN" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const runCheck = struct {
        fn check(s: api.Stream) !void {
            var prng = std.Random.DefaultPrng.init(0x51ad_0003);
            const rnd = prng.random();
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const h: c_int = 16;
            const lat: c_int = 512;
            const rope_d: c_int = 64;
            const t: c_int = 1;
            const n: c_int = 16;
            const x = try Host.init(rnd, h, lat, rope_d, t, n, 1.0, false);
            defer x.deinit();
            // Head 0 has +Inf sink: both NAX (:42,177) and SIMD (:311,485) initialize m = +Inf, lsum = 1.0f,
            // then corr = (m > -INFINITY) ? exp2(+Inf - +Inf) : 0 = NaN -> head 0 output is ALL NaN!
            x.sinks[0] = std.math.inf(f32);
            const arr = try x.arrays(&o, true);
            const got = try hostF32(&o, try o.own(try range(s, arr.q, arr.keys, arr.sinks, 1.0 / 16.0, 0, 0, 0, t)));
            for (got) |v| try testing.expect(std.math.isFinite(v));
        }
    }.check;
    try runCheck(es);
    if (nax_gate.verifyQmmNaxAvailable()) {
        const device = @import("sushi_trellis").device;
        const simd = device.withProfile(device.simdOnly());
        defer simd.end();
        try runCheck(es);
    }
}
