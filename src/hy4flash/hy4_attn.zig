//! Hy4-Flash's prefill attention core in one launch a span: the absorbed query's scores over a row's keys, the sink
//! softmax and the value sum, on the matrix units. A row's keys are a range of a key array (a sliding window, or every
//! key below the selection threshold) or the rows it picked from the layer's store, read where they lie: no gathered or
//! widened copy of them is made. Wide NAX prefill uses one pass each for Q and P, sharing range keys between adjacent
//! queries. Short NAX spans retain three bf16 parts for Q and two for P. Softmax and accumulation stay f32.
const std = @import("std");
const api = @import("../tensor/api.zig");
const metal_def = @import("../metal_def.zig");
const nax_gate = @import("../nax_gate.zig");
const kcfg = @import("hy4_row.zig");
const Arr = api.Arr;

/// Query columns of one matrix-unit fragment on NAX (`matrix_g17`).
const hb = 16;
/// Query columns per threadgroup on non-NAX SIMD (`simdgroup_float8x8`, 256 threads/TG at L=512).
const simd_hb = 8;
/// Keys a tile takes on NAX (`matrix_g17`).
const kt = 32;
/// Keys a tile takes on non-NAX SIMD (`simdgroup_float8x8`).
const simd_kt = 16;
/// Channels a latent simdgroup owns (`DT=8` on SIMD, one `sym_i8_gs16` 4-group = 64 on NAX); NAX adds one simdgroup for rope.
const slice = 64;
const msl = @import("msl.zig").attn;
pub const header = msl.header;
pub const range_source = msl.range_source;
pub const range_bf16_source = msl.range_bf16_source;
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
/// store is read to this width via `hy4_latent.rangeBf16`).
pub const Keys = @import("hy4_forward_types.zig").AttnKeys;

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
    if (api.dtype(q.pe) != .float32) return false;
    const qld = api.dtype(q.lat);
    if (qld != .float32 and !(qld == .bfloat16 and nax_gate.verifyQmmNaxAvailable() and latent == 512 and rope == 64 and ls[1] >= 64)) return false;
    if (api.dtype(keys.k_pe) != .bfloat16 or api.getShape(keys.k_pe).len != 2 or api.getShape(keys.k_pe)[1] != rope) return false;
    const cs = api.getShape(keys.c);
    if (cs.len != 2) return false;
    return api.dtype(keys.c) == .bfloat16 and cs[1] == latent and api.getShape(keys.k_pe)[0] == cs[0];
}

/// The launches made, a test's count of who reaches the core.
pub var launched: u64 = 0;

const Key = struct {
    kind: Kind,
    nax: bool,
    heads: c_int,
    rows: c_int,
    latent: c_int,
    rope: c_int,
    bf16_io: bool = false,

    fn singlePass(k: Key) bool {
        // Hy4 scopes the whole layer to exactF32, including wide prefill. Specialize this
        // product by span geometry so decode, verify and short tails keep their precision.
        return k.nax and k.latent == 512 and k.rope == 64 and k.rows >= 64;
    }

    fn queryTile(k: Key) c_int {
        return if (k.kind == .range and k.singlePass()) 2 else 1;
    }

    fn groupsY(k: Key) c_int {
        return @divTrunc(k.rows - 1, k.queryTile()) + 1;
    }
};
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const nsg = if (k.nax) @divExact(k.latent, slice) + 1 else @divExact(k.latent, slice);
    const head_block: c_int = if (k.nax) hb else simd_hb;
    const blocks = @divTrunc(k.heads + head_block - 1, head_block);
    // BF16 range attention uses KT=16 to drop TG SRAM below 16 KiB (~9.8 KiB) and halve key-fragment regs.
    const tile_k: c_int = if (k.nax and k.bf16_io) 16 else if (k.nax) kt else simd_kt;
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.heads, k.rows, k.latent }, if (k.bf16_io) .bfloat16 else .float32);
    // The softmax runs 16 threads a head of the block, so a narrow latent's few simdgroups are joined by idle ones.
    const threads = @max(nsg * 32, head_block * 16);
    cfg.grid = .{ blocks * threads, k.groupsY(), 1 };
    cfg.group = .{ threads, 1, 1 };
    for ([_]struct { []const u8, c_int }{ .{ "L", k.latent }, .{ "R", k.rope }, .{ "HB", head_block }, .{ "KT", tile_k }, .{ "NSG", nsg } }) |t|
        try cfg.addTemplate(t[0], .{ .int = t[1] });
    if (k.nax) switch (k.kind) {
        .range => try cfg.addTemplate("BQ", .{ .int = k.queryTile() }),
        .picks => try cfg.addTemplate("SINGLE", .{ .boolean = k.singlePass() }),
    };
    return cfg;
}

var kernels: [2][2]?api.Kernel = @splat(@splat(null));
var range_bf16_kernel: ?api.Kernel = null;

fn getRangeBf16Kernel() !api.Kernel {
    if (range_bf16_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_attn_range_bf16", &.{ "ql", "qp", "kc", "kp", "sink", "meta" }, &.{"out"}, range_bf16_source, header, false, false);
    range_bf16_kernel = k;
    return k;
}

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
    const use_bf16 = kind == .range and use_nax and api.dtype(q.lat) == .bfloat16 and rows >= 64 and ls[2] == 512 and api.getShape(q.pe)[2] == 64;
    if (api.dtype(q.lat) == .bfloat16 and !use_bf16) return error.InvalidShape;
    const cfg = try cfgs.get(.{ .kind = kind, .nax = use_nax, .heads = ls[0], .rows = rows, .latent = ls[2], .rope = api.getShape(q.pe)[2], .bf16_io = use_bf16 }, build);
    const k = if (use_bf16) try getRangeBf16Kernel() else try getKernel(kind, use_nax);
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
const expectError = @import("../test_expect.zig").expectError;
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

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// Prime-length N(0, 1) Gaussian table (coprime to every tested dim: 16, 32, 64, 128, 512)
/// so large KV stores fill via chunked `@memcpy` in sub-millisecond Debug time.
const gauss_period = 32749;
var gauss_f32: [gauss_period]f32 = undefined;
var gauss_bf16_f32: [gauss_period]f32 = undefined;
var gauss_ready = false;

fn ensureGauss() void {
    if (gauss_ready) return;
    var prng = std.Random.DefaultPrng.init(0x4a77_5eeda11);
    const inv: f32 = 2.0 / 8388608.0;
    var i: usize = 0;
    while (i < gauss_period) {
        const b1 = prng.next();
        const b2 = prng.next();
        const u = @as(f32, @floatFromInt(b1 & 0x7fffff)) * inv - 1.0;
        const v = @as(f32, @floatFromInt(b2 & 0x7fffff)) * inv - 1.0;
        const s = u * u + v * v;
        if (s == 0 or s >= 1.0) continue;
        const m = @sqrt(-2.0 * @log(s) / s);
        gauss_f32[i] = u * m;
        gauss_bf16_f32[i] = bf16Round(gauss_f32[i]);
        i += 1;
        if (i < gauss_period) {
            gauss_f32[i] = v * m;
            gauss_bf16_f32[i] = bf16Round(gauss_f32[i]);
            i += 1;
        }
    }
    gauss_ready = true;
}

fn bf16ToHostF32(dst: []f32, a: Arr) !void {
    try api.eval(a);
    const src = (try api.data(u16, a))[0..dst.len];
    const V8u16 = @Vector(8, u16);
    const V8u32 = @Vector(8, u32);
    const V8f = @Vector(8, f32);
    const shift16: V8u32 = @splat(16);
    var i: usize = 0;
    while (i + 8 <= dst.len) : (i += 8) {
        const u: V8u32 = @as(V8u16, src[i..][0..8].*);
        dst[i..][0..8].* = @as(V8f, @bitCast(u << shift16));
    }
    while (i < dst.len) : (i += 1) dst[i] = @bitCast(@as(u32, src[i]) << 16);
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

    fn fillNorm(prng: *std.Random.DefaultPrng, dst: []f32, scale: f32, bf16_rounded: bool) void {
        ensureGauss();
        const src = if (bf16_rounded) &gauss_bf16_f32 else &gauss_f32;
        var off = @as(usize, @intCast(prng.next() % gauss_period));
        if (scale == 1.0) {
            var pos: usize = 0;
            while (pos < dst.len) {
                const take = @min(gauss_period - off, dst.len - pos);
                @memcpy(dst[pos..][0..take], src[off..][0..take]);
                pos += take;
                off = 0;
            }
            return;
        }
        for (dst) |*d| {
            d.* = src[off] * scale;
            off += 1;
            if (off == gauss_period) off = 0;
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
        fillNorm(&local, x.ql, q_std, false);
        fillNorm(&local, x.qp, q_std, false);
        fillNorm(&local, x.kc, 1.0, !outlier);
        if (outlier) {
            for (0..nu) |row| x.kc[row * lu + 3] *= 30;
            for (x.kc) |*e| e.* = bf16Round(e.*);
        }
        fillNorm(&local, x.kp, 1.0, true);
        fillNorm(&local, x.sinks, 1.5, false);
        if (outlier) for (0..hu * tu) |i| {
            x.ql[i * lu + 3] *= 4;
        };
        return x;
    }

    fn deinit(x: Host) void {
        for ([_][]f32{ x.ql, x.qp, x.kc, x.kp, x.sinks }) |v| testing.allocator.free(v);
    }

    fn uploadBf16(o: *Ops, src: []const f32, shape: []const c_int) !Arr {
        const tmp = try testing.allocator.alloc(u16, src.len);
        defer testing.allocator.free(tmp);
        const V8f = @Vector(8, f32);
        const V8u32 = @Vector(8, u32);
        const V8u16 = @Vector(8, u16);
        const rounding: V8u32 = @splat(0x7fff);
        const shift16: V8u32 = @splat(16);
        const one: V8u32 = @splat(1);
        var i: usize = 0;
        while (i + 8 <= src.len) : (i += 8) {
            const u: V8u32 = @bitCast(@as(V8f, src[i..][0..8].*));
            tmp[i..][0..8].* = @as(V8u16, @truncate((u +% rounding +% ((u >> shift16) & one)) >> shift16));
        }
        while (i < src.len) : (i += 1) tmp[i] = f32ToBf16(src[i]);
        return o.own(try api.newData(tmp.ptr, shape, .bfloat16));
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
            .keys = .{ .c = try uploadBf16(o, x.kc, &.{ n, lat }), .k_pe = try uploadBf16(o, x.kp, &.{ n, rp }) },
            .sinks = try o.own(try api.newData(x.sinks.ptr, &.{h}, .float32)),
        };
    }

    fn truthRow(x: Host, scale: f64, keys: []const []u32, out: []f64, hh: usize, hb_n: usize, l: usize, score_buf: []f64) void {
        const V4f = @Vector(4, f32);
        const V4d = @Vector(4, f64);
        const lu = x.latent;
        const ru = x.rope;
        const l4 = lu / 4;
        const r4 = ru / 4;
        const max_k = score_buf.len / 4;
        std.debug.assert(lu <= 512 and ru <= 64 and lu % 4 == 0 and ru % 4 == 0);
        @setRuntimeSafety(false);

        var qf: [4][128]V4d = undefined;
        var qpf: [4][16]V4d = undefined;
        var o_blk: [4][128]V4d = undefined;

        const ks = keys[l];
        const zero_v: V4d = @splat(0);
        var m: [4]f64 = undefined;
        for (0..hb_n) |b| {
            const ql_src: [*]align(@alignOf(f32)) const V4f = @ptrCast(x.ql[((hh + b) * x.t + l) * lu ..].ptr);
            for (0..l4) |di| qf[b][di] = ql_src[di];
            const qp_src: [*]align(@alignOf(f32)) const V4f = @ptrCast(x.qp[((hh + b) * x.t + l) * ru ..].ptr);
            for (0..r4) |di| qpf[b][di] = qp_src[di];
            m[b] = x.sinks[hh + b];
            @memset(o_blk[b][0..l4], zero_v);
        }
        if (hb_n == 4) {
            const q0 = &qf[0];
            const q1 = &qf[1];
            const q2 = &qf[2];
            const q3 = &qf[3];
            const qp0 = &qpf[0];
            const qp1 = &qpf[1];
            const qp2 = &qpf[2];
            const qp3 = &qpf[3];
            const s0 = score_buf[0 * max_k ..][0..ks.len];
            const s1 = score_buf[1 * max_k ..][0..ks.len];
            const s2 = score_buf[2 * max_k ..][0..ks.len];
            const s3 = score_buf[3 * max_k ..][0..ks.len];
            for (ks, 0..) |j, ji| {
                const kv_src: [*]align(@alignOf(f32)) const V4f = @ptrCast(x.kc[j * lu ..].ptr);
                const kr_src: [*]align(@alignOf(f32)) const V4f = @ptrCast(x.kp[j * ru ..].ptr);
                var a0: V4d = @splat(0);
                var a1: V4d = @splat(0);
                var a2: V4d = @splat(0);
                var a3: V4d = @splat(0);
                var di: usize = 0;
                while (di + 4 <= l4) : (di += 4) {
                    inline for (0..4) |u| {
                        const kv: V4d = kv_src[di + u];
                        a0 = @mulAdd(V4d, q0[di + u], kv, a0);
                        a1 = @mulAdd(V4d, q1[di + u], kv, a1);
                        a2 = @mulAdd(V4d, q2[di + u], kv, a2);
                        a3 = @mulAdd(V4d, q3[di + u], kv, a3);
                    }
                }
                while (di < l4) : (di += 1) {
                    const kv: V4d = kv_src[di];
                    a0 = @mulAdd(V4d, q0[di], kv, a0);
                    a1 = @mulAdd(V4d, q1[di], kv, a1);
                    a2 = @mulAdd(V4d, q2[di], kv, a2);
                    a3 = @mulAdd(V4d, q3[di], kv, a3);
                }
                var ri: usize = 0;
                while (ri + 4 <= r4) : (ri += 4) {
                    inline for (0..4) |u| {
                        const kr: V4d = kr_src[ri + u];
                        a0 = @mulAdd(V4d, qp0[ri + u], kr, a0);
                        a1 = @mulAdd(V4d, qp1[ri + u], kr, a1);
                        a2 = @mulAdd(V4d, qp2[ri + u], kr, a2);
                        a3 = @mulAdd(V4d, qp3[ri + u], kr, a3);
                    }
                }
                while (ri < r4) : (ri += 1) {
                    const kr: V4d = kr_src[ri];
                    a0 = @mulAdd(V4d, qp0[ri], kr, a0);
                    a1 = @mulAdd(V4d, qp1[ri], kr, a1);
                    a2 = @mulAdd(V4d, qp2[ri], kr, a2);
                    a3 = @mulAdd(V4d, qp3[ri], kr, a3);
                }
                const v0 = @reduce(.Add, a0) * scale;
                const v1 = @reduce(.Add, a1) * scale;
                const v2 = @reduce(.Add, a2) * scale;
                const v3 = @reduce(.Add, a3) * scale;
                s0[ji] = v0;
                s1[ji] = v1;
                s2[ji] = v2;
                s3[ji] = v3;
                m[0] = @max(m[0], v0);
                m[1] = @max(m[1], v1);
                m[2] = @max(m[2], v2);
                m[3] = @max(m[3], v3);
            }
            var den: [4]f64 = .{
                @exp(@as(f64, x.sinks[hh + 0]) - m[0]),
                @exp(@as(f64, x.sinks[hh + 1]) - m[1]),
                @exp(@as(f64, x.sinks[hh + 2]) - m[2]),
                @exp(@as(f64, x.sinks[hh + 3]) - m[3]),
            };
            const o0 = &o_blk[0];
            const o1 = &o_blk[1];
            const o2 = &o_blk[2];
            const o3 = &o_blk[3];
            for (ks, 0..) |j, ji| {
                const d0 = s0[ji] - m[0];
                const d1 = s1[ji] - m[1];
                const d2 = s2[ji] - m[2];
                const d3 = s3[ji] - m[3];
                const ok0 = d0 >= -60.0;
                const ok1 = d1 >= -60.0;
                const ok2 = d2 >= -60.0;
                const ok3 = d3 >= -60.0;
                if (!(ok0 or ok1 or ok2 or ok3)) continue;
                const p0: f64 = if (ok0) @exp(d0) else 0;
                const p1: f64 = if (ok1) @exp(d1) else 0;
                const p2: f64 = if (ok2) @exp(d2) else 0;
                const p3: f64 = if (ok3) @exp(d3) else 0;
                den[0] += p0;
                den[1] += p1;
                den[2] += p2;
                den[3] += p3;
                const pv0: V4d = @splat(p0);
                const pv1: V4d = @splat(p1);
                const pv2: V4d = @splat(p2);
                const pv3: V4d = @splat(p3);
                const kv_src: [*]align(@alignOf(f32)) const V4f = @ptrCast(x.kc[j * lu ..].ptr);
                var di: usize = 0;
                if (ok0 and ok1 and ok2 and ok3) {
                    while (di + 4 <= l4) : (di += 4) {
                        inline for (0..4) |u| {
                            const kv: V4d = kv_src[di + u];
                            o0[di + u] = @mulAdd(V4d, pv0, kv, o0[di + u]);
                            o1[di + u] = @mulAdd(V4d, pv1, kv, o1[di + u]);
                            o2[di + u] = @mulAdd(V4d, pv2, kv, o2[di + u]);
                            o3[di + u] = @mulAdd(V4d, pv3, kv, o3[di + u]);
                        }
                    }
                    while (di < l4) : (di += 1) {
                        const kv: V4d = kv_src[di];
                        o0[di] = @mulAdd(V4d, pv0, kv, o0[di]);
                        o1[di] = @mulAdd(V4d, pv1, kv, o1[di]);
                        o2[di] = @mulAdd(V4d, pv2, kv, o2[di]);
                        o3[di] = @mulAdd(V4d, pv3, kv, o3[di]);
                    }
                } else {
                    while (di < l4) : (di += 1) {
                        const kv: V4d = kv_src[di];
                        if (ok0) o0[di] = @mulAdd(V4d, pv0, kv, o0[di]);
                        if (ok1) o1[di] = @mulAdd(V4d, pv1, kv, o1[di]);
                        if (ok2) o2[di] = @mulAdd(V4d, pv2, kv, o2[di]);
                        if (ok3) o3[di] = @mulAdd(V4d, pv3, kv, o3[di]);
                    }
                }
            }
            for (0..4) |b| {
                const od: [*]align(@alignOf(f64)) V4d = @ptrCast(out[((hh + b) * x.t + l) * lu ..].ptr);
                const iv: V4d = @splat(1.0 / den[b]);
                for (0..l4) |di| od[di] = o_blk[b][di] * iv;
            }
        } else {
            for (ks, 0..) |j, ji| {
                const kv_src: [*]align(@alignOf(f32)) const V4f = @ptrCast(x.kc[j * lu ..].ptr);
                const kr_src: [*]align(@alignOf(f32)) const V4f = @ptrCast(x.kp[j * ru ..].ptr);
                for (0..hb_n) |b| {
                    var acc: V4d = @splat(0);
                    for (0..l4) |di| acc = @mulAdd(V4d, qf[b][di], @as(V4d, kv_src[di]), acc);
                    for (0..r4) |di| acc = @mulAdd(V4d, qpf[b][di], @as(V4d, kr_src[di]), acc);
                    const sv = @reduce(.Add, acc) * scale;
                    score_buf[b * max_k + ji] = sv;
                    m[b] = @max(m[b], sv);
                }
            }
            var den: [4]f64 = undefined;
            for (0..hb_n) |b| den[b] = @exp(@as(f64, x.sinks[hh + b]) - m[b]);
            for (ks, 0..) |j, ji| {
                var any = false;
                var ps: [4]f64 = .{ 0, 0, 0, 0 };
                for (0..hb_n) |b| {
                    const diff = score_buf[b * max_k + ji] - m[b];
                    if (diff >= -60.0) {
                        ps[b] = @exp(diff);
                        den[b] += ps[b];
                        any = true;
                    }
                }
                if (!any) continue;
                const kv_src: [*]align(@alignOf(f32)) const V4f = @ptrCast(x.kc[j * lu ..].ptr);
                for (0..hb_n) |b| {
                    if (ps[b] == 0) continue;
                    const pv: V4d = @splat(ps[b]);
                    for (0..l4) |di| o_blk[b][di] = @mulAdd(V4d, pv, @as(V4d, kv_src[di]), o_blk[b][di]);
                }
            }
            for (0..hb_n) |b| {
                const od: [*]align(@alignOf(f64)) V4d = @ptrCast(out[((hh + b) * x.t + l) * lu ..].ptr);
                const iv: V4d = @splat(1.0 / den[b]);
                for (0..l4) |di| od[di] = o_blk[b][di] * iv;
            }
        }
    }

    /// The f64 truth of the attended latent [H, T, latent]: row `l` reads the key rows `keys[l]` and each head's sink logit
    /// beside them, the scores scaled by `scale`.
    fn truth(x: Host, scale: f64, keys: []const []u32) ![]f64 {
        const out = try testing.allocator.alloc(f64, x.h * x.t * x.latent);
        errdefer testing.allocator.free(out);
        var max_k: usize = 1;
        for (keys) |ks| max_k = @max(max_k, ks.len);
        const work = x.h * x.t * max_k;
        const n_hb = (x.h + 3) / 4;
        const total_tasks = n_hb * x.t;
        const cpu = std.Thread.getCpuCount() catch 8;
        const max_threads: usize = @min(cpu, 32);
        const n_threads: usize = if (work >= 32_768 and total_tasks >= 2) @min(total_tasks, max_threads) else 1;
        const stride = 4 * max_k;
        if (n_threads <= 1) {
            const score = try testing.allocator.alloc(f64, stride);
            defer testing.allocator.free(score);
            for (0..x.t) |l| {
                var hh: usize = 0;
                while (hh < x.h) {
                    const hb_n = @min(@as(usize, 4), x.h - hh);
                    x.truthRow(scale, keys, out, hh, hb_n, l, score);
                    hh += hb_n;
                }
            }
            return out;
        }
        const Ctx = struct {
            x: Host,
            scale: f64,
            keys: []const []u32,
            out: []f64,
            n_hb: usize,
            total_tasks: usize,
            next_task: *std.atomic.Value(usize),
            score: []f64,
            fn run(ctx: *@This()) void {
                while (true) {
                    const task = ctx.next_task.fetchAdd(1, .monotonic);
                    if (task >= ctx.total_tasks) break;
                    // Order row-major so peer threads working on the same row hit the same key rows in cache.
                    const l = task / ctx.n_hb;
                    const hb_idx = task % ctx.n_hb;
                    const hh = hb_idx * 4;
                    const hb_n = @min(@as(usize, 4), ctx.x.h - hh);
                    ctx.x.truthRow(ctx.scale, ctx.keys, ctx.out, hh, hb_n, l, ctx.score);
                }
            }
        };
        const scores = try testing.allocator.alloc(f64, n_threads * stride);
        defer testing.allocator.free(scores);
        var next_task = std.atomic.Value(usize).init(0);
        var ctxs: [32]Ctx = undefined;
        var threads: [31]std.Thread = undefined;
        var spawned: usize = 0;
        defer for (threads[0..spawned]) |th| th.join();
        for (0..n_threads) |ti| {
            ctxs[ti] = .{
                .x = x,
                .scale = scale,
                .keys = keys,
                .out = out,
                .n_hb = n_hb,
                .total_tasks = total_tasks,
                .next_task = &next_task,
                .score = scores[ti * stride ..][0..stride],
            };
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
        // Mid-width NSG=4 (L=256), odd head count > HB=8 (H=11), non-multiple-of-8 rope (R=12), non-multiple-of-16 keys.
        .{ .h = 11, .latent = 256, .rope = 12, .t = 9, .n = 17, .p0 = 8, .window = 0 },
        .{ .h = 11, .latent = 256, .rope = 64, .t = 7, .n = 35, .p0 = 28, .window = 19 },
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
        const got0 = try o.own(try range(es, arr.q, arr.keys, arr.sinks, scale, c.p0, c.window, 0, c.t));
        var got1: ?Arr = null;
        if (check_simd) {
            const simd = device.withProfile(device.simdOnly());
            defer simd.end();
            try testing.expect(applies(es, arr.q, arr.keys, arr.sinks));
            got1 = try o.own(try range(es, arr.q, arr.keys, arr.sinks, scale, c.p0, c.window, 0, c.t));
        }
        // Overlap CPU f64 truth computation with GPU kernel execution.
        if (got1) |g1| try api.asyncEval(&.{ got0, g1 }) else try api.asyncEval(&.{got0});
        const want = try x.truth(scale, lists);
        defer testing.allocator.free(want);
        if (got1) |g1| try api.evalAll(&.{ got0, g1 }) else try api.evalAll(&.{got0});
        const d0 = drift(try api.data(f32, got0), want);
        if (trace()) std.debug.print("hy4 attn range case {d} (simd=false): drift {e}\n", .{ ci, d0 });
        try testing.expect(d0 <= c.bar);
        if (got1) |g1| {
            const d1 = drift(try api.data(f32, g1), want);
            if (trace()) std.debug.print("hy4 attn range case {d} (simd=true): drift {e}\n", .{ ci, d1 });
            try testing.expect(d1 <= c.bar);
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
        // Mid-width NSG=4 (L=256), odd head count > HB=8 (H=11), non-multiple-of-8 rope (R=12), odd S=17.
        .{ .h = 11, .latent = 256, .rope = 12, .t = 5, .n = 29, .s = 17, .kv8 = false },
        .{ .h = 11, .latent = 256, .rope = 64, .t = 5, .n = 41, .s = 35, .kv8 = true },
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
        if (qk8 != null) try bf16ToHostF32(x.kc, keys.c);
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
        try testing.expect(applies(es, arr.q, keys, arr.sinks));
        const got0 = try o.own(try picks(es, arr.q, keys, rows_idx, keep, arr.sinks, scale, 0));
        var got1: ?Arr = null;
        if (check_simd) {
            const simd = device.withProfile(device.simdOnly());
            defer simd.end();
            try testing.expect(applies(es, arr.q, keys, arr.sinks));
            got1 = try o.own(try picks(es, arr.q, keys, rows_idx, keep, arr.sinks, scale, 0));
        }
        if (got1) |g1| try api.asyncEval(&.{ got0, g1 }) else try api.asyncEval(&.{got0});
        const want = try x.truth(scale, lists);
        defer testing.allocator.free(want);
        if (got1) |g1| try api.evalAll(&.{ got0, g1 }) else try api.evalAll(&.{got0});
        const d0 = drift(try api.data(f32, got0), want);
        if (trace()) std.debug.print("hy4 attn picks case {d} (simd=false): drift {e}\n", .{ ci, d0 });
        try testing.expect(d0 <= bar);
        if (got1) |g1| {
            const d1 = drift(try api.data(f32, g1), want);
            if (trace()) std.debug.print("hy4 attn picks case {d} (simd=true): drift {e}\n", .{ ci, d1 });
            try testing.expect(d1 <= bar);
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
        const chain_arr = try o.contiguous(try fwd.causalLatent(&o, arr.q.lat, arr.q.pe, arr.keys.c, arr.keys.k_pe, w, g, .{ .causal = .{ .p0 = c.p0, .window = c.window } }));
        const lists = try testing.allocator.alloc([]u32, x.t);
        defer freeLists(lists);
        for (lists, 0..) |*l, i| {
            const pos: usize = @as(usize, @intCast(c.p0)) + i;
            const c0: usize = if (c.window > 0 and pos + 1 > @as(usize, @intCast(c.window))) pos + 1 - @as(usize, @intCast(c.window)) else 0;
            const c1 = @min(pos, @as(usize, @intCast(c.n)) - 1);
            l.* = try testing.allocator.alloc(u32, c1 + 1 - c0);
            for (l.*, 0..) |*e, j| e.* = @intCast(c0 + j);
        }
        const got0 = try o.own(try range(es, arr.q, arr.keys, arr.sinks, scale, c.p0, c.window, 0, c.t));
        var got1: ?Arr = null;
        if (check_simd) {
            const simd = device.withProfile(device.simdOnly());
            defer simd.end();
            got1 = try o.own(try range(es, arr.q, arr.keys, arr.sinks, scale, c.p0, c.window, 0, c.t));
        }
        if (got1) |g1| try api.asyncEval(&.{ chain_arr, got0, g1 }) else try api.asyncEval(&.{ chain_arr, got0 });
        const want = try x.truth(scale, lists);
        defer testing.allocator.free(want);
        if (got1) |g1| try api.evalAll(&.{ chain_arr, got0, g1 }) else try api.evalAll(&.{ chain_arr, got0 });
        const d_chain = drift(try api.data(f32, chain_arr), want);
        const d0 = drift(try api.data(f32, got0), want);
        if (trace()) std.debug.print("hy4 attn outliers {s} (simd=false): core {e} chain {e}\n", .{ c.name, d0, d_chain });
        if (!(d0 <= c.bar and d0 <= @max(d_chain * 2.0, bar))) {
            std.debug.print("hy4 attn outliers {s}: core {e} > bar {e} (chain {e})\n", .{ c.name, d0, c.bar, d_chain });
            return error.TestUnexpectedResult;
        }
        if (got1) |g1| {
            const d1 = drift(try api.data(f32, g1), want);
            if (trace()) std.debug.print("hy4 attn outliers {s} (simd=true): core {e} chain {e}\n", .{ c.name, d1, d_chain });
            if (!(d1 <= c.bar and d1 <= @max(d_chain * 2.0, bar))) {
                std.debug.print("hy4 attn outliers {s}: core {e} > bar {e} (chain {e})\n", .{ c.name, d1, c.bar, d_chain });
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

test "hy4 attn wide NAX prefill pairs range rows only and covers the odd tail" {
    var k: Key = .{ .kind = .range, .nax = true, .heads = 64, .rows = 257, .latent = 512, .rope = 64 };
    try testing.expect(k.singlePass());
    try testing.expectEqual(129, k.groupsY());
    k.kind = .picks;
    try testing.expect(k.singlePass());
    try testing.expectEqual(257, k.groupsY());
    k.nax = false;
    try testing.expect(!k.singlePass());
    k.nax = true;
    k.rows = 8;
    try testing.expect(!k.singlePass());
}

test "hy4 attn wide NAX: sliding and picked one-hot values isolate both window edges and the sink" {
    try api.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const t = 65;
    const w = 32;
    const n = t + w - 1;
    var prng = std.Random.DefaultPrng.init(0x65ab);
    const x = try Host.init(prng.random(), 2, 512, 64, t + 1, n, 1, false);
    defer x.deinit();
    for ([_][]f32{ x.ql, x.qp, x.kc, x.kp, x.sinks }) |v| @memset(v, 0);
    for (0..n) |j| x.kc[j * 512 + j] = 1;
    var ids: [t * (w + 1)]u32 = @splat(0xffff_ffff);
    var keep: [ids.len]bool = @splat(false);
    for (0..t) |i| {
        x.ql[(i + 1) * 512 + i + w - 1] = 1;
        for (0..w) |j| {
            const slot = i * (w + 1) + j + 1;
            ids[slot] = @intCast(i + j);
            keep[slot] = true;
        }
    }
    const a = try x.arrays(&o, true);
    const rows = try o.own(try api.newData(&ids, &.{ t, w + 1 }, .uint32));
    const mask = try o.own(try api.newData(&keep, &.{ t, w + 1 }, .bool_));
    const dense = try o.own(try range(es, a.q, a.keys, a.sinks, std.math.ln2, w - 1, w, 1, t));
    const compact = try o.own(try range(es, .{ .lat = try o.cast(a.q.lat, .bfloat16), .pe = a.q.pe }, a.keys, a.sinks, std.math.ln2, w - 1, w, 1, t));
    const rounded = try o.cast(dense, .bfloat16);
    try api.evalAll(&.{ compact, rounded });
    try testing.expectEqualSlices(u16, try api.data(u16, rounded), try api.data(u16, compact));
    const sparse = try o.own(try picks(es, a.q, a.keys, rows, mask, a.sinks, std.math.ln2, 1));
    try api.evalAll(&.{ dense, sparse });
    // Head zero doubles the newest key. Head one is uniform. Both include a unit sink.
    for ([_]Arr{ dense, sparse }) |result| {
        const data = try api.data(f32, result);
        for (0..t) |i| for (0..n) |j| {
            const weight: f32 = if (j < i or j >= i + w) 0 else if (j == i + w - 1) 2 else 1;
            try testing.expectApproxEqAbs(weight / (w + 2), data[i * 512 + j], 1e-6);
            const uniform: f32 = if (j >= i and j < i + w) 1 else 0;
            try testing.expectApproxEqAbs(uniform / (w + 1), data[(t + i) * 512 + j], 1e-6);
        };
    }
}

test "hy4 attn simd: non-zero row0 and bfloat16 sinks match f64 truth on range and picks" {
    try api.requireGpu();
    const device = @import("sushi_trellis").device;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const simd = device.withProfile(device.simdOnly());
    defer simd.end();

    var prng = std.Random.DefaultPrng.init(0x51ad_b16);
    const rnd = prng.random();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const h: c_int = 11;
    const lat: c_int = 256;
    const rope_d: c_int = 12;
    const row0: c_int = 3;
    const rows_n: c_int = 5;
    const total_t: c_int = row0 + rows_n;
    const n: c_int = 23;
    const x = try Host.init(rnd, h, lat, rope_d, total_t, n, 2.0, false);
    defer x.deinit();
    for (x.sinks) |*sv| sv.* = bf16Round(sv.*);
    const a = try x.arrays(&o, true);
    const sinks_bf = try Host.uploadBf16(&o, x.sinks, &.{h});
    const scale: f32 = 1.0 / 16.0;

    // Range with row0 = 3 and sliding window 11.
    const got_r = try o.own(try range(es, a.q, a.keys, sinks_bf, scale, 10, 11, row0, rows_n));
    // Picks with row0 = 3 and S = 19 (non-multiple of KT=16).
    const s_w: c_int = 19;
    var idx: [rows_n * s_w]u32 = undefined;
    var kept: [rows_n * s_w]bool = undefined;
    for (&idx, &kept) |*d, *k| {
        d.* = rnd.uintLessThan(u32, @intCast(n));
        k.* = rnd.uintLessThan(u32, 4) != 0;
    }
    const rows_idx = try o.own(try api.newData(&idx, &.{ rows_n, s_w }, .uint32));
    const keep_arr = try o.own(try api.newData(&kept, &.{ rows_n, s_w }, .bool_));
    const got_p = try o.own(try picks(es, a.q, a.keys, rows_idx, keep_arr, sinks_bf, scale, row0));
    try api.evalAll(&.{ got_r, got_p });

    // Build f64 truth for the `row0..row0+rows_n` slice by projecting `x`'s query rows.
    const sub: Host = .{
        .h = x.h,
        .t = @intCast(rows_n),
        .latent = x.latent,
        .rope = x.rope,
        .ql = try testing.allocator.alloc(f32, x.h * @as(usize, @intCast(rows_n)) * x.latent),
        .qp = try testing.allocator.alloc(f32, x.h * @as(usize, @intCast(rows_n)) * x.rope),
        .kc = x.kc,
        .kp = x.kp,
        .sinks = x.sinks,
    };
    defer {
        testing.allocator.free(sub.ql);
        testing.allocator.free(sub.qp);
    }
    for (0..x.h) |hi| {
        for (0..@as(usize, @intCast(rows_n))) |ri| {
            @memcpy(sub.ql[(hi * sub.t + ri) * x.latent ..][0..x.latent], x.ql[(hi * x.t + @as(usize, @intCast(row0)) + ri) * x.latent ..][0..x.latent]);
            @memcpy(sub.qp[(hi * sub.t + ri) * x.rope ..][0..x.rope], x.qp[(hi * x.t + @as(usize, @intCast(row0)) + ri) * x.rope ..][0..x.rope]);
        }
    }
    const r_lists = try testing.allocator.alloc([]u32, sub.t);
    defer freeLists(r_lists);
    for (r_lists, 0..) |*l, i| {
        const pos = 10 + i;
        const c0 = if (pos + 1 > 11) pos + 1 - 11 else 0;
        const c1 = @min(pos, @as(usize, @intCast(n)) - 1);
        l.* = try testing.allocator.alloc(u32, c1 + 1 - c0);
        for (l.*, 0..) |*e, j| e.* = @intCast(c0 + j);
    }
    const want_r = try sub.truth(scale, r_lists);
    defer testing.allocator.free(want_r);
    try testing.expect(drift(try api.data(f32, got_r), want_r) <= bar);

    const p_lists = try testing.allocator.alloc([]u32, sub.t);
    defer freeLists(p_lists);
    for (p_lists, 0..) |*l, i| {
        var k: usize = 0;
        l.* = try testing.allocator.alloc(u32, @intCast(s_w));
        for (0..@as(usize, @intCast(s_w))) |j| if (kept[i * @as(usize, @intCast(s_w)) + j]) {
            l.*[k] = idx[i * @as(usize, @intCast(s_w)) + j];
            k += 1;
        };
        l.* = try testing.allocator.realloc(l.*, k);
    }
    const want_p = try sub.truth(scale, p_lists);
    defer testing.allocator.free(want_p);
    try testing.expect(drift(try api.data(f32, got_p), want_p) <= bar);
}

test "hy4 attn range_bf16 KT=16: matches f64 truth within BF16 precision across sliding windows and odd tail" {
    try api.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const scale: f32 = 1.0 / @sqrt(576.0);
    const t: c_int = 67;
    const w: c_int = 48;
    const n: c_int = 128;
    var prng = std.Random.DefaultPrng.init(0x16a7);
    const x = try Host.init(prng.random(), 16, 512, 64, @intCast(t), @intCast(n), 1, false);
    defer x.deinit();
    const a = try x.arrays(&o, true);
    const ql_bf = try o.cast(a.q.lat, .bfloat16);
    const f32_out = try o.own(try range(es, .{ .lat = try o.cast(ql_bf, .float32), .pe = a.q.pe }, a.keys, a.sinks, scale, 40, w, 0, t));
    const bf_out = try o.own(try range(es, .{ .lat = ql_bf, .pe = a.q.pe }, a.keys, a.sinks, scale, 40, w, 0, t));
    try testing.expectEqual(api.Dtype.bfloat16, api.dtype(bf_out));
    // BF16 handoff refuses short spans (<64 rows) and picked attention cleanly.
    try testing.expect(!applies(es, .{ .lat = try o.slice(ql_bf, 1, 0, 63), .pe = try o.slice(a.q.pe, 1, 0, 63) }, a.keys, a.sinks));
    try expectError(error.InvalidShape, range(es, .{ .lat = ql_bf, .pe = a.q.pe }, a.keys, a.sinks, scale, 40, w, 0, 63));
    const bf_f32 = try o.cast(bf_out, .float32);
    try api.evalAll(&.{ f32_out, bf_out, bf_f32 });
    const want = try api.data(f32, f32_out);
    const got = try api.data(f32, bf_f32);
    try testing.expectEqual(want.len, got.len);
    var max_abs: f32 = 0;
    for (want, got) |wv, gv| {
        try testing.expect(std.math.isFinite(gv));
        max_abs = @max(max_abs, @abs(wv - gv));
    }
    try testing.expect(max_abs <= 1e-2);
}
