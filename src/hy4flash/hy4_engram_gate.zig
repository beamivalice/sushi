//! Engram's gate chain (`fwd.engram`) in a few launches, each element the ops' bytes: the per-head norms of the table
//! rows in one launch (`rms_single_row` per head, each head's weight read as stored), the value's bias add and square
//! in one, and the write into the streams in one (the value's RMS, `γ`, each stream's gate from its key·query sum,
//! `σ_c`, the live mask and the add into the streams), all in the ops' f32 order with no fma contraction. The linears
//! and the two row sums (MLX's reduce) stay as they were; the key and query norms are `hy4_norm`'s launches.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const kcfg = @import("hy4_row.zig");

const max_heads = 32;
const max_streams = 8;

/// MLX's Sigmoid and Maximum functors on a float (`unary_ops.h`, `binary_ops.h`; the engine's `sushi_*`).
const msl = @import("msl.zig").engram_gate;
pub const header = msl.header;
pub const heads_body = msl.heads_body;
pub const value_source = msl.value_source;
pub const value_f16_source = msl.value_f16_source;
pub const key_rms_f16_source = msl.key_rms_f16_source;
pub const delta_body = msl.delta_body;

const Made = struct { n: usize = 0, kernel: ?api.Kernel = null };
var heads_kernels: [max_heads + 1]Made = @splat(.{});
var delta_kernels: [max_streams + 1]Made = @splat(.{});
var value_kernel: ?api.Kernel = null;
var value_f16_kernel: ?api.Kernel = null;
var key_rms_f16_kernel: ?api.Kernel = null;

fn newKernel(name: []const u8, ins: []const []const u8, outs: []const []const u8, src: []const u8) !api.Kernel {
    return api.createKernel(name, ins, outs, src, header, false, false);
}

const gpa = std.heap.c_allocator;

const Kind = enum { heads, value, key_rms_f16, delta };
/// `a`, `b`, `c` the shape (rows, heads or streams, width), `dt` the rows' dtype, `f` ε's bits.
const Key = struct { kind: Kind, a: c_int, b: c_int, c: c_int = 0, dt: api.Dtype = .float32, f: c_int = 0 };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    switch (k.kind) {
        .heads => {
            const group = 32 * @divFloor(@divFloor(k.c + 3, 4) + 31, 32);
            try cfg.addOutput(&.{ k.a, k.b * k.c }, .float32);
            cfg.grid = .{ k.a * k.b * group, 1, 1 };
            cfg.group = .{ group, 1, 1 };
            try cfg.addTemplate("T", .{ .dtype = k.dt });
            try cfg.addTemplate("D", .{ .int = k.c });
            try cfg.addTemplate("NH", .{ .int = k.b });
            try cfg.addTemplate("EPS", .{ .int = k.f });
        },
        .value => {
            for (0..2) |_| try cfg.addOutput(&.{ k.a, k.b }, .float32);
            cfg.grid = .{ k.b, k.a, 1 };
            cfg.group = .{ @min(k.b, 256), 1, 1 };
        },
        .key_rms_f16 => {
            const group = 32 * @divFloor(@divFloor(k.b + 3, 4) + 31, 32);
            try cfg.addOutput(&.{ k.a, k.b }, .float32);
            cfg.grid = .{ k.a * group, 1, 1 };
            cfg.group = .{ group, 1, 1 };
            try cfg.addTemplate("D", .{ .int = k.b });
            try cfg.addTemplate("EPS", .{ .int = k.f });
        },
        .delta => {
            try cfg.addOutput(&.{ k.a, k.b, k.c }, .float32);
            cfg.grid = .{ k.c, k.b, k.a };
            cfg.group = .{ @min(k.c, 256), 1, 1 };
            try cfg.addTemplate("D", .{ .int = k.c });
            try cfg.addTemplate("NC", .{ .int = k.b });
            try cfg.addTemplate("EPS", .{ .int = k.f });
            try cfg.addTemplate("INV_N", .{ .int = kcfg.bits(@floatCast(1.0 / @as(f64, @floatFromInt(k.c)))) });
            try cfg.addTemplate("INV_SQRT_D", .{ .int = kcfg.bits(1.0 / @sqrt(@as(f32, @floatFromInt(k.c)))) });
        },
    }
    return cfg;
}

/// A kernel whose inputs include `n` numbered ones (`<stem>0..`), the body choosing the one at `index` as `chosen`.
fn numberedKernel(slot: *Made, name: []const u8, fixed: []const []const u8, stems: []const []const u8, chosen: []const []const u8, index: []const u8, n: usize, body: []const u8, no_contract: bool) !api.Kernel {
    if (slot.kernel) |k| return k;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(gpa);
    // The pragma opens the body (it must lead its block); the norm's body keeps MLX's own contraction.
    if (no_contract) try src.appendSlice(gpa, "#pragma clang fp contract(off)\n");
    var names: std.ArrayList([]const u8) = .empty;
    defer {
        for (names.items[fixed.len..]) |p| gpa.free(p);
        names.deinit(gpa);
    }
    try names.appendSlice(gpa, fixed);
    for (stems, chosen) |stem, as| {
        try src.print(gpa, "auto {s} = ", .{as});
        for (0..n) |i| {
            if (i + 1 < n) try src.print(gpa, "{s} == {d} ? {s}{d} : ", .{ index, i, stem, i }) else try src.print(gpa, "{s}{d};\n", .{ stem, i });
            const owned = try std.fmt.allocPrint(gpa, "{s}{d}", .{ stem, i });
            names.append(gpa, owned) catch |e| {
                gpa.free(owned);
                return e;
            };
        }
    }
    try src.appendSlice(gpa, body);
    const k = try newKernel(name, names.items, &.{"out"}, src.items);
    slot.* = .{ .n = n, .kernel = k };
    return k;
}

/// Whether the launches take a forward's Engram: a GPU stream, f32 rows [T, H, hd] and streams [T, C, D], with
/// precompiled head/stream counts (H ∈ {4, 16}, C = 4) and widths within the single-row norm.
pub fn applies(s: api.Stream, h: Arr, rows: Arr, heads: usize, streams: usize) bool {
    const hs = api.getShape(h);
    const rs = api.getShape(rows);
    return api.streamIsGpu(s) and hs.len == 3 and rs.len == 3 and hs[0] > 0 and rs[0] == hs[0] and
        api.dtype(rows) == .float32 and (api.dtype(h) == .float32 or api.dtype(h) == .bfloat16) and
        (heads == 4 or heads == 16) and streams == 4 and rs[1] == heads and hs[1] == streams and
        rs[2] > 0 and rs[2] <= 4096 and hs[2] > 0 and hs[2] <= 4096;
}

/// Each head's rows normed by its own weight (`norm(r_j, w_j, eps)`), joined: `rows` [T, H, hd] → [T, H·hd] f32.
pub fn headNorms(_: api.Stream, rows: Arr, weights: []const Arr, eps: f32) !Arr {
    const sh = api.getShape(rows);
    const nh = weights.len;
    if (nh != 4 and nh != 16) return error.InvalidShape;
    const k = try numberedKernel(&heads_kernels[nh], "sushi_hy4_engram_heads", &.{"x"}, &.{"w"}, &.{"hw"}, "(threadgroup_position_in_grid.x % uint(NH))", nh, heads_body, false);
    const cfg = try cfgs.get(.{ .kind = .heads, .a = sh[0], .b = sh[1], .c = sh[2], .dt = api.dtype(rows), .f = kcfg.bits(eps) }, build);
    var ins: [1 + max_heads]Arr = undefined;
    ins[0] = rows;
    @memcpy(ins[1..][0..nh], weights);
    return api.launch1(k, ins[0 .. 1 + nh], cfg);
}

pub const ValueSq = struct { v: Arr, sq: Arr };

/// `v = lin + b` and `v · v`, `lin` [T, D] f32, `b` [D].
pub fn valueSq(_: api.Stream, lin: Arr, b: Arr) !ValueSq {
    if (value_kernel == null) value_kernel = try newKernel("sushi_hy4_engram_value", &.{ "lin", "b" }, &.{ "out_v", "out_sq" }, value_source);
    const sh = api.getShape(lin);
    const cfg = try cfgs.get(.{ .kind = .value, .a = sh[0], .b = sh[1] }, build);
    const out = try api.launch2(value_kernel.?, &.{ lin, b }, cfg);
    return .{ .v = out[0], .sq = out[1] };
}

/// `v = lin + b` and `v · v`, `lin` [T, D] f16, `b` [D] (avoids a separate f16→f32 cast kernel).
pub fn valueSqF16(_: api.Stream, lin: Arr, b: Arr) !ValueSq {
    if (value_f16_kernel == null) value_f16_kernel = try newKernel("sushi_hy4_engram_value_f16", &.{ "lin", "b" }, &.{ "out_v", "out_sq" }, value_f16_source);
    const sh = api.getShape(lin);
    const cfg = try cfgs.get(.{ .kind = .value, .a = sh[0], .b = sh[1] }, build);
    const out = try api.launch2(value_f16_kernel.?, &.{ lin, b }, cfg);
    return .{ .v = out[0], .sq = out[1] };
}

/// `RMSNorm_w(x + y)` reading `x` [T, D] f16 directly with 1-row bias `y` [1, D] and weight `w` [D].
pub fn keyRmsF16(_: api.Stream, x: Arr, y: Arr, w: Arr, eps: f32) !Arr {
    if (key_rms_f16_kernel == null) key_rms_f16_kernel = try newKernel("sushi_hy4_engram_key_rms_f16", &.{ "x", "y", "w" }, &.{"out"}, key_rms_f16_source);
    const sh = api.getShape(x);
    const cfg = try cfgs.get(.{ .kind = .key_rms_f16, .a = sh[0], .b = sh[1], .f = kcfg.bits(eps) }, build);
    return api.launch1(key_rms_f16_kernel.?, &.{ x, y, w }, cfg);
}

/// The streams after Engram: `h + live · (σ(sign(d_c)·√max(|d_c|, 1e-6)) + σ_c) · γ ⊙ v·rsqrt(mean(v²) + ε)` with
/// `d_c = dsums[c] / √D`, `h` [T, C, D] → f32. `vsum` and each `dsums[c]` are the row sums [T, 1].
pub fn delta(_: api.Stream, h: Arr, v: Arr, vsum: Arr, gamma: Arr, dsums: []const Arr, scales: []const Arr, live: Arr, eps: f32) !Arr {
    const sh = api.getShape(h);
    const nc = dsums.len;
    if (nc != 4 or scales.len != nc) return error.InvalidShape;
    const k = try numberedKernel(&delta_kernels[nc], "sushi_hy4_engram_delta", &.{ "h", "v", "vsum", "gamma", "live" }, &.{ "d", "s" }, &.{ "ds", "sc" }, "thread_position_in_grid.y", nc, delta_body, true);
    const d = sh[2];
    const cfg = try cfgs.get(.{ .kind = .delta, .a = sh[0], .b = sh[1], .c = d, .f = kcfg.bits(eps) }, build);
    var ins: [5 + 2 * max_streams]Arr = undefined;
    for ([_]Arr{ h, v, vsum, gamma, live }, 0..) |a, i| ins[i] = a;
    @memcpy(ins[5..][0..nc], dsums);
    @memcpy(ins[5 + nc ..][0..nc], scales);
    return api.launch1(k, ins[0 .. 5 + 2 * nc], cfg);
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;

/// Prime-length N(0, 1) base table (coprime to all tested dims: 16, 96, 128, 1536, 3072) so large
/// matrices get uncorrelated rows/columns in sub-millisecond Debug time without 47M Ziggurat calls.
const gauss_period = 32749;
var gauss_base: [gauss_period]f32 = undefined;
var gauss_ready = false;

fn ensureGauss() []const f32 {
    if (!gauss_ready) {
        var r = std.Random.DefaultPrng.init(0x6a05_5eeda11);
        const rnd = r.random();
        for (&gauss_base) |*d| d.* = @floatCast(rnd.floatNorm(f64));
        gauss_ready = true;
    }
    return &gauss_base;
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

/// Pre-tiled BF16 buffer at a fixed scale, sliced at distinct prime offsets for large weight matrices.
const Bf16Pool = struct {
    buf: []u16,

    fn init(max_elems: usize, scale: f32) !Bf16Pool {
        const base = ensureGauss();
        const tile = try testing.allocator.alloc(u16, base.len);
        defer testing.allocator.free(tile);
        for (base, tile) |x, *d| d.* = f32ToBf16(x * scale);
        const buf = try testing.allocator.alloc(u16, max_elems + base.len);
        var pos: usize = 0;
        while (pos < buf.len) {
            const take = @min(base.len, buf.len - pos);
            @memcpy(buf[pos..][0..take], tile[0..take]);
            pos += take;
        }
        return .{ .buf = buf };
    }

    fn deinit(self: Bf16Pool) void {
        testing.allocator.free(self.buf);
    }

    fn sliceArr(self: Bf16Pool, o: *Ops, shape: []const c_int, seed: u64) !Arr {
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        const off = @as(usize, @intCast((seed *% 6151) % gauss_period));
        return o.own(try api.newData(self.buf[off..][0..n].ptr, shape, .bfloat16));
    }
};

fn randomArr(o: *Ops, shape: []const c_int, dt: api.Dtype, seed: u64, scale: f64) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const base = ensureGauss();
    const sc: f32 = @floatCast(scale);
    var idx = @as(usize, @intCast((seed *% 997) % base.len));
    if (dt == .bfloat16) {
        const v = try testing.allocator.alloc(u16, n);
        defer testing.allocator.free(v);
        for (v) |*d| {
            d.* = f32ToBf16(base[idx] * sc);
            idx += 1;
            if (idx == base.len) idx = 0;
        }
        return o.own(try api.newData(v.ptr, shape, .bfloat16));
    }
    const v = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(v);
    for (v) |*d| {
        d.* = base[idx] * sc;
        idx += 1;
        if (idx == base.len) idx = 0;
    }
    const a = try o.own(try api.newData(v.ptr, shape, .float32));
    return if (dt == .float32) a else o.cast(a, dt);
}

fn hostF32(o: *Ops, a: Arr) ![]const u8 {
    const c = try o.contiguous(a);
    try api.eval(c);
    return std.mem.sliceAsBytes(try api.data(f32, c));
}

fn buildEngramWeights(o: *Ops, w_pool: Bf16Pool, head_norms: []Arr, key_w: *[4]Arr, key_b: *[4]Arr, norm_key: *[4]Arr, norm_query: *[4]Arr, scales: *[4]Arr, hd: c_int, d: c_int, seed: u64) !@import("hy4_forward.zig").Engram {
    const u_dim = @as(c_int, @intCast(head_norms.len)) * hd;
    for (head_norms, 0..) |*a, j| a.* = try randomArr(o, &.{hd}, .bfloat16, seed + j, 0.5);
    for (0..4) |s_| {
        const b = seed + 100 + 10 * s_;
        key_w[s_] = try w_pool.sliceArr(o, &.{ d, u_dim }, b);
        key_b[s_] = try randomArr(o, &.{d}, .bfloat16, b + 1, 0.1);
        norm_key[s_] = try randomArr(o, &.{d}, .bfloat16, b + 2, 0.5);
        norm_query[s_] = try randomArr(o, &.{d}, .bfloat16, b + 3, 0.5);
        scales[s_] = try randomArr(o, &.{d}, .bfloat16, b + 4, 0.2);
    }
    return .{
        .head_norms = head_norms,
        .key_w = key_w,
        .key_b = key_b,
        .norm_key = norm_key,
        .norm_query = norm_query,
        .scales = scales,
        .value_w = try w_pool.sliceArr(o, &.{ d, u_dim }, seed + 200),
        .value_b = try randomArr(o, &.{d}, .bfloat16, seed + 201, 0.1),
        .gamma = try randomArr(o, &.{d}, .bfloat16, seed + 202, 0.5),
    };
}

test "hy4 engram: the gate chain in its launches gives the bytes of the ops, at the release's 16 heads of 96, 3,072 wide over 4 streams, and the tiny's, a decode row and a block, a dead row among them" {
    try api.requireGpu();
    const fwd = @import("hy4_forward.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    // Allocate release-shaped BF16 weight pool & GPU tensors once and share across t=1 and t=6.
    const w_pool = try Bf16Pool.init(3072 * 16 * 96, 0.05);
    defer w_pool.deinit();
    var o_rel: Ops = .{ .s = es };
    defer o_rel.deinit();
    var rel_head_norms: [16]Arr = undefined;
    var rel_key_w: [4]Arr = undefined;
    var rel_key_b: [4]Arr = undefined;
    var rel_norm_key: [4]Arr = undefined;
    var rel_norm_query: [4]Arr = undefined;
    var rel_scales: [4]Arr = undefined;
    const w_rel = try buildEngramWeights(&o_rel, w_pool, &rel_head_norms, &rel_key_w, &rel_key_b, &rel_norm_key, &rel_norm_query, &rel_scales, 96, 3072, 1000);
    const Case = struct { t: c_int, heads: usize, hd: c_int, d: c_int, release: bool };
    for ([_]Case{
        .{ .t = 1, .heads = 16, .hd = 96, .d = 3072, .release = true },
        .{ .t = 6, .heads = 16, .hd = 96, .d = 3072, .release = true },
        .{ .t = 3, .heads = 4, .hd = 16, .d = 128, .release = false },
    }, 0..) |c, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed: u64 = 1000 * (ci + 1);
        var tiny_head_norms: [4]Arr = undefined;
        var tiny_key_w: [4]Arr = undefined;
        var tiny_key_b: [4]Arr = undefined;
        var tiny_norm_key: [4]Arr = undefined;
        var tiny_norm_query: [4]Arr = undefined;
        var tiny_scales: [4]Arr = undefined;
        const w: fwd.Engram = if (c.release) w_rel else try buildEngramWeights(&o, w_pool, &tiny_head_norms, &tiny_key_w, &tiny_key_b, &tiny_norm_key, &tiny_norm_query, &tiny_scales, c.hd, c.d, seed);
        const h = try randomArr(&o, &.{ c.t, 4, c.d }, .float32, seed + 300, 1);
        const rows = try randomArr(&o, &.{ c.t, @intCast(c.heads), c.hd }, .float32, seed + 301, 1);
        const lv = try testing.allocator.alloc(f32, @intCast(c.t));
        defer testing.allocator.free(lv);
        for (lv, 0..) |*x, i| x.* = if (i == 1) 0 else 1;
        const live = try o.own(try api.newData(lv.ptr, &.{c.t}, .float32));
        const want = try hostF32(&o, try fwd.engramAdd(&o, h, rows, live, w, null));
        try testing.expect(applies(es, h, rows, c.heads, 4));
        const before = api.engine.stats().dispatches;
        const got = try fwd.engramAdd(&o, h, rows, live, w, null);
        try api.eval(got);
        // Head norms, the value linear, its bias and square, its sum; per stream the key linear, its norm, the query
        // norm times the key, the sum; the write. At the release's decode row each linear is its one-row launch.
        if (ci == 0) try testing.expectEqual(@as(u64, 4 + 4 * 4 + 1), api.engine.stats().dispatches - before);
        try testing.expectEqualSlices(u8, want, std.mem.sliceAsBytes(try api.data(f32, got)));
    }
}
