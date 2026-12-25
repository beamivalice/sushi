//! Hy4's f32 RMS norm (`fwd.norm`) in one launch: MLX's `rms_single_row` (`rms_norm.metal`: four values a thread, the
//! simd sums, `precise::rsqrt(sum / D + ε)`, the weight times the normed value) over f32 rows, its weight read as stored
//! (BF16) and widened in the register where the chain cast it to f32 first. The rows are read through their strides (a
//! slice of the latent projection is no copy), may be the sum of two row sets (the combine norm's `R + shared`, the
//! add's f32 sum), and are written at the dtype the caller casts them to next (the latent's BF16). So a row is the
//! bytes of the casts, the add, MLX's norm and the cast after.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const kcfg = @import("hy4_row.zig");

/// MLX's single-row arm: four reads a thread, rows up to 4,096 (`stock.rms_reads`, `rms_looped_limit`).
const reads = 4;
pub const max_cols: c_int = 4096;

const msl = @import("msl.zig").norm;
pub const source = msl.source;
pub const expand_inner_source = msl.expand_inner_source;

var kernel: ?api.Kernel = null;

fn getKernel() !api.Kernel {
    if (kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_rms", &.{ "x", "y", "z", "w", "hs", "post" }, &.{"out"}, source, "", false, false);
    kernel = k;
    return k;
}

fn floatRows(a: Arr) bool {
    const dt = api.dtype(a);
    return api.getShape(a).len == 2 and (dt == .float32 or dt == .bfloat16);
}

/// Whether `rows` takes `x` [R, D] (and `y`, its shape or one row added to every row) against `w` [D]: a GPU stream, f32 or BF16 rows and weight, and
/// D within MLX's single-row arm.
pub fn applies(s: api.Stream, x: Arr, y: ?Arr, w: Arr) bool {
    return appliesTimes(s, x, y, null, w);
}

/// `applies` for `rowsTimes`: `z` too has `x`'s shape.
pub fn appliesTimes(s: api.Stream, x: Arr, y: ?Arr, z: ?Arr, w: Arr) bool {
    if (!api.streamIsGpu(s) or !floatRows(x)) return false;
    const xs = api.getShape(x);
    const d = xs[1];
    if (xs[0] <= 0) return false;
    if (y) |b| if (!floatRows(b) or api.getShape(b)[1] != d or (api.getShape(b)[0] != 1 and api.getShape(b)[0] != xs[0])) return false;
    if (z) |b| if (!floatRows(b) or !std.mem.eql(c_int, api.getShape(b), xs)) return false;
    const wd = api.dtype(w);
    return d > 0 and d <= max_cols and api.getShape(w).len == 1 and api.getShape(w)[0] == d and (wd == .bfloat16 or wd == .float32);
}

/// `RMSNorm_w(x + y)` in f32 (`y` absent: of `x`), times `z` after (`z` absent: not), as `out_dt` [R, D]. The caller
/// frees the result.
pub fn rows(s: api.Stream, x: Arr, y: ?Arr, w: Arr, eps: f32, out_dt: api.Dtype) !Arr {
    return rowsTimes(s, x, y, null, w, eps, out_dt);
}

const Key = struct { rows: c_int, d: c_int, x_dt: api.Dtype, y_dt: api.Dtype, z_dt: api.Dtype, out_dt: api.Dtype, add: bool, yrow: bool, mul: bool, eps: c_int, hc: c_int = 0 };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const group = 32 * @divFloor(@divFloor(k.d + reads - 1, reads) + 31, 32);
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    if (k.hc > 0)
        try cfg.addOutput(&.{ k.rows, k.hc, k.d }, k.out_dt)
    else
        try cfg.addOutput(&.{ k.rows, k.d }, k.out_dt);
    try cfg.addTemplate("HC", .{ .int = k.hc });
    cfg.grid = .{ k.rows * group, 1, 1 };
    cfg.group = .{ group, 1, 1 };
    try cfg.addTemplate("T", .{ .dtype = k.x_dt });
    try cfg.addTemplate("TY", .{ .dtype = k.y_dt });
    try cfg.addTemplate("OT", .{ .dtype = k.out_dt });
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("TZ", .{ .dtype = k.z_dt });
    try cfg.addTemplate("ADD", .{ .boolean = k.add });
    try cfg.addTemplate("YROW", .{ .boolean = k.yrow });
    try cfg.addTemplate("MUL", .{ .boolean = k.mul });
    try cfg.addTemplate("EPS", .{ .int = k.eps });
    return cfg;
}

pub fn rowsTimes(s: api.Stream, x: Arr, y: ?Arr, z: ?Arr, w: Arr, eps: f32, out_dt: api.Dtype) !Arr {
    return launch(s, x, y, z, w, eps, out_dt, null);
}

/// The streams after a sublayer whose output is `RMSNorm_w(x + y)`: `post_k · y + h_k` for each of `h`'s [R, HC, D]
/// streams (f32, row-contiguous: the caller's `contiguous`) with `post` [R, HC] f32, in the norm's launch; [R, HC, D] f32.
pub fn rowsExpand(s: api.Stream, x: Arr, y: ?Arr, w: Arr, eps: f32, h: Arr, post: Arr) !Arr {
    return launch(s, x, y, null, w, eps, .float32, .{ .h = h, .post = post });
}

/// Whether `rowsExpand` takes `h` [R, HC, D] and `post` [R, HC] beside `rows`' operands.
pub fn expandApplies(s: api.Stream, x: Arr, y: ?Arr, w: Arr, h: Arr, post: Arr) bool {
    const hs = api.getShape(h);
    const ps = api.getShape(post);
    return applies(s, x, y, w) and hs.len == 3 and ps.len == 2 and hs[0] == api.getShape(x)[0] and hs[2] == api.getShape(x)[1] and
        ps[0] == hs[0] and ps[1] == hs[1] and hs[1] > 0 and hs[1] <= 8 and api.dtype(h) == .float32 and api.dtype(post) == .float32;
}

const Expand = struct { h: Arr, post: Arr };

fn launch(_: api.Stream, x: Arr, y: ?Arr, z: ?Arr, w: Arr, eps: f32, out_dt: api.Dtype, ex: ?Expand) !Arr {
    const sh = api.getShape(x);
    const k = try getKernel();
    const cfg = try cfgs.get(.{
        .rows = sh[0],
        .d = sh[1],
        .x_dt = api.dtype(x),
        .y_dt = api.dtype(y orelse x),
        .z_dt = api.dtype(z orelse x),
        .out_dt = out_dt,
        .add = y != null,
        // A one-row `y` is added to every row (a bias).
        .yrow = if (y) |b| api.getShape(b)[0] == 1 and sh[0] != 1 else false,
        .mul = z != null,
        .eps = kcfg.bits(eps),
        .hc = if (ex) |e| api.getShape(e.h)[1] else 0,
    }, build);
    const ins = [_]Arr{ x, y orelse x, z orelse x, w, if (ex) |e| e.h else x, if (ex) |e| e.post else x };
    return api.launch1(k, &ins, cfg);
}

var expand_inner_kernel: ?api.Kernel = null;
const ExpandInnerKey = struct { rows: c_int, d: c_int, hc: c_int, eps: c_int };
var expand_inner_cfgs: kcfg.Cache(ExpandInnerKey) = .{};

fn buildExpandInner(k: ExpandInnerKey) !kcfg.Config {
    const group = 32 * @divFloor(@divFloor(k.d + reads - 1, reads) + 31, 32);
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.hc, k.d }, .float32);
    cfg.grid = .{ k.rows * group, 1, 1 };
    cfg.group = .{ group, 1, 1 };
    try cfg.addTemplate("D", .{ .int = k.d });
    try cfg.addTemplate("TG", .{ .int = group });
    try cfg.addTemplate("HC", .{ .int = k.hc });
    try cfg.addTemplate("EPS", .{ .int = k.eps });
    return cfg;
}

/// Whether `rowsExpandInner` serves: a GPU stream, up to 8 streams of f32 rows, `a` and `b` as [rows, D] unfinished
/// rows with a D-wide `svh`.
pub fn expandInnerApplies(s: api.Stream, a: Arr, a_svh: Arr, b: Arr, b_svh: Arr, w: Arr, h: Arr, post: Arr) bool {
    if (!api.streamIsGpu(s)) return false;
    const hs = api.getShape(h);
    const ps = api.getShape(post);
    if (hs.len != 3 or ps.len != 2 or hs[0] <= 0 or hs[1] <= 0 or hs[1] > 8) return false;
    const d = hs[2];
    const rsh = [_]c_int{ hs[0], d };
    const wd = api.dtype(w);
    return d > 0 and d <= max_cols and @rem(d, 128) == 0 and
        std.mem.eql(c_int, api.getShape(a), &rsh) and api.dtype(a) == .float16 and
        std.mem.eql(c_int, api.getShape(b), &rsh) and api.dtype(b) == .float16 and
        api.dtype(a_svh) == .float16 and api.size(a_svh) == @as(usize, @intCast(d)) and
        api.dtype(b_svh) == .float16 and api.size(b_svh) == @as(usize, @intCast(d)) and
        api.getShape(w).len == 1 and api.getShape(w)[0] == d and (wd == .bfloat16 or wd == .float32) and
        ps[0] == hs[0] and ps[1] == hs[1] and api.dtype(h) == .float32 and api.dtype(post) == .float32;
}

/// `rowsExpand` of the sum of two banks' unfinished GEMM rows `a` and `b`, finished with their `svh` in the launch: the
/// finishes and the expand's norm in one dispatch, their bytes.
pub fn rowsExpandInner(_: api.Stream, a: Arr, a_svh: Arr, b: Arr, b_svh: Arr, w: Arr, eps: f32, h: Arr, post: Arr) !Arr {
    if (expand_inner_kernel == null) {
        expand_inner_kernel = try api.createKernel("sushi_hy4_rms_expand_inner", &.{ "a", "asvh", "b", "bsvh", "w", "hs", "post" }, &.{"out"}, expand_inner_source, "", true, false);
    }
    const hs = api.getShape(h);
    const cfg = try expand_inner_cfgs.get(.{ .rows = hs[0], .d = hs[2], .hc = hs[1], .eps = kcfg.bits(eps) }, buildExpandInner);
    const ins = [_]Arr{ a, a_svh, b, b_svh, w, h, post };
    return api.launch1(expand_inner_kernel.?, &ins, cfg);
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;
const fwd = @import("hy4_forward.zig");

const gauss_period = 32749;
var gauss_base: [gauss_period]f32 = undefined;
var gauss_ready = false;

fn ensureGauss() []const f32 {
    if (!gauss_ready) {
        var r = std.Random.DefaultPrng.init(0x9023_5eeda11);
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

fn rawBytes(a: Arr) ![]const u8 {
    return switch (api.dtype(a)) {
        .float32 => std.mem.sliceAsBytes(try api.data(f32, a)),
        else => std.mem.sliceAsBytes(try api.data(u16, a)),
    };
}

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

const NormSpec = struct { x: Arr, y: ?Arr, w: Arr, eps: f32, out_dt: api.Dtype };

fn checkNormBatch(o: *Ops, specs: []const NormSpec) !void {
    var wants: [8]Arr = undefined;
    var gots: [8]Arr = undefined;
    var eval_buf: [32]Arr = undefined;
    var en: usize = 0;
    for (specs, 0..) |sp, i| {
        const sum = if (sp.y) |b| try o.binary(.add, try o.cast(sp.x, .float32), try o.cast(b, .float32)) else sp.x;
        wants[i] = try o.cast(try o.rms(try o.cast(sum, .float32), try o.cast(sp.w, .float32), sp.eps), sp.out_dt);
        eval_buf[en] = wants[i];
        en += 1;
        eval_buf[en] = sp.x;
        en += 1;
        if (sp.y) |b| {
            eval_buf[en] = b;
            en += 1;
        }
        eval_buf[en] = sp.w;
        en += 1;
    }
    // Single sync settles every reference output and every input before checking single-dispatch launches.
    try api.evalAll(eval_buf[0..en]);
    for (specs, 0..) |sp, i| {
        try testing.expect(applies(o.s, sp.x, sp.y, sp.w));
        const before = api.engine.stats().dispatches;
        gots[i] = try o.own(try rows(o.s, sp.x, sp.y, sp.w, sp.eps, sp.out_dt));
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try testing.expectEqual(sp.out_dt, api.dtype(gots[i]));
    }
    try api.evalAll(gots[0..specs.len]);
    for (specs, 0..) |_, i| {
        try testing.expectEqualSlices(u8, try rawBytes(wants[i]), try rawBytes(gots[i]));
    }
}

test "hy4 norm: one launch gives the bytes of the weight's cast, the add, MLX's f32 RMS norm and the cast after, at the release's widths (3,072, the latent's 512 as a slice, 1,024, 128, Engram's 96), BF16 and f32 weights and rows, one row and many" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var seed: u64 = 1;
    for ([_]c_int{ 1, 3, 37 }) |t| {
        for ([_]c_int{ 3072, 1024, 128, 96, 4096, 200 }) |d| {
            var o: Ops = .{ .s = es };
            defer o.deinit();
            var specs: [8]NormSpec = undefined;
            var sn: usize = 0;
            for ([_]api.Dtype{ .bfloat16, .float32 }) |wdt| {
                seed += 1;
                const w = try randomArr(&o, &.{d}, wdt, seed, 0.3);
                const x = try randomArr(&o, &.{ t, d }, .float32, seed + 100, 2);
                const y = try randomArr(&o, &.{ t, d }, .float32, seed + 200, 5);
                const x_bf = try randomArr(&o, &.{ t, d }, .bfloat16, seed + 300, 2);
                specs[sn..][0..4].* = .{
                    .{ .x = x, .y = null, .w = w, .eps = 1e-5, .out_dt = .float32 },
                    .{ .x = x, .y = null, .w = w, .eps = fwd.engram_eps, .out_dt = .bfloat16 },
                    .{ .x = x, .y = y, .w = w, .eps = 1e-5, .out_dt = .float32 },
                    .{ .x = x_bf, .y = null, .w = w, .eps = 1e-5, .out_dt = .float32 },
                };
                sn += 4;
            }
            try checkNormBatch(&o, specs[0..sn]);
        }
        var o: Ops = .{ .s = es };
        defer o.deinit();
        // The latent: the first 512 of the 576-wide projection, read in place.
        const ckv = try randomArr(&o, &.{ t, 576 }, .float32, seed + 400, 1);
        const w = try randomArr(&o, &.{512}, .bfloat16, seed + 401, 0.3);
        // One hash head's rows of Engram's [T, heads, 96] gather.
        const heads = try randomArr(&o, &.{ t, 16, 96 }, .float32, seed + 402, 1);
        const hw = try randomArr(&o, &.{96}, .bfloat16, seed + 403, 0.3);
        try checkNormBatch(&o, &.{
            .{ .x = try o.slice(ckv, 1, 0, 512), .y = null, .w = w, .eps = 1e-5, .out_dt = .bfloat16 },
            .{ .x = try o.reshape(try o.slice(heads, 1, 5, 6), &.{ t, 96 }), .y = null, .w = hw, .eps = fwd.engram_eps, .out_dt = .float32 },
        });
    }
}

test "hy4 norm: the launch with a broadcast bias added before and a row set multiplied after gives the bytes of Engram's key norm and its query norm times the key" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    for ([_]c_int{ 1, 6 }) |t| for ([_]c_int{ 3072, 128 }) |d| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed: u64 = @intCast(t * d);
        const lin = try randomArr(&o, &.{ t, d }, .float32, seed, 2);
        const bias = try randomArr(&o, &.{d}, .bfloat16, seed + 1, 1);
        const wk = try randomArr(&o, &.{d}, .bfloat16, seed + 2, 0.3);
        const wq = try randomArr(&o, &.{d}, .bfloat16, seed + 3, 0.3);
        const h = try randomArr(&o, &.{ t, 4, d }, .float32, seed + 4, 1);
        const hc = try o.reshape(try o.slice(h, 1, 2, 3), &.{ t, d });
        // The chain: k = norm(lin + bias), q = norm(h_c), k · q.
        const k_want = try o.rms(try o.binary(.add, lin, try o.cast(bias, .float32)), try o.cast(wk, .float32), fwd.engram_eps);
        const kq_want = try o.binary(.mul, k_want, try o.rms(hc, try o.cast(wq, .float32), fwd.engram_eps));
        const bias_rows = try o.reshape(bias, &.{ 1, d });
        try testing.expect(applies(es, lin, bias_rows, wk));
        const k = try o.own(try rows(es, lin, bias_rows, wk, fwd.engram_eps, .float32));
        try api.evalAll(&.{ k_want, kq_want, k, hc, wq });
        try testing.expectEqualSlices(u8, try rawBytes(k_want), try rawBytes(k));
        try testing.expect(appliesTimes(es, hc, null, k, wq));
        const before = api.engine.stats().dispatches;
        const kq = try o.own(try rowsTimes(es, hc, null, k, wq, fwd.engram_eps, .float32));
        try api.eval(kq);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try testing.expectEqualSlices(u8, try rawBytes(kq_want), try rawBytes(kq));
    };
}

test "hy4 norm: the combine norm with the streams' write-back in its launch gives the bytes of the norm and hc_ident_expand after it, at the release's 4 streams of 3,072 and the tiny's, one row and six" {
    try api.requireGpu();
    const hy4_hc = @import("hy4_hc.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    for ([_]c_int{ 1, 6 }) |t| for ([_]c_int{ 3072, 128 }) |d| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed: u64 = @intCast(7 * t + d);
        const up = try randomArr(&o, &.{ t, d }, .float32, seed, 2);
        const shared = try randomArr(&o, &.{ t, d }, .float32, seed + 1, 2);
        const w = try randomArr(&o, &.{d}, .bfloat16, seed + 2, 0.3);
        const h = try randomArr(&o, &.{ t, 4, d }, .float32, seed + 3, 3);
        const post = try randomArr(&o, &.{ t, 4 }, .float32, seed + 4, 1);
        const y = try o.own(try rows(es, up, shared, w, 1e-5, .float32));
        const want = try o.own(try hy4_hc.expandIdentity(es, h, y, post));
        try api.evalAll(&.{ want, h, post });
        try testing.expect(expandApplies(es, up, shared, w, h, post));
        const before = api.engine.stats().dispatches;
        const got = try o.own(try rowsExpand(es, up, shared, w, 1e-5, h, post));
        try api.eval(got);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try testing.expectEqualSlices(u8, try rawBytes(want), try rawBytes(got));
    };
}

test "hy4 norm: odd-offset strided slices avoid misaligned vector loads and match contiguous RMS norm" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    var o: Ops = .{ .s = es };
    defer o.deinit();
    // Odd element offsets yield byte offsets 2 (bf16) and 4 (f32) while row stride 132 keeps x_off % 4 == 0.
    const x_f32_buf = try randomArr(&o, &.{ 3, 132 }, .float32, 901, 2);
    const y_f32_buf = try randomArr(&o, &.{ 3, 132 }, .float32, 902, 2);
    const x_bf_buf = try randomArr(&o, &.{ 3, 132 }, .bfloat16, 903, 2);
    const w_f32_buf = try randomArr(&o, &.{132}, .float32, 904, 0.3);
    const w_bf_buf = try randomArr(&o, &.{132}, .bfloat16, 905, 0.3);
    try checkNormBatch(&o, &.{
        .{ .x = try o.slice(x_f32_buf, 1, 1, 129), .y = null, .w = try o.slice(w_f32_buf, 0, 1, 129), .eps = 1e-5, .out_dt = .float32 },
        .{ .x = try o.slice(x_f32_buf, 1, 1, 129), .y = try o.slice(y_f32_buf, 1, 1, 129), .w = try o.slice(w_bf_buf, 0, 1, 129), .eps = 1e-5, .out_dt = .bfloat16 },
        .{ .x = try o.slice(x_bf_buf, 1, 1, 129), .y = null, .w = try o.slice(w_bf_buf, 0, 1, 129), .eps = 1e-5, .out_dt = .float32 },
    });
}
