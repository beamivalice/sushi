//! A decode row's identity-comb mix and its collapse and norm in one launch: the row's mixes (`hc_kernels.mixTiled`'s
//! arithmetic: thread `tid` the terms `k = tid + c·TG` in order, one `simd_sum`, the simdgroups in order), then the
//! split, the collapse by `pre` and the rms norm (`hc_kernels.normIdentity`'s), the mixes kept in threadgroup memory.
//! With `expand`, the stream it reads is `post·y + h` (`hc_kernels.mixExpandIdentity`'s two roundings), stored as `m`.
//! With `back`, the `y` it expands by is a layer's combine norm, which the launch takes first (`hy4_norm.rowsExpand`'s),
//! so a layer's write-back and the next layer's mix are one launch. On the engine's stream a row's mixes are summed
//! over `2·HC` threadgroups for decode. Prefill can share one group's weight loads across four rows.
//! Each output is the bytes of the launches it replaces.
const std = @import("std");
const api = @import("../tensor/api.zig");
const metal_def = @import("../metal_def.zig");
const hck = @import("../hc_kernels.zig");
const kcfg = @import("hy4_row.zig");
const kernel_contracts = @import("kernel_contracts.zig");
const trellis = @import("sushi_trellis");
const log = @import("../log.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;

// The row, its thread and the threadgroup arrays, declared at the body's scope for every form.
const msl = @import("msl.zig").hc;
pub const Form = msl.Form;
pub const kernelSource = msl.kernelSource;

var hc_ident_norm_def = metal_def.Def{ .name = "hc_ident_norm", .ins = &.{ "z", "x", "w", "eps" }, .outs = &.{ "pre", "post", "h_out" }, .source = msl.HC_IDENT_NORM_SOURCE };
var hc_ident_head_def = metal_def.Def{ .name = "hc_ident_head", .ins = &.{ "z", "x", "w", "eps" }, .outs = &.{ "pre", "h_out" }, .source = msl.HC_IDENT_HEAD_SOURCE };
var hc_ident_expand_def = metal_def.Def{ .name = "hc_ident_expand", .ins = &.{ "h", "y", "post" }, .outs = &.{"out"}, .source = msl.HC_IDENT_EXPAND_SOURCE };
var hc_ident_mix_expand_def = metal_def.Def{ .name = "hc_ident_mix_expand", .ins = &.{ "h", "y", "post", "fn", "scale", "base", "eps" }, .outs = &.{ "m", "z" }, .source = msl.HC_IDENT_MIX_EXPAND_SOURCE, .header = msl.HC_HEADER };

pub fn identityEps(rms_eps: f32, hc_eps: f32, magnitude: f32) !Arr {
    return api.newData(&[_]f32{ rms_eps, hc_eps, magnitude }, &.{3}, .float32);
}

pub const IdentityNormed = struct { pre: Arr, post: Arr, h: Arr };
pub const MixExpanded = struct { m: Arr, z: Arr };

fn dimOf(x: Arr, axis: usize) usize {
    return @intCast(api.getShape(x)[axis]);
}

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn identityInts(z: Arr, hc: usize) [3]metal_def.Tmpl {
    return .{ .{ .name = "TG", .v = ci(hck.shared().hc_tg) }, .{ .name = "HC", .v = ci(hc) }, .{ .name = "ZW", .v = ci(dimOf(z, 1)) } };
}

pub fn normIdentity(s: api.Stream, z: Arr, x: Arr, norm_w: Arr, eps: Arr) !IdentityNormed {
    const L = dimOf(x, 0);
    const hc = dimOf(x, 1);
    if (hc == 0 or hc > 8) return error.UnsupportedHcGeometry;
    const tg = hck.shared().hc_tg;
    var o: [3]Arr = undefined;
    try metal_def.launch(s, &hc_ident_norm_def, &.{ z, x, norm_w, eps }, &.{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(dimOf(x, 2)) }, .dt = api.dtype(x) },
    }, .{ tg, L, 1 }, .{ tg, 1, 1 }, &identityInts(z, hc), &.{.{ .name = "T", .dt = api.dtype(x) }}, &o);
    return .{ .pre = o[0], .post = o[1], .h = o[2] };
}

pub fn headIdentity(s: api.Stream, z: Arr, x: Arr, norm_w: Arr, eps: Arr) !struct { pre: Arr, h: Arr } {
    const L = dimOf(x, 0);
    const hc = dimOf(x, 1);
    if (hc == 0 or hc > 8) return error.UnsupportedHcGeometry;
    const tg = hck.shared().hc_tg;
    var o: [2]Arr = undefined;
    try metal_def.launch(s, &hc_ident_head_def, &.{ z, x, norm_w, eps }, &.{
        .{ .shape = &.{ ci(L), ci(hc) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(dimOf(x, 2)) }, .dt = api.dtype(x) },
    }, .{ tg, L, 1 }, .{ tg, 1, 1 }, &identityInts(z, hc), &.{.{ .name = "T", .dt = api.dtype(x) }}, &o);
    return .{ .pre = o[0], .h = o[1] };
}

pub fn expandIdentity(s: api.Stream, h: Arr, y: Arr, post: Arr) !Arr {
    const L = dimOf(h, 0);
    const hc = dimOf(h, 1);
    var o: [1]Arr = undefined;
    try metal_def.launch(s, &hc_ident_expand_def, &.{ h, y, post }, &.{.{ .shape = api.getShape(h), .dt = .float32 }}, .{ (dimOf(h, 2) + 255) / 256 * 256, L, hc }, .{ 256, 1, 1 }, &.{.{ .name = "HC", .v = ci(hc) }}, &.{}, &o);
    return o[0];
}

pub fn mixExpandIdentity(s: api.Stream, h: Arr, y: Arr, post: Arr, hw: hck.HcWeights, eps: Arr, tile: hck.HcMixTile) !MixExpanded {
    const L = dimOf(h, 0);
    const hc = dimOf(h, 1);
    const mix = dimOf(hw.fn_w, 0);
    const tg = hck.shared().hc_tg;
    const cols = if (tile.cols != 0 and mix % tile.cols == 0) tile.cols else 1;
    if (!kernel_contracts.HcMixNorm.identityMixFits(.{ .tg = ci(tg), .r = ci(tile.rows), .m = ci(cols), .hc = ci(hc) })) return error.UnsupportedHcGeometry;
    var o: [2]Arr = undefined;
    try metal_def.launch(s, &hc_ident_mix_expand_def, &.{ h, y, post, hw.fn_w, hw.scale, hw.base, eps }, &.{
        .{ .shape = api.getShape(h), .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(mix) }, .dt = .float32 },
    }, .{ mix / cols * tg, (L + tile.rows - 1) / tile.rows, 1 }, .{ tg, 1, 1 }, &.{
        .{ .name = "TG", .v = ci(tg) }, .{ .name = "R", .v = ci(tile.rows) }, .{ .name = "M", .v = ci(cols) }, .{ .name = "HC", .v = ci(hc) },
    }, &.{}, &o);
    return .{ .m = o[0], .z = o[1] };
}

pub fn probeIdentity(s: api.Stream, hc: usize, d: usize) !void {
    while (true) {
        probeIdentityOnce(s, hc, d) catch |e| {
            if (e != error.ThreadGroupTooLarge or hck.shared().hc_tg <= 32) return e;
            hck.shared().hc_tg /= 2;
            continue;
        };
        return;
    }
}

fn probeIdentityOnce(s: api.Stream, hc: usize, d: usize) !void {
    const alloc = std.heap.page_allocator;
    const zeros = try alloc.alloc(f32, 2 * hc * hc * d);
    defer alloc.free(zeros);
    @memset(zeros, 0);
    var held: [10]Arr = undefined;
    var n: usize = 0;
    defer for (held[0..n]) |a| api.free(a);
    const x = try api.newData(zeros.ptr, &.{ 1, ci(hc), ci(d) }, .float32);
    held[n] = x;
    n += 1;
    const fn_w = try api.newData(zeros.ptr, &.{ ci(2 * hc), ci(hc * d) }, .float32);
    held[n] = fn_w;
    n += 1;
    const scale = try api.newData(zeros.ptr, &.{2}, .float32);
    held[n] = scale;
    n += 1;
    const base = try api.newData(zeros.ptr, &.{ci(2 * hc)}, .float32);
    held[n] = base;
    n += 1;
    const w: hck.HcWeights = .{ .fn_w = fn_w, .scale = scale, .base = base };
    const norm_w = try api.newData(zeros.ptr, &.{ci(d)}, .float32);
    held[n] = norm_w;
    n += 1;
    const eps = try identityEps(1e-5, 1e-6, 2.0);
    held[n] = eps;
    n += 1;
    const z = try hck.mixTiled(s, x, w, eps, hck.shared().hc_mix_tile);
    held[n] = z;
    n += 1;
    const r = try normIdentity(s, z, x, norm_w, eps);
    held[n..][0..3].* = .{ r.pre, r.post, r.h };
    n += 3;
    for ([_]Arr{ z, r.pre, r.post, r.h }) |a| try api.eval(a);
}

var kernels: [2][7]?api.Kernel = @splat(@splat(null));

/// The form's kernel: one threadgroup a row, or `wide`, `2·HC` threadgroups a row that count into the counter page.
fn kernel(form: Form, wide: bool) !api.Kernel {
    const slot = &kernels[@intFromBool(wide)][@backingInt(form)];
    if (slot.*) |k| return k;
    const ins: []const []const u8 = switch (form) {
        .plain => &.{ "x", "fn", "scale", "base", "eps", "w" },
        .expand => &.{ "x", "y", "pin", "fn", "scale", "base", "eps", "w" },
        .back => &.{ "x", "pin", "a", "b", "wn", "fn", "scale", "base", "eps", "w" },
        .back_inner => &.{ "x", "pin", "a", "asvh", "b", "bsvh", "wn", "fn", "scale", "base", "eps", "w" },
        .expand_norm => &.{ "x", "pin", "a", "wn", "fn", "scale", "base", "eps", "w" },
        .expand_parts => &.{ "x", "op", "osvh", "ow", "pin", "fn", "scale", "base", "eps", "w" },
        .expand_rows => &.{ "x", "oy", "ow", "pin", "fn", "scale", "base", "eps", "w" },
    };
    const all_outs = [_][]const u8{ "post", "h_out", "m", "ctr" };
    var outs: [4][]const u8 = undefined;
    var n_out: usize = 0;
    for (all_outs) |o| {
        if (o[0] == 'm' and form == .plain or o[0] == 'c' and !wide) continue;
        outs[n_out] = o;
        n_out += 1;
    }
    const k = switch (wide) {
        inline else => |w| switch (form) {
            inline else => |f| blk: {
                const src = comptime kernelSource(f, w);
                const name = switch (f) {
                    .plain => "sushi_hy4_hc_mix_norm",
                    .expand => "sushi_hy4_hc_mix_expand_norm",
                    .back => "sushi_hy4_hc_back_mix_norm",
                    .back_inner => "sushi_hy4_hc_back_inner_mix_norm",
                    .expand_norm => "sushi_hy4_hc_expand_norm_mix_norm",
                    .expand_parts => "sushi_hy4_hc_expand_parts_mix_norm",
                    .expand_rows => "sushi_hy4_hc_expand_rows_mix_norm",
                } ++ (if (w) "_wide" else "");
                break :blk try api.createKernel(name, ins, outs[0..n_out], src, if (f == .expand_parts or f == .back_inner) trellis.project_rows.source.ROWS_HELPERS else "", true, false);
            },
        },
    };
    slot.* = k;
    return k;
}

/// The most rows a wide decode launch takes.
pub const rows_max = 8;

pub fn f32OrBf16(a: Arr) bool {
    const dt = api.dtype(a);
    return dt == .float32 or dt == .bfloat16;
}

/// Whether the launch serves `x` [L, 4, D] (f32) with mixes `fn` [8, 4·D] f32 (no comb) and `scale` [2] f32 on a GPU stream.
pub fn applies(s: api.Stream, x: Arr, fn_w: Arr, scale: Arr) bool {
    const xs = api.getShape(x);
    const fs = api.getShape(fn_w);
    if (xs.len != 3 or fs.len != 2) return false;
    return api.streamIsGpu(s) and xs[0] >= 1 and xs[1] == 4 and xs[2] >= 1 and fs[0] == 2 * xs[1] and
        fs[1] == xs[1] * xs[2] and api.size(scale) >= 2 and api.dtype(x) == .float32 and
        api.dtype(fn_w) == .float32 and api.dtype(scale) == .float32;
}

/// Whether the fused `mixNorm` / `mixExpandNorm` launches accept `hw.base` and `norm_w` (f32 or BF16).
pub fn fusedApplies(s: api.Stream, x: Arr, hw: hck.HcWeights, norm_w: Arr) bool {
    if (!applies(s, x, hw.fn_w, hw.scale)) return false;
    const xs = api.getShape(x);
    return f32OrBf16(hw.base) and api.size(hw.base) >= @as(usize, @intCast(2 * xs[1])) and
        f32OrBf16(norm_w) and api.size(norm_w) == @as(usize, @intCast(xs[2]));
}

/// Whether the engine's stream `s` runs the wide launch of `rows` rows of `hc` streams: its partials, `2·hc + 1` simd
/// sums a virtual simdgroup a row, fit the counter page past its counters, one counter a row.
fn takesWide(s: api.Stream, rows: c_int, hc: c_int) bool {
    comptime std.debug.assert(rows_max <= api.engine.counter_words);
    if (rows > rows_max) return false;
    const parts: usize = @intCast(rows * (2 * hc + 1));
    return wide_on and api.isStream(s) and parts * (hck.shared().hc_tg / 32) <= api.engine.counter_page_words - api.engine.counter_words;
}

/// Whether the engine's stream takes the wide launch where it fits (`takesWide`); off, every row is one threadgroup.
/// A test seam: both give the same bytes.
pub var wide_on = true;

const Key = struct { rows: c_int, hc: c_int, d: c_int, tg: c_int, form: Form, wide: bool, w_dt: api.Dtype, base_dt: api.Dtype, eps: c_int = 0, osplit: c_int = 0 };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.rows, k.hc }, .float32);
    try cfg.addOutput(&.{ k.rows, k.d }, .float32);
    if (k.form != .plain) try cfg.addOutput(&.{ k.rows, k.hc, k.d }, .float32);
    if (k.wide) try cfg.addOutput(&.{api.engine.counter_page_words}, .uint32);
    // A wide grid of rows takes an even count (a padding row returns at once): a row whose threadgroups straddle the
    // middle of the grid counts in slower on the M5 Ultra (engine-kernels.md, Metal pitfalls).
    // Full prefill tiles share the mix weights. Up to three trailing groups keep the single-row path.
    const tiled = !k.wide and (k.form == .expand_norm or k.form == .back_inner) and
        k.rows >= 32 and k.rows <= std.math.maxInt(u32) / (4 * 3072) and k.hc == 4 and k.d == 3072 and k.tg == 1024;
    const grid_rows = if (tiled) @divTrunc(k.rows, 4) + @rem(k.rows, 4) else if (k.wide and k.rows > 1) k.rows + @rem(k.rows, 2) else k.rows;
    cfg.grid = .{ if (k.wide) 2 * k.hc * k.tg else k.tg, grid_rows, 1 };
    cfg.group = .{ k.tg, 1, 1 };
    inline for (.{ "TG", "HC", "MIXN", "D" }, .{ k.tg, k.hc, 2 * k.hc, k.d }) |n, v|
        try cfg.addTemplate(n, .{ .int = v });
    if (k.wide) try cfg.addTemplate("CTR", .{ .int = api.engine.counter_words });
    if (k.form == .back or k.form == .back_inner or k.form == .expand_norm) try cfg.addTemplate("EPS", .{ .int = k.eps });
    if (k.form == .expand_rows) try cfg.addTemplate("OEPS", .{ .int = k.eps });
    if (k.form == .expand_parts) inline for (.{ "OSPLIT", "OEPS" }, .{ k.osplit, k.eps }) |n, v|
        try cfg.addTemplate(n, .{ .int = v });
    return cfg;
}

pub const Normed = struct { post: Arr, h: Arr, m: ?Arr = null };

fn run(s: api.Stream, inputs: []const Arr, x: Arr, w: Arr, base: Arr, form: Form, eps_bits: c_int) !Normed {
    return runSplit(s, inputs, x, w, base, form, eps_bits, 0);
}

fn runSplit(s: api.Stream, inputs: []const Arr, x: Arr, w: Arr, base: Arr, form: Form, eps_bits: c_int, osplit: c_int) !Normed {
    const xs = api.getShape(x);
    if (form != .plain and form != .expand and xs[2] > 3072) return error.Hy4HcPartsShape;
    var key: Key = .{ .rows = xs[0], .hc = xs[1], .d = xs[2], .tg = @intCast(hck.shared().hc_tg), .form = form, .wide = true, .w_dt = api.dtype(w), .base_dt = api.dtype(base), .eps = eps_bits, .osplit = osplit };
    const wide = takesWide(s, xs[0], xs[1]);
    const pipe = pipeOf(key, inputs);
    const granted = if (wide) grants.get(pipe) else null;
    // A dry recording looks no pipeline up, so it cannot learn a grant: the load's probe has, or its census notes it.
    if (wide and granted == null and api.engine.dryOn()) {
        const c = census orelse return error.Hy4HcWideUnprobed;
        try c.note(pipe, inputs);
    }
    const expand = form != .plain;
    const n: usize = if (expand) 3 else 2;
    var out: [4]Arr = @splat(api.none);
    errdefer for (out) |a| api.free(a);
    if (wide and granted != false and try applyWide(out[0 .. n + 1], form, inputs, try cfgs.get(key, build), s, pipe)) {
        api.free(out[n]);
        out[n] = api.none;
    } else {
        key.wide = false;
        try applyNarrow(out[0..n], form, inputs, &key, pipeOf(key, inputs));
    }
    return .{ .post = out[0], .h = out[1], .m = if (expand) out[2] else null };
}

/// One wide launch's pipeline as the engine instantiates it: the form, the template values its config sets and its
/// inputs' dtypes. A GPU grants each pipeline its own threads a group, so each holds its own grant.
const Pipe = struct { form: Form, wide: bool, hc: c_int, d: c_int, tg: c_int, eps: c_int, osplit: c_int, dts: [max_ins]u8 };
const max_ins = 12;

fn pipeOf(key: Key, inputs: []const Arr) Pipe {
    var p: Pipe = .{ .form = key.form, .wide = key.wide, .hc = key.hc, .d = key.d, .tg = key.tg, .eps = key.eps, .osplit = key.osplit, .dts = @splat(0xff) };
    // Every form takes at most `max_ins` inputs (`kernel`).
    for (inputs, p.dts[0..inputs.len]) |a, *dt| dt.* = @intCast(@backingInt(api.dtype(a)));
    return p;
}

const gpa = std.heap.c_allocator;

/// Each wide pipeline's grant, once a launch answered it (a served one, or the load's probe, `probeNoted`): a refused
/// pipeline runs each row as one threadgroup from then on.
var grants: std.AutoHashMapUnmanaged(Pipe, bool) = .empty;

/// Each one-threadgroup pipeline's threads a group, once a launch answered it: `hc_tg`, or the widest halving of it the
/// GPU grants (Metal caps a register-heavy pipeline below 1024 on an M1 or M2, each pipeline at its own count).
var narrow_tgs: std.AutoHashMapUnmanaged(Pipe, c_int) = .empty;

/// The wide pipelines a dry forward reached with no grant latched, each with its inputs' shapes: `Model.probeWide`'s
/// census, which `probeNoted` then launches.
pub const Census = struct {
    noted: std.ArrayList(Noted) = .empty,

    const Noted = struct { pipe: Pipe, n: usize, shapes: [max_ins][3]c_int = undefined, dims: [max_ins]usize = undefined };

    pub fn deinit(self: *Census) void {
        self.noted.deinit(gpa);
        self.noted = .empty;
    }

    fn note(self: *Census, pipe: Pipe, inputs: []const Arr) !void {
        if (inputs.len > max_ins) return error.Hy4HcCensusInputs;
        for (inputs) |a| if (api.getShape(a).len > 3) return error.Hy4HcCensusInputs;
        for (self.noted.items) |n| if (std.meta.eql(n.pipe, pipe)) return;
        var n: Noted = .{ .pipe = pipe, .n = inputs.len };
        for (inputs, 0..) |a, i| {
            const sh = api.getShape(a);
            n.dims[i] = sh.len;
            @memcpy(n.shapes[i][0..sh.len], sh);
        }
        try self.noted.append(gpa, n);
    }
};

/// While set, a dry launch whose pipeline holds no grant is noted here instead of refused.
pub var census: ?*Census = null;

var active_census: Census = .{};

pub fn beginCensus() void {
    active_census.noted.clearRetainingCapacity();
    census = &active_census;
}

pub fn stopCensus() void {
    census = null;
}

pub fn probeAndEndCensus(s: api.Stream) !void {
    census = null;
    defer active_census.deinit();
    try probeNoted(s, &active_census);
}

pub fn abortCensus() void {
    census = null;
    active_census.deinit();
}

/// Each pipeline `c` noted launched once for real, on zeros of its inputs' shapes, so its grant latches as a served
/// launch latches it (the values make no difference to a grant).
pub fn probeNoted(s: api.Stream, c: *const Census) !void {
    for (c.noted.items) |n| {
        if (if (n.pipe.wide) grants.contains(n.pipe) else narrow_tgs.contains(n.pipe)) continue;
        var o: Ops = .{ .s = s };
        defer o.deinit();
        var ins: [max_ins]Arr = undefined;
        for (ins[0..n.n], n.shapes[0..n.n], n.dims[0..n.n], n.pipe.dts[0..n.n]) |*x, sh, dims, dt|
            x.* = try o.contiguous(try o.zeros(sh[0..dims], @fromBackingInt(@intCast(dt))));
        // Every form's inputs end with the mix's base, its eps and the norm weight.
        const r = try runSplit(s, ins[0..n.n], ins[0], ins[n.n - 1], ins[n.n - 3], n.pipe.form, n.pipe.eps, n.pipe.osplit);
        _ = o.own(r.post) catch |e| {
            api.free(r.h);
            if (r.m) |m| api.free(m);
            return e;
        };
        _ = o.own(r.h) catch |e| {
            if (r.m) |m| api.free(m);
            return e;
        };
        if (r.m) |m| _ = try o.own(m);
    }
    try api.synchronize(s);
}

/// Every grant forgotten, as a fresh process holds none: a test seam, for a test that changes what the GPU grants.
pub fn forgetGrants() void {
    grants.clearRetainingCapacity();
    narrow_tgs.clearRetainingCapacity();
}

const pipe_encoded_len: usize = 1 + 1 + 5 * 4 + max_ins;

fn encodePipe(p: Pipe) [pipe_encoded_len]u8 {
    var out: [pipe_encoded_len]u8 = undefined;
    out[0] = @backingInt(p.form);
    out[1] = @intFromBool(p.wide);
    std.mem.writeInt(i32, out[2..6], p.hc, .little);
    std.mem.writeInt(i32, out[6..10], p.d, .little);
    std.mem.writeInt(i32, out[10..14], p.tg, .little);
    std.mem.writeInt(i32, out[14..18], p.eps, .little);
    std.mem.writeInt(i32, out[18..22], p.osplit, .little);
    @memcpy(out[22..][0..max_ins], &p.dts);
    return out;
}

fn validTg(tg: i32) bool {
    return tg >= 32 and tg <= 1024 and (tg & (tg - 1)) == 0;
}

fn decodePipe(raw: []const u8) ?Pipe {
    if (raw.len != pipe_encoded_len) return null;
    const form = std.enums.fromInt(Form, raw[0]) orelse return null;
    if (raw[1] > 1) return null;
    const hc = std.mem.readInt(i32, raw[2..6], .little);
    const d = std.mem.readInt(i32, raw[6..10], .little);
    const tg = std.mem.readInt(i32, raw[10..14], .little);
    if (hc <= 0 or d <= 0 or !validTg(tg)) return null;
    return .{
        .form = form,
        .wide = raw[1] != 0,
        .hc = hc,
        .d = d,
        .tg = tg,
        .eps = std.mem.readInt(i32, raw[14..18], .little),
        .osplit = std.mem.readInt(i32, raw[18..22], .little),
        .dts = raw[22..][0..max_ins].*,
    };
}

/// Serializes all latched `grants` and `narrow_tgs` matching `(hc, d)` in deterministic sorted order for plan envelope caching.
pub fn encodeGrants(a: std.mem.Allocator, hc: c_int, d: c_int) ![]u8 {
    const GrantRec = struct { key: [pipe_encoded_len]u8, val: u8 };
    const NarrowRec = struct { key: [pipe_encoded_len]u8, tg: i32 };
    var g_list: std.ArrayList(GrantRec) = .empty;
    defer g_list.deinit(a);
    var n_list: std.ArrayList(NarrowRec) = .empty;
    defer n_list.deinit(a);

    var git = grants.iterator();
    while (git.next()) |e| {
        if (e.key_ptr.hc == hc and e.key_ptr.d == d) {
            try g_list.append(a, .{ .key = encodePipe(e.key_ptr.*), .val = @intFromBool(e.value_ptr.*) });
        }
    }
    var nit = narrow_tgs.iterator();
    while (nit.next()) |e| {
        if (e.key_ptr.hc == hc and e.key_ptr.d == d) {
            try n_list.append(a, .{ .key = encodePipe(e.key_ptr.*), .tg = e.value_ptr.* });
        }
    }
    std.mem.sort(GrantRec, g_list.items, {}, struct {
        fn less(_: void, x: GrantRec, y: GrantRec) bool {
            return std.mem.lessThan(u8, &x.key, &y.key);
        }
    }.less);
    std.mem.sort(NarrowRec, n_list.items, {}, struct {
        fn less(_: void, x: NarrowRec, y: NarrowRec) bool {
            return std.mem.lessThan(u8, &x.key, &y.key);
        }
    }.less);

    const total = 4 + g_list.items.len * (pipe_encoded_len + 1) + 4 + n_list.items.len * (pipe_encoded_len + 4);
    const out = try a.alloc(u8, total);
    var at: usize = 0;
    std.mem.writeInt(u32, out[at..][0..4], @intCast(g_list.items.len), .little);
    at += 4;
    for (g_list.items) |rec| {
        @memcpy(out[at..][0..pipe_encoded_len], &rec.key);
        at += pipe_encoded_len;
        out[at] = rec.val;
        at += 1;
    }
    std.mem.writeInt(u32, out[at..][0..4], @intCast(n_list.items.len), .little);
    at += 4;
    for (n_list.items) |rec| {
        @memcpy(out[at..][0..pipe_encoded_len], &rec.key);
        at += pipe_encoded_len;
        std.mem.writeInt(i32, out[at..][0..4], rec.tg, .little);
        at += 4;
    }
    return out;
}

/// Validates and restores `grants` and `narrow_tgs` from bytes produced by `encodeGrants`.
/// Returns false without mutating process tables if the payload is truncated or malformed.
pub fn decodeGrants(bytes: []const u8) !bool {
    return decodeGrantsImpl(bytes, null);
}

/// Like `decodeGrants`, additionally verifying that every entry matches the model's `(hc, d)`.
pub fn decodeGrantsFor(bytes: []const u8, hc: c_int, d: c_int) !bool {
    return decodeGrantsImpl(bytes, .{ .hc = hc, .d = d });
}

fn decodeGrantsImpl(bytes: []const u8, expect: ?struct { hc: c_int, d: c_int }) !bool {
    if (expect) |ex| if (ex.hc <= 0 or ex.d <= 0) return false;
    if (bytes.len < 8) return false;
    const ng: usize = std.mem.readInt(u32, bytes[0..4], .little);
    const g_bytes = std.math.mul(usize, ng, pipe_encoded_len + 1) catch return false;
    const mid = std.math.add(usize, 4 + 4, g_bytes) catch return false;
    if (mid > bytes.len) return false;
    const nn: usize = std.mem.readInt(u32, bytes[4 + g_bytes ..][0..4], .little);
    const n_bytes = std.math.mul(usize, nn, pipe_encoded_len + 4) catch return false;
    const total = std.math.add(usize, mid, n_bytes) catch return false;
    if (total != bytes.len) return false;

    // Validate all records completely before mutating global maps.
    var at: usize = 4;
    for (0..ng) |_| {
        const p = decodePipe(bytes[at..][0..pipe_encoded_len]) orelse return false;
        if (!p.wide) return false;
        if (expect) |ex| if (p.hc != ex.hc or p.d != ex.d) return false;
        at += pipe_encoded_len;
        if (bytes[at] > 1) return false;
        at += 1;
    }
    at += 4;
    for (0..nn) |_| {
        const p = decodePipe(bytes[at..][0..pipe_encoded_len]) orelse return false;
        if (p.wide) return false;
        if (expect) |ex| if (p.hc != ex.hc or p.d != ex.d) return false;
        at += pipe_encoded_len;
        const tg = std.mem.readInt(i32, bytes[at..][0..4], .little);
        if (!validTg(tg) or tg > p.tg) return false;
        at += 4;
    }

    at = 4;
    for (0..ng) |_| {
        const p = decodePipe(bytes[at..][0..pipe_encoded_len]).?;
        at += pipe_encoded_len;
        try grants.put(gpa, p, bytes[at] != 0);
        at += 1;
    }
    at += 4;
    for (0..nn) |_| {
        const p = decodePipe(bytes[at..][0..pipe_encoded_len]).?;
        at += pipe_encoded_len;
        const tg = std.mem.readInt(i32, bytes[at..][0..4], .little);
        at += 4;
        try narrow_tgs.put(gpa, p, tg);
    }
    return true;
}

/// Wide launches made since the process began.
pub var wide_launches: u64 = 0;

/// The wide launch into `outs`; false, the pipeline's grant latched off, where the GPU grants `pipe` fewer than `hc_tg`
/// threads a group (the caller takes the one-threadgroup launch).
fn applyWide(outs: []Arr, form: Form, inputs: []const Arr, cfg: kcfg.Config, s: api.Stream, pipe: Pipe) !bool {
    if (!api.isStream(s)) return error.Hy4HcWideStream;
    api.launchCounted(try kernel(form, true), inputs, cfg, outs) catch |e| switch (e) {
        error.ThreadGroupTooLarge => {
            try grants.put(gpa, pipe, false);
            log.warn("[engine] hy4 hc: this GPU does not grant the wide {s} mix {d} threads a group; its rows run one threadgroup each\n", .{ @tagName(form), hck.shared().hc_tg });
            return false;
        },
        else => return e,
    };
    // A dry launch runs nothing and learns nothing of the grant.
    if (!api.engine.dryOn()) {
        wide_launches += 1;
        const g = try grants.getOrPut(gpa, pipe);
        if (!g.found_existing) g.value_ptr.* = true;
    }
    return true;
}

/// Lowers `hck.shared().hc_tg` to the widest halving this GPU grants every form's one-threadgroup launch of one row of 4 streams
/// of `d` (an M1 caps the fused forms below 1024), so every hyper-connection kernel of the process, tiled or fused, runs
/// at one width and the two give the same bytes. The load runs it after `hck.probeIdentity`, before it records a plan.
pub fn probeForms(s: api.Stream, d: c_int) !void {
    const scope = api.enter(s);
    defer scope.end();
    const was = wide_on;
    wide_on = false;
    defer wide_on = was;
    while (true) {
        forgetGrants();
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const c = try FormCase.zeros(&o, 1, d, if (d >= 3072) 32 else 16);
        var least: c_int = @intCast(hck.shared().hc_tg);
        for (std.enums.values(Form)) |f| {
            switch (f) {
                .plain, .expand => {},
                .back, .expand_norm => if (d > 3072) continue,
                .back_inner, .expand_parts, .expand_rows => if (d > 3072 or @rem(d, 128) != 0) continue,
            }
            const r = try c.run(&o, f);
            try api.eval(r.h);
            var it = narrow_tgs.valueIterator();
            while (it.next()) |tg| least = @min(least, tg.*);
        }
        forgetGrants();
        if (least == hck.shared().hc_tg) return;
        log.info("[engine] hy4 hc: this GPU grants the fused mixes {d} threads a group; every hyper-connection kernel runs at it\n", .{least});
        hck.shared().hc_tg = @intCast(least);
    }
}

/// The one-threadgroup-a-row launch into `outs` at its pipeline's latched threads a group; unlatched, at `key.tg`, halved
/// on each size refusal until the GPU grants it (32 the last try). A dry recording learns no grant: it records at
/// `key.tg`, the width `probeForms` left every form granted, and a census notes the pipeline for its probe to latch.
fn applyNarrow(outs: []Arr, form: Form, inputs: []const Arr, key: *Key, pipe: Pipe) !void {
    if (narrow_tgs.get(pipe)) |tg| {
        key.tg = tg;
        return api.launch(try kernel(form, false), inputs, try cfgs.get(key.*, build), outs);
    }
    if (api.engine.dryOn()) {
        if (census) |c| try c.note(pipe, inputs);
        return api.launch(try kernel(form, false), inputs, try cfgs.get(key.*, build), outs);
    }
    while (true) {
        api.launch(try kernel(form, false), inputs, try cfgs.get(key.*, build), outs) catch |e| switch (e) {
            error.ThreadGroupTooLarge => {
                if (key.tg <= 32) return e;
                log.warn("[engine] hy4 hc: this GPU does not grant the {s} mix {d} threads a group; its rows run at {d}\n", .{ @tagName(form), key.tg, @divExact(key.tg, 2) });
                key.tg = @divExact(key.tg, 2);
                continue;
            },
            else => return e,
        };
        try narrow_tgs.put(gpa, pipe, key.tg);
        return;
    }
}

/// `mixTiled` and `normIdentity` of the stream `x` [L, HC, D] f32 (`applies`): `post` [L, HC] and the normed row `h`
/// [L, D] f32. `eps` is `hc_kernels.identityEps`'s. The caller frees both.
pub fn mixNorm(s: api.Stream, x: Arr, hw: hck.HcWeights, eps: Arr, norm_w: Arr) !Normed {
    return run(s, &.{ x, hw.fn_w, hw.scale, hw.base, eps, norm_w }, x, norm_w, hw.base, .plain, 0);
}

/// `mixExpandIdentity(h, y, post_in)` and `normIdentity` of its stream: also the expanded stream `m` [L, HC, D] f32.
/// The caller frees all three.
pub fn mixExpandNorm(s: api.Stream, h: Arr, y: Arr, post_in: Arr, hw: hck.HcWeights, eps: Arr, norm_w: Arr) !Normed {
    return run(s, &.{ h, y, post_in, hw.fn_w, hw.scale, hw.base, eps, norm_w }, h, norm_w, hw.base, .expand, 0);
}

/// A layer's combine norm (`hy4_norm.rowsExpand(a, b, wn, combine_eps, h, post_in)`: its write-back into the streams
/// `h`) and the next layer's `mixNorm` of the streams it gives, in one launch: `m` is the streams, `post` and `h` the
/// next layer's. `a`, `b` [L, D] f32 or BF16, `wn` [D]; the rest as `mixExpandNorm`. The caller frees all three.
pub fn backMixNorm(s: api.Stream, h: Arr, post_in: Arr, a: Arr, b: Arr, wn: Arr, combine_eps: f32, hw: hck.HcWeights, eps: Arr, norm_w: Arr) !Normed {
    return run(s, &.{ h, post_in, a, b, wn, hw.fn_w, hw.scale, hw.base, eps, norm_w }, h, norm_w, hw.base, .back, kcfg.bits(combine_eps));
}

/// `backMixNorm` reading the shared expert's down and `lat_up` as their unfinished GEMM rows and their `svh`: the two
/// finishes ride the mix's launch, their bytes.
pub fn backMixNormInner(s: api.Stream, h: Arr, post_in: Arr, a: Arr, a_svh: Arr, b: Arr, b_svh: Arr, wn: Arr, combine_eps: f32, hw: hck.HcWeights, eps: Arr, norm_w: Arr) !Normed {
    return run(s, &.{ h, post_in, a, a_svh, b, b_svh, wn, hw.fn_w, hw.scale, hw.base, eps, norm_w }, h, norm_w, hw.base, .back_inner, kcfg.bits(combine_eps));
}

/// Whether `backMixNormInner` serves: `backMixNorm`'s shapes, `a` and `b` as [rows, D] unfinished rows with a D-wide
/// `svh`, and `wn`/`norm_w` sharing a f32/BF16 dtype.
pub fn backInnerApplies(s: api.Stream, h: Arr, post_in: Arr, a: Arr, a_svh: Arr, b: Arr, b_svh: Arr, wn: Arr, hw: hck.HcWeights, norm_w: Arr) bool {
    if (!fusedApplies(s, h, hw, norm_w)) return false;
    const hs = api.getShape(h);
    const d = hs[2];
    const rows = [_]c_int{ hs[0], d };
    const lanes = [_]c_int{ hs[0], hs[1] };
    inline for (.{ a, b }) |r| {
        if (!std.mem.eql(c_int, api.getShape(r), &rows) or api.dtype(r) != .float16) return false;
    }
    inline for (.{ a_svh, b_svh }) |sv| {
        if (api.dtype(sv) != .float16 or api.size(sv) != @as(usize, @intCast(d))) return false;
    }
    return kernel_contracts.HcMixNorm.formDimsFit(.back_inner, d, null) and std.mem.eql(c_int, api.getShape(post_in), &lanes) and api.dtype(post_in) == .float32 and
        api.getShape(wn).len == 1 and api.getShape(wn)[0] == d and api.dtype(wn) == api.dtype(norm_w);
}

/// The expand of `h` by the post mix and `a` normed by `wn`, then the next mix and its norm, in one launch: `a`'s norm
/// and the expand's write-back no longer launch apart.
pub fn expandNormMixNorm(s: api.Stream, h: Arr, post_in: Arr, a: Arr, wn: Arr, norm_eps: f32, hw: hck.HcWeights, eps: Arr, norm_w: Arr) !Normed {
    return run(s, &.{ h, post_in, a, wn, hw.fn_w, hw.scale, hw.base, eps, norm_w }, h, norm_w, hw.base, .expand_norm, kcfg.bits(norm_eps));
}

/// Whether `expandNormMixNorm` takes these operands: `fusedApplies`' shapes, the attention rows `a` [T, d] f32 or BF16
/// with their norm weight matching `norm_w`'s dtype, and the post mix [T, n] f32.
pub fn expandNormApplies(s: api.Stream, h: Arr, post_in: Arr, a: Arr, wn: Arr, hw: hck.HcWeights, norm_w: Arr) bool {
    if (!fusedApplies(s, h, hw, norm_w)) return false;
    const hs = api.getShape(h);
    const rows = [_]c_int{ hs[0], hs[2] };
    const lanes = [_]c_int{ hs[0], hs[1] };
    return kernel_contracts.HcMixNorm.formDimsFit(.expand_norm, hs[2], null) and std.mem.eql(c_int, api.getShape(a), &rows) and f32OrBf16(a) and
        std.mem.eql(c_int, api.getShape(post_in), &lanes) and api.dtype(post_in) == .float32 and
        api.getShape(wn).len == 1 and api.getShape(wn)[0] == hs[2] and api.dtype(wn) == api.dtype(norm_w);
}

/// `mixExpandNorm(h, y, post_in)` of `y = RMSNorm_ow(W_o's rows)` finished in the launch from that launch's k-split
/// partials `op` [L * osplit, D] f32 and its `osvh` [D] (f16), the norm over `ow` [D] with `o_eps` as
/// `rows_finish_rms_thru` takes it: the bytes of that finish and `mixExpandNorm`. The caller frees all three.
pub fn mixExpandNormParts(s: api.Stream, h: Arr, post_in: Arr, op: Arr, osvh: Arr, osplit: c_int, ow: Arr, o_eps: f32, hw: hck.HcWeights, eps: Arr, norm_w: Arr) !Normed {
    if (!expandPartsApplies(s, h, post_in, op, osvh, osplit, ow, hw, norm_w)) return error.Hy4HcPartsShape;
    return runSplit(s, &.{ h, op, osvh, ow, post_in, hw.fn_w, hw.scale, hw.base, eps, norm_w }, h, norm_w, hw.base, .expand_parts, kcfg.bits(o_eps), osplit);
}

/// `mixExpandNormParts` of W_o's finished rows `oy` [L, D] f32 (the bytes its finish gives) in place of its partials:
/// the bytes of `rows_finish_rms_thru`'s norm over `ow` with `o_eps` and `mixExpandNorm`. The caller frees all three.
pub fn mixExpandNormRows(s: api.Stream, h: Arr, post_in: Arr, oy: Arr, ow: Arr, o_eps: f32, hw: hck.HcWeights, eps: Arr, norm_w: Arr) !Normed {
    if (!expandRowsApplies(s, h, post_in, oy, ow, hw, norm_w)) return error.Hy4HcPartsShape;
    return run(s, &.{ h, oy, ow, post_in, hw.fn_w, hw.scale, hw.base, eps, norm_w }, h, norm_w, hw.base, .expand_rows, kcfg.bits(o_eps));
}

/// Whether `mixExpandNormRows` takes `h` [L, 4, D] (`fusedApplies`), `post_in` [L, 4] f32, `oy` [L, D] f32 and `ow` [D]
/// matching `norm_w`'s f32/BF16 dtype, D on the 128 grid within `t_y`'s 3,072-float cap.
pub fn expandRowsApplies(s: api.Stream, h: Arr, post_in: Arr, oy: Arr, ow: Arr, hw: hck.HcWeights, norm_w: Arr) bool {
    if (!fusedApplies(s, h, hw, norm_w)) return false;
    const hs = api.getShape(h);
    const d = hs[2];
    const lanes = [_]c_int{ hs[0], hs[1] };
    const rows = [_]c_int{ hs[0], d };
    return kernel_contracts.HcMixNorm.formDimsFit(.expand_rows, d, null) and std.mem.eql(c_int, api.getShape(oy), &rows) and api.dtype(oy) == .float32 and
        api.size(ow) == @as(usize, @intCast(d)) and api.dtype(ow) == api.dtype(norm_w) and
        std.mem.eql(c_int, api.getShape(post_in), &lanes) and api.dtype(post_in) == .float32;
}

/// Whether `mixExpandNormParts` takes `h` [L, 4, D] (`fusedApplies`), `post_in` [L, 4] f32, `op` [L * osplit, D] f32,
/// `osvh` [D] f16 and `ow` [D] matching `norm_w`'s f32/BF16 dtype, D on the 128 grid within `t_y`'s 3,072-float cap.
pub fn expandPartsApplies(s: api.Stream, h: Arr, post_in: Arr, op: Arr, osvh: Arr, osplit: c_int, ow: Arr, hw: hck.HcWeights, norm_w: Arr) bool {
    if (!fusedApplies(s, h, hw, norm_w) or osplit < 1) return false;
    const hs = api.getShape(h);
    const d = hs[2];
    const lanes = [_]c_int{ hs[0], hs[1] };
    const parts = [_]c_int{ hs[0] * osplit, d };
    return kernel_contracts.HcMixNorm.formDimsFit(.expand_parts, d, osplit) and std.mem.eql(c_int, api.getShape(op), &parts) and api.dtype(op) == .float32 and
        api.size(osvh) == @as(usize, @intCast(d)) and api.dtype(osvh) == .float16 and
        api.size(ow) == @as(usize, @intCast(d)) and api.dtype(ow) == api.dtype(norm_w) and
        std.mem.eql(c_int, api.getShape(post_in), &lanes) and api.dtype(post_in) == .float32;
}

/// Whether `backMixNorm` takes `h` [L, 4, D] (`fusedApplies`), `post_in` [L, 4] f32, the rows `a` and `b` [L, D] and
/// the norm weight `wn` [D] matching `norm_w`'s f32/BF16 dtype (D within `t_y`'s 3,072-float cap).
pub fn backApplies(s: api.Stream, h: Arr, post_in: Arr, a: Arr, b: Arr, wn: Arr, hw: hck.HcWeights, norm_w: Arr) bool {
    if (!fusedApplies(s, h, hw, norm_w)) return false;
    const hs = api.getShape(h);
    const rows = [_]c_int{ hs[0], hs[2] };
    const lanes = [_]c_int{ hs[0], hs[1] };
    inline for (.{ a, b }) |r| {
        if (!std.mem.eql(c_int, api.getShape(r), &rows) or !f32OrBf16(r)) return false;
    }
    return kernel_contracts.HcMixNorm.formDimsFit(.back, hs[2], null) and std.mem.eql(c_int, api.getShape(post_in), &lanes) and api.dtype(post_in) == .float32 and
        api.getShape(wn).len == 1 and api.getShape(wn)[0] == hs[2] and api.dtype(wn) == api.dtype(norm_w);
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;

const gauss_period = 32749;
var gauss_base: [gauss_period]f32 = undefined;
var gauss_ready = false;

fn ensureGauss() []const f32 {
    if (!gauss_ready) {
        var r = std.Random.DefaultPrng.init(0x4c_5eeda11);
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

fn randomArr(o: *Ops, shape: []const c_int, dt: api.Dtype, seed: u64, sc: f64) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const base = ensureGauss();
    const s: f32 = @floatCast(sc);
    var idx = @as(usize, @intCast((seed *% 997) % base.len));
    switch (dt) {
        .float32 => {
            const v = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(v);
            for (v) |*d| {
                d.* = base[idx] * s;
                idx += 1;
                if (idx == base.len) idx = 0;
            }
            return o.own(try api.newData(v.ptr, shape, .float32));
        },
        .bfloat16 => {
            const v = try testing.allocator.alloc(u16, n);
            defer testing.allocator.free(v);
            for (v) |*d| {
                d.* = f32ToBf16(base[idx] * s);
                idx += 1;
                if (idx == base.len) idx = 0;
            }
            return o.own(try api.newData(v.ptr, shape, .bfloat16));
        },
        .float16 => {
            const v = try testing.allocator.alloc(f16, n);
            defer testing.allocator.free(v);
            for (v) |*d| {
                d.* = @floatCast(base[idx] * s);
                idx += 1;
                if (idx == base.len) idx = 0;
            }
            return o.own(try api.newData(v.ptr, shape, .float16));
        },
        else => {
            const v = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(v);
            for (v) |*d| {
                d.* = base[idx] * s;
                idx += 1;
                if (idx == base.len) idx = 0;
            }
            return o.cast(try o.own(try api.newData(v.ptr, shape, .float32)), dt);
        },
    }
}

fn f32Bytes(a: Arr) ![]const u8 {
    return std.mem.sliceAsBytes(try api.data(f32, a));
}

fn bytesOf(o: *Ops, a: Arr) ![]const u8 {
    const c = try o.contiguous(a);
    try api.eval(c);
    return std.mem.sliceAsBytes(try api.data(f32, c));
}

test "hy4 hc: a decode row's mix and its collapse and norm in one launch give the bytes of the tiled mix and the identity norm after it, the expanded stream's too, at the release's 4 streams of 3,072 and the tiny's, one row and six" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tg_was = hck.shared().hc_tg;
    defer hck.shared().hc_tg = tg_was;
    for ([_]c_int{ 3072, 128 }) |d| {
        try probeForms(es, d);
        for ([_]c_int{ 1, 6 }) |t| {
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const seed: u64 = @intCast(3 * t + d);
            const h = try randomArr(&o, &.{ t, 4, d }, .float32, seed, 1);
            const y = try randomArr(&o, &.{ t, d }, .float32, seed + 1, 1);
            const pin = try randomArr(&o, &.{ t, 4 }, .float32, seed + 2, 1);
            const hw: hck.HcWeights = .{
                .fn_w = try randomArr(&o, &.{ 8, 4 * d }, .float32, seed + 3, 0.05),
                .scale = try randomArr(&o, &.{3}, .float32, seed + 4, 1),
                .base = try randomArr(&o, &.{8}, .float32, seed + 5, 1),
            };
            const w = try randomArr(&o, &.{d}, .bfloat16, seed + 6, 0.3);
            const eps = try o.own(try identityEps(1e-6, 1e-6, 2.0));
            try testing.expect(applies(es, h, hw.fn_w, hw.scale));
            // The plain mix.
            const z = try o.own(try hck.mixTiled(es, h, hw, eps, hck.shared().hc_mix_tile));
            const want = try normIdentity(es, z, h, w, eps);
            _ = try o.own(want.pre);
            const wp = try o.own(want.post);
            const wh = try o.own(want.h);
            // The mix over the expanded stream.
            const ex = try mixExpandIdentity(es, h, y, pin, hw, eps, hck.shared().hc_mix_tile);
            const em = try o.own(ex.m);
            const wx = try normIdentity(es, try o.own(ex.z), ex.m, w, eps);
            _ = try o.own(wx.pre);
            const xp = try o.own(wx.post);
            const xh = try o.own(wx.h);
            try api.evalAll(&.{ wp, wh, em, xp, xh });
            const before = api.engine.stats().dispatches;
            const got = try mixNorm(es, h, hw, eps, w);
            const gp = try o.own(got.post);
            const gh = try o.own(got.h);
            try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
            const gx = try mixExpandNorm(es, h, y, pin, hw, eps, w);
            const gxp = try o.own(gx.post);
            const gxh = try o.own(gx.h);
            const gxm = try o.own(gx.m.?);
            try api.evalAll(&.{ gp, gh, gxp, gxh, gxm });
            try testing.expectEqualSlices(u8, try f32Bytes(wp), try f32Bytes(gp));
            try testing.expectEqualSlices(u8, try f32Bytes(wh), try f32Bytes(gh));
            try testing.expectEqualSlices(u8, try f32Bytes(xp), try f32Bytes(gxp));
            try testing.expectEqualSlices(u8, try f32Bytes(xh), try f32Bytes(gxh));
            try testing.expectEqualSlices(u8, try f32Bytes(em), try f32Bytes(gxm));
        }
    }
}

test "hy4 hc: a layer's combine norm and write-back and the next layer's mix and norm in one launch give the bytes of rowsExpand and the mix after it, at the release's 4 streams of 3,072 and the tiny's, one row and six, 1,024 lanes and 512" {
    try api.requireGpu();
    const hy4_norm = @import("hy4_norm.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tg_was = hck.shared().hc_tg;
    defer hck.shared().hc_tg = tg_was;
    for ([_]usize{ 1024, 512 }) |tg| for ([_]c_int{ 3072, 128 }) |d| {
        hck.shared().hc_tg = tg;
        // A GPU that grants the fused mixes less (an M1) runs every kernel of the case at what it grants.
        try probeForms(es, d);
        for ([_]c_int{ 1, 6 }) |t| {
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const seed: u64 = @intCast(7 * t + d + @as(c_int, @intCast(tg)));
            const h = try randomArr(&o, &.{ t, 4, d }, .float32, seed, 1);
            const up = try randomArr(&o, &.{ t, d }, .float32, seed + 1, 0.7);
            const shared = try randomArr(&o, &.{ t, d }, .float32, seed + 2, 0.4);
            const pin = try randomArr(&o, &.{ t, 4 }, .float32, seed + 3, 1);
            const wn = try randomArr(&o, &.{d}, .bfloat16, seed + 4, 0.3);
            const hw: hck.HcWeights = .{
                .fn_w = try randomArr(&o, &.{ 8, 4 * d }, .float32, seed + 5, 0.05),
                .scale = try randomArr(&o, &.{3}, .float32, seed + 6, 1),
                .base = try randomArr(&o, &.{8}, .float32, seed + 7, 1),
            };
            const w = try randomArr(&o, &.{d}, .bfloat16, seed + 8, 0.3);
            const eps = try o.own(try identityEps(1e-5, 1e-6, 2.0));
            try testing.expect(backApplies(es, h, pin, up, shared, wn, hw, w));
            const m = try o.own(try hy4_norm.rowsExpand(es, up, shared, wn, 1e-5, h, pin));
            const want = try mixNorm(es, m, hw, eps, w);
            const wp = try o.own(want.post);
            const wh = try o.own(want.h);
            try api.evalAll(&.{ m, wp, wh });
            const before = api.engine.stats().dispatches;
            const got = try backMixNorm(es, h, pin, up, shared, wn, 1e-5, hw, eps, w);
            const gm = try o.own(got.m.?);
            const gp = try o.own(got.post);
            const gh = try o.own(got.h);
            try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
            try api.evalAll(&.{ gm, gp, gh });
            try testing.expectEqualSlices(u8, try f32Bytes(m), try f32Bytes(gm));
            try testing.expectEqualSlices(u8, try f32Bytes(wp), try f32Bytes(gp));
            try testing.expectEqualSlices(u8, try f32Bytes(wh), try f32Bytes(gh));
        }
    };
}

/// The inputs of every form at `t` rows of 4 streams of `d`, W_o's partials `osplit` a row.
const FormCase = struct {
    h: Arr,
    y: Arr,
    pin: Arr,
    up: Arr,
    shared: Arr,
    up_in: Arr,
    shared_in: Arr,
    wn: Arr,
    op: Arr,
    osvh: Arr,
    ow: Arr,
    osplit: c_int,
    hw: hck.HcWeights,
    w: Arr,
    eps: Arr,

    fn init(o: *Ops, t: c_int, d: c_int, osplit: c_int, seed: u64) !FormCase {
        return .{
            .h = try o.contiguous(try randomArr(o, &.{ t, 4, d }, .float32, seed, 1)),
            .y = try o.contiguous(try randomArr(o, &.{ t, d }, .float32, seed + 1, 1)),
            .pin = try o.contiguous(try randomArr(o, &.{ t, 4 }, .float32, seed + 2, 1)),
            .up = try o.contiguous(try randomArr(o, &.{ t, d }, .float32, seed + 3, 0.7)),
            .shared = try o.contiguous(try randomArr(o, &.{ t, d }, .bfloat16, seed + 4, 0.4)),
            .up_in = try o.contiguous(try randomArr(o, &.{ t, d }, .float16, seed + 13, 0.7)),
            .shared_in = try o.contiguous(try randomArr(o, &.{ t, d }, .float16, seed + 14, 0.4)),
            .wn = try o.contiguous(try randomArr(o, &.{d}, .bfloat16, seed + 5, 0.3)),
            .op = try o.contiguous(try randomArr(o, &.{ t * osplit, d }, .float32, seed + 6, 1)),
            .osvh = try o.contiguous(try randomArr(o, &.{d}, .float16, seed + 7, 0.5)),
            .ow = try o.contiguous(try randomArr(o, &.{d}, .bfloat16, seed + 8, 0.3)),
            .osplit = osplit,
            .hw = .{
                .fn_w = try o.contiguous(try randomArr(o, &.{ 8, 4 * d }, .float32, seed + 9, 0.05)),
                .scale = try o.contiguous(try randomArr(o, &.{3}, .float32, seed + 10, 1)),
                .base = try o.contiguous(try randomArr(o, &.{8}, .float32, seed + 11, 1)),
            },
            .w = try o.contiguous(try randomArr(o, &.{d}, .bfloat16, seed + 12, 0.3)),
            .eps = try o.own(try identityEps(1e-5, 1e-6, 2.0)),
        };
    }

    /// `init`'s shapes and dtypes filled with zeros: what a grant reads, outside a test.
    fn zeros(o: *Ops, t: c_int, d: c_int, osplit: c_int) !FormCase {
        const z = struct {
            fn of(od: *Ops, shape: []const c_int, dt: api.Dtype) !Arr {
                return od.contiguous(try od.zeros(shape, dt));
            }
        }.of;
        return .{
            .h = try z(o, &.{ t, 4, d }, .float32),
            .y = try z(o, &.{ t, d }, .float32),
            .pin = try z(o, &.{ t, 4 }, .float32),
            .up = try z(o, &.{ t, d }, .float32),
            .shared = try z(o, &.{ t, d }, .bfloat16),
            .up_in = try z(o, &.{ t, d }, .float16),
            .shared_in = try z(o, &.{ t, d }, .float16),
            .wn = try z(o, &.{d}, .bfloat16),
            .op = try z(o, &.{ t * osplit, d }, .float32),
            .osvh = try z(o, &.{d}, .float16),
            .ow = try z(o, &.{d}, .bfloat16),
            .osplit = osplit,
            .hw = .{ .fn_w = try z(o, &.{ 8, 4 * d }, .float32), .scale = try z(o, &.{3}, .float32), .base = try z(o, &.{8}, .float32) },
            .w = try z(o, &.{d}, .bfloat16),
            .eps = try o.own(try identityEps(1e-5, 1e-6, 2.0)),
        };
    }

    /// The form's launch, its outputs owned by `o`.
    fn run(c: FormCase, o: *Ops, form: Form) !Normed {
        const r = switch (form) {
            .plain => try mixNorm(o.s, c.h, c.hw, c.eps, c.w),
            .expand => try mixExpandNorm(o.s, c.h, c.y, c.pin, c.hw, c.eps, c.w),
            .back => try backMixNorm(o.s, c.h, c.pin, c.up, c.shared, c.wn, 1e-5, c.hw, c.eps, c.w),
            .back_inner => try backMixNormInner(o.s, c.h, c.pin, c.up_in, c.osvh, c.shared_in, c.osvh, c.wn, 1e-5, c.hw, c.eps, c.w),
            .expand_norm => try expandNormMixNorm(o.s, c.h, c.pin, c.y, c.wn, 1e-5, c.hw, c.eps, c.w),
            .expand_parts => try mixExpandNormParts(o.s, c.h, c.pin, c.op, c.osvh, c.osplit, c.ow, 1e-5, c.hw, c.eps, c.w),
            .expand_rows => try mixExpandNormRows(o.s, c.h, c.pin, c.y, c.ow, 1e-5, c.hw, c.eps, c.w),
        };
        return .{ .post = try o.own(r.post), .h = try o.own(r.h), .m = if (r.m) |m| try o.own(m) else null };
    }
};

test "hy4 hc: the wide launch gives the one-threadgroup launch's bytes for every form, one launch a site, at the release's 4 streams of 3,072 and the tiny's, one row, three (a padded grid) and eight, 1,024 lanes and 512" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tg_was = hck.shared().hc_tg;
    defer hck.shared().hc_tg = tg_was;
    defer wide_on = true;
    forgetGrants();
    defer forgetGrants();
    for ([_]struct { tg: usize, d: c_int }{
        .{ .tg = 1024, .d = 3072 },
        .{ .tg = 1024, .d = 128 },
        .{ .tg = 512, .d = 3072 },
        .{ .tg = 512, .d = 128 },
        .{ .tg = 256, .d = 384 },
    }) |cfg| {
        const tg = cfg.tg;
        const d = cfg.d;
        hck.shared().hc_tg = tg;
        // A GPU that grants the fused mixes less (an M1) runs every kernel of the case at what it grants.
        try probeForms(es, d);
        for ([_]c_int{ 1, 3, 8 }) |t| {
            var o: Ops = .{ .s = es };
            defer o.deinit();
            const osplit: c_int = if (d == 3072) 32 else 16;
            const c = try FormCase.init(&o, t, d, osplit, @intCast(11 * t + d + @as(c_int, @intCast(tg))));
            try testing.expect(takesWide(es, t, 4));
            const forms = [_]Form{ .plain, .expand, .back, .back_inner, .expand_norm, .expand_parts, .expand_rows };
            var wants: [forms.len]Normed = undefined;
            var gots: [forms.len]Normed = undefined;
            var eval_buf: [forms.len * 3]Arr = undefined;
            var en: usize = 0;
            wide_on = false;
            for (forms, 0..) |form, fi| {
                wants[fi] = try c.run(&o, form);
                eval_buf[en] = wants[fi].post;
                en += 1;
                eval_buf[en] = wants[fi].h;
                en += 1;
                if (wants[fi].m) |m| {
                    eval_buf[en] = m;
                    en += 1;
                }
            }
            try api.evalAll(eval_buf[0..en]);
            wide_on = true;
            en = 0;
            for (forms, 0..) |form, fi| {
                const before = api.engine.stats().dispatches;
                const wide_before = wide_launches;
                gots[fi] = try c.run(&o, form);
                try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
                // A form whose wide pipeline this GPU refuses at this width (an M1 at 1,024 lanes) runs one threadgroup a row.
                if (wide_launches == wide_before) try testing.expect(refusedGrants() > 0) else try testing.expectEqual(wide_before + 1, wide_launches);
                eval_buf[en] = gots[fi].post;
                en += 1;
                eval_buf[en] = gots[fi].h;
                en += 1;
                if (gots[fi].m) |m| {
                    eval_buf[en] = m;
                    en += 1;
                }
            }
            try api.evalAll(eval_buf[0..en]);
            for (forms, 0..) |_, fi| {
                try testing.expectEqualSlices(u8, try f32Bytes(wants[fi].post), try f32Bytes(gots[fi].post));
                try testing.expectEqualSlices(u8, try f32Bytes(wants[fi].h), try f32Bytes(gots[fi].h));
                if (wants[fi].m) |m| try testing.expectEqualSlices(u8, try f32Bytes(m), try f32Bytes(gots[fi].m.?));
            }
        }
    }
}

test "hy4 hc: where the GPU grants the wide mix fewer threads a group than hc_tg, each row runs one threadgroup with the same bytes, from then on" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tp = api.kernel_mod.testPtrs();
    forgetGrants();
    defer {
        tp.grant_cap.* = std.math.maxInt(usize);
        tp.grant_cap_name.* = "";
        forgetGrants();
        wide_on = true;
    }
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const c = try FormCase.init(&o, 1, 3072, 32, 5);
    wide_on = false;
    const want = try c.run(&o, .plain);
    wide_on = true;
    tp.grant_cap.* = hck.shared().hc_tg / 2;
    tp.grant_cap_name.* = "sushi_hy4_hc_mix_norm_wide";
    for (0..2) |_| {
        const before = api.engine.stats().dispatches;
        const got = try c.run(&o, .plain);
        try api.eval(got.h);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try testing.expect(grants.count() == 1 and refusedGrants() == 1);
        try testing.expectEqualSlices(u8, try bytesOf(&o, want.post), try bytesOf(&o, got.post));
        try testing.expectEqualSlices(u8, try bytesOf(&o, want.h), try bytesOf(&o, got.h));
    }
}

test "hy4 hc: where the GPU grants a form's one-threadgroup launch fewer threads than hc_tg too, its rows run at the widest halving it grants, with that width's bytes, from then on" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tp = api.kernel_mod.testPtrs();
    const tg_was = hck.shared().hc_tg;
    defer {
        tp.grant_cap.* = std.math.maxInt(usize);
        tp.grant_cap_name.* = "";
        forgetGrants();
        wide_on = true;
        hck.shared().hc_tg = tg_was;
    }
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const c = try FormCase.init(&o, 1, 3072, 32, 11);
    const rung = hck.shared().hc_tg / 4;
    for ([_]Form{ .plain, .expand, .back, .expand_norm, .expand_parts, .expand_rows }) |form| {
        // Both widths of every form are capped, as an M1 caps a register-heavy pipeline (640, 384) below 1024.
        forgetGrants();
        tp.grant_cap.* = rung;
        tp.grant_cap_name.* = "sushi_hy4_hc_";
        var got: [2]Normed = undefined;
        for (&got) |*g| {
            g.* = try c.run(&o, form);
            try api.eval(g.h);
        }
        try testing.expectEqual(@as(usize, 1), narrow_tgs.count());
        var latched = narrow_tgs.valueIterator();
        try testing.expectEqual(@as(c_int, @intCast(rung)), latched.next().?.*);
        // What the form's one-threadgroup launch gives at that width on a GPU that grants it.
        tp.grant_cap.* = std.math.maxInt(usize);
        tp.grant_cap_name.* = "";
        forgetGrants();
        wide_on = false;
        hck.shared().hc_tg = rung;
        const want = try c.run(&o, form);
        hck.shared().hc_tg = tg_was;
        wide_on = true;
        for (got) |g| {
            try testing.expectEqualSlices(u8, try bytesOf(&o, want.post), try bytesOf(&o, g.post));
            try testing.expectEqualSlices(u8, try bytesOf(&o, want.h), try bytesOf(&o, g.h));
            if (want.m) |m| try testing.expectEqualSlices(u8, try bytesOf(&o, m), try bytesOf(&o, g.m.?));
        }
    }
}

test "hy4 hc: a dry recording that meets a one-threadgroup launch no probe latched (a prefill chunk's rows past rows_max) records it at the width the load's probe left, census or none, and plans what the real launch runs" {
    try api.requireGpu();
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tg_was = hck.shared().hc_tg;
    defer hck.shared().hc_tg = tg_was;
    defer forgetGrants();
    // The load's probe: hc_tg is then a width this GPU grants every form.
    try probeForms(es, 3072);
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const c = try FormCase.init(&o, 16, 3072, 32, 13);
    try api.eval(c.h);
    try testing.expect(!takesWide(es, 16, 4));
    for ([_]Form{ .plain, .expand, .back }) |form| {
        forgetGrants();
        var dd: plan.Driver = .{ .gpa = testing.allocator };
        defer dd.deinit();
        var dry = plan.Recorder.begin(testing.allocator);
        defer dry.deinit();
        {
            var od: Ops = .{ .s = es };
            defer od.deinit();
            try core.beginRecording(.{ .dry = .{ .driver = &dd } }, &dry);
            defer core.endRecording() catch {};
            _ = try c.run(&od, form);
        }
        var real = plan.Recorder.begin(testing.allocator);
        defer real.deinit();
        {
            var od: Ops = .{ .s = es };
            defer od.deinit();
            const got = blk: {
                try core.beginRecording(.real, &real);
                defer core.endRecording() catch {};
                break :blk try c.run(&od, form);
            };
            try api.eval(got.h);
        }
        try testing.expectEqual(@as(?plan.trace_mod.Difference, null), plan.trace_mod.firstDifference(real.view(), dry.view()));
    }
}

/// The grants latched off.
fn refusedGrants() usize {
    var n: usize = 0;
    var it = grants.valueIterator();
    while (it.next()) |g| n += @intFromBool(!g.*);
    return n;
}

test "hy4 hc: a GPU that refuses one form's wide pipeline: a dry recording with no grant is refused by name, a census notes each form's pipeline, the probe latches each grant, and each form then plans what it runs, the granted ones wide" {
    try api.requireGpu();
    const core = @import("../tensor/core.zig");
    const plan = @import("../tensor/plan/plan_api.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tp = api.kernel_mod.testPtrs();
    defer {
        tp.grant_cap.* = std.math.maxInt(usize);
        tp.grant_cap_name.* = "";
        forgetGrants();
    }
    const forms = [_]Form{ .plain, .expand, .back, .expand_norm, .expand_parts, .expand_rows };
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const c = try FormCase.init(&o, 1, 3072, 32, 7);
    try api.eval(c.h);
    // The forms whose wide pipeline this GPU itself refuses (an M1 refuses the heavier ones at 1,024 lanes).
    var own: [forms.len]bool = undefined;
    for (forms, &own) |form, *r| {
        forgetGrants();
        var od: Ops = .{ .s = es };
        defer od.deinit();
        const got = try c.run(&od, form);
        try api.eval(got.h);
        r.* = refusedGrants() > 0;
    }
    const Rec = struct {
        r: plan.Recorder,
        d: plan.Driver = .{ .gpa = testing.allocator },
        fn deinit(x: *@This()) void {
            x.r.deinit();
            x.d.deinit();
        }
        /// `form`'s launch recorded `dry` or real into `x`, its outputs owned by `od`.
        fn run(x: *@This(), cs: FormCase, od: *Ops, form: Form, dry: bool) !void {
            x.r = plan.Recorder.begin(testing.allocator);
            const got = blk: {
                try core.beginRecording(if (dry) .{ .dry = .{ .driver = &x.d } } else .real, &x.r);
                defer core.endRecording() catch {};
                break :blk try cs.run(od, form);
            };
            if (!dry) try api.eval(got.h);
        }
    };
    for ([_]Form{ .expand, .expand_parts }) |capped| {
        forgetGrants();
        tp.grant_cap.* = hck.shared().hc_tg / 2;
        tp.grant_cap_name.* = switch (capped) {
            .expand => "sushi_hy4_hc_mix_expand_norm_wide",
            else => "sushi_hy4_hc_expand_parts_mix_norm_wide",
        };
        // No grant and no census: refused by name.
        for (forms) |form| {
            var x: Rec = .{ .r = undefined };
            defer x.deinit();
            var od: Ops = .{ .s = es };
            defer od.deinit();
            try expectError(error.Hy4HcWideUnprobed, x.run(c, &od, form, true));
        }
        // The census notes each form's pipeline once; the probe latches each grant, the capped form's off.
        var cs: Census = .{};
        defer cs.deinit();
        {
            census = &cs;
            defer census = null;
            for (0..2) |_| for (forms) |form| {
                var x: Rec = .{ .r = undefined };
                defer x.deinit();
                var od: Ops = .{ .s = es };
                defer od.deinit();
                try x.run(c, &od, form, true);
            };
        }
        // Each form's wide pipeline, and the one-threadgroup pipeline of a form whose wide one is refused.
        var refused: [forms.len]bool = undefined;
        for (forms, own, &refused) |form, o_r, *r| r.* = o_r or form == capped;
        var wide_notes: usize = 0;
        for (cs.noted.items) |n| {
            if (n.pipe.wide) wide_notes += 1 else try testing.expect(refused[std.mem.indexOfScalar(Form, &forms, n.pipe.form).?]);
        }
        try testing.expectEqual(forms.len, wide_notes);
        try probeNoted(es, &cs);
        try testing.expectEqual(forms.len, grants.count());
        try testing.expectEqual(std.mem.count(bool, &refused, &.{true}), refusedGrants());
        for (forms, refused) |form, was_refused| {
            var dry: Rec = .{ .r = undefined };
            defer dry.deinit();
            var real: Rec = .{ .r = undefined };
            defer real.deinit();
            var od: Ops = .{ .s = es };
            defer od.deinit();
            try dry.run(c, &od, form, true);
            const before = wide_launches;
            try real.run(c, &od, form, false);
            try testing.expectEqual(!was_refused, wide_launches > before);
            try testing.expectEqual(@as(?plan.trace_mod.Difference, null), plan.trace_mod.firstDifference(real.r.view(), dry.r.view()));
        }
    }
}

test "hy4 hc: a census refuses by name an input it cannot note (more inputs than it holds, or a rank past three), and notes nothing" {
    try api.requireGpu();
    const one = [_]f32{0};
    const flat = try api.newData(&one, &.{1}, .float32);
    defer api.free(flat);
    const deep = try api.newData(&one, &.{ 1, 1, 1, 1 }, .float32);
    defer api.free(deep);
    var cs: Census = .{};
    defer cs.deinit();
    const pipe: Pipe = .{ .form = .plain, .wide = true, .hc = 4, .d = 1, .tg = 1, .eps = 0, .osplit = 0, .dts = @splat(0xff) };
    var many: [max_ins + 1]Arr = @splat(flat);
    try expectError(error.Hy4HcCensusInputs, cs.note(pipe, &many));
    try expectError(error.Hy4HcCensusInputs, cs.note(pipe, &.{ flat, deep }));
    try testing.expectEqual(@as(usize, 0), cs.noted.items.len);
}

test "hy4 hc: prefill rows past rows_max run plain, expand and back in one launch each, byte for byte" {
    try api.requireGpu();
    const hy4_norm = @import("hy4_norm.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tg_was = hck.shared().hc_tg;
    defer hck.shared().hc_tg = tg_was;
    for ([_]struct { t: c_int, d: c_int }{ .{ .t = 33, .d = 128 }, .{ .t = 64, .d = 3072 } }) |cs| {
        try probeForms(es, cs.d);
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed: u64 = @intCast(11 * cs.t + cs.d);
        const h = try o.contiguous(try randomArr(&o, &.{ cs.t, 4, cs.d }, .float32, seed, 1));
        const y = try o.contiguous(try randomArr(&o, &.{ cs.t, cs.d }, .float32, seed + 1, 1));
        const pin = try o.contiguous(try randomArr(&o, &.{ cs.t, 4 }, .float32, seed + 2, 1));
        const up = try o.contiguous(try randomArr(&o, &.{ cs.t, cs.d }, .bfloat16, seed + 3, 0.7));
        const shared = try o.contiguous(try randomArr(&o, &.{ cs.t, cs.d }, .bfloat16, seed + 4, 0.4));
        const wn = try o.contiguous(try randomArr(&o, &.{cs.d}, .bfloat16, seed + 5, 0.3));
        const hw: hck.HcWeights = .{
            .fn_w = try o.contiguous(try randomArr(&o, &.{ 8, 4 * cs.d }, .float32, seed + 6, 0.05)),
            .scale = try o.contiguous(try randomArr(&o, &.{3}, .float32, seed + 7, 1)),
            .base = try o.contiguous(try randomArr(&o, &.{8}, .float32, seed + 8, 1)),
        };
        const w = try o.contiguous(try randomArr(&o, &.{cs.d}, .bfloat16, seed + 9, 0.3));
        const eps = try o.own(try identityEps(1e-5, 1e-6, 2.0));
        try testing.expect(applies(es, h, hw.fn_w, hw.scale));
        try testing.expect(backApplies(es, h, pin, up, shared, wn, hw, w));

        const z = try o.own(try hck.mixTiled(es, h, hw, eps, hck.shared().hc_mix_tile));
        const want = try normIdentity(es, z, h, w, eps);
        _ = try o.own(want.pre);
        const wp = try o.own(want.post);
        const wh = try o.own(want.h);
        const ex = try mixExpandIdentity(es, h, y, pin, hw, eps, hck.shared().hc_mix_tile);
        const em = try o.own(ex.m);
        const wx = try normIdentity(es, try o.own(ex.z), ex.m, w, eps);
        _ = try o.own(wx.pre);
        const xp = try o.own(wx.post);
        const xh = try o.own(wx.h);
        const bm = try o.own(try hy4_norm.rowsExpand(es, up, shared, wn, 1e-5, h, pin));
        const bw = try mixNorm(es, bm, hw, eps, w);
        const bwp = try o.own(bw.post);
        const bwh = try o.own(bw.h);
        try api.evalAll(&.{ wp, wh, em, xp, xh, bm, bwp, bwh });

        const b0 = api.engine.stats().dispatches;
        const got = try mixNorm(es, h, hw, eps, w);
        const gp = try o.own(got.post);
        const gh = try o.own(got.h);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - b0);
        const b1 = api.engine.stats().dispatches;
        const gx = try mixExpandNorm(es, h, y, pin, hw, eps, w);
        const gxm = try o.own(gx.m.?);
        const gxp = try o.own(gx.post);
        const gxh = try o.own(gx.h);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - b1);
        const b2 = api.engine.stats().dispatches;
        const bg = try backMixNorm(es, h, pin, up, shared, wn, 1e-5, hw, eps, w);
        const bgm = try o.own(bg.m.?);
        const bgp = try o.own(bg.post);
        const bgh = try o.own(bg.h);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - b2);
        try api.evalAll(&.{ gp, gh, gxm, gxp, gxh, bgm, bgp, bgh });
        try testing.expectEqualSlices(u8, try f32Bytes(wp), try f32Bytes(gp));
        try testing.expectEqualSlices(u8, try f32Bytes(wh), try f32Bytes(gh));
        try testing.expectEqualSlices(u8, try f32Bytes(xp), try f32Bytes(gxp));
        try testing.expectEqualSlices(u8, try f32Bytes(xh), try f32Bytes(gxh));
        try testing.expectEqualSlices(u8, try f32Bytes(em), try f32Bytes(gxm));
        try testing.expectEqualSlices(u8, try f32Bytes(bm), try f32Bytes(bgm));
        try testing.expectEqualSlices(u8, try f32Bytes(bwp), try f32Bytes(bgp));
        try testing.expectEqualSlices(u8, try f32Bytes(bwh), try f32Bytes(bgh));
    }
}

test "hy4 hc: four-row prefill and its 65th row give the single-row bytes in one dispatch" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const old_tg = hck.shared().hc_tg;
    defer hck.shared().hc_tg = old_tg;
    hck.shared().hc_tg = 1024;
    try probeForms(es, 3072);
    if (hck.shared().hc_tg != 1024) return error.SkipZigTest;
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const c = try FormCase.init(&o, 65, 3072, 1, 651);
    for ([_]Form{ .expand_norm, .back_inner }) |form| {
        const cfg = try build(.{ .rows = 65, .hc = 4, .d = 3072, .tg = 1024, .form = form, .wide = false, .w_dt = .bfloat16, .base_dt = .float32, .eps = kcfg.bits(1e-5) });
        defer api.freeKernelConfig(cfg);
        try testing.expectEqual(17, cfg.grid[1]);
        cfg.grid[1] = 65;
        const inputs: []const Arr = if (form == .expand_norm)
            &.{ c.h, c.pin, c.y, c.wn, c.hw.fn_w, c.hw.scale, c.hw.base, c.eps, c.w }
        else
            &.{ c.h, c.pin, c.up_in, c.osvh, c.shared_in, c.osvh, c.wn, c.hw.fn_w, c.hw.scale, c.hw.base, c.eps, c.w };
        var want: [3]Arr = @splat(api.none);
        defer for (want) |a| api.free(a);
        try api.launch(try kernel(form, false), inputs, cfg, &want);
        try api.evalAll(&want);
        const before = api.engine.stats().dispatches;
        const got = try c.run(&o, form);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        const actual = [_]Arr{ got.post, got.h, got.m.? };
        try api.evalAll(&actual);
        for (want, actual) |ref, a| try testing.expectEqualSlices(u8, try f32Bytes(ref), try f32Bytes(a));
    }
}

test "hy4 hc: expandNormMixNorm norms a single bf16 sublayer output, expands and mixes in one launch, byte for byte" {
    try api.requireGpu();
    const hy4_norm = @import("hy4_norm.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tg_was = hck.shared().hc_tg;
    defer hck.shared().hc_tg = tg_was;
    const t: c_int = 64;
    const d: c_int = 3072;
    try probeForms(es, d);
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const h = try o.contiguous(try randomArr(&o, &.{ t, 4, d }, .float32, 301, 1));
    const y_raw = try o.contiguous(try randomArr(&o, &.{ t, d }, .bfloat16, 302, 0.8));
    const pin = try o.contiguous(try randomArr(&o, &.{ t, 4 }, .float32, 303, 1));
    const wn = try o.contiguous(try randomArr(&o, &.{d}, .bfloat16, 304, 0.3));
    const hw: hck.HcWeights = .{
        .fn_w = try o.contiguous(try randomArr(&o, &.{ 8, 4 * d }, .float32, 305, 0.05)),
        .scale = try o.contiguous(try randomArr(&o, &.{3}, .float32, 306, 1)),
        .base = try o.contiguous(try randomArr(&o, &.{8}, .float32, 307, 1)),
    };
    const w = try o.contiguous(try randomArr(&o, &.{d}, .bfloat16, 308, 0.3));
    const eps = try o.own(try identityEps(1e-5, 1e-6, 2.0));
    try testing.expect(expandNormApplies(es, h, pin, y_raw, wn, hw, w));

    const y_norm = try o.own(try hy4_norm.rows(es, y_raw, null, wn, 1e-5, .float32));
    const want = try mixExpandNorm(es, h, y_norm, pin, hw, eps, w);
    const wm = try o.own(want.m.?);
    const wp = try o.own(want.post);
    const wh = try o.own(want.h);
    try api.evalAll(&.{ wm, wp, wh });

    const before = api.engine.stats().dispatches;
    const got = try expandNormMixNorm(es, h, pin, y_raw, wn, 1e-5, hw, eps, w);
    const gm = try o.own(got.m.?);
    const gp = try o.own(got.post);
    const gh = try o.own(got.h);
    try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
    try api.evalAll(&.{ gm, gp, gh });
    try testing.expectEqualSlices(u8, try f32Bytes(wm), try f32Bytes(gm));
    try testing.expectEqualSlices(u8, try f32Bytes(wp), try f32Bytes(gp));
    try testing.expectEqualSlices(u8, try f32Bytes(wh), try f32Bytes(gh));
}

test "hy4 hc: encodeGrants and decodeGrants round-trip bit-exact and reject corrupt payloads without mutating maps" {
    const t = std.testing;
    const saved = try encodeGrants(t.allocator, 4, 2048);
    defer t.allocator.free(saved);
    defer {
        forgetGrants();
        _ = decodeGrants(saved) catch {};
    }

    forgetGrants();
    const p1: Pipe = .{ .form = .plain, .wide = true, .hc = 4, .d = 2048, .tg = 512, .eps = 0, .osplit = 0, .dts = @splat(0xff) };
    const p2: Pipe = .{ .form = .back_inner, .wide = false, .hc = 4, .d = 2048, .tg = 256, .eps = 123, .osplit = 64, .dts = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 } };
    const p_other: Pipe = .{ .form = .expand, .wide = true, .hc = 4, .d = 4096, .tg = 512, .eps = 0, .osplit = 0, .dts = @splat(0xff) };
    try grants.put(gpa, p1, true);
    try grants.put(gpa, p_other, false);
    try narrow_tgs.put(gpa, p2, 256);

    const enc = try encodeGrants(t.allocator, 4, 2048);
    defer t.allocator.free(enc);

    forgetGrants();
    try t.expect(try decodeGrants(enc));
    try t.expectEqual(@as(?bool, true), grants.get(p1));
    try t.expectEqual(@as(?bool, null), grants.get(p_other));
    try t.expectEqual(@as(?c_int, 256), narrow_tgs.get(p2));

    // Truncated / bad enum / bad tg payloads return false without mutating tables.
    forgetGrants();
    try t.expect(!(try decodeGrants(enc[0 .. enc.len - 1])));
    try t.expectEqual(@as(usize, 0), grants.count());
    try t.expectEqual(@as(usize, 0), narrow_tgs.count());

    const bad = try t.allocator.dupe(u8, enc);
    defer t.allocator.free(bad);
    bad[4] = 0xfe; // invalid Form tag
    try t.expect(!(try decodeGrants(bad)));
    try t.expectEqual(@as(usize, 0), grants.count());

    // Wrong (hc, d), non-wide pipe in grants, wide pipe in narrow_tgs, or non-power-of-2 tg all rejected cleanly.
    try t.expect(!(try decodeGrantsFor(enc, 4, 4096)));
    try t.expectEqual(@as(usize, 0), grants.count());
    try t.expectEqual(@as(usize, 0), narrow_tgs.count());

    @memcpy(bad, enc);
    bad[5] = 0; // wide=false inside grants section
    try t.expect(!(try decodeGrants(bad)));
    try t.expectEqual(@as(usize, 0), grants.count());

    @memcpy(bad, enc);
    const n_off = 4 + (pipe_encoded_len + 1) + 4;
    bad[n_off + 1] = 1; // wide=true inside narrow_tgs section
    try t.expect(!(try decodeGrants(bad)));
    try t.expectEqual(@as(usize, 0), grants.count());

    @memcpy(bad, enc);
    std.mem.writeInt(i32, bad[n_off + pipe_encoded_len ..][0..4], 96, .little); // non-power-of-2 tg
    try t.expect(!(try decodeGrants(bad)));
    try t.expectEqual(@as(usize, 0), grants.count());
}

test "hy4 hc: V3-25 decodeGrants rejects narrow_tg exceeding pipe.tg and non-positive hc or d" {
    const t = std.testing;
    const saved = try encodeGrants(t.allocator, 4, 2048);
    defer t.allocator.free(saved);
    defer {
        forgetGrants();
        _ = decodeGrants(saved) catch {};
    }

    forgetGrants();
    const p_narrow: Pipe = .{ .form = .plain, .wide = false, .hc = 4, .d = 2048, .tg = 64, .eps = 0, .osplit = 0, .dts = @splat(0xff) };
    try narrow_tgs.put(gpa, p_narrow, 64);
    const enc = try encodeGrants(t.allocator, 4, 2048);
    defer t.allocator.free(enc);

    const bad = try t.allocator.dupe(u8, enc);
    defer t.allocator.free(bad);
    const n_off = 4 + 4; // ng == 0

    // narrow_tg (256) > pipe.tg (64) must be rejected without mutating maps.
    forgetGrants();
    std.mem.writeInt(i32, bad[n_off + pipe_encoded_len ..][0..4], 256, .little);
    try t.expect(!(try decodeGrants(bad)));
    try t.expect(!(try decodeGrantsFor(bad, 4, 2048)));
    try t.expectEqual(@as(usize, 0), narrow_tgs.count());

    // Non-positive hc (0 and -1) rejected.
    for ([_]i32{ 0, -1 }) |bad_hc| {
        @memcpy(bad, enc);
        std.mem.writeInt(i32, bad[n_off + 2 ..][0..4], bad_hc, .little);
        try t.expect(!(try decodeGrants(bad)));
        try t.expect(!(try decodeGrantsFor(bad, bad_hc, 2048)));
        try t.expectEqual(@as(usize, 0), narrow_tgs.count());
    }

    // Non-positive d (0 and -1) rejected.
    for ([_]i32{ 0, -1 }) |bad_d| {
        @memcpy(bad, enc);
        std.mem.writeInt(i32, bad[n_off + 6 ..][0..4], bad_d, .little);
        try t.expect(!(try decodeGrants(bad)));
        try t.expect(!(try decodeGrantsFor(bad, 4, bad_d)));
        try t.expectEqual(@as(usize, 0), narrow_tgs.count());
    }
}

test "hy4 vision: V3-27 towerForward validates grid overflow and merge==0 before @intCast" {
    const hy4_vision = @import("hy4_vision.zig");
    const hy4_config = @import("hy4_config.zig");
    const c = try hy4_config.parseText(hy4_config.release_config);
    var tower: hy4_vision.Tower = .{
        .gpa = std.testing.allocator,
        .v = c.vision.?,
        .edge = 0,
        .patch = api.none,
        .patch_b = api.none,
        .pos = api.none,
        .blocks = &.{},
        .merge_norm = api.none,
        .merge = api.none,
        .merge_b = api.none,
        .out = api.none,
        .out_b = api.none,
        .newline = api.none,
    };
    var o: Ops = .{ .s = .{ .ctx = null } };
    try expectError(error.Hy4VisionGrid, hy4_vision.towerForward(&tower, &o, api.none, 65536, 65536, null));
    try expectError(error.Hy4VisionGrid, hy4_vision.towerForward(&tower, &o, api.none, 50000, 50000, null));
    try expectError(error.Hy4VisionGrid, hy4_vision.towerForward(&tower, &o, api.none, 0, 2, null));
    try expectError(error.Hy4VisionGrid, hy4_vision.towerForward(&tower, &o, api.none, 3, 2, null));
    tower.v.merge = 0;
    try expectError(error.Hy4VisionGrid, hy4_vision.towerForward(&tower, &o, api.none, 2, 2, null));
}
