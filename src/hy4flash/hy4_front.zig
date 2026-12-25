//! The `kv_a` rows' tail in one launch, a threadgroup a row: the latent `c` rms-normed (`hy4_norm`'s arithmetic),
//! then `k_pe` rotated (`hy4_rope.tail`'s arithmetic). `into_kv8_source` fuses RMSNorm, `sym_i8_gs16` packing
//! (2 planes: `c_dst` uint8 codes, `s_dst` float16 scales, zero bias — exact match to `dsv41_pack_sym_i8.metal`),
//! and RoPE into one launch writing directly into the ring or linear store.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const Rotary = @import("hy4_forward_types.zig").Rotary;
const kcfg = @import("hy4_row.zig");
const hy4_latent = @import("hy4_latent.zig");

const msl = @import("msl.zig").front;
pub const source = msl.source;
pub const into_source = msl.into_source;
pub const into_kv8_source = msl.into_kv8_source;

var kernel: ?api.Kernel = null;
var into_kernel: ?api.Kernel = null;
var into_kv8_kernel: ?api.Kernel = null;

fn getKernel() !api.Kernel {
    if (kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_front", &.{ "ckv", "w", "pos", "thw" }, &.{ "c_out", "k_out" }, source, "", true, false);
    kernel = k;
    return k;
}

fn getIntoKernel() !api.Kernel {
    if (into_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_front_into", &.{ "ckv", "w", "meta", "thw" }, &.{ "c_dst", "k_dst" }, into_source, "", true, false);
    into_kernel = k;
    return k;
}

fn getIntoKv8Kernel() !api.Kernel {
    if (into_kv8_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_front_into_kv8", &.{ "ckv", "w", "meta", "thw" }, &.{ "c_dst", "s_dst", "k_dst" }, into_kv8_source, "", true, false);
    into_kv8_kernel = k;
    return k;
}

fn normGroup(lat: c_int) c_int {
    return 32 * @divFloor(@divFloor(lat + 3, 4) + 31, 32);
}

pub fn applies(s: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int) bool {
    const cs = api.getShape(ckv);
    const cd = api.dtype(ckv);
    const wd = api.dtype(w);
    if (cs.len != 2 or api.getShape(w).len != 1) return false;
    return api.streamIsGpu(s) and cs[1] == latent + rope and latent > 0 and latent <= 4096 and
        api.getShape(w)[0] == latent and @rem(rope, 2) == 0 and rope > 0 and @divExact(rope, 2) <= normGroup(latent) and
        (cd == .float32 or cd == .bfloat16) and (wd == .float32 or wd == .bfloat16);
}

const Key = struct { t: c_int, lat: c_int, half: c_int, in_dt: api.Dtype, c_dt: api.Dtype, w_dt: api.Dtype, theta_bits: c_int, eps: c_int, per_row: bool = false };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const tg = normGroup(k.lat);
    try cfg.addOutput(&.{ k.t, k.lat }, k.c_dt);
    try cfg.addOutput(&.{ k.t, 2 * k.half }, .bfloat16);
    cfg.grid = .{ k.t * tg, 1, 1 };
    cfg.group = .{ tg, 1, 1 };
    const theta: f32 = @bitCast(k.theta_bits);
    inline for (.{ "LAT", "CKW", "HALF", "BASE", "EPS", "SCALE" }, .{ k.lat, k.lat + 2 * k.half, k.half, kcfg.bits(std.math.log2(theta)), k.eps, kcfg.bits(1.0) }) |n, v|
        try cfg.addTemplate(n, .{ .int = v });
    try cfg.addTemplate("T", .{ .dtype = k.in_dt });
    try cfg.addTemplate("OT", .{ .dtype = k.c_dt });
    try cfg.addTemplate("PER_ROW", .{ .boolean = k.per_row });
    return cfg;
}

pub const Front = struct { c: Arr, k_pe: Arr };

pub fn run(s: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, theta: f32, eps: f32, pos0: c_int, c_dt: api.Dtype, rotary: Rotary) !Front {
    const pv = [_]i32{ pos0, rotary.total(), rotary.delta };
    return runWith(s, ckv, w, latent, rope, theta, eps, &pv, c_dt, false, rotary.table);
}

pub fn runPerRow(s: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, theta: f32, eps: f32, positions: []const c_int, c_dt: api.Dtype) !Front {
    return runWith(s, ckv, w, latent, rope, theta, eps, positions, c_dt, true, null);
}

fn runWith(_: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, theta: f32, eps: f32, positions: []const c_int, c_dt: api.Dtype, per_row: bool, table: ?Arr) !Front {
    const t = api.getShape(ckv)[0];
    if (per_row and positions.len != @as(usize, @intCast(t))) return error.Hy4RowsPositionsLen;
    const cfg = try cfgs.get(.{ .t = t, .lat = latent, .half = @divExact(rope, 2), .in_dt = api.dtype(ckv), .c_dt = c_dt, .w_dt = api.dtype(w), .theta_bits = kcfg.bits(theta), .eps = kcfg.bits(eps), .per_row = per_row }, build);
    const pos = try api.newData(positions.ptr, &.{@intCast(positions.len)}, .int32);
    defer api.free(pos);
    const out = try api.launch2(try getKernel(), &.{ ckv, w, pos, table orelse pos }, cfg);
    return .{ .c = out[0], .k_pe = out[1] };
}

/// Destination buffers for `runInto`: ring (`ring_len > 0`) or linear store (`ring_len == 0`) starting at `start_row`.
/// When `s_dst` is non-null, writes `sym_i8_gs16` quantized `c` directly into `(c_dst: uint8, s_dst: float16)` (no bias plane).
pub const Into = @import("hy4_forward_types.zig").FrontInto;

const IntoKey = struct { t: c_int, lat: c_int, half: c_int, in_dt: api.Dtype, w_dt: api.Dtype, theta_bits: c_int, eps: c_int, kv8: bool = false };
var into_cfgs: kcfg.Cache(IntoKey) = .{};

fn buildInto(k: IntoKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const tg = normGroup(k.lat);
    if (k.kv8) {
        try cfg.addOutput(&.{ 1, k.lat }, .uint8);
        try cfg.addOutput(&.{ 1, @divExact(k.lat, @as(c_int, @intCast(hy4_latent.group_size))) }, .float16);
    } else {
        try cfg.addOutput(&.{ 1, k.lat }, .bfloat16);
    }
    try cfg.addOutput(&.{ 1, 2 * k.half }, .bfloat16);
    cfg.grid = .{ k.t * tg, 1, 1 };
    cfg.group = .{ tg, 1, 1 };
    const theta: f32 = @bitCast(k.theta_bits);
    inline for (.{ "LAT", "CKW", "HALF", "BASE", "EPS", "SCALE" }, .{ k.lat, k.lat + 2 * k.half, k.half, kcfg.bits(std.math.log2(theta)), k.eps, kcfg.bits(1.0) }) |n, v|
        try cfg.addTemplate(n, .{ .int = v });
    try cfg.addTemplate("T", .{ .dtype = k.in_dt });
    return cfg;
}

pub fn intoApplies(s: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, into: Into) bool {
    if (!api.isStream(s) or !applies(s, ckv, w, latent, rope)) return false;
    if (into.start_row < 0 or into.ring_len < 0) return false;
    if (api.dtype(into.k_dst) != .bfloat16) return false;
    const cs = api.getShape(into.c_dst);
    const ks = api.getShape(into.k_dst);
    if (cs.len != 2 or ks.len != 2 or ks[1] != rope or cs[0] != ks[0]) return false;
    if (into.isKv8()) {
        const gs: c_int = @intCast(hy4_latent.group_size);
        if (@rem(latent, gs) != 0) return false;
        if (api.dtype(into.c_dst) != .uint8 or cs[1] != latent) return false;
        const sc = into.s_dst.?;
        if (api.dtype(sc) != .float16) return false;
        const ss = api.getShape(sc);
        return ss.len == 2 and ss[0] == cs[0] and ss[1] == @divExact(latent, gs);
    }
    return api.dtype(into.c_dst) == .bfloat16 and cs[1] == latent;
}

pub fn runInto(_: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, theta: f32, eps: f32, pos0: c_int, into: Into, rotary: Rotary) !void {
    const t = api.getShape(ckv)[0];
    const kv8 = into.isKv8();
    const cfg = try into_cfgs.get(.{ .t = t, .lat = latent, .half = @divExact(rope, 2), .in_dt = api.dtype(ckv), .w_dt = api.dtype(w), .theta_bits = kcfg.bits(theta), .eps = kcfg.bits(eps), .kv8 = kv8 }, buildInto);
    const mv = [_]i32{ pos0, into.start_row, into.ring_len, rotary.total(), rotary.delta };
    const meta = try api.newData(&mv, &.{mv.len}, .int32);
    defer api.free(meta);
    const ins = [_]Arr{ ckv, w, meta, rotary.table orelse meta };
    if (kv8) {
        const dsts = [_]Arr{ into.c_dst, into.s_dst.?, into.k_dst };
        try api.launchInPlace(try getIntoKv8Kernel(), &ins, cfg, &dsts);
    } else {
        const dsts = [_]Arr{ into.c_dst, into.k_dst };
        try api.launchInPlace(try getIntoKernel(), &ins, cfg, &dsts);
    }
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;
const tensor_pages = @import("../tensor_pages.zig");

test "hy4 front into sym_i8_gs16: matches run + hy4_latent.packSymI8 byte for byte" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();

    const rows: c_int = 4;
    const lat: c_int = 512;
    const rope: c_int = 64;
    const groups: c_int = @divExact(lat, 16);
    var rng = std.Random.DefaultPrng.init(1337);
    const ckv_h = try testing.allocator.alloc(f32, @intCast(rows * (lat + rope)));
    defer testing.allocator.free(ckv_h);
    for (ckv_h) |*v| v.* = @floatCast(rng.random().floatNorm(f64));
    const w_h = try testing.allocator.alloc(f32, @intCast(lat));
    defer testing.allocator.free(w_h);
    for (w_h) |*v| v.* = @floatCast(0.5 + rng.random().float(f64));

    const ckv = try o.own(try api.newData(ckv_h.ptr, &.{ rows, lat + rope }, .float32));
    const w = try o.own(try api.newData(w_h.ptr, &.{lat}, .float32));
    const ref = try run(es, ckv, w, lat, rope, 1e4, 1e-5, 10, .bfloat16, .{});
    defer api.free(ref.c);
    defer api.free(ref.k_pe);
    var ref_q = try hy4_latent.packSymI8(es, ref.c, 16);
    defer ref_q.deinit();
    try api.eval(ref_q.codes);
    try api.eval(ref_q.scales);
    try api.eval(ref.k_pe);

    const c_dst = (try tensor_pages.ringBuffer(&.{ rows, lat }, .uint8, es)).array;
    defer api.free(c_dst);
    const s_dst = (try tensor_pages.ringBuffer(&.{ rows, groups }, .float16, es)).array;
    defer api.free(s_dst);
    const k_dst = (try tensor_pages.ringBuffer(&.{ rows, rope }, .bfloat16, es)).array;
    defer api.free(k_dst);
    const into: Into = .{ .c_dst = c_dst, .s_dst = s_dst, .k_dst = k_dst, .start_row = 0, .ring_len = rows };
    try testing.expect(intoApplies(es, ckv, w, lat, rope, into));
    try runInto(es, ckv, w, lat, rope, 1e4, 1e-5, 10, into, .{});
    try api.eval(c_dst);
    try api.eval(s_dst);
    try api.eval(k_dst);
    try testing.expectEqualSlices(u8, try api.data(u8, ref_q.codes), try api.data(u8, c_dst));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f16, ref_q.scales)), std.mem.sliceAsBytes(try api.data(f16, s_dst)));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(u16, ref.k_pe)), std.mem.sliceAsBytes(try api.data(u16, k_dst)));
}

test "hy4 front M-RoPE: run, runInto BF16, and runInto sym_i8_gs16 match hy4_rope.mapped across image and post-table rows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();

    const hy4_rope = @import("hy4_rope.zig");
    const rows: c_int = 4;
    const lat: c_int = 512;
    const rope: c_int = 64;
    const groups: c_int = @divExact(lat, 16);
    var rng = std.Random.DefaultPrng.init(4242);
    const ckv_h = try testing.allocator.alloc(f32, @intCast(rows * (lat + rope)));
    defer testing.allocator.free(ckv_h);
    for (ckv_h) |*v| v.* = @floatCast(rng.random().floatNorm(f64));
    const w_h = try testing.allocator.alloc(f32, @intCast(lat));
    defer testing.allocator.free(w_h);
    for (w_h) |*v| v.* = @floatCast(0.5 + rng.random().float(f64));

    const coords = [3][8]i32{
        .{ 0, 1, 1, 1, 1, 1, 1, 4 },
        .{ 0, 1, 1, 1, 2, 2, 2, 4 },
        .{ 0, 1, 2, 3, 1, 2, 3, 4 },
    };
    const rotary: Rotary = .{ .table = try o.own(try api.newData(&coords, &.{ 3, 8 }, .int32)), .delta = -3 };
    const pos0: c_int = 6; // spans prompt indices 6, 7 and post-table decode indices 8, 9 (shifted by -3)

    const ckv = try o.own(try api.newData(ckv_h.ptr, &.{ rows, lat + rope }, .float32));
    const w = try o.own(try api.newData(w_h.ptr, &.{lat}, .float32));
    const k_in = try o.reshape(try o.slice(ckv, 1, lat, lat + rope), &.{ 1, rows, rope });
    const want_pe = try o.reshape(try o.own(try hy4_rope.mapped(es, k_in, rope, 1e4, pos0, 1, .bfloat16, false, rotary)), &.{ rows, rope });
    try api.eval(want_pe);
    const want_pe_bytes = std.mem.sliceAsBytes(try api.data(u16, want_pe));

    const got_run = try run(es, ckv, w, lat, rope, 1e4, 1e-5, pos0, .bfloat16, rotary);
    defer api.free(got_run.c);
    defer api.free(got_run.k_pe);
    try api.eval(got_run.c);
    try api.eval(got_run.k_pe);
    try testing.expectEqualSlices(u8, want_pe_bytes, std.mem.sliceAsBytes(try api.data(u16, got_run.k_pe)));

    const c_bf = (try tensor_pages.ringBuffer(&.{ rows, lat }, .bfloat16, es)).array;
    defer api.free(c_bf);
    const k_bf = (try tensor_pages.ringBuffer(&.{ rows, rope }, .bfloat16, es)).array;
    defer api.free(k_bf);
    try runInto(es, ckv, w, lat, rope, 1e4, 1e-5, pos0, .{ .c_dst = c_bf, .k_dst = k_bf, .start_row = 0, .ring_len = 0 }, rotary);
    try api.eval(c_bf);
    try api.eval(k_bf);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(u16, got_run.c)), std.mem.sliceAsBytes(try api.data(u16, c_bf)));
    try testing.expectEqualSlices(u8, want_pe_bytes, std.mem.sliceAsBytes(try api.data(u16, k_bf)));

    const c_u8 = (try tensor_pages.ringBuffer(&.{ rows, lat }, .uint8, es)).array;
    defer api.free(c_u8);
    const s_f16 = (try tensor_pages.ringBuffer(&.{ rows, groups }, .float16, es)).array;
    defer api.free(s_f16);
    const k_kv8 = (try tensor_pages.ringBuffer(&.{ rows, rope }, .bfloat16, es)).array;
    defer api.free(k_kv8);
    try runInto(es, ckv, w, lat, rope, 1e4, 1e-5, pos0, .{ .c_dst = c_u8, .s_dst = s_f16, .k_dst = k_kv8, .start_row = 0, .ring_len = rows }, rotary);
    try api.eval(k_kv8);
    // `start_row = 0, ring_len = rows`: dst_row == (0 + gid) % rows == gid.
    try testing.expectEqualSlices(u8, want_pe_bytes, std.mem.sliceAsBytes(try api.data(u16, k_kv8)));
}
