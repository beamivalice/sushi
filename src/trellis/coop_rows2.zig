//! Exact shared-expert reuse of cooperative F16 dot for verify rows.
//! Routing IDs must be valid for the supplied expert bank, as in the baseline API.
const std = @import("std");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const sources = @import("sushi_trellis_sources");
const exl3 = sources.format;
const base = @import("expert_trellis_kernels.zig");
const support = base.Group2Support;
const Arr = mlx.mlx_array;
pub const Reduction = enum { parallel, serial };
pub const Layout = enum { natural, lane };

pub const SOURCE = sources.coop_rows2.SOURCE;
pub const PAIR_SOURCE = sources.coop_rows2.PAIR_SOURCE;
pub const LANE_TILED_SOURCE = sources.coop_rows2.LANE_TILED_SOURCE;
pub const LANE_TILED_PAIR_SOURCE = sources.coop_rows2.LANE_TILED_PAIR_SOURCE;
pub const LANE_THREE_SOURCE = sources.coop_rows2.LANE_THREE_SOURCE;
pub const LANE_THREE_PAIR_SOURCE = sources.coop_rows2.LANE_THREE_PAIR_SOURCE;
var three_lane_kernels: support.Slots = support.empty;
var three_pair_lane_kernels: support.Slots = support.empty;
var tiled_lane_kernels: support.Slots = support.empty;
var tiled_pair_lane_kernels: support.Slots = support.empty;
var single_kernels: support.Slots = support.empty;
var pair_kernels: support.Slots = support.empty;
const Key = struct { input: c_int, output: c_int, slots: c_int, rate: c_int, paired: bool, reduction: Reduction, tiles: c_int = 1 };
const Entry = struct { key: Key, config: mlx.mlx_fast_metal_kernel_config };
var cache: [64]?Entry = @splat(null);

fn config(key: Key) !struct { value: mlx.mlx_fast_metal_kernel_config, cached: bool } {
    for (cache) |entry| if (entry) |e| if (std.meta.eql(e.key, key)) return .{ .value = e.config, .cached = true };
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const sh = [_]c_int{ key.slots, key.output };
    for (0..if (key.paired) @as(usize, 2) else 1) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(key.output, 16 * key.tiles) * 128, key.slots, if (key.paired) 2 else 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
    inline for (.{ "IDIM", "ODIM", "NSLOTS", "NHW", "SERIAL_REDUCTION" }, .{ key.input, key.output, key.slots, key.rate, @as(c_int, @intFromBool(key.reduction == .serial)) }) |name, v| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, v));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TILES", key.tiles));
    for (&cache) |*entry| if (entry.* == null) {
        entry.* = .{ .key = key, .config = c };
        return .{ .value = c, .cached = true };
    };
    return .{ .value = c, .cached = false };
}
/// The packed rates the cooperative reader serves: every rate the format admits.
pub fn servesRate(n: c_int) bool {
    return n >= 0 and exl3.kFromPackedDim(@intCast(n)) != null;
}
fn eligible(x: Arr, bank: Arr, ids: Arr) bool {
    if (x.ctx == null or bank.ctx == null or ids.ctx == null) return false;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(bank);
    const is = mlx.getShape(ids);
    return xs.len == 2 and ws.len == 4 and is.len == 1 and xs[0] == is[0] and xs[0] >= 2 and xs[0] <= 128 and
        xs[1] > 0 and @mod(xs[1], 128) == 0 and ws[0] > 0 and ws[1] == @divExact(xs[1], 16) and ws[2] > 0 and ws[2] <= @divTrunc(std.math.maxInt(c_int), 128) and @mod(ws[2], 8) == 0 and
        servesRate(ws[3]) and mlx.mlx_array_dtype(x) == .float16 and mlx.mlx_array_dtype(bank) == .uint16 and
        (mlx.mlx_array_dtype(ids) == .uint32 or mlx.mlx_array_dtype(ids) == .int32);
}
pub fn project(s: mlx.mlx_stream, x: Arr, bank: Arr, ids: Arr, reduction: Reduction) !?Arr {
    return projectLayout(s, x, bank, ids, reduction, .natural);
}
pub fn projectLayout(s: mlx.mlx_stream, x: Arr, bank: Arr, ids: Arr, reduction: Reduction, layout: Layout) !?Arr {
    if (!mlx.streamIsGpu(s) or !eligible(x, bank, ids)) return null;
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(bank);
    const cfg = try config(.{ .input = xs[1], .output = ws[2] * 16, .slots = xs[0], .rate = ws[3], .paired = false, .reduction = reduction, .tiles = if (layout == .lane) 2 else 1 });
    defer if (!cfg.cached) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg.value);
    };
    const dec = base.activeDecode().effectiveForRate(try base.packedRate(ws[3]));
    const kernel = if (layout == .lane and xs[0] == 24) try support.makeKernel(&three_lane_kernels, dec, "sushi_trellis_group3_tile2_lane", &.{ "x", "trellis", "slots" }, &.{"y"}, LANE_THREE_SOURCE) else if (layout == .lane) try support.makeKernel(&tiled_lane_kernels, dec, "sushi_trellis_group2_tile2_lane", &.{ "x", "trellis", "slots" }, &.{"y"}, LANE_TILED_SOURCE) else try support.makeKernel(&single_kernels, dec, "sushi_trellis_group2", &.{ "x", "trellis", "slots" }, &.{"y"}, SOURCE);
    const iv = mlx.mlx_vector_array_new_data(&.{ x, bank, ids }, 3);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg.value, s));
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, ov, 0));
    return y;
}
pub fn pair(s: mlx.mlx_stream, xg: Arr, xu: Arr, tg: Arr, tu: Arr, ids: Arr, reduction: Reduction) !?[2]Arr {
    return pairLayout(s, xg, xu, tg, tu, ids, reduction, .natural);
}
pub fn pairLayout(s: mlx.mlx_stream, xg: Arr, xu: Arr, tg: Arr, tu: Arr, ids: Arr, reduction: Reduction, layout: Layout) !?[2]Arr {
    if (!mlx.streamIsGpu(s) or !eligible(xg, tg, ids) or !eligible(xu, tu, ids) or !std.mem.eql(c_int, mlx.getShape(tg), mlx.getShape(tu)) or !std.mem.eql(c_int, mlx.getShape(xg), mlx.getShape(xu))) return null;
    const xs = mlx.getShape(xg);
    const ws = mlx.getShape(tg);
    const cfg = try config(.{ .input = xs[1], .output = ws[2] * 16, .slots = xs[0], .rate = ws[3], .paired = true, .reduction = reduction, .tiles = if (layout == .lane) 2 else 1 });
    defer if (!cfg.cached) {
        _ = mlx.mlx_fast_metal_kernel_config_free(cfg.value);
    };
    const dec = base.activeDecode().effectiveForRate(try base.packedRate(ws[3]));
    const kernel = if (layout == .lane and xs[0] == 24) try support.makeKernel(&three_pair_lane_kernels, dec, "sushi_trellis_pair_group3_tile2_lane", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, LANE_THREE_PAIR_SOURCE) else if (layout == .lane) try support.makeKernel(&tiled_pair_lane_kernels, dec, "sushi_trellis_pair_group2_tile2_lane", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, LANE_TILED_PAIR_SOURCE) else try support.makeKernel(&pair_kernels, dec, "sushi_trellis_pair_group2", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, PAIR_SOURCE);
    const iv = mlx.mlx_vector_array_new_data(&.{ xg, xu, tg, tu, ids }, 5);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg.value, s));
    var output = [2]Arr{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (output) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&output, 0..) |*a, i| try mlx.check(mlx.mlx_vector_array_get(a, ov, i));
    return output;
}

const types = @import("types.zig");
pub const Down = enum { baseline, grouped };
var fused_middle_down_calls: usize = 0;
/// Full routed chain; unsupported inputs return null so the caller falls back to moeClamped.
pub fn moe(s: mlx.mlx_stream, x: Arr, bank: types.Bank, indices: Arr, scores: Arr, dec: exl3.Decode, reduction: Reduction, down: Down) !?Arr {
    return moeLayout(s, x, bank, indices, scores, dec, reduction, down, .natural);
}
pub fn moeLayout(s: mlx.mlx_stream, x: Arr, bank: types.Bank, indices: Arr, scores: Arr, dec: exl3.Decode, reduction: Reduction, down: Down, layout: Layout) !?Arr {
    return moeLayoutShared(s, x, bank, indices, scores, dec, reduction, down, layout, null);
}
/// `moeLayout` plus `shared` (x's shape, BF16) added to the stored routed rows in the reduce,
/// bit for bit the separate BF16 add.
pub fn moeLayoutShared(s: mlx.mlx_stream, x: Arr, bank: types.Bank, indices: Arr, scores: Arr, dec: exl3.Decode, reduction: Reduction, down: Down, layout: Layout, shared: ?Arr) !?Arr {
    if (!mlx.streamIsGpu(s)) return null;
    if (shared) |value| if (mlx.mlx_array_dtype(value) != .bfloat16 or !std.mem.eql(c_int, mlx.getShape(value), mlx.getShape(x))) return null;
    for ([_]Arr{ x, indices, scores, bank.gate.trellis, bank.gate.suh, bank.gate.svh, bank.up.trellis, bank.up.suh, bank.up.svh, bank.down.trellis, bank.down.suh, bank.down.svh }) |value| if (value.ctx == null) return null;
    const shape = mlx.getShape(x);
    const ids_shape = mlx.getShape(indices);
    const gs = mlx.getShape(bank.gate.trellis);
    if (shape.len != 3 or ids_shape.len != 3 or gs.len != 4 or shape[0] != 1 or shape[1] < 2 or shape[1] > 16 or ids_shape[0] != 1 or ids_shape[1] != shape[1] or ids_shape[2] != 8 or mlx.mlx_array_dtype(x) != .bfloat16) return null;
    const r = shape[1];
    const h = shape[2];
    const top: c_int = 8;
    const nslots = r * top;
    const inter = std.math.mul(c_int, gs[2], 16) catch return null;
    if (h <= 0 or @mod(h, 128) != 0 or inter <= 0 or !std.mem.eql(c_int, ids_shape, mlx.getShape(scores))) return null;
    const idtype = mlx.mlx_array_dtype(indices);
    const scoretype = mlx.mlx_array_dtype(scores);
    if ((idtype != .uint32 and idtype != .int32) or (scoretype != .float32 and scoretype != .float16 and scoretype != .bfloat16)) return null;
    types.validateClampedProjection(bank.gate, gs[0], h, inter) catch return null;
    types.validateClampedProjection(bank.up, gs[0], h, inter) catch return null;
    types.validateClampedProjection(bank.down, gs[0], inter, h) catch return null;
    base.setDecodeParams(dec);
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    var ids = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_reshape(&flat, x, &.{ r, h }, 2, s));
    try mlx.check(mlx.mlx_reshape(&ids, indices, &.{nslots}, 1, s));
    try mlx.check(mlx.mlx_reshape(&sc, scores, &.{nslots}, 1, s));
    const prep = if (layout == .lane) try base.lanePairPrepare(s, flat, bank.gate.suh, bank.up.suh, ids, null, h, nslots, top) else try support.prepare(s, flat, bank.gate.suh, bank.up.suh, ids, null, h, nslots, top);
    defer _ = mlx.mlx_array_free(prep[0]);
    defer _ = mlx.mlx_array_free(prep[1]);
    const gu = (try pairLayout(s, prep[0], prep[1], bank.gate.trellis, bank.up.trellis, ids, reduction, layout)) orelse return null;
    defer for (gu) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const d = blk: {
        if (layout == .lane) {
            const middle = try support.lane_middle(s, gu[0], gu[1], bank.gate.svh, bank.up.svh, bank.down.suh, ids, inter, nslots, 10);
            defer _ = mlx.mlx_array_free(middle);
            break :blk if (down == .grouped) (try projectLayout(s, middle, bank.down.trellis, ids, reduction, .lane)) orelse return null else try support.lane_down(s, middle, bank.down.trellis, ids);
        }
        if (down == .baseline and h == 4096 and inter == 2048 and gs[3] == 36 and dec.codebook.servesLaneFastPaths() and dec.window == .w12)
            if (try support.fused_middle_down(s, gu[0], gu[1], bank.down.trellis, bank.gate.svh, bank.up.svh, bank.down.suh, ids, 10, 8)) |v| {
                fused_middle_down_calls += 1;
                break :blk v;
            };
        const middle = try support.middle(s, gu[0], gu[1], bank.gate.svh, bank.up.svh, bank.down.suh, ids, inter, nslots, 10);
        defer _ = mlx.mlx_array_free(middle);
        break :blk if (down == .grouped) (try project(s, middle, bank.down.trellis, ids, reduction)) orelse return null else try base.indexedGemvCoopF16(s, middle, bank.down.trellis, ids);
    };
    defer _ = mlx.mlx_array_free(d);
    const out = if (shared) |value| blk: {
        var rows = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rows);
        try mlx.check(mlx.mlx_reshape(&rows, value, &.{ r, h }, 2, s));
        break :blk try base.downFinishReduceShared(s, d, bank.down.svh, ids, sc, h, r, top, .bfloat16, rows);
    } else try base.downFinishReduce(s, d, bank.down.svh, ids, sc, h, r, top, .bfloat16);
    defer _ = mlx.mlx_array_free(out);
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_reshape(&result, out, shape.ptr, shape.len, s));
    return result;
}

const Owned = struct {
    values: std.ArrayList(Arr) = .empty,
    fn deinit(self: *Owned) void {
        for (self.values.items) |a| {
            _ = mlx.mlx_array_free(a);
        }
        self.values.deinit(std.testing.allocator);
    }
    fn own(self: *Owned, a: Arr) !Arr {
        self.values.append(std.testing.allocator, a) catch |e| {
            _ = mlx.mlx_array_free(a);
            return e;
        };
        return a;
    }
    fn weights(self: *Owned, e: c_int, k: c_int, n: c_int, rate: c_int, seed: u64) !Arr {
        const len: usize = @intCast(e * @divExact(k, 16) * @divExact(n, 16) * rate);
        const data = try std.testing.allocator.alloc(u16, len);
        defer std.testing.allocator.free(data);
        var rng = std.Random.DefaultPrng.init(seed);
        rng.random().bytes(std.mem.sliceAsBytes(data));
        return self.own(mlx.mlx_array_new_data(data.ptr, &.{ e, @divExact(k, 16), @divExact(n, 16), rate }, 4, .uint16));
    }
    fn floats(self: *Owned, shape: []const c_int, dtype: mlx.mlx_dtype, seed: u64, scale: f32, s: mlx.mlx_stream) !Arr {
        var count: usize = 1;
        for (shape) |v| count *= @intCast(v);
        const data = try std.testing.allocator.alloc(f32, count);
        defer std.testing.allocator.free(data);
        var rng = std.Random.DefaultPrng.init(seed);
        for (data) |*v| v.* = (rng.random().float(f32) - 0.5) * scale;
        const input = try host_side.made(mlx.mlx_array_new_data(data.ptr, shape.ptr, @intCast(shape.len), .float32));
        defer _ = mlx.mlx_array_free(input);
        var out = mlx.mlx_array_new();
        mlx.check(mlx.mlx_astype(&out, input, dtype, s)) catch |err| {
            _ = mlx.mlx_array_free(out);
            return err;
        };
        return self.own(out);
    }
};
fn exact(a: Arr, b: Arr) !void {
    try std.testing.expectEqualSlices(c_int, mlx.getShape(a), mlx.getShape(b));
    try std.testing.expectEqual(mlx.mlx_array_dtype(a), mlx.mlx_array_dtype(b));
    try mlx.check(mlx.mlx_array_eval(a));
    try mlx.check(mlx.mlx_array_eval(b));
    const n = mlx.mlx_array_size(a);
    if (mlx.mlx_array_dtype(a) == .float16) try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(mlx.mlx_array_data_float16(a).?[0..n]), std.mem.sliceAsBytes(mlx.mlx_array_data_float16(b).?[0..n])) else try std.testing.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(a).?[0..n], mlx.mlx_array_data_bfloat16(b).?[0..n]);
}

test "GLM group2 routed-chain guards precede any preparation" {
    const s = mlx.gpuStream();
    var owned: Owned = .{};
    defer owned.deinit();
    const proj = types.Proj{ .trellis = try owned.weights(8, 128, 128, 36, 71), .suh = try owned.floats(&.{ 8, 128 }, .float16, 73, 0.1, s), .svh = try owned.floats(&.{ 8, 128 }, .float16, 77, 0.1, s) };
    const valid = types.Bank{ .gate = proj, .up = proj, .down = proj };
    const x = try owned.floats(&.{ 1, 2, 128 }, .bfloat16, 79, 2, s);
    var ids_data: [16]u32 = undefined;
    for (&ids_data, 0..) |*v, i| v.* = @intCast(i % 8);
    const ids = try owned.own(mlx.mlx_array_new_data(&ids_data, &.{ 1, 2, 8 }, 3, .uint32));
    const scores = try owned.floats(&.{ 1, 2, 8 }, .float32, 83, 1, s);
    var malformed = valid;
    malformed.gate.suh = try owned.floats(&.{ 8, 1 }, .float16, 81, 0.1, s);
    const dec = exl3.Decode{ .codebook = .mcg, .window = .w12 };
    try std.testing.expect((try moe(s, x, malformed, ids, scores, dec, .parallel, .grouped)) == null);
    const bad_scores = try owned.floats(&.{ 1, 2, 7 }, .float32, 91, 1, s);
    try std.testing.expect((try moe(s, x, valid, ids, bad_scores, dec, .parallel, .grouped)) == null);
    try std.testing.expect((try moe(s, x, valid, ids, ids, dec, .parallel, .grouped)) == null);
    try std.testing.expect((try moe(s, x, valid, scores, scores, dec, .parallel, .grouped)) == null);
    var huge = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(huge);
    const scalar = try owned.own(mlx.mlx_array_new_data(&[_]u16{0}, &.{1}, 1, .uint16));
    try mlx.check(mlx.mlx_broadcast_to(&huge, scalar, &.{ 8, 8, @divTrunc(std.math.maxInt(c_int), 16) + 1, 36 }, 4, s));
    malformed = valid;
    malformed.gate.trellis = huge;
    try std.testing.expect((try moe(s, x, malformed, ids, scores, dec, .parallel, .grouped)) == null);
}

fn laneInput(owned: *Owned, x: Arr, s: mlx.mlx_stream) !Arr {
    const width: usize = @intCast(mlx.getShape(x)[1]);
    const indices = try std.testing.allocator.alloc(u32, width);
    defer std.testing.allocator.free(indices);
    for (0..width / 16) |tile| for (0..4) |q| for ([_]usize{ 0, 1, 8, 9 }, 0..) |offset, j| {
        indices[tile * 16 + q * 4 + j] = @intCast(tile * 16 + q * 2 + offset);
    };
    const ids = try host_side.made(mlx.mlx_array_new_data(indices.ptr, &[_]c_int{@intCast(width)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(ids);
    var result = mlx.mlx_array_new();
    mlx.check(mlx.mlx_take_axis(&result, x, ids, 1, s)) catch |err| {
        _ = mlx.mlx_array_free(result);
        return err;
    };
    return owned.own(result);
}

// The verify slot counts (eight routes a row) by kernel and ballot: two rows, the three-row kernel, a second ballot
// word, eight rows.
const LANE_COUNTS = [_]c_int{ 16, 24, 40, 64 };
const SAMPLED_COUNTS = [_]c_int{ 16, 24 };

fn half4CompositionCase(production: bool, rate: c_int, counts: []const c_int) !void {
    const s = mlx.gpuStream();
    const k: c_int = if (production) 4096 else 128;
    const n: c_int = if (production) 2048 else 128;
    var owned: Owned = .{};
    defer owned.deinit();
    const g = try owned.weights(32, k, n, rate, 987);
    const u = try owned.weights(32, k, n, rate, 977);
    for (counts) |count| {
        const xg = try owned.floats(&.{ count, k }, .float16, 877, 0.3, s);
        const xu = try owned.floats(&.{ count, k }, .float16, 857, 0.5, s);
        const pg = try laneInput(&owned, xg, s);
        const pu = try laneInput(&owned, xu, s);
        var data: [128]u32 = undefined;
        for (data[0..@intCast(count)], 0..) |*id, i| id.* = @intCast(i % @as(usize, if (count == 24) 8 else 17));
        const ids = try owned.own(mlx.mlx_array_new_data(&data, &.{count}, 1, .uint32));
        const rg = try owned.own(try base.indexedGemvCoopF16(s, xg, g, ids));
        const ru = try owned.own(try base.indexedGemvCoopF16(s, xu, u, ids));
        const got = (try projectLayout(s, pg, g, ids, .serial, .lane)) orelse return error.TestExpectedGroup2;
        defer _ = mlx.mlx_array_free(got);
        try exact(rg, got);
        const pair_out = (try pairLayout(s, pg, pu, g, u, ids, .serial, .lane)) orelse return error.TestExpectedGroup2;
        defer for (pair_out) |v| {
            _ = mlx.mlx_array_free(v);
        };
        try exact(rg, pair_out[0]);
        try exact(ru, pair_out[1]);
    }
}

// The served rate at every slot count class; K1, a third-word read, K4 and the widest read at two counts.
test "GLM group2 half4 composition preserves the cooperative projection's bits" {
    try mlx.requireGpu();
    base.setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer base.setDecodeParams(.mul1);
    try half4CompositionCase(false, 36, &LANE_COUNTS);
    for ([_]c_int{ 16, 42, 64, 128 }) |n| try half4CompositionCase(false, n, &SAMPLED_COUNTS);
    try half4CompositionCase(true, 36, &.{64});
}

test "GLM group2 keeps the cooperative reader's bytes under PAIR1" {
    try mlx.requireGpu();
    base.setDecodeParams(.{ .codebook = .pair1, .window = .w16 });
    defer base.setDecodeParams(.mul1);
    for ([_]c_int{ 24, 42, 64 }) |n| try half4CompositionCase(false, n, &SAMPLED_COUNTS);
}

/// The served routed chain (lane layout, serial reduction, grouped down) folded against the same chain unfolded.
fn unfoldedChainMatches(dec: exl3.Decode, rate: c_int, rows: c_int, x_scale: f32) !void {
    const s = mlx.gpuStream();
    const e: c_int = 12;
    var owned: Owned = .{};
    defer owned.deinit();
    var projections: [3]types.Proj = undefined;
    for (&projections, 0..) |*p, i| {
        const k: c_int = if (i == 2) 2048 else 4096;
        const n: c_int = if (i == 2) 4096 else 2048;
        p.* = .{ .trellis = try owned.weights(e, k, n, rate, 800 + i), .suh = try owned.floats(&.{ e, k }, .float16, 810 + i, 0.4, s), .svh = try owned.floats(&.{ e, n }, .float16, 820 + i, 0.1, s) };
    }
    const bank = types.Bank{ .gate = projections[0], .up = projections[1], .down = projections[2] };
    var id_data: [32]u32 = undefined;
    var score_data: [32]f32 = undefined;
    for (&id_data, &score_data, 0..) |*id, *sc, i| {
        id.* = @intCast((i / 8 + (i % 8) * 5) % 12);
        sc.* = 0.05 * @as(f32, @floatFromInt(i % 8 + 1));
    }
    const ids = try owned.own(mlx.mlx_array_new_data(&id_data, &.{ 1, rows, 8 }, 3, .uint32));
    const scores = try owned.own(mlx.mlx_array_new_data(&score_data, &.{ 1, rows, 8 }, 3, .float32));
    const x = try owned.floats(&.{ 1, rows, 4096 }, .bfloat16, 831, x_scale, s);
    var got: [2]Arr = undefined;
    for (&got, 0..) |*y, unfolded| {
        base.unfolded_for_test = unfolded == 1;
        y.* = try owned.own((try moeLayout(s, x, bank, ids, scores, dec, .serial, .grouped, .lane)) orelse return error.TestExpectedGroup2);
    }
    try exact(got[1], got[0]);
}

// Verify sends three rows (the three-member kernel) or four (the paired one); the small scale puts the unfolded
// inner sums below f16's normal range.
test "GLM serves spec1 on group2's routed chain with the unfolded oracle's bytes" {
    try mlx.requireGpu();
    defer base.setDecodeParams(.mul1);
    defer base.unfolded_for_test = false;
    for ([_]c_int{ 3, 4 }) |rows| for ([_]f32{ 0.01, 2 }) |x_scale| try unfoldedChainMatches(exl3.Decode.tabled(.spec1, .w15), 36, rows, x_scale);
}

test "GLM serves PAIR1 on group2's routed chain with the unfolded oracle's bytes" {
    try mlx.requireGpu();
    defer base.setDecodeParams(.mul1);
    defer base.unfolded_for_test = false;
    for ([_]c_int{ 3, 4 }) |rows| for ([_]f32{ 0.01, 2 }) |x_scale| try unfoldedChainMatches(exl3.Decode.tabled(.pair1, .w16), 36, rows, x_scale);
}

test "GLM group2 shared expert joined in the reduce equals the separate BF16 add" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w14 };
    defer base.setDecodeParams(.mul1);
    const e: c_int = 12;
    // The reduce is the same at every rate and row count.
    for ([_]c_int{36}) |rate| for ([_]c_int{3}) |rows| {
        var owned: Owned = .{};
        defer owned.deinit();
        var projections: [3]types.Proj = undefined;
        for (&projections, 0..) |*p, i| {
            const k: c_int = if (i == 2) 2048 else 4096;
            const n: c_int = if (i == 2) 4096 else 2048;
            p.* = .{ .trellis = try owned.weights(e, k, n, rate, 700 + i), .suh = try owned.floats(&.{ e, k }, .float16, 710 + i, 0.4, s), .svh = try owned.floats(&.{ e, n }, .float16, 720 + i, 0.1, s) };
        }
        const bank = types.Bank{ .gate = projections[0], .up = projections[1], .down = projections[2] };
        const x = try owned.floats(&.{ 1, rows, 4096 }, .bfloat16, 731, 2, s);
        // Shared outputs at the routed magnitudes, so the sum rounds in both directions.
        const shared = try owned.floats(&.{ 1, rows, 4096 }, .bfloat16, 733, 0.5, s);
        var id_data: [32]u32 = undefined;
        var score_data: [32]f32 = undefined;
        for (&id_data, &score_data, 0..) |*id, *sc, i| {
            id.* = @intCast((i / 8 + (i % 8) * 3) % 12);
            sc.* = 0.05 * @as(f32, @floatFromInt(i % 8 + 1));
        }
        const ids = try owned.own(mlx.mlx_array_new_data(&id_data, &.{ 1, rows, 8 }, 3, .uint32));
        const scores = try owned.own(mlx.mlx_array_new_data(&score_data, &.{ 1, rows, 8 }, 3, .float32));
        const routed = try owned.own((try moeLayout(s, x, bank, ids, scores, dec, .serial, .grouped, .lane)) orelse return error.TestExpectedGroup2);
        var want = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want);
        try mlx.check(mlx.mlx_add(&want, routed, shared, s));
        const got = try owned.own((try moeLayoutShared(s, x, bank, ids, scores, dec, .serial, .grouped, .lane, shared)) orelse return error.TestExpectedGroup2);
        try exact(want, got);
    };
}
