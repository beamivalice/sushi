//! Resident W16 PAIR1. Six flat buffers retain packed expert order.
//! One prefix per disk group expands to per-route offsets during input WHT.
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;
const format = @import("sushi_trellis").format;
const pair1_msl = @import("mistral5_pair1_msl.zig");
pub const rates = pair1_msl.rates;

fn isSupportedRate(n: u32) bool {
    return format.pair1Pair(.{ .n = n }) != null;
}

pub fn decodePair(tile: []const u16, j: usize) [2]u16 {
    return format.decodePair(pairWindow(tile, j) & 0xffff, format.pair1Pair(.{ .n = @intCast(tile.len) }).?);
}

// The low 16 bits end at pair j. The previous two pairs end at most 16 bits earlier.
fn pairWindow(tile: []const u16, j: usize) u32 {
    const end = (j + 1) * tile.len / 8;
    const last = (end - 1) / 32;
    const prev = if (last == 0) tile.len / 2 - 1 else last - 1;
    const lo = std.mem.readInt(u32, std.mem.sliceAsBytes(tile)[last * 4 ..][0..4], .little);
    const hi = std.mem.readInt(u32, std.mem.sliceAsBytes(tile)[prev * 4 ..][0..4], .little);
    const shift: u5 = @intCast(32 * (last + 1) - end);
    return (lo >> shift) | ((hi << ~shift) << 1);
}

fn bf(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

pub fn activation(x: f32) f32 {
    const y = @max(0, bf(16 * std.math.tanh(bf(x) / 16)));
    return bf(y * y);
}

pub fn transform(x: []f32, signs: []const f16, input_side: bool) void {
    if (input_side) for (x, signs) |*v, s| {
        v.* *= s;
    };
    var base: usize = 0;
    while (base < x.len) : (base += 128) {
        const block = x[base..][0..128];
        var step: usize = 1;
        while (step < 128) : (step *= 2) {
            for (0..128) |i| {
                if (i & step != 0) continue;
                const a = block[i];
                const b = block[i + step];
                block[i] = a + b;
                block[i + step] = a - b;
            }
        }
        for (block) |*v| v.* *= format.HAD_SCALE;
    }
    if (!input_side) for (x, signs) |*v, s| {
        v.* *= s;
    };
}

pub const CpuMatrix = struct {
    trellis_pm: []const u16,
    suh: []const f16,
    svh: []const f16,
    n: usize,

    fn project(self: CpuMatrix, x: []f32, y: []f32) void {
        transform(x, self.suh, true);
        @memset(y, 0);
        var perm: [256]usize = undefined;
        format.tensorCorePerm(&perm);
        for (0..y.len / 16) |o| {
            for (0..x.len / 16) |k| {
                const start = ((o / 2 * (x.len / 16) + k) * 2 + o % 2) * self.n;
                // Restore K order before accumulating the FP32 reference.
                var tile: [256]u16 = undefined;
                for (0..128) |j| {
                    const pair = decodePair(self.trellis_pm[start..][0..self.n], j);
                    for (pair, 0..) |w, i| tile[perm[2 * j + i]] = w;
                }
                for (tile, 0..) |w, p| y[o * 16 + p % 16] += x[k * 16 + p / 16] * format.f16BitsToF32(w);
            }
        }
        transform(y, self.svh, false);
    }
};

/// One expert, with mutable input and intermediate scratch.
pub fn expertRef(x: []f32, w1: CpuMatrix, w2: CpuMatrix, hidden: []f32, out: []f32) void {
    w1.project(x, hidden);
    for (hidden) |*h| h.* = activation(h.*);
    w2.project(hidden, out);
}

const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const kernel = mlp.kernel;
const check = mlp.check;

const Path = pair1_msl.Path;
const dtype = pair1_msl.dtype;
const stageSpec = pair1_msl.stageSpec;
const projectSpec = pair1_msl.projectSpec;
const single_up = pair1_msl.single_up;
const single_down = pair1_msl.single_down;
const finish_spec = pair1_msl.finish_spec;
pub const sort_spec = pair1_msl.sort_spec;
pub const specs = pair1_msl.specs;

pub const single_int8_rows = 512;

fn int8HiddenStride(max_h: c_int, canonical_h: c_int, rows: c_int) c_int {
    if (rows > single_int8_rows and max_h > 0 and canonical_h >= max_h and @rem(canonical_h, 128) == 0) {
        return canonical_h;
    }
    return max_h;
}

fn midInt8GridX(max_h: c_int, alloc_h: c_int) c_int {
    const gx_raw: c_int = @divExact(max_h, 4);
    if (alloc_h >= 1024) {
        return @min(@divExact(alloc_h, 4), std.mem.alignForward(c_int, gx_raw, 256));
    }
    return gx_raw;
}

fn projectThreads(path: Path, rows: c_int, second: bool) c_int {
    if (path == .int8) {
        if (rows <= single_int8_rows) return if (second) 256 else 128;
        return 256;
    }
    return 128;
}

fn bucketWin(path: Path, rows: c_int) c_int {
    return switch (path) {
        .matrix => 32,
        .int8 => if (rows > single_int8_rows) 128 else 16,
        .decode => 16,
    };
}

fn cachedDecodeEnv(comptime env_name: [:0]const u8) i32 {
    const Cache = struct {
        var loaded: std.atomic.Value(bool) = .init(false);
        var val: std.atomic.Value(i32) = .init(0);
    };
    if (!Cache.loaded.load(.acquire)) {
        const parsed: i32 = if (std.c.getenv(env_name)) |raw|
            std.fmt.parseInt(i32, std.mem.span(raw), 10) catch 0
        else
            0;
        Cache.val.store(parsed, .release);
        Cache.loaded.store(true, .release);
    }
    return Cache.val.load(.acquire);
}

/// Multi-SG schedule for OT2 PAIR1 decode (`NSG in {4, 8, 16}`):
/// - `w2` (down, long-K narrow-N): `NSG=16` (`512t / 32 cols`) for `K >= 1024` (Flash `7168`, Nano `4096`),
///   eliminating 4-way DRAM split-K partial round-trips; `8` for `512..1023`, `4` for `< 512`.
/// - `w1` (up, wide-N short-K): `NSG=4` (`128t / 32 cols`) by default.
/// Env overrides `SUSHI_M5_P1_UP_NSG` / `SUSHI_M5_P1_DOWN_NSG` allow zero-rebuild A/B sweeps.
fn decodeSgsFor(second: bool, k: c_int, up_override: i32, down_override: i32) c_int {
    const ov = if (second) down_override else up_override;
    if (ov == 4 or ov == 8 or ov == 16) return @intCast(ov);
    if (second) {
        if (k >= 1024) return 16;
        if (k >= 512) return 8;
        return 4;
    }
    return 4;
}

fn decodeSgs(second: bool, k: c_int) c_int {
    return decodeSgsFor(second, k, cachedDecodeEnv("SUSHI_M5_P1_UP_NSG"), cachedDecodeEnv("SUSHI_M5_P1_DOWN_NSG"));
}

pub const decode_tokens = 24;
/// Expert-size-aware NAX decode cutover: smaller experts (`max_h <= 4096`, e.g. Nano STQ
/// `dim=3072, expert_hidden_dim=4096`) stay in L2 through `m=16` on FP32 decode; larger
/// experts (`max_h > 4096`, e.g. Flash STQ `dim=5632, expert_hidden_dim=7168`) switch to
/// INT8 NAX after `m=4`.
pub const decodeTokensG17 = @import("mistral5_types.zig").decodeTokensG17;
/// Legacy split-K table retained for conservative scratch billing (`mistral5_bill.zig`)
/// and optional `SUSHI_M5_P1_SPLITK=1` A/B overrides; OT2 + `NSG=16` runs single-pass (`parts=1`).
pub const decode_splits = [_]struct { min_k: comptime_int, max_rows: comptime_int, parts: comptime_int }{
    .{ .min_k = 4096, .max_rows = 80, .parts = 4 },
    .{ .min_k = 256, .max_rows = 160, .parts = 2 },
};

fn decodeSplitKWith(path: Path, second: bool, k: c_int, rows: c_int, enable_splitk: bool) c_int {
    if (!enable_splitk or path != .decode or !second or @rem(k, 128) != 0) return 1;
    inline for (decode_splits) |split| {
        if (k >= split.min_k and rows <= split.max_rows) return split.parts;
    }
    return 1;
}

fn decodeSplitK(path: Path, second: bool, k: c_int, rows: c_int) c_int {
    return decodeSplitKWith(path, second, k, rows, cachedDecodeEnv("SUSHI_M5_P1_SPLITK") == 1);
}

fn splitK(path: Path, rows: c_int, max_h: c_int) bool {
    _ = .{ path, rows, max_h };
    return false;
}

pub const Matrix = struct { trellis_pm: A, suh: A, svh: A };
pub const Pair1MoeBank = struct {
    experts: c_int,
    width: c_int,
    max_h: c_int,
    canonical_h: c_int = 0,
    meta: A = api.none,
    w1: Matrix = undefined,
    w2: Matrix = undefined,
};

// Offsets in uint words are multiples of 32 even at the smallest tile count.
// The five spare bits hold words per tile minus one. Both metadata strides fit.
pub const Layout = struct {
    width: u32,
    experts: u32 = 0,
    max_h: u32 = 0,
    up_words: u32 = 0,
    down_words: u32 = 0,
    signs: u32 = 0,
    entries: [512]Entry = undefined,

    pub const Entry = struct {
        up: u32,
        down: u32,
        sign: u32,
        h: u32,
        n1: u32,
        n2: u32,
        pub fn prefix(self: Entry, base: u32) [3]u32 {
            return .{ base | (self.h / 128) << 9 | (self.sign / 128) << 15, self.up | (self.n1 / 2 - 1), self.down | (self.n2 / 2 - 1) };
        }
    };

    pub fn append(self: *Layout, count: u32, h: u32, n1: u32, n2: u32) !void {
        if (count == 0 or count > 512 - self.experts or h == 0 or h > 7168 or h % 128 != 0 or self.width == 0 or self.width > 2048 or self.width % 128 != 0 or
            !isSupportedRate(n1) or !isSupportedRate(n2)) return error.InvalidWeightShape;
        const tiles = self.width * h / 256;
        self.max_h = @max(self.max_h, h);
        for (0..count) |_| {
            self.entries[self.experts] = .{ .up = self.up_words, .down = self.down_words, .sign = self.signs, .h = h, .n1 = n1, .n2 = n2 };
            self.up_words += tiles * (n1 / 2);
            self.down_words += tiles * (n2 / 2);
            self.signs += h;
            self.experts += 1;
        }
    }
};

fn selectPathWith(m: c_int, has_g17: bool, max_h: c_int, g17_override: i32) Path {
    if (m == 1) return .decode;
    if (has_g17) {
        const limit: c_int = if (g17_override > 0) @intCast(g17_override) else decodeTokensG17(@intCast(@max(0, max_h)));
        return if (m <= limit) .decode else .int8;
    }
    return if (m > decode_tokens) .matrix else .decode;
}

fn selectPath(m: c_int, has_g17: bool, max_h: c_int) Path {
    return selectPathWith(m, has_g17, max_h, cachedDecodeEnv("SUSHI_M5_P1_DECODE_TOKENS"));
}
fn bucketCapacity(rows: c_int, experts: c_int, win: c_int) c_int {
    return @min(rows, @divTrunc(rows + win - 1, win) + experts - 1);
}

const Run = struct {
    bank: Pair1MoeBank,
    ids: A,
    order: A,
    windows: A,
    rows: c_int,
    capacity: c_int,
    single: bool = false,
    desc: A = api.none,

    fn project(r: *Run, x: A, comptime second: bool, comptime path: Path) !A {
        const w = if (second) r.bank.w2 else r.bank.w1;
        const k = if (second) r.bank.max_h else r.bank.width;
        const n = if (second) r.bank.width else r.bank.max_h;
        const alloc_k = if (second and path == .int8) int8HiddenStride(k, r.bank.canonical_h, r.rows) else k;
        const alloc_n = if (!second and path == .int8) int8HiddenStride(n, r.bank.canonical_h, r.rows) else n;
        const gx: c_int = if (second and path == .int8) midInt8GridX(k, alloc_k) else @divExact(k, 4);
        const prep_group: c_int = if (second)
            (if (@rem(gx, 256) == 0) 256 else if (@rem(gx, 128) == 0) 128 else if (@rem(gx, 64) == 0) 64 else 32)
        else
            32;
        var prep: api.KernelConfig = .{ .grid = .{ gx, r.rows, 1 }, .group = .{ prep_group, 1, 1 } };
        const in_place = second and path != .int8;
        defer if (in_place) api.free(x);
        var tmp: [3]A = undefined;
        if (in_place) {
            const stage = try kernel(stageSpec(second, path));
            try prep.addOutput(&.{ r.rows, k }, .float32);
            try api.launchInPlace(stage, &.{ r.bank.w1.svh, w.suh, r.desc }, &prep, &.{x});
            tmp[0] = x;
        } else {
            defer if (second) api.free(x);
            const stage = try kernel(stageSpec(second, path));
            try prep.addOutput(&.{ r.rows, alloc_k }, dtype(path));
            if (path == .int8) try prep.addOutput(&.{ r.rows, @divExact(alloc_k, 128) }, .float32);
            if (second) {
                try api.launch(stage, &.{ x, r.bank.w1.svh, w.suh, r.desc }, &prep, tmp[0..2]);
            } else {
                try prep.addOutput(&.{ r.rows, 4 }, .uint32);
                try api.launch(stage, &.{ x, w.suh, r.ids, r.order, r.bank.meta }, &prep, tmp[0..prep.n_out]);
                r.desc = tmp[prep.n_out - 1];
            }
        }
        defer if (!in_place) api.free(tmp[0]);
        defer if (path == .int8) api.free(tmp[1]);

        const parts: c_int = if (second)
            (if (splitK(path, r.rows, k)) 2 else decodeSplitK(path, true, k, r.rows))
        else
            1;

        const nsg: c_int = if (path == .decode) decodeSgs(second, k) else 1;
        const small_int8 = path == .int8 and r.rows <= single_int8_rows;
        const group_x: c_int = if (path == .decode) 32 * nsg else projectThreads(path, r.rows, second);
        const col_tiles: c_int = @divTrunc(alloc_n + 31, 32);
        const grid: [3]c_int = switch (path) {
            .decode => .{ col_tiles * group_x, r.capacity, parts },
            .matrix => .{ n, r.capacity, parts },
            .int8 => .{ col_tiles * group_x, r.capacity, 1 },
        };
        var cfg: api.KernelConfig = .{
            .grid = grid,
            .group = .{ group_x, 1, 1 },
        };
        try cfg.addTemplate("DOWN", .{ .boolean = second });
        if (path == .decode) {
            try cfg.addTemplate("SINGLE", .{ .boolean = r.single });
            try cfg.addTemplate("NSG", .{ .int = nsg });
        }
        try cfg.addOutput(&.{ parts * r.rows, alloc_n }, .float32);
        const tail = [_]A{ w.trellis_pm, r.desc, r.order, r.windows };
        const inputs = if (path == .int8) tmp[0..2].* ++ tail else tmp[0..1].* ++ tail;
        const op = if (small_int8)
            try kernel(if (second) single_down else single_up)
        else
            try kernel(projectSpec(path, second));
        return api.launch1(op, &inputs, &cfg);
    }

    fn apply(r: *Run, latent: A, weights: ?A, comptime path: Path) !A {
        defer if (r.desc.ctx != null) api.free(r.desc);
        const inner = blk: {
            const up = try r.project(latent, false, path);
            // The down projection consumes up and releases it as soon as staging permits.
            break :blk try r.project(up, true, path);
        };
        defer api.free(inner);
        const rows = if (weights != null) api.getShape(latent)[0] else r.rows;
        const finish_sg: c_int = if (weights != null and rows <= 16) blk: {
            const top_k = api.getShape(r.ids)[1];
            break :blk if (top_k >= 8) 8 else if (top_k >= 4) 4 else if (top_k >= 2) 2 else 1;
        } else 1;
        var cfg: api.KernelConfig = .{
            .grid = .{ @divExact(r.bank.width, 4) * finish_sg, rows, 1 },
            .group = .{ 32 * finish_sg, 1, 1 },
        };
        try cfg.addTemplate("MIX", .{ .boolean = weights != null });
        try cfg.addTemplate("SPLIT", .{ .boolean = splitK(path, r.rows, r.bank.max_h) or decodeSplitK(path, true, r.bank.max_h, r.rows) > 1 });
        try cfg.addOutput(&.{ rows, r.bank.width }, .float32);
        return api.launch1(try kernel(finish_spec), &.{ inner, r.bank.w2.svh, r.ids, weights orelse inner }, &cfg);
    }
};

fn forward(latent: A, ids: A, weights: ?A, bank: Pair1MoeBank, top_k: c_int) !A {
    // A streamed wave can have fewer slots than ranks. Inactive ranks use the finish sentinel.
    if (top_k <= 0 or top_k > 16 or bank.experts <= 0 or bank.experts > 512) return error.TensorShape;
    const shape = api.getShape(latent);
    if (shape.len != 2 or api.dtype(latent) != .bfloat16 or shape[0] <= 0 or shape[0] > @divTrunc(std.math.maxInt(c_int), 4 * top_k) or shape[1] != bank.width) return error.TensorShape;
    const m = shape[0];
    try check(ids, .uint32, &.{ m, top_k });
    if (weights) |w| try check(w, .float32, &.{ m, top_k });
    const rows = m * top_k;
    var r = Run{ .bank = bank, .ids = ids, .order = ids, .windows = ids, .rows = rows, .capacity = rows, .single = (m == 1) };
    if (m == 1) return r.apply(latent, weights, .decode);
    const path = selectPath(m, @import("sushi_device").current().has(.matrix_g17), bank.max_h);
    const win: c_int = bucketWin(path, rows);
    r.capacity = bucketCapacity(rows, bank.experts, win);
    var cfg: api.KernelConfig = .{ .grid = .{ 512, 1, 1 }, .group = .{ 512, 1, 1 } };
    try cfg.addTemplate("EXPERTS", .{ .int = bank.experts });
    try cfg.addTemplate("WIN", .{ .int = win });
    try cfg.addOutput(&.{rows}, .uint32);
    try cfg.addOutput(&.{ r.capacity, 3 }, .uint32);
    const sorted = try api.launch2(try kernel(sort_spec), &.{ids}, &cfg);
    defer for (sorted) |v| api.free(v);
    r.order = sorted[0];
    r.windows = sorted[1];
    return switch (path) {
        .decode => r.apply(latent, weights, .decode),
        .int8 => r.apply(latent, weights, .int8),
        .matrix => r.apply(latent, weights, .matrix),
    };
}

/// Calibration consumes each route before the weighted reduction.
pub fn forwardPairs(latent: A, ids: A, bank: Pair1MoeBank, top_k: c_int) !A {
    return forward(latent, ids, null, bank, top_k);
}

/// FP32 weighted sum in original top-k order before latent RMS normalization.
pub fn forwardPair1Moe(latent: A, ids: A, weights: A, bank: Pair1MoeBank, top_k: c_int) !A {
    return forward(latent, ids, weights, bank, top_k);
}

pub fn testPairWindows() !void {
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 7) * 0x7f4a);
    for (rates) |n| {
        for ([_]usize{ 1, 2 }) |stride| {
            for (stride..128) |j| {
                const bits = pairWindow(words[0..n], j);
                const shift = (j + 1) * n / 8 - (j + 1 - stride) * n / 8;
                const cw: u16 = @truncate(bits >> @intCast(shift));
                const want: u16 = @truncate(pairWindow(words[0..n], j - stride));
                try std.testing.expectEqual(want, cw);
            }
        }
    }
}

pub fn testPairDecode() !void {
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 19) * 0x9e37);
    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);
    for (rates) |n| {
        var tile: [256]u16 = undefined;
        format.decodeTile(words[0..n], .{ .n = n }, .{ .codebook = .pair1 }, &tile);
        for (0..128) |j| {
            const pair = decodePair(words[0..n], j);
            for (pair, 0..) |v, k| try std.testing.expectEqual(tile[perm[2 * j + k]], v);
        }
    }
}

test "M5 PAIR1 signed WHT and BF16 two-matrix routed activation" {
    var x: [128]f32 = @splat(0);
    x[1] = 2;
    var signs: [128]f16 = @splat(1);
    signs[1] = -1;
    transform(&x, &signs, true);
    for (x, 0..) |v, i| try std.testing.expectEqual(if (i % 2 == 0) -2 * format.HAD_SCALE else 2 * format.HAD_SCALE, v);
    try std.testing.expectEqual(0, activation(-1));
    try std.testing.expectEqual(256, activation(1000));
    try std.testing.expectEqual(1, activation(1.001));
    try std.testing.expectEqual(13.375, activation(3.71875));
}

test "M5 PAIR1 packed w1 and w2 agree exactly with independent dense inner matrices" {
    const n = 36;
    var packed_pm: [2][64 * n]u16 = undefined;
    var signs: [4][128]f16 = undefined;
    var x: [128]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3;
    var expected = x;
    for (&packed_pm, 0..) |*pm, side| {
        var plain: [64 * n]u16 = undefined;
        for (&plain, 0..) |*w, i| {
            w.* = @truncate((i + 31) * (side + 9) * 0x17bd);
            const k = i / n / 8;
            const o = i / n % 8;
            pm[((o / 2 * 8 + k) * 2 + o % 2) * n + i % n] = w.*;
        }
        var dense: [128 * 128]u16 = undefined;
        format.reconstructInner(&plain, 128, 128, .{ .n = n }, .{ .codebook = .pair1 }, &dense);
        for (0..128) |i| {
            signs[side * 2][i] = if (i % 3 == side) -1 else 1;
            signs[side * 2 + 1][i] = if (i % 5 == side) -0.0625 else 0.0625;
        }
        transform(&expected, &signs[side * 2], true);
        var result: [128]f32 = @splat(0);
        for (&result, 0..) |*v, j| {
            for (expected, 0..) |z, i| v.* += z * format.f16BitsToF32(dense[128 * i + j]);
        }
        transform(&result, &signs[side * 2 + 1], false);
        if (side == 0) for (&result) |*v| {
            v.* = activation(v.*);
        };
        expected = result;
    }
    var hidden: [128]f32 = undefined;
    var got: [128]f32 = undefined;
    expertRef(&x, .{ .trellis_pm = &packed_pm[0], .suh = &signs[0], .svh = &signs[1], .n = n }, .{ .trellis_pm = &packed_pm[1], .suh = &signs[2], .svh = &signs[3], .n = n }, &hidden, &got);
    try std.testing.expect(@abs(got[0]) > 0);
    try std.testing.expectEqualSlices(f32, &expected, &got);
}

test "M5 PAIR1 four decode groups cover one output stripe without changing K order" {
    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);
    for (0..4) |sg| {
        for (0..32) |lane| {
            const j = 4 * lane + 2 * (sg % 2);
            for (0..4) |i| {
                const k = 2 * (lane % 4) + i % 2 + 8 * (i / 2);
                const col = 8 * sg + lane / 4;
                try std.testing.expectEqual(k * 16 + col % 16, perm[2 * j + i]);
            }
        }
    }
}

test "M5 PAIR1 NAX int8 fragments cover the canonical K by output tile" {
    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);
    var seen: [256]bool = @splat(false);
    for (0..32) |lane| {
        const fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const fn_off = (((lane >> 2) & 2) + (lane & 1)) * 4;
        const j = fm * 16 + (fn_off % 8) * 2 + fn_off / 8;
        for (0..2) |h| {
            for (0..4) |i| {
                const end_pair = j + 2 + 4 * (i / 2);
                const index = perm[2 * (end_pair - 2 * (1 - h)) + i % 2];
                try std.testing.expectEqual((fn_off + i) * 16 + fm + 8 * h, index);
                try std.testing.expect(!seen[index]);
                seen[index] = true;
            }
        }
    }
    // Verify M5NaxWindow<N>::read4 shift specialization across all 21 rates (including N%4==2 such as 62) and all 32 lanes.
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 13) * 0x9e37 + 0x1357);
    const bytes = std.mem.sliceAsBytes(&words);
    for (rates) |n| {
        const w = n / 2;
        for (0..32) |lane| {
            const fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
            const fn_off = (((lane >> 2) & 2) + (lane & 1)) * 4;
            const j = fm * 16 + (fn_off % 8) * 2 + fn_off / 8;
            const e3 = ((j + 7) * n) >> 3;
            const e2 = ((j + 5) * n) >> 3;
            const e1 = ((j + 3) * n) >> 3;
            const e0 = ((j + 1) * n) >> 3;
            const last = (e3 - 1) >> 5;
            const prev = if (last != 0) last - 1 else w - 1;
            const prev2 = if (prev != 0) prev - 1 else w - 1;
            const shift: u5 = @intCast((0 -% e3) & 31);
            const g2 = e3 - e2;
            const s0: u6 = @intCast(if (n % 4 == 0) 3 * n / 4 else g2 + n / 2);
            const s1: u6 = @intCast(n / 2);
            const s2: u6 = @intCast(if (n % 4 == 0) n / 4 else g2);
            try std.testing.expectEqual(e3 - e0, @as(usize, s0));
            try std.testing.expectEqual(e3 - e1, @as(usize, s1));
            try std.testing.expectEqual(e3 - e2, @as(usize, s2));
            const hi_word = std.mem.readInt(u32, bytes[last * 4 ..][0..4], .little);
            const mid_word = std.mem.readInt(u32, bytes[prev * 4 ..][0..4], .little);
            const b1 = (hi_word >> shift) | ((mid_word << ~shift) << 1);
            const b0 = if (n == 24 or n == 32)
                mid_word >> shift
            else blk: {
                const lo_word = std.mem.readInt(u32, bytes[prev2 * 4 ..][0..4], .little);
                break :blk (mid_word >> shift) | ((lo_word << ~shift) << 1);
            };
            const bits = (@as(u64, b0) << 32) | @as(u64, b1);
            try std.testing.expectEqual(@as(u16, @truncate(pairWindow(words[0..n], j + 0))), @as(u16, @truncate(bits >> s0)));
            try std.testing.expectEqual(@as(u16, @truncate(pairWindow(words[0..n], j + 2))), @as(u16, @truncate(bits >> s1)));
            try std.testing.expectEqual(@as(u16, @truncate(pairWindow(words[0..n], j + 4))), @as(u16, @truncate(bits >> s2)));
            try std.testing.expectEqual(@as(u16, @truncate(pairWindow(words[0..n], j + 6))), @as(u16, @truncate(b1)));
        }
    }
}

test "M5 PAIR1 last route selects the correct token in decode and sorted prefill" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const l = 1536;
    const h0 = 128;
    const h1 = 256;
    var layout = Layout{ .width = l };
    try layout.append(8, h0, 44, 24);
    try layout.append(8, h1, 32, 40);
    const up_words = try std.testing.allocator.alloc(u16, layout.up_words * 2);
    defer std.testing.allocator.free(up_words);
    const down_words = try std.testing.allocator.alloc(u16, layout.down_words * 2);
    defer std.testing.allocator.free(down_words);
    for (up_words, 0..) |*v, i| v.* = @truncate(i * 73 + 19);
    for (down_words, 0..) |*v, i| v.* = @truncate(i * 97 + 11);
    const up = try api.newData(up_words.ptr, &.{@intCast(up_words.len)}, .uint16);
    defer api.free(up);
    const down = try api.newData(down_words.ptr, &.{@intCast(down_words.len)}, .uint16);
    defer api.free(down);
    const sl_data: [16 * l]f16 = @splat(1.0);
    const sl = try api.newData(&sl_data, &.{16 * l}, .float16);
    defer api.free(sl);
    const sh_data = try std.testing.allocator.alloc(f16, layout.signs);
    defer std.testing.allocator.free(sh_data);
    @memset(sh_data, 1.0);
    const sh = try api.newData(sh_data.ptr, &.{@intCast(layout.signs)}, .float16);
    defer api.free(sh);
    const meta = try api.newData(&[_][3]u32{ layout.entries[0].prefix(0), layout.entries[8].prefix(8) }, &.{ 2, 3 }, .uint32);
    defer api.free(meta);
    const bank: Pair1MoeBank = .{ .experts = 16, .width = l, .max_h = h1, .meta = meta, .w1 = .{ .trellis_pm = up, .suh = sl, .svh = sh }, .w2 = .{ .trellis_pm = down, .suh = sh, .svh = sl } };
    var single: [l]f32 = undefined;
    for ([_]usize{ 10, 10, 10, 16 }, [_]usize{ 1, 2, 5, 25 }) |k, m| {
        var x: [25 * l]u16 = @splat(0);
        x[(m - 1) * l] = 0x3f80;
        var ids: [25 * 16]u32 = undefined;
        var weights: [25 * 16]f32 = @splat(0);
        for (0..m * k) |i| ids[i] = @intCast(i % k);
        // Pin the weighted last route to expert 9 (group 1: h=256, n1=32, n2=40) across every case.
        for (0..m) |i| {
            ids[i * k + k - 1] = 9;
            weights[i * k + k - 1] = 1;
        }
        const shape = [_]c_int{ @intCast(m), @intCast(k) };
        const a = try api.newData(&x, &.{ shape[0], l }, .bfloat16);
        defer api.free(a);
        const b = try api.newData(&ids, &shape, .uint32);
        defer api.free(b);
        const w = try api.newData(&weights, &shape, .float32);
        defer api.free(w);
        const out = try forwardPair1Moe(a, b, w, bank, shape[1]);
        defer api.free(out);
        const got = try api.data(f32, out);
        for (got[0 .. (m - 1) * l]) |v| try std.testing.expectEqual(0, v);
        var peak: f32 = 0;
        for (got[(m - 1) * l ..]) |v| {
            try std.testing.expect(std.math.isFinite(v));
            peak = @max(peak, @abs(v));
        }
        try std.testing.expect(peak > 0.1);
        const last = got[(m - 1) * l ..][0..l];
        if (m == 1) {
            single = last.*;
        } else if (selectPath(shape[0], @import("sushi_device").current().has(.matrix_g17), bank.max_h) == .decode) {
            try std.testing.expectEqualSlices(f32, &single, last);
        } else {
            for (single, last) |want, actual| try std.testing.expectApproxEqAbs(want, actual, 0.03 * peak);
        }
    }
}

test "M5 PAIR1 ragged offsets span independent rates and maximum bank" {
    var layout = Layout{ .width = 128 };
    try layout.append(2, 128, 24, 40);
    try layout.append(3, 256, 44, 28);
    try std.testing.expectEqual(256, layout.max_h);
    try std.testing.expectEqual(2 * 64 * 12 + 2 * 128 * 22, layout.entries[4].up);
    try std.testing.expectEqual(2 * 64 * 20 + 2 * 128 * 14, layout.entries[4].down);
    try std.testing.expectEqual(768, layout.entries[4].sign);
    var large = Layout{ .width = 2048 };
    try large.append(512, 7168, 64, 64);
    try std.testing.expectEqual(939524096, large.up_words);
    try expectError(error.InvalidWeightShape, large.append(1, 128, 24, 24));
}

test "M5 PAIR1 ragged bucket bounds and decode cutover" {
    // Nano (expert_hidden_dim=4096): FP32 decode through m=16, INT8 NAX from m=17.
    try std.testing.expectEqual(@as(c_int, 16), decodeTokensG17(4096));
    try std.testing.expectEqual(Path.decode, selectPath(1, true, 4096));
    try std.testing.expectEqual(Path.decode, selectPath(4, true, 4096));
    try std.testing.expectEqual(Path.decode, selectPath(5, true, 4096));
    try std.testing.expectEqual(Path.decode, selectPath(16, true, 4096));
    try std.testing.expectEqual(Path.int8, selectPath(17, true, 4096));
    try std.testing.expectEqual(Path.int8, selectPath(25, true, 4096));
    // Flash (expert_hidden_dim=7168): FP32 decode through m=4, INT8 NAX from m=5.
    try std.testing.expectEqual(@as(c_int, 4), decodeTokensG17(7168));
    try std.testing.expectEqual(Path.decode, selectPath(1, true, 7168));
    try std.testing.expectEqual(Path.decode, selectPath(4, true, 7168));
    try std.testing.expectEqual(Path.int8, selectPath(5, true, 7168));
    try std.testing.expectEqual(Path.int8, selectPath(16, true, 7168));
    try std.testing.expectEqual(Path.int8, selectPath(17, true, 7168));
    // Non-NAX devices keep the 24-token cutover for both shapes.
    try std.testing.expectEqual(Path.decode, selectPath(24, false, 4096));
    try std.testing.expectEqual(Path.matrix, selectPath(25, false, 4096));
    try std.testing.expectEqual(Path.decode, selectPath(24, false, 7168));
    try std.testing.expectEqual(Path.matrix, selectPath(25, false, 7168));
    for ([_][4]c_int{ .{ 0, 1, 15, 17 }, .{ 16, 32, 0, 0 }, .{ 1, 1, 1, 33 } }) |counts| {
        var rows: c_int = 0;
        var tiles: c_int = 0;
        for (counts) |n| {
            rows += n;
            tiles += @divTrunc(n + 15, 16);
        }
        const cap = bucketCapacity(rows, counts.len, 16);
        try std.testing.expect(cap >= tiles and cap - tiles < counts.len);
    }
    for ([_][4]c_int{ .{ 0, 1, 31, 33 }, .{ 32, 64, 0, 0 }, .{ 1, 1, 1, 40 } }) |counts| {
        var rows: c_int = 0;
        var tiles: c_int = 0;
        for (counts) |n| {
            rows += n;
            tiles += @divTrunc(n + 31, 32);
        }
        const cap = bucketCapacity(rows, counts.len, 32);
        try std.testing.expect(cap >= tiles and cap - tiles < counts.len);
    }
}

test "M5 PAIR1 ragged group prefix selects the same expert as separate matrices" {
    var layout = Layout{ .width = 128 };
    try layout.append(1, 128, 24, 64);
    try layout.append(2, 256, 44, 28);
    const tag = layout.entries[1].prefix(1);
    const local = 2 - (tag[0] & 511);
    const h = ((tag[0] >> 9) & 63) * 128;
    const sign = (tag[0] >> 15) * 128 + local * h;
    const n1 = ((tag[1] & 31) + 1) * 2;
    const n2 = ((tag[2] & 31) + 1) * 2;
    const up = (tag[1] & ~@as(u32, 31)) * 2 + local * (h / 2) * n1;
    const down = (tag[2] & ~@as(u32, 31)) * 2 + local * (h / 2) * n2;
    var a: [64 * 24 + 256 * 44]u16 = undefined;
    var b: [64 * 64 + 256 * 28]u16 = undefined;
    var signs: [128 + 512]f16 = undefined;
    for (&a, 0..) |*v, i| v.* = @truncate(i * 73 + 19);
    for (&b, 0..) |*v, i| v.* = @truncate(i * 97 + 11);
    for (&signs, 0..) |*v, i| v.* = if (i % 5 == 0) -0.125 else 0.125;
    var x: [128]f32 = @splat(0);
    x[7] = 1;
    var original = x;
    var scratch: [256]f32 = undefined;
    var expected: [128]f32 = undefined;
    var got: [128]f32 = undefined;
    const latent = signs[256..384];
    expertRef(&original, .{ .trellis_pm = a[64 * 24 + 128 * 44 ..], .suh = latent, .svh = signs[384..], .n = 44 }, .{ .trellis_pm = b[64 * 64 + 128 * 28 ..], .suh = signs[384..], .svh = latent, .n = 28 }, &scratch, &expected);
    expertRef(&x, .{ .trellis_pm = a[up..], .suh = latent, .svh = signs[sign..], .n = n1 }, .{ .trellis_pm = b[down..], .suh = signs[sign..], .svh = latent, .n = n2 }, scratch[0..h], &got);
    try std.testing.expect(std.mem.max(f32, &expected) > 0);
    try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.asBytes(&expected)), std.mem.bytesAsSlice(u32, std.mem.asBytes(&got)));
}

pub fn testFlashNonNaxPair1() !void {
    try testPairWindows();
    try testPairDecode();
    const flash_rates = [_]u32{ 34, 38, 42, 46, 52 };
    for (flash_rates) |n| {
        try std.testing.expect(isSupportedRate(n));
        const w = n / 2;
        try std.testing.expect(w >= 12 and w - 12 < rates.len);
        try std.testing.expectEqual(n, rates[w - 12]);
        var layout = Layout{ .width = 1536 };
        try layout.append(512, 7168, n, 44);
        const tag = layout.entries[511].prefix(511);
        try std.testing.expectEqual(511, tag[0] & 511);
        try std.testing.expectEqual(7168, ((tag[0] >> 9) & 63) * 128);
        try std.testing.expectEqual(n, ((tag[1] & 31) + 1) * 2);
        try std.testing.expectEqual(@as(u32, 44), ((tag[2] & 31) + 1) * 2);
    }
    // Decode, matrix, and int8 all dispatch through all 21 rates in byRate without a project<0> fallback.
    try std.testing.expectEqual(Path.decode, selectPath(1, false, 7168));
    try std.testing.expectEqual(Path.decode, selectPath(24, false, 7168));
    try std.testing.expectEqual(Path.matrix, selectPath(25, false, 7168));
}

test "M5 PAIR1 Flash STQ rates (34/38/42/46/52) decode windows and map into m5_books" {
    try testFlashNonNaxPair1();
}

test "M5 PAIR1 group width uses multi-SG OT2 for decode, KPAR for small-batch int8, and BM=128 for prefill int8" {
    try std.testing.expectEqual(@as(c_int, 4), decodeSgsFor(false, 1536, 0, 0));
    try std.testing.expectEqual(@as(c_int, 4), decodeSgsFor(false, 768, 0, 0));
    try std.testing.expectEqual(@as(c_int, 16), decodeSgsFor(true, 7168, 0, 0));
    try std.testing.expectEqual(@as(c_int, 16), decodeSgsFor(true, 4096, 0, 0));
    try std.testing.expectEqual(@as(c_int, 8), decodeSgsFor(true, 512, 0, 0));
    try std.testing.expectEqual(@as(c_int, 4), decodeSgsFor(true, 256, 0, 0));
    try std.testing.expectEqual(@as(c_int, 8), decodeSgsFor(false, 1536, 8, 0));
    try std.testing.expectEqual(@as(c_int, 8), decodeSgsFor(true, 7168, 0, 8));
    try std.testing.expectEqual(@as(c_int, 128), projectThreads(.int8, 30, false));
    try std.testing.expectEqual(@as(c_int, 256), projectThreads(.int8, 30, true));
    try std.testing.expectEqual(@as(c_int, 128), projectThreads(.int8, 512, false));
    try std.testing.expectEqual(@as(c_int, 256), projectThreads(.int8, 512, true));
    try std.testing.expectEqual(@as(c_int, 256), projectThreads(.int8, 513, false));
    try std.testing.expectEqual(@as(c_int, 256), projectThreads(.int8, 513, true));
    try std.testing.expectEqual(@as(c_int, 128), projectThreads(.matrix, 30, false));
    try std.testing.expectEqual(@as(c_int, 16), bucketWin(.int8, 512));
    try std.testing.expectEqual(@as(c_int, 128), bucketWin(.int8, 513));
    try std.testing.expectEqual(@as(c_int, 32), bucketWin(.matrix, 513));
    try std.testing.expectEqual(@as(c_int, 16), bucketWin(.decode, 160));
    try std.testing.expectEqualStrings("sushi_m5_p1_int8_single", single_up.name);
    try std.testing.expectEqualStrings("sushi_m5_p1_int8_down_single", single_down.name);
}

test "M5 PAIR1 canonical int8 hidden stride, midInt8GridX alignment, and decode-tokens env sweep" {
    // Small-batch (rows <= single_int8_rows) preserves exact bank.max_h.
    for ([_]c_int{ 128, 256, 2304, 4992, 5376, 5632, 6400, 7040, 7168 }) |h| {
        try std.testing.expectEqual(h, int8HiddenStride(h, 7168, 160));
        try std.testing.expectEqual(h, int8HiddenStride(h, 7168, single_int8_rows));
    }
    // Wide prefill (rows > single_int8_rows) canonicalizes Flash layers (canonical_h=7168) to 7168 so all 36 MoE layers
    // reuse one identical pool size class for up (FP32), mid_i8 (INT8), and mid_xs (FP32).
    for ([_]c_int{ 2304, 4992, 5376, 5632, 6400, 7040, 7168 }) |h| {
        const alloc_h = int8HiddenStride(h, 7168, single_int8_rows + 1);
        try std.testing.expectEqual(@as(c_int, 7168), alloc_h);
        try std.testing.expectEqual(@as(c_int, 0), @rem(alloc_h, 128));
        const gx = midInt8GridX(h, alloc_h);
        try std.testing.expect(gx * 4 >= h and gx * 4 <= alloc_h);
        // Every wide-prefill layer aligns mid_int8 grid.x to 256 so prep_group stays 256 instead of 32/64.
        try std.testing.expectEqual(@as(c_int, 0), @rem(gx, 256));
    }
    // Nano PAIR1 (canonical_h=4096) stays capped at 4096 (no +75% scratch over-allocation);
    // unset (0), smaller-than-max_h, or unaligned canonical_h fall back cleanly to max_h.
    for ([_]c_int{ 2304, 3072, 4096 }) |h| {
        try std.testing.expectEqual(@as(c_int, 4096), int8HiddenStride(h, 4096, single_int8_rows + 1));
    }
    try std.testing.expectEqual(@as(c_int, 128), int8HiddenStride(128, 0, single_int8_rows + 1));
    try std.testing.expectEqual(@as(c_int, 5120), int8HiddenStride(5120, 4096, single_int8_rows + 1));
    try std.testing.expectEqual(@as(c_int, 2304), int8HiddenStride(2304, 7100, single_int8_rows + 1));
    // Verify mid_int8 kernel source reads up_shape[1] so strided alloc_h > max_h indexes cleanly.
    const mid_spec = stageSpec(true, .int8);
    try std.testing.expect(std.mem.indexOf(u8, mid_spec.source, "uint(up_shape[1])") != null);
    // Verify SUSHI_M5_P1_DECODE_TOKENS override sweeps T=4 -> 6 -> 8 on G17 without touching M=1 or non-G17.
    try std.testing.expectEqual(Path.decode, selectPathWith(4, true, 7168, 0));
    try std.testing.expectEqual(Path.int8, selectPathWith(5, true, 7168, 0));
    try std.testing.expectEqual(Path.decode, selectPathWith(6, true, 7168, 6));
    try std.testing.expectEqual(Path.int8, selectPathWith(7, true, 7168, 6));
    try std.testing.expectEqual(Path.decode, selectPathWith(8, true, 7168, 8));
    try std.testing.expectEqual(Path.int8, selectPathWith(9, true, 7168, 8));
    try std.testing.expectEqual(Path.decode, selectPathWith(1, true, 7168, 0));
    try std.testing.expectEqual(Path.decode, selectPathWith(24, false, 7168, 6));
    try std.testing.expectEqual(Path.matrix, selectPathWith(25, false, 7168, 6));
}

test "M5 PAIR1 decodeSplitK defaults to single-pass 1 with OT2 NSG=16 and honors explicit split-K override" {
    // Default: OT2 + NSG=16 eliminates 4-way DRAM partial round-trips on w2.
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, true, 7168, 10, false));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, true, 4096, 80, false));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, false, 7168, 10, false));
    // Explicit override preserves legacy split-K table for A/B sweeps.
    try std.testing.expectEqual(@as(c_int, 4), decodeSplitKWith(.decode, true, 7168, 10, true));
    try std.testing.expectEqual(@as(c_int, 4), decodeSplitKWith(.decode, true, 4096, 80, true));
    try std.testing.expectEqual(@as(c_int, 2), decodeSplitKWith(.decode, true, 7168, 81, true));
    try std.testing.expectEqual(@as(c_int, 2), decodeSplitKWith(.decode, true, 256, 10, true));
    try std.testing.expectEqual(@as(c_int, 2), decodeSplitKWith(.decode, true, 256, 160, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, true, 7168, 161, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, true, 128, 10, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, false, 7168, 10, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.matrix, true, 7168, 10, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.int8, true, 7168, 10, true));
}

test "M5 PAIR1 4-group decode loader matches pairWindow bit-exact across all 21 rates and 32 lanes" {
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 29) * 0x9e37 +% 0x2468);
    for (rates) |n| {
        const w: u32 = n / 2;
        const sh1: u5 = @intCast(w - ((2 * n) >> 4));
        const sh3: u5 = @intCast(w - ((4 * n) >> 4));
        const sh5: u5 = @intCast(w - ((6 * n) >> 4));
        const rem: u5 = @intCast(w - sh1);
        const raw = std.mem.sliceAsBytes(words[0..n]);
        var w0_lanes: [32]u32 = undefined;
        var a_lanes: [32]u32 = undefined;
        var b_lanes: [32]u32 = undefined;
        var s_lanes: [32]u5 = undefined;

        for (0..32) |lane| {
            const l: u32 = @intCast(lane);
            if (w == 16) {
                a_lanes[lane] = words[l ^ 1];
            } else if (w <= 22) {
                const end = w * l + w;
                const last = (end - 1) >> 5;
                const base_idx: usize = if (last == 0) 0 else last - 1;
                const r0 = std.mem.readInt(u32, raw[base_idx * 4 ..][0..4], .little);
                const r1 = std.mem.readInt(u32, raw[(base_idx + 1) * 4 ..][0..4], .little);
                a_lanes[lane] = r0;
                b_lanes[lane] = r1;
                s_lanes[lane] = @intCast((0 -% end) & 31);
            } else if (w < 32) {
                const end = w * l + w;
                const last = (end - 1) >> 5;
                const prev = if (last == 0) w - 1 else last - 1;
                const a = std.mem.readInt(u32, raw[last * 4 ..][0..4], .little);
                const b = std.mem.readInt(u32, raw[prev * 4 ..][0..4], .little);
                const s: u6 = @intCast((0 -% end) & 31);
                w0_lanes[lane] = @truncate(((@as(u64, b) << 32) | @as(u64, a)) >> s);
            } else {
                a_lanes[lane] = std.mem.readInt(u32, raw[l * 4 ..][0..4], .little);
                b_lanes[lane] = std.mem.readInt(u32, raw[((l + 31) & 31) * 4 ..][0..4], .little);
            }
        }
        const wrap = b_lanes[31];

        for (0..32) |lane| {
            const l: u32 = @intCast(lane);
            const got: [4]u16 = if (w == 16) blk: {
                const a = a_lanes[lane];
                const prior = a_lanes[(lane + 31) & 31];
                const v = (prior << 16) | a;
                break :blk .{
                    @truncate(v >> 12),
                    @truncate(v >> 8),
                    @truncate(v >> 4),
                    @truncate(a),
                };
            } else if (w <= 22) blk: {
                const end = w * l + w;
                const is0 = ((end - 1) >> 5) == 0;
                const a = if (is0) a_lanes[lane] else b_lanes[lane];
                const b = if (is0) wrap else a_lanes[lane];
                const s = s_lanes[lane];
                const w0: u32 = @truncate(((@as(u64, b) << 32) | @as(u64, a)) >> @as(u6, s));
                var c0: u32 = (w0 >> sh1) & 0xFFFF;
                if (w == 22) c0 |= ((b >> s) & 1) << 15;
                break :blk .{
                    @truncate(c0),
                    @truncate(w0 >> sh3),
                    @truncate(w0 >> sh5),
                    @truncate(w0),
                };
            } else if (w < 32) blk: {
                const w0 = w0_lanes[lane];
                const prior = w0_lanes[(lane + 31) & 31];
                const c0 = ((w0 >> sh1) | (prior << rem)) & 0xFFFF;
                break :blk .{
                    @truncate(c0),
                    @truncate(w0 >> sh3),
                    @truncate(w0 >> sh5),
                    @truncate(w0),
                };
            } else blk: {
                const curr = a_lanes[lane];
                const prev = b_lanes[lane];
                break :blk .{
                    @truncate((prev << 8) | (curr >> 24)),
                    @truncate(curr >> 16),
                    @truncate(curr >> 8),
                    @truncate(curr),
                };
            };

            const j1 = 4 * lane + 3;
            const want = [4]u16{
                @truncate(pairWindow(words[0..n], j1 - 3)),
                @truncate(pairWindow(words[0..n], j1 - 2)),
                @truncate(pairWindow(words[0..n], j1 - 1)),
                @truncate(pairWindow(words[0..n], j1)),
            };
            try std.testing.expectEqualSlices(u16, &want, &got);
        }
    }
}

test "M5 PAIR1 read2_wide is bit-exact across all rates 24..64 including 44, 46, 48, 52" {
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 19) * 0x9e37 +% 0x1234);
    for (rates) |n| {
        const w = n / 2;
        const raw = std.mem.sliceAsBytes(words[0..n]);
        var lane: u32 = 0;
        while (lane < 32) : (lane += 1) {
            const j1: u32 = 4 * lane + 3;
            const e3: u32 = ((j1 + 1) * n) >> 3;
            const e2: u32 = (j1 * n) >> 3;
            const e1: u32 = ((j1 - 1) * n) >> 3;
            const e0: u32 = ((j1 - 2) * n) >> 3;
            const last: u32 = (e3 - 1) >> 5;
            const prev: u32 = if (last != 0) last - 1 else w - 1;
            const prev2: u32 = if (prev != 0) prev - 1 else w - 1;
            const shift: u6 = @intCast((0 -% e3) & 31);
            const g2: u6 = @intCast(e3 - e2);
            const g1: u6 = @intCast(e3 - e1);
            const g0: u6 = @intCast(e3 - e0);
            const t_last: u64 = std.mem.readInt(u32, raw[last * 4 ..][0..4], .little);
            const t_prev: u64 = std.mem.readInt(u32, raw[prev * 4 ..][0..4], .little);
            var bits: u64 = (t_last >> shift) | (t_prev << @intCast(32 - @as(u32, shift)));
            const need_prev2 = @as(u32, g0) + @as(u32, shift) > 48;
            if (n == 44 or n == 48 or n == 64 or n <= 42) {
                try std.testing.expect(!need_prev2);
            }
            if (need_prev2) {
                const t_prev2: u64 = std.mem.readInt(u32, raw[prev2 * 4 ..][0..4], .little);
                bits |= t_prev2 << @intCast(64 - @as(u32, shift));
            }
            const got = [4]u16{
                @truncate(bits >> g0),
                @truncate(bits >> g1),
                @truncate(bits >> g2),
                @truncate(bits),
            };
            const want = [4]u16{
                @truncate(pairWindow(words[0..n], j1 - 3)),
                @truncate(pairWindow(words[0..n], j1 - 2)),
                @truncate(pairWindow(words[0..n], j1 - 1)),
                @truncate(pairWindow(words[0..n], j1)),
            };
            try std.testing.expectEqualSlices(u16, &want, &got);
        }
    }
}

test "M5 PAIR1 matrix stageSpec clamps activations to f16 finite range before half4" {
    inline for (.{ false, true }) |hidden| {
        const spec = stageSpec(hidden, .matrix);
        try std.testing.expect(std.mem.indexOf(u8, spec.source, "half4(clamp(v,float4(-65504.0f),float4(65504.0f)))") != null);
    }
}

test "M5 PAIR1 BM=32 4SG matrix kernel GPU parity across window counts 1..40 and rates 24..64" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const k_dim: usize = 128;
    const n_dim: usize = 128;
    const max_rows: usize = 40;
    const counts = [_]usize{ 1, 8, 9, 16, 17, 24, 25, 32, 33, 40 };
    const test_rates = rates;

    // Build deterministic FP16 activations for both DOWN=false (pitch=128) and DOWN=true (stride 256 halves per 128-half block).
    const x_up_h = try alloc.alloc(f16, max_rows * k_dim);
    defer alloc.free(x_up_h);
    const x_down_f = try alloc.alloc(f32, max_rows * k_dim);
    defer alloc.free(x_down_f);
    for (0..max_rows) |r| {
        for (0..k_dim) |c| {
            const val_i: i32 = @as(i32, @intCast((r * 37 + c * 13) % 19)) - 9;
            const h: f16 = @as(f16, @floatFromInt(val_i)) * @as(f16, 0.125);
            x_up_h[r * k_dim + c] = h;
            const dst = @as([*]f16, @ptrCast(@alignCast(x_down_f.ptr)));
            dst[r * k_dim * 2 + c] = h;
        }
    }
    const x_up_arr = try api.newData(x_up_h.ptr, &.{ max_rows, k_dim }, .float16);
    defer api.free(x_up_arr);
    const x_down_arr = try api.newData(x_down_f.ptr, &.{ max_rows, k_dim }, .float32);
    defer api.free(x_down_arr);

    // Build identity-reversed order for DOWN=true scatter check.
    var order_data: [max_rows]u32 = undefined;
    for (0..max_rows) |r| order_data[r] = @intCast(max_rows - 1 - r);
    const order_arr = try api.newData(&order_data, &.{max_rows}, .uint32);
    defer api.free(order_arr);

    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);

    const k_up = try kernel(projectSpec(.matrix, false));
    const k_down = try kernel(projectSpec(.matrix, true));

    const dense = try alloc.alloc(f32, k_dim * n_dim);
    defer alloc.free(dense);
    const want_all = try alloc.alloc(f32, max_rows * n_dim);
    defer alloc.free(want_all);
    const desc_data = try alloc.alloc(u32, max_rows * 4);
    defer alloc.free(desc_data);

    for (test_rates) |rate| {
        const w_words = rate / 2;
        const tiles_total = (n_dim / 16) * (k_dim / 16);
        const trellis_data = try alloc.alloc(u16, tiles_total * rate);
        defer alloc.free(trellis_data);
        for (trellis_data, 0..) |*v, i| v.* = @truncate((i + rate * 7) * 0x17bd + 0x55aa);
        const trellis_arr = try api.newData(trellis_data.ptr, &.{@intCast(trellis_data.len)}, .uint16);
        defer api.free(trellis_arr);

        // Decode reference weights W[k, n].
        for (0..n_dim / 16) |o| {
            for (0..k_dim / 16) |ki| {
                const start = ((o / 2 * (k_dim / 16) + ki) * 2 + o % 2) * rate;
                var tile: [256]u16 = undefined;
                for (0..128) |j| {
                    const pair = decodePair(trellis_data[start..][0..rate], j);
                    for (pair, 0..) |w, i| tile[perm[2 * j + i]] = w;
                }
                for (tile, 0..) |w, p| {
                    dense[(ki * 16 + p / 16) * n_dim + (o * 16 + p % 16)] = format.f16BitsToF32(w);
                }
            }
        }

        // Precompute reference matmul want_all[r, c] once per rate instead of repeating for every count & DOWN arm.
        for (0..max_rows) |r| {
            const x_row = x_up_h[r * k_dim ..][0..k_dim];
            const out_row = want_all[r * n_dim ..][0..n_dim];
            @memset(out_row, 0);
            for (0..k_dim) |ki| {
                const xv: f32 = @floatCast(x_row[ki]);
                const d_row = dense[ki * n_dim ..][0..n_dim];
                for (out_row, d_row) |*dst, dv| dst.* += xv * dv;
            }
        }

        const packed_desc: u32 = w_words - 1;
        for (0..max_rows) |r| {
            desc_data[r * 4 + 0] = @intCast(n_dim);
            desc_data[r * 4 + 1] = 0;
            desc_data[r * 4 + 2] = packed_desc;
            desc_data[r * 4 + 3] = packed_desc;
        }
        const desc_arr = try api.newData(desc_data.ptr, &.{ max_rows, 4 }, .uint32);
        defer api.free(desc_arr);

        for (counts) |cnt| {
            // Split cnt into WIN=32 windows matching buckets kernel (max 2 windows for cnt<=40).
            const nwin: usize = (cnt + 31) / 32;
            var win_data: [6]u32 = @splat(0);
            for (0..nwin) |wi| {
                win_data[wi * 3 + 0] = 0;
                win_data[wi * 3 + 1] = @intCast(wi * 32);
                win_data[wi * 3 + 2] = @intCast(@min(@as(usize, 32), cnt - wi * 32));
            }
            const win_arr = try api.newData(&win_data, &.{ @intCast(nwin), 3 }, .uint32);
            defer api.free(win_arr);

            inline for (.{ false, true }) |down| {
                var cfg: api.KernelConfig = .{
                    .grid = .{ @intCast(n_dim), @intCast(nwin), 1 },
                    .group = .{ 128, 1, 1 },
                };
                try cfg.addTemplate("DOWN", .{ .boolean = down });
                try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
                const x_arr = if (down) x_down_arr else x_up_arr;
                const k_fn = if (down) k_down else k_up;
                const out = try api.launch1(k_fn, &.{ x_arr, trellis_arr, desc_arr, order_arr, win_arr }, &cfg);
                defer api.free(out);
                const got = try api.data(f32, out);

                for (0..cnt) |r| {
                    const out_r = if (down) order_data[r] else r;
                    const want_row = want_all[r * n_dim ..][0..n_dim];
                    const got_row = got[out_r * n_dim ..][0..n_dim];
                    for (want_row, got_row) |want, actual| {
                        try std.testing.expect(std.math.isFinite(actual));
                        try std.testing.expectApproxEqAbs(want, actual, 1e-2 * @max(@as(f32, 1.0), @abs(want)));
                    }
                }
            }
        }
    }
}

test "M5 PAIR1 decode OT2 4-group GPU parity across counts 1..12, NSG 4/8/16, and rates 24..64" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const k_dim: usize = 128;
    const n_dim: usize = 128;
    const max_rows: usize = 12;
    const counts = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 12 };
    const test_rates = rates;

    const x_f = try alloc.alloc(f32, max_rows * k_dim);
    defer alloc.free(x_f);
    for (0..max_rows) |r| {
        for (0..k_dim) |c| {
            const val_i: i32 = @as(i32, @intCast((r * 37 + c * 13) % 19)) - 9;
            x_f[r * k_dim + c] = @as(f32, @floatFromInt(val_i)) * 0.125;
        }
    }
    const x_arr = try api.newData(x_f.ptr, &.{ max_rows, k_dim }, .float32);
    defer api.free(x_arr);

    var order_data: [max_rows]u32 = undefined;
    for (0..max_rows) |r| order_data[r] = @intCast(max_rows - 1 - r);
    const order_arr = try api.newData(&order_data, &.{max_rows}, .uint32);
    defer api.free(order_arr);

    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);

    const k_dec = try kernel(projectSpec(.decode, false));
    const dense = try alloc.alloc(f32, k_dim * n_dim);
    defer alloc.free(dense);
    const want_all = try alloc.alloc(f32, max_rows * n_dim);
    defer alloc.free(want_all);
    const desc_data = try alloc.alloc(u32, max_rows * 4);
    defer alloc.free(desc_data);

    for (test_rates) |rate| {
        const w_words = rate / 2;
        const tiles_total = (n_dim / 16) * (k_dim / 16);
        const trellis_data = try alloc.alloc(u16, tiles_total * rate);
        defer alloc.free(trellis_data);
        for (trellis_data, 0..) |*v, i| v.* = @truncate((i + rate * 7) * 0x17bd + 0x55aa);
        const trellis_arr = try api.newData(trellis_data.ptr, &.{@intCast(trellis_data.len)}, .uint16);
        defer api.free(trellis_arr);

        for (0..n_dim / 16) |o| {
            for (0..k_dim / 16) |ki| {
                const start = ((o / 2 * (k_dim / 16) + ki) * 2 + o % 2) * rate;
                var tile: [256]u16 = undefined;
                for (0..128) |j| {
                    const pair = decodePair(trellis_data[start..][0..rate], j);
                    for (pair, 0..) |w, i| tile[perm[2 * j + i]] = w;
                }
                for (tile, 0..) |w, p| {
                    dense[(ki * 16 + p / 16) * n_dim + (o * 16 + p % 16)] = format.f16BitsToF32(w);
                }
            }
        }

        // Precompute reference matmul want_all[r, c] once per rate instead of repeating for every count & DOWN arm.
        for (0..max_rows) |r| {
            const x_row = x_f[r * k_dim ..][0..k_dim];
            const out_row = want_all[r * n_dim ..][0..n_dim];
            @memset(out_row, 0);
            for (0..k_dim) |ki| {
                const xv = x_row[ki];
                const d_row = dense[ki * n_dim ..][0..n_dim];
                for (out_row, d_row) |*dst, dv| dst.* += xv * dv;
            }
        }

        const packed_desc: u32 = w_words - 1;
        for (0..max_rows) |r| {
            desc_data[r * 4 + 0] = @intCast(n_dim);
            desc_data[r * 4 + 1] = 0;
            desc_data[r * 4 + 2] = packed_desc;
            desc_data[r * 4 + 3] = packed_desc;
        }
        const desc_arr = try api.newData(desc_data.ptr, &.{ max_rows, 4 }, .uint32);
        defer api.free(desc_arr);

        for ([_]c_int{ 4, 8, 16 }) |nsg| {
            const grid_x: c_int = @as(c_int, @intCast(@divTrunc(n_dim + 31, 32))) * (32 * nsg);
            // Verify SINGLE=true (M=1 fast path) matches FP32 reference and is 0-ULP identical to SINGLE=false.
            var single_row: [n_dim]f32 = undefined;
            inline for (.{ false, true }) |down| {
                const win_one = [_]u32{ 0, 0, 1 };
                const win_one_arr = try api.newData(&win_one, &.{ 1, 3 }, .uint32);
                defer api.free(win_one_arr);
                var cfg_s: api.KernelConfig = .{
                    .grid = .{ grid_x, 1, 1 },
                    .group = .{ 32 * nsg, 1, 1 },
                };
                try cfg_s.addTemplate("DOWN", .{ .boolean = down });
                try cfg_s.addTemplate("SINGLE", .{ .boolean = true });
                try cfg_s.addTemplate("NSG", .{ .int = nsg });
                try cfg_s.addOutput(&.{ max_rows, n_dim }, .float32);
                const out_s = try api.launch1(k_dec, &.{ x_arr, trellis_arr, desc_arr, order_arr, win_one_arr }, &cfg_s);
                defer api.free(out_s);
                const got_s = try api.data(f32, out_s);
                for (want_all[0..n_dim], got_s[0..n_dim]) |want, actual| {
                    try std.testing.expect(std.math.isFinite(actual));
                    try std.testing.expectApproxEqAbs(want, actual, 1e-4 * @max(@as(f32, 1.0), @abs(want)));
                }
                if (!down) @memcpy(&single_row, got_s[0..n_dim]);
            }

            for (counts) |cnt| {
                const win_data = [_]u32{ 0, 0, @intCast(cnt) };
                const win_arr = try api.newData(&win_data, &.{ 1, 3 }, .uint32);
                defer api.free(win_arr);

                inline for (.{ false, true }) |down| {
                    var cfg: api.KernelConfig = .{
                        .grid = .{ grid_x, 1, 1 },
                        .group = .{ 32 * nsg, 1, 1 },
                    };
                    try cfg.addTemplate("DOWN", .{ .boolean = down });
                    try cfg.addTemplate("SINGLE", .{ .boolean = false });
                    try cfg.addTemplate("NSG", .{ .int = nsg });
                    try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
                    const out = try api.launch1(k_dec, &.{ x_arr, trellis_arr, desc_arr, order_arr, win_arr }, &cfg);
                    defer api.free(out);
                    const got = try api.data(f32, out);

                    for (0..cnt) |r| {
                        const out_r = if (down) order_data[r] else r;
                        const want_row = want_all[r * n_dim ..][0..n_dim];
                        const got_row = got[out_r * n_dim ..][0..n_dim];
                        for (want_row, got_row) |want, actual| {
                            try std.testing.expect(std.math.isFinite(actual));
                            try std.testing.expectApproxEqAbs(want, actual, 1e-4 * @max(@as(f32, 1.0), @abs(want)));
                        }
                        if (r == 0) try std.testing.expectEqualSlices(f32, &single_row, got_row);
                    }
                }
            }
        }
    }
}

test "M5 PAIR1 compact staging and split finish registration" {
    for (comptime [_]custom.KernelSpec{ single_up, single_down, projectSpec(.int8, true), stageSpec(true, .int8), finish_spec }) |wanted| {
        var count: usize = 0;
        for (specs) |spec| {
            if (!std.mem.eql(u8, spec.name, wanted.name)) continue;
            count += 1;
            if (std.mem.eql(u8, spec.name, finish_spec.name)) {
                try std.testing.expectEqual(2, spec.params.len);
                try std.testing.expectEqualStrings("SPLIT", spec.params[1].name);
                try std.testing.expectEqual(.fc_bool, spec.params[1].kind);
            } else if (std.mem.eql(u8, spec.name, "sushi_m5_p1_mid_int8")) {
                try std.testing.expectEqual(.float32, spec.inputs[0].ty.fixed);
                try std.testing.expectEqual(2, spec.outputs.len);
                try std.testing.expectEqual(.int8, spec.outputs[0].ty.fixed);
                try std.testing.expectEqual(.float32, spec.outputs[1].ty.fixed);
            } else {
                try std.testing.expectEqual(.int8, spec.inputs[0].ty.fixed);
                try std.testing.expectEqual(.float32, spec.inputs[1].ty.fixed);
            }
        }
        try std.testing.expectEqual(1, count);
    }
}

test "M5 PAIR1 zero-shuffle NAX INT8 loader matches decodePair and int8WeightScale bit-exact across all 21 rates and 32 lanes" {
    try std.testing.expect(!splitK(.int8, 512, 256));
    try std.testing.expect(!splitK(.int8, 513, 7168));
    try std.testing.expect(!splitK(.matrix, 30, 7168));
    try std.testing.expect(!splitK(.decode, 1, 7168));

    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 37) * 0x9e37 +% 0x1357);
    for (rates) |n| {
        const w: u32 = n / 2;
        const raw = std.mem.sliceAsBytes(words[0..n]);
        const rate: format.Rate = .{ .n = n };
        const p = format.pair1Pair(rate).?;
        const scale = format.int8WeightScale(.{ .codebook = .pair1 }, rate).?;
        const inv_h: f16 = @bitCast(scale.inv_sw_h_bits);
        const bias_folded: f16 = 0.375;
        const bias_scaled: f16 = 1536.0;

        for (0..32) |lane| {
            const l: u32 = @intCast(lane);
            const b: u32 = (l >> 3) & 1;
            const group: u32 = ((l & 16) >> 1) + (l & 7);
            const j: u32 = group * 8 + b;
            const end: u32 = ((j + 7) * n) >> 3;
            const e2: u32 = ((j + 5) * n) >> 3;
            const off_last: u32 = (end - 1) >> 5;
            const off_prev: u32 = if (off_last != 0) off_last - 1 else w - 1;
            const off_prev2: u32 = if (off_prev != 0) off_prev - 1 else w - 1;
            const s: u5 = @intCast((0 -% end) & 31);
            const s2: u5 = @intCast((@as(u32, s) + w) & 31);
            const small: bool = (@as(u32, s) + w) < 32;
            const d: u5 = @intCast(end - e2);

            // Verify packed metadata fits bitfields without truncation.
            try std.testing.expect(off_last < 32 and off_prev < 32 and off_prev2 < 32 and w - 12 < 21);
            try std.testing.expect(d <= 16);

            const wl = std.mem.readInt(u32, raw[off_last * 4 ..][0..4], .little);
            const wp = std.mem.readInt(u32, raw[off_prev * 4 ..][0..4], .little);
            const w2 = std.mem.readInt(u32, raw[off_prev2 * 4 ..][0..4], .little);
            const lo: u32 = (wl >> s) | ((wp << (31 - s)) << 1);
            const h0: u32 = if (small) wl else wp;
            const h1: u32 = if (small) wp else w2;
            const hi: u32 = (h0 >> s2) | ((h1 << (31 - s2)) << 1);

            const got_cws = [4]u16{
                @truncate(hi >> d),
                @truncate(hi),
                @truncate(lo >> d),
                @truncate(lo),
            };
            const want_cws = [4]u16{
                @truncate(pairWindow(words[0..n], j)),
                @truncate(pairWindow(words[0..n], j + 2)),
                @truncate(pairWindow(words[0..n], j + 4)),
                @truncate(pairWindow(words[0..n], j + 6)),
            };
            try std.testing.expectEqualSlices(u16, &want_cws, &got_cws);

            // Verify folded-4096 bias (0.375h) produces bit-identical int8 bytes vs *4096.h + 1536.h.
            for (got_cws) |cw| {
                const pair_bits = format.decodePair(cw, p);
                const prod = @as(u32, cw) *% p.mult;
                const rot_p = std.math.rotl(u32, prod, p.rot);
                const m0_v = prod & p.mask0;
                const m1_v = rot_p & p.mask1;
                const raw0: f16 = @as(f16, @bitCast(@as(u16, @truncate(m0_v)))) + @as(f16, @bitCast(@as(u16, @truncate(m0_v >> 16))));
                const raw1: f16 = @as(f16, @bitCast(@as(u16, @truncate(m1_v)))) + @as(f16, @bitCast(@as(u16, @truncate(m1_v >> 16))));
                for ([2]f16{ raw0, raw1 }, pair_bits) |raw_h, scaled_bits| {
                    const scaled_h: f16 = @bitCast(scaled_bits);
                    const q_folded: u16 = @bitCast(@mulAdd(f16, raw_h, inv_h, bias_folded));
                    const q_scaled: u16 = @bitCast(@mulAdd(f16, scaled_h, inv_h, bias_scaled));
                    try std.testing.expectEqual(@as(u8, @truncate(q_scaled)), @as(u8, @truncate(q_folded)));
                }
            }
        }
    }
}

test "M5 PAIR1 BM=128 TG and KPAR=4/8 INT8 NAX GPU parity across ragged counts 1..144 and rates 24..64" {
    try api.requireGpu();
    if (!@import("sushi_device").current().has(.matrix_g17)) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const k_dim: usize = 256;
    const n_dim: usize = 128;
    const max_rows: usize = 144;
    const tg_counts = [_]usize{ 1, 8, 9, 16, 17, 64, 65, 96, 128, 129, 144 };
    const kpar_counts = [_]usize{ 1, 7, 8, 9, 16 };

    const x_i8 = try alloc.alloc(i8, max_rows * k_dim);
    defer alloc.free(x_i8);
    const xs = try alloc.alloc(f32, max_rows * (k_dim / 128));
    defer alloc.free(xs);
    for (0..max_rows) |r| {
        for (0..k_dim) |c| {
            const val: i32 = @as(i32, @intCast((r * 29 + c * 17) % 121)) - 60;
            x_i8[r * k_dim + c] = @intCast(val);
        }
        // Include a negative (2^64-lifted tiny-block) scale on row 0 block 1 to verify tiny-block accuracy.
        xs[r * 2 + 0] = 0.0125 + @as(f32, @floatFromInt(r % 7)) * 0.002;
        xs[r * 2 + 1] = if (r == 0) -0.005 else (0.01 + @as(f32, @floatFromInt(r % 5)) * 0.003);
    }
    const x_arr = try api.newData(x_i8.ptr, &.{ max_rows, k_dim }, .int8);
    defer api.free(x_arr);
    const xs_arr = try api.newData(xs.ptr, &.{ max_rows, k_dim / 128 }, .float32);
    defer api.free(xs_arr);

    var order_data: [max_rows]u32 = undefined;
    for (0..max_rows) |r| order_data[r] = @intCast(max_rows - 1 - r);
    const order_arr = try api.newData(&order_data, &.{max_rows}, .uint32);
    defer api.free(order_arr);

    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);

    const k_tg_up = try kernel(projectSpec(.int8, false));
    const k_tg_dn = try kernel(projectSpec(.int8, true));
    const k_kp_up = try kernel(single_up);
    const k_kp_dn = try kernel(single_down);

    const dense_q = try alloc.alloc(f32, k_dim * n_dim);
    defer alloc.free(dense_q);
    const want_all = try alloc.alloc(f32, max_rows * n_dim);
    defer alloc.free(want_all);
    const desc_data = try alloc.alloc(u32, max_rows * 4);
    defer alloc.free(desc_data);

    for (rates) |rate| {
        const w_words = rate / 2;
        const scale = format.int8WeightScale(.{ .codebook = .pair1 }, .{ .n = rate }).?;
        const inv_h: f16 = @bitCast(scale.inv_sw_h_bits);
        const sw: f32 = 1.0 / @as(f32, @floatCast(inv_h));
        const tiles_total = (n_dim / 16) * (k_dim / 16);
        const trellis_data = try alloc.alloc(u16, tiles_total * rate);
        defer alloc.free(trellis_data);
        for (trellis_data, 0..) |*v, i| v.* = @truncate((i + rate * 11) * 0x17bd +% 0x3c5a);
        const trellis_arr = try api.newData(trellis_data.ptr, &.{@intCast(trellis_data.len)}, .uint16);
        defer api.free(trellis_arr);

        // Reference quantized weights matching NAX int8 quantization.
        for (0..n_dim / 16) |o| {
            for (0..k_dim / 16) |ki| {
                const start = ((o / 2 * (k_dim / 16) + ki) * 2 + o % 2) * rate;
                var tile: [256]u16 = undefined;
                for (0..128) |j| {
                    const pair = decodePair(trellis_data[start..][0..rate], j);
                    for (pair, 0..) |w_bits, i| tile[perm[2 * j + i]] = w_bits;
                }
                for (tile, 0..) |w_bits, p_idx| {
                    const w_h: f16 = @bitCast(w_bits);
                    const q_bits: u16 = @bitCast(@mulAdd(f16, w_h, inv_h, @as(f16, 1536.0)));
                    const q_i8: i8 = @bitCast(@as(u8, @truncate(q_bits)));
                    dense_q[(ki * 16 + p_idx / 16) * n_dim + (o * 16 + p_idx % 16)] = @as(f32, @floatFromInt(q_i8));
                }
            }
        }

        for (0..max_rows) |r| {
            const out_row = want_all[r * n_dim ..][0..n_dim];
            @memset(out_row, 0);
            for (0..k_dim / 128) |kb| {
                const s_raw = xs[r * 2 + kb];
                const eff_s = if (s_raw < 0) (-s_raw) * @as(f32, 0x1p-64) else s_raw;
                for (0..128) |dk| {
                    const ki = kb * 128 + dk;
                    const xv: f32 = @floatFromInt(x_i8[r * k_dim + ki]);
                    const d_row = dense_q[ki * n_dim ..][0..n_dim];
                    for (out_row, d_row) |*dst, dv| dst.* += xv * dv * eff_s;
                }
            }
            for (out_row) |*dst| dst.* *= sw;
        }

        const packed_desc: u32 = w_words - 1;
        for (0..max_rows) |r| {
            desc_data[r * 4 + 0] = @intCast(n_dim);
            desc_data[r * 4 + 1] = 0;
            desc_data[r * 4 + 2] = packed_desc;
            desc_data[r * 4 + 3] = packed_desc;
        }
        const desc_arr = try api.newData(desc_data.ptr, &.{ max_rows, 4 }, .uint32);
        defer api.free(desc_arr);

        // Verify BM=128 8-SG TG kernel (up + down, col_tile fast / win slow) across ragged window counts 1..144
        // including strided output pitch (alloc_n = 256 > n_dim = 128) for canonical pool reuse.
        for (tg_counts) |cnt| {
            const nwin: usize = (cnt + 127) / 128;
            var win_data: [6]u32 = @splat(0);
            for (0..nwin) |wi| {
                win_data[wi * 3 + 0] = 0;
                win_data[wi * 3 + 1] = @intCast(wi * 128);
                win_data[wi * 3 + 2] = @intCast(@min(@as(usize, 128), cnt - wi * 128));
            }
            const win_arr = try api.newData(&win_data, &.{ @intCast(nwin), 3 }, .uint32);
            defer api.free(win_arr);

            inline for (.{ false, true }) |down| {
                if (down and n_dim != k_dim) continue;
                const out_stride: usize = if (!down and cnt == 144) 256 else n_dim;
                var cfg: api.KernelConfig = .{
                    .grid = .{ @intCast((out_stride / 32) * 256), @intCast(nwin), 1 },
                    .group = .{ 256, 1, 1 },
                };
                try cfg.addTemplate("DOWN", .{ .boolean = down });
                try cfg.addOutput(&.{ max_rows, @intCast(out_stride) }, .float32);
                const out = try api.launch1(if (down) k_tg_dn else k_tg_up, &.{ x_arr, xs_arr, trellis_arr, desc_arr, order_arr, win_arr }, &cfg);
                defer api.free(out);
                const got = try api.data(f32, out);
                for (0..cnt) |r| {
                    const out_r = if (down) order_data[r] else r;
                    for (want_all[r * n_dim ..][0..n_dim], got[out_r * out_stride ..][0..n_dim]) |want, actual| {
                        try std.testing.expect(std.math.isFinite(actual));
                        try std.testing.expectApproxEqAbs(want, actual, 1e-3 * @max(@as(f32, 1.0), @abs(want)));
                    }
                }
            }
        }

        // Verify KPAR=4 (single_up) and KPAR=8 (single_down, H=k_dim) across counts 1..16.
        for (0..max_rows) |r| desc_data[r * 4 + 0] = @intCast(k_dim);
        const desc_dn_arr = try api.newData(desc_data.ptr, &.{ max_rows, 4 }, .uint32);
        defer api.free(desc_dn_arr);
        for (kpar_counts) |cnt| {
            const win_data = [_]u32{ 0, 0, @intCast(cnt) };
            const win_arr = try api.newData(&win_data, &.{ 1, 3 }, .uint32);
            defer api.free(win_arr);
            inline for (.{ false, true }) |down| {
                const grp: c_int = if (down) 256 else 128;
                var cfg: api.KernelConfig = .{
                    .grid = .{ @as(c_int, @intCast(n_dim / 32)) * grp, 1, 1 },
                    .group = .{ grp, 1, 1 },
                };
                try cfg.addTemplate("DOWN", .{ .boolean = down });
                try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
                const out = try api.launch1(
                    if (down) k_kp_dn else k_kp_up,
                    &.{ x_arr, xs_arr, trellis_arr, if (down) desc_dn_arr else desc_arr, order_arr, win_arr },
                    &cfg,
                );
                defer api.free(out);
                const got = try api.data(f32, out);
                for (0..cnt) |r| {
                    const out_r = if (down) order_data[r] else r;
                    for (want_all[r * n_dim ..][0..n_dim], got[out_r * n_dim ..][0..n_dim]) |want, actual| {
                        try std.testing.expect(std.math.isFinite(actual));
                        try std.testing.expectApproxEqAbs(want, actual, 1e-3 * @max(@as(f32, 1.0), @abs(want)));
                    }
                }
            }
        }
        // Also verify BM=128 8-SG TG DOWN=true (H=k_dim) on cnt=144 (two windows: 128 + 16).
        {
            const win_data = [_]u32{ 0, 0, 128, 0, 128, 16 };
            const win_arr = try api.newData(&win_data, &.{ 2, 3 }, .uint32);
            defer api.free(win_arr);
            var cfg: api.KernelConfig = .{
                .grid = .{ @intCast((n_dim / 32) * 256), 2, 1 },
                .group = .{ 256, 1, 1 },
            };
            try cfg.addTemplate("DOWN", .{ .boolean = true });
            try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
            const out = try api.launch1(k_tg_dn, &.{ x_arr, xs_arr, trellis_arr, desc_dn_arr, order_arr, win_arr }, &cfg);
            defer api.free(out);
            const got = try api.data(f32, out);
            for (0..max_rows) |r| {
                const out_r = order_data[r];
                for (want_all[r * n_dim ..][0..n_dim], got[out_r * n_dim ..][0..n_dim]) |want, actual| {
                    try std.testing.expect(std.math.isFinite(actual));
                    try std.testing.expectApproxEqAbs(want, actual, 1e-3 * @max(@as(f32, 1.0), @abs(want)));
                }
            }
        }
    }
}

test "M5 PAIR1 Flash bank prefix and byte counts cover the last expert" {
    const t = std.testing;
    const tiles = 7168 * 1536 / 256;
    for ([_]u32{ 52, 64 }, [_]u32{ 44, 64 }) |up, down| {
        var layout = Layout{ .width = 1536 };
        try layout.append(512, 7168, up, down);
        const tag = layout.entries[511].prefix(511);
        try t.expectEqual(511, tag[0] & 511);
        try t.expectEqual(7168, ((tag[0] >> 9) & 63) * 128);
        try t.expectEqual(511 * 7168, (tag[0] >> 15) * 128);
        try t.expectEqual(512 * 7168, layout.signs);
        for (tag[1..], [_]u32{ up, down }, [_]u32{ layout.up_words, layout.down_words }) |packed_word, n, words| {
            try t.expectEqual(n, ((packed_word & 31) + 1) * 2);
            try t.expectEqual(511 * tiles * (n / 2), packed_word & ~@as(u32, 31));
            try t.expectEqual(512 * tiles * (n / 2), words);
            try t.expect(words * 2 <= std.math.maxInt(i32));
        }
        try t.expect(@as(u64, layout.up_words) * 4 > std.math.maxInt(i32));
    }
    var bank = Layout{ .width = 1536 };
    for (0..21) |i| {
        const n: u32 = @intCast(24 + i * 2);
        try bank.append(1, 128, n, 88 - n);
    }
    for ([_]u32{ 22, 43, 66 }) |n| try expectError(error.InvalidWeightShape, bank.append(1, 128, 32, n));
}
