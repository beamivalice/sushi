//! Ragged MXFP4 routed experts. The loader owns all bank buffers.
//! Weight offsets count 16-byte units. W1 rows have L/2 bytes, W2 rows H_e/2.
//! Only the routed scratch has padding. Both sorted paths scatter W2 into
//! token/rank order before the same FP32 reduction as decode.
const std = @import("std");
const api = @import("../tensor/api.zig");
const mxfp4_nax = @import("mistral5_mxfp4_nax.zig");
const Arr = api.Arr;

/// ws1_offs and ws2_offs are byte offsets into raw or codes. Escape ranges are a CSR prefix [E+1],
/// with strictly increasing expert-local flat scale indices per range.
/// Bind one dummy element for empty payloads. Raw and packed bytes may alias.
/// LUT is [E,4], row_off is [E], and FoR starts each row at a byte boundary.
pub const Scales = struct {
    raw: Arr,
    codes: Arr,
    scale_mode: Arr,
    lut: Arr,
    row_base: Arr,
    row_off: Arr,
    esc_off: Arr,
    esc_idx: Arr,
    esc_val: Arr,
};

/// Loader validates H in 32..7168 (step 32), offsets, scale streams and
/// escape coverage. `max_h` is the largest live width in this bank; when `canonical_h` is
/// set (`>= max_h`, `<= 7168`, multiple of 32), scratch tensors and `PITCH` share one
/// model-wide pitch across MoE layers (eliminating per-layer pool-class misses) while `grid.x`
/// still tiles strictly over `max_h`.
pub const RaggedBank = struct {
    max_h: c_int,
    canonical_h: c_int = 0,
    expert_h: Arr,
    w1_data: Arr,
    w2_data: Arr,
    w1_offs16: Arr,
    w2_offs16: Arr,
    ws1_offs: Arr,
    ws2_offs: Arr,
    ws1: Scales,
    ws2: Scales,

    pub fn hiddenPitch(self: RaggedBank) c_int {
        if (self.canonical_h >= self.max_h and self.canonical_h <= 7168 and @rem(self.canonical_h, 32) == 0) {
            return self.canonical_h;
        }
        return self.max_h;
    }
};

const mlp = @import("mistral5_mlp.zig");
const kernel = mlp.kernel;
const msl = @import("msl.zig").lossless;
const decoder_header = msl.decoder_header;
const bank_inputs = msl.bank_inputs;
pub const scale_header = msl.scale_header;
pub const fp4_header = msl.fp4_header;
pub const decodeBody = msl.decodeBody;
pub const decode_source = msl.decode_source;
pub const quant_source = msl.quant_source;
pub const sort_source = msl.sort_source;
pub const nax_source = msl.nax_source;
pub const mix_source = msl.mix_source;
pub const smat_source = msl.smat_source;
pub const specs = msl.specs;

fn groupSmall(ids: Arr, count: c_int, experts: c_int) !Arr {
    std.debug.assert(count > 0 and count <= 512);
    const threads = @divTrunc(count + 31, 32) * 32;
    var cfg: api.KernelConfig = .{ .grid = .{ threads, 1, 1 }, .group = .{ threads, 1, 1 } };
    try cfg.addTemplate("EXPERTS", .{ .int = experts });
    try cfg.addOutput(&.{ count, 6 }, .uint32);
    return api.launch1(try kernel(specs[6]), &.{ids}, &cfg);
}

fn check(a: Arr, dt: api.Dtype, n: usize) !void {
    if (api.dtype(a) != dt or api.size(a) != n) return error.TensorShape;
}

fn validateBank(bank: RaggedBank, e: usize, l: usize) !void {
    if (bank.max_h < 32 or bank.max_h > 7168 or @rem(bank.max_h, 32) != 0) return error.TensorShape;
    if (bank.canonical_h != 0 and (bank.canonical_h < bank.max_h or bank.canonical_h > 7168 or @rem(bank.canonical_h, 32) != 0))
        return error.TensorShape;
    for ([_]Arr{ bank.expert_h, bank.w1_offs16, bank.w2_offs16, bank.ws1_offs, bank.ws2_offs }) |a| try check(a, .uint32, e);
    for ([_]Arr{ bank.w1_data, bank.w2_data }) |a| {
        if (api.dtype(a) != .uint8 or api.size(a) < e * l * 16 or api.size(a) % 16 != 0) return error.TensorShape;
    }
    for ([_]Scales{ bank.ws1, bank.ws2 }) |s| {
        try check(s.scale_mode, .uint8, e);
        try check(s.lut, .uint8, 4 * e);
        try check(s.row_off, .uint32, e);
        try check(s.esc_off, .uint32, e + 1);
        try check(s.esc_idx, .uint32, api.size(s.esc_val));
        for ([_]Arr{ s.raw, s.codes, s.row_base, s.esc_val }) |a| {
            if (api.dtype(a) != .uint8 or api.size(a) == 0) return error.TensorShape;
        }
    }
}

/// Launch config for `m5_mxfp4_ragged_nax_i8_gemm`: both resident sorted `Plan` and
/// streamed short-wave callers must share its 4-SG, 128-thread threadgroup geometry.
pub fn naxGemmConfig(up: bool, l: c_int, pitch: c_int, n_work: c_int, out_n: c_int, rows: c_int, windows: c_int, topk: c_int, limit: f32) !api.KernelConfig {
    const threads: c_int = 128;
    const tile: c_int = 64;
    var cfg: api.KernelConfig = .{ .grid = .{ @divTrunc(n_work + tile - 1, tile) * threads, windows, 1 }, .group = .{ threads, 1, 1 } };
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("FUSE_ACT", .{ .boolean = up });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(limit) });
    try cfg.addTemplate("L", .{ .int = l });
    try cfg.addTemplate("PITCH", .{ .int = pitch });
    try mxfp4_nax.addNaxOutputs(&cfg, up, rows, out_n);
    return cfg;
}

const Plan = struct {
    bank: RaggedBank,
    ids: Arr,
    l: c_int,
    topk: c_int,
    rows: c_int,
    limit: f32,
    groups: ?Arr = null,
    routes: ?[2]Arr = null,

    fn buffers(p: Plan, up: bool) [bank_inputs.len]Arr {
        const b = p.bank;
        const s = if (up) b.ws1 else b.ws2;
        return .{ b.expert_h, if (up) b.w1_data else b.w2_data, if (up) b.w1_offs16 else b.w2_offs16, if (up) b.ws1_offs else b.ws2_offs, s.raw, s.codes, s.scale_mode, s.lut, s.row_base, s.row_off, s.esc_off, s.esc_idx, s.esc_val };
    }

    fn decodeLanes(p: Plan, up: bool) c_int {
        if (!up) return 16;
        const blocks = @divExact(p.l, 32);
        return if (@rem(blocks, 16) != 0 and @rem(blocks, 8) == 0) 8 else 16;
    }

    fn gridConfig(p: Plan, up: bool, nax: bool, y: c_int) !api.KernelConfig {
        const pitch = p.bank.hiddenPitch();
        const n_work = if (up) p.bank.max_h else p.l;
        const out_n = if (up) pitch else p.l;
        if (nax) return naxGemmConfig(up, p.l, pitch, n_work, out_n, p.rows, y, p.topk, p.limit);
        const threads: c_int = if (p.routes != null) 256 else 64;
        const tile: c_int = if (p.routes != null) 64 else @divExact(128, p.decodeLanes(up));
        var cfg: api.KernelConfig = .{ .grid = .{ @divTrunc(n_work + tile - 1, tile) * threads, y, 1 }, .group = .{ threads, 1, 1 } };
        try cfg.addTemplate("TOPK", .{ .int = p.topk });
        try cfg.addTemplate("FUSE_ACT", .{ .boolean = up });
        try cfg.addTemplate("CLAMP", .{ .int = @bitCast(p.limit) });
        try cfg.addTemplate("L", .{ .int = p.l });
        try cfg.addTemplate("PITCH", .{ .int = pitch });
        try cfg.addOutput(&.{ p.rows, out_n }, .float32);
        return cfg;
    }

    fn config(p: Plan, up: bool, nax: bool) !api.KernelConfig {
        const y = if (p.routes) |r| api.getShape(r[1])[0] else p.rows;
        return p.gridConfig(up, nax, y);
    }

    fn project(p: Plan, x: Arr, up: bool) !Arr {
        var cfg = try p.config(up, false);
        const args = p.buffers(up) ++ .{x};
        if (p.routes) |r| return api.launch1(try kernel(specs[2]), &(args ++ r), &cfg);
        // K and PITCH are multiples of 32 elements (>=64B for BF16), so every row shares element 0's mod-16 alignment.
        const act_aligned16 = if (api.engine.byteOffset(x)) |off| off % 16 == 0 else false;
        try cfg.addTemplate("ACT_ALIGNED16", .{ .boolean = act_aligned16 });
        try cfg.addTemplate("LANES", .{ .int = p.decodeLanes(up) });
        if (p.groups) |g| return api.launch1(try kernel(specs[7]), &(args ++ .{g}), &cfg);
        return api.launch1(try kernel(specs[0]), &(args ++ .{p.ids}), &cfg);
    }

    fn int8Project(p: Plan, x: Arr, xs: Arr, up: bool) ![3]Arr {
        var cfg = try p.config(up, true);
        return api.launch3(try kernel(specs[1]), &(p.buffers(up) ++ .{ x, xs } ++ p.routes.?), &cfg);
    }

    fn int8Pairs(p: Plan, x: Arr) !Arr {
        const hidden = blk: {
            const q = try mxfp4_nax.quantActI8(specs[3], x);
            defer for (q) |v| api.free(v);
            break :blk try p.int8Project(q[0], q[1], true);
        };
        defer for (hidden) |v| api.free(v);
        const out = try p.int8Project(hidden[0], hidden[1], false);
        api.free(out[0]);
        api.free(out[1]);
        return out[2];
    }
};

pub const nax_min_rows = 25;

// Decide on the original batch before streaming partitions its routes.
pub fn needsSort(rows: usize, pairs: usize, threshold: usize) bool {
    return rows >= threshold or pairs > 512;
}

fn parseNaxMinRows(raw: ?[]const u8) c_int {
    const rows = std.fmt.parseInt(c_int, raw orelse return nax_min_rows, 10) catch return nax_min_rows;
    return std.math.clamp(rows, 8, 64);
}

pub fn naxMinRows() c_int {
    const Cache = struct {
        // Zero is unset, -1 reserves initialization for the first caller.
        var rows = std.atomic.Value(c_int).init(0);
    };
    const cached = Cache.rows.load(.acquire);
    if (cached > 0) return cached;
    if (Cache.rows.cmpxchgStrong(0, -1, .acquire, .acquire) == null) {
        const raw = std.c.getenv("SUSHI_M5_NAX_MIN_ROWS");
        const rows = parseNaxMinRows(if (raw) |v| std.mem.span(v) else null);
        Cache.rows.store(rows, .release);
        return rows;
    }
    while (Cache.rows.load(.acquire) < 0) std.atomic.spinLoopHint();
    return Cache.rows.load(.acquire);
}

/// [T,L] f32 or BF16, router IDs and weights [T,top_k]. Returns the
/// deterministic FP32 mix before latent BF16 rounding and RMS norm.
pub fn forwardRagged(latent: Arr, ids: Arr, weights: Arr, bank: RaggedBank, clamp_scale: f32) !Arr {
    const pairs = try forwardRaggedPairs(latent, ids, weights, bank, clamp_scale);
    defer api.free(pairs);
    return mxfp4_nax.mixPairs(specs[5], pairs, weights);
}

/// All projection paths scatter FP32 rows in router order [T * top_k, L].
pub fn forwardRaggedPairs(latent: Arr, ids: Arr, weights: Arr, bank: RaggedBank, clamp_scale: f32) !Arr {
    const dims = api.getShape(latent);
    const shape = api.getShape(ids);
    if (dims.len != 2 or shape.len != 2 or dims[0] <= 0 or dims[0] != shape[0]) return error.TensorShape;
    const t = dims[0];
    const l = dims[1];
    const topk = shape[1];
    const e = api.size(bank.expert_h);
    if (e == 0 or e > 512 or topk <= 0 or topk > 16 or topk > e) return error.TensorShape;
    if (l <= 0 or l > 2048 or @rem(l, 32) != 0 or t > @divTrunc(std.math.maxInt(c_int), l)) return error.TensorShape;
    if (!(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    if (api.dtype(latent) != .float32 and api.dtype(latent) != .bfloat16) return error.TensorShape;
    if (api.dtype(ids) != .uint32 or api.dtype(weights) != .float32 or !std.mem.eql(c_int, shape, api.getShape(weights))) return error.TensorShape;
    try validateBank(bank, e, @intCast(l));
    const count = t * topk;
    var p = Plan{ .bank = bank, .ids = ids, .l = l, .topk = topk, .rows = count, .limit = clamp_scale };
    const sorted = needsSort(@intCast(t), @intCast(count), @intCast(naxMinRows()));
    if (t >= 2 and !sorted) p.groups = try groupSmall(ids, count, @intCast(e));
    defer if (p.groups) |g| api.free(g);
    const nax = sorted and @import("sushi_device").current().has(.matrix_g17);
    if (sorted) p.routes = try mxfp4_nax.sortRoutes(specs[4], ids, @intCast(e));
    defer if (p.routes) |r| {
        for (r) |v| api.free(v);
    };
    if (nax) return p.int8Pairs(latent);
    const h = if (p.routes != null) blk: {
        const x = try api.astype(latent, .float32);
        defer api.free(x);
        break :blk try p.project(x, true);
    } else try p.project(latent, true);
    defer api.free(h);
    return p.project(h, false);
}

const CpuScales = struct {
    cols: usize = 4,
    bytes: []const u8,
    base: usize,
    mode: u8,
    table: []const u8,
    rows: []const u8,
    keys: []const u32,
    values: []const u8,
    start: usize,
    end: usize,

    fn read(s: CpuScales, row: usize, idx: usize) u8 {
        if (s.mode == 0) return s.bytes[s.base + idx];
        const j = if (s.mode == 2) row * ((s.cols + 3) / 4) * 4 + idx % s.cols else idx;
        const code = (s.bytes[s.base + j / 4] >> @intCast(2 * (j % 4))) & 3;
        if (code != 3) return if (s.mode == 1) s.table[code] else s.rows[row] + code;
        var lo = s.start;
        var hi = s.end;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (s.keys[mid] < idx) lo = mid + 1 else hi = mid;
        }
        std.debug.assert(lo < s.end and s.keys[lo] == idx);
        return s.values[lo];
    }
};

test "ragged UE8M0 raw, LUT and row FoR preserve bytes and expert-local escapes" {
    var data: [257]u8 = undefined;
    for (data[1..], 0..) |*v, i| v.* = @intCast(i);
    var s = CpuScales{ .bytes = &data, .base = 1, .mode = 0, .table = &.{ 120, 127, 134, 0 }, .rows = &.{ 0, 252 }, .keys = &.{ 99, 0, 3, 7, 0 }, .values = &.{ 55, 254, 0, 131, 44 }, .start = 1, .end = 4 };
    for (0..256) |i| try std.testing.expectEqual(@as(u8, @intCast(i)), s.read(0, i));
    data[1] = 0b11_10_01_11;
    data[2] = 0b11_01_00_10;
    s.mode = 1;
    for ([_]u8{ 254, 127, 134, 0, 134, 120, 127, 131 }, 0..) |v, i| try std.testing.expectEqual(v, s.read(i / 4, i));
    s.mode = 2;
    s.cols = 3;
    data[1] = 0b00_10_01_11;
    data[2] = 0b00_01_00_11;
    for ([_]u8{ 254, 1, 2, 0, 252, 253 }, 0..) |v, i| try std.testing.expectEqual(v, s.read(i / 3, i));
    s.cols = 4;
    data[1] = 0b11_10_01_11;
    data[2] = 0b11_01_00_10;
    for ([_]u8{ 254, 1, 2, 0, 254, 252, 253, 131 }, 0..) |v, i| try std.testing.expectEqual(v, s.read(i / 4, i));
}

const Block = mxfp4_nax.Block;
const scale = mxfp4_nax.scale;
const decode = mxfp4_nax.decode;
const quant = mxfp4_nax.quant;
const dot = mxfp4_nax.dot;
const bf = mlp.bf;
fn activate(v: f32) f32 {
    return mlp.activationRef(v, true);
}
fn simdDot(x: []const f32, w: []const u8, s: []const u8) f32 {
    var lanes: [32]f32 = @splat(0);
    for (w, 0..) |byte, i| {
        const sw = scale(s[i / 16]);
        const lane = &lanes[i % 32];
        lane.* = @mulAdd(f32, decode(byte & 15) * sw, x[i * 2], lane.*);
        lane.* = @mulAdd(f32, decode(byte >> 4) * sw, x[i * 2 + 1], lane.*);
    }
    return reduceLanes(&lanes);
}

fn reduceLanes(lanes: *[32]f32) f32 {
    var n: usize = 16;
    while (n > 0) : (n /= 2) for (0..n) |i| {
        lanes[i] += lanes[i + n];
    };
    return lanes[0];
}

test "ragged two projections match dense dead experts and block INT8 mix" {
    const l = 128;
    const full = 7168;
    var gen = std.Random.DefaultPrng.init(1254);
    const rng = gen.random();
    var x: [l]f32 = undefined;
    for (&x) |*v| v.* = bf(rng.float(f32) * 2 - 1);
    var qx: [l / 32]Block = undefined;
    for (&qx, 0..) |*b, i| b.* = quant(x[i * 32 ..][0..32]);
    var ref: [l]f32 = @splat(0);
    var exact = ref;
    var approx = ref;
    for ([_]usize{ 32, 1792, 3584, 5376, 7168 }, 0..) |h, e| {
        var dense: [full]f32 = @splat(0);
        var hidden: [full]f32 = undefined;
        var estimated: [full]f32 = undefined;
        var qh: [full / 32]Block = undefined;
        // Insert a dead span at a SIMD iteration boundary. Its w1 rows are zero.
        const split = h / 128 * 64;
        const gap = full - h;
        for (0..h) |i| {
            var w: [l / 2]u8 = undefined;
            rng.bytes(&w);
            const base: u8 = 124 + @as(u8, @intCast(i % 2));
            const raw = [_]u8{ base, base + 1, base + 2, base };
            const s = CpuScales{ .bytes = &.{0x24}, .base = 0, .mode = 2, .rows = &.{base}, .table = &.{}, .keys = &.{}, .values = &.{}, .start = 0, .end = 0 };
            var sw: [4]u8 = undefined;
            for (&sw, 0..) |*v, j| v.* = s.read(0, j);
            dense[if (i < split) i else i + gap] = activate(simdDot(&x, &w, &raw));
            hidden[i] = activate(simdDot(&x, &w, &sw));
            estimated[i] = activate(dot(&qx, &w, &sw));
        }
        for (qh[0 .. h / 32], 0..) |*b, i| b.* = quant(estimated[i * 32 ..][0..32]);
        const weight = @as(f32, @floatFromInt(e + 1)) / 15;
        // LUT codes continue across rows, including when H=32.
        var codes: [1 + l * full / 128]u8 = @splat(0);
        const down = CpuScales{ .bytes = &codes, .base = 1, .mode = 1, .rows = &.{}, .table = &.{ 118, 119, 120, 0 }, .keys = &.{}, .values = &.{}, .start = 0, .end = 0 };
        for (0..l) |c| {
            var w: [full / 2]u8 = undefined;
            rng.bytes(&w);
            var compact: [full / 2]u8 = undefined;
            @memcpy(compact[0 .. split / 2], w[0 .. split / 2]);
            @memcpy(compact[split / 2 .. h / 2], w[(split + gap) / 2 ..]);
            var raw: [full / 32]u8 = @splat(118);
            const offset = c * (h / 32);
            for (0..h / 32) |j| {
                const code: u8 = @intCast((j + c) % 3);
                codes[1 + (offset + j) / 4] |= code << @intCast(2 * ((offset + j) % 4));
                raw[if (j < split / 32) j else j + gap / 32] = 118 + code;
            }
            var sw: [full / 32]u8 = undefined;
            for (sw[0 .. h / 32], 0..) |*v, j| v.* = down.read(c, offset + j);
            ref[c] = @mulAdd(f32, weight, simdDot(&dense, &w, &raw), ref[c]);
            exact[c] = @mulAdd(f32, weight, simdDot(hidden[0..h], compact[0 .. h / 2], sw[0 .. h / 32]), exact[c]);
            approx[c] = @mulAdd(f32, weight, dot(qh[0 .. h / 32], compact[0 .. h / 2], sw[0 .. h / 32]), approx[c]);
        }
    }
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&ref), std.mem.asBytes(&exact));
    var aa: f64 = 0;
    var bb: f64 = 0;
    var ab: f64 = 0;
    for (ref, approx) |v, w| {
        const a: f64 = v;
        const b: f64 = w;
        aa += a * a;
        bb += b * b;
        ab += a * b;
    }
    try std.testing.expect(ab / @sqrt(aa * bb) > 0.99995);
}

test "mistral5 SIMD ragged decode uses live width with padded hidden pitch" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    // The first token loses the unit within an eight-value dot before
    // cancellation. The second keeps it and checks the padded W2 stride.
    var values: [192]f32 = @splat(1);
    values[0] = 0x1p24;
    values[64] = -0x1p24;
    values[96] = 0;
    values[96 + 64] = 0;
    const x = try api.newData(&values, &.{ 2, 96 }, .float32);
    defer api.free(x);
    const ids = try api.newData(&[_]u32{ 0, 0 }, &.{ 2, 1 }, .uint32);
    defer api.free(ids);
    const weights = try api.newData(&[_]f32{ 1, 0.5 }, &.{ 2, 1 }, .float32);
    defer api.free(weights);
    const width = try api.newData(&@as(u32, 32), &.{1}, .uint32);
    defer api.free(width);
    const zero = try api.newData(&@as(u32, 0), &.{1}, .uint32);
    defer api.free(zero);
    const mode = try api.newData(&@as(u8, 0), &.{1}, .uint8);
    defer api.free(mode);
    const table = try api.newData(&@as(u32, 0), &.{4}, .uint8);
    defer api.free(table);
    const raw = try api.newData(&@as([96]u8, @splat(127)), &.{96}, .uint8);
    defer api.free(raw);
    var data: [1536]u8 = @splat(0);
    for (0..96) |i| data[i * 16] = 0x02;
    const packed_w = try api.newData(&data, &.{1536}, .uint8);
    defer api.free(packed_w);
    for (0..32) |i| {
        data[i * 48 + 1] = 0x02;
        data[i * 48 + 16] = 0;
    }
    const up_w = try api.newData(&data, &.{1536}, .uint8);
    defer api.free(up_w);
    const scales = Scales{ .raw = raw, .codes = raw, .scale_mode = mode, .lut = table, .row_base = raw, .row_off = zero, .esc_off = ids, .esc_idx = zero, .esc_val = mode };
    const bank = RaggedBank{
        .max_h = 64,
        .expert_h = width,
        .w1_data = up_w,
        .w2_data = packed_w,
        .w1_offs16 = zero,
        .w2_offs16 = zero,
        .ws1_offs = zero,
        .ws2_offs = zero,
        .ws1 = scales,
        .ws2 = scales,
    };
    // Only the window count enters the sorted grid. Reuse the two-row shape.
    const sorted = Plan{ .bank = bank, .ids = ids, .l = 96, .topk = 1, .rows = 2, .limit = 16, .routes = .{ ids, ids } };
    try std.testing.expectEqual([3]c_int{ 2 * 256, 2, 1 }, (try sorted.config(false, false)).grid);
    try std.testing.expectEqual([3]c_int{ 2 * 128, 2, 1 }, (try sorted.config(false, true)).grid);
    const y = try forwardRagged(x, ids, weights, bank, 16);
    defer api.free(y);
    for (try api.data(f32, y), 0..) |v, i| try std.testing.expectEqual(@as(f32, if (i < 96) 0 else 0.5), v);

    // Probe both ends of the third iteration in opposite SIMD halves.
    var tail_bank = bank;
    var tail_w: [32 * 768]u8 = @splat(0);
    tail_w[32 * 16] = 0x02;
    tail_w[3 * 768 + 47 * 16 + 15] = 0x40;
    tail_bank.w1_data = try api.newData(&tail_w, &.{tail_w.len}, .uint8);
    defer api.free(tail_bank.w1_data);
    tail_bank.ws1.raw = try api.newData(&@as([32 * 48]u8, @splat(127)), &.{32 * 48}, .uint8);
    defer api.free(tail_bank.ws1.raw);
    const ones = try api.newData(&@as([1536]u16, @splat(0x3f80)), &.{ 1, 1536 }, .bfloat16);
    defer api.free(ones);
    const decode_plan = Plan{ .bank = tail_bank, .ids = ids, .l = 1536, .topk = 1, .rows = 1, .limit = 16 };
    const h = try decode_plan.project(ones, true);
    defer api.free(h);
    try std.testing.expectEqualSlices(f32, &.{ activate(1), 0, 0, activate(2) }, (try api.data(f32, h))[0..4]);
}

test "mistral5 ragged decode tiles sixteen rows on K=768 W1 (LANES=8) and eight rows on W2" {
    var p = Plan{ .bank = std.mem.zeroes(RaggedBank), .ids = undefined, .l = 768, .topk = 10, .rows = 10, .limit = 16 };
    p.bank.max_h = 4096;
    try std.testing.expectEqual(@as(c_int, 8), p.decodeLanes(true));
    try std.testing.expectEqual(@as(c_int, 16), p.decodeLanes(false));
    for ([_]bool{ true, false }) |up| {
        const cfg = try p.config(up, false);
        try std.testing.expectEqual([3]c_int{ 64, 1, 1 }, cfg.group);
        try std.testing.expectEqual([3]c_int{ if (up) 256 * 64 else 96 * 64, 10, 1 }, cfg.grid);
    }
}

pub fn testFlashNonNaxRaggedTiles() !void {
    var p = Plan{ .bank = std.mem.zeroes(RaggedBank), .ids = undefined, .l = 1536, .topk = 10, .rows = 10, .limit = 16 };
    p.bank.max_h = 7168;
    for ([_]bool{ true, false }) |up| {
        const cfg = try p.config(up, false);
        try std.testing.expectEqual([3]c_int{ 64, 1, 1 }, cfg.group);
        try std.testing.expectEqual([3]c_int{ if (up) 896 * 64 else 192 * 64, 10, 1 }, cfg.grid);
    }
    // Exercise production sorted gridConfig() for both up and down projections (64 cols x 256 threads).
    var sorted = p;
    sorted.routes = .{ undefined, undefined };
    const windows_y: c_int = 7;
    for ([_]bool{ true, false }) |up| {
        const cfg = try sorted.gridConfig(up, false, windows_y);
        try std.testing.expectEqual([3]c_int{ 256, 1, 1 }, cfg.group);
        try std.testing.expectEqual([3]c_int{ if (up) 112 * 256 else 24 * 256, windows_y, 1 }, cfg.grid);
    }
    try std.testing.expect(p.l <= 2048 and @rem(p.l, 32) == 0);
    try std.testing.expect(p.bank.max_h <= 7168 and @rem(p.bank.max_h, 32) == 0);
}

test "mistral5 ragged canonical_h unifies scratch pitch without inflating grid.x" {
    var bank = std.mem.zeroes(RaggedBank);
    bank.max_h = 5376;
    try std.testing.expectEqual(@as(c_int, 5376), bank.hiddenPitch());
    bank.canonical_h = 7168;
    try std.testing.expectEqual(@as(c_int, 7168), bank.hiddenPitch());
    // Out-of-range or misaligned canonical_h falls back safely to max_h.
    bank.canonical_h = 5000;
    try std.testing.expectEqual(@as(c_int, 5376), bank.hiddenPitch());
    bank.canonical_h = 7200;
    try std.testing.expectEqual(@as(c_int, 5376), bank.hiddenPitch());

    bank.canonical_h = 7168;
    var p = Plan{ .bank = bank, .ids = undefined, .l = 1536, .topk = 10, .rows = 40960, .limit = 16, .routes = .{ undefined, undefined } };
    const up_cfg = try p.gridConfig(true, true, 64);
    // Grid covers only bank.max_h (5376 / 64 = 84 tiles), not canonical_h (112 tiles).
    try std.testing.expectEqual([3]c_int{ 84 * 128, 64, 1 }, up_cfg.grid);
    // NAX up outputs use canonical_h (7168) so every layer shares the same pool size classes.
    try std.testing.expectEqual(@as(c_int, 7168), up_cfg.out_shapes[0][1]);
    try std.testing.expectEqual(@as(c_int, 7168 / 32), up_cfg.out_shapes[1][1]);
    try std.testing.expectEqual(@as(c_int, 7168), up_cfg.targs[4].value.int);
    const dn_cfg = try p.gridConfig(false, true, 64);
    try std.testing.expectEqual([3]c_int{ 24 * 128, 64, 1 }, dn_cfg.grid);
    try std.testing.expectEqual(@as(c_int, 1536), dn_cfg.out_shapes[2][1]);
    try std.testing.expectEqual(@as(c_int, 7168), dn_cfg.targs[4].value.int);
}

test "mistral5 Flash ragged decode and non-NAX smat tile exact widths" {
    try testFlashNonNaxRaggedTiles();
}

test "mistral5 ragged decode maps two rows and one uint4 per lane through K and row tails" {
    const n = 19;
    const max_k = 7168;
    var gen = std.Random.DefaultPrng.init(122);
    const rng = gen.random();
    var x: [max_k]f32 = undefined;
    for (&x) |*v| v.* = bf(rng.float(f32) * 2 - 1);
    var w: [max_k / 2]u8 = undefined;
    var data: [n * (max_k / 32)]u8 = undefined;
    var raw: [max_k / 32]u8 = undefined;
    var bases: [n]u8 = undefined;
    for (&bases, 0..) |*v, i| v.* = @intCast(117 + i % 3);
    for ([_]usize{ 32, 96, 352, 768, 1536, 4096, max_k }) |k| {
        const blocks = k / 32;
        const keys = [_]u32{ 0, @intCast(n * blocks - 1) };
        for (0..3) |mode| {
            @memset(&data, 0);
            const s = CpuScales{ .cols = blocks, .bytes = &data, .base = 0, .mode = @intCast(mode), .table = &.{ 119, 117, 121 }, .rows = &bases, .keys = &keys, .values = &.{ 122, 118 }, .start = 0, .end = 2 };
            for (0..n * blocks) |idx| {
                const code: u8 = if (idx == keys[0] or idx == keys[1]) 3 else @intCast((idx + idx / blocks) % 3);
                const j = if (mode == 2) idx + idx / blocks * ((4 - blocks % 4) % 4) else idx;
                if (mode == 0) data[idx] = 118 + code else data[j / 4] |= code << @intCast(2 * (j % 4));
            }
            for (0..(n + 1) / 2) |sg| {
                rng.bytes(w[0 .. k / 2]);
                for (0..2) |c| {
                    const row = 2 * sg + c;
                    if (row >= n) break;
                    var lanes: [32]f32 = @splat(0);
                    for (0..blocks) |b| {
                        const lane = 16 * (sg % 2) + b % 16;
                        const sw = scale(s.read(row, row * blocks + b));
                        var sum = lanes[lane];
                        for (0..4) |j| {
                            const word = std.mem.readInt(u32, w[b * 16 + j * 4 ..][0..4], .little);
                            var partial: f32 = 0;
                            for (0..8) |i| partial = @mulAdd(f32, decode((word >> @intCast(4 * i)) & 15), x[b * 32 + j * 8 + i], partial);
                            sum = @mulAdd(f32, partial, sw, sum);
                        }
                        lanes[lane] = sum;
                    }
                    for (raw[0..blocks], 0..) |*v, j| v.* = s.read(row, row * blocks + j);
                    const ref = simdDot(x[0..k], w[0 .. k / 2], raw[0..blocks]);
                    try std.testing.expectApproxEqAbs(ref, reduceLanes(&lanes), 1e-5);
                }
            }
        }
    }
}

test "mistral5 ragged dispatch respects both group capacity and the row threshold" {
    try std.testing.expect(!needsSort(32, 512, 64));
    try std.testing.expect(needsSort(52, 520, 64));
    try std.testing.expect(needsSort(25, 250, 25));
}

test "mistral5 SUSHI_M5_NAX_MIN_ROWS defaults and clamps the crossover" {
    try std.testing.expectEqual(25, parseNaxMinRows(null));
    try std.testing.expectEqual(25, parseNaxMinRows(""));
    try std.testing.expectEqual(25, parseNaxMinRows("16x"));
    try std.testing.expectEqual(8, parseNaxMinRows("-1"));
    try std.testing.expectEqual(20, parseNaxMinRows("20"));
    try std.testing.expectEqual(64, parseNaxMinRows("100"));
    const raw = std.c.getenv("SUSHI_M5_NAX_MIN_ROWS");
    try std.testing.expectEqual(parseNaxMinRows(if (raw) |v| std.mem.span(v) else null), naxMinRows());
}

test "mistral5 grouped routes compact first occurrences and split every fourth hit" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    for ([_]usize{ 1, 3, 8, 15, 16, 17, 31, 32 }) |t| {
        var routes: [512]u32 = undefined;
        for (&routes, 0..) |*v, i| v.* = @intCast(if (i % 16 == 0) 0 else i);
        const count: c_int = @intCast(t * 16);
        const ids = try api.newData(&routes, &.{count}, .uint32);
        defer api.free(ids);
        const groups = try groupSmall(ids, count, 512);
        defer api.free(groups);
        const data = try api.data(u32, groups);
        var g: usize = 0;
        for (0..t * 16) |i| {
            if (i % 16 == 0 and i % 64 != 0) continue;
            const row = data[g * 6 ..][0..6];
            const n = if (i % 64 == 0) @min(t - i / 16, 4) else 1;
            try std.testing.expectEqual(routes[i], row[0]);
            try std.testing.expectEqual(n, row[1]);
            for (0..n) |j| try std.testing.expectEqual(i + 16 * j, row[2 + j]);
            g += 1;
        }
        while (g < t * 16) : (g += 1) try std.testing.expectEqual(0, data[g * 6 + 1]);
    }
}

test "mistral5 grouped SIMD projections and short NAX batches preserve parity within each path" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const n = 288;
    var rng = std.Random.DefaultPrng.init(32);
    const max_rows = 65;
    var values: [max_rows * n]f32 = undefined;
    for (&values) |*v| v.* = rng.random().float(f32) - 0.5;
    var bytes: [n * n / 2]u8 = undefined;
    rng.random().bytes(&bytes);
    const w = try api.newData(&bytes, &.{bytes.len}, .uint8);
    defer api.free(w);
    const widths = try api.newData(&[_]u32{ n, n, n }, &.{3}, .uint32);
    defer api.free(widths);
    const zero = try api.newData(&[_]u32{ 0, 0, 0 }, &.{3}, .uint32);
    defer api.free(zero);
    const modes = try api.newData(&[_]u8{ 0, 1, 2 }, &.{3}, .uint8);
    defer api.free(modes);
    const raw = try api.newData(&@as([n * 9]u8, @splat(119)), &.{n * 9}, .uint8);
    defer api.free(raw);
    var packed_codes: [n * 3]u8 = @splat(0x24);
    packed_codes[0] = 3;
    const codes = try api.newData(&packed_codes, &.{n * 3}, .uint8);
    defer api.free(codes);
    const offsets = try api.newData(&[_]u32{ 0, 0, 1, 2 }, &.{4}, .uint32);
    defer api.free(offsets);
    const table = try api.newData(&[_]u8{ 124, 122, 0, 0, 117, 118, 119, 0, 0, 0, 0, 0 }, &.{12}, .uint8);
    defer api.free(table);
    const keys = try api.newData(&@as([12]u32, @splat(0)), &.{12}, .uint32);
    defer api.free(keys);
    const scales = Scales{ .raw = raw, .codes = codes, .scale_mode = modes, .lut = table, .row_base = raw, .row_off = zero, .esc_off = offsets, .esc_idx = keys, .esc_val = table };
    const bank = RaggedBank{ .max_h = n, .expert_h = widths, .w1_data = w, .w2_data = w, .w1_offs16 = zero, .w2_offs16 = zero, .ws1_offs = zero, .ws2_offs = zero, .ws1 = scales, .ws2 = scales };
    for (1..5) |i| {
        const t: c_int = @intCast(i);
        const ids = try api.newData(&[_]u32{ 0, 1, 2, 2, 0, 1, 1, 2, 0, 0, 2, 1 }, &.{ t, 3 }, .uint32);
        defer api.free(ids);
        const x = try api.newData(&values, &.{ t, n }, .float32);
        defer api.free(x);
        const p = Plan{ .bank = bank, .ids = ids, .l = n, .topk = 3, .rows = t * 3, .limit = 16 };
        var grouped = p;
        grouped.groups = try groupSmall(ids, p.rows, 3);
        defer api.free(grouped.groups.?);
        // Compare four live slots against the former widened-input path.
        const narrow = if (i == 4) try api.astype(x, .bfloat16) else null;
        defer if (narrow) |a| api.free(a);
        const wide = if (narrow) |a| try api.astype(a, .float32) else null;
        defer if (wide) |a| api.free(a);
        const h = try p.project(wide orelse x, true);
        defer api.free(h);
        const gh = try grouped.project(narrow orelse x, true);
        defer api.free(gh);
        const y = try p.project(h, false);
        defer api.free(y);
        const gy = try grouped.project(gh, false);
        defer api.free(gy);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h)), std.mem.sliceAsBytes(try api.data(f32, gh)));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, y)), std.mem.sliceAsBytes(try api.data(f32, gy)));
    }

    if (!@import("sushi_device").current().has(.matrix_g17)) return;
    var reference: [max_rows * n]f32 = undefined;
    var routes: [max_rows * 3]u32 = undefined;
    for (&routes, 0..) |*v, i| v.* = @intCast(i % 3);
    // Isolate the raw-scale expert for an independent two-projection check.
    var mix: [max_rows * 3]f32 = @splat(0.25);
    mix[0..3].* = .{ 1, 0, 0 };
    const moe = @import("mistral5_moe.zig");
    const norm_bits: [n]u16 = @splat(0x3f80);
    const norm = try api.newData(&norm_bits, &.{n}, .bfloat16);
    defer api.free(norm);
    const threshold = naxMinRows();
    for ([_]c_int{ 1, 7, 6, threshold + 1, threshold }) |t| {
        const ids = try api.newData(&routes, &.{ t, 3 }, .uint32);
        defer api.free(ids);
        const x = try api.newData(&values, &.{ t, n }, .float32);
        defer api.free(x);
        const weights = try api.newData(&mix, &.{ t, 3 }, .float32);
        defer api.free(weights);
        const pairs = try forwardRaggedPairs(x, ids, weights, bank, 16);
        defer api.free(pairs);
        try std.testing.expectEqual(t * 3, api.getShape(pairs)[0]);
        const y = try mxfp4_nax.mixPairs(specs[5], pairs, weights);
        defer api.free(y);
        const fused = try moe.mixNorm(pairs, weights, norm, 1e-5, n, 3);
        defer api.free(fused);
        const separate = try moe.mixNorm(y, weights, norm, 1e-5, n, 0);
        defer api.free(separate);
        try std.testing.expectEqualSlices(u16, try api.data(u16, separate), try api.data(u16, fused));
        const actual = try api.data(f32, y);
        if (t == 7) try std.testing.expectEqualSlices(f32, reference[0..n], actual[0..n]);
        if (t == 1 or t == 7 or t > threshold) {
            @memcpy(reference[0..actual.len], actual);
        } else {
            try std.testing.expectEqualSlices(f32, reference[0..actual.len], actual);
        }
    }
    var blocks: [n / 32]Block = undefined;
    for (&blocks, 0..) |*b, i| b.* = quant(values[i * 32 ..][0..32]);
    const exps: [n / 32]u8 = @splat(119);
    var hidden: [n]f32 = undefined;
    for (&hidden, 0..) |*v, i| v.* = activate(dot(&blocks, bytes[i * (n / 2) ..][0 .. n / 2], &exps));
    for (&blocks, 0..) |*b, i| b.* = quant(hidden[i * 32 ..][0..32]);
    for (reference[0..n], 0..) |v, i| {
        const expected = dot(&blocks, bytes[i * (n / 2) ..][0 .. n / 2], &exps);
        try std.testing.expectApproxEqAbs(expected, v, 1e-5);
    }
}

test "mistral5 forwardRagged matches CPU across grouped and sorted cutovers" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    // Expert e broadcasts column e in both projections. An unused peak
    // makes INT8 rounding observable even with exactly representable inputs.
    const device = @import("sushi_device");
    const k = 16;
    const n = 32;
    var packed_w: [k * n * 16]u8 = @splat(0);
    var offsets: [k]u32 = undefined;
    for (&offsets, 0..) |*off, e| {
        off.* = @intCast(e * n);
        for (0..n) |i| packed_w[(e * n + i) * 16 + e / 2] = if (e % 2 == 0) 2 else 0x20;
    }
    const w = try api.newData(&packed_w, &.{packed_w.len}, .uint8);
    defer api.free(w);
    const offs = try api.newData(&offsets, &.{k}, .uint32);
    defer api.free(offs);
    const widths = try api.newData(&@as([k]u32, @splat(n)), &.{k}, .uint32);
    defer api.free(widths);
    const mode = try api.newData(&@as([k]u8, @splat(0)), &.{k}, .uint8);
    defer api.free(mode);
    const raw = try api.newData(&@as([k * n]u8, @splat(127)), &.{k * n}, .uint8);
    defer api.free(raw);
    const table = try api.newData(&@as([4 * k]u8, @splat(0)), &.{4 * k}, .uint8);
    defer api.free(table);
    const esc = try api.newData(&@as([k + 1]u32, @splat(0)), &.{k + 1}, .uint32);
    defer api.free(esc);
    const scales = Scales{ .raw = raw, .codes = raw, .scale_mode = mode, .lut = table, .row_base = raw, .row_off = offs, .esc_off = esc, .esc_idx = offs, .esc_val = mode };
    const bank = RaggedBank{ .max_h = n, .expert_h = widths, .w1_data = w, .w2_data = w, .w1_offs16 = offs, .w2_offs16 = offs, .ws1_offs = offs, .ws2_offs = offs, .ws1 = scales, .ws2 = scales };
    var values: [322][n]f32 = @splat(@splat(8));
    var routes: [322][k]u32 = undefined;
    var mix: [322][k]f32 = undefined;
    for (0..322) |r| for (0..k) |j| {
        values[r][j] = @as(f32, @floatFromInt(r + j + 1)) / 16;
        routes[r][j] = @intCast((r + j) % k);
        mix[r][j] = @as(f32, @floatFromInt(j + 1)) / 64;
    };
    const dev = device.current();
    const Case = struct { profile: device.Profile, rows: []const c_int };
    const cases = [_]Case{
        .{ .profile = dev, .rows = &.{ 1, 2, 8, 16, 17, 24, 25, 32, 33, 321 } },
        .{ .profile = device.simdOnly(), .rows = &.{ 24, 25, 33, 321 } },
        .{ .profile = device.Profile.from("g17s", .{ .major = 26, .minor = 2 }, false), .rows = &.{ 24, 25 } },
    };
    for (cases) |case| {
        const profile = device.withProfile(case.profile);
        defer profile.end();
        for (case.rows) |t| {
            const int8 = case.profile.has(.matrix_g17) and (t >= naxMinRows() or t > 32);
            const ids = try api.newData(&routes, &.{ t, k }, .uint32);
            defer api.free(ids);
            const x = try api.newData(&values, &.{ t, n }, .float32);
            defer api.free(x);
            const weights = try api.newData(&mix, &.{ t, k }, .float32);
            defer api.free(weights);
            const y = try forwardRagged(x, ids, weights, bank, 16);
            defer api.free(y);
            const actual = try api.data(f32, y);
            for (0..@intCast(t)) |r| {
                const block = quant(&values[r]);
                var expected: f32 = 0;
                for (routes[r], mix[r]) |e, weight| {
                    const v = if (int8) @as(f32, @floatFromInt(block.x[e])) * block.sx else values[r][e];
                    const h = activate(v);
                    expected = @mulAdd(f32, weight, if (int8) (h / 127) * 127 else h, expected);
                }
                for (actual[r * n ..][0..n]) |v| try std.testing.expectApproxEqAbs(expected, v, 1e-5);
            }
        }
        if (!dev.has(.matrix_g17)) break;
    }
}

test "mistral5 ragged NAX prefill matches CPU across 64-column tiles and windows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const dev = @import("sushi_device").current();
    if (!dev.has(.matrix_g17)) return;

    const experts = 8;
    const l = 64;
    const topk = 4;
    const t = 140;
    for ([_]usize{ 32, 64, 96, 128 }) |width| {
        const w1_blocks = l / 32;
        const w2_blocks = width / 32;
        const w1_len: usize = experts * width * (l / 2);
        const w2_len: usize = experts * l * (width / 2);
        var w1_buf: [experts * 128 * (l / 2)]u8 = undefined;
        var w2_buf: [experts * l * 64]u8 = undefined;
        const w1 = w1_buf[0..w1_len];
        const w2 = w2_buf[0..w2_len];
        @memset(w1, 0);
        @memset(w2, 0);
        var offs1: [experts]u32 = undefined;
        var offs2: [experts]u32 = undefined;
        var widths: [experts]u32 = undefined;
        var raw1: [experts * 128 * 4]u8 = undefined;
        var raw2: [experts * l * 4]u8 = undefined;
        const raw1_len = experts * width * w1_blocks;
        const raw2_len = experts * l * w2_blocks;
        @memset(raw1[0..raw1_len], 127);
        @memset(raw2[0..raw2_len], 127);
        for (0..experts) |e| {
            offs1[e] = @intCast(e * width * (l / 2) / 16);
            offs2[e] = @intCast(e * l * (width / 2) / 16);
            widths[e] = @intCast(width);
            for (0..width) |row| {
                const p = (e * width + row) * (l / 2) + e / 2;
                w1[p] = if (e % 2 == 0) 2 else 0x20;
            }
            for (0..l) |row| {
                const p = (e * l + row) * (width / 2);
                w2[p] = 2;
            }
        }
        const w1_arr = try api.newData(w1.ptr, &.{@intCast(w1_len)}, .uint8);
        defer api.free(w1_arr);
        const w2_arr = try api.newData(w2.ptr, &.{@intCast(w2_len)}, .uint8);
        defer api.free(w2_arr);
        const offs1_arr = try api.newData(&offs1, &.{experts}, .uint32);
        defer api.free(offs1_arr);
        const offs2_arr = try api.newData(&offs2, &.{experts}, .uint32);
        defer api.free(offs2_arr);
        const widths_arr = try api.newData(&widths, &.{experts}, .uint32);
        defer api.free(widths_arr);
        const mode = try api.newData(&@as([experts]u8, @splat(0)), &.{experts}, .uint8);
        defer api.free(mode);
        const raw1_arr = try api.newData(raw1[0..raw1_len].ptr, &.{@intCast(raw1_len)}, .uint8);
        defer api.free(raw1_arr);
        const raw2_arr = try api.newData(raw2[0..raw2_len].ptr, &.{@intCast(raw2_len)}, .uint8);
        defer api.free(raw2_arr);
        const table = try api.newData(&@as([4 * experts]u8, @splat(0)), &.{4 * experts}, .uint8);
        defer api.free(table);
        const esc = try api.newData(&@as([experts + 1]u32, @splat(0)), &.{experts + 1}, .uint32);
        defer api.free(esc);
        const zero_off = try api.newData(&@as([experts]u32, @splat(0)), &.{experts}, .uint32);
        defer api.free(zero_off);
        const s1 = Scales{ .raw = raw1_arr, .codes = raw1_arr, .scale_mode = mode, .lut = table, .row_base = raw1_arr, .row_off = zero_off, .esc_off = esc, .esc_idx = zero_off, .esc_val = mode };
        const s2 = Scales{ .raw = raw2_arr, .codes = raw2_arr, .scale_mode = mode, .lut = table, .row_base = raw2_arr, .row_off = zero_off, .esc_off = esc, .esc_idx = zero_off, .esc_val = mode };
        const bank = RaggedBank{
            .max_h = @intCast(width),
            .expert_h = widths_arr,
            .w1_data = w1_arr,
            .w2_data = w2_arr,
            .w1_offs16 = offs1_arr,
            .w2_offs16 = offs2_arr,
            .ws1_offs = zero_off,
            .ws2_offs = zero_off,
            .ws1 = s1,
            .ws2 = s2,
        };
        var values: [t][l]f32 = undefined;
        var routes: [t][topk]u32 = undefined;
        var mix: [t][topk]f32 = undefined;
        for (0..t) |r| {
            for (0..l) |j| values[r][j] = @as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + j * 3) % 17)) - 8)) / 16;
            for (0..topk) |j| {
                routes[r][j] = @intCast((r + j) % experts);
                mix[r][j] = @as(f32, @floatFromInt(j + 1)) / 16;
            }
        }
        const ids = try api.newData(&routes, &.{ t, topk }, .uint32);
        defer api.free(ids);
        const x = try api.newData(@ptrCast(&values), &.{ t, l }, .float32);
        defer api.free(x);
        const weights = try api.newData(&mix, &.{ t, topk }, .float32);
        defer api.free(weights);
        const y = try forwardRagged(x, ids, weights, bank, 16);
        defer api.free(y);
        const actual = try api.data(f32, y);
        for (0..t) |r| {
            const block = quant(values[r][0..32]);
            var expected: f32 = 0;
            for (routes[r], mix[r]) |e, weight| {
                const v = @as(f32, @floatFromInt(block.x[e])) * block.sx;
                const h = activate(v);
                expected = @mulAdd(f32, weight, (h / 127) * 127, expected);
            }
            for (actual[r * l ..][0..l]) |v| try std.testing.expectApproxEqAbs(expected, v, 1e-5);
        }
    }
}

test "mistral5 lossless m5_scale guards E8M0 NaN sentinel 0xFF" {
    try std.testing.expect(std.mem.indexOf(u8, decoder_header, "(v==255u)?NAN:") != null);
    try std.testing.expect(std.mem.indexOf(u8, nax_source, "m5_load_scale(") != null);
}

test "mistral5 ragged naxGemmConfig matches Nano, Flash, partial-64, and short-wave geometry" {
    const nano_up = try naxGemmConfig(true, 768, 4096, 3072, 4096, 320, 12, 10, 16.0);
    try std.testing.expectEqual([3]c_int{ 48 * 128, 12, 1 }, nano_up.grid);
    try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, nano_up.group);
    try std.testing.expectEqual(@as(c_int, 4096), nano_up.out_shapes[0][1]);
    try std.testing.expectEqual(@as(c_int, 128), nano_up.out_shapes[1][1]);
    try std.testing.expectEqual(@as(c_int, 1), nano_up.out_shapes[2][0]);

    const flash_dn = try naxGemmConfig(false, 1536, 7168, 1536, 1536, 640, 20, 10, 16.0);
    try std.testing.expectEqual([3]c_int{ 24 * 128, 20, 1 }, flash_dn.grid);
    try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, flash_dn.group);
    try std.testing.expectEqual(@as(c_int, 1), flash_dn.out_shapes[0][0]);
    try std.testing.expectEqual(@as(c_int, 1536), flash_dn.out_shapes[2][1]);

    // Non-64-aligned partial tile widths (32, 96, 160) round up by 64-col tiles at 128 threads/TG.
    const partial_up = try naxGemmConfig(true, 96, 160, 160, 160, 17, 4, 1, 16.0);
    try std.testing.expectEqual([3]c_int{ 3 * 128, 4, 1 }, partial_up.grid);
    try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, partial_up.group);
    try std.testing.expectEqual(@as(c_int, 1), partial_up.targs[0].value.int);
}

test "mistral5 grouped decode preserves bit-exact parity for count 1, 2, 3, 4, 5, 8" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const n = 128;
    var rng = std.Random.DefaultPrng.init(2026);
    var values: [8 * n]f32 = undefined;
    for (&values) |*v| v.* = rng.random().float(f32) * 2 - 1;
    var bytes: [n * n / 2]u8 = undefined;
    rng.random().bytes(&bytes);
    const w = try api.newData(&bytes, &.{bytes.len}, .uint8);
    defer api.free(w);
    const widths = try api.newData(&[_]u32{ n, n }, &.{2}, .uint32);
    defer api.free(widths);
    const zero = try api.newData(&[_]u32{ 0, 0 }, &.{2}, .uint32);
    defer api.free(zero);
    const modes = try api.newData(&[_]u8{ 0, 1 }, &.{2}, .uint8);
    defer api.free(modes);
    const raw = try api.newData(&@as([n * 4]u8, @splat(121)), &.{n * 4}, .uint8);
    defer api.free(raw);
    var packed_codes: [n]u8 = @splat(0x24);
    packed_codes[0] = 3;
    const codes = try api.newData(&packed_codes, &.{n}, .uint8);
    defer api.free(codes);
    const offsets = try api.newData(&[_]u32{ 0, 0, 1 }, &.{3}, .uint32);
    defer api.free(offsets);
    const table = try api.newData(&[_]u8{ 118, 120, 0, 0, 119, 122, 124, 0 }, &.{8}, .uint8);
    defer api.free(table);
    const keys = try api.newData(&@as([4]u32, @splat(0)), &.{4}, .uint32);
    defer api.free(keys);
    const scales = Scales{ .raw = raw, .codes = codes, .scale_mode = modes, .lut = table, .row_base = raw, .row_off = zero, .esc_off = offsets, .esc_idx = keys, .esc_val = table };
    const bank = RaggedBank{ .max_h = n, .expert_h = widths, .w1_data = w, .w2_data = w, .w1_offs16 = zero, .w2_offs16 = zero, .ws1_offs = zero, .ws2_offs = zero, .ws1 = scales, .ws2 = scales };

    for ([_]c_int{ 1, 2, 3, 4, 5, 8 }) |count| {
        var routes: [8]u32 = @splat(0);
        // Exercise both ns==1 (expert 1) and multi-row groups (expert 0: 1..4 per group, split at 4).
        if (count >= 2) routes[0] = 1;
        const ids = try api.newData(&routes, &.{ count, 1 }, .uint32);
        defer api.free(ids);
        const x_f32 = try api.newData(&values, &.{ count, n }, .float32);
        defer api.free(x_f32);
        const x_bf16 = try api.astype(x_f32, .bfloat16);
        defer api.free(x_bf16);
        // Independent FP32 reference widened from the same BF16 values (bypasses BF16 uint4/bfloat4 load path).
        const x_ref_f32 = try api.astype(x_bf16, .float32);
        defer api.free(x_ref_f32);
        const p = Plan{ .bank = bank, .ids = ids, .l = n, .topk = 1, .rows = count, .limit = 16 };
        var grouped = p;
        grouped.groups = try groupSmall(ids, count, 3);
        defer api.free(grouped.groups.?);

        // W1 (bfloat16 input, FUSE_ACT=1) and W2 (float32 input, FUSE_ACT=0).
        const h_ind = try p.project(x_ref_f32, true);
        defer api.free(h_ind);
        const h_ref = try p.project(x_bf16, true);
        defer api.free(h_ref);
        const h_grp = try grouped.project(x_bf16, true);
        defer api.free(h_grp);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h_ind)), std.mem.sliceAsBytes(try api.data(f32, h_ref)));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h_ind)), std.mem.sliceAsBytes(try api.data(f32, h_grp)));

        const y_ref = try p.project(h_ind, false);
        defer api.free(y_ref);
        const y_grp = try grouped.project(h_grp, false);
        defer api.free(y_grp);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, y_ref)), std.mem.sliceAsBytes(try api.data(f32, y_grp)));

        // Unaligned contiguous BF16 offset view (4 elements = 8 bytes into backing buffer) exercises ACT_ALIGNED16=false.
        if (count == 2 or count == 5) {
            const total: c_int = count * n;
            var padded: [8 * n + 4]f32 = @splat(0);
            @memcpy(padded[4 .. 4 + @as(usize, @intCast(total))], values[0..@intCast(total)]);
            const pad_f32 = try api.newData(&padded, &.{total + 4}, .float32);
            defer api.free(pad_f32);
            const pad_bf16 = try api.astype(pad_f32, .bfloat16);
            defer api.free(pad_bf16);
            const flat_unaligned = try api.slice(pad_bf16, &.{4}, &.{total + 4}, &.{1});
            defer api.free(flat_unaligned);
            const x_unaligned = try api.reshape(flat_unaligned, &.{ count, n });
            defer api.free(x_unaligned);
            try std.testing.expectEqual(@as(usize, 8), api.engine.byteOffset(x_unaligned).? % 16);

            const h_u_ref = try p.project(x_unaligned, true);
            defer api.free(h_u_ref);
            const h_u_grp = try grouped.project(x_unaligned, true);
            defer api.free(h_u_grp);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h_ind)), std.mem.sliceAsBytes(try api.data(f32, h_u_ref)));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h_ind)), std.mem.sliceAsBytes(try api.data(f32, h_u_grp)));
        }
    }
}

test "mistral5 lossless half LUT m5_fp4_lut_h matches all 16 FP4 codes bit-for-bit including -0.0h" {
    const expected_h = [_]u16{
        0x0000, 0x3800, 0x3c00, 0x3e00, 0x4000, 0x4200, 0x4400, 0x4600,
        0x8000, 0xb800, 0xbc00, 0xbe00, 0xc000, 0xc200, 0xc400, 0xc600,
    };
    const expected_f = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

    const decl = "constant half m5_fp4_lut_h[16] = {";
    const start = (std.mem.indexOf(u8, fp4_header, decl) orelse return error.TestUnexpectedResult) + decl.len;
    const end = std.mem.indexOfPos(u8, fp4_header, start, "};") orelse return error.TestUnexpectedResult;
    var it = std.mem.splitScalar(u8, fp4_header[start..end], ',');
    var count: usize = 0;
    while (it.next()) |raw_tok| : (count += 1) {
        const tok = std.mem.trim(u8, raw_tok, " \t\r\n");
        try std.testing.expect(tok.len >= 2 and tok[tok.len - 1] == 'h');
        const h: f16 = try std.fmt.parseFloat(f16, tok[0 .. tok.len - 1]);
        try std.testing.expect(count < 16);
        try std.testing.expectEqual(expected_h[count], @as(u16, @bitCast(h)));
        const from_lut: f32 = @floatCast(h);
        const c: u16 = @intCast(count);
        const alu_h: f16 = @bitCast(((c & 7) << 9) | ((c & 8) << 12));
        const from_alu: f32 = @as(f32, @floatCast(alu_h)) * 16384.0;
        try std.testing.expectEqual(@as(u32, @bitCast(expected_f[count])), @as(u32, @bitCast(from_lut)));
        try std.testing.expectEqual(@as(u32, @bitCast(from_alu)), @as(u32, @bitCast(from_lut)));
    }
    try std.testing.expectEqual(@as(usize, 16), count);
    try std.testing.expect(std.mem.indexOf(u8, fp4_header, "m5_fp4[") == null);
    try std.testing.expect(std.mem.indexOf(u8, fp4_header, "m5_fp4_vec") != null);
    try std.testing.expect(std.mem.indexOf(u8, fp4_header, "m5_fp4_pair") != null);
    // Raw-scale fast path hoists !meta.mode through m5_scale (preserving 0xFF NaN guard) and keeps m5_load_scale for mode != 0.
    try std.testing.expect(std.mem.indexOf(u8, decode_source, "if(!meta.mode)") != null);
    try std.testing.expect(std.mem.indexOf(u8, decode_source, "sw[c]=m5_scale(scale_ptr[size_t(idx)]);") != null);
    try std.testing.expect(std.mem.indexOf(u8, decode_source, "sw[c]=m5_load_scale(") != null);
}

test "mistral5 lossless K=768 LANES=8 W1 and singleton/multi-hit grouped decode parity on non-NAX and NAX" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const device = @import("sushi_device");
    const l: usize = 768; // blocks = 24 -> LANES = 8 on W1
    const h_dim: usize = 160; // 10 full 16-row LANES=8 tiles (and 20 full 8-row LANES=16 tiles)
    const blocks_w1 = l / 32;
    const blocks_w2 = h_dim / 32;
    var rng = std.Random.DefaultPrng.init(7680);

    var w1_bytes: [h_dim * (l / 2)]u8 = undefined;
    var w2_bytes: [l * (h_dim / 2)]u8 = undefined;
    rng.random().bytes(&w1_bytes);
    rng.random().bytes(&w2_bytes);
    const w1 = try api.newData(&w1_bytes, &.{w1_bytes.len}, .uint8);
    defer api.free(w1);
    const w2 = try api.newData(&w2_bytes, &.{w2_bytes.len}, .uint8);
    defer api.free(w2);

    // 3 experts: mode 0 (raw), mode 1 (LUT with 1 escape at idx 0 -> fast path lo+1==hi), mode 2 (FoR with 2 escapes at idx 0,7 -> bsearch).
    const widths = try api.newData(&[_]u32{ h_dim, h_dim, h_dim }, &.{3}, .uint32);
    defer api.free(widths);
    const zero3 = try api.newData(&[_]u32{ 0, 0, 0 }, &.{3}, .uint32);
    defer api.free(zero3);
    const modes = try api.newData(&[_]u8{ 0, 1, 2 }, &.{3}, .uint8);
    defer api.free(modes);
    const raw_len = @max(h_dim * blocks_w1, l * blocks_w2);
    var raw_buf: [raw_len]u8 = @splat(121);
    const raw = try api.newData(&raw_buf, &.{raw_len}, .uint8);
    defer api.free(raw);
    const w1_code_stride = h_dim * ((blocks_w1 + 3) / 4);
    var codes_w1: [2 * w1_code_stride]u8 = @splat(0x24);
    // Expert 1 slice [0 .. w1_code_stride): only idx 0 is escaped (matches esc_idx1[0..1] = {0}).
    codes_w1[0] = 0b00_10_01_11; // idx 0 = escape
    // Expert 2 slice [w1_code_stride .. 2*w1_code_stride): idx 0 and idx 7 are escaped (matches esc_idx1[1..3] = {0, 7}).
    codes_w1[w1_code_stride + 0] = 0b00_10_01_11; // idx 0 = escape
    codes_w1[w1_code_stride + 1] = 0b11_01_00_10; // idx 7 = escape
    const c_w1 = try api.newData(&codes_w1, &.{codes_w1.len}, .uint8);
    defer api.free(c_w1);
    const ws1_offs = try api.newData(&[_]u32{ 0, 0, @intCast(w1_code_stride) }, &.{3}, .uint32);
    defer api.free(ws1_offs);
    var codes_w2: [l * ((blocks_w2 + 3) / 4)]u8 = @splat(0x24);
    codes_w2[0] = 0b00_10_01_11; // idx 0 = escape
    const c_w2 = try api.newData(&codes_w2, &.{codes_w2.len}, .uint8);
    defer api.free(c_w2);
    const esc_off1 = try api.newData(&[_]u32{ 0, 0, 1, 3 }, &.{4}, .uint32);
    defer api.free(esc_off1);
    const esc_idx1 = try api.newData(&[_]u32{ 0, 0, 7 }, &.{3}, .uint32);
    defer api.free(esc_idx1);
    const esc_val1 = try api.newData(&[_]u8{ 123, 124, 120 }, &.{3}, .uint8);
    defer api.free(esc_val1);
    const esc_off2 = try api.newData(&[_]u32{ 0, 0, 1, 2 }, &.{4}, .uint32);
    defer api.free(esc_off2);
    const esc_idx2 = try api.newData(&[_]u32{ 0, 0 }, &.{2}, .uint32);
    defer api.free(esc_idx2);
    const esc_val2 = try api.newData(&[_]u8{ 123, 122 }, &.{2}, .uint8);
    defer api.free(esc_val2);
    const lut = try api.newData(&[_]u8{ 120, 121, 122, 0, 118, 120, 122, 0, 0, 0, 0, 0 }, &.{12}, .uint8);
    defer api.free(lut);
    var rb_buf: [l]u8 = @splat(119);
    const row_base = try api.newData(&rb_buf, &.{l}, .uint8);
    defer api.free(row_base);

    const ws1 = Scales{ .raw = raw, .codes = c_w1, .scale_mode = modes, .lut = lut, .row_base = row_base, .row_off = zero3, .esc_off = esc_off1, .esc_idx = esc_idx1, .esc_val = esc_val1 };
    const ws2 = Scales{ .raw = raw, .codes = c_w2, .scale_mode = modes, .lut = lut, .row_base = row_base, .row_off = zero3, .esc_off = esc_off2, .esc_idx = esc_idx2, .esc_val = esc_val2 };
    const bank = RaggedBank{ .max_h = h_dim, .expert_h = widths, .w1_data = w1, .w2_data = w2, .w1_offs16 = zero3, .w2_offs16 = zero3, .ws1_offs = ws1_offs, .ws2_offs = zero3, .ws1 = ws1, .ws2 = ws2 };

    var x_vals: [8 * l]f32 = undefined;
    for (&x_vals) |*v| v.* = bf(rng.random().float(f32) * 2 - 1);
    const x8_f32 = try api.newData(&x_vals, &.{ 8, l }, .float32);
    defer api.free(x8_f32);
    const x8_bf16 = try api.astype(x8_f32, .bfloat16);
    defer api.free(x8_bf16);

    // CPU oracle for row 0 on expert 0 (raw scale = 121) to validate LANES=8 W1 + LANES=16 W2 values!
    var raw_w1_s: [blocks_w1]u8 = @splat(121);
    var raw_w2_s: [blocks_w2]u8 = @splat(121);
    var cpu_h0: [h_dim]f32 = undefined;
    for (0..h_dim) |r| {
        cpu_h0[r] = activate(simdDot(x_vals[0..l], w1_bytes[r * (l / 2) ..][0 .. l / 2], &raw_w1_s));
    }
    var cpu_y0: [l]f32 = undefined;
    for (0..l) |r| {
        cpu_y0[r] = simdDot(&cpu_h0, w2_bytes[r * (h_dim / 2) ..][0 .. h_dim / 2], &raw_w2_s);
    }

    const dev = device.current();
    const profiles = [_]device.Profile{ device.simdOnly(), dev };
    for (profiles, 0..) |prof, pi| {
        if (pi == 1 and !dev.has(.matrix_g17)) break;
        const p_scope = device.withProfile(prof);
        defer p_scope.end();

        // Mix of singleton (expert 2 appears once) and multi-hit (experts 0, 1 appear 1..4+ times).
        const routes = [_]u32{ 0, 1, 2, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1 };
        for ([_]c_int{ 1, 2, 4, 8 }) |t| {
            const ids = try api.newData(&routes, &.{ t, 2 }, .uint32);
            defer api.free(ids);
            const x_t = try api.slice(x8_bf16, &.{ 0, 0 }, &.{ t, l }, &.{ 1, 1 });
            defer api.free(x_t);
            const p = Plan{ .bank = bank, .ids = ids, .l = l, .topk = 2, .rows = t * 2, .limit = 16 };
            try std.testing.expectEqual(@as(c_int, 8), p.decodeLanes(true));
            try std.testing.expectEqual(@as(c_int, 16), p.decodeLanes(false));
            var grouped = p;
            grouped.groups = try groupSmall(ids, p.rows, 3);
            defer api.free(grouped.groups.?);

            const h_ref = try p.project(x_t, true);
            defer api.free(h_ref);
            const h_grp = try grouped.project(x_t, true);
            defer api.free(h_grp);
            const h_ref_d = try api.data(f32, h_ref);
            const h_grp_d = try api.data(f32, h_grp);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(h_ref_d), std.mem.sliceAsBytes(h_grp_d));

            const y_ref = try p.project(h_ref, false);
            defer api.free(y_ref);
            const y_grp = try grouped.project(h_grp, false);
            defer api.free(y_grp);
            const y_ref_d = try api.data(f32, y_ref);
            const y_grp_d = try api.data(f32, y_grp);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_ref_d), std.mem.sliceAsBytes(y_grp_d));

            // Slot 0 is token 0, expert 0 -> verify against independent CPU reference!
            for (0..h_dim) |i| try std.testing.expectApproxEqAbs(cpu_h0[i], h_ref_d[i], 1e-4);
            for (0..l) |i| try std.testing.expectApproxEqAbs(cpu_y0[i], y_ref_d[i], 1e-4);
        }
    }
}

test "mistral5 lossless non-NAX smat multi-block prefetch and non-mult-64 N bit-exact parity" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const device = @import("sushi_device");
    const dev_scope = device.withProfile(device.simdOnly());
    defer dev_scope.end();

    // L = 128 (blocks = 4 on W1) exercises the if (k + 1 < blocks) activation prefetch and
    // loop-carried a_tg barrier; H = 96 exercises non-multiple-of-64 N on W1 and blocks = 3 on W2.
    const l: usize = 128;
    const h_dim: usize = 96;
    const e_cnt: usize = 2;
    const blocks_w1 = l / 32;
    const blocks_w2 = h_dim / 32;
    var rng = std.Random.DefaultPrng.init(0x51a7);

    var w1_bytes: [e_cnt * h_dim * (l / 2)]u8 = undefined;
    var w2_bytes: [e_cnt * l * (h_dim / 2)]u8 = undefined;
    rng.random().bytes(&w1_bytes);
    rng.random().bytes(&w2_bytes);
    const w1 = try api.newData(&w1_bytes, &.{w1_bytes.len}, .uint8);
    defer api.free(w1);
    const w2 = try api.newData(&w2_bytes, &.{w2_bytes.len}, .uint8);
    defer api.free(w2);

    const w1_offs = try api.newData(&[_]u32{ 0, @intCast(h_dim * (l / 2) / 16) }, &.{e_cnt}, .uint32);
    defer api.free(w1_offs);
    const w2_offs = try api.newData(&[_]u32{ 0, @intCast(l * (h_dim / 2) / 16) }, &.{e_cnt}, .uint32);
    defer api.free(w2_offs);
    const widths = try api.newData(&[_]u32{ h_dim, h_dim }, &.{e_cnt}, .uint32);
    defer api.free(widths);
    const modes = try api.newData(&[_]u8{ 0, 0 }, &.{e_cnt}, .uint8);
    defer api.free(modes);
    var raw1_buf: [e_cnt * h_dim * blocks_w1]u8 = undefined;
    for (&raw1_buf, 0..) |*v, i| v.* = @intCast(125 + (i % 3)); // 0.25, 0.5, 1.0
    var raw2_buf: [e_cnt * l * blocks_w2]u8 = undefined;
    for (&raw2_buf, 0..) |*v, i| v.* = @intCast(125 + (i % 3));
    const raw1 = try api.newData(&raw1_buf, &.{raw1_buf.len}, .uint8);
    defer api.free(raw1);
    const raw2 = try api.newData(&raw2_buf, &.{raw2_buf.len}, .uint8);
    defer api.free(raw2);
    const ws1_offs = try api.newData(&[_]u32{ 0, @intCast(h_dim * blocks_w1) }, &.{e_cnt}, .uint32);
    defer api.free(ws1_offs);
    const ws2_offs = try api.newData(&[_]u32{ 0, @intCast(l * blocks_w2) }, &.{e_cnt}, .uint32);
    defer api.free(ws2_offs);
    const zero2 = try api.newData(&[_]u32{ 0, 0 }, &.{e_cnt}, .uint32);
    defer api.free(zero2);
    const esc_off = try api.newData(&[_]u32{ 0, 0, 0 }, &.{e_cnt + 1}, .uint32);
    defer api.free(esc_off);
    const lut = try api.newData(&@as([4 * e_cnt]u8, @splat(0)), &.{4 * e_cnt}, .uint8);
    defer api.free(lut);
    const esc_idx = try api.newData(&[_]u32{0}, &.{1}, .uint32);
    defer api.free(esc_idx);
    const esc_val = try api.newData(&[_]u8{0}, &.{1}, .uint8);
    defer api.free(esc_val);

    const ws1 = Scales{ .raw = raw1, .codes = raw1, .scale_mode = modes, .lut = lut, .row_base = raw1, .row_off = zero2, .esc_off = esc_off, .esc_idx = esc_idx, .esc_val = esc_val };
    const ws2 = Scales{ .raw = raw2, .codes = raw2, .scale_mode = modes, .lut = lut, .row_base = raw2, .row_off = zero2, .esc_off = esc_off, .esc_idx = esc_idx, .esc_val = esc_val };
    const bank = RaggedBank{ .max_h = h_dim, .expert_h = widths, .w1_data = w1, .w2_data = w2, .w1_offs16 = w1_offs, .w2_offs16 = w2_offs, .ws1_offs = ws1_offs, .ws2_offs = ws2_offs, .ws1 = ws1, .ws2 = ws2 };

    // Test both a partial single window (t = 33 -> live = 33 per expert, exercising has_m1 true & false)
    // and multi-window (t = 70 -> 64 + 6 rows per expert).
    for ([_]c_int{ 33, 70 }) |t| {
        const tu: usize = @intCast(t);
        const topk: c_int = 2;
        const count: usize = tu * @as(usize, @intCast(topk));
        var routes: [70 * 2]u32 = undefined;
        for (0..tu) |r| {
            routes[r * 2 + 0] = @intCast(r % 2);
            routes[r * 2 + 1] = @intCast((r + 1) % 2);
        }
        // Exact dyadic f32/f16 inputs in [-2.0, 2.0] (step 0.25) so half*half->f32 matmul across
        // 4 K-blocks has zero rounding difference vs decode_source and CPU reference.
        var x_vals: [70 * l]f32 = undefined;
        for (0..tu) |r| for (0..l) |c_idx| {
            const v: i32 = @as(i32, @intCast((r * 13 + c_idx * 7 + (c_idx / 32) * 5) % 17)) - 8;
            x_vals[r * l + c_idx] = @as(f32, @floatFromInt(v)) * 0.25;
        };
        var h_exact_vals: [70 * 2 * h_dim]f32 = undefined;
        for (0..count) |r| for (0..h_dim) |c_idx| {
            const v: i32 = @as(i32, @intCast((r * 11 + c_idx * 3 + (c_idx / 32) * 7) % 17)) - 8;
            h_exact_vals[r * h_dim + c_idx] = @as(f32, @floatFromInt(v)) * 0.25;
        };

        const ids = try api.newData(&routes, &.{ t, topk }, .uint32);
        defer api.free(ids);
        const x = try api.newData(&x_vals, &.{ t, l }, .float32);
        defer api.free(x);
        const h_exact = try api.newData(&h_exact_vals, &.{ @intCast(count), h_dim }, .float32);
        defer api.free(h_exact);

        const p_dec = Plan{ .bank = bank, .ids = ids, .l = l, .topk = topk, .rows = @intCast(count), .limit = 16 };
        var p_smat = p_dec;
        p_smat.routes = try mxfp4_nax.sortRoutes(specs[4], ids, @intCast(e_cnt));
        defer for (p_smat.routes.?) |r_arr| api.free(r_arr);

        // W1 (FUSE_ACT = true, K = 128 -> blocks = 4, N = 96 non-mult-64): bit-exact vs decode_source.
        // Note smat_source writes W1 in sorted route order while decode_source writes in slot order,
        // so scatter-compare via the sort slots permutation.
        const h_dec = try p_dec.project(x, true);
        defer api.free(h_dec);
        const h_smat = try p_smat.project(x, true);
        defer api.free(h_smat);
        const slot_perm = try api.data(u32, p_smat.routes.?[0]);
        const h_dec_d = try api.data(f32, h_dec);
        const h_smat_d = try api.data(f32, h_smat);
        for (slot_perm, 0..) |slot, sorted_row| {
            const expected_row = h_dec_d[@as(usize, slot) * h_dim ..][0..h_dim];
            const actual_row = h_smat_d[sorted_row * h_dim ..][0..h_dim];
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_row), std.mem.sliceAsBytes(actual_row));
        }

        // W2 (FUSE_ACT = false, K = 96 -> blocks = 3, N = 128): smat reads sorted h_exact and scatters
        // directly to slot order; verify bit-exact against decode_source on the matching slot-ordered input.
        var h_sorted_vals: [70 * 2 * h_dim]f32 = undefined;
        for (slot_perm, 0..) |slot, sorted_row| {
            @memcpy(h_sorted_vals[sorted_row * h_dim ..][0..h_dim], h_exact_vals[@as(usize, slot) * h_dim ..][0..h_dim]);
        }
        const h_sorted = try api.newData(&h_sorted_vals, &.{ @intCast(count), h_dim }, .float32);
        defer api.free(h_sorted);
        const y_dec = try p_dec.project(h_exact, false);
        defer api.free(y_dec);
        const y_smat = try p_smat.project(h_sorted, false);
        defer api.free(y_smat);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, y_dec)), std.mem.sliceAsBytes(try api.data(f32, y_smat)));
    }
}

test "mistral5 ragged NAX down projection tiles match exact CPU sums" {
    const lut_nib = [_]i32{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    if (!@import("sushi_device").current().has(.matrix_g17)) return;
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const a = std.testing.allocator;
    const scope = api.enter(api.stream());
    defer scope.end();

    const Case = struct { l_out: usize, heights: []const usize, lives: []const usize };
    const shapes = [_]Case{
        .{ .l_out = 32, .heights = &.{ 32, 64, 96, 32, 224, 64, 96, 32 }, .lives = &.{ 64, 3, 64, 17, 55, 7, 63, 11 } },
        .{ .l_out = 64, .heights = &.{ 160, 96, 224, 64, 32, 96, 128, 64 }, .lives = &.{ 9, 33, 1, 64, 21, 60, 43, 15 } },
        .{ .l_out = 96, .heights = &.{ 32, 224, 64, 160, 96, 32, 64, 128 }, .lives = &.{ 1, 19, 64, 2, 64, 29, 64, 23 } },
    };

    for (shapes) |cs| {
        const E = cs.heights.len;
        const out_l: c_int = @intCast(cs.l_out);
        var total_pos: usize = 0;
        var max_w: usize = 32;
        var sum_w: usize = 0;
        var sum_s: usize = 0;
        for (0..E) |e| {
            const live = cs.lives[e];
            try std.testing.expect(live <= 64);
            total_pos += live;
            const h = cs.heights[e];
            if (h > max_w) max_w = h;
            sum_w += cs.l_out * (h / 2);
            sum_s += cs.l_out * (h / 32);
        }
        try std.testing.expect(total_pos <= 512);
        const pitch_c: c_int = @intCast(max_w);
        const p_rows: c_int = @intCast(total_pos);

        const w_host = try a.alloc(u8, sum_w);
        defer a.free(w_host);
        const s_host = try a.alloc(u8, sum_s);
        defer a.free(s_host);
        var w_off16_h: [16]u32 = undefined;
        var w_byte_off: [16]usize = undefined;
        var s_base_h: [16]u32 = undefined;
        var l_heights_h: [16]u32 = undefined;
        var w_cur: usize = 0;
        var s_cur: usize = 0;
        for (0..E) |e| {
            const h = cs.heights[e];
            const blocks: usize = h / 32;
            w_off16_h[e] = @intCast(w_cur / 16);
            w_byte_off[e] = w_cur;
            s_base_h[e] = @intCast(s_cur);
            l_heights_h[e] = @intCast(h);
            for (0..(cs.l_out * (h / 2))) |j| {
                w_host[w_cur + j] = @intCast((j * 71 + w_cur * 13 + e * 17 + 5) % 256);
            }
            w_cur += cs.l_out * (h / 2);
            for (0..cs.l_out) |r| {
                for (0..blocks) |b| {
                    const v: u8 = @intCast(126 + ((r * 5 + b * 3 + e) % 3));
                    s_host[s_cur + r * blocks + b] = v;
                }
            }
            s_cur += cs.l_out * blocks;
        }

        // Destination permutation of 0..total_pos so every output pair row is written once.
        var dst_perm: [512]u32 = undefined;
        for (0..total_pos) |i| dst_perm[i] = @intCast(i);
        var pr1 = std.Random.DefaultPrng.init(0x5555_7711 + @as(u64, cs.l_out));
        const rnd1 = pr1.random();
        var kn: usize = total_pos;
        while (kn > 1) {
            kn -= 1;
            const j = rnd1.uintLessThan(usize, kn + 1);
            std.mem.swap(u32, &dst_perm[kn], &dst_perm[j]);
        }

        const slots_h = try a.alloc(u32, total_pos);
        defer a.free(slots_h);
        var wins_h: [16 * 3]u32 = undefined;
        var pos_e: [512]usize = undefined;
        var start_pos: usize = 0;
        for (0..E) |e| {
            wins_h[e * 3 + 0] = @intCast(e);
            wins_h[e * 3 + 1] = @intCast(start_pos);
            wins_h[e * 3 + 2] = @intCast(cs.lives[e]);
            for (start_pos..start_pos + cs.lives[e]) |pos| pos_e[pos] = e;
            start_pos += cs.lives[e];
        }
        for (0..total_pos) |i| slots_h[i] = dst_perm[i];

        const x_host = try a.alloc(u8, total_pos * max_w);
        defer a.free(x_host);
        const xs_host = try a.alloc(f32, total_pos * (max_w / 32));
        defer a.free(xs_host);
        for (0..total_pos) |pos| {
            for (0..max_w) |k| {
                const raw_i: i32 = @mod(@as(i32, @intCast(pos)) * 13 + @as(i32, @intCast(k)) * 7 + 5, 61) - 30;
                x_host[pos * max_w + k] = @bitCast(@as(i8, @intCast(raw_i)));
            }
            for (0..(max_w / 32)) |kb| {
                xs_host[pos * (max_w / 32) + kb] = if ((pos + kb) % 3 == 0) 4.0 else 2.0;
            }
        }

        const raw_scales = try api.newData(s_host.ptr, &.{@intCast(s_host.len)}, .uint8);
        defer api.free(raw_scales);
        const ar0 = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const dummy_u = try api.newData(&ar0, &.{8}, .uint8);
        defer api.free(dummy_u);
        const mode_zero = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 };
        const modes_u = try api.newData(mode_zero[0..E].ptr, &.{@intCast(E)}, .uint8);
        defer api.free(modes_u);
        const zero32: [17]u32 = @splat(0);
        const off_u = try api.newData(&zero32, &.{@intCast(E + 1)}, .uint32);
        defer api.free(off_u);
        const eidx_u = try api.newData(&zero32, &.{@intCast(E)}, .uint32);
        defer api.free(eidx_u);
        const sbase_u = try api.newData(s_base_h[0..E].ptr, &.{@intCast(E)}, .uint32);
        defer api.free(sbase_u);
        const dx = try api.newData(x_host.ptr, &.{ p_rows, pitch_c }, .int8);
        defer api.free(dx);
        const xs = try api.newData(xs_host.ptr, &.{ p_rows, @divExact(pitch_c, 32) }, .float32);
        defer api.free(xs);
        const slots_arr = try api.newData(slots_h.ptr, &.{p_rows}, .uint32);
        defer api.free(slots_arr);
        const wins_arr = try api.newData(wins_h[0 .. E * 3].ptr, &.{ @intCast(E), 3 }, .uint32);
        defer api.free(wins_arr);

        const highs_u = try api.newData(l_heights_h[0..E].ptr, &.{@intCast(E)}, .uint32);
        defer api.free(highs_u);
        const wb_arr = try api.newData(w_host.ptr, &.{@intCast(w_host.len)}, .uint8);
        defer api.free(wb_arr);
        const woff_u = try api.newData(w_off16_h[0..E].ptr, &.{@intCast(E)}, .uint32);
        defer api.free(woff_u);

        const scales_dummy = Scales{
            .raw = raw_scales,
            .codes = dummy_u,
            .scale_mode = modes_u,
            .lut = dummy_u,
            .row_base = dummy_u,
            .row_off = eidx_u,
            .esc_off = off_u,
            .esc_idx = eidx_u,
            .esc_val = dummy_u,
        };
        const bank = RaggedBank{
            .max_h = pitch_c,
            .canonical_h = 0,
            .expert_h = highs_u,
            .w1_data = wb_arr,
            .w2_data = wb_arr,
            .w1_offs16 = woff_u,
            .w2_offs16 = woff_u,
            .ws1_offs = sbase_u,
            .ws2_offs = sbase_u,
            .ws1 = scales_dummy,
            .ws2 = scales_dummy,
        };
        const p = Plan{
            .bank = bank,
            .ids = slots_arr,
            .l = out_l,
            .topk = 1,
            .rows = p_rows,
            .limit = 16.0,
            .routes = .{ slots_arr, wins_arr },
        };
        const out = try p.int8Project(dx, xs, false);
        defer for (out) |v| api.free(v);
        const actual = try api.data(f32, out[2]);

        const expected = try a.alloc(f32, total_pos * cs.l_out);
        defer a.free(expected);
        for (0..total_pos) |pos| {
            const dst_row: usize = @intCast(dst_perm[pos]);
            const e = pos_e[pos];
            const h = cs.heights[e];
            const blocks: usize = h / 32;
            const base_wbytes = w_byte_off[e];
            const base_sbytes: usize = @intCast(s_base_h[e]);
            for (0..cs.l_out) |d| {
                var acc_num2: i64 = 0;
                for (0..blocks) |k| {
                    var sum_i: i32 = 0;
                    for (0..16) |bi| {
                        const packed_b = w_host[base_wbytes + d * (h / 2) + k * 16 + bi];
                        const xb0: i32 = @as(i8, @bitCast(x_host[pos * max_w + k * 32 + bi * 2]));
                        const xb1: i32 = @as(i8, @bitCast(x_host[pos * max_w + k * 32 + bi * 2 + 1]));
                        sum_i += xb0 * lut_nib[packed_b & 15] + xb1 * lut_nib[packed_b >> 4];
                    }
                    const s0: f32 = 0.5 * xs_host[pos * (max_w / 32) + k];
                    const eb: u8 = s_host[base_sbytes + d * blocks + k];
                    const sw_val: f32 = switch (eb) {
                        126 => 0.5,
                        127 => 1.0,
                        128 => 2.0,
                        else => unreachable,
                    };
                    const m2: i64 = @intFromFloat((s0 * sw_val) * 2.0);
                    acc_num2 += @as(i64, sum_i) * m2;
                }
                expected[dst_row * cs.l_out + d] = @as(f32, @floatFromInt(acc_num2)) * 0.5;
            }
        }
        try std.testing.expectEqual(total_pos * cs.l_out, actual.len);
        try std.testing.expectEqualSlices(f32, expected, actual);
    }
}

test "mistral5 ragged NAX fused up tiles match distinct CPU columns and requant" {
    const lut_nib = [_]i32{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    if (!@import("sushi_device").current().has(.matrix_g17)) return;
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const a = std.testing.allocator;
    const scope = api.enter(api.stream());
    defer scope.end();

    const E = 4;
    const in_k: usize = 96;
    const blocks_in = in_k / 32;
    const heights = [E]usize{ 32, 96, 160, 64 };
    const lives = [E]usize{ 33, 64, 17, 63 };
    const max_h: usize = 160;
    const pitch: c_int = @intCast(max_h);
    const total_pos: usize = lives[0] + lives[1] + lives[2] + lives[3];
    const out_l: c_int = @intCast(in_k);

    var w_host = try a.alloc(u8, E * max_h * (in_k / 2));
    defer a.free(w_host);
    var s_host = try a.alloc(u8, E * max_h * blocks_in);
    defer a.free(s_host);
    @memset(s_host, 127);
    const w_off16: [E]u32 = blk: {
        var off: [E]u32 = undefined;
        for (0..E) |e| off[e] = @intCast((e * max_h * (in_k / 2)) / 16);
        break :blk off;
    };

    for (0..E) |e| {
        const h = heights[e];
        for (0..h) |d| {
            for (0..(in_k / 2)) |j| {
                w_host[e * max_h * (in_k / 2) + d * (in_k / 2) + j] = @intCast((d * 53 + j * 131 + e * 97 + 29) % 256);
            }
            for (0..blocks_in) |kb| {
                const scale_options = [_]u8{ 125, 126, 127, 128, 129 };
                s_host[e * max_h * blocks_in + d * blocks_in + kb] = scale_options[(d * 3 + kb * 7 + e) % scale_options.len];
            }
        }
    }

    var dst_perm: [total_pos]u32 = undefined;
    for (0..total_pos) |i| dst_perm[i] = @intCast(i);
    var prng = std.Random.DefaultPrng.init(0x5A17_44D9);
    const rnd = prng.random();
    var kn: usize = total_pos;
    while (kn > 1) {
        kn -= 1;
        const swap_idx = rnd.uintLessThan(usize, kn + 1);
        std.mem.swap(u32, &dst_perm[kn], &dst_perm[swap_idx]);
    }

    var wins_h: [E * 3]u32 = undefined;
    var pos_e: [total_pos]usize = undefined;
    var start_pos: usize = 0;
    for (0..E) |e| {
        wins_h[e * 3 + 0] = @intCast(e);
        wins_h[e * 3 + 1] = @intCast(start_pos);
        wins_h[e * 3 + 2] = @intCast(lives[e]);
        for (start_pos..start_pos + lives[e]) |pos| pos_e[pos] = e;
        start_pos += lives[e];
    }

    const x_host = try a.alloc(u8, total_pos * in_k);
    defer a.free(x_host);
    const xs_host = try a.alloc(f32, total_pos * blocks_in);
    defer a.free(xs_host);
    for (0..total_pos) |src_row| {
        for (0..in_k) |k| {
            const raw_i: i32 = @mod(@as(i32, @intCast(src_row)) * 19 + @as(i32, @intCast(k)) * 23 + 7, 41) - 20;
            x_host[src_row * in_k + k] = @bitCast(@as(i8, @intCast(raw_i)));
        }
        for (0..blocks_in) |kb| {
            xs_host[src_row * blocks_in + kb] = if ((src_row + kb) % 2 == 0) 2.0 else 8.0;
        }
    }

    const ar0 = [_]u8{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const dummy_u = try api.newData(&ar0, &.{8}, .uint8);
    defer api.free(dummy_u);
    const mode_zero = [_]u8{ 0, 0, 0, 0 };
    const modes_u = try api.newData(&mode_zero, &.{E}, .uint8);
    defer api.free(modes_u);
    const off_u = try api.newData(&[_]u32{ 0, @intCast(max_h * blocks_in), @intCast(2 * max_h * blocks_in), @intCast(3 * max_h * blocks_in) }, &.{E}, .uint32);
    defer api.free(off_u);
    const zeros32: [E + 1]u32 = @splat(0);
    const zeros_u32 = try api.newData(&zeros32, &.{@intCast(E + 1)}, .uint32);
    defer api.free(zeros_u32);
    const zeros_e = try api.newData(&zeros32, &.{@intCast(E)}, .uint32);
    defer api.free(zeros_e);

    const raw_scales = try api.newData(s_host.ptr, &.{@intCast(s_host.len)}, .uint8);
    defer api.free(raw_scales);
    const s_dummy_scales = Scales{
        .raw = raw_scales,
        .codes = dummy_u,
        .scale_mode = modes_u,
        .lut = dummy_u,
        .row_base = dummy_u,
        .row_off = zeros_e,
        .esc_off = zeros_u32,
        .esc_idx = zeros_e,
        .esc_val = dummy_u,
    };

    const dx = try api.newData(x_host.ptr, &.{ @intCast(total_pos), out_l }, .int8);
    defer api.free(dx);
    const xs = try api.newData(xs_host.ptr, &.{ @intCast(total_pos), @as(c_int, @intCast(blocks_in)) }, .float32);
    defer api.free(xs);
    const ids_arr = try api.newData(&dst_perm, &.{@intCast(total_pos)}, .uint32);
    defer api.free(ids_arr);
    const wins_arr = try api.newData(&wins_h, &.{ E, 3 }, .uint32);
    defer api.free(wins_arr);
    const highs_u = try api.newData(&[_]u32{ @intCast(heights[0]), @intCast(heights[1]), @intCast(heights[2]), @intCast(heights[3]) }, &.{E}, .uint32);
    defer api.free(highs_u);
    const theta_w = w_host.ptr;
    const wb_arr = try api.newData(theta_w, &.{@intCast(w_host.len)}, .uint8);
    defer api.free(wb_arr);
    const woff_u = try api.newData(&w_off16, &.{E}, .uint32);
    defer api.free(woff_u);

    const bank = RaggedBank{
        .max_h = pitch,
        .canonical_h = 0,
        .expert_h = highs_u,
        .w1_data = wb_arr,
        .w2_data = wb_arr,
        .w1_offs16 = woff_u,
        .w2_offs16 = woff_u,
        .ws1_offs = off_u,
        .ws2_offs = off_u,
        .ws1 = s_dummy_scales,
        .ws2 = s_dummy_scales,
    };
    const p = Plan{
        .bank = bank,
        .ids = ids_arr,
        .l = out_l,
        .topk = 1,
        .rows = @intCast(total_pos),
        .limit = 16.0,
        .routes = .{ ids_arr, wins_arr },
    };
    const out = try p.int8Project(dx, xs, true);
    defer for (out) |v| api.free(v);
    const got_q = try api.data(i8, out[0]);
    const got_qs = try api.data(f32, out[1]);
    try std.testing.expectEqual(@as(usize, total_pos * max_h), got_q.len);
    try std.testing.expectEqual(@as(usize, total_pos * (max_h / 32)), got_qs.len);

    const want_h = try a.alloc(f32, total_pos * max_h);
    defer a.free(want_h);
    const want_qs = try a.alloc(f32, total_pos * (max_h / 32));
    defer a.free(want_qs);
    for (0..total_pos) |pos| {
        for (0..max_h) |d| want_h[pos * max_h + d] = -1;
        for (0..(max_h / 32)) |kb| want_qs[pos * (max_h / 32) + kb] = -1;
    }
    for (0..total_pos) |pos| {
        const src = dst_perm[pos];
        const e = pos_e[pos];
        const h = heights[e];
        var hvals: [max_h]f32 = undefined;
        for (0..h) |d| {
            var acc: f32 = 0;
            for (0..blocks_in) |kb| {
                var sum_i: i32 = 0;
                for (0..16) |bi| {
                    const wb = w_host[e * max_h * (in_k / 2) + d * (in_k / 2) + kb * 16 + bi];
                    const xb0: i32 = @as(i8, @bitCast(x_host[src * in_k + kb * 32 + bi * 2]));
                    const xb1: i32 = @as(i8, @bitCast(x_host[src * in_k + kb * 32 + bi * 2 + 1]));
                    sum_i += xb0 * lut_nib[wb & 15] + xb1 * lut_nib[wb >> 4];
                }
                const eb = s_host[e * max_h * blocks_in + d * blocks_in + kb];
                const sw_val = std.math.pow(f32, 2.0, @as(f32, @floatFromInt(@as(i32, eb) - 127)));
                const s0 = 0.5 * xs_host[src * blocks_in + kb];
                acc = @mulAdd(f32, @floatFromInt(sum_i), s0 * sw_val, acc);
            }
            hvals[d] = activate(acc);
            want_h[pos * max_h + d] = hvals[d];
        }
        var kb_block: usize = 0;
        while (kb_block < h / 32) : (kb_block += 1) {
            var peak: f32 = hvals[kb_block * 32];
            for (hvals[kb_block * 32 + 1 .. kb_block * 32 + 32]) |val| peak = @max(peak, val);
            want_qs[pos * (max_h / 32) + kb_block] = peak / 127.0;
        }
    }

    // Each column's dequantized value must land near its own cpu activation (within two quant codes,
    // absorbing a rare one-ULP libm tanh vs precise::tanh difference at a bfloat midpoint).
    for (0..total_pos) |pos| {
        for (0..heights[pos_e[pos]]) |d| {
            const kb = pos * (max_h / 32) + d / 32;
            const sx_g = got_qs[kb];
            const sx_w = want_qs[kb];
            try std.testing.expectApproxEqAbs(sx_w, sx_g, @max(@abs(sx_w) * 0.02, 1e-6));
            const deq = @as(f32, @floatFromInt(got_q[pos * max_h + d])) * sx_g;
            try std.testing.expectApproxEqAbs(want_h[pos * max_h + d], deq, 2.1 * sx_g + 1e-4);
        }
    }
}
