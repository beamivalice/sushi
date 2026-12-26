//! Mistral 5 PAIR1. Capture indices enumerate MoE blocks in order, while
//! tensor names retain the source sublayer numbers. Only router rows and
//! expert slots are permuted. Capture ids always refer to the source.
const std = @import("std");
const base = @import("mistral5_lossless_pack.zig");
const fmt = std.fmt.allocPrint;
const t = std.testing;

const Alloc = std.mem.Allocator;
const Io = std.Io;
const Bytes = []const u8;
const plan = @import("mistral5_stq_plan.zig");
const mt = @import("mistral5_types.zig");
const api = @import("sushi_trellis");
const format = api.format;
const codecs_call = @import("../codecs/call.zig");
const encode = codecs_call.encode;
const gpu_factor = codecs_call.gpu_factor;
const quant = codecs_call.quantize;
const search = codecs_call.metal_search;
const stages_mod = @import("../core/stages.zig");
const pair = codecs_call.pair_search;
const hess = @import("../pipeline/hessians.zig");
const ctx = @import("../core/metal_ctx.zig");
const ops = codecs_call.metal_ops;
const expectError = @import("../core/test_expect.zig").expectError;
const decoder = format.Decode{ .codebook = .pair1, .table = api.codebook_tables.indexOf("pair1-w16-v1") };
const Config = struct { num_experts: usize, num_experts_per_tok: usize, expert_latent_dim: usize, expert_hidden_dim: usize };
const Capture = struct {
    num_layers: usize,
    num_experts: usize,
    top_k: usize,
    latent: usize,
    tokens: usize,
    layers: std.json.ArrayHashMap([]f32),
    mtp_0: ?[]f32 = null,
};
const Layer = struct {
    prefix: Bytes,
    number: usize,
    files: [3]Bytes = undefined,
    entries: []const plan.Entry = undefined,
    fn before(_: void, x: Layer, y: Layer) bool {
        return x.number < y.number;
    }
    fn router(l: Layer, a: Alloc, suffix: Bytes) !Bytes {
        return fmt(a, "{s}.{s}", .{ l.prefix[0 .. l.prefix.len - ".experts".len], suffix });
    }
};

const Expert = struct {
    ids: []const usize,
    data: union(enum) { mx: base.Expert, bf16: struct { one: []align(1) const u16, two: []align(1) const u16, h: usize, l: usize } },
    fn load(a: Alloc, src: *const base.Source, prefix: Bytes, id: usize, c: Config) !Expert {
        const h = c.expert_hidden_dim;
        const l = c.expert_latent_dim;
        const key = try fmt(a, "{s}.{d}.w1.weight", .{ prefix, id });
        const d = (src.entries.get(key) orelse return error.MissingWeight).desc;
        if (!std.mem.eql(u8, d.dtype, "BF16")) {
            const mx = try base.mxExpert(src, a, prefix, id, h, l);
            return .{ .ids = (try mx.select(a, false)).ids, .data = .{ .mx = mx } };
        }
        const other = try fmt(a, "{s}.{d}.w2.weight", .{ prefix, id });
        const d2 = (src.entries.get(other) orelse return error.MissingWeight).desc;
        if (!std.mem.eql(u8, d2.dtype, "BF16") or !std.mem.eql(usize, d.shape, &.{ h, l }) or !std.mem.eql(usize, d2.shape, &.{ l, h })) return error.BadShape;
        const one = std.mem.bytesAsSlice(u16, try src.read(a, key));
        const two = std.mem.bytesAsSlice(u16, try src.read(a, other));
        const live = try a.alloc(bool, h);
        @memset(live, false);
        for (two, 0..) |v, i| {
            if (v & 0x7f80 == 0x7f80) return error.InvalidWeight;
            if (v & 0x7fff != 0) live[i % h] = true;
        }
        const ids = try a.alloc(usize, h);
        var n: usize = 0;
        for (live, 0..) |keep, j| {
            var bits: u16 = 0;
            for (one[j * l ..][0..l]) |v| {
                if (v & 0x7f80 == 0x7f80) return error.InvalidWeight;
                bits |= v;
            }
            if (keep and bits & 0x7fff != 0) {
                ids[n] = j;
                n += 1;
            }
        }
        return .{ .ids = ids[0..n], .data = .{ .bf16 = .{ .one = one, .two = two, .h = h, .l = l } } };
    }
    // LDLQ accepts [input,output]. Decode W2 at the original block boundaries.
    fn matrices(e: Expert, a: Alloc, l: usize, h: usize) ![2][]f32 {
        const one = try a.alloc(f32, l * h);
        const two = try a.alloc(f32, h * l);
        @memset(one, 0);
        @memset(two, 0);
        switch (e.data) {
            .mx => |m| {
                const mx_levels = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
                const w1_row_bytes = l / 2;
                const s1_row_bytes = l / 32;
                const w2_row_bytes = m.h / 2;
                const s2_row_bytes = m.h / 32;
                // Decode w1 sequentially by row j (block of 32 along k), writing transposed one[k * h + i].
                for (e.ids, 0..) |j, i| {
                    const w1_row = m.w1[j * w1_row_bytes ..][0..w1_row_bytes];
                    const s1_row = m.s1[j * s1_row_bytes ..][0..s1_row_bytes];
                    for (0..s1_row_bytes) |blk| {
                        const s = s1_row[blk];
                        const scale: f32 = if (s == 0) @bitCast(@as(u32, 1) << 22) else @bitCast(@as(u32, s) << 23);
                        if (!std.math.isFinite(scale)) return error.InvalidWeight;
                        const bytes = w1_row[blk * 16 ..][0..16];
                        const k0 = blk * 32;
                        for (bytes, 0..) |byte, bi| {
                            const lo = byte & 15;
                            const hi = byte >> 4;
                            const v0 = mx_levels[lo & 7] * scale;
                            const v1 = mx_levels[hi & 7] * scale;
                            one[(k0 + bi * 2) * h + i] = if (lo >= 8) -v0 else v0;
                            one[(k0 + bi * 2 + 1) * h + i] = if (hi >= 8) -v1 else v1;
                        }
                    }
                }
                // Decode w2 sequentially by row k, writing transposed two[i * l + k].
                for (0..l) |k| {
                    const w2_row = m.w2[k * w2_row_bytes ..][0..w2_row_bytes];
                    const s2_row = m.s2[k * s2_row_bytes ..][0..s2_row_bytes];
                    for (e.ids, 0..) |j, i| {
                        const byte = w2_row[j >> 1];
                        const nib = if ((j & 1) == 0) byte & 15 else byte >> 4;
                        const s = s2_row[j >> 5];
                        const scale: f32 = if (s == 0) @bitCast(@as(u32, 1) << 22) else @bitCast(@as(u32, s) << 23);
                        if (!std.math.isFinite(scale)) return error.InvalidWeight;
                        const v = mx_levels[nib & 7] * scale;
                        two[i * l + k] = if (nib >= 8) -v else v;
                    }
                }
            },
            .bf16 => |b| {
                for (e.ids, 0..) |j, i| {
                    const src1 = b.one[j * b.l ..][0..l];
                    for (src1, 0..) |bits, k| {
                        const v = base.fromBf(bits);
                        if (!std.math.isFinite(v)) return error.InvalidWeight;
                        one[k * h + i] = v;
                    }
                }
                for (0..l) |k| {
                    const src2 = b.two[k * b.h ..][0..b.h];
                    for (e.ids, 0..) |j, i| {
                        const v = base.fromBf(src2[j]);
                        if (!std.math.isFinite(v)) return error.InvalidWeight;
                        two[i * l + k] = v;
                    }
                }
            },
        }
        return .{ one, two };
    }
};

const Rows = struct {
    x: []align(1) const u16,
    weights: []align(1) const f32,
    order: []usize,
    starts: []usize,
    fn readExact(a: Alloc, io: Io, dir: Io.Dir, name: Bytes, expected: usize) ![]u8 {
        var f = try dir.openFile(io, name, .{});
        defer f.close(io);
        if (try f.length(io) != expected) return error.InvalidCapture;
        const buf = try a.alloc(u8, expected);
        var off: usize = 0;
        while (off < expected) {
            const chunk = @min(expected - off, 256 << 20);
            if (try f.readPositionalAll(io, buf[off .. off + chunk], off) != chunk) return error.InvalidCapture;
            off += chunk;
        }
        return buf;
    }

    fn load(a: Alloc, io: Io, cap: Io.Dir, layer: Layer, c: Capture) !Rows {
        const input = try readExact(a, io, cap, layer.files[0], c.tokens * c.latent * 2);
        const bytes = c.tokens * c.top_k * 4;
        const routes = try readExact(a, io, cap, layer.files[1], bytes);
        const raw_weights = try readExact(a, io, cap, layer.files[2], bytes);
        const ids = std.mem.bytesAsSlice(u32, routes);
        const weights = std.mem.bytesAsSlice(f32, raw_weights);
        const starts = try a.alloc(usize, c.num_experts + 1);
        @memset(starts, 0);
        var seen: [512]usize = @splat(0);
        for (ids, weights, 0..) |id, w, i| {
            if (id >= c.num_experts or !std.math.isFinite(w)) return error.InvalidCapture;
            const token = i / c.top_k + 1;
            if (seen[id] == token) return error.InvalidCapture;
            seen[id] = token;
            starts[id + 1] += 1;
        }
        for (1..starts.len) |i| starts[i] += starts[i - 1];
        const order = try a.alloc(usize, ids.len);
        var i = ids.len;
        while (i != 0) {
            i -= 1;
            const id = ids[i];
            starts[id + 1] -= 1;
            order[starts[id + 1]] = i;
        }
        @memmove(starts[0..c.num_experts], starts[1..]);
        starts[c.num_experts] = ids.len;
        const x = std.mem.bytesAsSlice(u16, input);
        for (x) |v| if (v & 0x7f80 == 0x7f80) return error.InvalidCapture;
        return .{ .x = x, .weights = weights, .order = order, .starts = starts };
    }
};

const blas = codecs_call.gptq;
const Pool = @import("../core/pool.zig").Pool;
extern "c" fn cblas_ssyrk(order: c_int, uplo: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, beta: f32, c: [*]f32, ldc: c_int) void;

// Match RowsHessians.gramTiled's reduction boundaries without a Metal round trip.
fn cpuGram(x: []const f32, width: usize, g: []f32) void {
    const scope = blas.BlasSingleThreadScope.enter(true);
    defer scope.exit();
    const n: c_int = @intCast(width);
    var row: usize = 0;
    while (row < x.len / width) : (row += 2048) {
        const m = @min(2048, x.len / width - row);
        cblas_ssyrk(101, 122, 112, n, @intCast(m), 1, x.ptr + row * width, n, if (row == 0) 0 else 1, g.ptr, n);
    }
    var block: usize = 0;
    while (block < width) : (block += 32) {
        for (block..width) |i| for (block..@min(i, block + 32)) |j| {
            g[j * width + i] = g[i * width + j];
        };
    }
}

fn gram(cpu: bool, a: Alloc, x: []const f32, width: usize) ![]f32 {
    const count = x.len / width;
    const g = try a.alloc(f32, width * width);
    if (count != 0) {
        if (cpu) {
            cpuGram(x, width, g);
        } else {
            var mat = try ops.uploadF32(try ctx.default(), x, count, width);
            defer mat.deinit();
            const ids = try a.alloc(i32, count);
            @memset(ids, 0);
            const empty = @import("../core/source.zig").SafetensorsSource{ .allocator = a, .root_path = &.{}, .shards = &.{}, .tensors = .init(a) };
            var rows = try hess.RowsHessians.init(a, &empty, 0, false, .{ .experts = 1, .hidden = width, .inter = width }, mat.view(), ids, 1);
            defer rows.deinit();
            rows.max_rows = 0;
            const hs = rows.hessianSource();
            if (try hs.gate_up(hs.ctx, 0, g) != count) return error.IncompleteHessian;
        }
        var observed = false;
        for (0..width) |i| {
            const d = g[i * width + i];
            if (!std.math.isFinite(d)) return error.InvalidHessian;
            observed = observed or d > 0;
        }
        if (observed) return g;
    }
    // An unrouted expert (or all-zero activation) has no observed curvature.
    @memset(g, 0);
    for (0..width) |i| g[i * width + i] = 1;
    return g;
}

fn bf(x: f32) f32 {
    return base.fromBf(base.bf(x));
}
fn cappedRelu(x: f32) f32 {
    return @max(0, bf(16 * std.math.tanh(bf(x) / 16)));
}
fn activation(x: f32) f32 {
    const y = cappedRelu(x);
    return bf(y * y);
}

// Positive BF16 values up to 128.0 (0x4300); above 128.0, tanh(x/16) == 1.0 in f32
// so cappedRelu(x) == 16.0, activation(x) == 256.0, and grad_base == 0.0.
const act_lut_len: usize = 0x4301;
var act_lut_ready: std.atomic.Value(bool) = .init(false);
var act_lut_mu: std.c.pthread_mutex_t = .{};
var capped_relu_lut: [act_lut_len]u16 = undefined;
var activation_lut: [act_lut_len]u16 = undefined;
var grad_sq_lut: [act_lut_len]f32 = undefined;

fn ensureActivationLuts() void {
    if (act_lut_ready.load(.acquire)) return;
    _ = std.c.pthread_mutex_lock(&act_lut_mu);
    defer _ = std.c.pthread_mutex_unlock(&act_lut_mu);
    if (act_lut_ready.load(.monotonic)) return;
    for (0..act_lut_len) |b| {
        const x = base.fromBf(@intCast(b));
        const u = cappedRelu(x);
        const y = bf(u * u);
        const g = 2 * u * (1 - u * u / 256);
        capped_relu_lut[b] = base.bf(u);
        activation_lut[b] = base.bf(y);
        grad_sq_lut[b] = g * g;
    }
    act_lut_ready.store(true, .release);
}

inline fn activationLut(x: f32) f32 {
    if (x <= 0) return 0;
    const b = base.bf(x);
    if (b < act_lut_len) return base.fromBf(activation_lut[b]);
    if (b <= 0x7f80) return 256.0;
    return activation(x);
}

inline fn gradSqLut(x: f32) f32 {
    if (x <= 0) return 0;
    const b = base.bf(x);
    if (b < act_lut_len) return grad_sq_lut[b];
    if (b <= 0x7f80) return 0;
    const u = cappedRelu(x);
    const g = 2 * u * (1 - u * u / 256);
    return g * g;
}

fn widenBf16(dst: []f32, src: []align(1) const u16) void {
    var i: usize = 0;
    while (i + 16 <= dst.len) : (i += 16) {
        const bits: @Vector(16, u16) = src[i..][0..16].*;
        dst[i..][0..16].* = @as(@Vector(16, f32), @bitCast(@as(@Vector(16, u32), bits) << @splat(16)));
    }
    while (i < dst.len) : (i += 1) dst[i] = base.fromBf(src[i]);
}

fn dotF64(a_slice: []const f32, b_slice: []const f32) f64 {
    std.debug.assert(a_slice.len == b_slice.len);
    var acc: @Vector(4, f64) = @splat(0);
    var i: usize = 0;
    while (i + 4 <= a_slice.len) : (i += 4) {
        const va: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), a_slice[i..][0..4].*));
        const vb: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), b_slice[i..][0..4].*));
        acc += va * vb;
    }
    var sum: f64 = @reduce(.Add, acc);
    while (i < a_slice.len) : (i += 1) sum += @as(f64, a_slice[i]) * @as(f64, b_slice[i]);
    return sum;
}

fn addEnergyVec(e: *Energy, ref: []const f32, got: []const f32) void {
    std.debug.assert(ref.len == got.len);
    var n_acc: @Vector(4, f64) = @splat(0);
    var s_acc: @Vector(4, f64) = @splat(0);
    var i: usize = 0;
    while (i + 4 <= ref.len) : (i += 4) {
        const r: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), ref[i..][0..4].*));
        const g: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), got[i..][0..4].*));
        const d = g - r;
        n_acc += d * d;
        s_acc += r * r;
    }
    var noise: f64 = @reduce(.Add, n_acc);
    var signal: f64 = @reduce(.Add, s_acc);
    while (i < ref.len) : (i += 1) {
        const r: f64 = ref[i];
        const d = @as(f64, got[i]) - r;
        noise += d * d;
        signal += r * r;
    }
    e.noise += noise;
    e.signal += signal;
}

fn project(x: []const f32, w: []const f32, y: []f32, k: usize, n: usize) void {
    if (x.len == 0) return;
    blas.cblas_sgemm(101, 111, 111, @intCast(x.len / k), @intCast(n), @intCast(k), 1, x.ptr, @intCast(k), w.ptr, @intCast(n), 0, y.ptr, @intCast(n));
}

const Energy = struct {
    noise: f64 = 0,
    signal: f64 = 0,

    fn add(e: *Energy, ref: f64, got: f64) void {
        const delta = got - ref;
        e.noise += delta * delta;
        e.signal += ref * ref;
    }

    fn relative(e: Energy) f64 {
        return e.noise / (if (e.signal == 0) @as(f64, 1e-12) else e.signal);
    }
};

const Quality = struct {
    w1: Energy = .{},
    w2: Energy = .{},
    sq: Energy = .{},

    fn up(q: *Quality, ref: []const f32, got: []f32) void {
        ensureActivationLuts();
        addEnergyVec(&q.w1, ref, got);
        var sq_noise: f64 = 0;
        var sq_signal: f64 = 0;
        for (ref, got) |z, *v| {
            const g = v.*;
            if (z <= 0 and g <= 0) {
                v.* = 0;
                continue;
            }
            const az = activationLut(z);
            const ag = activationLut(g);
            v.* = ag;
            const delta: f64 = @as(f64, ag) - @as(f64, az);
            sq_noise += delta * delta;
            sq_signal += @as(f64, az) * @as(f64, az);
        }
        q.sq.noise += sq_noise;
        q.sq.signal += sq_signal;
    }
};

const metrics_file = ".mistral5-stq-metrics.jsonl";

const Metrics = struct {
    layer: Bytes,
    provenance: ?Bytes = null,
    live: usize = 0,
    n1: f64 = 0,
    n2: f64 = 0,
    mean_bpw: f64 = 0,
    w1_hmse: f64 = 0,
    w2_hmse: f64 = 0,
    sqrelu: f64 = 0,
    max_w1: f64 = 0,
    max_w2: f64 = 0,
    max_w1_id: u32 = 0,
    max_w2_id: u32 = 0,
    cum_sqrelu: f64 = 0,
    cum_bpw: f64 = 0,

    fn valid(m: Metrics) bool {
        inline for (comptime std.meta.fieldNames(Metrics)) |name| if (@TypeOf(@field(m, name)) == f64) {
            const v = @field(m, name);
            if (!std.math.isFinite(v) or v < 0) return false;
        };
        return true;
    }

    fn append(m: Metrics, a: Alloc, io: Io, dir: Io.Dir) !void {
        const file = try dir.createFile(io, metrics_file, .{ .truncate = false });
        defer file.close(io);
        const line = try fmt(a, "{f}\n", .{std.json.fmt(m, .{})});
        try file.writePositionalAll(io, line, try file.length(io));
    }
};

const History = std.StringHashMapUnmanaged(Metrics);

fn readMetrics(a: Alloc, io: Io, dir: Io.Dir, expected_provenance: ?Bytes) !History {
    var prior: History = .empty;
    const bytes = dir.readFileAlloc(io, metrics_file, a, .limited(4 << 20)) catch |err| switch (err) {
        error.FileNotFound => return prior,
        else => return err,
    };
    var lines = std.mem.tokenizeScalar(u8, bytes, '\n');
    while (lines.next()) |line| {
        const m = std.json.parseFromSliceLeaky(Metrics, a, line, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => continue,
        };
        if (!m.valid()) continue;
        if (expected_provenance) |prov| {
            const got = m.provenance orelse continue;
            if (!std.mem.eql(u8, got, prov)) continue;
        }
        try prior.put(a, m.layer, m);
    }
    return prior;
}

const Running = struct {
    count: usize = 0,
    sq: f64 = 0,
    bpw: f64 = 0,

    fn include(r: *Running, m: *Metrics) void {
        if (!m.valid()) return;
        r.count += 1;
        r.sq += m.sqrelu;
        r.bpw += m.mean_bpw;
        const count: f64 = @floatFromInt(r.count);
        m.cum_sqrelu = r.sq / count;
        m.cum_bpw = r.bpw / count;
    }
};

// Rewrite `.mistral5-stq-metrics.jsonl` in canonical layer order with recomputed
// cumulative averages, dropping records whose shard is absent from disk.
fn writeCanonicalMetrics(w: *base.Writer, layers: []const Layer, prior: *History, base_shards: usize) !void {
    var buf: Io.Writer.Allocating = .init(w.a);
    var running: Running = .{};
    for (layers, 0..) |layer, i| {
        var m = prior.get(layer.prefix) orelse continue;
        const name = try fmt(w.a, "consolidated-{d:0>5}.safetensors", .{base_shards + i + 1});
        w.dir.?.access(w.io, name, .{}) catch |err| switch (err) {
            error.FileNotFound => {
                _ = prior.remove(layer.prefix);
                continue;
            },
            else => return err,
        };
        running.include(&m);
        try prior.put(w.a, layer.prefix, m);
        try buf.writer.print("{f}\n", .{std.json.fmt(m, .{})});
    }
    try w.publish(metrics_file, buf.written());
}

const LayerQuality = struct {
    total: Quality = .{},
    width: f64 = 0,
    m: Metrics,

    fn add(l: *LayerQuality, id: u32, entry: plan.Entry, observed: ?Quality) void {
        const m = &l.m;
        // Both banks share the latent dimension. Only padded width varies.
        const width: f64 = @floatFromInt(entry.hidden);
        l.width += width;
        m.n1 += width * @as(f64, @floatFromInt(entry.n1)) / 16;
        m.n2 += width * @as(f64, @floatFromInt(entry.n2)) / 16;
        const q = observed orelse return;
        if (m.live == 0 or q.w1.relative() > m.max_w1) {
            m.max_w1 = q.w1.relative();
            m.max_w1_id = id;
        }
        if (m.live == 0 or q.w2.relative() > m.max_w2) {
            m.max_w2 = q.w2.relative();
            m.max_w2_id = id;
        }
        m.live += 1;
        inline for (.{ "w1", "w2", "sq" }) |key| {
            @field(l.total, key).noise += @field(q, key).noise;
            @field(l.total, key).signal += @field(q, key).signal;
        }
    }

    fn finish(l: LayerQuality) Metrics {
        var m = l.m;
        m.n1 /= @max(l.width, 1);
        m.n2 /= @max(l.width, 1);
        m.mean_bpw = (m.n1 + m.n2) / 2;
        m.w1_hmse = l.total.w1.relative();
        m.w2_hmse = l.total.w2.relative();
        m.sqrelu = l.total.sq.relative();
        return m;
    }
};

fn reconstructPublicF32(inner: []u16, w: []f32, q: quant.Quantized, rate: format.Rate) void {
    const l = q.suh.len;
    const h = q.svh.len;
    const step = format.TILE * h;
    const words = h / format.TILE * rate.halfwords();
    for (0..l / format.TILE) |i| {
        format.reconstructInner(q.packed_out[i * words ..][0..words], format.TILE, h, rate, decoder, inner[0..step]);
        format.f16BitsSliceToF32(inner[0..step], w[i * step ..][0..step]);
    }
    quant.hadamardRows(f32, w, l, h);
    quant.hadamardCols(f32, w, l, h);
    var svh_stack: [8192]f32 = undefined;
    var svh_f32: []f32 = svh_stack[0..h];
    for (q.svh, svh_f32) |bits, *dst| dst.* = format.f16BitsToF32(bits);
    for (0..l) |r| {
        const sr: @Vector(8, f32) = @splat(format.f16BitsToF32(q.suh[r]));
        const row = w[r * h ..][0..h];
        var c: usize = 0;
        while (c + 8 <= h) : (c += 8) {
            const v: @Vector(8, f32) = row[c..][0..8].*;
            const sc: @Vector(8, f32) = svh_f32[c..][0..8].*;
            row[c..][0..8].* = v * sr * sc;
        }
        while (c < h) : (c += 1) row[c] *= sr[0] * svh_f32[c];
    }
}

fn decodedRows(inner: []u16, w: []f32, x: []f32, y: []f32, q: quant.Quantized, rate: format.Rate) void {
    const l = q.suh.len;
    const h = q.svh.len;
    // Widen one tile row while hot instead of staging a second full matrix.
    const step = format.TILE * h;
    const words = h / format.TILE * rate.halfwords();
    for (0..l / format.TILE) |i| {
        format.reconstructInner(q.packed_out[i * words ..][0..words], format.TILE, h, rate, decoder, inner[0..step]);
        format.f16BitsSliceToF32(inner[0..step], w[i * step ..][0..step]);
    }
    for (x, 0..) |*v, i| v.* *= format.f16BitsToF32(q.suh[i % l]);
    for (0..x.len / 128) |i| format.hadamard128(x[i * 128 ..][0..128]);
    project(x, w, y, l, h);
    for (0..y.len / 128) |i| format.hadamard128(y[i * 128 ..][0..128]);
    for (y, 0..) |*v, i| v.* *= format.f16BitsToF32(q.svh[i % h]);
}

const Bank = struct {
    trellis: usize,
    suh: usize,
    svh: usize,
    fn reserve(sh: *base.Shard, key: Bytes, count: usize, in: usize, out: usize, n: usize) !Bank {
        const a = sh.owner.a;
        return .{
            .trellis = try sh.reserve(try fmt(a, "{s}.trellis_pm", .{key}), "U16", &.{ count, out / 32, in / 16, 2, n }),
            .suh = try sh.reserve(try fmt(a, "{s}.suh", .{key}), "F16", &.{ count, in }),
            .svh = try sh.reserve(try fmt(a, "{s}.svh", .{key}), "F16", &.{ count, out }),
        };
    }
    fn store(b: Bank, a: Alloc, sh: *base.Shard, index: usize, q: quant.Quantized, n: usize) !void {
        for ([2][]const u16{ q.suh, q.svh }) |signs| for (signs) |bits| {
            if (bits & 0x7c00 == 0x7c00) return error.InvalidScale;
        };
        const pm = try a.alloc(u16, q.packed_out.len);
        api.group_layout.tileMajor(u16, pm, q.packed_out, q.suh.len / 16, q.svh.len / 16, n);
        for ([3]usize{ b.trellis, b.suh, b.svh }, [3][]const u16{ pm, q.suh, q.svh }) |pos, values| {
            const data = std.mem.sliceAsBytes(values);
            try sh.write(pos + index * data.len, data);
        }
    }
};

// Local diagonal Fisher for the first projection. The derivative of the
// capped squared ReLU is 2y(1-y²/256) on the positive half.
fn scales(a: Alloc, x: []const f32, y: []f32, weights: []const f32, w1: []const f32, w2: []const f32, l: usize, h: usize, alive: usize) ![]f32 {
    ensureActivationLuts();
    project(x, w1, y, l, h);
    const f = try a.alloc(f32, h);
    @memset(f, 0);
    for (weights, 0..) |weight, r| {
        const wsq = weight * weight;
        if (wsq == 0) continue;
        const row = y[r * h ..][0..alive];
        for (row, f[0..alive]) |z, *v| {
            if (z > 0) v.* += wsq * gradSqLut(z);
        }
    }
    for (f[0..alive], 0..) |*v, j| {
        var norm_v: @Vector(8, f32) = @splat(0);
        const w2_row = w2[j * l ..][0..l];
        var k: usize = 0;
        while (k + 8 <= l) : (k += 8) {
            const wv: @Vector(8, f32) = w2_row[k..][0..8].*;
            norm_v += wv * wv;
        }
        var norm: f32 = @reduce(.Add, norm_v);
        while (k < l) : (k += 1) norm += w2_row[k] * w2_row[k];
        v.* *= norm;
    }
    const s = try a.alloc(f32, h);
    // Padding must not shift the geometric mean or the Fisher clamp.
    const live = if (alive == h) w1 else blk: {
        const compact = try a.alloc(f32, l * alive);
        for (0..l) |i| @memcpy(compact[i * alive ..][0..alive], w1[i * h ..][0..alive]);
        break :blk compact;
    };
    @import("../core/fisher.zig").scalesWithConfig(live, l, alive, f[0..alive], s[0..alive], .{ .max_ratio = 2 });
    @memset(s[alive..], 0);
    return s;
}

const max_batch = 16;

extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: *usize, newp: ?*anyopaque, newlen: usize) c_int;

fn batchBudgetBytes() usize {
    if (@import("builtin").os.tag == .macos and !@import("build_options").test_seams) {
        var mem: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (sysctlbyname("hw.memsize", &mem, &len, null, 0) == 0 and len == @sizeOf(u64)) {
            if (mem >= 192 << 30) return 48 << 30;
            if (mem >= 96 << 30) return 24 << 30;
        }
    }
    return 16 << 30;
}

fn batchLen(ids: []const u32, starts: []const usize, l: usize, h: usize, source_h: usize) usize {
    return batchLenBudget(ids, starts, l, h, source_h, 16 << 30);
}

fn batchLenBudget(ids: []const u32, starts: []const usize, l: usize, h: usize, source_h: usize, budget: usize) usize {
    // Budget for source, activations, both projections and LDLQ factor scratch.
    // Metal search has separate ring buffers.
    const dim = @max(l, h);
    const fixed = 4 * (l * source_h + 10 * l * h + 8 * dim * dim);
    var remaining: usize = budget;
    for (ids[0..@min(ids.len, max_batch)], 0..) |id, i| {
        const cost = fixed + 4 * (starts[id + 1] - starts[id]) * (l + h + @max(l, h) + 1);
        if (cost > remaining) return i;
        remaining -= cost;
    }
    return @min(ids.len, max_batch);
}

const PhaseProfile = struct {
    enabled: bool = false,
    io: Io = undefined,
    rows_ns: u64 = 0,
    prepare_ns: std.atomic.Value(u64) = .init(0),
    prep_load_ns: std.atomic.Value(u64) = .init(0),
    prep_gather_ns: std.atomic.Value(u64) = .init(0),
    prep_mat_ns: std.atomic.Value(u64) = .init(0),
    prep_gram1_ns: std.atomic.Value(u64) = .init(0),
    prep_scales_ns: std.atomic.Value(u64) = .init(0),
    qbatch_w1_ns: u64 = 0,
    qb1_stages: stages_mod.Stages = .{},
    up_ns: std.atomic.Value(u64) = .init(0),
    up_bank_ns: std.atomic.Value(u64) = .init(0),
    up_decode_ns: std.atomic.Value(u64) = .init(0),
    up_qual_ns: std.atomic.Value(u64) = .init(0),
    up_gram2_ns: std.atomic.Value(u64) = .init(0),
    qbatch_w2_ns: u64 = 0,
    qb2_stages: stages_mod.Stages = .{},
    down_ns: std.atomic.Value(u64) = .init(0),
    down_bank_ns: std.atomic.Value(u64) = .init(0),
    down_proj_ns: std.atomic.Value(u64) = .init(0),
    down_decode_ns: std.atomic.Value(u64) = .init(0),
    down_qual_ns: std.atomic.Value(u64) = .init(0),
    finish_ns: u64 = 0,
    batches: usize = 0,

    fn init(io: Io) PhaseProfile {
        return .{
            .enabled = !@import("build_options").test_seams and search.envEnabled("SUSHI_M5_PROFILE"),
            .io = io,
        };
    }

    fn now(self: *const PhaseProfile) Io.Timestamp {
        return if (self.enabled) Io.Timestamp.now(self.io, .awake) else .{ .nanoseconds = 0 };
    }

    fn elapsed(self: *const PhaseProfile, t0: Io.Timestamp) u64 {
        if (!self.enabled) return 0;
        const dt = Io.Timestamp.now(self.io, .awake).nanoseconds - t0.nanoseconds;
        return if (dt > 0) @intCast(dt) else 0;
    }

    fn addAtomic(self: *const PhaseProfile, dst: *std.atomic.Value(u64), t0: Io.Timestamp) void {
        if (self.enabled) _ = dst.fetchAdd(self.elapsed(t0), .monotonic);
    }

    fn report(self: *const PhaseProfile, prefix: Bytes) void {
        if (!self.enabled) return;
        const s = struct {
            fn f(ns: u64) f64 {
                return @as(f64, @floatFromInt(ns)) / 1e9;
            }
        }.f;
        std.debug.print(
            "[mistral5-stq-prof] {s} batches={d} | rows={d:.2}s | prep={d:.2}s (cpu-sum: load={d:.2}s gather={d:.2}s mat={d:.2}s scales={d:.2}s | gram1={d:.2}s) | " ++
                "qb1={d:.2}s | up={d:.2}s (cpu-sum: bank={d:.2}s dec={d:.2}s qual={d:.2}s | gram2={d:.2}s) | qb2={d:.2}s | " ++
                "down={d:.2}s (cpu-sum: bank={d:.2}s proj={d:.2}s dec={d:.2}s qual={d:.2}s) | fin={d:.2}s\n",
            .{
                prefix,                                 self.batches,
                s(self.rows_ns),                        s(self.prepare_ns.load(.monotonic)),
                s(self.prep_load_ns.load(.monotonic)),  s(self.prep_gather_ns.load(.monotonic)),
                s(self.prep_mat_ns.load(.monotonic)),   s(self.prep_scales_ns.load(.monotonic)),
                s(self.prep_gram1_ns.load(.monotonic)), s(self.qbatch_w1_ns),
                s(self.up_ns.load(.monotonic)),         s(self.up_bank_ns.load(.monotonic)),
                s(self.up_decode_ns.load(.monotonic)),  s(self.up_qual_ns.load(.monotonic)),
                s(self.up_gram2_ns.load(.monotonic)),   s(self.qbatch_w2_ns),
                s(self.down_ns.load(.monotonic)),       s(self.down_bank_ns.load(.monotonic)),
                s(self.down_proj_ns.load(.monotonic)),  s(self.down_decode_ns.load(.monotonic)),
                s(self.down_qual_ns.load(.monotonic)),  s(self.finish_ns),
            },
        );
        var buf1: [512]u8 = undefined;
        var w1 = Io.Writer.fixed(&buf1);
        self.qb1_stages.write(&w1) catch {};
        var buf2: [512]u8 = undefined;
        var w2 = Io.Writer.fixed(&buf2);
        self.qb2_stages.write(&w2) catch {};
        std.debug.print("[mistral5-stq-prof]   qb1 stages: {s}\n[mistral5-stq-prof]   qb2 stages: {s}\n", .{ w1.buffered(), w2.buffered() });
    }
};

const MetalGramScratch = struct {
    x_buf: ctx.ReusableBuf = .{},
    g_buf: ctx.ReusableBuf = .{},

    fn deinit(self: *MetalGramScratch) void {
        if (self.x_buf.buf == null and self.g_buf.buf == null) return;
        const mctx = ctx.default() catch return;
        self.x_buf.deinit(mctx);
        self.g_buf.deinit(mctx);
    }
};

fn diagQuadBound(hmat: []const f32, m: []const f32, h: usize, l: usize) f64 {
    var total: f64 = 0;
    for (0..h) |r| {
        const d: f64 = @abs(@as(f64, hmat[r * h + r]));
        const row = m[r * l ..][0..l];
        var acc: @Vector(4, f64) = @splat(0);
        var c: usize = 0;
        while (c + 4 <= l) : (c += 4) {
            const v: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), row[c..][0..4].*));
            acc += v * v;
        }
        var norm2: f64 = @reduce(.Add, acc);
        while (c < l) : (c += 1) {
            const v: f64 = row[c];
            norm2 += v * v;
        }
        total += d * norm2;
    }
    return total;
}

/// Evaluate W2 projection energy via H2 = Y^T Y when well-conditioned, falling back
/// to exact direct row projection `Y @ W2` / `Y @ W2_pub` whenever FP32 cancellation
/// or non-finite intermediates could degrade precision.
fn evalW2Quality(
    a: Alloc,
    y: []const f32,
    x_buf: []f32,
    h2: []const f32,
    w2: []const f32,
    w2_pub: []const f32,
    h: usize,
    l: usize,
    use_h2: bool,
    out: *Energy,
) !bool {
    if (use_h2) {
        const tmp = try a.alloc(f32, h * l);
        const diff = try a.alloc(f32, h * l);
        var idx: usize = 0;
        while (idx + 8 <= diff.len) : (idx += 8) {
            diff[idx..][0..8].* = @as(@Vector(8, f32), w2_pub[idx..][0..8].*) - @as(@Vector(8, f32), w2[idx..][0..8].*);
        }
        while (idx < diff.len) : (idx += 1) diff[idx] = w2_pub[idx] - w2[idx];
        project(h2, w2, tmp, h, l);
        const sig = dotF64(w2, tmp);
        project(h2, diff, tmp, h, l);
        const noi = dotF64(diff, tmp);
        const sig_bound = diagQuadBound(h2, w2, h, l);
        const noi_bound = diagQuadBound(h2, diff, h, l);
        const cancel_thresh: f64 = 1e-3;
        const sig_ok = std.math.isFinite(sig) and sig >= 0 and (sig_bound == 0 or sig > cancel_thresh * sig_bound);
        const noi_ok = std.math.isFinite(noi) and noi >= 0 and (noi_bound == 0 or noi > cancel_thresh * noi_bound);
        if (sig_ok and noi_ok) {
            out.signal += sig;
            out.noise += noi;
            return true;
        }
    }
    // Direct exact row projection fallback (handles small M <= h and ill-conditioned/cancelling Grams).
    project(y, w2, x_buf, h, l);
    const got = try a.alloc(f32, x_buf.len);
    project(y, w2_pub, got, h, l);
    var direct: Energy = .{};
    addEnergyVec(&direct, x_buf, got);
    if (!std.math.isFinite(direct.signal) or !std.math.isFinite(direct.noise)) return error.InvalidMetrics;
    out.signal += direct.signal;
    out.noise += direct.noise;
    return false;
}

const GramSlice = struct {
    slot_idx: usize,
    row_start: usize,
    row_count: usize,
    first_slice: bool,
    last_slice: bool,
};

const GramPass = struct {
    slices_start: usize,
    slices_len: usize,
    x_bytes: usize,
    g_slots: usize,
};

const GramPlan = struct {
    slices: []GramSlice,
    passes: []GramPass,
};

fn planGramChunks(a: Alloc, active_idx: []const usize, counts: []const usize, width: usize, cap_bytes: usize) !GramPlan {
    const row_bytes = width * @sizeOf(f32);
    const aligned_row_bytes = std.mem.alignForward(usize, row_bytes, 256);
    const effective_cap = @max(cap_bytes, aligned_row_bytes);
    // Largest row count whose 256-byte-aligned byte length fits within effective_cap.
    const max_rows_per_slice = @max(1, (effective_cap - (effective_cap % 256)) / row_bytes);

    var slices: std.ArrayList(GramSlice) = .empty;
    var passes: std.ArrayList(GramPass) = .empty;

    var pos: usize = 0;
    while (pos < active_idx.len) {
        const c0 = counts[pos];
        const b0 = std.mem.alignForward(usize, c0 * row_bytes, 256);
        if (b0 > effective_cap) {
            // Split oversized single expert into row slices that each fit strictly within effective_cap.
            var row_off: usize = 0;
            while (row_off < c0) {
                const take = @min(max_rows_per_slice, c0 - row_off);
                const slice_bytes = std.mem.alignForward(usize, take * row_bytes, 256);
                const start_idx = slices.items.len;
                try slices.append(a, .{
                    .slot_idx = active_idx[pos],
                    .row_start = row_off,
                    .row_count = take,
                    .first_slice = row_off == 0,
                    .last_slice = row_off + take == c0,
                });
                try passes.append(a, .{
                    .slices_start = start_idx,
                    .slices_len = 1,
                    .x_bytes = slice_bytes,
                    .g_slots = 1,
                });
                row_off += take;
            }
            pos += 1;
            continue;
        }
        // Pack as many whole normal experts as fit strictly within effective_cap.
        const start_idx = slices.items.len;
        var total_x: usize = 0;
        var count_in_pass: usize = 0;
        while (pos < active_idx.len) {
            const c = counts[pos];
            const xb = std.mem.alignForward(usize, c * row_bytes, 256);
            if (xb > effective_cap) break;
            if (count_in_pass > 0 and total_x + xb > effective_cap) break;
            try slices.append(a, .{
                .slot_idx = active_idx[pos],
                .row_start = 0,
                .row_count = c,
                .first_slice = true,
                .last_slice = true,
            });
            total_x += xb;
            count_in_pass += 1;
            pos += 1;
        }
        try passes.append(a, .{
            .slices_start = start_idx,
            .slices_len = count_in_pass,
            .x_bytes = total_x,
            .g_slots = count_in_pass,
        });
    }
    return .{
        .slices = try slices.toOwnedSlice(a),
        .passes = try passes.toOwnedSlice(a),
    };
}

fn finalizeGram(g: []f32, width: usize) !bool {
    var observed = false;
    for (0..width) |i| {
        const d = g[i * width + i];
        if (!std.math.isFinite(d)) return error.InvalidHessian;
        observed = observed or d > 0;
    }
    if (observed) return true;
    @memset(g, 0);
    for (0..width) |i| g[i * width + i] = 1;
    return false;
}

const Slot = struct {
    arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator),
    failure: ?anyerror = null,
    job: ?search.TensorJob = null,
    result: usize = undefined,
    x: []f32 = undefined,
    y: []f32 = undefined,
    y_owned: ?[]f32 = null,
    ref_rows_owned: ?[]f32 = null,
    weights: []f32 = undefined,
    w1: []f32 = undefined,
    w2: []f32 = undefined,
    inner: []u16 = undefined,
    ref_rows: []f32 = undefined,
    h2_observed: bool = false,
    use_h2_qual: bool = false,
    quality: Quality = .{},

    fn deinit(s: *Slot) void {
        if (s.y_owned) |buf| {
            std.heap.page_allocator.free(buf);
            s.y_owned = null;
        }
        if (s.ref_rows_owned) |buf| {
            std.heap.page_allocator.free(buf);
            s.ref_rows_owned = null;
        }
        s.arena.deinit();
    }

    fn prepareCpu(s: *Slot, b: *Batch, id: usize) !void {
        const scope = blas.BlasSingleThreadScope.enter(b.ids.len > 1);
        defer scope.exit();
        const prof = b.prof;
        const a = s.arena.allocator();
        const l = b.c.expert_latent_dim;
        const h: usize = b.entry.hidden;
        const t_load = prof.now();
        const expert = try Expert.load(a, b.src, b.prefix, id, b.c);
        prof.addAtomic(&prof.prep_load_ns, t_load);
        if (h != padded(expert.ids.len)) return error.SourceChanged;
        if (expert.ids.len == 0) return;
        const t_gather = prof.now();
        const rows = b.rows;
        const routes = rows.order[rows.starts[id]..rows.starts[id + 1]];
        s.x = try a.alloc(f32, routes.len * l);
        s.weights = try a.alloc(f32, routes.len);
        for (routes, 0..) |slot, i| {
            const start = slot / b.c.num_experts_per_tok * l;
            widenBf16(s.x[i * l ..][0..l], rows.x[start..][0..l]);
            s.weights[i] = rows.weights[slot];
        }
        prof.addAtomic(&prof.prep_gather_ns, t_gather);
        const t_mat = prof.now();
        const w1, s.w2 = try expert.matrices(a, l, h);
        s.w1 = w1;
        s.ref_rows_owned = try std.heap.page_allocator.alloc(f32, routes.len * @max(l, h));
        s.ref_rows = s.ref_rows_owned.?;
        s.y = s.ref_rows[0 .. routes.len * h];
        prof.addAtomic(&prof.prep_mat_ns, t_mat);
        const name = try fmt(a, "{s}.{d}.w1", .{ b.prefix, id });
        const sign = try quant.signs(a, 0x5eed_e3c0_de00_0001, name, l + h);
        const g = try a.alloc(f32, l * l);
        const t_sc = prof.now();
        const out_scales = try scales(a, s.x, s.y, s.weights, w1, s.w2, l, h, expert.ids.len);
        prof.addAtomic(&prof.prep_scales_ns, t_sc);
        s.job = .{ .w = w1, .h = g, .sign_in = sign[0..l], .sign_out = sign[l..], .out_scales = out_scales };
    }

    fn storeCpu(s: *Slot, b: *Batch, i: usize, p: usize) !void {
        if (s.job == null) return;
        const scope = blas.BlasSingleThreadScope.enter(b.ids.len > 1);
        defer scope.exit();
        const prof = b.prof;
        const a = s.arena.allocator();
        const q = b.results[s.result];
        const rate = format.Rate{ .n = if (p == 0) b.entry.n1 else b.entry.n2 };
        // Shard.write is positional. Each slot owns disjoint ranges in all three tensors.
        const t_bank = prof.now();
        try b.banks[p].store(a, b.sh, b.offset + i, q, rate.n);
        prof.addAtomic(if (p == 0) &prof.up_bank_ns else &prof.down_bank_ns, t_bank);
        if (s.weights.len == 0) {
            if (p == 0) {
                const h = q.svh.len;
                const l = q.suh.len;
                const name = try fmt(a, "{s}.{d}.w2", .{ b.prefix, b.ids[i] });
                const sign = try quant.signs(a, 0x5eed_e3c0_de00_0001, name, h + l);
                s.job = .{ .w = s.w2, .h = try a.alloc(f32, h * h), .sign_in = sign[0..h], .sign_out = sign[h..] };
            }
            return;
        }
        // scales left X W1 in y. Reuse the retired W1 storage for both decodes.
        if (p == 0) {
            const h = q.svh.len;
            const l = q.suh.len;
            const t_dec = prof.now();
            s.inner = try a.alloc(u16, format.TILE * @max(l, h));
            const got = try std.heap.page_allocator.alloc(f32, s.y.len);
            s.y_owned = got;
            reconstructPublicF32(s.inner, s.w1, q, rate);
            project(s.x, s.w1, got, l, h);
            prof.addAtomic(&prof.up_decode_ns, t_dec);
            const t_q = prof.now();
            s.quality.up(s.y, got);
            if (s.weights.len > h) {
                // Free the retired X@W1 buffer immediately; down() will evaluate W2 quality via H2.
                if (s.ref_rows_owned) |buf| {
                    std.heap.page_allocator.free(buf);
                    s.ref_rows_owned = null;
                    s.ref_rows = &.{};
                }
            }
            s.y = got;
            for (s.weights, 0..) |weight, r| {
                const wv: @Vector(8, f32) = @splat(weight);
                const row = s.y[r * h ..][0..h];
                var c: usize = 0;
                while (c + 8 <= h) : (c += 8) row[c..][0..8].* = @as(@Vector(8, f32), row[c..][0..8].*) * wv;
                while (c < h) : (c += 1) row[c] *= weight;
            }
            prof.addAtomic(&prof.up_qual_ns, t_q);
            const name = try fmt(a, "{s}.{d}.w2", .{ b.prefix, b.ids[i] });
            const sign = try quant.signs(a, 0x5eed_e3c0_de00_0001, name, h + l);
            s.job = .{ .w = s.w2, .h = try a.alloc(f32, h * h), .sign_in = sign[0..h], .sign_out = sign[h..] };
            return;
        } else {
            if (!s.h2_observed) return;
            const h = q.suh.len;
            const l = q.svh.len;
            const t_dec = prof.now();
            reconstructPublicF32(s.inner, s.w1, q, rate);
            prof.addAtomic(&prof.down_decode_ns, t_dec);
            const t_proj = prof.now();
            _ = try evalW2Quality(a, s.y, s.x, s.job.?.h, s.w2, s.w1, h, l, s.use_h2_qual, &s.quality.w2);
            prof.addAtomic(&prof.down_proj_ns, t_proj);
            return;
        }
    }
};

const Batch = struct {
    src: *const base.Source,
    sh: *base.Shard,
    banks: [2]Bank,
    offset: usize,
    ids: []const u32,
    rows: Rows,
    c: Config,
    prefix: Bytes,
    entry: plan.Entry,
    cpu: bool,
    prof: *PhaseProfile = undefined,
    gram_scratch: ?*MetalGramScratch = null,
    slots: [max_batch]Slot = @splat(.{}),
    results: [max_batch]quant.Quantized = undefined,
    live: usize = 0,
    has_results: bool = false,
    active: bool = false,
    phase: Phase = .prepare,
    const Phase = enum { prepare, up, down };

    fn deinitResults(b: *Batch) void {
        if (!b.has_results) return;
        const allocator = std.heap.page_allocator;
        for (b.results[0..b.live]) |*q| q.deinit(allocator);
        b.has_results = false;
        b.live = 0;
    }

    fn deinitAll(b: *Batch) void {
        if (!b.active) return;
        b.deinitResults();
        for (b.slots[0..b.ids.len]) |*s| s.deinit();
        b.active = false;
    }

    fn finishQuality(b: *Batch, quality: *LayerQuality) void {
        for (b.ids, b.slots[0..b.ids.len]) |id, *slot| {
            quality.add(id, b.entry, if (slot.job != null) slot.quality else null);
        }
    }

    fn work(b: *Batch, i: usize) void {
        const s = &b.slots[i];
        const result = switch (b.phase) {
            .prepare => s.prepareCpu(b, b.ids[i]),
            .up => s.storeCpu(b, i, 0),
            .down => s.storeCpu(b, i, 1),
        };
        result catch |err| {
            s.failure = err;
        };
    }

    fn runCpuPhase(b: *Batch, pool: *Pool, phase: Phase) !void {
        b.phase = phase;
        pool.run(b.ids.len, b, work);
        for (b.slots[0..b.ids.len]) |s| if (s.failure) |err| return err;
    }

    fn markH2QualEligible(b: *Batch) void {
        const h: usize = b.entry.hidden;
        for (b.slots[0..b.ids.len]) |*s| {
            if (s.job != null and s.weights.len > h) {
                s.use_h2_qual = true;
            }
        }
    }

    fn runQuantize(b: *Batch, pool: *Pool, up: bool, prec: gpu_factor.Precision, pin_pass: u32) !void {
        const prof = b.prof;
        const slots = b.slots[0..b.ids.len];
        var jobs: [max_batch]search.TensorJob = undefined;
        var live: usize = 0;
        for (slots) |*s| if (s.job) |job| {
            s.result = live;
            jobs[live] = job;
            live += 1;
        };
        b.live = live;
        if (live == 0) return;
        const l = b.c.expert_latent_dim;
        const h: usize = b.entry.hidden;
        const rate = format.Rate{ .n = if (up) b.entry.n1 else b.entry.n2 };
        const in_dim = if (up) l else h;
        const out_dim = if (up) h else l;
        const allocator = std.heap.page_allocator;
        const stg: ?*stages_mod.Stages = if (prof.enabled) (if (up) &prof.qb1_stages else &prof.qb2_stages) else null;
        const t_qb = prof.now();
        var lap = stages_mod.Lap.start(stg);
        var prepared = try search.prepareBatch(allocator, pool, jobs[0..live], in_dim, out_dim, .auto, prec);
        defer prepared.deinit();
        lap.mark(.prep);
        try search.finishBatch(allocator, pool, &prepared, rate, decoder, pin_pass, stg, b.results[0..live], null);
        b.has_results = true;
        if (up) prof.qbatch_w1_ns += prof.elapsed(t_qb) else prof.qbatch_w2_ns += prof.elapsed(t_qb);
    }

    fn computeGrams(b: *Batch, pool: *Pool, which_w2: bool) !void {
        const width = if (which_w2) @as(usize, b.entry.hidden) else b.c.expert_latent_dim;
        const prof = b.prof;
        const t_g = prof.now();
        defer prof.addAtomic(if (which_w2) &prof.up_gram2_ns else &prof.prep_gram1_ns, t_g);

        if (b.cpu) {
            const CpuWork = struct {
                batch: *Batch,
                width: usize,
                w2: bool,
                fn run(wctx: *@This(), i: usize) void {
                    const s = &wctx.batch.slots[i];
                    if (s.job == null) return;
                    const x = if (wctx.w2) s.y else s.x;
                    const g = @constCast(s.job.?.h);
                    const count = x.len / wctx.width;
                    if (count != 0) {
                        cpuGram(x, wctx.width, g);
                        const obs = finalizeGram(g, wctx.width) catch |err| {
                            s.failure = err;
                            return;
                        };
                        if (wctx.w2) s.h2_observed = obs;
                    } else {
                        @memset(g, 0);
                        for (0..wctx.width) |k| g[k * wctx.width + k] = 1;
                        if (wctx.w2) s.h2_observed = false;
                    }
                }
            };
            var cw = CpuWork{ .batch = b, .width = width, .w2 = which_w2 };
            pool.run(b.ids.len, &cw, CpuWork.run);
            for (b.slots[0..b.ids.len]) |s| if (s.failure) |err| return err;
            return;
        }

        // Direct batched Metal SYRK using layer-reusable unified buffers (no RowsHessians / gather / alloc churn).
        var local_scratch: MetalGramScratch = .{};
        defer local_scratch.deinit();
        const scratch = b.gram_scratch orelse &local_scratch;
        const mctx = try ctx.default();
        const pipes = try ops.pipelines(mctx);

        var active_idx: [max_batch]usize = undefined;
        var active_counts: [max_batch]usize = undefined;
        var active_n: usize = 0;
        for (0..b.ids.len) |i| {
            const s = &b.slots[i];
            if (s.job == null) continue;
            const x = if (which_w2) s.y else s.x;
            const count = x.len / width;
            if (count == 0) {
                const g = @constCast(s.job.?.h);
                @memset(g, 0);
                for (0..width) |k| g[k * width + k] = 1;
                if (which_w2) s.h2_observed = false;
                continue;
            }
            active_idx[active_n] = i;
            active_counts[active_n] = count;
            active_n += 1;
        }
        if (active_n == 0) return;

        const g_stride_bytes = std.mem.alignForward(usize, width * width * @sizeOf(f32), 256);
        const chunk_cap_bytes: usize = 1 << 30; // strict 1 GiB input scratch cap per Metal pass
        const row_bytes = width * @sizeOf(f32);
        var plan_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer plan_arena.deinit();
        const gplan = try planGramChunks(plan_arena.allocator(), active_idx[0..active_n], active_counts[0..active_n], width, chunk_cap_bytes);

        for (gplan.passes) |gp| {
            const pass_slices = gplan.slices[gp.slices_start..][0..gp.slices_len];
            var x_offs: [max_batch]usize = undefined;
            var off: usize = 0;
            for (pass_slices, 0..) |sl, k| {
                x_offs[k] = off;
                off += std.mem.alignForward(usize, sl.row_count * row_bytes, 256);
            }
            const xm = try scratch.x_buf.ensure(mctx, gp.x_bytes);
            const gm = try scratch.g_buf.ensure(mctx, gp.g_slots * g_stride_bytes);

            const CopyIn = struct {
                batch: *Batch,
                slices: []const GramSlice,
                offs: []const usize,
                dst: []u8,
                width: usize,
                w2: bool,
                fn run(cctx: *const @This(), k: usize) void {
                    const sl = cctx.slices[k];
                    const s = &cctx.batch.slots[sl.slot_idx];
                    const x = if (cctx.w2) s.y else s.x;
                    const src_slice = x[sl.row_start * cctx.width ..][0 .. sl.row_count * cctx.width];
                    const src_bytes = std.mem.sliceAsBytes(src_slice);
                    @memcpy(cctx.dst[cctx.offs[k]..][0..src_bytes.len], src_bytes);
                }
            };
            const ci = CopyIn{ .batch = b, .slices = pass_slices, .offs = x_offs[0..gp.slices_len], .dst = xm.bytes(), .width = width, .w2 = which_w2 };
            pool.run(gp.slices_len, &ci, CopyIn.run);

            const pass = try mctx.beginSecondary();
            for (pass_slices, 0..) |sl, k| {
                const beta: f32 = if (sl.first_slice) 0.0 else 1.0;
                ops.encodeSyrkAta(pass, pipes, .at(xm, x_offs[k]), .f32, .at(gm, k * g_stride_bytes), sl.row_count, width, 1.0, beta);
            }
            try pass.commit().wait();

            const CopyOut = struct {
                batch: *Batch,
                slices: []const GramSlice,
                src: []const u8,
                g_stride: usize,
                width: usize,
                w2: bool,
                fn run(cctx: *const @This(), k: usize) void {
                    const sl = cctx.slices[k];
                    if (!sl.last_slice) return;
                    const s = &cctx.batch.slots[sl.slot_idx];
                    const g = @constCast(s.job.?.h);
                    const bytes = g.len * @sizeOf(f32);
                    @memcpy(std.mem.sliceAsBytes(g), cctx.src[k * cctx.g_stride ..][0..bytes]);
                    const obs = finalizeGram(g, cctx.width) catch |err| {
                        s.failure = err;
                        return;
                    };
                    if (cctx.w2) s.h2_observed = obs;
                }
            };
            const co = CopyOut{ .batch = b, .slices = pass_slices, .src = gm.bytes(), .g_stride = g_stride_bytes, .width = width, .w2 = which_w2 };
            pool.run(gp.slices_len, &co, CopyOut.run);
            for (pass_slices) |sl| if (b.slots[sl.slot_idx].failure) |err| return err;
        }
    }

    fn dispatch(b: *Batch, pool: *Pool, phase: Phase) !void {
        try b.runCpuPhase(pool, phase);
        if (phase == .prepare) {
            try b.computeGrams(pool, false);
        } else if (phase == .up) {
            try b.computeGrams(pool, true);
            b.markH2QualEligible();
        }
    }
};

fn runGroupPipelined(
    gpu_pool: *Pool,
    bg_pool: *Pool,
    src: *const base.Source,
    sh: *base.Shard,
    banks: [2]Bank,
    group_ids: []const u32,
    r: Rows,
    c: Config,
    prefix: Bytes,
    e: plan.Entry,
    cpu: bool,
    prof: *PhaseProfile,
    gram_scratch: *MetalGramScratch,
    quality: *LayerQuality,
    prec: gpu_factor.Precision,
    pin_pass: u32,
    budget: usize,
) !void {
    const l = c.expert_latent_dim;
    const Range = struct { off: usize, len: usize };
    var ranges: [512]Range = undefined;
    var n_batches: usize = 0;
    var first: usize = 0;
    while (first < group_ids.len) {
        const len = batchLenBudget(group_ids[first..], r.starts, l, e.hidden, c.expert_hidden_dim, budget);
        if (len == 0) return error.BatchTooLarge;
        ranges[n_batches] = .{ .off = first, .len = len };
        n_batches += 1;
        first += len;
    }
    if (n_batches == 0) return;

    var ring: [3]Batch = undefined;
    for (&ring) |*slot| slot.* = .{
        .src = src,
        .sh = sh,
        .banks = banks,
        .offset = 0,
        .ids = &.{},
        .rows = r,
        .c = c,
        .prefix = prefix,
        .entry = e,
        .cpu = cpu,
        .prof = prof,
        .gram_scratch = gram_scratch,
        .active = false,
    };
    defer for (&ring) |*slot| slot.deinitAll();

    const initBatch = struct {
        fn f(dst: *Batch, b_src: *const base.Source, b_sh: *base.Shard, b_banks: [2]Bank, range: Range, g_ids: []const u32, b_r: Rows, b_c: Config, b_prefix: Bytes, b_e: plan.Entry, b_cpu: bool, b_prof: *PhaseProfile, b_scratch: *MetalGramScratch) void {
            dst.* = .{
                .src = b_src,
                .sh = b_sh,
                .banks = b_banks,
                .offset = range.off,
                .ids = g_ids[range.off..][0..range.len],
                .rows = b_r,
                .c = b_c,
                .prefix = b_prefix,
                .entry = b_e,
                .cpu = b_cpu,
                .prof = b_prof,
                .gram_scratch = b_scratch,
                .active = true,
            };
        }
    }.f;

    const BgJob = struct {
        pool: *Pool,
        down_b: ?*Batch = null,
        up_b: ?*Batch = null,
        prep_b: ?*Batch = null,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            if (self.down_b) |b| {
                const t0 = b.prof.now();
                b.runCpuPhase(self.pool, .down) catch |err| {
                    self.err = err;
                    return;
                };
                b.prof.addAtomic(&b.prof.down_ns, t0);
            }
            if (self.up_b) |b| {
                const t0 = b.prof.now();
                b.runCpuPhase(self.pool, .up) catch |err| {
                    self.err = err;
                    return;
                };
                b.prof.addAtomic(&b.prof.up_ns, t0);
            }
            if (self.prep_b) |b| {
                const t0 = b.prof.now();
                b.runCpuPhase(self.pool, .prepare) catch |err| {
                    self.err = err;
                    return;
                };
                b.prof.addAtomic(&b.prof.prepare_ns, t0);
            }
        }
    };

    const overlap = bg_pool.threads.len > 0;
    // Prime batch 0 CPU preparation.
    prof.batches += 1;
    initBatch(&ring[0], src, sh, banks, ranges[0], group_ids, r, c, prefix, e, cpu, prof, gram_scratch);
    {
        const t0 = prof.now();
        try ring[0].runCpuPhase(bg_pool, .prepare);
        prof.addAtomic(&prof.prepare_ns, t0);
    }

    var k: usize = 0;
    while (k <= n_batches) : (k += 1) {
        // Phase A: GPU runs gram1 + qb1 on B_k; BG runs downCpu(B_{k-2}) + upCpu(B_{k-1}).
        var bg_a = BgJob{
            .pool = bg_pool,
            .down_b = if (k >= 2) &ring[(k - 2) % 3] else null,
            .up_b = if (k >= 1) &ring[(k - 1) % 3] else null,
        };
        const has_bg_a = bg_a.down_b != null or bg_a.up_b != null;
        var th_a: ?std.Thread = null;
        if (has_bg_a and overlap and k < n_batches) {
            th_a = std.Thread.spawn(.{}, BgJob.run, .{&bg_a}) catch null;
        }
        var main_err: ?anyerror = null;
        if (k < n_batches) {
            const bk = &ring[k % 3];
            blk: {
                const tg = prof.now();
                bk.computeGrams(gpu_pool, false) catch |err| {
                    main_err = err;
                    break :blk;
                };
                prof.addAtomic(&prof.prepare_ns, tg);
                bk.runQuantize(gpu_pool, true, prec, pin_pass) catch |err| {
                    main_err = err;
                    break :blk;
                };
            }
        }
        if (th_a) |th| th.join() else if (has_bg_a) bg_a.run();
        if (main_err) |err| return err;
        if (bg_a.err) |err| return err;

        if (k >= 2) {
            const b_done = &ring[(k - 2) % 3];
            b_done.finishQuality(quality);
            b_done.deinitAll();
        }
        if (k >= 1) {
            ring[(k - 1) % 3].deinitResults();
        }

        // Phase B: GPU runs gram2 + qb2 on B_{k-1}; BG runs prepareCpu(B_{k+1}).
        var bg_b = BgJob{ .pool = bg_pool };
        if (k + 1 < n_batches) {
            prof.batches += 1;
            const b_next = &ring[(k + 1) % 3];
            initBatch(b_next, src, sh, banks, ranges[k + 1], group_ids, r, c, prefix, e, cpu, prof, gram_scratch);
            bg_b.prep_b = b_next;
        }
        var th_b: ?std.Thread = null;
        if (bg_b.prep_b != null and overlap and k >= 1) {
            th_b = std.Thread.spawn(.{}, BgJob.run, .{&bg_b}) catch null;
        }
        main_err = null;
        if (k >= 1) {
            const b_prev = &ring[(k - 1) % 3];
            blk: {
                const tg = prof.now();
                b_prev.computeGrams(gpu_pool, true) catch |err| {
                    main_err = err;
                    break :blk;
                };
                b_prev.markH2QualEligible();
                prof.addAtomic(&prof.up_ns, tg);
                b_prev.runQuantize(gpu_pool, false, prec, pin_pass) catch |err| {
                    main_err = err;
                    break :blk;
                };
            }
        }
        if (th_b) |th| th.join() else if (bg_b.prep_b != null) bg_b.run();
        if (main_err) |err| return err;
        if (bg_b.err) |err| return err;
    }

    // Drain final batch's downCpu and quality.
    const b_last = &ring[(n_batches - 1) % 3];
    const t0 = prof.now();
    try b_last.runCpuPhase(bg_pool, .down);
    prof.addAtomic(&prof.down_ns, t0);
    b_last.finishQuality(quality);
    b_last.deinitAll();
}

fn layerInputBytes(src: *const base.Source, a: Alloc, layer: Layer, c: Config) !usize {
    var total: usize = 0;
    for ([_]Bytes{ "gate.weight", "router_biases" }) |suffix| {
        const key = try layer.router(a, suffix);
        if (src.entries.get(key)) |entry| total += try entry.desc.size();
    }
    for (0..c.num_experts) |id| {
        for ([_]Bytes{ "w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale" }) |suffix| {
            const key = try fmt(a, "{s}.{d}.{s}", .{ layer.prefix, id, suffix });
            if (src.entries.get(key)) |entry| total += try entry.desc.size();
        }
    }
    return total;
}

const LayerResult = struct {
    metrics: Metrics,
    output_bytes: usize,
    input_bytes: usize,
};

fn writeLayer(gpu_pool: *Pool, bg_pool: *Pool, w: *base.Writer, src: *const base.Source, cap: Io.Dir, c: Config, info: Capture, layer: Layer, recipe: QuantRecipe, provenance: Bytes) !?LayerResult {
    var prof = PhaseProfile.init(w.io);
    var gram_scratch = MetalGramScratch{};
    defer gram_scratch.deinit();
    var quality = LayerQuality{ .m = .{ .layer = layer.prefix, .provenance = provenance } };
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = c.expert_latent_dim;
    const ids = try a.alloc(u32, c.num_experts);
    try plan.permutation(layer.entries, ids);
    var sh = try w.start();
    defer sh.close();
    const t_rows = prof.now();
    const rows = if (!sh.reused) try Rows.load(a, w.io, cap, layer, info) else null;
    prof.rows_ns += prof.elapsed(t_rows);
    for ([_]Bytes{ "gate.weight", "router_biases" }) |suffix| {
        const key = try layer.router(a, suffix);
        const d = src.entries.get(key).?.desc;
        const data = try src.read(a, key);
        const stride = data.len / ids.len;
        const buf = try a.alloc(u8, data.len);
        for (ids, 0..) |id, i| @memcpy(buf[i * stride ..][0..stride], data[id * stride ..][0..stride]);
        try sh.put(key, d.dtype, d.shape, buf);
    }
    var meta: std.ArrayList([4]u32) = .empty;
    var start: usize = 0;
    const cpu = std.mem.eql(u8, hess.gramTag(), "|gram=accelerate");
    const budget = batchBudgetBytes();
    while (start < ids.len) {
        const e = layer.entries[ids[start]];
        var end = start + 1;
        while (end < ids.len and std.meta.eql(e, layer.entries[ids[end]])) end += 1;
        const count = end - start;
        var banks: [2]Bank = undefined;
        for (&banks, 0..) |*b, p| {
            const key = try fmt(a, "{s}.g{d}.w{d}", .{ layer.prefix, meta.items.len, p + 1 });
            b.* = try Bank.reserve(&sh, key, count, if (p == 0) l else e.hidden, if (p == 0) e.hidden else l, if (p == 0) e.n1 else e.n2);
        }
        try meta.append(a, .{ @intCast(count), e.hidden, e.n1, e.n2 });
        if (rows) |r| {
            try runGroupPipelined(gpu_pool, bg_pool, src, &sh, banks, ids[start..end], r, c, layer.prefix, e, cpu, &prof, &gram_scratch, &quality, recipe.factor_precision, recipe.pin_pass, budget);
        }
        start = end;
    }
    try sh.put(try fmt(a, "{s}.pair1_meta", .{layer.prefix}), "U32", &.{ meta.items.len, 4 }, std.mem.sliceAsBytes(meta.items));
    const metrics = quality.finish();
    if (!metrics.valid()) return error.InvalidMetrics;
    const t_fin = prof.now();
    try sh.finish();
    prof.finish_ns += prof.elapsed(t_fin);
    if (rows != null) prof.report(layer.prefix);
    w.stats.layers += 1;
    w.stats.experts += ids.len;
    if (rows == null) return null;
    return .{
        .metrics = metrics,
        .output_bytes = sh.pos,
        .input_bytes = try layerInputBytes(src, a, layer, c),
    };
}
fn padded(n: usize) u32 {
    return std.mem.alignForward(u32, @intCast(@max(1, n)), 128);
}

fn stamp(hash: *std.hash.Wyhash, name: Bytes, stat: Io.File.Stat) void {
    hash.update(name);
    hash.update(std.mem.asBytes(&stat.size));
    hash.update(std.mem.asBytes(&stat.mtime.nanoseconds));
    hash.update(std.mem.asBytes(&stat.inode));
}

fn discover(a: Alloc, io: Io, src: *const base.Source, cap: Io.Dir, info: Capture, hash: *std.hash.Wyhash) ![]Layer {
    var prefixes: std.array_hash_map.String(void) = .empty;
    for (src.entries.keys()) |key| if (std.mem.find(u8, key, ".experts.")) |i| {
        try prefixes.put(a, key[0 .. i + ".experts".len], {});
    };
    if (prefixes.count() != info.num_layers + @as(usize, @intFromBool(info.mtp_0 != null))) return error.InvalidCapture;
    const layers = try a.alloc(Layer, prefixes.count());
    for (prefixes.keys(), layers) |prefix, *layer| {
        const number: usize = if (std.mem.eql(u8, prefix, "mtp_layers.0.experts"))
            std.math.maxInt(usize)
        else if (std.mem.startsWith(u8, prefix, "layers.") and prefix.len > "layers..experts".len)
            try std.fmt.parseInt(u16, prefix["layers.".len .. prefix.len - ".experts".len], 10)
        else
            return error.InvalidLayer;
        layer.* = .{ .prefix = prefix, .number = number };
    }
    std.mem.sortUnstable(Layer, layers, {}, Layer.before);
    for (layers, 0..) |*layer, i| {
        const mtp = i == info.num_layers;
        if (mtp != (layer.number == std.math.maxInt(usize)) or (i != 0 and layer.number == layers[i - 1].number)) return error.InvalidLayer;
        const n = if (mtp) 0 else i;
        const tag: Bytes = if (mtp) "mtp-" else "";
        layer.files = .{ try fmt(a, "{s}-in-{d:0>2}.bf16", .{ if (mtp) "mtp" else "mlp", n }), try fmt(a, "{s}routes-{d:0>2}.u32", .{ tag, n }), try fmt(a, "{s}weights-{d:0>2}.f32", .{ tag, n }) };
        for (layer.files, 0..) |name, j| {
            const st = try cap.statFile(io, name, .{});
            if (st.size != info.tokens * (if (j == 0) info.latent * 2 else info.top_k * 4)) return error.InvalidCapture;
            stamp(hash, name, st);
        }
    }
    return layers;
}

fn allocate(pool: *Pool, a: Alloc, src: *const base.Source, c: Config, layers: []Layer, info: Capture, cfg: plan.Config, dense: usize) !void {
    const count = c.num_experts;
    const census = try a.alloc(plan.Expert, count * info.num_layers);
    const mtp = try a.alloc(plan.Entry, count);
    const layer_scores = try a.alloc([]const f32, layers.len);
    var fixed = plan.Fixed{ .trunk = dense };
    for (layers, 0..) |*layer, i| {
        // At most one four-word descriptor per expert.
        fixed.other += count * 16;
        for ([_]Bytes{ "gate.weight", "router_biases" }, 0..) |suffix, j| {
            const d = (src.entries.get(try layer.router(a, suffix)) orelse return error.MissingWeight).desc;
            if (d.shape.len != 2 - j or d.shape[0] != count or (j == 0 and d.shape[1] == 0)) return error.BadShape;
            if (!std.mem.eql(u8, d.dtype, if (j == 0) "BF16" else "F32")) return error.UnsupportedDtype;
            fixed.other += try d.size();
        }
        const scores = if (i == info.num_layers) info.mtp_0.? else info.layers.map.get(try fmt(a, "{d}", .{i})) orelse return error.InvalidCapture;
        if (scores.len != count) return error.InvalidCapture;
        for (scores) |score| if (!std.math.isFinite(score) or score < 0) return error.InvalidCapture;
        layer_scores[i] = scores;
    }
    const chunk_size: usize = @min(count, 64);
    const chunks_per_layer: usize = (count + chunk_size - 1) / chunk_size;
    const total_chunks = layers.len * chunks_per_layer;
    const failures = try a.alloc(?anyerror, total_chunks);
    @memset(failures, null);
    const CensusWork = struct {
        src: *const base.Source,
        c: Config,
        layers: []const Layer,
        scores: []const []const f32,
        num_layers: usize,
        cfg: plan.Config,
        count: usize,
        chunk_size: usize,
        chunks_per_layer: usize,
        census: []plan.Expert,
        mtp: []plan.Entry,
        failures: []?anyerror,

        fn run(self: *@This(), task_idx: usize) void {
            const i = task_idx / self.chunks_per_layer;
            const c_idx = task_idx % self.chunks_per_layer;
            const lo = c_idx * self.chunk_size;
            const hi = @min(lo + self.chunk_size, self.count);
            var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer scratch.deinit();
            const prefix = self.layers[i].prefix;
            const scores = self.scores[i];
            for (lo..hi) |id| {
                _ = scratch.reset(.retain_capacity);
                const e = Expert.load(scratch.allocator(), self.src, prefix, id, self.c) catch |err| {
                    self.failures[task_idx] = err;
                    return;
                };
                if (i == self.num_layers) {
                    const h = padded(e.ids.len);
                    self.mtp[id] = plan.Entry.split(h, 32, if (self.cfg.w1_bonus_n == 0) 0 else 8);
                } else {
                    self.census[i * self.count + id] = .{ .alive = @intCast(e.ids.len), .fisher = scores[id] };
                }
            }
        }
    };
    var cw = CensusWork{
        .src = src,
        .c = c,
        .layers = layers,
        .scores = layer_scores,
        .num_layers = info.num_layers,
        .cfg = cfg,
        .count = count,
        .chunk_size = chunk_size,
        .chunks_per_layer = chunks_per_layer,
        .census = census,
        .mtp = mtp,
        .failures = failures,
    };
    pool.run(total_chunks, &cw, CensusWork.run);
    for (failures) |err| if (err) |e| return e;
    if (layers.len > info.num_layers) {
        for (mtp) |entry| fixed.other += c.expert_latent_dim * entry.hidden / 2 + 4 * (c.expert_latent_dim + entry.hidden);
    }
    const result = try plan.allocateConfig(a, cfg, census, count, fixed);
    for (layers, 0..) |*layer, i| layer.entries = if (i == info.num_layers) mtp else result.entries[i * count ..][0..count];
}

/// 1-based inclusive layer range matching the printed `layer i/N` indices.
pub const LayerRange = mt.LayerRange;

const QuantRecipe = struct {
    factor_precision: gpu_factor.Precision = .f32,
    pin_pass: u32 = encode.default_pin_pass,
    wava_warm: ?u32 = 64,
    fast_scale: bool = true,
    pair_beam: u32 = 0,
    pair_beam_cold: u32 = 0,
    pair_fp16: bool = false,
    pair_sphere: bool = true,

    fn updateHash(self: QuantRecipe, hash: anytype) void {
        hash.update("recipe=v3");
        hash.update(@tagName(self.factor_precision));
        hash.update(std.mem.asBytes(&self.pin_pass));
        const wava: u32 = self.wava_warm orelse 0;
        hash.update(std.mem.asBytes(&wava));
        hash.update(&.{@intFromBool(self.fast_scale)});
        hash.update(std.mem.asBytes(&self.pair_beam));
        hash.update(std.mem.asBytes(&self.pair_beam_cold));
        hash.update(&.{ @intFromBool(self.pair_fp16), @intFromBool(self.pair_sphere) });
    }
};

var test_recipe_override: ?QuantRecipe = null;

fn resolveRecipe() QuantRecipe {
    if (test_recipe_override) |r| return r;
    const is_test = @import("build_options").test_seams;
    const prec: gpu_factor.Precision = if (!is_test and search.envEnabled("SUSHI_M5_F64_FACTOR")) .f64 else .f32;
    const full_pin = !is_test and search.envEnabled("SUSHI_M5_FULL_PIN");
    const pin_pass: u32 = if (full_pin) encode.full_pin_pass else encode.default_pin_pass;
    // Default to W=64 FP-WAVA under i8_aware=.blend (measured ~2.5x faster than
    // full_pin_pass on Nano L28 with lower w1_hmse/w2_hmse/sqrelu; override via
    // SUSHI_M5_FULL_PIN=1 or SUSHI_ENCODER_PAIR1_WAVA).
    const wava_warm: ?u32 = blk: {
        if (pin_pass != encode.default_pin_pass) break :blk null;
        if (search.getPairWavaOverride()) |v| break :blk if (v >= 8 and v <= 64) v else null;
        if (!is_test) {
            if (std.c.getenv("SUSHI_ENCODER_PAIR1_WAVA")) |raw| {
                const s = std.mem.span(raw);
                if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")) break :blk null;
                if (std.fmt.parseInt(u32, s, 10)) |w| {
                    if (w >= 8 and w <= 64) break :blk w;
                } else |_| {}
            }
        }
        break :blk 64;
    };
    const fast_scale = pin_pass == encode.default_pin_pass and search.pairUseFastScale(encode.default_pin_pass);
    const pair_beam = search.activePairBeam(48);
    const pair_beam_cold = search.activePairBeam(40);
    const pair_fp16 = if (search.getPairFp16Override()) |v| v else (!is_test and search.envEnabled("SUSHI_ENCODER_PAIR1_FP16"));
    const pair_sphere = search.pairUseSphere(56);
    return .{
        .factor_precision = prec,
        .pin_pass = pin_pass,
        .wava_warm = wava_warm,
        .fast_scale = fast_scale,
        .pair_beam = pair_beam,
        .pair_beam_cold = pair_beam_cold,
        .pair_fp16 = pair_fp16,
        .pair_sphere = pair_sphere,
    };
}

/// Stream full file contents into SHA-256 (independent of filesystem inodes/mtimes)
/// so cross-studio shard provenance detects any byte difference in source or capture files.
fn sha256FullFile(io: Io, file: Io.File) !struct { len: u64, digest: [32]u8 } {
    const len = try file.length(io);
    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    const chunk_cap: usize = 4 << 20;
    const buf = try std.heap.page_allocator.alloc(u8, @min(@max(len, 1), chunk_cap));
    defer std.heap.page_allocator.free(buf);
    var off: u64 = 0;
    while (off < len) {
        const take: usize = @intCast(@min(len - off, buf.len));
        if (try file.readPositionalAll(io, buf[0..take], off) != take) return error.TruncatedTensor;
        sha.update(buf[0..take]);
        off += take;
    }
    var digest: [32]u8 = undefined;
    sha.final(&digest);
    return .{ .len = len, .digest = digest };
}

fn portableProvenance(
    pool: *Pool,
    a: Alloc,
    io: Io,
    source: Io.Dir,
    cap: Io.Dir,
    src: *const base.Source,
    layers: []const Layer,
    rates: plan.Options,
    cfg: plan.Config,
    recipe: QuantRecipe,
    base_shards: usize,
    dense_bytes: usize,
) !Bytes {
    const FileTask = struct {
        name: Bytes,
        file: ?Io.File = null,
        dir: ?Io.Dir = null,
    };
    const n_src = src.files.count();
    const n_cap = layers.len * 3;
    const tasks = try a.alloc(FileTask, n_src + n_cap);
    for (src.files.keys(), src.files.values(), 0..) |name, file, i| {
        tasks[i] = .{ .name = name, .file = file };
    }
    for (layers, 0..) |layer, i| {
        for (layer.files, 0..) |name, j| {
            tasks[n_src + i * 3 + j] = .{ .name = name, .dir = cap };
        }
    }
    const FileResult = struct {
        len: u64 = 0,
        digest: [32]u8 = undefined,
        err: ?anyerror = null,
    };
    const results = try a.alloc(FileResult, tasks.len);
    @memset(results, .{});
    const HashWork = struct {
        io: Io,
        tasks: []const FileTask,
        results: []FileResult,
        fn run(self: *@This(), idx: usize) void {
            const task = self.tasks[idx];
            const res = blk: {
                if (task.file) |f| {
                    break :blk sha256FullFile(self.io, f);
                } else {
                    var f = task.dir.?.openFile(self.io, task.name, .{}) catch |err| break :blk err;
                    defer f.close(self.io);
                    break :blk sha256FullFile(self.io, f);
                }
            };
            if (res) |ok| {
                self.results[idx] = .{ .len = ok.len, .digest = ok.digest };
            } else |err| {
                self.results[idx].err = err;
            }
        }
    };
    var hw = HashWork{ .io = io, .tasks = tasks, .results = results };
    pool.run(tasks.len, &hw, HashWork.run);
    for (results) |r| if (r.err) |err| return err;

    var sha = std.crypto.hash.sha2.Sha256.init(.{});
    sha.update("m5-pair1-v3");
    sha.update(hess.gramTag());
    sha.update(std.mem.asBytes(&rates.target_tenths));
    sha.update(&.{rates.w1_bonus_n});
    sha.update(cfg.rateList());
    sha.update(&.{@intFromBool(cfg.scrub_floor)});
    const floor_frac = cfg.canonicalFloorMaxFrac();
    sha.update(std.mem.asBytes(&floor_frac));
    recipe.updateHash(&sha);
    sha.update(std.mem.asBytes(&base_shards));
    sha.update(std.mem.asBytes(&dense_bytes));
    for ([_]Bytes{ "params.json", "consolidated.safetensors.index.json" }) |name| {
        const bytes = try source.readFileAlloc(io, name, a, .limited(128 << 20));
        defer a.free(bytes);
        sha.update(name);
        sha.update(std.mem.asBytes(&bytes.len));
        sha.update(bytes);
    }
    {
        const bytes = try cap.readFileAlloc(io, "fisher-experts.json", a, .limited(128 << 20));
        defer a.free(bytes);
        sha.update("fisher-experts.json");
        sha.update(std.mem.asBytes(&bytes.len));
        sha.update(bytes);
    }
    for (tasks[0..n_src], results[0..n_src]) |task, r| {
        sha.update(task.name);
        sha.update(std.mem.asBytes(&r.len));
        sha.update(&r.digest);
    }
    for (layers, 0..) |layer, i| {
        sha.update(layer.prefix);
        sha.update(std.mem.asBytes(&layer.number));
        for (0..3) |j| {
            const k = n_src + i * 3 + j;
            sha.update(tasks[k].name);
            sha.update(std.mem.asBytes(&results[k].len));
            sha.update(&results[k].digest);
        }
        for (layer.entries) |entry| {
            sha.update(std.mem.asBytes(&entry.hidden));
            sha.update(&.{ entry.n1, entry.n2 });
        }
    }
    var digest: [32]u8 = undefined;
    sha.final(&digest);
    return fmt(a, "m5-pair1-v3-{x}", .{digest[0..16]});
}

pub fn pack(gpa: Alloc, io: Io, source: Io.Dir, cap: Io.Dir, out: Io.Dir, workers: usize, resuming: bool, rates: plan.Options) !base.Stats {
    return packRange(gpa, io, source, cap, out, workers, resuming, rates, null);
}

pub fn packRange(gpa: Alloc, io: Io, source: Io.Dir, cap: Io.Dir, out: Io.Dir, workers: usize, resuming: bool, rates: plan.Options, layer_range: ?LayerRange) !base.Stats {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    if (workers == 0 or workers > 128) return error.InvalidOptions;
    if (layer_range) |lr| {
        if (lr.start == 0 or lr.start > lr.end) return error.InvalidLayerRange;
    }
    var params = try base.jsonFile(std.json.Value, a, io, source, "params.json");
    if (params != .object or params.object.contains("sushi_mistral5_pack")) return error.InvalidParams;
    const source_config = try std.json.parseFromValueLeaky(struct {
        moe: Config,
        squared_relu_tanh_clamp_scale: f32,
    }, a, params, .{ .ignore_unknown_fields = true });
    const c = source_config.moe;
    if (source_config.squared_relu_tanh_clamp_scale != 16 or c.num_experts_per_tok > 16) return error.InvalidGeometry;
    const l = c.expert_latent_dim;
    const h = c.expert_hidden_dim;
    const flash = l == 1536 and h == 7168;
    if (!flash and !((l == 768 and h == 4096) or (@import("build_options").test_seams and l == 128 and h == 256))) return error.InvalidGeometry;
    const info = try base.jsonFile(Capture, a, io, cap, "fisher-experts.json");
    if (info.num_layers == 0 or info.num_layers > 256 or info.layers.map.count() != info.num_layers or
        info.num_experts != c.num_experts or info.num_experts == 0 or info.num_experts > 512 or
        info.top_k != c.num_experts_per_tok or info.top_k == 0 or info.top_k > info.num_experts or
        info.tokens == 0 or info.tokens > std.math.maxInt(i32) or info.latent != l) return error.InvalidCapture;
    var src = try base.Source.open(a, io, source);
    defer src.close();
    const recipe = resolveRecipe();
    var w = base.Writer{ .a = a, .io = io, .dir = out, .atomic = true, .resuming = resuming };
    var hash = std.hash.Wyhash.init(1);
    hash.update(hess.gramTag());
    hash.update(std.mem.asBytes(&rates.target_tenths));
    hash.update(&.{rates.w1_bonus_n});
    const cfg = rates.config(flash);
    try cfg.validate();
    hash.update(cfg.rateList());
    hash.update(&.{@intFromBool(cfg.scrub_floor)});
    const floor_frac = cfg.canonicalFloorMaxFrac();
    hash.update(std.mem.asBytes(&floor_frac));
    // Bind effective quantization recipe (factor precision, pin_pass, WAVA, scale mode)
    // into resume identity while keeping --layer-range outside it.
    recipe.updateHash(&hash);
    for ([_]Bytes{ "params.json", "consolidated.safetensors.index.json" }) |name| stamp(&hash, name, try source.statFile(io, name, .{}));
    for (src.files.keys(), src.files.values()) |name, file| stamp(&hash, name, try file.stat(io));
    stamp(&hash, "fisher-experts.json", try cap.statFile(io, "fisher-experts.json", .{}));
    const layers = try discover(a, io, &src, cap, info, &hash);
    if (layer_range) |lr| {
        if (lr.end > layers.len) return error.InvalidLayerRange;
    }
    const rev = try fmt(a, "mistral5-pair1-v3-{x}", .{hash.final()});
    const marker = ".mistral5-stq";
    if (resuming) {
        const prev = try out.readFileAlloc(io, marker, a, .limited(128));
        if (!std.mem.eql(u8, prev, rev)) return error.ResumeMismatch;
    } else {
        var iter = out.iterate();
        if (try iter.next(io) != null) return error.OutputNotEmpty;
    }
    const previous = pair.getI8Aware();
    defer pair.setI8Aware(previous);
    pair.setI8Aware(.blend);
    const prev_wava = search.getPairWavaOverride();
    defer search.setPairWavaOverride(prev_wava);
    const prev_fast_scale = search.getPairScaleFastOverride();
    defer search.setPairScaleFastOverride(prev_fast_scale);
    const prev_fp16 = search.getPairFp16Override();
    defer search.setPairFp16Override(prev_fp16);
    const prev_sphere = search.getPairSphereOverride();
    defer search.setPairSphereOverride(prev_sphere);
    if (recipe.pin_pass == encode.default_pin_pass) {
        search.setPairWavaOverride(recipe.wava_warm orelse 0);
        search.setPairScaleFastOverride(recipe.fast_scale);
    }
    search.setPairFp16Override(recipe.pair_fp16);
    search.setPairSphereOverride(recipe.pair_sphere);

    // Dry-run non-expert layout first (<5 ms) so both partial and full runs obtain
    // exact base_shards & dense_bytes for allocate() and unified portable provenance.
    const dense_opt = base.Options{ .workers = workers, .embed_codec = .fast6_g1, .output_codec = .fast6_g1 };
    var meta_w = base.Writer{ .a = a, .io = io, .dir = null, .meta_only = true };
    _ = try base.nonExperts(&meta_w, &src, dense_opt, true);
    const base_shards = meta_w.shard_cursor;
    const dense_bytes = meta_w.stats.output_bytes;

    const bg_pool = try Pool.init(gpa, workers - 1);
    defer bg_pool.deinit();
    const gpu_pool = try Pool.init(gpa, @min(workers, 8) - 1);
    defer gpu_pool.deinit();
    const t_alloc = Io.Timestamp.now(io, .awake);
    try allocate(bg_pool, a, &src, c, layers, info, cfg, dense_bytes);
    if (!@import("build_options").test_seams and search.envEnabled("SUSHI_M5_PROFILE")) {
        const alloc_s = @import("../pipeline/stq_driver.zig").secondsBetween(t_alloc, Io.Timestamp.now(io, .awake));
        std.debug.print("[mistral5-stq-prof] allocate={d:.2}s base_shards={d} dense_bytes={d}\n", .{ alloc_s, base_shards, dense_bytes });
    }
    const provenance = try portableProvenance(bg_pool, a, io, source, cap, &src, layers, rates, cfg, recipe, base_shards, dense_bytes);
    if (!resuming) try w.publish(marker, rev);
    w.provenance = provenance;
    if (layer_range == null) {
        _ = try base.nonExperts(&w, &src, dense_opt, true);
    } else {
        w.shard_cursor = base_shards;
    }

    var prior = try readMetrics(a, io, out, provenance);
    if (resuming) try writeCanonicalMetrics(&w, layers, &prior, base_shards);
    var running: Running = .{};
    var emitted: base.Stats = .{};
    for (layers, 0..) |layer, i| {
        if (layer_range) |lr| {
            const one_based = i + 1;
            if (one_based < lr.start or one_based > lr.end) {
                w.shard_cursor += 1;
                continue;
            }
        }
        const started = Io.Timestamp.now(io, .awake);
        const fresh_res = try writeLayer(gpu_pool, bg_pool, &w, &src, cap, c, info, layer, recipe, provenance);
        if (fresh_res) |fr| {
            emitted.shards += 1;
            emitted.layers += 1;
            emitted.experts += c.num_experts;
            emitted.input_bytes += fr.input_bytes;
            emitted.output_bytes += fr.output_bytes;
        }
        const fresh: ?Metrics = if (fresh_res) |fr| fr.metrics else null;
        var m = fresh orelse prior.get(layer.prefix) orelse {
            if (!@import("build_options").test_seams) std.debug.print("[mistral5-stq] layer {d}/{d} {s} reused | metrics unavailable\n", .{ i + 1, layers.len, layer.prefix });
            continue;
        };
        running.include(&m);
        if (fresh != null) {
            try m.append(a, io, out);
            try prior.put(a, layer.prefix, m);
        }
        if (!@import("build_options").test_seams) {
            const seconds = @import("../pipeline/stq_driver.zig").secondsBetween(started, Io.Timestamp.now(io, .awake));
            std.debug.print("[mistral5-stq] layer {d}/{d} {s} {s} in {d:.1}s | bpw={d:.2} (n1={d:.2} n2={d:.2}) | " ++
                "w1_hmse={d:.4} w2_hmse={d:.4} sqrelu={d:.4} (max_w1={d:.4}@e{d} max_w2={d:.4}@e{d}) | cum_sqrelu={d:.4} cum_bpw={d:.2}\n", .{
                i + 1,        layers.len, layer.prefix, if (fresh != null) "complete" else "reused", seconds,
                m.mean_bpw,   m.n1,       m.n2,         m.w1_hmse,                                   m.w2_hmse,
                m.sqrelu,     m.max_w1,   m.max_w1_id,  m.max_w2,                                    m.max_w2_id,
                m.cum_sqrelu, m.cum_bpw,
            });
        }
    }
    try writeCanonicalMetrics(&w, layers, &prior, base_shards);
    if (layer_range != null) return emitted;
    const meta = try std.json.Stringify.valueAlloc(a, .{
        .format = "mistral5_stq_v1",
        .pack_version = 1,
        .expert_format = "pair1",
        .target_bpw = rates.target_tenths / 10,
        .w1_bonus = @as(f64, @floatFromInt(rates.w1_bonus_n)) / 16,
        .trunk_codec = "fast6_g1",
        .output_codec = "fast6_g1",
        .embedding_codec = "fast6_g1",
        .vision_codec = "fast8",
        .codebook = "pair1",
        .codebook_table = "pair1-w16-v1",
        .window = 16,
        .tile_order = "pair_major",
    }, .{});
    try params.object.put(a, "sushi_mistral5_pack", try std.json.parseFromSliceLeaky(std.json.Value, a, meta, .{}));
    for ([_]Bytes{ "tekken.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "tokenizer.model", "generation_config.json", "added_tokens.json", "chat_template.jinja" }) |name| {
        const tmp = try fmt(a, "{s}.partial", .{name});
        source.copyFile(name, out, tmp, io, .{ .replace = true }) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        try out.rename(tmp, out, name, io);
    }
    try w.publishParams(try std.json.Stringify.valueAlloc(a, params, .{ .whitespace = .indent_2 }));
    try w.finish();
    return w.stats;
}

fn readTyped(comptime T: type, src: *const base.Source, a: Alloc, key: Bytes) ![]const T {
    const raw = try src.read(a, key);
    const values = try a.alloc(T, raw.len / @sizeOf(T));
    @memcpy(std.mem.sliceAsBytes(values), raw);
    return values;
}

fn tinySource(a: Alloc, dir: Io.Dir, live: bool) !void {
    const io = t.io;
    try dir.writeFile(io, .{ .sub_path = "params.json", .data =
        \\{"squared_relu_tanh_clamp_scale":16,"moe":{"num_experts":2,"num_experts_per_tok":1,"expert_latent_dim":128,"expert_hidden_dim":256}}
    });
    try dir.writeFile(io, .{ .sub_path = "fisher-experts.json", .data =
        \\{"num_layers":1,"num_experts":2,"top_k":1,"latent":128,"tokens":2,"layers":{"0":[0,1]},"mtp_0":[0,0]}
    });
    try dir.writeFile(io, .{ .sub_path = "tekken.json", .data = "{}" });
    const x = @as([256]u16, @splat(0x3c00));
    try dir.writeFile(io, .{ .sub_path = "mlp-in-00.bf16", .data = std.mem.asBytes(&x) });
    try dir.writeFile(io, .{ .sub_path = "routes-00.u32", .data = std.mem.asBytes(&[_]u32{ 1, 1 }) });
    try dir.writeFile(io, .{ .sub_path = "weights-00.f32", .data = std.mem.asBytes(&[_]f32{ 1, 0.5 }) });
    inline for (.{ "mlp-in-00.bf16", "routes-00.u32", "weights-00.f32" }, .{ "mtp-in-00.bf16", "mtp-routes-00.u32", "mtp-weights-00.f32" }) |from, to| try dir.copyFile(from, dir, to, io, .{});
    var w = base.Writer{ .io = io, .dir = dir, .a = a };
    var sh = try w.start();
    defer sh.close();
    for ([_][]const u8{ "output", "tok_embeddings" }) |key| try sh.put(try fmt(a, "{s}.weight", .{key}), "BF16", &.{ 2, 128 }, std.mem.asBytes(&x));
    try sh.put("mtp_layers.0.gate.weight", "BF16", &.{ 2, 1 }, std.mem.asBytes(&[_]u16{ 1, 2 }));
    try sh.put("mtp_layers.0.router_biases", "F32", &.{2}, std.mem.asBytes(&[_]f32{ 3, 4 }));
    try sh.put("layers.2.gate.weight", "BF16", &.{ 2, 1 }, std.mem.asBytes(&[_]u16{ 1, 2 }));
    try sh.put("layers.2.router_biases", "F32", &.{2}, std.mem.asBytes(&[_]f32{ 3, 4 }));
    for (1..3) |p| {
        const shape: []const usize = if (p == 1) &.{ 256, 128 } else &.{ 128, 256 };
        for (0..2) |id| try sh.put(try fmt(a, "mtp_layers.0.experts.{d}.w{d}.weight", .{ id, p }), "BF16", shape, std.mem.asBytes(&@as([32768]u16, @splat(0))));
        try sh.put(try fmt(a, "layers.2.experts.0.w{d}.weight", .{p}), "BF16", shape, std.mem.asBytes(&@as([32768]u16, @splat(0))));
        const key = try fmt(a, "layers.2.experts.1.w{d}.weight", .{p});
        if (!live) {
            try sh.put(key, "BF16", shape, std.mem.asBytes(&@as([32768]u16, @splat(0))));
            continue;
        }
        try sh.put(key, "U8", &.{ shape[0], shape[1] / 2 }, &@as([16384]u8, @splat(0x21)));
        try sh.put(try fmt(a, "{s}_scale", .{key}), "U8", &.{ shape[0], shape[1] / 32 }, &@as([1024]u8, @splat(122)));
    }
    try sh.finish();
    try w.finish();
}

test "M5 PAIR1 tiny layer round trip, router order, FAST6 heads and resume" {
    try ctx.requireGpu();
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = tmp.dir;
    const out = try dir.createDirPathOpen(io, "out", .{ .open_options = .{ .iterate = true } });
    defer out.close(io);
    try tinySource(a, dir, true);
    const stats = try pack(t.allocator, io, dir, dir, out, 1, false, .{});
    try t.expectEqual(2, stats.fast6_matrices);
    var src = try base.Source.open(a, io, out);
    defer src.close();
    const params = try base.jsonFile(std.json.Value, a, io, out, "params.json");
    const meta = params.object.get("sushi_mistral5_pack").?.object;
    try t.expectEqualStrings("pair1", meta.get("expert_format").?.string);
    try t.expectEqualStrings("fast6_g1", meta.get("embedding_codec").?.string);
    try t.expectEqualStrings("fast6_g1", meta.get("output_codec").?.string);
    try t.expectEqualSlices(u32, &.{ 2, 128, 36, 28 }, try readTyped(u32, &src, a, "mtp_layers.0.experts.pair1_meta"));
    try t.expectEqualSlices(u32, &.{ 1, 256, 36, 28, 1, 128, 36, 28 }, try readTyped(u32, &src, a, "layers.2.experts.pair1_meta"));
    try t.expectEqualSlices(u16, &.{ 2, 1 }, try readTyped(u16, &src, a, "layers.2.gate.weight"));
    try t.expectEqualSlices(f32, &.{ 4, 3 }, try readTyped(f32, &src, a, "layers.2.router_biases"));
    for ([_][]const u8{ "output", "tok_embeddings" }) |key| {
        const d = src.entries.get(try fmt(a, "{s}.weight", .{key})).?.desc;
        try t.expectEqualStrings("I32", d.dtype);
        try t.expectEqualSlices(usize, &.{ 2, 26 }, d.shape);
        const sc = src.entries.get(try fmt(a, "{s}.scales", .{key})).?.desc;
        try t.expectEqualStrings("F32", sc.dtype);
        try t.expectEqualSlices(usize, &.{ 1, 2 }, sc.shape);
    }
    for (1..3) |p| {
        const key = try fmt(a, "layers.2.experts.g0.w{d}.trellis_pm", .{p});
        const d = src.entries.get(key).?.desc;
        try t.expectEqualStrings("U16", d.dtype);
        try t.expectEqualSlices(usize, if (p == 1) &.{ 1, 8, 8, 2, 36 } else &.{ 1, 4, 16, 2, 28 }, d.shape);
        const pm = try readTyped(u16, &src, a, key);
        const tr = try a.alloc(u16, pm.len);
        const suh = try readTyped(u16, &src, a, try fmt(a, "layers.2.experts.g0.w{d}.suh", .{p}));
        const svh = try readTyped(u16, &src, a, try fmt(a, "layers.2.experts.g0.w{d}.svh", .{p}));
        const n: u32 = if (p == 1) 36 else 28;
        api.group_layout.tileMajorInverse(u16, tr, pm, suh.len / 16, svh.len / 16, n);
        const decoded = try a.alloc(u16, 32768);
        try format.reconstructPublic(a, tr, suh, svh, suh.len, svh.len, .{ .n = n }, decoder, decoded);
        var err: f64 = 0;
        var energy: f64 = 0;
        for (decoded, 0..) |bits, i| {
            const expected: f64 = if (i / svh.len % 2 == 0) 0.015625 else 0.03125;
            const delta = format.f16BitsToF32(bits) - expected;
            err += delta * delta;
            energy += expected * expected;
        }
        try t.expect(err < energy);
    }
    try t.expect(std.mem.allEqual(u8, try src.read(a, "layers.2.experts.g1.w2.svh"), 0));
    const layer_file = src.entries.get("layers.2.experts.pair1_meta").?.file;
    const before = try layer_file.stat(io);
    try out.deleteFile(io, "consolidated.safetensors.index.json");
    const resumed = try pack(t.allocator, io, dir, dir, out, 1, true, .{});
    try t.expectEqual(stats.output_bytes, resumed.output_bytes);
    var reopened = try base.Source.open(a, io, out);
    defer reopened.close();
    const after = try reopened.entries.get("layers.2.experts.pair1_meta").?.file.stat(io);
    try t.expectEqual(before.inode, after.inode);
    try t.expectEqual(before.mtime, after.mtime);
    try out.writeFile(io, .{ .sub_path = "consolidated-00002.safetensors", .data = "truncated" });
    try expectError(error.ResumeMismatch, pack(t.allocator, io, dir, dir, out, 1, true, .{}));
}

test "M5 PAIR1 Fisher normalization excludes dead padding" {
    var w: [128]f32 = @splat(0);
    w[0] = 1;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const s = try scales(arena.allocator(), &.{}, &.{}, &.{}, &w, &w, 1, 128, 1);
    try t.expectEqual(1, s[0]);
    try t.expect(std.mem.allEqual(f32, s[1..], 0));
}

test "M5 PAIR1 CPU rate table covers both banks" {
    for (plan.grid) |n| try t.expect(format.pair1Pair(.{ .n = n }) != null);
}

test "M5 PAIR1 CPU dead banks preserve asymmetric metadata and resume identity" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = tmp.dir;
    const out = try dir.createDirPathOpen(io, "out", .{ .open_options = .{ .iterate = true } });
    defer out.close(io);
    // All-zero BF16 experts reserve sparse banks without entering Metal search.
    try tinySource(a, dir, false);
    const rates = plan.Options{ .w1_bonus_n = 16 };
    _ = try pack(t.allocator, io, dir, dir, out, 2, false, rates);
    var src = try base.Source.open(a, io, out);
    defer src.close();
    const log = try out.readFileAlloc(io, metrics_file, a, .limited(4096));
    try t.expectEqual(2, std.mem.countScalar(u8, log, '\n'));
    const prior = try readMetrics(a, io, out, null);
    try t.expectEqual(2, prior.get("layers.2.experts").?.mean_bpw);
    try out.writeFile(io, .{ .sub_path = metrics_file, .data = try fmt(a, "{s}{s}{{", .{ log, log }) });
    _ = try pack(t.allocator, io, dir, dir, out, 1, true, rates);
    try t.expectEqualStrings(log, try out.readFileAlloc(io, metrics_file, a, .limited(4096)));
    const desc = src.entries.get("layers.2.experts.pair1_meta").?.desc;
    try t.expectEqualStrings("U32", desc.dtype);
    try t.expectEqualSlices(usize, &.{ 1, 4 }, desc.shape);
    try t.expectEqualSlices(u32, &.{ 2, 128, 40, 24 }, try readTyped(u32, &src, a, "layers.2.experts.pair1_meta"));
    try t.expectEqualSlices(u32, &.{ 2, 128, 36, 28 }, try readTyped(u32, &src, a, "mtp_layers.0.experts.pair1_meta"));
    try t.expectEqualSlices(usize, &.{ 2, 4, 8, 2, 40 }, src.entries.get("layers.2.experts.g0.w1.trellis_pm").?.desc.shape);
    try t.expectEqualSlices(usize, &.{ 2, 4, 8, 2, 24 }, src.entries.get("layers.2.experts.g0.w2.trellis_pm").?.desc.shape);
    try expectError(error.ResumeMismatch, pack(t.allocator, io, dir, dir, out, 1, true, .{ .scrub_floor = .on, .w1_bonus_n = 16 }));
    try expectError(error.ResumeMismatch, pack(t.allocator, io, dir, dir, out, 1, true, .{ .target_tenths = 24, .w1_bonus_n = 16 }));
    try expectError(error.ResumeMismatch, pack(t.allocator, io, dir, dir, out, 1, true, .{}));
    // Changed --floor-max-frac or --rates alone must reject resume, while explicit defaults match omitted flags.
    try expectError(error.ResumeMismatch, pack(t.allocator, io, dir, dir, out, 1, true, .{ .w1_bonus_n = 16, .floor_max_frac = 0.25 }));
    var alt_rates = plan.Options{ .w1_bonus_n = 16 };
    try alt_rates.setRates(&.{ 28, 32, 36, 44 });
    try expectError(error.ResumeMismatch, pack(t.allocator, io, dir, dir, out, 1, true, alt_rates));
    var explicit_default = plan.Options{ .w1_bonus_n = 16, .floor_max_frac = 0.30 };
    try explicit_default.setRates(&.{ 28, 32, 40, 44 });
    _ = try pack(t.allocator, io, dir, dir, out, 1, true, explicit_default);

    // Target equal to r[0] under floor_max_frac < 1.0 fails validation up-front; a strictly higher infeasible
    // target passes validation and fails allocation with OverBudget, leaving --out empty so a corrected retry succeeds.
    const live_src = try dir.createDirPathOpen(io, "live_src", .{ .open_options = .{ .iterate = true } });
    defer live_src.close(io);
    try tinySource(a, live_src, true);
    const out_retry = try dir.createDirPathOpen(io, "out_retry", .{ .open_options = .{ .iterate = true } });
    defer out_retry.close(io);
    var floor_opts = plan.Options{ .target_tenths = 20, .w1_bonus_n = 8, .floor_max_frac = 0.30 };
    try floor_opts.setRates(&.{ 32, 48 });
    try expectError(error.InvalidRateTarget, pack(t.allocator, io, live_src, live_src, out_retry, 1, false, floor_opts));
    var over_opts = plan.Options{ .target_tenths = 21, .w1_bonus_n = 8, .floor_max_frac = 0.30 };
    try over_opts.setRates(&.{ 32, 48 });
    try expectError(error.OverBudget, pack(t.allocator, io, live_src, live_src, out_retry, 1, false, over_opts));
    _ = try pack(t.allocator, io, dir, dir, out_retry, 1, false, rates);

    // Portable provenance must reflect changed --rates and --floor-max-frac while treating explicit defaults as equivalent.
    const out_alt_r = try dir.createDirPathOpen(io, "out_alt_r", .{ .open_options = .{ .iterate = true } });
    defer out_alt_r.close(io);
    _ = try pack(t.allocator, io, dir, dir, out_alt_r, 1, false, alt_rates);
    const out_alt_f = try dir.createDirPathOpen(io, "out_alt_f", .{ .open_options = .{ .iterate = true } });
    defer out_alt_f.close(io);
    _ = try pack(t.allocator, io, dir, dir, out_alt_f, 1, false, .{ .w1_bonus_n = 16, .floor_max_frac = 0.25 });
    const out_def = try dir.createDirPathOpen(io, "out_def", .{ .open_options = .{ .iterate = true } });
    defer out_def.close(io);
    _ = try pack(t.allocator, io, dir, dir, out_def, 1, false, explicit_default);
    const p_base = (try readMetrics(a, io, out, null)).get("layers.2.experts").?.provenance.?;
    const p_alt_r = (try readMetrics(a, io, out_alt_r, null)).get("layers.2.experts").?.provenance.?;
    const p_alt_f = (try readMetrics(a, io, out_alt_f, null)).get("layers.2.experts").?.provenance.?;
    const p_def = (try readMetrics(a, io, out_def, null)).get("layers.2.experts").?.provenance.?;
    try t.expect(!std.mem.eql(u8, p_base, p_alt_r));
    try t.expect(!std.mem.eql(u8, p_base, p_alt_f));
    try t.expectEqualStrings(p_base, p_def);
}

test "M5 PAIR1 CPU batch limits account for routed rows and partial banks" {
    const ids: [17]u32 = @splat(0);
    try t.expectEqual(16, batchLen(&ids, &.{ 0, 512 }, 768, 4096, 4096));
    try t.expectEqual(3, batchLen(ids[0..3], &.{ 0, 512 }, 768, 4096, 4096));
    const flash = batchLen(&ids, &.{ 0, 512 }, 1536, 7168, 7168);
    try t.expect(flash > 1 and flash < 16);
    try t.expect(batchLen(&ids, &.{ 0, 100000 }, 1536, 7168, 7168) < flash);
}

test "M5 PAIR1 CPU Gram accumulates the tail and mirrors the lower triangle" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var x: [2049 * 2]f32 = @splat(0);
    x[0] = 2;
    x[1] = 3;
    x[x.len - 2] = -1;
    x[x.len - 1] = 4;
    try t.expectEqualSlices(f32, &.{ 5, 2, 2, 25 }, try gram(true, a, &x, 2));
    try t.expectEqualSlices(f32, &.{ 1, 0, 0, 1 }, try gram(true, a, x[2..6], 2));
}

test "M5 PAIR1 CPU parallel preparation keeps source signs and route weights" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try tinySource(a, tmp.dir, true);
    var src = try base.Source.open(a, t.io, tmp.dir);
    defer src.close();
    const info = try base.jsonFile(Capture, a, t.io, tmp.dir, "fisher-experts.json");
    const layer = Layer{ .prefix = "layers.2.experts", .number = 2, .files = .{ "mlp-in-00.bf16", "routes-00.u32", "weights-00.f32" } };
    const pool = try Pool.init(t.allocator, 1);
    defer pool.deinit();
    var prof = PhaseProfile{};
    var batch = Batch{
        .src = &src,
        .sh = undefined,
        .banks = undefined,
        .offset = 0,
        .ids = &.{ 1, 1 },
        .rows = try Rows.load(a, t.io, tmp.dir, layer, info),
        .c = .{ .num_experts = 2, .num_experts_per_tok = 1, .expert_latent_dim = 128, .expert_hidden_dim = 256 },
        .prefix = layer.prefix,
        .entry = .{ .hidden = 256, .n1 = 40, .n2 = 24 },
        .cpu = true,
        .prof = &prof,
    };
    defer for (batch.slots[0..2]) |*slot| slot.deinit();
    try batch.dispatch(pool, .prepare);
    const signs = try quant.signs(a, 0x5eed_e3c0_de00_0001, "layers.2.experts.1.w1", 384);
    for (batch.slots[0..2]) |slot| {
        try t.expectEqualSlices(f32, &.{ 1, 0.5 }, slot.weights);
        try t.expectEqualSlices(f32, signs[0..128], slot.job.?.sign_in);
        try t.expectEqualSlices(f32, signs[128..], slot.job.?.sign_out);
    }
    try t.expectEqualSlices(f32, batch.slots[0].job.?.out_scales.?, batch.slots[1].job.?.out_scales.?);
}

test "M5 PAIR1 CPU projection errors use signal energy before and after squared ReLU" {
    const x = [_]f32{ 1, 0, 0, 2 };
    var ref: [4]f32 = undefined;
    var got: [4]f32 = undefined;
    project(&x, &.{ 1, -1, 1, 0 }, &ref, 2, 2);
    got = ref;
    var exact: Quality = .{};
    exact.up(&ref, &got);
    try t.expectEqual(0, exact.w1.relative());
    try t.expectEqual(0, exact.sq.relative());
    project(&x, &.{ 1, 1, 0, 0 }, &got, 2, 2);
    var loss: Quality = .{};
    loss.up(&ref, &got);
    try t.expectEqual(@as(f64, 8.0 / 6.0), loss.w1.relative());
    try t.expectEqual(1, loss.sq.relative());
    try t.expectEqualSlices(f32, &.{ activation(1), activation(1), 0, 0 }, &got);
    loss.w2.add(2, 1);
    try t.expectEqual(0.25, loss.w2.relative());
}

test "M5 PAIR1 CPU metrics append and resume preserve layer means" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var running: Running = .{};
    var first = Metrics{ .layer = "a", .sqrelu = 0.25, .mean_bpw = 2 };
    running.include(&first);
    try first.append(a, t.io, tmp.dir);
    const prior = try readMetrics(a, t.io, tmp.dir, null);
    var resumed: Running = .{};
    var saved = prior.get("a").?;
    resumed.include(&saved);
    var second = Metrics{ .layer = "b", .sqrelu = 0.75, .mean_bpw = 3 };
    resumed.include(&second);
    try second.append(a, t.io, tmp.dir);
    const both = try readMetrics(a, t.io, tmp.dir, null);
    try t.expectEqual(2, both.count());
    try t.expectEqual(0.25, both.get("a").?.cum_sqrelu);
    try t.expectEqual(0.5, both.get("b").?.cum_sqrelu);
    try t.expectEqual(2.5, both.get("b").?.cum_bpw);
}

test "M5 PAIR1 CPU layer pools signal energy and weights rates by padded width" {
    var layer = LayerQuality{ .m = .{ .layer = "test" } };
    var a: Quality = .{};
    a.w1.add(1, 0);
    a.w2.add(2, 2);
    var b: Quality = .{};
    b.w1.add(2, 2);
    b.w2.add(1, 0);
    layer.add(412, .{ .hidden = 128, .n1 = 40, .n2 = 32 }, a);
    layer.add(7, .{ .hidden = 256, .n1 = 28, .n2 = 20 }, b);
    const m = layer.finish();
    try t.expectEqual(0.2, m.w1_hmse);
    try t.expectEqual(0.2, m.w2_hmse);
    try t.expectEqual(412, m.max_w1_id);
    try t.expectEqual(7, m.max_w2_id);
    try t.expectEqual(2, m.n1);
    try t.expectEqual(1.5, m.n2);
    try t.expectEqual(1.75, m.mean_bpw);
}

test "M5 PAIR1 CPU metrics reject nonfinite energy and preserve tiny signals" {
    var e: Energy = .{};
    e.add(1e-8, 0);
    try t.expectEqual(1, e.relative());
    var running = Running{};
    var m = Metrics{ .layer = "bad", .sqrelu = std.math.nan(f64) };
    running.include(&m);
    try t.expectEqual(0, running.count);
}

test "M5 PAIR1 CPU asymmetric decoded rows match packed inner matrix" {
    const l = 256;
    const h = 128;
    const rate = format.Rate{ .n = 28 };
    var packed_out: [l * h / 256 * 28]u16 = undefined;
    for (&packed_out, 0..) |*word, i| word.* = @truncate(i * 7919);
    var suh: [l]u16 = @splat(0x3c00);
    var svh: [h]u16 = @splat(0x3800);
    var x: [l]f32 = @splat(0);
    x[0] = 1;
    x[l - 1] = -2;
    var inner: [l * h]u16 = undefined;
    var w: [l * h]f32 = undefined;
    var got: [h]f32 = undefined;
    decodedRows(&inner, &w, &x, &got, .{ .packed_out = &packed_out, .suh = &suh, .svh = &svh, .g = 1 }, rate);
    format.reconstructInner(&packed_out, l, h, rate, decoder, &inner);
    for (inner, w) |bits, value| try t.expectEqual(format.f16BitsToF32(bits), value);
    var ref: [h]f32 = undefined;
    project(&x, &w, &ref, l, h);
    format.hadamard128(&ref);
    for (ref, got) |v, y| try t.expectEqual(v * 0.5, y);
}

test "M5 PAIR1 CPU activation LUTs match scalar tanh across all BF16 values" {
    ensureActivationLuts();
    for (0..65536) |bits| {
        const x = base.fromBf(@intCast(bits));
        if (std.math.isNan(x)) continue;
        const want_act = activation(x);
        const got_act = activationLut(x);
        try t.expectEqual(@as(u32, @bitCast(want_act)), @as(u32, @bitCast(got_act)));
        const u = cappedRelu(x);
        const g = 2 * u * (1 - u * u / 256);
        const want_gsq = g * g;
        const got_gsq = gradSqLut(x);
        try t.expectEqual(@as(u32, @bitCast(want_gsq)), @as(u32, @bitCast(got_gsq)));
    }
}

test "M5 PAIR1 CPU reconstructPublicF32 and H2 Gram quality match decodedRows" {
    const l = 128;
    const h = 256;
    const m = 300;
    const rate = format.Rate{ .n = 28 };
    var prng = std.Random.DefaultPrng.init(42);
    const rnd = prng.random();
    var packed_out: [l * h / 256 * 28]u16 = undefined;
    for (&packed_out, 0..) |*word, i| word.* = @truncate(i * 7919 +% 13);
    var suh: [l]u16 = undefined;
    var svh: [h]u16 = undefined;
    for (&suh) |*v| v.* = format.f32ToF16Bits(if (rnd.boolean()) 0.75 else -0.5);
    for (&svh) |*v| v.* = format.f32ToF16Bits(if (rnd.boolean()) 0.5 else -1.25);

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const x_orig = try a.alloc(f32, m * l);
    for (x_orig) |*v| v.* = rnd.floatNorm(f32) * 0.25;
    const x_mut = try a.dupe(f32, x_orig);
    const inner = try a.alloc(u16, format.TILE * h);
    const w_ref = try a.alloc(f32, l * h);
    const w_pub = try a.alloc(f32, l * h);
    const y_ref = try a.alloc(f32, m * h);
    const y_pub = try a.alloc(f32, m * h);
    const q = quant.Quantized{ .packed_out = &packed_out, .suh = &suh, .svh = &svh, .g = 1 };

    decodedRows(inner, w_ref, x_mut, y_ref, q, rate);
    reconstructPublicF32(inner, w_pub, q, rate);
    project(x_orig, w_pub, y_pub, l, h);

    var max_diff: f32 = 0;
    for (y_ref, y_pub) |vr, vp| max_diff = @max(max_diff, @abs(vr - vp));
    try t.expect(max_diff < 1e-4);

    // Verify Gram-based energy tr(D^T H D) / tr(W^T H W) matches ||X (W_pub - W)||^2 / ||X W||^2.
    const w_true = try a.alloc(f32, l * h);
    for (w_true) |*v| v.* = rnd.floatNorm(f32) * 0.1;
    const y_true = try a.alloc(f32, m * h);
    project(x_orig, w_true, y_true, l, h);
    var e_rows: Energy = .{};
    addEnergyVec(&e_rows, y_true, y_pub);

    const hmat = try gram(true, a, x_orig, l);
    const tmp = try a.alloc(f32, l * h);
    project(hmat, w_true, tmp, l, h);
    const sig = dotF64(w_true, tmp);
    for (w_pub, w_true) |*d, wt| d.* -= wt;
    project(hmat, w_pub, tmp, l, h);
    const noi = dotF64(w_pub, tmp);
    const rel_sig = @abs(sig - e_rows.signal) / e_rows.signal;
    const rel_noi = @abs(noi - e_rows.noise) / e_rows.noise;
    try t.expect(rel_sig < 1e-5);
    try t.expect(rel_noi < 1e-5);
}

test "M5 PAIR1 CPU layer-range sharding merges cross-directory shards via resume" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = tmp.dir;
    try tinySource(a, dir, false);

    // Invalid ranges are rejected before writing anything.
    const out_bad = try dir.createDirPathOpen(io, "out_bad", .{ .open_options = .{ .iterate = true } });
    defer out_bad.close(io);
    try expectError(error.InvalidLayerRange, packRange(t.allocator, io, dir, dir, out_bad, 2, false, .{}, .{ .start = 0, .end = 1 }));
    try expectError(error.InvalidLayerRange, packRange(t.allocator, io, dir, dir, out_bad, 2, false, .{}, .{ .start = 2, .end = 1 }));
    try expectError(error.InvalidLayerRange, packRange(t.allocator, io, dir, dir, out_bad, 2, false, .{}, .{ .start = 1, .end = 3 }));

    // Studio A packs layer 1 (layers.2.experts -> consolidated-00002.safetensors).
    const out_a = try dir.createDirPathOpen(io, "out_a", .{ .open_options = .{ .iterate = true } });
    defer out_a.close(io);
    const stats_a = try packRange(t.allocator, io, dir, dir, out_a, 2, false, .{}, .{ .start = 1, .end = 1 });
    // Partial-run stats report only shards/experts/bytes actually emitted.
    try t.expectEqual(@as(usize, 1), stats_a.shards);
    try t.expectEqual(@as(usize, 1), stats_a.layers);
    try t.expectEqual(@as(usize, 2), stats_a.experts);
    try t.expectEqual(@as(usize, 0), stats_a.fast6_matrices);
    try t.expectEqual(@as(usize, 0), stats_a.fast8_matrices);
    try t.expect(stats_a.input_bytes > 0);
    try t.expect(stats_a.output_bytes > 0);
    // Fully reused partial range reports 0 freshly emitted shards/experts/bytes.
    const stats_a_reused = try packRange(t.allocator, io, dir, dir, out_a, 2, true, .{}, .{ .start = 1, .end = 1 });
    try t.expectEqual(@as(usize, 0), stats_a_reused.shards);
    try t.expectEqual(@as(usize, 0), stats_a_reused.layers);
    try t.expectEqual(@as(usize, 0), stats_a_reused.experts);
    try t.expectEqual(@as(usize, 0), stats_a_reused.input_bytes);
    try t.expectEqual(@as(usize, 0), stats_a_reused.output_bytes);
    try expectError(error.FileNotFound, out_a.access(io, "consolidated-00001.safetensors", .{}));
    try out_a.access(io, "consolidated-00002.safetensors", .{});
    try expectError(error.FileNotFound, out_a.access(io, "consolidated-00003.safetensors", .{}));
    try expectError(error.FileNotFound, out_a.access(io, "params.json", .{}));
    try expectError(error.FileNotFound, out_a.access(io, "consolidated.safetensors.index.json", .{}));

    // Studio B packs layer 2 (mtp_layers.0.experts -> consolidated-00003.safetensors) in a separate dir.
    const out_b = try dir.createDirPathOpen(io, "out_b", .{ .open_options = .{ .iterate = true } });
    defer out_b.close(io);
    const stats_b = try packRange(t.allocator, io, dir, dir, out_b, 2, false, .{}, .{ .start = 2, .end = 2 });
    try t.expectEqual(@as(usize, 1), stats_b.shards);
    try t.expectEqual(@as(usize, 1), stats_b.layers);
    try t.expectEqual(@as(usize, 0), stats_b.fast6_matrices);
    try expectError(error.FileNotFound, out_b.access(io, "consolidated-00001.safetensors", .{}));
    try expectError(error.FileNotFound, out_b.access(io, "consolidated-00002.safetensors", .{}));
    try out_b.access(io, "consolidated-00003.safetensors", .{});
    try expectError(error.FileNotFound, out_b.access(io, "params.json", .{}));

    // Merge Studio B's shard + metrics line into Studio A's dir, then finalize with --resume (no layer-range).
    try out_b.copyFile("consolidated-00003.safetensors", out_a, "consolidated-00003.safetensors", io, .{});
    const m_a = try out_a.readFileAlloc(io, metrics_file, a, .limited(4096));
    const m_b = try out_b.readFileAlloc(io, metrics_file, a, .limited(4096));
    try t.expectEqual(1, std.mem.countScalar(u8, m_a, '\n'));
    try t.expectEqual(1, std.mem.countScalar(u8, m_b, '\n'));
    try out_a.writeFile(io, .{ .sub_path = metrics_file, .data = try fmt(a, "{s}{s}", .{ m_a, m_b }) });

    const st2_before = try out_a.statFile(io, "consolidated-00002.safetensors", .{});
    const st3_before = try out_a.statFile(io, "consolidated-00003.safetensors", .{});

    const stats = try packRange(t.allocator, io, dir, dir, out_a, 2, true, .{}, null);
    try t.expectEqual(3, stats.shards);
    try t.expectEqual(2, stats.layers);
    try t.expectEqual(2, stats.fast6_matrices);
    try t.expect(stats.output_bytes > stats_a.output_bytes + stats_b.output_bytes);

    // Both layer shards must have been reused in place (same inode and mtime) while trunk shard 1 + index + params were created.
    const st2_after = try out_a.statFile(io, "consolidated-00002.safetensors", .{});
    const st3_after = try out_a.statFile(io, "consolidated-00003.safetensors", .{});
    try t.expectEqual(st2_before.inode, st2_after.inode);
    try t.expectEqual(st2_before.mtime, st2_after.mtime);
    try t.expectEqual(st3_before.inode, st3_after.inode);
    try t.expectEqual(st3_before.mtime, st3_after.mtime);
    try out_a.access(io, "consolidated-00001.safetensors", .{});
    try out_a.access(io, "params.json", .{});
    try out_a.access(io, "consolidated.safetensors.index.json", .{});

    const m_final = try out_a.readFileAlloc(io, metrics_file, a, .limited(4096));
    try t.expectEqual(2, std.mem.countScalar(u8, m_final, '\n'));
    const hist = try readMetrics(a, io, out_a, null);
    try t.expect(hist.contains("layers.2.experts"));
    try t.expect(hist.contains("mtp_layers.0.experts"));
    try t.expect(hist.get("layers.2.experts").?.provenance != null);

    var opened = try base.Source.open(a, io, out_a);
    defer opened.close();
    try t.expect(opened.entries.contains("layers.2.experts.pair1_meta"));
    try t.expect(opened.entries.contains("mtp_layers.0.experts.pair1_meta"));
}

test "M5 PAIR1 CPU resume rejects incompatible quantization recipes and accepts compatible ranges" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = tmp.dir;
    try tinySource(a, dir, false);

    const out = try dir.createDirPathOpen(io, "out", .{ .open_options = .{ .iterate = true } });
    defer out.close(io);
    const prev_override = test_recipe_override;
    defer test_recipe_override = prev_override;

    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.default_pin_pass, .wava_warm = 64, .fast_scale = true };
    _ = try packRange(t.allocator, io, dir, dir, out, 2, false, .{}, .{ .start = 2, .end = 2 });

    // Incompatible recipes must be refused on resume.
    test_recipe_override = .{ .factor_precision = .f64, .pin_pass = encode.default_pin_pass, .wava_warm = 64, .fast_scale = true };
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 }));
    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.full_pin_pass, .wava_warm = null, .fast_scale = false };
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 }));
    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.default_pin_pass, .wava_warm = 16, .fast_scale = true };
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 }));
    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.default_pin_pass, .wava_warm = 64, .fast_scale = false };
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 }));
    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.default_pin_pass, .wava_warm = 64, .fast_scale = true, .pair_beam = 32 };
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 }));
    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.default_pin_pass, .wava_warm = 64, .fast_scale = true, .pair_beam_cold = 16 };
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 }));
    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.default_pin_pass, .wava_warm = 64, .fast_scale = true, .pair_fp16 = true };
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 }));
    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.default_pin_pass, .wava_warm = 64, .fast_scale = true, .pair_sphere = false };
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 }));

    // Compatible noncontiguous range resume (layer 2 first, then layer 1) succeeds and rewrites canonical metrics in layer order.
    test_recipe_override = .{ .factor_precision = .f32, .pin_pass = encode.default_pin_pass, .wava_warm = 64, .fast_scale = true };
    _ = try packRange(t.allocator, io, dir, dir, out, 2, true, .{}, .{ .start = 1, .end = 1 });
    const raw_metrics = try out.readFileAlloc(io, metrics_file, a, .limited(4096));
    var lines = std.mem.tokenizeScalar(u8, raw_metrics, '\n');
    const m0 = try std.json.parseFromSliceLeaky(Metrics, a, lines.next().?, .{ .ignore_unknown_fields = true });
    const m1 = try std.json.parseFromSliceLeaky(Metrics, a, lines.next().?, .{ .ignore_unknown_fields = true });
    try t.expect(lines.next() == null);
    try t.expectEqualStrings("layers.2.experts", m0.layer);
    try t.expectEqualStrings("mtp_layers.0.experts", m1.layer);
    try t.expectEqual(m0.mean_bpw, m0.cum_bpw);
    try t.expectEqual((m0.mean_bpw + m1.mean_bpw) / 2, m1.cum_bpw);
}

test "M5 PAIR1 CPU cross-studio provenance rejects foreign same-shaped shard and metrics" {
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Build two separate sources with identical geometry, params, capture, and safetensors tensor headers,
    // differing only in a single dense weight value.
    const src_a = try tmp.dir.createDirPathOpen(io, "src_a", .{ .open_options = .{ .iterate = true } });
    defer src_a.close(io);
    const src_b = try tmp.dir.createDirPathOpen(io, "src_b", .{ .open_options = .{ .iterate = true } });
    defer src_b.close(io);
    try tinySource(a, src_a, false);
    try tinySource(a, src_b, false);
    // Perturb one weight byte in src_b's consolidated shard (keeping identical length and JSON header).
    {
        var f = try src_b.openFile(io, "consolidated-00001.safetensors", .{ .mode = .read_write });
        defer f.close(io);
        var b1: [1]u8 = undefined;
        try t.expectEqual(@as(usize, 1), try f.readPositionalAll(io, &b1, (1 << 20)));
        b1[0] ^= 0x01;
        try f.writePositionalAll(io, &b1, (1 << 20));
    }

    const out_a = try tmp.dir.createDirPathOpen(io, "out_a", .{ .open_options = .{ .iterate = true } });
    defer out_a.close(io);
    const out_b = try tmp.dir.createDirPathOpen(io, "out_b", .{ .open_options = .{ .iterate = true } });
    defer out_b.close(io);
    _ = try packRange(t.allocator, io, src_a, src_a, out_a, 2, false, .{}, .{ .start = 1, .end = 1 });
    _ = try packRange(t.allocator, io, src_b, src_b, out_b, 2, false, .{}, .{ .start = 2, .end = 2 });

    // Importing a foreign shard with identical shape/headers must fail resume validation.
    try out_b.copyFile("consolidated-00003.safetensors", out_a, "consolidated-00003.safetensors", io, .{});
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, src_a, src_a, out_a, 2, true, .{}, null));

    // Foreign provenance metrics lines are ignored when reading metrics for src_a.
    try out_a.deleteFile(io, "consolidated-00003.safetensors");
    const m_a = try out_a.readFileAlloc(io, metrics_file, a, .limited(4096));
    const m_b = try out_b.readFileAlloc(io, metrics_file, a, .limited(4096));
    try out_a.writeFile(io, .{ .sub_path = metrics_file, .data = try fmt(a, "{s}{s}", .{ m_a, m_b }) });
    const parsed_a = try std.json.parseFromSliceLeaky(Metrics, a, std.mem.trimEnd(u8, m_a, "\n"), .{ .ignore_unknown_fields = true });
    const parsed_b = try std.json.parseFromSliceLeaky(Metrics, a, std.mem.trimEnd(u8, m_b, "\n"), .{ .ignore_unknown_fields = true });
    try t.expect(!std.mem.eql(u8, parsed_a.provenance.?, parsed_b.provenance.?));
    const filtered = try readMetrics(a, io, out_a, parsed_a.provenance.?);
    try t.expect(filtered.contains("layers.2.experts"));
    try t.expect(!filtered.contains("mtp_layers.0.experts"));

    // Also verify capture interior-byte perturbation changes provenance and rejects foreign shards.
    const cap_c = try tmp.dir.createDirPathOpen(io, "cap_c", .{ .open_options = .{ .iterate = true } });
    defer cap_c.close(io);
    try tinySource(a, cap_c, false);
    {
        var f = try cap_c.openFile(io, "mtp-in-00.bf16", .{ .mode = .read_write });
        defer f.close(io);
        var b1: [1]u8 = undefined;
        try t.expectEqual(@as(usize, 1), try f.readPositionalAll(io, &b1, 256));
        b1[0] ^= 0x01;
        try f.writePositionalAll(io, &b1, 256);
    }
    const out_c = try tmp.dir.createDirPathOpen(io, "out_c", .{ .open_options = .{ .iterate = true } });
    defer out_c.close(io);
    _ = try packRange(t.allocator, io, src_a, cap_c, out_c, 2, false, .{}, .{ .start = 2, .end = 2 });
    try out_c.copyFile("consolidated-00003.safetensors", out_a, "consolidated-00003.safetensors", io, .{});
    try expectError(error.ResumeMismatch, packRange(t.allocator, io, src_a, src_a, out_a, 2, true, .{}, null));
}

test "M5 PAIR1 CPU evalW2Quality falls back to direct projection on FP32 Gram cancellation" {
    // Counterexample: 256 rows of [1,1,...] + 1 row of [2^-10, 0, ...], weight [1,-1,1,-1,...].
    // H2 = Y^T Y loses 2^-20 in FP32, so Gram form collapses to 0 while true ||Y W||^2 = 2^-20.
    const h = 128;
    const l = 1;
    const rows_n = 257;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const y = try a.alloc(f32, rows_n * h);
    for (0..256) |r| {
        for (0..h) |c| y[r * h + c] = 1.0;
    }
    @memset(y[256 * h ..][0..h], 0);
    y[256 * h] = std.math.ldexp(@as(f32, 1.0), -10);

    const w2 = try a.alloc(f32, h * l);
    const w2_pub = try a.alloc(f32, h * l);
    for (0..h) |i| {
        w2[i] = if (i % 2 == 0) 1.0 else -1.0;
        w2_pub[i] = w2[i] * 0.5;
    }
    const h2 = try gram(true, a, y, h);
    const x_buf = try a.alloc(f32, rows_n * l);
    var e: Energy = .{};
    const used_h2 = try evalW2Quality(a, y, x_buf, h2, w2, w2_pub, h, l, true, &e);
    try t.expect(!used_h2); // must detect cancellation and take direct fallback
    const expected_sig: f64 = std.math.ldexp(@as(f64, 1.0), -20);
    const expected_noi: f64 = 0.25 * expected_sig;
    try t.expect(@abs(e.signal - expected_sig) / expected_sig < 1e-5);
    try t.expect(@abs(e.noise - expected_noi) / expected_noi < 1e-5);
}

test "M5 PAIR1 CPU Metal Gram chunk planner enforces cap and accumulates split rows" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const width: usize = 64; // 256 bytes/row
    const cap: usize = 1024; // exactly 4 rows

    // Boundary + oversized first expert + mixed packing.
    const idxs = [_]usize{ 0, 1, 2, 3 };
    const counts = [_]usize{ 10, 4, 2, 3 };
    const p = try planGramChunks(a, &idxs, &counts, width, cap);
    // Slot 0 (10 rows) -> 3 passes (4, 4, 2); Slot 1 (4 rows) -> 1 pass (exact boundary);
    // Slot 2 (2 rows) + Slot 3 (3 rows) -> 2 passes (2 + 3 > 4).
    try t.expectEqual(@as(usize, 6), p.passes.len);
    for (p.passes) |gp| try t.expect(gp.x_bytes <= cap);

    // Verify oversized slot 0 slices cover all 10 rows with first/last flags exact.
    try t.expectEqual(@as(usize, 0), p.slices[0].row_start);
    try t.expectEqual(@as(usize, 4), p.slices[0].row_count);
    try t.expect(p.slices[0].first_slice and !p.slices[0].last_slice);
    try t.expectEqual(@as(usize, 4), p.slices[1].row_start);
    try t.expectEqual(@as(usize, 4), p.slices[1].row_count);
    try t.expect(!p.slices[1].first_slice and !p.slices[1].last_slice);
    try t.expectEqual(@as(usize, 8), p.slices[2].row_start);
    try t.expectEqual(@as(usize, 2), p.slices[2].row_count);
    try t.expect(!p.slices[2].first_slice and p.slices[2].last_slice);

    // Simulate beta=0 / beta=1 tiled accumulation across the planned slices of slot 0 and verify exact Gram match.
    var prng = std.Random.DefaultPrng.init(99);
    const rnd = prng.random();
    const x = try a.alloc(f32, 10 * width);
    for (x) |*v| v.* = rnd.floatNorm(f32);
    const full = try gram(true, a, x, width);
    const tiled = try a.alloc(f32, width * width);
    @memset(tiled, 0);
    for (p.slices[0..3]) |sl| {
        const sub = x[sl.row_start * width ..][0 .. sl.row_count * width];
        const part = try gram(true, a, sub, width);
        for (tiled, part) |*dst, src_v| dst.* = if (sl.first_slice) src_v else dst.* + src_v;
    }
    for (full, tiled) |vf, vt| try t.expect(@abs(vf - vt) < 1e-4);
}
