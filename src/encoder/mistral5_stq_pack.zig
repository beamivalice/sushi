//! Mistral 5 PAIR1. Capture indices enumerate MoE blocks in order, while
//! tensor names retain the source sublayer numbers. Only router rows and
//! expert slots are permuted. Capture ids always refer to the source.
const std = @import("std");
const base = @import("mlx_host").mistral5_pack;
const fmt = std.fmt.allocPrint;
const t = std.testing;

const Alloc = std.mem.Allocator;
const Io = std.Io;
const Bytes = []const u8;
const plan = @import("mistral5_stq_plan.zig");
const api = @import("sushi_exl3");
const format = api.format;
const quant = @import("quantize.zig");
const search = @import("metal_search.zig");
const pair = @import("pair_search.zig");
const hess = @import("hessians.zig");
const ctx = @import("metal_ctx.zig");
const ops = @import("metal_ops.zig");
const expectError = @import("test_expect.zig").expectError;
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
            const mx = try src.mxExpert(a, prefix, id, h, l);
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
        for (0..l) |k| for (e.ids, 0..) |j, i| {
            switch (e.data) {
                .mx => |m| {
                    one[k * h + i] = base.Expert.mxValue(m.w1, m.s1, l, j, k);
                    two[i * l + k] = m.value(k, j);
                },
                .bf16 => |b| {
                    one[k * h + i] = base.fromBf(b.one[j * b.l + k]);
                    two[i * l + k] = base.fromBf(b.two[k * b.h + j]);
                },
            }
            if (!std.math.isFinite(one[k * h + i]) or !std.math.isFinite(two[i * l + k])) return error.InvalidWeight;
        };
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

const blas = @import("gptq.zig");
const Pool = @import("pool.zig").Pool;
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
            const empty = @import("source.zig").SafetensorsSource{ .allocator = a, .root_path = &.{}, .shards = &.{}, .tensors = .init(a) };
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
        for (ref, got) |z, *v| {
            q.w1.add(z, v.*);
            v.* = activation(v.*);
            q.sq.add(activation(z), v.*);
        }
    }
};

const metrics_file = ".mistral5-stq-metrics.jsonl";

const Metrics = struct {
    layer: Bytes,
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

fn readMetrics(a: Alloc, io: Io, dir: Io.Dir) !History {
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
        if (m.valid()) try prior.put(a, m.layer, m);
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

// Repair torn or duplicate records before appending. An absent shard will
// be rebuilt, so its old measurements must not survive a second interruption.
fn repairMetrics(w: *base.Writer, layers: []const Layer, prior: *History) !void {
    var buf: Io.Writer.Allocating = .init(w.a);
    var running: Running = .{};
    for (layers, 0..) |layer, i| {
        var m = prior.get(layer.prefix) orelse continue;
        const name = try fmt(w.a, "consolidated-{d:0>5}.safetensors", .{w.stats.shards + i + 1});
        w.dir.?.access(w.io, name, .{}) catch |err| switch (err) {
            error.FileNotFound => {
                _ = prior.remove(layer.prefix);
                continue;
            },
            else => return err,
        };
        running.include(&m);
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
    project(x, w1, y, l, h);
    const f = try a.alloc(f32, h);
    @memset(f, 0);
    for (weights, 0..) |weight, r| {
        for (y[r * h ..][0..alive], f[0..alive]) |z, *v| {
            const u = cappedRelu(z);
            const grad = weight * 2 * u * (1 - u * u / 256);
            v.* += grad * grad;
        }
    }
    for (f[0..alive], 0..) |*v, j| {
        var norm: f32 = 0;
        for (w2[j * l ..][0..l]) |w| norm += w * w;
        v.* *= norm;
    }
    const s = try a.alloc(f32, h);
    // Padding must not shift the geometric mean or the Fisher clamp.
    const live = if (alive == h) w1 else blk: {
        const compact = try a.alloc(f32, l * alive);
        for (0..l) |i| @memcpy(compact[i * alive ..][0..alive], w1[i * h ..][0..alive]);
        break :blk compact;
    };
    @import("fisher.zig").scalesWithConfig(live, l, alive, f[0..alive], s[0..alive], .{ .max_ratio = 2 });
    @memset(s[alive..], 0);
    return s;
}

const max_batch = 16;

fn batchLen(ids: []const u32, starts: []const usize, l: usize, h: usize, source_h: usize) usize {
    // Budget 16 GiB for source, activations, both projections and LDLQ
    // (including f64 factor scratch). Metal search has separate ring buffers.
    const dim = @max(l, h);
    const fixed = 4 * (l * source_h + 10 * l * h + 8 * dim * dim);
    var remaining: usize = 16 << 30;
    for (ids[0..@min(ids.len, max_batch)], 0..) |id, i| {
        const cost = fixed + 4 * (starts[id + 1] - starts[id]) * (l + h + @max(l, h) + 1);
        if (cost > remaining) return i;
        remaining -= cost;
    }
    return @min(ids.len, max_batch);
}

const Slot = struct {
    arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator),
    failure: ?anyerror = null,
    job: ?search.TensorJob = null,
    result: usize = undefined,
    x: []f32 = undefined,
    y: []f32 = undefined,
    weights: []f32 = undefined,
    w1: []f32 = undefined,
    w2: []f32 = undefined,
    inner: []u16 = undefined,
    ref_rows: []f32 = undefined,
    quality: Quality = .{},

    fn prepare(s: *Slot, b: *Batch, id: usize) !void {
        const a = s.arena.allocator();
        const l = b.c.expert_latent_dim;
        const h: usize = b.entry.hidden;
        const expert = try Expert.load(a, b.src, b.prefix, id, b.c);
        if (h != padded(expert.ids.len)) return error.SourceChanged;
        if (expert.ids.len == 0) return;
        const rows = b.rows;
        const routes = rows.order[rows.starts[id]..rows.starts[id + 1]];
        s.x = try a.alloc(f32, routes.len * l);
        s.weights = try a.alloc(f32, routes.len);
        for (routes, 0..) |slot, i| {
            const start = slot / b.c.num_experts_per_tok * l;
            for (s.x[i * l ..][0..l], rows.x[start..][0..l]) |*v, bits| v.* = base.fromBf(bits);
            s.weights[i] = rows.weights[slot];
        }
        const w1, s.w2 = try expert.matrices(a, l, h);
        s.w1 = w1;
        s.ref_rows = try a.alloc(f32, routes.len * @max(l, h));
        s.y = s.ref_rows[0 .. routes.len * h];
        s.job = try b.makeJob(a, id, 1, w1, s.x, l, h);
        s.job.?.out_scales = try scales(a, s.x, s.y, s.weights, w1, s.w2, l, h, expert.ids.len);
    }

    fn store(s: *Slot, b: *Batch, i: usize, p: usize) !void {
        if (s.job == null) return;
        const a = s.arena.allocator();
        const q = b.results[s.result];
        const rate = format.Rate{ .n = if (p == 0) b.entry.n1 else b.entry.n2 };
        // Shard.write is positional. Each slot owns disjoint ranges in all three tensors.
        try b.banks[p].store(a, b.sh, b.offset + i, q, rate.n);
        if (s.weights.len == 0) {
            if (p == 0) s.job = try b.makeJob(a, b.ids[i], 2, s.w2, s.y, q.svh.len, q.suh.len);
            return;
        }
        // scales left X W1 in y. Reuse the retired W1 storage for both decodes.
        if (p == 0) {
            s.inner = try a.alloc(u16, format.TILE * @max(q.suh.len, q.svh.len));
            const got = try a.alloc(f32, s.y.len);
            decodedRows(s.inner, s.w1, s.x, got, q, rate);
            s.quality.up(s.y, got);
            s.y = got;
        } else {
            // W2's Gram uses the routed, quantized hidden rows. Project before
            // decodedRows applies the input signs and Hadamard in place.
            const scope = blas.BlasSingleThreadScope.enter(b.ids.len > 1);
            defer scope.exit();
            project(s.y, s.w2, s.x, q.suh.len, q.svh.len);
            const got = s.ref_rows[0..s.x.len];
            decodedRows(s.inner, s.w1, s.y, got, q, rate);
            for (s.x, got) |ref, v| s.quality.w2.add(ref, v);
            return;
        }
        const h = q.svh.len;
        for (s.weights, 0..) |weight, r| for (s.y[r * h ..][0..h]) |*v| {
            v.* *= weight;
        };
        s.job = try b.makeJob(a, b.ids[i], 2, s.w2, s.y, h, q.suh.len);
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
    slots: [max_batch]Slot = @splat(.{}),
    results: [max_batch]quant.Quantized = undefined,
    phase: Phase = .prepare,
    const Phase = enum { prepare, up, down };

    fn makeJob(b: *Batch, a: Alloc, id: usize, p: usize, w: []f32, x: []f32, in: usize, out: usize) !search.TensorJob {
        const name = try fmt(a, "{s}.{d}.w{d}", .{ b.prefix, id, p });
        const sign = try quant.signs(a, 0x5eed_e3c0_de00_0001, name, in + out);
        return .{ .w = w, .h = try gram(b.cpu, a, x, in), .sign_in = sign[0..in], .sign_out = sign[in..] };
    }

    fn work(b: *Batch, i: usize) void {
        const s = &b.slots[i];
        const result = switch (b.phase) {
            .prepare => s.prepare(b, b.ids[i]),
            .up => s.store(b, i, 0),
            .down => s.store(b, i, 1),
        };
        result catch |err| {
            s.failure = err;
        };
    }

    fn dispatch(b: *Batch, pool: *Pool, phase: Phase) !void {
        b.phase = phase;
        // Explicit Metal Gram modes share the caller's encoder context.
        if (b.cpu or phase == .down) pool.run(b.ids.len, b, work) else for (0..b.ids.len) |i| b.work(i);
        for (b.slots[0..b.ids.len]) |s| if (s.failure) |err| return err;
    }

    fn run(b: *Batch, pool: *Pool, quality: *LayerQuality) !void {
        const slots = b.slots[0..b.ids.len];
        defer for (slots) |*s| s.arena.deinit();
        try b.dispatch(pool, .prepare);
        const l = b.c.expert_latent_dim;
        const h = b.entry.hidden;
        const allocator = std.heap.page_allocator;
        for ([_]Phase{ .up, .down }) |phase| {
            // Compact only search jobs. Sparse holes keep their original bank indices.
            var jobs: [max_batch]search.TensorJob = undefined;
            var live: usize = 0;
            for (slots) |*s| if (s.job) |job| {
                s.result = live;
                jobs[live] = job;
                live += 1;
            };
            if (live == 0) break;
            const up = phase == .up;
            const rate = format.Rate{ .n = if (up) b.entry.n1 else b.entry.n2 };
            try search.quantizeBatch(allocator, jobs[0..live], if (up) l else h, if (up) h else l, rate, decoder, .auto, null, b.results[0..live]);
            defer for (b.results[0..live]) |*q| q.deinit(allocator);
            try b.dispatch(pool, phase);
        }
        for (b.ids, slots) |id, *slot| {
            quality.add(id, b.entry, if (slot.job != null) slot.quality else null);
        }
    }
};

fn writeLayer(pool: *Pool, w: *base.Writer, src: *const base.Source, cap: Io.Dir, c: Config, info: Capture, layer: Layer) !?Metrics {
    var quality = LayerQuality{ .m = .{ .layer = layer.prefix } };
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const l = c.expert_latent_dim;
    const ids = try a.alloc(u32, c.num_experts);
    try plan.permutation(layer.entries, ids);
    var sh = try w.start();
    defer sh.close();
    const rows = if (!sh.reused) try Rows.load(a, w.io, cap, layer, info) else null;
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
            var first = start;
            while (first < end) {
                const len = batchLen(ids[first..end], r.starts, l, e.hidden, c.expert_hidden_dim);
                if (len == 0) return error.BatchTooLarge;
                var batch = Batch{
                    .src = src,
                    .sh = &sh,
                    .banks = banks,
                    .offset = first - start,
                    .ids = ids[first..][0..len],
                    .rows = r,
                    .c = c,
                    .prefix = layer.prefix,
                    .entry = e,
                    .cpu = cpu,
                };
                try batch.run(pool, &quality);
                first += len;
            }
        }
        start = end;
    }
    try sh.put(try fmt(a, "{s}.pair1_meta", .{layer.prefix}), "U32", &.{ meta.items.len, 4 }, std.mem.sliceAsBytes(meta.items));
    const metrics = quality.finish();
    if (!metrics.valid()) return error.InvalidMetrics;
    try sh.finish();
    w.stats.layers += 1;
    w.stats.experts += ids.len;
    return if (rows != null) metrics else null;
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

fn allocate(a: Alloc, src: *const base.Source, c: Config, layers: []Layer, info: Capture, cfg: plan.Config, dense: usize) !void {
    const count = c.num_experts;
    const census = try a.alloc(plan.Expert, count * info.num_layers);
    const mtp = try a.alloc(plan.Entry, count);
    var scratch = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer scratch.deinit();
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
        for (scores, 0..) |score, id| {
            if (!std.math.isFinite(score) or score < 0) return error.InvalidCapture;
            _ = scratch.reset(.retain_capacity);
            const e = try Expert.load(scratch.allocator(), src, layer.prefix, id, c);
            if (i == info.num_layers) {
                const h = padded(e.ids.len);
                mtp[id] = plan.Entry.split(h, 32, if (cfg.w1_bonus_n == 0) 0 else 8);
                fixed.other += c.expert_latent_dim * h / 2 + 4 * (c.expert_latent_dim + h);
            } else census[i * count + id] = .{ .alive = @intCast(e.ids.len), .fisher = score };
        }
    }
    const result = try plan.allocateConfig(a, cfg, census, count, fixed);
    for (layers, 0..) |*layer, i| layer.entries = if (i == info.num_layers) mtp else result.entries[i * count ..][0..count];
}

pub fn pack(gpa: Alloc, io: Io, source: Io.Dir, cap: Io.Dir, out: Io.Dir, workers: usize, resuming: bool, rates: plan.Options) !base.Stats {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    if (workers == 0 or workers > 128) return error.InvalidOptions;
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
    if (!flash and !((l == 768 and h == 4096) or (@import("builtin").is_test and l == 128 and h == 256))) return error.InvalidGeometry;
    const info = try base.jsonFile(Capture, a, io, cap, "fisher-experts.json");
    if (info.num_layers == 0 or info.num_layers > 256 or info.layers.map.count() != info.num_layers or
        info.num_experts != c.num_experts or info.num_experts == 0 or info.num_experts > 512 or
        info.top_k != c.num_experts_per_tok or info.top_k == 0 or info.top_k > info.num_experts or
        info.tokens == 0 or info.tokens > std.math.maxInt(i32) or info.latent != l) return error.InvalidCapture;
    var src = try base.Source.open(a, io, source);
    defer src.close();
    var w = base.Writer{ .a = a, .io = io, .dir = out, .atomic = true, .resuming = resuming };
    var hash = std.hash.Wyhash.init(1);
    hash.update(hess.gramTag());
    hash.update(std.mem.asBytes(&rates.target_tenths));
    hash.update(&.{rates.w1_bonus_n});
    const cfg = rates.config(flash);
    // Nano without pinning retains its original split grid and resume key.
    if (flash or cfg.scrub_floor) {
        hash.update(cfg.rates);
        hash.update(&.{@intFromBool(cfg.scrub_floor)});
    }
    for ([_]Bytes{ "params.json", "consolidated.safetensors.index.json" }) |name| stamp(&hash, name, try source.statFile(io, name, .{}));
    for (src.files.keys(), src.files.values()) |name, file| stamp(&hash, name, try file.stat(io));
    stamp(&hash, "fisher-experts.json", try cap.statFile(io, "fisher-experts.json", .{}));
    const layers = try discover(a, io, &src, cap, info, &hash);
    const rev = try fmt(a, "mistral5-pair1-v2-{x}", .{hash.final()});
    const marker = ".mistral5-stq";
    if (resuming) {
        const prev = try out.readFileAlloc(io, marker, a, .limited(128));
        if (!std.mem.eql(u8, prev, rev)) return error.ResumeMismatch;
    } else {
        var iter = out.iterate();
        if (try iter.next(io) != null) return error.OutputNotEmpty;
        try w.publish(marker, rev);
    }
    const previous = pair.i8_aware;
    defer pair.i8_aware = previous;
    pair.i8_aware = .blend;
    _ = try base.nonExperts(&w, &src, .{ .workers = workers, .embed_codec = .fast6_g1, .output_codec = .fast6_g1 }, true);
    try allocate(a, &src, c, layers, info, cfg, w.stats.output_bytes);
    const pool = try Pool.init(gpa, @min(workers, max_batch) - 1);
    defer pool.deinit();
    var prior = try readMetrics(a, io, out);
    if (resuming) try repairMetrics(&w, layers, &prior);
    var running: Running = .{};
    for (layers, 0..) |layer, i| {
        const started = Io.Timestamp.now(io, .awake);
        const fresh = try writeLayer(pool, &w, &src, cap, c, info, layer);
        var m = fresh orelse prior.get(layer.prefix) orelse {
            if (!@import("builtin").is_test) std.debug.print("[mistral5-stq] layer {d}/{d} {s} reused | metrics unavailable\n", .{ i + 1, layers.len, layer.prefix });
            continue;
        };
        running.include(&m);
        if (fresh != null) try m.append(a, io, out);
        if (!@import("builtin").is_test) {
            const seconds = @import("stq_driver.zig").secondsBetween(started, Io.Timestamp.now(io, .awake));
            std.debug.print("[mistral5-stq] layer {d}/{d} {s} {s} in {d:.1}s | bpw={d:.2} (n1={d:.2} n2={d:.2}) | " ++
                "w1_hmse={d:.4} w2_hmse={d:.4} sqrelu={d:.4} (max_w1={d:.4}@e{d} max_w2={d:.4}@e{d}) | cum_sqrelu={d:.4} cum_bpw={d:.2}\n", .{
                i + 1, layers.len, layer.prefix, if (fresh != null) "complete" else "reused", seconds,
                m.mean_bpw, m.n1, m.n2, m.w1_hmse, m.w2_hmse, m.sqrelu,
                m.max_w1, m.max_w1_id, m.max_w2, m.max_w2_id, m.cum_sqrelu, m.cum_bpw,
            });
        }
    }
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
    const prior = try readMetrics(a, io, out);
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
    };
    defer for (batch.slots[0..2]) |*slot| slot.arena.deinit();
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
    const prior = try readMetrics(a, t.io, tmp.dir);
    var resumed: Running = .{};
    var saved = prior.get("a").?;
    resumed.include(&saved);
    var second = Metrics{ .layer = "b", .sqrelu = 0.75, .mean_bpw = 3 };
    resumed.include(&second);
    try second.append(a, t.io, tmp.dir);
    const both = try readMetrics(a, t.io, tmp.dir);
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
