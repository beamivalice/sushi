//! One to eight rows through a BF16 weight widened in the register: `x · Wᵀ`, `x` [T, K] f32, `W` [N, K] as stored,
//! [T, N] f32, each row the bytes it has alone, the weight read once; for the f32 linears a decode row or verify block runs (router, Engram, the indexer's query). A simdgroup sums `TM` output rows over
//! the inputs as MLX's `gemv` (bm4 bn1 sm1 sn32 tm4 tn4) sums each of its rows: 4 inputs a lane a step, then the lanes
//! folded by `simd_shuffle_down`. A row's sum is its own whatever the rows beside it, so `TM` and `NSG` spread the rows
//! over more simdgroups than MLX's tile with the bytes of the f32 product over the widened weight. Where MLX takes its
//! bm1 bn8 tile (`K ≥ 16·N`: the indexer's token key and head weights), the launch is that tile as MLX runs it, the
//! weight read as stored in place of its widened copy.
//! Also hosts the unified `Cache(Key)` and `bits(f32)` helpers for Cooler `*api.KernelConfig`
//! (replacing deleted `hy4_kcfg.zig`), and absorbs `hy4_gemv.zig`'s BF16-operand GEMV (`rowsThru`, `rowsStored`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;

/// Cooler `*api.KernelConfig` cache (replaces deleted `hy4_kcfg.zig`).
pub const Config = *api.KernelConfig;

const cfg_cache_cap = 256;
const cfg_gpa = std.heap.c_allocator;

pub var cfg_builds: std.atomic.Value(u64) = .init(0);

pub fn Cache(comptime K: type) type {
    return struct {
        // Decode cycles through a few shapes per layer. After spill the map owns
        // every config and the ring only borrows the four most recent misses.
        const Entry = struct { key: K, cfg: Config };
        recent: [4]Entry = undefined,
        used: usize = 0,
        next: usize = 0,
        map: std.AutoHashMapUnmanaged(K, Config) = .empty,

        pub fn get(self: *@This(), key: K, comptime build_fn: fn (K) anyerror!Config) !Config {
            for (self.recent[0..self.used]) |entry| {
                if (std.meta.eql(entry.key, key)) return entry.cfg;
            }
            if (self.map.get(key)) |c| {
                self.remember(key, c);
                return c;
            }
            if (self.map.count() >= cfg_cache_cap) self.clear();
            _ = cfg_builds.fetchAdd(1, .monotonic);
            const c = try build_fn(key);
            errdefer api.freeKernelConfig(c);
            if (self.used == self.recent.len) {
                if (self.map.count() == 0) {
                    try self.map.ensureTotalCapacity(cfg_gpa, self.recent.len + 1);
                    for (self.recent) |entry| self.map.putAssumeCapacity(entry.key, entry.cfg);
                }
                try self.map.put(cfg_gpa, key, c);
            }
            self.remember(key, c);
            return c;
        }

        fn remember(self: *@This(), key: K, cfg: Config) void {
            self.recent[self.next] = .{ .key = key, .cfg = cfg };
            self.next = (self.next + 1) % self.recent.len;
            self.used = @min(self.used + 1, self.recent.len);
        }

        fn clear(self: *@This()) void {
            if (self.map.count() == 0) {
                for (self.recent[0..self.used]) |entry| api.freeKernelConfig(entry.cfg);
            }
            self.used = 0;
            self.next = 0;
            var it = self.map.valueIterator();
            while (it.next()) |c| api.freeKernelConfig(c.*);
            self.map.clearRetainingCapacity();
        }
    };
}

/// An f32 constant encoded as template int bits (`as_type<float>(NAME)` in MSL).
pub fn bits(v: f32) c_int {
    return @bitCast(v);
}

/// Default output rows a simdgroup sums, and simdgroups a threadgroup; `rowTm` drops to `TM=1` for small `R`/`N`
/// (e.g. router `512x3072` at `R <= 8`) to double threadgroups and halve register accumulators.
const tm = 2;
const nsg = 2;
pub const max_rows: c_int = 16;

fn rowTm(rows: c_int, n: c_int) c_int {
    return if (rows <= 8 and n <= 512) 1 else tm;
}

const msl = @import("msl.zig").row;
pub const source = msl.source;
pub const wide_source = msl.wide_source;
pub const thru_source = msl.thru_source;

/// The arm for `K ≥ 16·N` (the indexer's token key and head weights): MLX's `gemv` at bm1 bn8 sm1 sn32 tm4 tn4. A
/// threadgroup's 8 simdgroups each take every eighth block of 128 inputs for its 4 rows (the last partial block read
/// safe, zeros past K, as MLX's `load_safe`), the lanes fold by `simd_shuffle_down`, and simdgroup 0 adds the others'
/// sums in order.
var kernels: [2]?api.Kernel = .{ null, null };

fn getKernel(wide: bool) !api.Kernel {
    const slot = &kernels[@intFromBool(wide)];
    if (slot.*) |k| return k;
    const k = try api.createKernel(if (wide) "sushi_hy4_row_f32_wide" else "sushi_hy4_row_f32", &.{ "w", "x" }, &.{"out"}, if (wide) wide_source else source, "", true, false);
    slot.* = k;
    return k;
}

/// Whether MLX's `gemv` takes `w` [n, k] at its bm1 bn8 tile (`k >= 16·n`) rather than the four-rows tile.
fn wideTile(n: c_int, k: c_int) bool {
    return k >= 16 * n;
}

/// Whether `rowF32` takes `x` [T ≤ 8, K] f32 against `w` [N, K] BF16 on a GPU stream, at the shapes MLX's `gemv` runs
/// with either tile: more than 64 inputs; under `16·N` inputs a multiple of 128 and under 4096 rows, a multiple of a
/// threadgroup's; from `16·N` on (bm1 bn8) rows a multiple of 4.
pub fn applies(s: api.Stream, x: Arr, w: Arr) bool {
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    if (xs.len != 2 or ws.len != 2 or xs[0] < 1 or xs[0] > max_rows or xs[1] != ws[1]) return false;
    const n = ws[0];
    const k = ws[1];
    if (!api.streamIsGpu(s) or api.dtype(w) != .bfloat16 or api.dtype(x) != .float32 or k <= 64) return false;
    if (wideTile(n, k)) return n >= 4 and @rem(n, 4) == 0;
    return n < 4096 and @rem(n, 16) == 0 and @rem(n, tm * nsg) == 0 and @rem(k, 128) == 0;
}

const Key = struct { rows: c_int, n: c_int, k: c_int };
var cfgs: Cache(Key) = .{};

fn build(key: Key) !Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ key.rows, key.n }, .float32);
    if (wideTile(key.n, key.k)) {
        // MLX's grid: a threadgroup of 8 simdgroups a block of 4 rows.
        cfg.grid = .{ 32 * @divExact(key.n, 4), 8, 1 };
        cfg.group = .{ 32, 8, 1 };
        try cfg.addTemplate("K", .{ .int = key.k });
        try cfg.addTemplate("N", .{ .int = key.n });
        try cfg.addTemplate("R", .{ .int = key.rows });
        return cfg;
    }
    const row_tm = rowTm(key.rows, key.n);
    cfg.grid = .{ 32 * @divExact(key.n, row_tm * nsg), nsg, 1 };
    cfg.group = .{ 32, nsg, 1 };
    try cfg.addTemplate("TM", .{ .int = row_tm });
    try cfg.addTemplate("NSG", .{ .int = nsg });
    try cfg.addTemplate("K", .{ .int = key.k });
    try cfg.addTemplate("N", .{ .int = key.n });
    try cfg.addTemplate("R", .{ .int = key.rows });
    return cfg;
}

/// `x · Wᵀ` [T, N] f32 for `applies`' shapes, each row its one-row launch's bytes; `x` contiguous. The caller frees it.
pub fn rowF32(_: api.Stream, x: Arr, w: Arr) !Arr {
    const xs = api.getShape(x);
    if (xs[0] < 1 or xs[0] > max_rows) return error.Hy4RowRows;
    const ws = api.getShape(w);
    const kern = try getKernel(wideTile(ws[0], ws[1]));
    const cfg = try cfgs.get(.{ .rows = xs[0], .n = ws[0], .k = ws[1] }, build);
    return api.launch1(kern, &.{ w, x }, cfg);
}

// ── Absorbed BF16-operand GEMV (`rowsThru`, `rowsStored` — replaces deleted `hy4_gemv.zig`) ──

var thru_kernel: ?api.Kernel = null;

fn getThruKernel() !api.Kernel {
    if (thru_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_gemv_thru", &.{ "w", "x" }, &.{"out"}, thru_source, "", true, false);
    thru_kernel = k;
    return k;
}

fn thruOk(s: api.Stream, x: Arr, w: Arr) bool {
    const xs = api.getShape(x);
    const ws = api.getShape(w);
    if (xs.len != 2 or ws.len != 2 or xs[0] < 1 or xs[0] > max_rows or xs[1] != ws[1]) return false;
    const n = ws[0];
    const k = ws[1];
    const xdt = api.dtype(x);
    return api.streamIsGpu(s) and api.dtype(w) == .bfloat16 and (xdt == .float32 or xdt == .bfloat16) and
        k > 64 and k < 16 * n and n < 4096 and @rem(n, 16) == 0 and @rem(n, tm * nsg) == 0 and @rem(k, 128) == 0;
}

pub fn appliesThru(s: api.Stream, x: Arr, w: Arr) bool {
    return thruOk(s, x, w);
}

pub fn appliesStored(s: api.Stream, x: Arr, w: Arr) bool {
    return thruOk(s, x, w);
}

const ThruKey = struct { rows: c_int, n: c_int, k: c_int, xdt: api.Dtype, odt: api.Dtype };
var thru_cfgs: Cache(ThruKey) = .{};

fn buildThru(key: ThruKey) !Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ key.rows, key.n }, key.odt);
    cfg.grid = .{ 32 * @divExact(key.n, tm * nsg), nsg, 1 };
    cfg.group = .{ 32, nsg, 1 };
    try cfg.addTemplate("OT", .{ .dtype = key.odt });
    try cfg.addTemplate("K", .{ .int = key.k });
    try cfg.addTemplate("N", .{ .int = key.n });
    try cfg.addTemplate("R", .{ .int = key.rows });
    return cfg;
}

fn runThru(_: api.Stream, x: Arr, w: Arr, odt: api.Dtype) !Arr {
    const xs = api.getShape(x);
    if (xs[0] < 1 or xs[0] > max_rows) return error.Hy4RowRows;
    const ws = api.getShape(w);
    const cfg = try thru_cfgs.get(.{ .rows = xs[0], .n = ws[0], .k = ws[1], .xdt = api.dtype(x), .odt = odt }, buildThru);
    return api.launch1(try getThruKernel(), &.{ w, x }, cfg);
}

/// `x · Wᵀ` [T, N] f32 with BF16 input/output rounding inside one launch.
pub fn rowsThru(s: api.Stream, x: Arr, w: Arr) !Arr {
    return runThru(s, x, w, .float32);
}

/// `x · Wᵀ` [T, N] bfloat16 with BF16 input rounding inside one launch.
pub fn rowsStored(s: api.Stream, x: Arr, w: Arr) !Arr {
    return runThru(s, x, w, .bfloat16);
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;

const rand_pool_len: usize = 16_381; // prime, coprime to all tested row dimensions

fn tileFill(comptime T: type, out: []T, seed_len: usize) void {
    var filled = seed_len;
    while (filled < out.len) {
        const take = @min(filled, out.len - filled);
        @memcpy(out[filled..][0..take], out[0..take]);
        filled += take;
    }
}

fn fillRandomBf16(rnd: std.Random, out: []u16) void {
    const seed_len = @min(out.len, rand_pool_len);
    for (out[0..seed_len]) |*v| v.* = @intCast(@as(u32, @bitCast(@as(f32, @floatCast(rnd.floatNorm(f64) * 0.05)))) >> 16);
    tileFill(u16, out, seed_len);
}

fn fillRandomF32(rnd: std.Random, out: []f32) void {
    const seed_len = @min(out.len, rand_pool_len);
    for (out[0..seed_len]) |*v| v.* = @floatCast(rnd.floatNorm(f64));
    tileFill(f32, out, seed_len);
}

test "hy4 row: one row through a BF16 weight widened in the register is the f32 product's bytes, at the router's, Engram's, the indexer query's, token key's and head weights' shapes and the tiny's" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const gpa = testing.allocator;
    const shapes = [_][2]c_int{
        .{ 512, 3072 },
        .{ 3072, 1536 },
        .{ 2048, 1024 },
        .{ 16, 128 },
        // MLX's bm1 bn8 tile: the indexer's token key and head weights, and the tiny's head weights (a leftover block).
        .{ 128, 3072 },
        .{ 16, 3072 },
        .{ 4, 128 },
    };
    var o: Ops = .{ .s = es };
    defer o.deinit();
    var wants: [shapes.len]Arr = undefined;
    var gots: [shapes.len]Arr = undefined;
    var to_eval: [shapes.len * 2]Arr = undefined;
    for (shapes, 0..) |sh, i| {
        const n = sh[0];
        const k = sh[1];
        var prng = std.Random.DefaultPrng.init(1 + i);
        const rnd = prng.random();
        const w_bits = try gpa.alloc(u16, @intCast(n * k));
        defer gpa.free(w_bits);
        fillRandomBf16(rnd, w_bits);
        const x_host = try gpa.alloc(f32, @intCast(k));
        defer gpa.free(x_host);
        fillRandomF32(rnd, x_host);
        const w = try o.own(try api.newData(w_bits.ptr, &.{ n, k }, .bfloat16));
        const x = try o.own(try api.newData(x_host.ptr, &.{ 1, k }, .float32));
        try testing.expect(applies(es, x, w));
        wants[i] = try o.binary(.mm, x, try o.transpose(try o.cast(w, .float32), &.{ 1, 0 }));
        gots[i] = try o.own(try rowF32(es, x, w));
        to_eval[i * 2] = wants[i];
        to_eval[i * 2 + 1] = gots[i];
    }
    try api.evalAll(&to_eval);
    for (wants, gots) |want, got| {
        try testing.expectEqualSlices(c_int, api.getShape(want), api.getShape(got));
        const a = try api.data(f32, want);
        const b = try api.data(f32, got);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
    }
}

fn blockShapeCase(s: api.Stream, n: c_int, k: c_int, ts: []const c_int, seed: u64) !void {
    const gpa = testing.allocator;
    const max_t = ts[ts.len - 1];
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const w_bits = try gpa.alloc(u16, @intCast(n * k));
    defer gpa.free(w_bits);
    fillRandomBf16(rnd, w_bits);
    const x_host = try gpa.alloc(f32, @intCast(max_t * k));
    defer gpa.free(x_host);
    fillRandomF32(rnd, x_host);
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const w = try o.own(try api.newData(w_bits.ptr, &.{ n, k }, .bfloat16));
    const x_all = try o.own(try api.newData(x_host.ptr, &.{ max_t, k }, .float32));
    try api.evalAll(&.{ w, x_all });

    var refs: [max_rows]Arr = undefined;
    var gots: [6]Arr = undefined;
    var to_eval: [max_rows + 6]Arr = undefined;
    var ev_n: usize = 0;
    for (0..@intCast(max_t)) |r| {
        const ri: c_int = @intCast(r);
        const xr = try o.slice(x_all, 0, ri, ri + 1);
        refs[r] = try o.own(try rowF32(s, xr, w));
        to_eval[ev_n] = refs[r];
        ev_n += 1;
    }
    for (ts, 0..) |t, ti| {
        const x_in = if (t == max_t) x_all else try o.slice(x_all, 0, 0, t);
        try testing.expect(applies(s, x_in, w));
        const before = api.engine.stats().dispatches;
        gots[ti] = try o.own(try rowF32(s, x_in, w));
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try testing.expectEqualSlices(c_int, &.{ t, n }, api.getShape(gots[ti]));
        to_eval[ev_n] = gots[ti];
        ev_n += 1;
    }
    try api.evalAll(to_eval[0..ev_n]);

    const nu: usize = @intCast(n);
    for (ts, 0..) |t, ti| {
        const got_data = try api.data(f32, gots[ti]);
        for (0..@intCast(t)) |r| {
            const want_data = try api.data(f32, refs[r]);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_data), std.mem.sliceAsBytes(got_data[r * nu ..][0..nu]));
        }
    }
}

test "hy4 row: 2, 3, 6 and 8 rows through a BF16 weight in one launch equal each row alone through the one-row kernel, at the router's, Engram's, the indexer's and the tiny's shapes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const exact = api.engine.exactF32();
    defer exact.end();
    const shapes = [_][2]c_int{
        .{ 512, 3072 },
        .{ 3072, 1536 },
        .{ 2048, 1024 },
        .{ 128, 3072 },
        .{ 16, 3072 },
        .{ 16, 128 },
        .{ 4, 128 },
    };
    const widest: c_int = @import("hy4_forward.zig").joinedRowsMax();
    const all_ts = [_]c_int{ 2, 3, 6, 8, 9, 16 };
    var ts_buf: [all_ts.len]c_int = undefined;
    var ts_len: usize = 0;
    for (all_ts) |t| {
        if (t <= widest) {
            ts_buf[ts_len] = t;
            ts_len += 1;
        }
    }
    const ts = ts_buf[0..ts_len];
    if (ts.len > 0) {
        for (shapes, 0..) |sh, si| {
            try blockShapeCase(es, sh[0], sh[1], ts, 100 + si);
        }
    }
    var o: Ops = .{ .s = es };
    defer o.deinit();
    const x17 = try o.zeros(&.{ 17, 3072 }, .float32);
    const w17 = try o.zeros(&.{ 512, 3072 }, .bfloat16);
    try testing.expect(!applies(es, x17, w17));
}

test "hy4 row: common launch shapes stay inline and survive cache spill" {
    const Builder = struct {
        fn make(_: u32) !Config {
            return api.newKernelConfig();
        }
    };
    var cache: Cache(u32) = .{};
    defer cache.map.deinit(cfg_gpa);
    defer cache.clear();
    const first = try cache.get(0, Builder.make);
    for (1..4) |i| _ = try cache.get(@intCast(i), Builder.make);
    try testing.expectEqual(0, cache.map.count());
    const fifth = try cache.get(4, Builder.make);
    try testing.expectEqual(first, try cache.get(0, Builder.make));
    try testing.expectEqual(fifth, try cache.get(4, Builder.make));
    for (5..cfg_cache_cap + 1) |i| _ = try cache.get(@intCast(i), Builder.make);
    try testing.expectEqual(1, cache.used);
    try testing.expectEqual(0, cache.map.count());
}
