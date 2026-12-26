//! PAIR1's trellis search on the host: one step per weight pair, the state the 16- or 18-bit window of the pair's odd
//! weight. The reference the Metal pair search is held to, and the arithmetic of sashimi's pair search: half costs
//! carried between steps, `fma(d1, d1, fma(d0, d0, prev))`, the lowest candidate at a strict minimum, the lowest
//! state at pass 0's closing minimum, and the tail-biting pin of the scalar search.
const std = @import("std");
const format = @import("sushi_trellis").format;
const encode_common = @import("encode_common.zig");

pub const tile_len = encode_common.tile_len;
pub const pairs: usize = tile_len / 2;
/// Pass 0 over the whole tile: `pin_pass` pairs on each side of the wrap.
pub const full_pin_pass: u32 = pairs / 2;
const h_inf: f32 = 65504.0;
/// Keep 256 squared errors below the f16 path sentinel even for an entire tile of spikes.
/// The largest PAIR1 weight is below four in magnitude.
pub const dense_target_limit: f32 = 11;

/// Fresh bits of pair step j at rate n, repeating every 8 pairs: floor((j+1)n/8) - floor(jn/8).
pub fn ksteps(rate: format.Rate) [8]u8 {
    var out: [8]u8 = undefined;
    for (&out, 0..) |*k, j| k.* = @intCast(((j + 1) * rate.n >> 3) - (j * rate.n >> 3));
    return out;
}

const types = @import("types.zig");

pub const Pair1I8Aware = types.pair_search.Pair1I8Aware;

/// Bento sets this once before starting workers. Standalone library callers
/// retain the legacy objective unless they opt in.
pub var i8_aware: Pair1I8Aware = .off;

pub const Objective = struct {
    mode: Pair1I8Aware,
    scale: format.Int8WeightScale,

    pub fn init(rate: format.Rate, mode: Pair1I8Aware) Objective {
        return initWindow(rate, .w16, mode);
    }

    pub fn initWindow(rate: format.Rate, window: format.Window, mode: Pair1I8Aware) Objective {
        return initDecode(rate, .{ .codebook = .pair1, .window = window }, mode);
    }

    pub fn initDecode(rate: format.Rate, dec: format.Decode, mode: Pair1I8Aware) Objective {
        return .{
            .mode = mode,
            .scale = if (mode == .off) .{ .inv_sw_h_bits = 0, .sw_f32 = 0 } else format.int8WeightScale(dec, rate).?,
        };
    }

    /// nax_pack_i8_4 takes the signed low byte of the biased half.
    /// Scaling both FMA terms by 4096 preserves its mantissa and avoids subnormals.
    pub fn quantized(self: Objective, w: f32) f32 {
        const inv: f16 = @bitCast(self.scale.inv_sw_h_bits);
        // A float intermediate can double-round near a half-ULP boundary.
        const biased = @mulAdd(f16, @floatCast(w), inv, 1536.0);
        const byte: u8 = @truncate(@as(u16, @bitCast(biased)));
        return @as(f32, @floatFromInt(@as(i8, @bitCast(byte)))) * self.scale.sw_f32;
    }

    pub fn weights(self: Objective, raw: [2]u16) [2]u16 {
        if (self.mode == .off) return raw;
        var result: [2]u16 = undefined;
        for (raw, &result) |bits, *dst| {
            const w = format.f16BitsToF32(bits);
            const q = self.quantized(w);
            dst.* = format.f32ToF16Bits(if (self.mode == .pure) q else (w + q) * 0.5);
        }
        return result;
    }
};

pub const Search = struct {
    w0: []f32,
    w1: []f32,
    ks: [8]u8,
    costs: [2][]f16,
    // Up to ten fresh bits per pair at K5.
    back: []u16,
    stride: usize,
    width: u5,
    bound_targets: bool,

    pub fn init(allocator: std.mem.Allocator, rate: format.Rate) !Search {
        return initWindow(allocator, rate, .w16);
    }

    pub fn initWindow(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window) !Search {
        return initDecode(allocator, rate, .{ .codebook = .pair1, .window = window });
    }

    pub fn initDecode(allocator: std.mem.Allocator, rate: format.Rate, dec: format.Decode) !Search {
        if (!types.encode.pairSearchable(dec, rate)) return error.RateUnsupported;
        const width: u5 = @intCast(dec.window.effectiveForRate(rate).bits());
        const p = dec.pairForRate(rate).?;
        const ks = ksteps(rate);
        const kmin = std.mem.min(u8, &ks);
        const stride = @as(usize, 1) << @intCast(width - kmin);
        const w0 = try allocator.alloc(f32, @as(usize, 1) << width);
        errdefer allocator.free(w0);
        const w1 = try allocator.alloc(f32, @as(usize, 1) << width);
        errdefer allocator.free(w1);
        const objective = Objective.initDecode(rate, dec, i8_aware);
        for (0..w0.len) |cw| {
            const v = objective.weights(format.decodePair(@intCast(cw), p));
            w0[cw] = format.f16BitsToF32(v[0]);
            w1[cw] = format.f16BitsToF32(v[1]);
        }
        const c0 = try allocator.alloc(f16, stride);
        errdefer allocator.free(c0);
        const c1 = try allocator.alloc(f16, stride);
        errdefer allocator.free(c1);
        const back = try allocator.alloc(u16, pairs * stride);
        return .{ .w0 = w0, .w1 = w1, .ks = ks, .costs = .{ c0, c1 }, .back = back, .stride = stride, .width = width, .bound_targets = dec.needsDensePair(rate) };
    }

    pub fn deinit(self: *Search, allocator: std.mem.Allocator) void {
        allocator.free(self.w0);
        allocator.free(self.w1);
        allocator.free(self.costs[0]);
        allocator.free(self.costs[1]);
        allocator.free(self.back);
    }

    fn target(self: *const Search, x: f32) f32 {
        if (!self.bound_targets) return x;
        return if (std.math.isNan(x)) 0 else std.math.clamp(x, -dense_target_limit, dense_target_limit);
    }

    /// Low 16 bits for expandScalar. Only the fresh bits are serialized.
    pub fn run(self: *Search, x: *const [tile_len]f32, pin_pass: u32, out: *[pairs]u16) void {
        var wide: [pairs]u32 = undefined;
        self.runWide(x, pin_pass, &wide);
        for (out, wide) |*dst, cw| dst.* = @truncate(cw);
    }

    /// Full pair codewords for scoring and reconstruction, including W18 overlap.
    pub fn runWide(self: *Search, x: *const [tile_len]f32, pin_pass: u32, out: *[pairs]u32) void {
        var pin: usize = 0;
        var pinned = false;
        for (0..2) |pass| {
            const steps: usize = if (pass == 0) 2 * pin_pass else pairs;
            const roll: usize = if (pass == 0) pairs - pin_pass else 0;
            var prev = self.costs[0];
            var curr = self.costs[1];
            for (0..steps) |step| {
                const pi = (step + roll) & (pairs - 1);
                const kc: u5 = @intCast(self.ks[pi & 7]);
                const kn: u5 = @intCast(self.ks[(pi + 1) & 7]);
                const sb: u5 = self.width - kn;
                const t0 = self.target(x[2 * pi]);
                const t1 = self.target(x[2 * pi + 1]);
                const edges = @as(usize, 1) << sb;
                const kk = @as(usize, 1) << kn;
                const row = self.back[pi * self.stride ..][0..edges];
                if (step == 0) {
                    pairStep0Vec(self.w0, self.w1, curr[0..edges], row, sb, kk, kc, t0, t1, pinned, pin);
                } else {
                    switch (kc) {
                        0 => pairStepNextVec(.k0, self.w0, self.w1, prev, curr[0..edges], row, sb, kk, kc, t0, t1),
                        1 => pairStepNextVec(.k1, self.w0, self.w1, prev, curr[0..edges], row, sb, kk, kc, t0, t1),
                        2 => pairStepNextVec(.k2, self.w0, self.w1, prev, curr[0..edges], row, sb, kk, kc, t0, t1),
                        else => pairStepNextVec(.k3plus, self.w0, self.w1, prev, curr[0..edges], row, sb, kk, kc, t0, t1),
                    }
                }
                std.mem.swap([]f16, &prev, &curr);
            }
            var edge: usize = pin;
            if (pass == 0) {
                const closing = @as(usize, 1) << @intCast(self.width - self.ks[(roll + steps) & 7]);
                edge = encode_common.argminF16Below(prev[0..closing], h_inf);
            }
            var st: usize = steps;
            while (st > 0) {
                st -= 1;
                const pi = (st + roll) & (pairs - 1);
                const sb: u5 = @intCast(self.width - self.ks[(pi + 1) & 7]);
                const cw = (@as(usize, self.back[pi * self.stride + edge]) << sb) | edge;
                edge = cw >> @intCast(self.ks[pi & 7]);
                if (pass == 1) {
                    out[pi] = @intCast(cw);
                } else if (pi == 0) {
                    break;
                }
            }
            pin = edge;
            pinned = true;
        }
    }
};

const PairShiftKind = enum { k0, k1, k2, k3plus };
const PairVec = @Vector(8, f32);
const PairHalf = @Vector(8, f16);
const PairU16 = @Vector(8, u16);
const PairU32 = @Vector(8, u32);
const PairShift = @Vector(8, u5);

fn pairStep0Vec(
    w0: []const f32,
    w1: []const f32,
    curr: []f16,
    row: []u16,
    sb: u5,
    kk: usize,
    kc: u5,
    t0: f32,
    t1: f32,
    pinned: bool,
    pin: usize,
) void {
    const edges = curr.len;
    const t0_v: PairVec = @splat(t0);
    const t1_v: PairVec = @splat(t1);
    const h_inf_v: PairVec = @splat(h_inf);
    const pin_v: PairU32 = @splat(@intCast(pin));
    const kc_v: PairShift = @splat(kc);
    const iota8: PairU32 = std.simd.iota(u32, 8);
    var e: usize = 0;
    while (e + 8 <= edges) : (e += 8) {
        var best: PairVec = h_inf_v;
        var bf: PairU16 = @splat(0);
        for (0..kk) |a| {
            const base = (a << sb) | e;
            const d0 = @as(PairVec, w0[base..][0..8].*) - t0_v;
            const d1 = @as(PairVec, w1[base..][0..8].*) - t1_v;
            var err = @min(@mulAdd(PairVec, d1, d1, d0 * d0), h_inf_v);
            if (pinned) {
                const cw_v = @as(PairU32, @splat(@intCast(base))) + iota8;
                const ok = (cw_v >> kc_v) == pin_v;
                err = @select(f32, ok, err, h_inf_v);
            }
            const lt = err < best;
            best = @select(f32, lt, err, best);
            bf = @select(u16, lt, @as(PairU16, @splat(@intCast(a))), bf);
        }
        curr[e..][0..8].* = @as(PairHalf, @floatCast(best));
        row[e..][0..8].* = bf;
    }
    while (e < edges) : (e += 1) {
        var best: f32 = h_inf;
        var bf: u16 = 0;
        for (0..kk) |a| {
            const cw = (a << sb) | e;
            const d0 = w0[cw] - t0;
            const d1 = w1[cw] - t1;
            const err: f32 = if (pinned and (cw >> kc) != pin) h_inf else @min(@mulAdd(f32, d1, d1, d0 * d0), h_inf);
            if (err < best) {
                best = err;
                bf = @intCast(a);
            }
        }
        curr[e] = @floatCast(best);
        row[e] = bf;
    }
}

fn pairStepNextVec(
    comptime kind: PairShiftKind,
    w0: []const f32,
    w1: []const f32,
    prev: []const f16,
    curr: []f16,
    row: []u16,
    sb: u5,
    kk: usize,
    kc: u5,
    t0: f32,
    t1: f32,
) void {
    const edges = curr.len;
    const t0_v: PairVec = @splat(t0);
    const t1_v: PairVec = @splat(t1);
    const h_inf_v: PairVec = @splat(h_inf);
    var e: usize = 0;
    while (e + 8 <= edges) : (e += 8) {
        var best: PairVec = h_inf_v;
        var bf: PairU16 = @splat(0);
        for (0..kk) |a| {
            const base = (a << sb) | e;
            const p0 = base >> kc;
            const pv: PairVec = switch (kind) {
                .k3plus => @splat(@as(f32, @floatCast(prev[p0]))),
                .k2 => blk: {
                    const p_lo: f32 = @floatCast(prev[p0]);
                    const p_hi: f32 = @floatCast(prev[p0 + 1]);
                    break :blk .{ p_lo, p_lo, p_lo, p_lo, p_hi, p_hi, p_hi, p_hi };
                },
                .k1 => blk: {
                    const p4: @Vector(4, f32) = @floatCast(@as(@Vector(4, f16), prev[p0..][0..4].*));
                    break :blk @shuffle(f32, p4, undefined, [8]i32{ 0, 0, 1, 1, 2, 2, 3, 3 });
                },
                .k0 => @floatCast(@as(PairHalf, prev[p0..][0..8].*)),
            };
            const d0 = @as(PairVec, w0[base..][0..8].*) - t0_v;
            const d1 = @as(PairVec, w1[base..][0..8].*) - t1_v;
            const err = @mulAdd(PairVec, d1, d1, @mulAdd(PairVec, d0, d0, pv));
            const lt = err < best;
            best = @select(f32, lt, err, best);
            bf = @select(u16, lt, @as(PairU16, @splat(@intCast(a))), bf);
        }
        curr[e..][0..8].* = @as(PairHalf, @floatCast(best));
        row[e..][0..8].* = bf;
    }
    while (e < edges) : (e += 1) {
        var best: f32 = h_inf;
        var bf: u16 = 0;
        for (0..kk) |a| {
            const cw = (a << sb) | e;
            const d0 = w0[cw] - t0;
            const d1 = w1[cw] - t1;
            const err = @mulAdd(f32, d1, d1, @mulAdd(f32, d0, d0, @as(f32, @floatCast(prev[cw >> kc]))));
            if (err < best) {
                best = err;
                bf = @intCast(a);
            }
        }
        curr[e] = @floatCast(best);
        row[e] = bf;
    }
}

/// Every weight's 16-bit window from the pair codewords, for the scalar packer: the odd window is the pair's
/// codeword, the even one the previous pair's shifted by weight 2j's fresh bits plus those bits (the high ones of
/// this pair's). Circular, as the tile is tail-biting.
pub fn expandScalar(rate: format.Rate, cws: *const [pairs]u16, out: *[tile_len]u16, ks: *[tile_len]u8) void {
    for (0..tile_len) |i| ks[i] = @intCast(((i + 1) * rate.n >> 4) - (i * rate.n >> 4));
    for (0..pairs) |j| {
        const ke: u5 = @intCast(ks[2 * j]);
        const ko: u5 = @intCast(ks[2 * j + 1]);
        const c: u32 = cws[j];
        const prev: u32 = cws[(j + pairs - 1) % pairs];
        out[2 * j + 1] = cws[j];
        out[2 * j] = @truncate(((prev << ke) | ((c >> ko) & ((@as(u32, 1) << ke) - 1))) & 0xFFFF);
    }
}

fn gaussTile(prng: *std.Random.DefaultPrng, tile: *[tile_len]f32) void {
    const r = prng.random();
    for (tile) |*v| v.* = r.floatNorm(f32);
}

test "pair_search: every pair the search writes decodes, through the packer and the engine's tile decode, to the values it scored" {
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    const perm_ptr: *const [tile_len]usize = &perm;
    const rates = [_]u32{ 24, 26, 30, 32, 40, 46, 48, 56, 64 };
    const n_rates = rates.len;
    const Worker = struct {
        fn runImpl(rate: format.Rate, perm_p: *const [tile_len]usize) !void {
            const t = std.testing;
            var prng = std.Random.DefaultPrng.init(0x50 + rate.n);
            var s = try Search.init(std.heap.page_allocator, .{ .n = rate.n });
            defer s.deinit(std.heap.page_allocator);
            for (0..2) |_| {
                var x: [tile_len]f32 = undefined;
                gaussTile(&prng, &x);
                var cws: [pairs]u16 = undefined;
                s.run(&x, full_pin_pass, &cws);
                var states: [tile_len]u16 = undefined;
                var ks: [tile_len]u8 = undefined;
                expandScalar(rate, &cws, &states, &ks);
                const words = try std.heap.page_allocator.alloc(u16, rate.n);
                defer std.heap.page_allocator.free(words);
                encode_common.packStates(rate, &ks, &states, words);
                var got: [tile_len]u16 = undefined;
                format.decodeTile(words, rate, .{ .codebook = .pair1, .window = .w16 }, &got);
                for (0..pairs) |j| {
                    try t.expectEqual(format.f32ToF16Bits(s.w0[cws[j]]), got[perm_p[2 * j]]);
                    try t.expectEqual(format.f32ToF16Bits(s.w1[cws[j]]), got[perm_p[2 * j + 1]]);
                }
            }
        }
        fn run(rate: format.Rate, perm_p: *const [tile_len]usize, err_out: *?anyerror) void {
            runImpl(rate, perm_p) catch |e| {
                err_out.* = e;
            };
        }
    };
    var errs: [n_rates]?anyerror = @splat(null);
    var threads: [n_rates]std.Thread = undefined;
    var spawned: usize = 0;
    const spawn_upto = n_rates - 1;
    for (0..spawn_upto) |i| {
        const rate = format.Rate{ .n = rates[i] };
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{ rate, perm_ptr, &errs[i] }) catch {
            Worker.run(rate, perm_ptr, &errs[i]);
            continue;
        };
        spawned += 1;
    }
    Worker.run(format.Rate{ .n = rates[n_rates - 1] }, perm_ptr, &errs[n_rates - 1]);
    for (threads[0..spawned]) |th| th.join();
    for (errs) |e| if (e) |err| return err;
}

// tests/dump_pair1_search_fixtures.py: sashimi's production pair search at pin 64 and 32 pairs, for every even n from
// 24 to 64 in order, of 4 N(0,1) tiles (the first x8, past the half-cost clamp): tiles f32 [4,256], pair codewords
// u16 [4,128], decoded f32 [4,256].
pub const fixture_tiles = 4;
pub const fixtures = [_]struct { pin: u32, raw: []const u8 }{
    .{ .pin = 64, .raw = @embedFile("../fixtures/pair1_search_pin64.bin") },
    .{ .pin = 32, .raw = @embedFile("../fixtures/pair1_search_pin32.bin") },
};

pub fn readF32(b: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, b[i * 4 ..][0..4], .little));
}

test "pair_search: the host search writes sashimi's pair codewords and decoded tiles byte for byte" {
    const rates = [_]u32{ 24, 28, 32, 40, 48, 64 };
    const n_rates = rates.len;
    const n_jobs = fixtures.len * n_rates;
    const n_threads = 8;
    const Job = struct { fx: usize, ri: usize };
    var jobs: [n_jobs]Job = undefined;
    for (0..fixtures.len) |fi| {
        for (0..n_rates) |ri| jobs[fi * n_rates + ri] = .{ .fx = fi, .ri = ri };
    }
    const Worker = struct {
        fn runImpl(job_slice: []const Job) !void {
            const t = std.testing;
            const per_rate = fixture_tiles * (tile_len * 4 + pairs * 2 + tile_len * 4);
            for (job_slice) |job| {
                const fx = fixtures[job.fx];
                try t.expectEqual(@as(usize, 21 * per_rate), fx.raw.len);
                const n = rates[job.ri];
                const base = fx.raw[(n - 24) / 2 * per_rate ..][0..per_rate];
                const tiles_b = base[0 .. fixture_tiles * tile_len * 4];
                const idx_b = base[tiles_b.len..][0 .. fixture_tiles * pairs * 2];
                const q_b = base[tiles_b.len + idx_b.len ..];
                var s = try Search.init(std.heap.page_allocator, .{ .n = n });
                defer s.deinit(std.heap.page_allocator);
                for (0..fixture_tiles) |ti| {
                    var x: [tile_len]f32 = undefined;
                    for (&x, 0..) |*v, i| v.* = readF32(tiles_b, ti * tile_len + i);
                    var cws: [pairs]u16 = undefined;
                    s.run(&x, fx.pin, &cws);
                    for (cws, 0..) |cw, j| {
                        try t.expectEqual(std.mem.readInt(u16, idx_b[(ti * pairs + j) * 2 ..][0..2], .little), cw);
                        try t.expectEqual(@as(u32, @bitCast(readF32(q_b, ti * tile_len + 2 * j))), @as(u32, @bitCast(s.w0[cw])));
                        try t.expectEqual(@as(u32, @bitCast(readF32(q_b, ti * tile_len + 2 * j + 1))), @as(u32, @bitCast(s.w1[cw])));
                    }
                }
            }
        }
        fn run(job_slice: []const Job, err_out: *?anyerror) void {
            runImpl(job_slice) catch |e| {
                err_out.* = e;
            };
        }
    };
    var errs: [n_threads]?anyerror = @splat(null);
    var threads: [n_threads]std.Thread = undefined;
    var spawned: usize = 0;
    const per_worker = (n_jobs + n_threads - 1) / n_threads;
    for (0..n_threads - 1) |w| {
        const lo = w * per_worker;
        const hi = @min(lo + per_worker, n_jobs);
        if (lo >= hi) continue;
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{ jobs[lo..hi], &errs[w] }) catch {
            Worker.run(jobs[lo..hi], &errs[w]);
            continue;
        };
        spawned += 1;
    }
    const lo_last = (n_threads - 1) * per_worker;
    const hi_last = @min(lo_last + per_worker, n_jobs);
    if (lo_last < hi_last) {
        Worker.run(jobs[lo_last..hi_last], &errs[n_threads - 1]);
    }
    for (threads[0..spawned]) |th| th.join();
    for (errs) |e| if (e) |err| return err;
}

test "pair_search: vectorized pair DP steps match scalar bit for bit across all shift kinds and edge lengths" {
    const t = std.testing;
    const alloc = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x9a12_5e01);
    const rnd = prng.random();
    const sb: u5 = 5;
    const edges = @as(usize, 1) << sb;
    const kk: usize = 8;
    const w0 = try alloc.alloc(f32, kk * edges);
    defer alloc.free(w0);
    const w1 = try alloc.alloc(f32, kk * edges);
    defer alloc.free(w1);
    for (w0, w1) |*a, *b| {
        a.* = rnd.floatNorm(f32) * 2.0;
        b.* = rnd.floatNorm(f32) * 2.0;
    }
    // Tie and clamp edge cases
    w0[0] = 0.25;
    w1[0] = -0.25;
    w0[edges] = 0.25;
    w1[edges] = -0.25;
    w0[2 * edges + 5] = 1e4;
    const prev = try alloc.alloc(f16, kk * edges);
    defer alloc.free(prev);
    for (prev) |*p| p.* = @floatCast(@abs(rnd.floatNorm(f32)) * 4.0);
    prev[0] = @as(f16, -0.0);
    prev[1] = @as(f16, 0.0);

    const t0: f32 = 0.15;
    const t1: f32 = -0.4;
    for ([_]u5{ 0, 1, 2, 3, 4 }) |kc| {
        for ([_]usize{ 0, 1, 3, 7, 8, 9, 15, edges }) |len| {
            const want_c = try alloc.alloc(f16, len);
            defer alloc.free(want_c);
            const got_c = try alloc.alloc(f16, len);
            defer alloc.free(got_c);
            const want_b = try alloc.alloc(u16, len);
            defer alloc.free(want_b);
            const got_b = try alloc.alloc(u16, len);
            defer alloc.free(got_b);

            for ([_]bool{ false, true }) |pinned| {
                const pin: usize = 2;
                for (0..len) |e| {
                    var best: f32 = h_inf;
                    var bf: u16 = 0;
                    for (0..kk) |a| {
                        const cw = (a << sb) | e;
                        const d0 = w0[cw] - t0;
                        const d1 = w1[cw] - t1;
                        const err: f32 = if (pinned and (cw >> kc) != pin) h_inf else @min(@mulAdd(f32, d1, d1, d0 * d0), h_inf);
                        if (err < best) {
                            best = err;
                            bf = @intCast(a);
                        }
                    }
                    want_c[e] = @floatCast(best);
                    want_b[e] = bf;
                }
                pairStep0Vec(w0, w1, got_c, got_b, sb, kk, kc, t0, t1, pinned, pin);
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_c), std.mem.sliceAsBytes(got_c));
                try t.expectEqualSlices(u16, want_b, got_b);
            }

            for (0..len) |e| {
                var best: f32 = h_inf;
                var bf: u16 = 0;
                for (0..kk) |a| {
                    const cw = (a << sb) | e;
                    const d0 = w0[cw] - t0;
                    const d1 = w1[cw] - t1;
                    const err = @mulAdd(f32, d1, d1, @mulAdd(f32, d0, d0, @as(f32, @floatCast(prev[cw >> kc]))));
                    if (err < best) {
                        best = err;
                        bf = @intCast(a);
                    }
                }
                want_c[e] = @floatCast(best);
                want_b[e] = bf;
            }
            switch (kc) {
                0 => pairStepNextVec(.k0, w0, w1, prev, got_c, got_b, sb, kk, kc, t0, t1),
                1 => pairStepNextVec(.k1, w0, w1, prev, got_c, got_b, sb, kk, kc, t0, t1),
                2 => pairStepNextVec(.k2, w0, w1, prev, got_c, got_b, sb, kk, kc, t0, t1),
                else => pairStepNextVec(.k3plus, w0, w1, prev, got_c, got_b, sb, kk, kc, t0, t1),
            }
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_c), std.mem.sliceAsBytes(got_c));
            try t.expectEqualSlices(u16, want_b, got_b);
        }
    }
}

test "pair_search: arbitrary non-multiple-of-8 pin_pass produces valid tail-biting tiles on mixed-ks rates" {
    const t = std.testing;
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    const rates = [_]u32{ 26, 28, 30, 34, 42, 58 };
    const pins = [_]u32{ 4, 10, 12, 20 };
    var prng = std.Random.DefaultPrng.init(0x28_7B01);
    var tiles: [rates.len][tile_len]f32 = undefined;
    for (&tiles) |*x| gaussTile(&prng, x);

    const Work = struct {
        perm: *const [tile_len]usize,
        tiles: *const [rates.len][tile_len]f32,
        next: std.atomic.Value(usize) = .init(0),
        err: ?anyerror = null,
        mu: std.c.pthread_mutex_t = .{},

        fn run(self: *@This()) void {
            var gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (gpa.deinit() != .ok) {
                _ = std.c.pthread_mutex_lock(&self.mu);
                if (self.err == null) self.err = error.MemoryLeakDetected;
                _ = std.c.pthread_mutex_unlock(&self.mu);
            };
            const wa = gpa.allocator();
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= rates.len * pins.len) return;
                const rev = (rates.len * pins.len - 1) - idx;
                const ri = rev / pins.len;
                const pi_idx = rev % pins.len;
                self.checkOne(wa, rates[ri], pins[pi_idx], &self.tiles[ri]) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                };
            }
        }

        fn checkOne(self: *@This(), wa: std.mem.Allocator, n: u32, pin: u32, x: *const [tile_len]f32) !void {
            const rate = format.Rate{ .n = n };
            var s = try Search.init(wa, rate);
            defer s.deinit(wa);
            var cws: [pairs]u16 = undefined;
            s.run(x, pin, &cws);
            // Verify circular tail-biting continuity at every pair boundary.
            for (0..pairs) |pi| {
                const kc: u4 = @intCast(s.ks[pi & 7]);
                const prev_pi = (pi + pairs - 1) & (pairs - 1);
                const mask: u16 = @intCast((@as(u32, 1) << (16 - @as(u5, kc))) - 1);
                try t.expectEqual(cws[pi] >> kc, cws[prev_pi] & mask);
            }
            var states: [tile_len]u16 = undefined;
            var ks: [tile_len]u8 = undefined;
            expandScalar(rate, &cws, &states, &ks);
            var words: [64]u16 = undefined;
            encode_common.packStates(rate, &ks, &states, words[0..n]);
            var got: [tile_len]u16 = undefined;
            format.decodeTile(words[0..n], rate, .{ .codebook = .pair1, .window = .w16 }, &got);
            for (0..pairs) |j| {
                try t.expectEqual(format.f32ToF16Bits(s.w0[cws[j]]), got[self.perm[2 * j]]);
                try t.expectEqual(format.f32ToF16Bits(s.w1[cws[j]]), got[self.perm[2 * j + 1]]);
            }
        }
    };
    var w = Work{ .perm = &perm, .tiles = &tiles };
    const nw = @min(rates.len * pins.len, @min(std.Thread.getCpuCount() catch 4, 12));
    var threads: [12]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..nw - 1) |_| {
        threads[spawned] = std.Thread.spawn(.{}, Work.run, .{&w}) catch break;
        spawned += 1;
    }
    w.run();
    for (threads[0..spawned]) |th| th.join();
    if (w.err) |e| return e;
}

test "pair_search: a spike in a new PAIR1 row preserves the ordinary weights" {
    const t = std.testing;
    const rate = format.Rate{ .n = 24 };
    const dec: format.Decode = .{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-v2") };
    var s = try Search.initDecode(t.allocator, rate, dec);
    defer s.deinit(t.allocator);
    var rng = std.Random.DefaultPrng.init(0x4d19b5);
    var tile: [tile_len]f32 = undefined;
    for (&tile) |*x| x.* = rng.random().floatNorm(f32);
    tile[0] = 270;
    tile[1] = -std.math.inf(f32);
    tile[2] = std.math.nan(f32);
    tile[3] = 400;
    var path: [pairs]u32 = undefined;
    s.runWide(&tile, 32, &path);
    var sse: f32 = 0;
    var signal: f32 = 0;
    for (path[2..], 2..) |cw, j| {
        for ([_]f32{ s.w0[cw], s.w1[cw] }, 0..) |v, h| {
            const x = tile[2 * j + h];
            sse += (x - v) * (x - v);
            signal += x * x;
        }
    }
    try t.expect(sse < 0.3 * signal);
}
