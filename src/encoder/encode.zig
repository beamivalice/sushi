const std = @import("std");
const format = @import("sushi_exl3").format;
const codebook_tables = @import("sushi_exl3").codebook_tables;
const st = @import("safetensors.zig");
const pair_search = @import("pair_search.zig");
const expectError = @import("test_expect.zig").expectError;

pub const tile_len = format.TILE_VALUES;

pub const Error = error{ RateUnsupported, WindowTooNarrow, WindowUnsupported, ShapeMismatch, CodebookUnsupported, PinPassUnsupported } || std.mem.Allocator.Error;

/// Pass 0 of the tail-biting search only picks the pin, the state entering position 0. It covers `pin_pass` positions
/// on each side of the wrap; the full 128 is the whole tile. A multiple of 16 keeps both ends on the rate pattern's period.
pub const full_pin_pass: u32 = tile_len / 2;
pub const default_pin_pass: u32 = 64;

pub fn validPinPass(pin_pass: u32) bool {
    return pin_pass >= 16 and pin_pass <= full_pin_pass and pin_pass % 16 == 0;
}

/// How a codeword decodes in the scalar search: SPEC1 through its table's row for the rate (`HashMask`).
/// PAIR1's pair codec (`pair_search.zig`) reads two weights from one window, which the scalar trellis does not model.
pub const Code = union(enum) {
    hash_mask: format.HashMask,

    pub fn of(dec: format.Decode, rate: format.Rate) ?Code {
        return switch (dec.codebook) {
            .spec1 => if (dec.hashMask(rate)) |hm| .{ .hash_mask = hm } else null,
            .pair1, .mcg, .mul1, .std1, .alpha => null,
        };
    }

    /// The weight a codeword decodes to, as F16 bits: the host decoders the engine's kernels are held to.
    pub fn value(self: Code, cw: u16) u16 {
        return switch (self) {
            .hash_mask => |hm| format.decodeHashMask(cw, hm),
        };
    }
};

/// Whether the codebook's pair comes from a named table the pack must carry.
pub fn needsTable(cb: format.Codebook) bool {
    return cb == .spec1;
}

/// A table the scalar search can encode against: SPEC1 only (never PAIR1's pair codec or retired STD1).
pub fn tableSearchable(t: *const codebook_tables.Table) bool {
    return t.codebook == .spec1;
}

/// The rates the GPU search and the shard writer run: `--experts-k`'s range in steps of one eighth of a bit.
pub fn runnableRate(rate: format.Rate) bool {
    return rate.n % 2 == 0 and rate.n >= 24 and rate.n <= format.Rate.max_n;
}

/// The codebooks the encoder searches: SPEC1 at a rate its table has a row for,
/// and PAIR1 (`pair_search`) at window 16 or at window 18 from K2.75 to K4.
pub fn searchable(dec: format.Decode, rate: format.Rate) bool {
    if ((dec.window == .w18 or dec.window == .w16_18) and dec.codebook != .pair1) return false;
    return Code.of(dec, rate) != null or pairSearchable(dec, rate);
}

pub fn pairSearchable(policy: format.Decode, rate: format.Rate) bool {
    const dec = policy.effectiveForRate(rate);
    if (dec.codebook != .pair1 or (dec.window != .w16 and !(dec.window == .w18 and rate.n >= 44))) return false;
    if (dec.table) |tid| if (codebook_tables.tableAt(tid, .pair1) == null) return false;
    return format.pair1Pair(rate) != null;
}

/// A table the search can encode against: SPEC1 or PAIR1.
pub fn tableSearchableAny(t: *const codebook_tables.Table) bool {
    return t.codebook == .spec1 or t.codebook == .pair1;
}

pub const Work = struct {
    cost: [2][]f64,
    best: []f64,
    back: []u8,
    stride: usize,

    pub fn init(allocator: std.mem.Allocator, w: u5, steps: usize, kmin: u5) !Work {
        const states = @as(usize, 1) << w;
        const stride = @as(usize, 1) << (w - kmin);
        const cost0 = try allocator.alloc(f64, states);
        errdefer allocator.free(cost0);
        const cost1 = try allocator.alloc(f64, states);
        errdefer allocator.free(cost1);
        const best = try allocator.alloc(f64, stride);
        errdefer allocator.free(best);
        const back = try allocator.alloc(u8, steps * stride);
        return .{ .cost = .{ cost0, cost1 }, .best = best, .back = back, .stride = stride };
    }

    pub fn deinit(self: *Work, allocator: std.mem.Allocator) void {
        allocator.free(self.cost[0]);
        allocator.free(self.cost[1]);
        allocator.free(self.best);
        allocator.free(self.back);
    }
};

/// Least-squares path of `x` through `table[0..2^w]`, one codeword per step: cw_t =
/// ((cw_{t-1} << k_t) | f_t) & (2^w - 1). `pin` fixes the register that enters step 0 (cw_0 >> k_0)
/// and requires the last codeword to carry it in its low w - k_0 bits. The first minimum wins every tie.
pub fn viterbiPass(work: *Work, x: []const f64, ks: []const u8, table: []const f64, w: u5, pin: ?u32, path: []u16) f64 {
    const states = @as(usize, 1) << w;
    const inf = std.math.inf(f64);
    const k0: u5 = @intCast(ks[0]);
    var cur: usize = 0;
    var prev = work.cost[0];
    var next = work.cost[1];
    for (prev[0..states], table[0..states], 0..) |*c, t, cw| {
        const d = x[0] - t;
        c.* = if (pin) |reg| (if (cw >> k0 == reg) d * d else inf) else d * d;
    }
    for (1..x.len) |i| {
        const k: u5 = @intCast(ks[i]);
        const s = @as(usize, 1) << (w - k);
        const row = work.back[i * work.stride ..][0..s];
        const best = work.best[0..s];
        @memcpy(best, prev[0..s]);
        @memset(row, 0);
        const F64x4 = @Vector(4, f64);
        const U8x4 = @Vector(4, u8);
        for (1..@as(usize, 1) << k) |j| {
            const p = prev[j * s ..][0..s];
            const jv: U8x4 = @splat(@intCast(j));
            var idx: usize = 0;
            while (idx + 4 <= s) : (idx += 4) {
                const bv: F64x4 = best[idx..][0..4].*;
                const pv: F64x4 = p[idx..][0..4].*;
                const lt = pv < bv;
                best[idx..][0..4].* = @select(f64, lt, pv, bv);
                row[idx..][0..4].* = @select(u8, lt, jv, @as(U8x4, row[idx..][0..4].*));
            }
            while (idx < s) : (idx += 1) {
                if (p[idx] < best[idx]) {
                    best[idx] = p[idx];
                    row[idx] = @intCast(j);
                }
            }
        }
        const kk = @as(usize, 1) << k;
        const xi = x[i];
        if (kk >= 4) {
            const xv: F64x4 = @splat(xi);
            for (best, 0..) |b, low| {
                const bv: F64x4 = @splat(b);
                const dst = next[low * kk ..][0..kk];
                const tbl = table[low * kk ..][0..kk];
                var idx: usize = 0;
                while (idx + 4 <= kk) : (idx += 4) {
                    const d = xv - @as(F64x4, tbl[idx..][0..4].*);
                    dst[idx..][0..4].* = bv + d * d;
                }
                while (idx < kk) : (idx += 1) {
                    const d = xi - tbl[idx];
                    dst[idx] = b + d * d;
                }
            }
        } else {
            for (best, 0..) |b, low| {
                for (next[low * kk ..][0..kk], table[low * kk ..][0..kk]) |*c, t| {
                    const d = xi - t;
                    c.* = b + d * d;
                }
            }
        }
        std.mem.swap([]f64, &prev, &next);
    }
    var best_cost = inf;
    const reg_mask: usize = (@as(usize, 1) << (w - k0)) - 1;
    for (prev[0..states], 0..) |c, cw| {
        if (pin) |reg| if (cw & reg_mask != reg) continue;
        if (c < best_cost) {
            best_cost = c;
            cur = cw;
        }
    }
    path[x.len - 1] = @intCast(cur);
    var i = x.len - 1;
    while (i > 0) : (i -= 1) {
        const k: u5 = @intCast(ks[i]);
        const low = cur >> k;
        cur = (@as(usize, work.back[i * work.stride + low]) << (w - k)) | low;
        path[i - 1] = @intCast(cur);
    }
    return best_cost;
}

/// Every register in turn: 2^(w - k_0) passes, for narrow windows and tests.
pub fn exactTailBiting(allocator: std.mem.Allocator, work: *Work, x: []const f64, ks: []const u8, table: []const f64, w: u5, path: []u16) !f64 {
    const tmp = try allocator.alloc(u16, x.len);
    defer allocator.free(tmp);
    var best = std.math.inf(f64);
    const k0: u5 = @intCast(ks[0]);
    for (0..@as(usize, 1) << (w - k0)) |reg| {
        const c = viterbiPass(work, x, ks, table, w, @intCast(reg), tmp);
        if (c < best) {
            best = c;
            @memcpy(path, tmp);
        }
    }
    return best;
}

pub const Encoder = struct {
    allocator: std.mem.Allocator,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
    w: u5,
    stride: usize,
    table: []f32,
    costs: [2][]f16,
    back: []u8,
    ks: [tile_len]u8,
    perm: [tile_len]usize,
    x: [tile_len]f32,
    path: [tile_len]u16,
    /// PAIR1: the pair trellis, searched in pairs with a pin of `pin_pass / 2` pairs.
    pair: ?*pair_search.Search = null,

    pub fn init(allocator: std.mem.Allocator, rate: format.Rate, dec: format.Decode) Error!Encoder {
        return initPinned(allocator, rate, dec, full_pin_pass);
    }

    pub fn initPinned(allocator: std.mem.Allocator, rate: format.Rate, dec: format.Decode, pin_pass: u32) Error!Encoder {
        if (dec.codebook == .pair1) return initPair(allocator, rate, dec.effectiveForRate(rate), pin_pass);
        if (dec.window == .w16_18) return error.WindowUnsupported;
        if (dec.codebook != .spec1) return error.CodebookUnsupported;
        if (rate.n % 2 != 0 or rate.n < format.Rate.min_n or rate.n > format.Rate.max_n) return error.RateUnsupported;
        if (dec.window.bits() < 12 or dec.window.bits() > 16) return error.WindowUnsupported;
        if (!validPinPass(pin_pass)) return error.PinPassUnsupported;
        const code = Code.of(dec, rate) orelse return error.CodebookUnsupported;
        const w: u5 = @intCast(dec.window.bits());
        var self: Encoder = undefined;
        self.allocator = allocator;
        self.rate = rate;
        self.dec = dec;
        self.pin_pass = pin_pass;
        self.w = w;
        self.pair = null;
        var kmin: u5 = 31;
        var kmax: u5 = 0;
        for (&self.ks, 0..) |*k, t| {
            k.* = @intCast(rate.freshBits(t));
            kmin = @min(kmin, @as(u5, @intCast(k.*)));
            kmax = @max(kmax, @as(u5, @intCast(k.*)));
        }
        if (kmax >= w) return error.WindowTooNarrow;
        format.tensorCorePerm(&self.perm);
        self.stride = @as(usize, 1) << (w - kmin);
        self.table = try allocator.alloc(f32, @as(usize, 1) << w);
        errdefer allocator.free(self.table);
        for (self.table, 0..) |*v, cw| {
            v.* = format.f16BitsToF32(code.value(@intCast(cw)));
        }
        self.costs[0] = try allocator.alloc(f16, self.stride);
        errdefer allocator.free(self.costs[0]);
        self.costs[1] = try allocator.alloc(f16, self.stride);
        errdefer allocator.free(self.costs[1]);
        self.back = try allocator.alloc(u8, tile_len * self.stride);
        return self;
    }

    fn initPair(allocator: std.mem.Allocator, rate: format.Rate, dec: format.Decode, pin_pass: u32) Error!Encoder {
        if (dec.window != .w16 and dec.window != .w18) return error.WindowUnsupported;
        if (!pairSearchable(dec, rate)) return error.RateUnsupported;
        if (!validPinPass(pin_pass)) return error.PinPassUnsupported;
        const search = try allocator.create(pair_search.Search);
        errdefer allocator.destroy(search);
        search.* = pair_search.Search.initWindow(allocator, rate, dec.window) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
        var self: Encoder = undefined;
        self.allocator = allocator;
        self.rate = rate;
        self.dec = dec;
        self.pin_pass = pin_pass;
        self.w = @intCast(dec.window.bits());
        self.stride = 0;
        self.table = &.{};
        self.costs = .{ &.{}, &.{} };
        self.back = &.{};
        for (&self.ks, 0..) |*k, t| k.* = @intCast(rate.freshBits(t));
        format.tensorCorePerm(&self.perm);
        self.pair = search;
        return self;
    }

    fn encodePairTile(self: *Encoder, search: *pair_search.Search, packed_out: []u16, recon: ?*[tile_len]f32) f64 {
        var cws: [pair_search.pairs]u16 = undefined;
        var wide: [pair_search.pairs]u32 = undefined;
        search.runWide(&self.x, self.pin_pass / 2, &wide);
        for (&cws, wide) |*dst, cw| dst.* = @truncate(cw);
        var ks: [tile_len]u8 = undefined;
        pair_search.expandScalar(self.rate, &cws, &self.path, &ks);
        self.pack(packed_out);
        var sse: f64 = 0;
        for (wide, 0..) |cw, j| {
            const v = [2]f32{ search.w0[cw], search.w1[cw] };
            for (0..2) |h| {
                const d = @as(f64, self.x[2 * j + h]) - @as(f64, v[h]);
                sse += d * d;
                if (recon) |out| out[self.perm[2 * j + h]] = v[h];
            }
        }
        return sse;
    }

    pub fn deinit(self: *Encoder) void {
        if (self.pair) |p| {
            p.deinit(self.allocator);
            self.allocator.destroy(p);
            return;
        }
        self.allocator.free(self.back);
        self.allocator.free(self.costs[1]);
        self.allocator.free(self.costs[0]);
        self.allocator.free(self.table);
    }

    /// Searches one row-major 16x16 tile, writes its `rate.n` packed halfwords exactly as the
    /// loader reads them, and returns the squared error of the path. `recon` receives the values
    /// the engine's decoder will produce, in the same row-major order.
    pub fn encodeTile(self: *Encoder, tile: *const [tile_len]f32, packed_out: []u16, recon: ?*[tile_len]f32) Error!f64 {
        if (packed_out.len != self.rate.n) return error.ShapeMismatch;
        for (&self.x, self.perm) |*v, p| v.* = tile[p];
        if (self.pair) |search| return self.encodePairTile(search, packed_out, recon);
        const h_inf: f32 = 65504.0;
        var pin: usize = 0;
        var pinned = false;
        for (0..2) |pass| {
            const steps: usize = if (pass == 0) 2 * self.pin_pass else tile_len;
            const roll: usize = if (pass == 0) tile_len - self.pin_pass else 0;
            var prev = self.costs[0];
            var curr = self.costs[1];
            for (0..steps) |step| {
                const ri = (step + roll) & (tile_len - 1);
                const k: u5 = @intCast(self.ks[ri]);
                const k_next: u5 = @intCast(self.ks[(ri + 1) & (tile_len - 1)]);
                const kr: u5 = self.w - k_next;
                const kk = @as(usize, 1) << k_next;
                const edges = @as(usize, 1) << kr;
                const target = self.x[ri];
                const back_row = self.back[ri * self.stride ..][0..edges];
                if (step == 0) {
                    step0Vec(self.table, curr[0..edges], back_row, kr, kk, k, target, pinned, pin, h_inf);
                } else {
                    switch (k) {
                        0 => stepNextVec(.k0, self.table, prev, curr[0..edges], back_row, kr, kk, k, target, h_inf),
                        1 => stepNextVec(.k1, self.table, prev, curr[0..edges], back_row, kr, kk, k, target, h_inf),
                        2 => stepNextVec(.k2, self.table, prev, curr[0..edges], back_row, kr, kk, k, target, h_inf),
                        else => stepNextVec(.k3plus, self.table, prev, curr[0..edges], back_row, kr, kk, k, target, h_inf),
                    }
                }
                std.mem.swap([]f16, &prev, &curr);
            }
            var edge: usize = pin;
            if (pass == 0) {
                const k0: u5 = @intCast(self.ks[0]);
                const final_edges = @as(usize, 1) << (self.w - k0);
                edge = argminF16Below(prev[0..final_edges], h_inf);
            }
            var step_i: usize = steps;
            while (step_i > 0) {
                step_i -= 1;
                const ri = (step_i + roll) & (tile_len - 1);
                const k: u5 = @intCast(self.ks[ri]);
                const k_next: u5 = @intCast(self.ks[(ri + 1) & (tile_len - 1)]);
                const kr: u5 = self.w - k_next;
                const bfresh: usize = self.back[ri * self.stride + edge];
                const state = (bfresh << kr) | edge;
                edge = state >> k;
                if (pass == 1) {
                    self.path[ri] = @intCast(state);
                } else if (ri == 0) {
                    break;
                }
            }
            pin = edge;
            pinned = true;
        }
        self.pack(packed_out);
        var sse: f64 = 0;
        for (self.path, self.x) |cw, xv| {
            const d = @as(f64, xv) - @as(f64, self.table[cw]);
            sse += d * d;
        }
        if (recon) |out| {
            for (self.path, self.perm) |cw, p| out[p] = self.table[cw];
        }
        return sse;
    }

    pub fn packStates(rate: format.Rate, ks: *const [tile_len]u8, states: *const [tile_len]u16, out: []u16) void {
        @memset(out, 0);
        for (states, 0..) |cw, t| {
            const k = ks[t];
            const end = rate.bitEnd(t);
            for (0..k) |b| {
                const bit: u16 = (cw >> @intCast(k - 1 - b)) & 1;
                const p = end - k + b;
                const half_index = (p / 32) * 2 + @as(usize, if (p % 32 < 16) 1 else 0);
                out[half_index] |= bit << @intCast(15 - (p % 16));
            }
        }
    }

    fn pack(self: *const Encoder, out: []u16) void {
        packStates(self.rate, &self.ks, &self.path, out);
    }
};

const KShiftKind = enum { k0, k1, k2, k3plus };
const DpVec = @Vector(8, f32);
const DpHalf = @Vector(8, f16);
const DpU8 = @Vector(8, u8);
const DpU32 = @Vector(8, u32);
const DpShift = @Vector(8, u5);

/// Step 0 of `Encoder.encodeTile`: 8 edges per vector, bit-identical to the scalar loop.
fn step0Vec(
    table: []const f32,
    curr: []f16,
    back_row: []u8,
    kr: u5,
    kk: usize,
    k: u5,
    target: f32,
    pinned: bool,
    pin: usize,
    h_inf: f32,
) void {
    const edges = curr.len;
    const target_v: DpVec = @splat(target);
    const h_inf_v: DpVec = @splat(h_inf);
    const pin_v: DpU32 = @splat(@intCast(pin));
    const k_v: DpShift = @splat(k);
    const iota8: DpU32 = std.simd.iota(u32, 8);
    var e: usize = 0;
    while (e + 8 <= edges) : (e += 8) {
        var best: DpVec = h_inf_v;
        var best_fresh: DpU8 = @splat(0);
        for (0..kk) |fresh| {
            const base = (fresh << kr) | e;
            const dh = @as(DpVec, table[base..][0..8].*) - target_v;
            var err = @min(dh * dh, h_inf_v);
            if (pinned) {
                const cw_v = @as(DpU32, @splat(@intCast(base))) + iota8;
                const ok = (cw_v >> k_v) == pin_v;
                err = @select(f32, ok, err, h_inf_v);
            }
            const lt = err < best;
            best = @select(f32, lt, err, best);
            best_fresh = @select(u8, lt, @as(DpU8, @splat(@intCast(fresh))), best_fresh);
        }
        curr[e..][0..8].* = @as(DpHalf, @floatCast(best));
        back_row[e..][0..8].* = best_fresh;
    }
    while (e < edges) : (e += 1) {
        var best: f32 = h_inf;
        var best_fresh: u8 = 0;
        for (0..kk) |fresh| {
            const cw = (fresh << kr) | e;
            const pred = cw >> k;
            const err: f32 = if (pinned and pred != pin) h_inf else blk: {
                const dh = table[cw] - target;
                break :blk @min(dh * dh, h_inf);
            };
            if (err < best) {
                best = err;
                best_fresh = @intCast(fresh);
            }
        }
        curr[e] = @floatCast(best);
        back_row[e] = best_fresh;
    }
}

/// Steps 1..N of `Encoder.encodeTile`: 8 edges per vector with comptime-specialized `prev` fetch.
/// Each lane computes `@mulAdd(f32, dh, dh, prev[cw >> k])` and breaks ties to the lowest `fresh`,
/// matching the scalar loop bit for bit.
fn stepNextVec(
    comptime kind: KShiftKind,
    table: []const f32,
    prev: []const f16,
    curr: []f16,
    back_row: []u8,
    kr: u5,
    kk: usize,
    k: u5,
    target: f32,
    h_inf: f32,
) void {
    const edges = curr.len;
    const target_v: DpVec = @splat(target);
    const h_inf_v: DpVec = @splat(h_inf);
    var e: usize = 0;
    while (e + 8 <= edges) : (e += 8) {
        var best: DpVec = h_inf_v;
        var best_fresh: DpU8 = @splat(0);
        for (0..kk) |fresh| {
            const base = (fresh << kr) | e;
            const p0 = base >> k;
            const pv: DpVec = switch (kind) {
                .k3plus => @splat(@as(f32, @floatCast(prev[p0]))),
                .k2 => blk: {
                    const a: f32 = @floatCast(prev[p0]);
                    const b: f32 = @floatCast(prev[p0 + 1]);
                    break :blk .{ a, a, a, a, b, b, b, b };
                },
                .k1 => blk: {
                    const p4: @Vector(4, f32) = @floatCast(@as(@Vector(4, f16), prev[p0..][0..4].*));
                    break :blk @shuffle(f32, p4, undefined, [8]i32{ 0, 0, 1, 1, 2, 2, 3, 3 });
                },
                .k0 => @floatCast(@as(DpHalf, prev[p0..][0..8].*)),
            };
            const dh = @as(DpVec, table[base..][0..8].*) - target_v;
            const err = @mulAdd(DpVec, dh, dh, pv);
            const lt = err < best;
            best = @select(f32, lt, err, best);
            best_fresh = @select(u8, lt, @as(DpU8, @splat(@intCast(fresh))), best_fresh);
        }
        curr[e..][0..8].* = @as(DpHalf, @floatCast(best));
        back_row[e..][0..8].* = best_fresh;
    }
    while (e < edges) : (e += 1) {
        var best: f32 = h_inf;
        var best_fresh: u8 = 0;
        for (0..kk) |fresh| {
            const cw = (fresh << kr) | e;
            const dh = table[cw] - target;
            const err = @mulAdd(f32, dh, dh, @as(f32, @floatCast(prev[cw >> k])));
            if (err < best) {
                best = err;
                best_fresh = @intCast(fresh);
            }
        }
        curr[e] = @floatCast(best);
        back_row[e] = best_fresh;
    }
}

/// Lowest index of the strict minimum below `limit` in an `f16` cost slice, or `0` if none is `< limit`.
pub fn argminF16Below(costs: []const f16, limit: f32) usize {
    var best_v: DpVec = @splat(limit);
    var best_i: DpU32 = @splat(0);
    var lane_base: DpU32 = std.simd.iota(u32, 8);
    var i: usize = 0;
    while (i + 8 <= costs.len) : (i += 8) {
        const v: DpVec = @floatCast(@as(DpHalf, costs[i..][0..8].*));
        const lt = v < best_v;
        best_i = @select(u32, lt, lane_base, best_i);
        best_v = @select(f32, lt, v, best_v);
        lane_base += @splat(@as(u32, 8));
    }
    var best: f32 = limit;
    var edge: u32 = 0;
    inline for (0..8) |l| {
        const lv = best_v[l];
        const li = best_i[l];
        if (lv < best or (lv == best and lv < limit and li < edge)) {
            best = lv;
            edge = li;
        }
    }
    while (i < costs.len) : (i += 1) {
        const v: f32 = @floatCast(costs[i]);
        if (v < best) {
            best = v;
            edge = @intCast(i);
        }
    }
    return edge;
}

fn testTile(prng: *std.Random.DefaultPrng, tile: *[tile_len]f32) void {
    const r = prng.random();
    for (tile) |*v| v.* = r.floatNorm(f32);
}

test "encode: every code the search writes decodes to the values it scored" {
    const Case = struct { dec: format.Decode, n: u32 };
    const spec1_w15: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    const spec1_w16: format.Decode = .{ .codebook = .spec1, .window = .w16, .table = codebook_tables.indexOf("spec1-w16") };
    const cases = [_]Case{
        .{ .dec = spec1_w15, .n = 24 },
        .{ .dec = spec1_w15, .n = 36 },
        .{ .dec = spec1_w15, .n = 40 },
        .{ .dec = spec1_w15, .n = 64 },
        .{ .dec = spec1_w16, .n = 32 },
        .{ .dec = spec1_w16, .n = 48 },
        .{ .dec = spec1_w16, .n = 64 },
    };
    const n_cases = cases.len;
    var errs: [n_cases * 3]?anyerror = @splat(null);
    var all_tiles: [n_cases][3][tile_len]f32 = undefined;
    for (0..n_cases) |ci| {
        var prng = std.Random.DefaultPrng.init(7 + ci);
        for (0..3) |ti| testTile(&prng, &all_tiles[ci][ti]);
    }
    const Ctx = struct {
        cases: []const Case,
        all_tiles: []const [3][tile_len]f32,
        errs: []?anyerror,
        next: std.atomic.Value(usize) = .init(0),
        leak: std.atomic.Value(bool) = .init(false),

        fn work(self: *@This()) void {
            var gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (gpa.deinit() != .ok) {
                self.leak.store(true, .release);
            };
            const wa = gpa.allocator();
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.cases.len * 3) return;
                const ci = idx / 3;
                const ti = idx % 3;
                const c = self.cases[ci];
                const rate = format.Rate{ .n = c.n };
                var enc = Encoder.init(wa, rate, c.dec) catch |err| {
                    self.errs[idx] = err;
                    return;
                };
                defer enc.deinit();
                const tile = self.all_tiles[ci][ti];
                var packed_out: [64]u16 = undefined;
                var recon: [tile_len]f32 = undefined;
                const cost = enc.encodeTile(&tile, packed_out[0..c.n], &recon) catch |err| {
                    self.errs[idx] = err;
                    return;
                };
                var decoded: [tile_len]u16 = undefined;
                format.decodeTile(packed_out[0..c.n], rate, c.dec, &decoded);
                var sse: f64 = 0;
                for (tile, recon, decoded) |x, r, d| {
                    if (format.f32ToF16Bits(r) != d) {
                        self.errs[idx] = error.TestUnexpectedResult;
                        return;
                    }
                    const e = @as(f64, x) - @as(f64, format.f16BitsToF32(d));
                    sse += e * e;
                }
                if (!std.math.approxEqRel(f64, sse, cost, 1e-9)) {
                    self.errs[idx] = error.TestUnexpectedResult;
                    return;
                }
            }
        }
    };
    var ctx = Ctx{ .cases = &cases, .all_tiles = &all_tiles, .errs = &errs };
    const nw = @min(cases.len * 3, @min(std.Thread.getCpuCount() catch 4, 12));
    var threads: [12]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..nw - 1) |_| {
        threads[spawned] = std.Thread.spawn(.{}, Ctx.work, .{&ctx}) catch break;
        spawned += 1;
    }
    ctx.work();
    for (threads[0..spawned]) |th| th.join();
    if (ctx.leak.load(.acquire)) return error.MemoryLeakDetected;
    for (errs) |maybe_err| {
        if (maybe_err) |err| return err;
    }
}

test "encode: the pinned pass equals brute force over every tail-biting path" {
    const t = std.testing;
    const patterns = [_][]const u8{ &.{ 2, 3, 2, 2, 3, 2 }, &.{ 1, 2, 1, 2, 1, 2 }, &.{ 3, 3, 3, 3, 3 } };
    var prng = std.Random.DefaultPrng.init(11);
    const r = prng.random();
    const w: u5 = 5;
    var table: [1 << w]f64 = undefined;
    for (patterns) |ks| {
        for (0..3) |_| {
            for (&table) |*v| v.* = r.float(f64) * 4 - 2;
            var x: [8]f64 = undefined;
            for (x[0..ks.len]) |*v| v.* = r.floatNorm(f64);
            const xs = x[0..ks.len];
            var kmin: u5 = 31;
            var total: u6 = 0;
            for (ks) |k| {
                kmin = @min(kmin, @as(u5, @intCast(k)));
                total += @intCast(k);
            }
            const k0: u5 = @intCast(ks[0]);
            const regs = @as(usize, 1) << (w - k0);
            var brute: [32]f64 = @splat(std.math.inf(f64));
            const mask: u32 = (1 << w) - 1;
            const reg_mask: u32 = (@as(u32, 1) << (w - k0)) - 1;
            for (0..(@as(usize, 1) << w)) |pre| {
                for (0..(@as(usize, 1) << total)) |fs| {
                    var cw: u32 = @intCast(pre);
                    var rest = fs;
                    var cost: f64 = 0;
                    for (ks, xs) |k, xv| {
                        const f: u32 = @intCast(rest & ((@as(usize, 1) << @intCast(k)) - 1));
                        rest >>= @intCast(k);
                        cw = ((cw << @intCast(k)) | f) & mask;
                        const d = xv - table[cw];
                        cost += d * d;
                    }
                    if ((cw & reg_mask) != (@as(u32, @intCast(pre)) & reg_mask)) continue;
                    const reg = pre & reg_mask;
                    brute[reg] = @min(brute[reg], cost);
                }
            }
            var work = try Work.init(t.allocator, w, ks.len, kmin);
            defer work.deinit(t.allocator);
            var path: [8]u16 = undefined;
            var best: f64 = std.math.inf(f64);
            for (0..regs) |reg| {
                const c = viterbiPass(&work, xs, ks, &table, w, @intCast(reg), path[0..ks.len]);
                try t.expectApproxEqAbs(brute[reg], c, 1e-12);
                var again: f64 = 0;
                for (xs, path[0..ks.len]) |xv, cw| {
                    const d = xv - table[cw];
                    again += d * d;
                }
                try t.expectApproxEqAbs(c, again, 1e-12);
                for (path[1..ks.len], ks[1..], 0..) |cur, k, i| {
                    try t.expectEqual(cur >> @intCast(k), path[i] & ((@as(u16, 1) << @intCast(w - k)) - 1));
                }
                best = @min(best, c);
            }
            const exact = try exactTailBiting(t.allocator, &work, xs, ks, &table, w, path[0..ks.len]);
            try t.expectApproxEqAbs(best, exact, 1e-12);
            const free = viterbiPass(&work, xs, ks, &table, w, null, path[0..ks.len]);
            try t.expect(free <= best + 1e-12);
        }
    }
}

test "encode: the half-tile warm-up pin reaches the exact tail-biting optimum on narrow windows" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(23);
    const spec1_dec: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    const hm = spec1_dec.hashMask(.{ .n = 40 }).?;
    var table: [512]f64 = undefined;
    for (&table, 0..) |*v, cw| v.* = format.f16BitsToF32(format.decodeHashMask(@intCast(cw), hm));
    var all_tiles: [4][4][tile_len]f32 = undefined;
    for (0..4) |n| {
        for (0..4) |ti| {
            testTile(&prng, &all_tiles[n][ti]);
        }
    }
    const ns = [_]u32{ 24, 40, 44, 56 };
    const WorkPool = struct {
        tiles: *const [4][4][tile_len]f32,
        table: *const [512]f64,
        next: std.atomic.Value(usize) = .init(0),
        err: ?anyerror = null,
        mu: std.c.pthread_mutex_t = .{},

        fn run(self: *@This()) void {
            var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (w_gpa.deinit() != .ok) {
                _ = std.c.pthread_mutex_lock(&self.mu);
                if (self.err == null) self.err = error.MemoryLeakDetected;
                _ = std.c.pthread_mutex_unlock(&self.mu);
            };
            const wa = w_gpa.allocator();
            var perm: [tile_len]usize = undefined;
            format.tensorCorePerm(&perm);
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= 16) return;
                const ni = idx / 4;
                const ti = idx % 4;
                const rate = format.Rate{ .n = ns[ni] };
                var ks: [256]u8 = undefined;
                var kmin: u5 = 31;
                for (&ks, 0..) |*k, i| {
                    k.* = @intCast(rate.freshBits(i));
                    kmin = @min(kmin, @as(u5, @intCast(k.*)));
                }
                var work = Work.init(wa, 9, 256, kmin) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                };
                defer work.deinit(wa);
                const k0: u5 = @intCast(ks[0]);
                const tile = self.tiles[ni][ti];
                var x: [256]f64 = undefined;
                var rolled_x: [256]f64 = undefined;
                var rolled_k: [256]u8 = undefined;
                for (&x, 0..) |*v, i| {
                    v.* = tile[perm[i]];
                    rolled_x[i] = tile[perm[(i + 128) % 256]];
                    rolled_k[i] = ks[(i + 128) % 256];
                }
                var path: [256]u16 = undefined;
                _ = viterbiPass(&work, &rolled_x, &rolled_k, self.table, 9, null, &path);
                const reg: u32 = path[127] & ((@as(u32, 1) << (9 - k0)) - 1);
                const cost = viterbiPass(&work, &x, &ks, self.table, 9, reg, &path);
                const exact = exactTailBiting(wa, &work, &x, &ks, self.table, 9, &path) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                };
                t.expectEqual(exact, cost) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                };
            }
        }
    };
    var wp = WorkPool{ .tiles = &all_tiles, .table = &table };
    const nw = @min(@as(usize, 16), @min(std.Thread.getCpuCount() catch 4, 12));
    var threads: [12]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..nw - 1) |_| {
        threads[spawned] = std.Thread.spawn(.{}, WorkPool.run, .{&wp}) catch break;
        spawned += 1;
    }
    wp.run();
    for (threads[0..spawned]) |th| th.join();
    if (wp.err) |e| return e;
}

fn fixtureSlice(comptime T: type, view: st.TensorView) []const T {
    return st.slice(T, view);
}

pub const PinCase = struct { dec: format.Decode, n: u32, pin_pass: u32 };

/// Every SPEC1 search plan the reference's shortened pin pass was dumped for (K1.5, K2 and K3 at a=32, 64).
pub const pin_cases = blk: {
    const spec1_w15: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    var out: [6]PinCase = undefined;
    var i: usize = 0;
    for ([_]u32{ 24, 32, 48 }) |n| for ([_]u32{ 32, 64 }) |a| {
        out[i] = .{ .dec = spec1_w15, .n = n, .pin_pass = a };
        i += 1;
    };
    break :blk out;
};

/// The tiles the reference searched, row-major, and the codewords it chose for each case.
pub const PinFixture = struct {
    allocator: std.mem.Allocator,
    file: st.File,
    tiles: []f32,

    pub fn load(allocator: std.mem.Allocator) !PinFixture {
        var file = try st.parse(allocator, st.pinpass);
        errdefer file.deinit(allocator);
        const kernel_order = fixtureSlice(f32, file.tensors.get("x").?);
        const tiles = try allocator.alloc(f32, kernel_order.len);
        var perm: [tile_len]usize = undefined;
        format.tensorCorePerm(&perm);
        for (0..kernel_order.len / tile_len) |ti| {
            for (perm, 0..) |p, i| tiles[ti * tile_len + p] = kernel_order[ti * tile_len + i];
        }
        return .{ .allocator = allocator, .file = file, .tiles = tiles };
    }

    pub fn deinit(self: *PinFixture) void {
        self.allocator.free(self.tiles);
        self.file.deinit(self.allocator);
    }

    pub fn states(self: PinFixture, c: PinCase) []const u16 {
        var key: [48]u8 = undefined;
        const name = std.fmt.bufPrint(&key, "{s}_n{d}_w{d}_a{d}", .{ @tagName(c.dec.codebook), c.n, c.dec.window.bits(), c.pin_pass }) catch unreachable;
        return fixtureSlice(u16, self.file.tensors.get(name).?);
    }

    /// The packed halfwords of the case's tile `ti`, the way the loader reads them.
    pub fn packedTile(self: PinFixture, c: PinCase, ti: usize, out: []u16) void {
        var ks: [tile_len]u8 = undefined;
        for (&ks, 0..) |*k, i| k.* = @intCast((format.Rate{ .n = c.n }).freshBits(i));
        Encoder.packStates(.{ .n = c.n }, &ks, self.states(c)[ti * tile_len ..][0..tile_len], out);
    }
};

test "encode: a shortened pin pass picks the reference search's codes, code for code" {
    const t = std.testing;
    var fx = try PinFixture.load(t.allocator);
    defer fx.deinit();
    const n_tiles = fx.tiles.len / tile_len;
    const total = pin_cases.len * n_tiles;

    var differs: [pin_cases.len]std.atomic.Value(u32) = undefined;
    for (&differs) |*d| d.* = .init(0);

    const Worker = struct {
        pin_fx: *PinFixture,
        n_tiles: usize,
        differs: *[pin_cases.len]std.atomic.Value(u32),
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
                if (idx >= pin_cases.len * self.n_tiles) return;
                // Process hardest cases (n=48 at end) first for better load balancing across threads.
                const rev = (pin_cases.len * self.n_tiles - 1) - idx;
                const ci = rev / self.n_tiles;
                const ti = rev % self.n_tiles;
                const c = pin_cases[ci];
                var enc = Encoder.initPinned(wa, .{ .n = c.n }, c.dec, c.pin_pass) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                };
                defer enc.deinit();
                var want: [64]u16 = undefined;
                var got: [64]u16 = undefined;
                self.pin_fx.packedTile(c, ti, want[0..c.n]);
                _ = enc.encodeTile(self.pin_fx.tiles[ti * tile_len ..][0..tile_len], got[0..c.n], null) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                };
                std.testing.expectEqualSlices(u16, want[0..c.n], got[0..c.n]) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                };
                if (self.differs[ci].load(.monotonic) == 0) {
                    var full = Encoder.init(wa, .{ .n = c.n }, c.dec) catch |e| {
                        _ = std.c.pthread_mutex_lock(&self.mu);
                        if (self.err == null) self.err = e;
                        _ = std.c.pthread_mutex_unlock(&self.mu);
                        return;
                    };
                    defer full.deinit();
                    var exact: [64]u16 = undefined;
                    _ = full.encodeTile(self.pin_fx.tiles[ti * tile_len ..][0..tile_len], exact[0..c.n], null) catch |e| {
                        _ = std.c.pthread_mutex_lock(&self.mu);
                        if (self.err == null) self.err = e;
                        _ = std.c.pthread_mutex_unlock(&self.mu);
                        return;
                    };
                    if (!std.mem.eql(u16, got[0..c.n], exact[0..c.n])) _ = self.differs[ci].fetchAdd(1, .monotonic);
                }
            }
        }
    };
    var w = Worker{ .pin_fx = &fx, .n_tiles = n_tiles, .differs = &differs };
    const nw = @min(total, @min(std.Thread.getCpuCount() catch 4, 12));
    var threads: [12]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..nw - 1) |_| {
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{&w}) catch break;
        spawned += 1;
    }
    w.run();
    for (threads[0..spawned]) |th| th.join();
    if (w.err) |e| return e;
    for (&differs) |*d| try std.testing.expect(d.load(.monotonic) > 0);
}

test "encode: a pin pass that is not a multiple of 16 in 16..128 is refused by name" {
    const t = std.testing;
    const spec1_w15: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    for ([_]u32{ 0, 8, 24, 129, 144, 256 }) |a| {
        try expectError(error.PinPassUnsupported, Encoder.initPinned(t.allocator, .{ .n = 32 }, spec1_w15, a));
    }
    for ([_]u32{ 16, 32, 64, 112, 128 }) |a| {
        var enc = try Encoder.initPinned(t.allocator, .{ .n = 32 }, spec1_w15, a);
        enc.deinit();
    }
}

test "encode: a rate, window, or retired codebook the encoder does not support is refused" {
    const t = std.testing;
    const spec1_w15: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    try expectError(error.RateUnsupported, Encoder.init(t.allocator, .{ .n = 41 }, spec1_w15));
    try expectError(error.RateUnsupported, Encoder.init(t.allocator, .{ .n = 8 }, spec1_w15));
    try expectError(error.WindowUnsupported, Encoder.init(t.allocator, .{ .n = 128 }, .{ .codebook = .spec1, .window = .w8, .table = codebook_tables.indexOf("spec1-w15") }));
    // Retired EXL3/STD1 codebooks are refused by the encoder (serving decoders in src/exl3 stay intact).
    for ([_]format.Decode{
        .{ .codebook = .mcg, .window = .w15 },
        .{ .codebook = .mul1, .window = .w15 },
        .{ .codebook = .std1, .window = .w15, .table = codebook_tables.indexOf("std1") },
        .{ .codebook = .alpha, .window = .w15 },
    }) |retired| {
        try t.expect(!searchable(retired, .{ .n = 32 }));
        try expectError(error.CodebookUnsupported, Encoder.init(t.allocator, .{ .n = 32 }, retired));
    }
}

test "encode: a short packed slice or a window outside 12..16 is refused" {
    const t = std.testing;
    const spec1_w15: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    try expectError(error.WindowUnsupported, Encoder.init(t.allocator, .{ .n = 32 }, .{ .codebook = .spec1, .window = .w11, .table = codebook_tables.indexOf("spec1-w15") }));
    try expectError(error.RateUnsupported, Encoder.init(t.allocator, .{ .n = 15 }, spec1_w15));
    var enc = try Encoder.init(t.allocator, .{ .n = 24 }, spec1_w15);
    defer enc.deinit();
    var tile: [tile_len]f32 = undefined;
    @memset(&tile, 0);
    var codes: [16]u16 = undefined;
    try expectError(error.ShapeMismatch, enc.encodeTile(&tile, &codes, null));
}

test "encode: PAIR1 is searchable at window 16 and every even rate from K1.5 to K4, and its encoder refuses the rest" {
    const t = std.testing;
    const pair1: format.Decode = .{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };
    var n: u32 = format.Rate.min_n;
    while (n <= format.Rate.max_n) : (n += 1) try t.expectEqual(n % 2 == 0 and n >= 24 and n <= 64, searchable(pair1, .{ .n = n }));
    try t.expect(!searchable(.{ .codebook = .pair1, .window = .w15 }, .{ .n = 32 }));
    try expectError(error.WindowUnsupported, Encoder.init(t.allocator, .{ .n = 32 }, .{ .codebook = .pair1, .window = .w15 }));
    try expectError(error.RateUnsupported, Encoder.init(t.allocator, .{ .n = 66 }, pair1));
    try expectError(error.PinPassUnsupported, Encoder.initPinned(t.allocator, .{ .n = 32 }, pair1, 8));
}

test "encode: the PAIR1 encoder writes the host pair search's codewords, which decode to the values it returns" {
    const t = std.testing;
    const pair1: format.Decode = .{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };
    const Case = struct { n: u32, pin: u32 };
    const cases = [_]Case{
        .{ .n = 24, .pin = full_pin_pass }, .{ .n = 24, .pin = default_pin_pass },
        .{ .n = 28, .pin = full_pin_pass }, .{ .n = 28, .pin = default_pin_pass },
        .{ .n = 36, .pin = full_pin_pass }, .{ .n = 36, .pin = default_pin_pass },
        .{ .n = 64, .pin = full_pin_pass }, .{ .n = 64, .pin = default_pin_pass },
    };
    var prng = std.Random.DefaultPrng.init(23);
    var tiles: [cases.len][tile_len]f32 = undefined;
    for (&tiles) |*tile| testTile(&prng, tile);
    var errs: [cases.len]?anyerror = @splat(null);
    const Job = struct {
        fn run(c: Case, dec: format.Decode, tile: *const [tile_len]f32, err_out: *?anyerror) void {
            var gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (gpa.deinit() != .ok and err_out.* == null) {
                err_out.* = error.MemoryLeakDetected;
            };
            const wa = gpa.allocator();
            const rate = format.Rate{ .n = c.n };
            var enc = Encoder.initPinned(wa, rate, dec, c.pin) catch |e| {
                err_out.* = e;
                return;
            };
            defer enc.deinit();
            var search = pair_search.Search.init(wa, rate) catch |e| {
                err_out.* = e;
                return;
            };
            defer search.deinit(wa);
            var words: [64]u16 = undefined;
            var recon: [tile_len]f32 = undefined;
            _ = enc.encodeTile(tile, words[0..c.n], &recon) catch |e| {
                err_out.* = e;
                return;
            };
            var x: [tile_len]f32 = undefined;
            for (&x, enc.perm) |*v, p| v.* = tile[p];
            var cws: [pair_search.pairs]u16 = undefined;
            search.run(&x, c.pin / 2, &cws);
            var states: [tile_len]u16 = undefined;
            var ks: [tile_len]u8 = undefined;
            pair_search.expandScalar(rate, &cws, &states, &ks);
            t.expectEqualSlices(u16, &states, &enc.path) catch |e| {
                err_out.* = e;
                return;
            };
            var got: [tile_len]u16 = undefined;
            format.decodeTile(words[0..c.n], rate, dec, &got);
            for (got, recon) |g, r| t.expectEqual(g, format.f32ToF16Bits(r)) catch |e| {
                err_out.* = e;
                return;
            };
        }
    };
    var threads: [cases.len - 1]std.Thread = undefined;
    var spawned: usize = 0;
    for (cases[1..], 1..) |c, i| {
        threads[spawned] = std.Thread.spawn(.{}, Job.run, .{ c, pair1, &tiles[i], &errs[i] }) catch {
            Job.run(c, pair1, &tiles[i], &errs[i]);
            continue;
        };
        spawned += 1;
    }
    Job.run(cases[0], pair1, &tiles[0], &errs[0]);
    for (threads[0..spawned]) |th| th.join();
    for (errs) |maybe_err| if (maybe_err) |e| return e;
}

test "encode: SPEC1 on spec1-w15 is searchable at every rate from K1 to K8, and retired STD1 is refused" {
    const t = std.testing;
    const spec1: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    const std1: format.Decode = .{ .codebook = .std1, .window = .w15, .table = codebook_tables.indexOf("std1") };
    var n: u32 = format.Rate.min_n;
    while (n <= format.Rate.max_n) : (n += 2) {
        try t.expect(searchable(spec1, .{ .n = n }));
        try t.expect(!searchable(std1, .{ .n = n }));
    }
}

test "encode: vectorized DP steps, argminF16Below, and viterbiPass match scalar bit for bit" {
    const t = std.testing;
    const a = t.allocator;
    const h_inf: f32 = 65504.0;
    var prng = std.Random.DefaultPrng.init(0x5eed_e4c0);
    const rnd = prng.random();

    // 1. step0Vec (unpinned and pinned) + stepNextVec across all k shift kinds (0, 1, 2, 3, 4) and edge sizes (0, 1, 7, 8, 9, 16, 33).
    const kr_cases = [_]u5{ 4, 5, 6 };
    for (kr_cases) |kr| {
        const edges = @as(usize, 1) << kr;
        const kk: usize = 8;
        const table = try a.alloc(f32, kk * edges);
        defer a.free(table);
        for (table) |*v| v.* = rnd.floatNorm(f32) * 2.0;
        // Inject ties and extreme values to test strict-< tie-breaking and h_inf clamping.
        table[0] = 0.5;
        table[edges] = 0.5;
        table[2 * edges + 3] = 1e4;

        const prev = try a.alloc(f16, kk * edges);
        defer a.free(prev);
        for (prev) |*v| v.* = @floatCast(@abs(rnd.floatNorm(f32)) * 5.0);
        prev[0] = @floatCast(@as(f32, 0.0));
        prev[1] = @floatCast(@as(f32, -0.0));

        const sub_lens = [_]usize{ 0, 1, 3, 7, 8, 9, 15, edges };
        for ([_]u5{ 0, 1, 2, 3, 4 }) |k| {
            for (sub_lens) |len| {
                const want_c = try a.alloc(f16, len);
                defer a.free(want_c);
                const got_c = try a.alloc(f16, len);
                defer a.free(got_c);
                const want_b = try a.alloc(u8, len);
                defer a.free(want_b);
                const got_b = try a.alloc(u8, len);
                defer a.free(got_b);
                const target: f32 = 0.37;

                // step0 unpinned and pinned
                for ([_]bool{ false, true }) |pinned| {
                    const pin: usize = 1;
                    for (0..len) |e| {
                        var best: f32 = h_inf;
                        var bf: u8 = 0;
                        for (0..kk) |fresh| {
                            const cw = (fresh << kr) | e;
                            const pred = cw >> k;
                            const err: f32 = if (pinned and pred != pin) h_inf else blk: {
                                const dh = table[cw] - target;
                                break :blk @min(dh * dh, h_inf);
                            };
                            if (err < best) {
                                best = err;
                                bf = @intCast(fresh);
                            }
                        }
                        want_c[e] = @floatCast(best);
                        want_b[e] = bf;
                    }
                    step0Vec(table, got_c, got_b, kr, kk, k, target, pinned, pin, h_inf);
                    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_c), std.mem.sliceAsBytes(got_c));
                    try t.expectEqualSlices(u8, want_b, got_b);
                }

                // stepNext
                for (0..len) |e| {
                    var best: f32 = h_inf;
                    var bf: u8 = 0;
                    for (0..kk) |fresh| {
                        const cw = (fresh << kr) | e;
                        const dh = table[cw] - target;
                        const err = @mulAdd(f32, dh, dh, @as(f32, @floatCast(prev[cw >> k])));
                        if (err < best) {
                            best = err;
                            bf = @intCast(fresh);
                        }
                    }
                    want_c[e] = @floatCast(best);
                    want_b[e] = bf;
                }
                switch (k) {
                    0 => stepNextVec(.k0, table, prev, got_c, got_b, kr, kk, k, target, h_inf),
                    1 => stepNextVec(.k1, table, prev, got_c, got_b, kr, kk, k, target, h_inf),
                    2 => stepNextVec(.k2, table, prev, got_c, got_b, kr, kk, k, target, h_inf),
                    else => stepNextVec(.k3plus, table, prev, got_c, got_b, kr, kk, k, target, h_inf),
                }
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want_c), std.mem.sliceAsBytes(got_c));
                try t.expectEqualSlices(u8, want_b, got_b);
            }
        }
    }

    // 2. argminF16Below across edge lengths, ties, all-at-limit, NaN, -0.0, and tail minima.
    const argmin_lens = [_]usize{ 0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129 };
    for (argmin_lens) |n| {
        const buf = try a.alloc(f16, n);
        defer a.free(buf);
        for (0..6) |kind| {
            for (buf, 0..) |*v, idx| {
                v.* = switch (kind) {
                    0 => @floatCast(@abs(rnd.floatNorm(f32)) * 10.0),
                    1 => @floatCast(h_inf), // all at limit -> 0
                    2 => @floatCast(@as(f32, if (idx == 5 or idx == 10 or idx == n -| 1) 1.5 else 3.0)), // cross-lane ties
                    3 => if (idx == 0) std.math.nan(f16) else @floatCast(@as(f32, 2.0)),
                    4 => if (idx % 2 == 0) @as(f16, -0.0) else @as(f16, 0.0),
                    else => @floatCast(@as(f32, if (idx + 1 == n) -5.0 else 5.0)), // min in scalar tail
                };
            }
            var best: f32 = h_inf;
            var want: usize = 0;
            for (buf, 0..) |c, idx| {
                const v: f32 = @floatCast(c);
                if (v < best) {
                    best = v;
                    want = idx;
                }
            }
            try t.expectEqual(want, argminF16Below(buf, h_inf));
        }
    }
}

test "encode: Code.of and pairSearchable reject mismatched table codebooks and out-of-bounds table indices" {
    const t = std.testing;
    const rate: format.Rate = .{ .n = 32 };
    const std1_tid = codebook_tables.indexOf("std1");
    const pair1_tid = codebook_tables.indexOf("pair1-w16-v1");
    const spec1_tid = codebook_tables.indexOf("spec1-w15");

    // 1. A spec1 Decode carrying the retired std1 table index must be refused (never silently encode STD1).
    const spec1_with_std1: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = std1_tid };
    try t.expect(Code.of(spec1_with_std1, rate) == null);
    try t.expect(!searchable(spec1_with_std1, rate));
    try expectError(error.CodebookUnsupported, Encoder.init(t.allocator, rate, spec1_with_std1));

    // 2. A spec1 Decode carrying pair1-w16-v1 must be refused (never reinterpret pair1.rot as hashMask.mask!).
    const spec1_with_pair1: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = pair1_tid };
    try t.expect(Code.of(spec1_with_pair1, rate) == null);
    try t.expect(!searchable(spec1_with_pair1, rate));
    try expectError(error.CodebookUnsupported, Encoder.init(t.allocator, rate, spec1_with_pair1));

    // 3. An out-of-bounds table index must return null / CodebookUnsupported, never panic.
    const spec1_oob: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = 255 };
    try t.expect(Code.of(spec1_oob, rate) == null);
    try t.expect(spec1_oob.hashMask(rate) == null);
    try t.expect(codebook_tables.tabledPair(255, rate) == null);
    try t.expect(codebook_tables.tabledPair(pair1_tid, rate) == null);

    // 4. A pair1 Decode carrying a mismatched or out-of-bounds table index is refused too.
    try t.expect(!pairSearchable(.{ .codebook = .pair1, .window = .w16, .table = spec1_tid }, rate));
    try t.expect(!pairSearchable(.{ .codebook = .pair1, .window = .w16, .table = 255 }, rate));
}

test "pair1 window 18 pinned search packs exactly the reconstructed tile" {
    const t = std.testing;
    const dec: format.Decode = .{ .codebook = .pair1, .window = .w18, .table = codebook_tables.indexOf("pair1-w16-v1") };
    try t.expect(!searchable(dec, .{ .n = 42 }));
    const ns = [_]u32{ 44, 48, 56, 64 };
    var rng = std.Random.DefaultPrng.init(18);
    var tiles: [ns.len][tile_len]f32 = undefined;
    for (&tiles) |*tile| testTile(&rng, tile);
    var errs: [ns.len]?anyerror = @splat(null);
    const Job = struct {
        fn run(n: u32, d: format.Decode, tile: *const [tile_len]f32, err_out: *?anyerror) void {
            var gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (gpa.deinit() != .ok and err_out.* == null) {
                err_out.* = error.MemoryLeakDetected;
            };
            const rate: format.Rate = .{ .n = n };
            var enc = Encoder.initPinned(gpa.allocator(), rate, d, default_pin_pass) catch |e| {
                err_out.* = e;
                return;
            };
            defer enc.deinit();
            var packed_words: [64]u16 = undefined;
            var recon: [tile_len]f32 = undefined;
            _ = enc.encodeTile(tile, packed_words[0..n], &recon) catch |e| {
                err_out.* = e;
                return;
            };
            var got: [tile_len]u16 = undefined;
            format.decodeTile(packed_words[0..n], rate, d, &got);
            for (got, recon) |g, r| t.expectEqual(g, format.f32ToF16Bits(r)) catch |e| {
                err_out.* = e;
                return;
            };
        }
    };
    var threads: [ns.len - 1]std.Thread = undefined;
    var spawned: usize = 0;
    for (ns[1..], 1..) |n, i| {
        threads[spawned] = std.Thread.spawn(.{}, Job.run, .{ n, dec, &tiles[i], &errs[i] }) catch {
            Job.run(n, dec, &tiles[i], &errs[i]);
            continue;
        };
        spawned += 1;
    }
    Job.run(ns[0], dec, &tiles[0], &errs[0]);
    for (threads[0..spawned]) |th| th.join();
    for (errs) |maybe_err| if (maybe_err) |e| return e;
}

test "pair1 window 18 lane funnels and int8 bounds at every admitted rate" {
    const t = std.testing;
    const dec: format.Decode = .{ .codebook = .pair1, .window = .w18 };
    var rng = std.Random.DefaultPrng.init(44);
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    for (22..33) |w| {
        const rate: format.Rate = .{ .n = @intCast(2 * w) };
        const pair = format.pair1Pair(rate).?;
        var words: [32]u32 = undefined;
        rng.random().bytes(std.mem.sliceAsBytes(words[0..w]));
        var got: [tile_len]u16 = undefined;
        format.decodeTile(std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(words[0..w])), rate, dec, &got);
        for (0..32) |lane| {
            const end = (lane + 1) * w;
            const last = (end - 1) / 32;
            const s = (last + 1) * 32 - end;
            const prev = (last + w - 1) % w;
            const curr = (@as(u64, words[prev]) << 32) | words[last];
            const prior = (@as(u64, words[(prev + w - 1) % w]) << 32) | words[prev];
            const low: u32 = @truncate(curr >> @intCast(s));
            const high: u32 = if (w == 32) words[prev] else @truncate(if (s + w < 32) curr >> @intCast(s + w) else prior >> @intCast(s + w - 32));
            const bits = @as(u64, low) | (@as(u64, high >> @intCast(32 - w)) << 32);
            for (0..4) |j| {
                const sh = w - rate.bitEnd(2 * j + 1);
                const cw: u32 = @truncate((bits >> @intCast(sh)) & 0x3ffff);
                const v = format.decodePair(cw, pair);
                for (0..2) |h| try t.expectEqual(v[h], got[perm[8 * lane + 2 * j + h]]);
            }
        }
        // NAX distributes two pairs from each of two adjacent groups to one
        // lane. The last aligned window is shared by the two group reads.
        for (0..32) |lane| {
            const group = ((lane & 16) >> 1) + (lane & 7);
            const b = (lane >> 3) & 1;
            const end = group * 2 * w + w + rate.bitEnd(2 * b + 5);
            const last = (end - 1) / 32;
            try t.expect(last >= 1 and last < w);
            const s = (last + 1) * 32 - end;
            const d = rate.bitEnd(2 * b + 5) - rate.bitEnd(2 * b + 1);
            try t.expect(s + w + d + 18 <= 96);
            const hi = (@as(u64, words[last - 1]) << 32) | words[last];
            const lo = (@as(u64, words[(last + w - 2) % w]) << 32) | words[last - 1];
            const bottom = (hi >> @intCast(s)) & 0xffffffff;
            const top = lo >> @intCast(s);
            const earlier = (bottom >> @intCast(w)) | (top << @intCast(32 - w));
            const later = bottom | (top << 32);
            for ([_]u64{ earlier, later }, 0..) |bits, h| {
                for ([_]usize{ d, 0 }, 0..) |sh, j| {
                    const cw: u32 = @truncate((bits >> @intCast(sh)) & 0x3ffff);
                    const v = format.decodePair(cw, pair);
                    const slot = 16 * group + 8 * h + 2 * b + 4 * j;
                    for (0..2) |k| try t.expectEqual(v[k], got[perm[slot + k]]);
                }
            }
        }
        const mx = format.maxAbsWeight(dec, rate).?;
        // Independent scalar enumeration of both masked halves over 2^18 codes.
        const expected: f32 = switch (rate.n) {
            44...54 => 3.53515625,
            56 => 3.5078125,
            58 => 3.775390625,
            else => 3.71875,
        };
        try t.expectEqual(expected, mx);
        const sc = format.int8WeightScale(dec, rate).?;
        try t.expect(mx * format.f16BitsToF32(sc.inv_sw_h_bits) < 127.5);
    }
}
test "pair1 window 16+18 mixed search packs exactly the reconstructed tile" {
    const t = std.testing;
    const dec: format.Decode = .{ .codebook = .pair1, .window = .w16_18, .table = codebook_tables.indexOf("pair1-w16-v1") };
    var rng = std.Random.DefaultPrng.init(18);
    for ([_]u32{ 28, 48 }) |n| {
        const rate: format.Rate = .{ .n = n };
        var enc = try Encoder.initPinned(t.allocator, rate, dec, default_pin_pass);
        defer enc.deinit();
        try t.expectEqual(@as(u5, if (n == 28) 16 else 18), enc.w);
        var tile: [tile_len]f32 = undefined;
        testTile(&rng, &tile);
        var packed_words: [64]u16 = undefined;
        var recon: [tile_len]f32 = undefined;
        _ = try enc.encodeTile(&tile, packed_words[0..n], &recon);
        var got: [tile_len]u16 = undefined;
        format.decodeTile(packed_words[0..n], rate, dec, &got);
        for (got, recon) |g, r| try t.expectEqual(g, format.f32ToF16Bits(r));
    }
}
