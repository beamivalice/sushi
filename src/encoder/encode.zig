const std = @import("std");
const format = @import("sushi_exl3").format;
const codebook_tables = @import("sushi_exl3").codebook_tables;
const st = @import("safetensors.zig");
const pair_search = @import("pair_search.zig");

pub const tile_len = format.TILE_VALUES;

pub const Error = error{ RateUnsupported, WindowTooNarrow, WindowUnsupported, ShapeMismatch, CodebookUnsupported, PinPassUnsupported } || std.mem.Allocator.Error;

/// Pass 0 of the tail-biting search only picks the pin, the state entering position 0. It covers `pin_pass` positions
/// on each side of the wrap; the full 128 is the whole tile. A multiple of 16 keeps both ends on the rate pattern's period.
pub const full_pin_pass: u32 = tile_len / 2;
pub const default_pin_pass: u32 = 64;

pub fn validPinPass(pin_pass: u32) bool {
    return pin_pass >= 16 and pin_pass <= full_pin_pass and pin_pass % 16 == 0;
}

/// How a codeword decodes in the search: MCG and MUL1 by their own expressions, the hash-mask codebooks (alpha, and
/// STD1 and SPEC1 through their table's row for the rate) by their pair. PAIR1's pair codec reads two weights from one
/// window, which the search's one-codeword-per-weight trellis does not model.
pub const Code = union(enum) {
    mcg,
    mul1,
    hash_mask: format.HashMask,

    pub fn of(dec: format.Decode, rate: format.Rate) ?Code {
        return switch (dec.codebook) {
            .mcg => .mcg,
            .mul1 => .mul1,
            .alpha, .spec1, .std1 => if (dec.hashMask(rate)) |hm| .{ .hash_mask = hm } else null,
            .pair1 => null,
        };
    }

    /// The weight a codeword decodes to, as F16 bits: the host decoders the engine's kernels are held to.
    pub fn value(self: Code, cw: u16) u16 {
        return switch (self) {
            .mcg => format.decodeCodeword(cw, .mcg),
            .mul1 => format.decodeCodeword(cw, .mul1),
            .hash_mask => |hm| format.decodeHashMask(cw, hm),
        };
    }
};

/// Whether the codebook's pair comes from a named table the pack must carry.
pub fn needsTable(cb: format.Codebook) bool {
    return cb.tabledHashMask();
}

/// A table the search can encode against: one of a searchable codebook's, never PAIR1's pair codec.
pub fn tableSearchable(t: *const codebook_tables.Table) bool {
    return needsTable(t.codebook);
}

/// The rates the GPU search and the shard writer run: `--experts-k`'s range in steps of one eighth of a bit.
pub fn runnableRate(rate: format.Rate) bool {
    return rate.n % 2 == 0 and rate.n >= 24 and rate.n <= format.Rate.max_n;
}

/// The codebooks the encoder searches: every scalar decode, STD1 and SPEC1 only at a rate their table has a row for,
/// PAIR1 (`pair_search`) at window 16 and a rate its table has a row for.
pub fn searchable(dec: format.Decode, rate: format.Rate) bool {
    return Code.of(dec, rate) != null or pairSearchable(dec, rate);
}

pub fn pairSearchable(dec: format.Decode, rate: format.Rate) bool {
    return dec.codebook == .pair1 and dec.window == .w16 and format.pair1Pair(rate) != null;
}

/// A table the search can encode against: a scalar codebook's, or PAIR1's (it names the pair rows the search uses).
pub fn tableSearchableAny(t: *const codebook_tables.Table) bool {
    return tableSearchable(t) or t.codebook == .pair1;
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
        if (dec.codebook == .pair1) return initPair(allocator, rate, dec, pin_pass);
        const code = Code.of(dec, rate) orelse return error.CodebookUnsupported;
        if (rate.n % 2 != 0 or rate.n < format.Rate.min_n or rate.n > format.Rate.max_n) return error.RateUnsupported;
        if (dec.window.bits() < 12 or dec.window.bits() > 16) return error.WindowUnsupported;
        if (!validPinPass(pin_pass)) return error.PinPassUnsupported;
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
        if (dec.window != .w16) return error.WindowUnsupported;
        if (!pairSearchable(dec, rate)) return error.RateUnsupported;
        if (!validPinPass(pin_pass)) return error.PinPassUnsupported;
        const search = try allocator.create(pair_search.Search);
        errdefer allocator.destroy(search);
        search.* = pair_search.Search.init(allocator, rate) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
        var self: Encoder = undefined;
        self.allocator = allocator;
        self.rate = rate;
        self.dec = dec;
        self.pin_pass = pin_pass;
        self.w = 16;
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
        search.run(&self.x, self.pin_pass / 2, &cws);
        var ks: [tile_len]u8 = undefined;
        pair_search.expandScalar(self.rate, &cws, &self.path, &ks);
        self.pack(packed_out);
        var sse: f64 = 0;
        for (cws, 0..) |cw, j| {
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
    const t = std.testing;
    const Case = struct { dec: format.Decode, n: u32 };
    const cases = [_]Case{
        .{ .dec = .{ .codebook = .mcg, .window = .w12 }, .n = 24 },
        .{ .dec = .{ .codebook = .mcg, .window = .w12 }, .n = 36 },
        .{ .dec = .{ .codebook = .mcg, .window = .w15 }, .n = 40 },
        .{ .dec = .{ .codebook = .mcg, .window = .w16 }, .n = 52 },
        .{ .dec = .{ .codebook = .mul1, .window = .w12 }, .n = 44 },
        .{ .dec = .{ .codebook = .mul1, .window = .w15 }, .n = 48 },
        .{ .dec = .{ .codebook = .mul1, .window = .w16 }, .n = 64 },
    };
    var errs: [cases.len]?anyerror = @splat(null);
    const Ctx = struct {
        fn run(ci: usize, c: Case, err_out: *?anyerror) void {
            var prng = std.Random.DefaultPrng.init(7 + ci);
            const rate = format.Rate{ .n = c.n };
            var enc = Encoder.init(t.allocator, rate, c.dec) catch |err| {
                err_out.* = err;
                return;
            };
            defer enc.deinit();
            var tile: [tile_len]f32 = undefined;
            var packed_out: [64]u16 = undefined;
            for (0..3) |_| {
                testTile(&prng, &tile);
                var recon: [tile_len]f32 = undefined;
                const cost = enc.encodeTile(&tile, packed_out[0..c.n], &recon) catch |err| {
                    err_out.* = err;
                    return;
                };
                var decoded: [tile_len]u16 = undefined;
                format.decodeTile(packed_out[0..c.n], rate, c.dec, &decoded);
                var sse: f64 = 0;
                for (tile, recon, decoded) |x, r, d| {
                    if (format.f32ToF16Bits(r) != d) {
                        err_out.* = error.TestUnexpectedResult;
                        return;
                    }
                    const e = @as(f64, x) - @as(f64, format.f16BitsToF32(d));
                    sse += e * e;
                }
                if (!std.math.approxEqRel(f64, sse, cost, 1e-9)) {
                    err_out.* = error.TestUnexpectedResult;
                    return;
                }
            }
        }
    };
    var threads: [cases.len]std.Thread = undefined;
    var spawned: usize = 0;
    for (cases[0 .. cases.len - 1], 0..) |c, ci| {
        threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{ ci, c, &errs[ci] }) catch {
            Ctx.run(ci, c, &errs[ci]);
            continue;
        };
        spawned += 1;
    }
    Ctx.run(cases.len - 1, cases[cases.len - 1], &errs[cases.len - 1]);
    for (threads[0..spawned]) |th| th.join();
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
    var table: [512]f64 = undefined;
    for (&table, 0..) |*v, cw| v.* = format.f16BitsToF32(format.decodeCodeword(@intCast(cw), .mcg));
    var all_tiles: [4][4][tile_len]f32 = undefined;
    for (0..4) |n| {
        for (0..4) |ti| {
            testTile(&prng, &all_tiles[n][ti]);
        }
    }
    const ns = [_]u32{ 24, 40, 44, 56 };
    const Ctx = struct {
        n: u32,
        tiles: [4][tile_len]f32,
        table: *const [512]f64,
        err: ?anyerror = null,
    };
    var ctxs: [4]Ctx = undefined;
    for (0..4) |i| {
        ctxs[i] = .{ .n = ns[i], .tiles = all_tiles[i], .table = &table };
    }
    const run = struct {
        fn f(self: *Ctx) void {
            var w_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (w_gpa.deinit() != .ok and self.err == null) {
                self.err = error.MemoryLeakDetected;
            };
            const wa = w_gpa.allocator();
            const rate = format.Rate{ .n = self.n };
            var ks: [256]u8 = undefined;
            var kmin: u5 = 31;
            for (&ks, 0..) |*k, i| {
                k.* = @intCast(rate.freshBits(i));
                kmin = @min(kmin, @as(u5, @intCast(k.*)));
            }
            var work = Work.init(wa, 9, 256, kmin) catch |e| {
                self.err = e;
                return;
            };
            defer work.deinit(wa);
            var perm: [tile_len]usize = undefined;
            format.tensorCorePerm(&perm);
            const k0: u5 = @intCast(ks[0]);
            for (0..4) |ti| {
                const tile = self.tiles[ti];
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
                    self.err = e;
                    return;
                };
                t.expectEqual(exact, cost) catch |e| {
                    self.err = e;
                    return;
                };
            }
        }
    }.f;
    var threads: [3]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..4) |i| {
        if (i + 1 == 4) {
            run(&ctxs[i]);
            break;
        }
        threads[spawned] = std.Thread.spawn(.{}, run, .{&ctxs[i]}) catch {
            run(&ctxs[i]);
            continue;
        };
        spawned += 1;
    }
    for (threads[0..spawned]) |th| th.join();
    for (0..4) |i| {
        if (ctxs[i].err) |e| return e;
    }
}

const tile_fixture_configs = [_]struct { name: []const u8, dec: format.Decode, n: u32 }{
    .{ .name = "mcg_n24_w12", .dec = .{ .codebook = .mcg, .window = .w12 }, .n = 24 },
    .{ .name = "mcg_n32_w12", .dec = .{ .codebook = .mcg, .window = .w12 }, .n = 32 },
    .{ .name = "mcg_n40_w15", .dec = .{ .codebook = .mcg, .window = .w15 }, .n = 40 },
    .{ .name = "mcg_n40_w16", .dec = .{ .codebook = .mcg, .window = .w16 }, .n = 40 },
    .{ .name = "mcg_n48_w12", .dec = .{ .codebook = .mcg, .window = .w12 }, .n = 48 },
    .{ .name = "mcg_n56_w15", .dec = .{ .codebook = .mcg, .window = .w15 }, .n = 56 },
    .{ .name = "mcg_n64_w16", .dec = .{ .codebook = .mcg, .window = .w16 }, .n = 64 },
    .{ .name = "mcg_n36_w12", .dec = .{ .codebook = .mcg, .window = .w12 }, .n = 36 },
    .{ .name = "mul1_n24_w15", .dec = .{ .codebook = .mul1, .window = .w15 }, .n = 24 },
    .{ .name = "mul1_n32_w12", .dec = .{ .codebook = .mul1, .window = .w12 }, .n = 32 },
    .{ .name = "mul1_n40_w16", .dec = .{ .codebook = .mul1, .window = .w16 }, .n = 40 },
    .{ .name = "mul1_n44_w12", .dec = .{ .codebook = .mul1, .window = .w12 }, .n = 44 },
    .{ .name = "mul1_n64_w15", .dec = .{ .codebook = .mul1, .window = .w15 }, .n = 64 },
};

fn fixtureSlice(comptime T: type, view: st.TensorView) []const T {
    return st.slice(T, view);
}

test "encode: packed codes match the reference search code for code" {
    const t = std.testing;
    var file = try st.parse(t.allocator, st.tiles);
    defer file.deinit(t.allocator);
    const map = file.tensors;

    const Worker = struct {
        fn run(allocator: std.mem.Allocator, tensors_map: @TypeOf(map), ci: usize, err: *?anyerror) void {
            const c = tile_fixture_configs[ci];
            var key: [64]u8 = undefined;
            const xs = fixtureSlice(f32, tensors_map.get(std.fmt.bufPrint(&key, "{s}.x", .{c.name}) catch |e| {
                err.* = e;
                return;
            }).?);
            const want = fixtureSlice(u16, tensors_map.get(std.fmt.bufPrint(&key, "{s}.packed", .{c.name}) catch |e| {
                err.* = e;
                return;
            }).?);
            const costs = fixtureSlice(f64, tensors_map.get(std.fmt.bufPrint(&key, "{s}.cost", .{c.name}) catch |e| {
                err.* = e;
                return;
            }).?);
            const rate = format.Rate{ .n = c.n };
            var enc = Encoder.init(allocator, rate, c.dec) catch |e| {
                err.* = e;
                return;
            };
            defer enc.deinit();
            for (costs, 0..) |want_cost, i| {
                var packed_out: [64]u16 = undefined;
                const cost = enc.encodeTile(xs[i * tile_len ..][0..tile_len], packed_out[0..c.n], null) catch |e| {
                    err.* = e;
                    return;
                };
                std.testing.expectEqualSlices(u16, want[i * c.n ..][0..c.n], packed_out[0..c.n]) catch |e| {
                    err.* = e;
                    return;
                };
                std.testing.expectApproxEqRel(want_cost, cost, 1e-12) catch |e| {
                    err.* = e;
                    return;
                };
            }
        }
    };

    const cases = [_]usize{ 0, 2, 6, 8, 10 };
    var errs: [cases.len]?anyerror = @splat(null);
    var threads: [cases.len - 1]std.Thread = undefined;
    var spawned: usize = 0;
    for (cases[1..], 1..) |ci, k| {
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{ t.allocator, map, ci, &errs[k] }) catch {
            Worker.run(t.allocator, map, ci, &errs[k]);
            continue;
        };
        spawned += 1;
    }
    Worker.run(t.allocator, map, cases[0], &errs[0]);
    for (threads[0..spawned]) |th| th.join();
    for (errs) |maybe_err| if (maybe_err) |e| return e;
}

pub const PinCase = struct { dec: format.Decode, n: u32, pin_pass: u32 };

/// Every search plan the reference's shortened pin pass was dumped for: MCG and the STD1 and SPEC1 tables at K1.5, K2 and K3.
pub const pin_cases = blk: {
    const books = [_]format.Decode{
        .{ .codebook = .mcg, .window = .w15 },
        .{ .codebook = .std1, .window = .w15, .table = codebook_tables.indexOf("std1") },
        .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") },
    };
    var out: [21]PinCase = undefined;
    var i: usize = 0;
    for (books) |dec| for ([_]u32{ 24, 32, 48 }) |n| for ([_]u32{ 32, 64 }) |a| {
        out[i] = .{ .dec = dec, .n = n, .pin_pass = a };
        i += 1;
    };
    out[i] = .{ .dec = books[0], .n = 32, .pin_pass = 16 };
    out[i + 1] = .{ .dec = .{ .codebook = .mcg, .window = .w12 }, .n = 32, .pin_pass = 64 };
    out[i + 2] = .{ .dec = .{ .codebook = .mcg, .window = .w16 }, .n = 40, .pin_pass = 64 };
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

    const Worker = struct {
        fn run(allocator: std.mem.Allocator, pin_fx: *PinFixture, ci: usize, err: *?anyerror) void {
            const c = pin_cases[ci];
            const n_tiles = pin_fx.tiles.len / tile_len;
            var enc = Encoder.initPinned(allocator, .{ .n = c.n }, c.dec, c.pin_pass) catch |e| {
                err.* = e;
                return;
            };
            defer enc.deinit();
            var full = Encoder.init(allocator, .{ .n = c.n }, c.dec) catch |e| {
                err.* = e;
                return;
            };
            defer full.deinit();
            var differs: usize = 0;
            for (0..n_tiles) |ti| {
                var want: [64]u16 = undefined;
                var got: [64]u16 = undefined;
                var exact: [64]u16 = undefined;
                pin_fx.packedTile(c, ti, want[0..c.n]);
                _ = enc.encodeTile(pin_fx.tiles[ti * tile_len ..][0..tile_len], got[0..c.n], null) catch |e| {
                    err.* = e;
                    return;
                };
                std.testing.expectEqualSlices(u16, want[0..c.n], got[0..c.n]) catch |e| {
                    err.* = e;
                    return;
                };
                if (differs == 0) {
                    _ = full.encodeTile(pin_fx.tiles[ti * tile_len ..][0..tile_len], exact[0..c.n], null) catch |e| {
                        err.* = e;
                        return;
                    };
                    if (!std.mem.eql(u16, got[0..c.n], exact[0..c.n])) differs += 1;
                }
            }
            // A shortened pass that never moved a code would also pass the parity above.
            std.testing.expect(differs > 0) catch |e| {
                err.* = e;
                return;
            };
        }
    };

    const cases = [_]usize{ 0, 9, 17, 18, 20 };
    var errs: [cases.len]?anyerror = @splat(null);
    var threads: [cases.len - 1]std.Thread = undefined;
    var spawned: usize = 0;
    for (cases[1..], 1..) |ci, k| {
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{ t.allocator, &fx, ci, &errs[k] }) catch {
            Worker.run(t.allocator, &fx, ci, &errs[k]);
            continue;
        };
        spawned += 1;
    }
    Worker.run(t.allocator, &fx, cases[0], &errs[0]);
    for (threads[0..spawned]) |th| th.join();
    for (errs) |maybe_err| if (maybe_err) |e| return e;
}

test "encode: a pin pass that is not a multiple of 16 in 16..128 is refused by name" {
    const t = std.testing;
    for ([_]u32{ 0, 8, 24, 129, 144, 256 }) |a| {
        try t.expectError(error.PinPassUnsupported, Encoder.initPinned(t.allocator, .{ .n = 32 }, .mcg, a));
    }
    for ([_]u32{ 16, 32, 64, 112, 128 }) |a| {
        var enc = try Encoder.initPinned(t.allocator, .{ .n = 32 }, .mcg, a);
        enc.deinit();
    }
}

test "encode: a rate or window the trellis cannot carry is refused" {
    const t = std.testing;
    try t.expectError(error.RateUnsupported, Encoder.init(t.allocator, .{ .n = 41 }, .mcg));
    try t.expectError(error.RateUnsupported, Encoder.init(t.allocator, .{ .n = 8 }, .mcg));
    try t.expectError(error.WindowUnsupported, Encoder.init(t.allocator, .{ .n = 128 }, .{ .codebook = .mcg, .window = .w8 }));
}

test "encode: a short packed slice or a window outside 12..16 is refused" {
    const t = std.testing;
    try t.expectError(error.WindowUnsupported, Encoder.init(t.allocator, .{ .n = 32 }, .{ .codebook = .mcg, .window = .w11 }));
    try t.expectError(error.RateUnsupported, Encoder.init(t.allocator, .{ .n = 15 }, .mcg));
    var enc = try Encoder.init(t.allocator, .{ .n = 24 }, .mcg);
    defer enc.deinit();
    var tile: [tile_len]f32 = undefined;
    @memset(&tile, 0);
    var codes: [16]u16 = undefined;
    try t.expectError(error.ShapeMismatch, enc.encodeTile(&tile, &codes, null));
}

test "encode: PAIR1 is searchable at window 16 and every even rate from K1.5 to K4, and its encoder refuses the rest" {
    const t = std.testing;
    const pair1: format.Decode = .{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };
    var n: u32 = format.Rate.min_n;
    while (n <= format.Rate.max_n) : (n += 1) try t.expectEqual(n % 2 == 0 and n >= 24 and n <= 64, searchable(pair1, .{ .n = n }));
    try t.expect(!searchable(.{ .codebook = .pair1, .window = .w15 }, .{ .n = 32 }));
    try t.expectError(error.WindowUnsupported, Encoder.init(t.allocator, .{ .n = 32 }, .{ .codebook = .pair1, .window = .w15 }));
    try t.expectError(error.RateUnsupported, Encoder.init(t.allocator, .{ .n = 66 }, pair1));
    try t.expectError(error.PinPassUnsupported, Encoder.initPinned(t.allocator, .{ .n = 32 }, pair1, 8));
}

test "encode: the PAIR1 encoder writes the host pair search's codewords, which decode to the values it returns" {
    const t = std.testing;
    const pair1: format.Decode = .{ .codebook = .pair1, .window = .w16, .table = codebook_tables.indexOf("pair1-w16-v1") };
    var prng = std.Random.DefaultPrng.init(23);
    for ([_]u32{ 24, 28, 36, 64 }) |n| for ([_]u32{ full_pin_pass, default_pin_pass }) |pin| {
        const rate = format.Rate{ .n = n };
        var enc = try Encoder.initPinned(t.allocator, rate, pair1, pin);
        defer enc.deinit();
        var search = try pair_search.Search.init(t.allocator, rate);
        defer search.deinit(t.allocator);
        var tile: [tile_len]f32 = undefined;
        testTile(&prng, &tile);
        const words = try t.allocator.alloc(u16, n);
        defer t.allocator.free(words);
        var recon: [tile_len]f32 = undefined;
        _ = try enc.encodeTile(&tile, words, &recon);
        var x: [tile_len]f32 = undefined;
        for (&x, enc.perm) |*v, p| v.* = tile[p];
        var cws: [pair_search.pairs]u16 = undefined;
        search.run(&x, pin / 2, &cws);
        var states: [tile_len]u16 = undefined;
        var ks: [tile_len]u8 = undefined;
        pair_search.expandScalar(rate, &cws, &states, &ks);
        try t.expectEqualSlices(u16, &states, &enc.path);
        var got: [tile_len]u16 = undefined;
        format.decodeTile(words, rate, pair1, &got);
        for (got, recon) |g, r| try t.expectEqual(g, format.f32ToF16Bits(r));
    };
}

test "encode: SPEC1 on spec1-w15 is searchable at every rate from K1 to K8, STD1 on std1 at K1.5 to K4" {
    const t = std.testing;
    const spec1: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    const std1: format.Decode = .{ .codebook = .std1, .window = .w15, .table = codebook_tables.indexOf("std1") };
    var n: u32 = format.Rate.min_n;
    while (n <= format.Rate.max_n) : (n += 2) {
        try t.expect(searchable(spec1, .{ .n = n }));
        try t.expectEqual(n >= 24 and n <= 64, searchable(std1, .{ .n = n }));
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
