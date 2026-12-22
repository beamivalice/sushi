//! Shared trellis tile-packing and vectorized argmin primitives used by both
//! `pair_search.zig` and `encode.zig` (leaf module; breaks the `encode ↔ pair_search` cycle).
const std = @import("std");
const format = @import("sushi_trellis").format;

pub const tile_len = format.TILE_VALUES;

const DpVec = @Vector(8, f32);
const DpHalf = @Vector(8, f16);
const DpU32 = @Vector(8, u32);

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
