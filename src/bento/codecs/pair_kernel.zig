//! PAIR1's Metal pair search: sashimi's v2 kernel (`sashimi/tinyquant/pair_search.py`, `_source_v2`), written per
//! rate. A threadgroup searches `tiles` tiles at once; each step keeps one or two rows of half costs in
//! threadgroup memory or reads directly from the traceback rows in device scratch, so the traceback re-scores the traced state's
//! candidates (lowest candidate at the strict minimum) instead of storing back-pointers. Its codewords are
//! `pair_search.Search.run`'s, byte for byte.
const std = @import("std");
const format = @import("sushi_trellis").format;
const pair_search = @import("pair_search.zig");
const expectError = @import("../core/test_expect.zig").expectError;

pub const Plan = struct {
    fn effectiveForN(self: Plan, n: u32) Plan {
        var plan = self;
        plan.window = self.window.effectiveForRate(.{ .n = n });
        return plan;
    }

    window: format.Window = .w16,
    /// Tiles per threadgroup.
    tiles: u32,
    threads: u32,
    /// Candidate rows read from the half2 decode table; the rest hash their codeword.
    table_rows: u32,
};

/// Per-thread state limits a plan, so the wide-state low rates run one tile on many threads and hash, the high rates
/// several tiles on few threads and read the table. Re-timed across all PAIR1 slots against the MLX launcher
/// (`sushi-ubench run enc.pair1`).
pub fn planFor(n: u32) Plan {
    return switch (n) {
        0...30 => .{ .tiles = 1, .threads = 1024, .table_rows = 0 },
        32...38 => .{ .tiles = 2, .threads = 256, .table_rows = 256 },
        40...46 => .{ .tiles = 4, .threads = 256, .table_rows = 256 },
        48...64 => .{ .tiles = 4, .threads = 128, .table_rows = 0 },
        else => .{ .tiles = 2, .threads = 128, .table_rows = 256 },
    };
}

const tg_bytes = 32768;

const wide_table_rows = 1 << 10;

/// Each step shares half2 loads across the tiles that fit in one threadgroup.
pub fn denseWidePlan(n: u32) Plan {
    return .{
        .window = .w18,
        .tiles = if (n < 56) 4 else 8,
        .threads = if (n < 48) 1024 else if (n < 64) 512 else 256,
        .table_rows = wide_table_rows,
    };
}

pub const Shape = struct {
    ks: [8]u8,
    /// Cost slots per tile row: the most states any step has.
    sm: u32,
    /// Row stride between tiles. A full set of rows lives directly in traceback scratch.
    cost_rows: u32,

    /// The pins live in device scratch when the threadgroup is full of costs.
    pins_device: bool,

    fn inScratch(self: Shape) bool {
        return self.cost_rows == pair_search.pairs;
    }

    fn costSpace(self: Shape) []const u8 {
        return if (self.inScratch()) "device" else "threadgroup";
    }
};

pub fn shapeOf(n: u32, policy: Plan) Shape {
    const plan = policy.effectiveForN(n);
    const ks = pair_search.ksteps(.{ .n = n });
    const sm = @as(u32, 1) << @intCast(plan.window.bits() - std.mem.min(u8, &ks));
    // At low rates four tiles exceed 32 KiB even with a single row. Reuse the traceback allocation.
    const wide = plan.window == .w18 and plan.table_rows == wide_table_rows;
    if (wide and n < 48 and plan.tiles == 4) return .{ .ks = ks, .sm = sm, .cost_rows = pair_search.pairs, .pins_device = false };
    const in_place = wide and @as(u64, plan.tiles) * sm * @sizeOf(f16) == tg_bytes;
    const cost_rows: u32 = if (in_place or sm * @sizeOf(f16) == tg_bytes) 1 else 2;
    const tg_need = @as(u64, plan.tiles) * (cost_rows * sm * @sizeOf(f16) + @sizeOf(u32));
    return .{ .ks = ks, .sm = sm, .cost_rows = cost_rows, .pins_device = tg_need > tg_bytes };
}

/// Whether `plan` is admissible for PAIR1 rate `n`: valid rate, non-zero tiles, power-of-two threadgroup in
/// `[32 * tiles, min(1024, 2^(window - max(ks)))]`, cost rows fit in 32 KiB threadgroup memory.
pub fn isValidPlan(n: u32, policy: Plan) bool {
    return isValidDensePlan(n, policy, .{ .codebook = .pair1, .window = policy.window });
}

pub fn isValidDensePlan(n: u32, policy: Plan, dec: format.Decode) bool {
    const plan = policy.effectiveForN(n);
    if (dec.pairForRate(.{ .n = n }) == null or dec.window.effectiveForRate(.{ .n = n }) != plan.window) return false;
    switch (plan.window) {
        .w16 => if (plan.table_rows > 256) return false,
        .w18 => if (plan.table_rows != 0 and !(plan.table_rows == wide_table_rows and dec.needsDensePair(.{ .n = n }))) return false,
        else => return false,
    }
    if (plan.tiles == 0 or plan.threads < 32 or plan.threads > 1024) return false;
    if (!std.math.isPowerOfTwo(plan.threads)) return false;
    if (@as(u64, plan.tiles) * 32 > plan.threads) return false;
    const shape = shapeOf(n, plan);
    const row_bytes = @as(u64, plan.tiles) * shape.sm * @sizeOf(f16);
    if (!shape.inScratch() and row_bytes * shape.cost_rows > tg_bytes) return false;
    const max_threads = @as(u32, 1) << @intCast(plan.window.bits() - std.mem.max(u8, &shape.ks));
    return plan.threads <= max_threads;
}

/// Parses `<tiles>,<threads>,<table_rows>` (e.g. `1,1024,0` or `2,256,256`).
pub fn parsePlan(spec: []const u8) ?Plan {
    var it = std.mem.splitScalar(u8, spec, ',');
    const tiles_s = it.next() orelse return null;
    const threads_s = it.next() orelse return null;
    const rows_s = it.next() orelse return null;
    if (it.next() != null) return null;
    const tiles = std.fmt.parseUnsigned(u32, tiles_s, 10) catch return null;
    const threads = std.fmt.parseUnsigned(u32, threads_s, 10) catch return null;
    const table_rows = std.fmt.parseUnsigned(u32, rows_s, 10) catch return null;
    return .{ .tiles = tiles, .threads = threads, .table_rows = table_rows };
}

/// The (fresh bits of this step, of the next) variants of a rate, in sashimi's order, and each phase's variant.
fn variants(ks: [8]u8, out: *[8][2]u8) struct { count: usize, of: [8]u8 } {
    var count: usize = 0;
    for (0..8) |i| {
        const v = [2]u8{ ks[i], ks[(i + 1) & 7] };
        var seen = false;
        for (out[0..count]) |o| seen = seen or std.mem.eql(u8, &o, &v);
        if (!seen) {
            out[count] = v;
            count += 1;
        }
    }
    std.mem.sortUnstable([2]u8, out[0..count], {}, struct {
        fn lt(_: void, a: [2]u8, b: [2]u8) bool {
            return a[0] < b[0] or (a[0] == b[0] and a[1] < b[1]);
        }
    }.lt);
    var of: [8]u8 = undefined;
    for (0..8) |i| {
        for (out[0..count], 0..) |o, vi| if (o[0] == ks[i] and o[1] == ks[(i + 1) & 7]) {
            of[i] = @intCast(vi);
        };
    }
    return .{ .count = count, .of = of };
}

pub fn header(allocator: std.mem.Allocator, n: u32) ![:0]u8 {
    return headerWindow(allocator, n, .w16);
}

pub fn headerWindow(allocator: std.mem.Allocator, n: u32, window: format.Window) ![:0]u8 {
    return headerDecode(allocator, n, .{ .codebook = .pair1, .window = window });
}

pub fn headerDecode(allocator: std.mem.Allocator, n: u32, dec: format.Decode) ![:0]u8 {
    if (dec.pairForRate(.{ .n = n }) == null) return error.RateUnsupported;
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const ks = pair_search.ksteps(.{ .n = n });
    var vs: [8][2]u8 = undefined;
    const v = variants(ks, &vs);
    if (dec.needsDensePair(.{ .n = n })) {
        try out.print(allocator,
            \\static inline float2 pair_target(float2 t) {{
            \\    const float2 limit = float2({d});
            \\    return select(clamp(t, -limit, limit), float2(0.0f), isnan(t));
            \\}}
            \\
        , .{pair_search.dense_target_limit});
    } else {
        try out.appendSlice(allocator, "__attribute__((unused)) static inline float2 pair_target(float2 t) { return t; }\n");
    }
    // Hash-only paths (sphere, warp beam, and table_rows < nb) must see exactly
    // the same half2 as the dense candidate table, matching nax_pack_i8_4's signed low byte.
    if (pair_search.i8_aware == .off) {
        try out.appendSlice(allocator, "__attribute__((unused)) static inline float2 pair_score(half2 h) { return float2(h) * 4096.0f; }\n");
    } else {
        const sc = pair_search.Objective.initDecode(.{ .n = n }, dec, pair_search.i8_aware).scale;
        try out.print(allocator,
            \\__attribute__((unused)) static inline float2 pair_score(half2 h) {{
            \\    const half2 b = fma(h, half2(as_type<half>(ushort({d}))), half2(0.375h));
            \\    const char4 c = as_type<char4>(b);
            \\    const float2 q = float2(char2(c.x, c.z)) * as_type<float>({d}u);
            \\    return float2(half2({s}));
            \\}}
            \\
        , .{ sc.inv_sw_h_bits, @as(u32, @bitCast(sc.sw_f32)), if (pair_search.i8_aware == .pure) "q" else "(float2(h) * 4096.0f + q) * 0.5f" });
    }
    try out.appendSlice(allocator,
        \\__attribute__((unused)) static inline float2 pair_dec_pm(uint p, uint rot, uint m0, uint m1) {
        \\    const half4 h = as_type<half4>(uint2(p & m0, rotate(p, rot) & m1));
        \\    return pair_score(h.xz + h.yw);
        \\}
        \\
    );
    try out.print(allocator, "constant uchar KST[8] = {{{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}}};\n", .{ ks[0], ks[1], ks[2], ks[3], ks[4], ks[5], ks[6], ks[7] });
    try out.print(allocator, "constant uchar VAR[8] = {{{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}}};\n", .{ v.of[0], v.of[1], v.of[2], v.of[3], v.of[4], v.of[5], v.of[6], v.of[7] });
    return out.toOwnedSliceSentinel(allocator, 0);
}

const Ctx = struct {
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    plan: Plan,
    shape: Shape,
    p: format.Pair,
    pin_pass: u32,
    fp16: bool = false,
    row_stride: u32 = pair_search.pairs,
    use_base_ptrs: bool = false,

    fn w(self: Ctx, comptime fmt: []const u8, args: anytype) !void {
        try self.out.print(self.a, fmt, args);
    }

    fn dec(self: Ctx, cw: []const u8) !void {
        if (pair_search.i8_aware != .off and self.plan.table_rows != 0) {
            return self.w("float2(as_type<half2>(dq_tab[{s}]))", .{cw});
        }
        try self.w("pair_dec_pm(({s}) * 0x{x}u, {d}u, 0x{x}u, 0x{x}u)", .{ cw, self.p.mult, self.p.rot, self.p.mask0, self.p.mask1 });
    }

    fn costStride(self: Ctx) u32 {
        return if (self.shape.inScratch()) self.row_stride else self.shape.cost_rows;
    }

    fn pinAt(self: Ctx, j: []const u8) !void {
        if (self.shape.pins_device) try self.w("((device uint*)temp_costs)[grp * {d}u + {s}]", .{ self.plan.tiles, j }) else try self.w("sh_pin[{s}]", .{j});
    }

    fn emitRowStorePtr(self: Ctx, j: usize, comptime vec_type: []const u8) !void {
        if (self.use_base_ptrs) {
            if (j == 0) {
                try self.w("((device {s}*)row_base)", .{vec_type});
            } else {
                try self.w("((device {s}*)(row_base + {d}ul))", .{ vec_type, @as(u64, j) * @as(u64, self.row_stride) * @as(u64, self.shape.sm) });
            }
        } else {
            try self.w("((device {s}*)row{d})", .{ vec_type, j });
        }
    }

    fn firstBody(self: Ctx, kc: u32, kn: u32) !void {
        return self.firstBodyEx(kc, kn, !self.shape.inScratch(), true);
    }

    fn firstBodyEx(self: Ctx, kc: u32, kn: u32, write_row: bool, allow_pin: bool) !void {
        const s_bits = self.plan.window.bits() - kn;
        const nb = @as(u32, 1) << @intCast(kn);
        const gsz = (@as(u32, 1) << @intCast(s_bits)) / self.plan.threads;
        for (0..self.plan.tiles) |j| {
            try self.w(
                \\
                \\            for (uint g = 0u; g < {d}u; g++) {{
                \\                const uint e = tid * {d}u + g;
                \\                float best = INF;
                \\                {s}
                \\                for (uint a = 0u; a < {d}u; a++) {{
                \\                    const uint cw = (a << {d}u) | e;
                \\                    float err;
            , .{ gsz, gsz, if (nb <= 16) "#pragma clang loop unroll(full)" else "", nb, s_bits });
            if (allow_pin) {
                try self.w(
                    \\
                    \\                    if (pinned && (cw >> {d}u) != pin{d}) err = INF;
                    \\                    else {{
                    \\                        const float2 v =
                , .{ kc, j });
                try self.dec("cw");
                try self.w(
                    \\;
                    \\                        const float2 d = v - t_{d};
                    \\                        err = fma(d.y, d.y, d.x * d.x);
                    \\                        if (err > INF) err = INF;
                    \\                    }}
                , .{j});
            } else {
                try self.w(
                    \\
                    \\                    const float2 v =
                , .{});
                try self.dec("cw");
                try self.w(
                    \\;
                    \\                    const float2 d = v - t_{d};
                    \\                    err = fma(d.y, d.y, d.x * d.x);
                    \\                    if (err > INF) err = INF;
                , .{j});
            }
            try self.w(
                \\
                \\                    if (err < best) best = err;
                \\                }}
                \\                costs[{d}u + e + pi * {d}u] = half(best);
            , .{ j * self.costStride() * self.shape.sm, if (self.shape.inScratch()) self.shape.sm else @as(u32, 0) });
            if (write_row) {
                if (self.use_base_ptrs) {
                    try self.w(
                        \\
                        \\                if (keep) row_base[{d}ul + ulong(pi) * {d}u + e] = half(best);
                    , .{ @as(u64, j) * @as(u64, self.row_stride) * @as(u64, self.shape.sm), self.shape.sm });
                } else {
                    try self.w(
                        \\
                        \\                if (keep) row{d}[ulong(pi) * {d}u + e] = half(best);
                    , .{ j, self.shape.sm });
                }
            }
            try self.w("\n            }}", .{});
        }
    }

    fn stepBody(self: Ctx, kc: u32, kn: u32) !void {
        return self.stepBodyEx(kc, kn, !self.shape.inScratch(), true);
    }

    fn stepBodyEx(self: Ctx, kc: u32, kn: u32, write_row: bool, allow_full_unroll: bool) !void {
        const s_bits = self.plan.window.bits() - kn;
        const nb = @as(u32, 1) << @intCast(kn);
        const gsz = (@as(u32, 1) << @intCast(s_bits)) / self.plan.threads;
        const gi = @min(gsz, @as(u32, 1) << @intCast(kc));
        const rows = @min(self.plan.table_rows, nb);
        const m = self.plan.tiles;
        const sm = self.shape.sm;
        const pa_step: u32 = (@as(u32, 1) << @intCast(s_bits)) *% self.p.mult;
        if (self.fp16) {
            try self.w("\n            const uint ebase = tid * {d}u;\n            half best[{d}];\n            for (uint g = 0u; g < {d}u; g++) best[g] = half(INF);\n", .{ gsz, m * gsz, m * gsz });
        } else {
            try self.w("\n            const uint ebase = tid * {d}u;\n            float best[{d}];\n            for (uint g = 0u; g < {d}u; g++) best[g] = INF;\n", .{ gsz, m * gsz, m * gsz });
        }
        for ([_]bool{ true, false }) |table| {
            if (table and rows == 0) continue;
            if (!table and rows == nb) continue;
            if (table) {
                try self.w("            for (uint a = 0u; a < {d}u; a++) {{\n", .{rows});
            } else {
                const unroll_pragma: []const u8 = if (nb - rows <= 16)
                    (if (allow_full_unroll and write_row) "#pragma clang loop unroll(full)" else "#pragma clang loop unroll_count(2)")
                else
                    "";
                try self.w("            uint p_base = 0x{x}u + ebase * 0x{x}u;\n            {s}\n            for (uint a = {d}u; a < {d}u; a++) {{\n                uint p = p_base;\n", .{ rows *% pa_step, self.p.mult, unroll_pragma, rows, nb });
            }
            var gb: u32 = 0;
            while (gb * gi < gsz) : (gb += 1) {
                try self.w("                ", .{});
                if (self.fp16) {
                    for (0..m) |j| try self.w("const half prev{d}_{d} = costs[({d}u + prev_buf) * {d}u + (((a << {d}u) | (ebase + {d}u)) >> {d}u)]; ", .{ j, gb, j * self.costStride(), sm, s_bits, gb * gi, kc });
                } else {
                    for (0..m) |j| try self.w("const float prev{d}_{d} = float(costs[({d}u + prev_buf) * {d}u + (((a << {d}u) | (ebase + {d}u)) >> {d}u)]); ", .{ j, gb, j * self.costStride(), sm, s_bits, gb * gi, kc });
                }
                try self.w("\n", .{});
                if (table) {
                    const lane_names = [_][]const u8{ "x", "y", "z", "w" };
                    const vw: u32 = if (gi % 4 == 0 and self.plan.threads >= 256) 4 else if (gi % 2 == 0) 2 else 1;
                    var g: u32 = gb * gi;
                    while (g < (gb + 1) * gi) : (g += vw) {
                        if (vw == 4) {
                            try self.w("                {{ const uint4 qw = ((const device uint4*)dq_tab)[((a << {d}u) | (ebase + {d}u)) >> 2u];\n", .{ s_bits, g });
                            for (0..4) |k| {
                                if (self.fp16) {
                                    try self.w("                  {{ const half2 v = as_type<half2>(qw.{s});", .{lane_names[k]});
                                    for (0..m) |j| {
                                        const bi = j * gsz + g + k;
                                        try self.w(" {{ const half2 d = v - th_{d}; best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                    }
                                } else {
                                    try self.w("                  {{ const float2 v = float2(as_type<half2>(qw.{s}));", .{lane_names[k]});
                                    for (0..m) |j| {
                                        const bi = j * gsz + g + k;
                                        try self.w(" {{ const float2 d = v - t_{d}; best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                    }
                                }
                                try self.w(" }}\n", .{});
                            }
                            try self.w("                }}\n", .{});
                        } else if (vw == 2) {
                            try self.w("                {{ const uint2 qw = ((const device uint2*)dq_tab)[((a << {d}u) | (ebase + {d}u)) >> 1u];\n", .{ s_bits, g });
                            for (0..2) |k| {
                                if (self.fp16) {
                                    try self.w("                  {{ const half2 v = as_type<half2>(qw.{s});", .{lane_names[k]});
                                    for (0..m) |j| {
                                        const bi = j * gsz + g + k;
                                        try self.w(" {{ const half2 d = v - th_{d}; best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                    }
                                } else {
                                    try self.w("                  {{ const float2 v = float2(as_type<half2>(qw.{s}));", .{lane_names[k]});
                                    for (0..m) |j| {
                                        const bi = j * gsz + g + k;
                                        try self.w(" {{ const float2 d = v - t_{d}; best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                    }
                                }
                                try self.w(" }}\n", .{});
                            }
                            try self.w("                }}\n", .{});
                        } else {
                            if (self.fp16) {
                                try self.w("                {{ const half2 v = as_type<half2>(dq_tab[(a << {d}u) | (ebase + {d}u)]);", .{ s_bits, g });
                                for (0..m) |j| {
                                    const bi = j * gsz + g;
                                    try self.w(" {{ const half2 d = v - th_{d}; best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                }
                            } else {
                                try self.w("                {{ const float2 v = float2(as_type<half2>(dq_tab[(a << {d}u) | (ebase + {d}u)]));", .{ s_bits, g });
                                for (0..m) |j| {
                                    const bi = j * gsz + g;
                                    try self.w(" {{ const float2 d = v - t_{d}; best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                }
                            }
                            try self.w(" }}\n", .{});
                        }
                    }
                } else {
                    for (gb * gi..(gb + 1) * gi) |g| {
                        if (self.fp16) {
                            if (pair_search.i8_aware == .off) {
                                try self.w("                {{ const half4 h = as_type<half4>(uint2(p & 0x{x}u, rotate(p, {d}u) & 0x{x}u)); const half2 sf = h.xz + h.yw;", .{ self.p.mask0, self.p.rot, self.p.mask1 });
                                for (0..m) |j| {
                                    const bi = j * gsz + g;
                                    try self.w(" {{ const half2 d = fma(sf, half2(4096.0h), -th_{d}); best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                }
                            } else {
                                try self.w("                {{ const half4 h = as_type<half4>(uint2(p & 0x{x}u, rotate(p, {d}u) & 0x{x}u)); const half2 v = half2(pair_score(h.xz + h.yw));", .{ self.p.mask0, self.p.rot, self.p.mask1 });
                                for (0..m) |j| {
                                    const bi = j * gsz + g;
                                    try self.w(" {{ const half2 d = v - th_{d}; best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                }
                            }
                        } else {
                            if (pair_search.i8_aware == .off) {
                                try self.w("                {{ const half4 h = as_type<half4>(uint2(p & 0x{x}u, rotate(p, {d}u) & 0x{x}u)); const float2 sf = float2(h.xz + h.yw);", .{ self.p.mask0, self.p.rot, self.p.mask1 });
                                for (0..m) |j| {
                                    const bi = j * gsz + g;
                                    try self.w(" {{ const float2 d = fma(sf, float2(4096.0f), -t_{d}); best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                }
                            } else {
                                try self.w("                {{ const half4 h = as_type<half4>(uint2(p & 0x{x}u, rotate(p, {d}u) & 0x{x}u)); const float2 v = pair_score(h.xz + h.yw);", .{ self.p.mask0, self.p.rot, self.p.mask1 });
                                for (0..m) |j| {
                                    const bi = j * gsz + g;
                                    try self.w(" {{ const float2 d = v - t_{d}; best[{d}] = fmin(best[{d}], fma(d.y, d.y, fma(d.x, d.x, prev{d}_{d}))); }}", .{ j, bi, bi, j, gb });
                                }
                            }
                        }
                        if (g + 1 < gsz) {
                            try self.w(" }} p += 0x{x}u;\n", .{self.p.mult});
                        } else {
                            try self.w(" }}\n", .{});
                        }
                    }
                }
            }
            if (!table) try self.w("                p_base += 0x{x}u;\n", .{pa_step});
            try self.w("            }}\n", .{});
        }
        if (self.shape.cost_rows == 1) try self.w("            threadgroup_barrier(mem_flags::mem_threadgroup);\n", .{});
        const sw: u32 = if (gsz % 4 == 0) 4 else if (gsz % 2 == 0) 2 else 1;
        for (0..m) |j| {
            try self.w("            ", .{});
            if (sw == 4) {
                var v: u32 = 0;
                while (v < gsz / 4) : (v += 1) {
                    const b = j * gsz + v * 4;
                    try self.w("(({s} half4*)costs)[({d}u + curr) * {d}u + (ebase >> 2u) + {d}u] = half4(best[{d}], best[{d}], best[{d}], best[{d}]); ", .{ self.shape.costSpace(), j * self.costStride(), sm / 4, v, b, b + 1, b + 2, b + 3 });
                }
                if (write_row) {
                    try self.w("\n            if (keep) {{ ", .{});
                    v = 0;
                    while (v < gsz / 4) : (v += 1) {
                        const b = j * gsz + v * 4;
                        try self.emitRowStorePtr(j, "half4");
                        try self.w("[ulong(pi) * {d}u + (ebase >> 2u) + {d}u] = half4(best[{d}], best[{d}], best[{d}], best[{d}]); ", .{ sm / 4, v, b, b + 1, b + 2, b + 3 });
                    }
                    try self.w("}}\n", .{});
                } else {
                    try self.w("\n", .{});
                }
            } else if (sw == 2) {
                var v: u32 = 0;
                while (v < gsz / 2) : (v += 1) {
                    const b = j * gsz + v * 2;
                    try self.w("(({s} half2*)costs)[({d}u + curr) * {d}u + (ebase >> 1u) + {d}u] = half2(best[{d}], best[{d}]); ", .{ self.shape.costSpace(), j * self.costStride(), sm / 2, v, b, b + 1 });
                }
                if (write_row) {
                    try self.w("\n            if (keep) {{ ", .{});
                    v = 0;
                    while (v < gsz / 2) : (v += 1) {
                        const b = j * gsz + v * 2;
                        try self.emitRowStorePtr(j, "half2");
                        try self.w("[ulong(pi) * {d}u + (ebase >> 1u) + {d}u] = half2(best[{d}], best[{d}]); ", .{ sm / 2, v, b, b + 1 });
                    }
                    try self.w("}}\n", .{});
                } else {
                    try self.w("\n", .{});
                }
            } else {
                for (0..gsz) |g| try self.w("costs[({d}u + curr) * {d}u + ebase + {d}u] = half(best[{d}]); ", .{ j * self.costStride(), sm, g, j * gsz + g });
                if (write_row) {
                    try self.w("\n            if (keep) {{ ", .{});
                    for (0..gsz) |g| {
                        if (self.use_base_ptrs) {
                            try self.w("row_base[{d}ul + ulong(pi) * {d}u + ebase + {d}u] = half(best[{d}]); ", .{ @as(u64, j) * @as(u64, self.row_stride) * @as(u64, sm), sm, g, j * gsz + g });
                        } else {
                            try self.w("row{d}[ulong(pi) * {d}u + ebase + {d}u] = half(best[{d}]); ", .{ j, sm, g, j * gsz + g });
                        }
                    }
                    try self.w("}}\n", .{});
                } else {
                    try self.w("\n", .{});
                }
            }
        }
    }
};

/// The kernel body for rate `n` and pin `pin_pass` pairs: inputs `tiles` [rows, 256] f32 (trellis order) and `dq_tab`
/// (one packed half2 per codeword); outputs `q_tiles` [rows, 256] f32, `indices` [rows, 128] pair
/// codewords, `temp_edges` (each tile's per-step half costs) and `temp_costs` (the pins, when in device memory).
pub fn source(allocator: std.mem.Allocator, n: u32, plan: Plan, pin_pass: u32) ![:0]u8 {
    return sourceEx(allocator, n, plan, pin_pass, false);
}

pub fn sourceEx(allocator: std.mem.Allocator, n: u32, policy: Plan, pin_pass: u32, fp16: bool) ![:0]u8 {
    return sourceDecode(allocator, n, policy, pin_pass, fp16, .{ .codebook = .pair1, .window = policy.window });
}

pub fn sourceDecode(allocator: std.mem.Allocator, n: u32, policy: Plan, pin_pass: u32, fp16: bool, dec: format.Decode) ![:0]u8 {
    const plan = policy.effectiveForN(n);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const p = dec.pairForRate(.{ .n = n }) orelse return error.RateUnsupported;
    if (!isValidDensePlan(n, plan, dec) or (fp16 and plan.window != .w16)) return error.RateUnsupported;
    const shape = shapeOf(n, plan);
    const c = Ctx{ .out = &out, .a = allocator, .plan = plan, .shape = shape, .p = p, .pin_pass = pin_pass, .fp16 = fp16 };
    const m = plan.tiles;
    const sm = shape.sm;
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);

    try c.w("    const uint grp = threadgroup_position_in_grid.x;\n    const uint tid = thread_position_in_threadgroup.x;\n", .{});
    for (0..m) |j| try c.w(
        \\    const device float* in{d} = tiles + (grp * {d}u + {d}u) * 256u;
        \\    device half* row{d} = (device half*)temp_edges + ulong(grp * {d}u + {d}u) * 128u * {d}u;
        \\    uint pin{d} = 0u;
        \\
    , .{ j, m, j, j, m, j, sm, j });
    if (shape.inScratch()) {
        try c.w("    device half* costs = row0;\n    threadgroup uint sh_cw[{d}u];\n", .{m * pair_search.pairs});
    } else try c.w(
        \\    threadgroup ulong costs_qwords[{d}u];
        \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
        \\    threadgroup uint* sh_cw = (threadgroup uint*)costs_qwords;
        \\
    , .{m * sm * shape.cost_rows / 4});
    if (!shape.pins_device) try c.w("    threadgroup uint sh_pin[{d}];\n", .{m});
    try c.w("    bool pinned = false;\n    const float INF = 65504.0f;\n", .{});
    var nsteps_buf: [48]u8 = undefined;
    const fence = if (shape.inScratch()) "mem_flags::mem_device" else "mem_flags::mem_threadgroup";
    const nsteps = if (pin_pass == pair_search.full_pin_pass) "128u" else std.fmt.bufPrint(&nsteps_buf, "(pass == 0u ? {d}u : 128u)", .{2 * pin_pass}) catch unreachable;
    try c.w(
        \\    for (uint pass = 0u; pass < 2u; pass++) {{
        \\        const bool last = pass == 1u;
        \\        const uint roll = pass == 0u ? {d}u : 0u;
        \\        const uint nsteps = {s};
        \\        uint curr = {s};
        \\        {{
        \\            const uint pi = roll;
        \\            const bool keep = last || pi < {d}u || pi == 127u;
        \\
    , .{ pair_search.pairs - pin_pass, nsteps, if (shape.inScratch()) "roll" else "0u", pin_pass });
    const targets = struct {
        fn emit(cc: Ctx) !void {
            try cc.w("            ", .{});
            for (0..cc.plan.tiles) |j| {
                try cc.w("const float2 t_{d} = pair_target(((const device float2*)in{d})[pi]); ", .{ j, j });
                if (cc.fp16) try cc.w("const half2 th_{d} = half2(clamp(t_{d}, float2(-200.0f), float2(200.0f))); ", .{ j, j });
            }
            try cc.w("\n", .{});
        }
    };
    try targets.emit(c);
    try c.w("            switch (VAR[pi & 7u]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        try c.w("            case {d}: {{", .{vi});
        try c.firstBody(vv[0], vv[1]);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\            }}
        \\        }}
        \\        threadgroup_barrier({s});
        \\        for (uint step = 1u; step < nsteps; step++) {{
        \\            const uint pi = (step + roll) & 127u;
        \\            const uint prev_buf = curr;
        \\            curr = {s};
        \\            const bool keep = last || pi < {d}u || pi == 127u;
        \\
    , .{ fence, if (shape.inScratch()) "pi" else if (shape.cost_rows == 1) "0u" else "1u - curr", pin_pass });
    try targets.emit(c);
    try c.w("            switch (VAR[pi & 7u]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        try c.w("            case {d}: {{", .{vi});
        try c.stepBody(vv[0], vv[1]);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\            }}
        \\            if (step == nsteps - 1u) {{ threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }} else {{ threadgroup_barrier({s}); }}
        \\        }}
        \\        if ((tid >> 5u) < {d}u) {{
        \\            const uint j = tid >> 5u;
        \\            const uint tile = grp * {d}u + j;
        \\            uint edge =
    , .{ fence, m, m });
    try c.pinAt("j");
    try c.w(
        \\;
        \\            const uint lane = tid & 31u;
        \\            if (pass == 0u) {{
        \\                float lbest = INF; uint lidx = 0xFFFFFFFFu;
        \\                const uint s_last4 = 1u << ({d}u - uint(KST[(roll + nsteps) & 7u]));
        \\                const {s} half4* c4 = (const {s} half4*)costs + (j * {d}u + curr) * {d}u;
        \\                for (uint e4 = lane; e4 < s_last4; e4 += 32u) {{
        \\                    const half4 hv = c4[e4];
        \\                    const uint eb = e4 << 2u;
        \\                    if (float(hv.x) < lbest) {{ lbest = float(hv.x); lidx = eb; }}
        \\                    if (float(hv.y) < lbest) {{ lbest = float(hv.y); lidx = eb + 1u; }}
        \\                    if (float(hv.z) < lbest) {{ lbest = float(hv.z); lidx = eb + 2u; }}
        \\                    if (float(hv.w) < lbest) {{ lbest = float(hv.w); lidx = eb + 3u; }}
        \\                }}
        \\                const float sv = simd_min(lbest);
        \\                const uint si = simd_min(lbest == sv ? lidx : 0xFFFFFFFFu);
        \\                edge = si == 0xFFFFFFFFu ? 0u : si;
        \\            }}
        \\            const device half* row = (const device half*)temp_edges + ulong(tile) * 128u * {d}u;
        \\            const device float2* in_t = (const device float2*)(tiles + tile * 256u);
        \\            const uint pin_j =
    , .{ plan.window.bits() - 2, shape.costSpace(), shape.costSpace(), shape.cost_rows, sm / 4, sm });
    try c.pinAt("j");
    try c.w(
        \\;
        \\            for (int st = int(nsteps) - 1; st >= 0; st--) {{
        \\                const uint pi = (uint(st) + roll) & 127u;
        \\                const uint kn = uint(KST[(pi + 1u) & 7u]), kc = uint(KST[pi & 7u]), s_bits = {d}u - kn;
        \\                const float2 t = pair_target(in_t[pi]);
        \\                const ulong prow = ulong((pi + 127u) & 127u) * {d}u;
        \\                float lb = INF; uint la = 0xFFFFFFFFu;
        \\                for (uint a = lane; a < (1u << kn); a += 32u) {{
        \\                    const uint cw = (a << s_bits) | edge;
        \\                    const float2 v =
    , .{ plan.window.bits(), sm });
    try c.dec("cw");
    try c.w(
        \\;
        \\                    const float2 d = v - t;
        \\                    float err;
        \\                    if (st == 0) {{
        \\                        if (pinned && (cw >> kc) != pin_j) err = INF;
        \\                        else {{ err = fma(d.y, d.y, d.x * d.x); if (err > INF) err = INF; }}
        \\                    }} else {{
        \\                        err = fma(d.y, d.y, fma(d.x, d.x, float(row[prow + (cw >> kc)])));
        \\                    }}
        \\                    if (err < lb) {{ lb = err; la = a; }}
        \\                }}
        \\                const float sv = simd_min(lb);
        \\                const uint sa = simd_min(lb == sv ? la : 0xFFFFFFFFu);
        \\                const uint cw = ((sa == 0xFFFFFFFFu ? 0u : sa) << s_bits) | edge;
        \\                edge = cw >> kc;
        \\                if (last) {{
        \\                    if (lane == 0u) sh_cw[j * 128u + pi] = cw;
        \\                }} else if (pi == 0u) {{
        \\                    break;
        \\                }}
        \\            }}
        \\            if (last) {{
        \\                simdgroup_barrier(mem_flags::mem_threadgroup);
        \\                for (uint pi = lane; pi < 128u; pi += 32u) {{
        \\                    const uint cw = uint(sh_cw[j * 128u + pi]);
        \\                    // Only fresh bits are packed. Reconstruction uses the full codeword.
        \\                    indices[tile * 128u + pi] = ushort(cw);
        \\                    ((device float2*)q_tiles)[tile * 128u + pi] =
    , .{});
    try c.dec("cw");
    try c.w(
        \\;
        \\                }}
        \\            }} else if (lane == 0u)
    , .{});
    try c.pinAt("j");
    try c.w(
        \\ = edge;
        \\        }}
        \\        if (!last) {{
        \\            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\
    , .{});
    for (0..m) |j| {
        var jb: [8]u8 = undefined;
        try c.w("            pin{d} = ", .{j});
        try c.pinAt(std.fmt.bufPrint(&jb, "{d}u", .{j}) catch unreachable);
        try c.w(";\n", .{});
    }
    try c.w("            pinned = true;\n        }}\n    }}\n", .{});
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Number of `temp_edges` rows per tile for FP-WAVA: 128 pair steps + 1 persisted `row_init` row at slot 128.
pub const fp_wava_rows: u32 = pair_search.pairs + 1;
/// Bytes per tile for the specialized `n=24` (`sm=8192`, `kn=3`) 4-bit backpointer FP-WAVA kernel (`512 KiB` vs `2.015 MiB`).
pub const bp4_n24_tile_bytes: usize = pair_search.pairs * 1024 * @sizeOf(u32);

/// Specialized `n=24` (`1.5 bpw`, `sm=8192`, `kc=kn=3`, `1024` threads, `table_rows >= 8`) FP16 `FP-WAVA`
/// kernel storing packed 4-bit argmin backpointers (`512 KiB/tile`, 4x less DRAM traffic than `half` cost rows)
/// and doing single-thread integer traceback (zero `dq_tab` reads or FP math during hops 1..3).
pub fn fpWavaBp4N24Source(allocator: std.mem.Allocator, warm_steps: u32) ![:0]u8 {
    if (warm_steps == 0 or warm_steps > 127) return error.RateUnsupported;
    const roll: u32 = (@as(u32, pair_search.pairs) - warm_steps) & 127;
    const total_steps: u32 = warm_steps + @as(u32, pair_search.pairs);
    return std.fmt.allocPrintSentinel(allocator,
        \\    const uint grp = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float2* in_base = (const device float2*)(tiles + ulong(grp) * 256ul);
        \\    device uint* row_base = temp_edges + ulong(grp) * 128ul * 1024ul;
        \\    threadgroup ulong costs_qwords[4096u];
        \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
        \\    const half INF = half(65504.0h);
        \\    const uint roll = {d}u;
        \\    uint curr = 0u;
        \\    {{
        \\        const float2 tf = in_base[roll];
        \\        const uint ebase = tid * 8u;
        \\        for (uint g = 0u; g < 8u; g++) {{
        \\            const uint e = ebase + g;
        \\            float best = 65504.0f;
        \\            #pragma clang loop unroll(full)
        \\            for (uint a = 0u; a < 8u; a++) {{
        \\                const float2 v = float2(as_type<half2>(dq_tab[(a << 13u) | e]));
        \\                const float2 d = v - tf;
        \\                const float err = fma(d.y, d.y, d.x * d.x);
        \\                if (err < best) best = err;
        \\            }}
        \\            costs[e] = half(best);
        \\        }}
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint step = 1u; step < {d}u; step++) {{
        \\        if (step == {d}u) {{
        \\            if (tid < 32u) {{
        \\                float lmin = 65504.0f;
        \\                const threadgroup half4* c4 = (const threadgroup half4*)(costs + curr * 8192u);
        \\                for (uint e4 = tid; e4 < 2048u; e4 += 32u) {{
        \\                    const half4 hv = c4[e4];
        \\                    lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
        \\                }}
        \\                const float sv = simd_min(lmin);
        \\                if (tid == 0u) ((device uint*)temp_costs)[grp] = as_type<uint>(sv >= 65504.0f ? 0.0f : sv);
        \\            }}
        \\            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\            const float mc = as_type<float>(((const device uint*)temp_costs)[grp]);
        \\            threadgroup half4* c4 = (threadgroup half4*)(costs + curr * 8192u);
        \\            for (uint e4 = tid; e4 < 2048u; e4 += 1024u) {{
        \\                const float4 fv = float4(c4[e4]);
        \\                c4[e4] = half4(select(fv - mc, float4(65504.0f), fv >= 65504.0f || isnan(fv)));
        \\            }}
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        }}
        \\        const uint pi = (step + roll) & 127u;
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        const bool keep = (step >= {d}u);
        \\        const half2 th = half2(in_base[pi]);
        \\        const uint ebase = tid * 8u;
        \\        half best[8] = {{ INF, INF, INF, INF, INF, INF, INF, INF }};
        \\        // A later hop can start at a dead endpoint even when the first minimum was live.
        \\        uchar arg[8] = {{ 8u, 8u, 8u, 8u, 8u, 8u, 8u, 8u }};
        \\        #pragma clang loop unroll(full)
        \\        for (uint a = 0u; a < 8u; a++) {{
        \\            const half pv = costs[prev_buf * 8192u + ((a << 10u) | tid)];
        \\            const uint4 q0 = ((const device uint4*)dq_tab)[((a << 13u) | ebase) >> 2u];
        \\            const uint4 q1 = ((const device uint4*)dq_tab)[((a << 13u) | (ebase + 4u)) >> 2u];
        \\            {{ const half2 d = as_type<half2>(q0.x) - th; const half e = fma(d.y, d.y, fma(d.x, d.x, pv)); if (e < best[0]) {{ best[0] = e; arg[0] = a; }} }}
        \\            {{ const half2 d = as_type<half2>(q0.y) - th; const half e = fma(d.y, d.y, fma(d.x, d.x, pv)); if (e < best[1]) {{ best[1] = e; arg[1] = a; }} }}
        \\            {{ const half2 d = as_type<half2>(q0.z) - th; const half e = fma(d.y, d.y, fma(d.x, d.x, pv)); if (e < best[2]) {{ best[2] = e; arg[2] = a; }} }}
        \\            {{ const half2 d = as_type<half2>(q0.w) - th; const half e = fma(d.y, d.y, fma(d.x, d.x, pv)); if (e < best[3]) {{ best[3] = e; arg[3] = a; }} }}
        \\            {{ const half2 d = as_type<half2>(q1.x) - th; const half e = fma(d.y, d.y, fma(d.x, d.x, pv)); if (e < best[4]) {{ best[4] = e; arg[4] = a; }} }}
        \\            {{ const half2 d = as_type<half2>(q1.y) - th; const half e = fma(d.y, d.y, fma(d.x, d.x, pv)); if (e < best[5]) {{ best[5] = e; arg[5] = a; }} }}
        \\            {{ const half2 d = as_type<half2>(q1.z) - th; const half e = fma(d.y, d.y, fma(d.x, d.x, pv)); if (e < best[6]) {{ best[6] = e; arg[6] = a; }} }}
        \\            {{ const half2 d = as_type<half2>(q1.w) - th; const half e = fma(d.y, d.y, fma(d.x, d.x, pv)); if (e < best[7]) {{ best[7] = e; arg[7] = a; }} }}
        \\        }}
        \\        threadgroup half4* c4 = (threadgroup half4*)(costs + curr * 8192u);
        \\        c4[tid * 2u] = half4(best[0], best[1], best[2], best[3]);
        \\        c4[tid * 2u + 1u] = half4(best[4], best[5], best[6], best[7]);
        \\        if (keep) {{
        \\            row_base[ulong(pi) * 1024ul + tid] =
        \\                uint(arg[0]) | (uint(arg[1]) << 4u) | (uint(arg[2]) << 8u) | (uint(arg[3]) << 12u) |
        \\                (uint(arg[4]) << 16u) | (uint(arg[5]) << 20u) | (uint(arg[6]) << 24u) | (uint(arg[7]) << 28u);
        \\        }}
        \\        if (step == {d}u) {{ threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }} else {{ threadgroup_barrier(mem_flags::mem_threadgroup); }}
        \\    }}
        \\    if (tid < 32u) {{
        \\        float lbest = 65504.0f; uint lidx = 0xFFFFFFFFu;
        \\        const threadgroup half4* c4 = (const threadgroup half4*)(costs + curr * 8192u);
        \\        for (uint e4 = tid; e4 < 2048u; e4 += 32u) {{
        \\            const half4 hv = c4[e4];
        \\            const uint eb = e4 << 2u;
        \\            if (float(hv.x) < lbest) {{ lbest = float(hv.x); lidx = eb; }}
        \\            if (float(hv.y) < lbest) {{ lbest = float(hv.y); lidx = eb + 1u; }}
        \\            if (float(hv.z) < lbest) {{ lbest = float(hv.z); lidx = eb + 2u; }}
        \\            if (float(hv.w) < lbest) {{ lbest = float(hv.w); lidx = eb + 3u; }}
        \\        }}
        \\        const float sv0 = simd_min(lbest);
        \\        const uint si0 = simd_min(lbest == sv0 ? lidx : 0xFFFFFFFFu);
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        threadgroup ushort* sh_cw = (threadgroup ushort*)costs;
        \\        threadgroup ushort* sh_saved = sh_cw + 128u;
        \\        if (tid == 0u) {{
        \\            bool closed = false;
        \\            uint o0 = 0u;
        \\            if (sv0 < 65504.0f && si0 != 0xFFFFFFFFu) {{
        \\                uint cur_start = si0;
        \\                for (uint hop = 1u; hop <= 3u; hop++) {{
        \\                    uint edge = cur_start;
        \\                    bool merged = false;
        \\                    for (int pi = 127; pi >= 0; pi--) {{
        \\                        if (hop == 2u && edge == uint(sh_saved[uint(pi)])) {{
        \\                            merged = true;
        \\                            break;
        \\                        }}
        \\                        const uint bp_word = row_base[ulong(pi) * 1024ul + (edge >> 3u)];
        \\                        const uint a = (bp_word >> ((edge & 7u) * 4u)) & 15u;
        \\                        if (a >= 8u) {{ edge = 0xFFFFFFFFu; break; }}
        \\                        const uint cw = (a << 13u) | edge;
        \\                        if (hop == 1u) sh_saved[uint(pi)] = ushort(edge);
        \\                        sh_cw[uint(pi)] = ushort(cw);
        \\                        edge = cw >> 3u;
        \\                    }}
        \\                    if (edge == 0xFFFFFFFFu) {{ o0 = 0u; break; }}
        \\                    if (hop == 1u) o0 = edge;
        \\                    if (merged || edge == cur_start) {{
        \\                        closed = true;
        \\                        break;
        \\                    }}
        \\                    cur_start = edge;
        \\                }}
        \\            }}
        \\            if (!closed) {{
        \\                const uint idx = atomic_fetch_add_explicit(fail_meta, 1u, memory_order_relaxed);
        \\                ((device uint*)fail_meta)[1u + ulong(idx) * 2ul] = tile_base + grp;
        \\                ((device uint*)fail_meta)[2u + ulong(idx) * 2ul] = o0;
        \\            }}
        \\            sh_saved[128u] = closed ? 1u : 0u;
        \\        }}
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        if (sh_saved[128u] != 0u) {{
        \\            for (uint pi = tid; pi < 128u; pi += 32u) {{
        \\                const uint cw = uint(sh_cw[pi]);
        \\                indices[ulong(grp) * 128ul + pi] = ushort(cw);
        \\                ((device float2*)q_tiles)[ulong(grp) * 128ul + pi] = float2(as_type<half2>(dq_tab[cw]));
        \\            }}
        \\        }}
        \\    }}
        \\
    , .{ roll, total_steps, warm_steps, warm_steps, total_steps - 1 }, 0);
}

/// Split-Fallback Fixed-Point Wrap-Around Viterbi (`FP-WAVA`) kernel body for PAIR1 rate `n`:
/// runs `warm_steps` warmup pair steps (`128 - warm_steps .. 127`) without writing `temp_edges`,
/// re-centers costs in threadgroup SRAM (persisting `row_init` to row 128), runs the 128-step main
/// pass (`0..127`), and closes via fixed-point traceback hops 1..3. Rare non-closing tiles are
/// appended as `(tile, o0)` pairs to `fail_meta` (`buffer(6)`) for sparse `fallbackPinnedSource`.
pub fn fpWavaSource(allocator: std.mem.Allocator, n: u32, plan: Plan, warm_steps: u32) ![:0]u8 {
    return fpWavaSourceEx(allocator, n, plan, warm_steps, false);
}

pub fn fpWavaSourceEx(allocator: std.mem.Allocator, n: u32, policy: Plan, warm_steps: u32, request_fp16: bool) ![:0]u8 {
    return fpWavaSourceDecode(allocator, n, policy, warm_steps, request_fp16, .{ .codebook = .pair1, .window = policy.window });
}

pub fn fpWavaSourceDecode(allocator: std.mem.Allocator, n: u32, policy: Plan, warm_steps: u32, request_fp16: bool, dec: format.Decode) ![:0]u8 {
    const plan = policy.effectiveForN(n);
    if (warm_steps == 0 or warm_steps > 127 or !isValidDensePlan(n, plan, dec)) return error.RateUnsupported;
    const fp16 = request_fp16 and plan.window == .w16;
    const p = dec.pairForRate(.{ .n = n }) orelse return error.RateUnsupported;
    const shape = shapeOf(n, plan);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const c = Ctx{
        .out = &out,
        .a = allocator,
        .plan = plan,
        .shape = shape,
        .p = p,
        .pin_pass = 0,
        .fp16 = fp16,
        .row_stride = fp_wava_rows,
        .use_base_ptrs = true,
    };
    const m = plan.tiles;
    const threads = plan.threads;
    const sm = shape.sm;
    const s0_len: u32 = @as(u32, 1) << @intCast(plan.window.bits() - shape.ks[0]);
    const s0_len4: u32 = s0_len / 4;
    const roll: u32 = (@as(u32, pair_search.pairs) - warm_steps) & 127;
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);

    const metaAt = struct {
        fn emit(cc: Ctx, idx: []const u8) !void {
            if (cc.shape.pins_device) {
                try cc.w("((device uint*)temp_costs)[grp * {d}u + ({s})]", .{ cc.plan.tiles, idx });
            } else {
                try cc.w("sh_meta[{s}]", .{idx});
            }
        }
    };
    const periodic_rn = true;
    const bar_meta: []const u8 = if (shape.pins_device or shape.inScratch() or periodic_rn)
        "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
    else
        "threadgroup_barrier(mem_flags::mem_threadgroup);";

    try c.w(
        \\    const uint grp = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float2* in_base = (const device float2*)(tiles + ulong(grp) * {d}u * 256ul);
        \\    device half* row_base = (device half*)temp_edges + ulong(grp) * {d}u * {d}u * {d}u;
        \\
    , .{ m, m, fp_wava_rows, sm });
    const scratch = shape.inScratch();
    const fence = if (scratch) "mem_flags::mem_device" else "mem_flags::mem_threadgroup";
    const addr = shape.costSpace();
    if (scratch) {
        try c.w("    device half* costs = row_base;\n    threadgroup uint trace[{d}u];\n", .{m * 192});
    } else try c.w(
        \\    threadgroup ulong costs_qwords[{d}u];
        \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
        \\
    , .{m * sm * shape.cost_rows / 4});
    if (!shape.pins_device) try c.w("    threadgroup uint sh_meta[{d}];\n", .{m});
    try c.w(
        \\    const float INF = 65504.0f;
        \\    const uint roll = {d}u;
        \\    uint curr = {s};
        \\    {{
        \\        const uint pi = roll;
        \\        
    , .{ roll, if (scratch) "roll" else "0u" });
    for (0..m) |j| try c.w("const float2 t_{d} = pair_target(in_base[{d}u + pi]); ", .{ j, j * pair_search.pairs });
    try c.w("\n        switch (VAR[pi & 7u]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        try c.w("        case {d}: {{", .{vi});
        try c.firstBodyEx(vv[0], vv[1], false, false);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\    }}
        \\    threadgroup_barrier({s});
        \\    for (uint step = 1u; step < {d}u; step++) {{
        \\        if (step == {d}u{s}) {{
        \\            const bool at_warm = (step == {d}u);
        \\            if ((tid >> 5u) < {d}u) {{
        \\                const uint j = tid >> 5u;
        \\                const uint lane = tid & 31u;
        \\                float lmin = INF;
        \\                const {s} half4* c4 = (const {s} half4*)costs + (j * {d}u + curr) * {d}u;
        \\                for (uint e4 = lane; e4 < {d}u; e4 += 32u) {{
        \\                    const half4 hv = c4[e4];
        \\                    lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
        \\                }}
        \\                const float sv = simd_min(lmin);
        \\                if (lane == 0u)
    , .{
        fence,
        warm_steps + pair_search.pairs,
        warm_steps,
        if (periodic_rn) " || (((step + roll) & 7u) == 0u)" else "",
        warm_steps,
        m,
        addr,
        addr,
        c.costStride(),
        sm / 4,
        s0_len4,
    });
    try c.w(" ", .{});
    try metaAt.emit(c, "j");
    try c.w(
        \\ = as_type<uint>(sv >= INF ? 0.0f : sv);
        \\            }}
        \\            {s}
        \\            for (uint j = 0u; j < {d}u; j++) {{
        \\                const float mc = as_type<float>(
    , .{ bar_meta, m });
    try metaAt.emit(c, "j");
    try c.w(
        \\);
        \\                {s} half4* c4 = ({s} half4*)costs + (j * {d}u + curr) * {d}u;
        \\                const ulong row_slot = at_warm ? 128ul : ulong((step + roll - 1u) & 127u);
        \\                device half4* rdst = (device half4*)(row_base + ulong(j) * {d}ul * {d}u + row_slot * {d}u);
        \\                const bool sync_row = at_warm || ({s} && step > {d}u);
        \\                for (uint e4 = tid; e4 < {d}u; e4 += {d}u) {{
        \\                    const float4 fv = float4(c4[e4]);
        \\                    const half4 rv = half4(select(fv - mc, float4(INF), fv >= INF || isnan(fv)));
        \\                    c4[e4] = rv;
        \\                    if (sync_row) rdst[e4] = rv;
        \\                }}
        \\            }}
        \\            threadgroup_barrier({s});
        \\        }}
        \\        const uint pi = (step + roll) & 127u;
        \\        const uint prev_buf = curr;
        \\        curr = {s};
        \\        const bool keep = step >= {d}u && pi != 127u;
        \\        
    , .{ addr, addr, c.costStride(), sm / 4, fp_wava_rows, sm, sm, if (periodic_rn and !scratch) "true" else "false", warm_steps, s0_len4, threads, fence, if (scratch) "pi" else if (shape.cost_rows == 1) "0u" else "1u - curr", warm_steps });
    for (0..m) |j| {
        try c.w("const float2 t_{d} = pair_target(in_base[{d}u + pi]); ", .{ j, j * pair_search.pairs });
        if (fp16) try c.w("const half2 th_{d} = half2(t_{d}); ", .{ j, j });
    }
    try c.w("\n        switch (VAR[pi & 7u]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        try c.w("        case {d}: {{", .{vi});
        try c.stepBodyEx(vv[0], vv[1], !scratch, n > 30);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\        if (step == {d}u) {{ threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }} else {{ threadgroup_barrier({s}); }}
        \\    }}
        \\    if ((tid >> 5u) < {d}u) {{
        \\        const uint j = tid >> 5u;
        \\        const uint tile = grp * {d}u + j;
        \\        const uint lane = tid & 31u;
        \\        const device half* row = (const device half*)temp_edges + ulong(tile) * {d}u * {d}u;
        \\        const device float2* in_t = (const device float2*)(tiles + ulong(tile) * 256ul);
        \\        float lbest = INF; uint lidx = 0xFFFFFFFFu;
        \\        const {s} half4* c4 = (const {s} half4*)costs + (j * {d}u + curr) * {d}u;
        \\        for (uint e4 = lane; e4 < {d}u; e4 += 32u) {{
        \\            const half4 hv = c4[e4];
        \\            const uint eb = e4 << 2u;
        \\            if (float(hv.x) < lbest) {{ lbest = float(hv.x); lidx = eb; }}
        \\            if (float(hv.y) < lbest) {{ lbest = float(hv.y); lidx = eb + 1u; }}
        \\            if (float(hv.z) < lbest) {{ lbest = float(hv.z); lidx = eb + 2u; }}
        \\            if (float(hv.w) < lbest) {{ lbest = float(hv.w); lidx = eb + 3u; }}
        \\        }}
        \\        const float sv0 = simd_min(lbest);
        \\        const uint si0 = simd_min(lbest == sv0 ? lidx : 0xFFFFFFFFu);
        \\        uint cur_start = (si0 == 0xFFFFFFFFu) ? 0u : si0;
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\
    , .{ warm_steps + pair_search.pairs - 1, fence, m, m, fp_wava_rows, sm, addr, addr, c.costStride(), sm / 4, s0_len4 });
    // Once the minimum has been read, each SIMD group owns its tile's traceback storage.
    if (scratch) {
        try c.w("        threadgroup uint* sh_cw = trace + j * 192u;\n", .{});
    } else {
        try c.w("        threadgroup uint* sh_cw = (threadgroup uint*)(costs + j * {d}u);\n", .{sm * shape.cost_rows});
    }
    try c.w(
        \\        threadgroup ushort* sh_saved = (threadgroup ushort*)(sh_cw + 128u);
        \\        uint o0 = 0u;
        \\        bool closed = false;
        \\        if (sv0 < INF && si0 != 0xFFFFFFFFu) {{
        \\            for (uint hop = 1u; hop <= 3u; hop++) {{
        \\                uint edge = cur_start;
        \\                bool merged = false;
        \\                bool dead = false;
        \\                for (int pi = 127; pi >= 0; pi--) {{
        \\                    if (hop == 2u && edge == uint(sh_saved[uint(pi)])) {{
        \\                        merged = true;
        \\                        break;
        \\                    }}
        \\                    const uint kn = uint(KST[(pi + 1) & 7]), kc = uint(KST[pi & 7]), s_bits = {d}u - kn;
        \\                    const float2 t = pair_target(in_t[pi]);
        \\                    const ulong prow = (pi == 0 ? 128ul : ulong(pi - 1)) * {d}u;
        \\                    float lb = INF; uint la = 0xFFFFFFFFu;
        \\                    for (uint a = lane; a < (1u << kn); a += 32u) {{
        \\                        const uint cw = (a << s_bits) | edge;
        \\                        const float2 v =
    , .{ plan.window.bits(), sm });
    try c.dec("cw");
    try c.w(
        \\;
        \\                        const float2 d = v - t;
        \\                        const float err = fma(d.y, d.y, fma(d.x, d.x, float(row[prow + (cw >> kc)])));
        \\                        if (err < lb) {{ lb = err; la = a; }}
        \\                    }}
        \\                    const float sv = simd_min(lb);
        \\                    const uint sa = simd_min(lb == sv ? la : 0xFFFFFFFFu);
        \\                    if (sv >= INF || sa == 0xFFFFFFFFu) {{
        \\                        dead = true;
        \\                        break;
        \\                    }}
        \\                    const uint cw = (sa << s_bits) | edge;
        \\                    if (lane == 0u) {{
        \\                        if (hop == 1u) sh_saved[uint(pi)] = ushort(edge);
        \\                        sh_cw[uint(pi)] = cw;
        \\                    }}
        \\                    edge = cw >> kc;
        \\                }}
        \\                if (dead) {{
        \\                    o0 = 0u;
        \\                    closed = false;
        \\                    break;
        \\                }}
        \\                if (hop == 1u) {{
        \\                    o0 = edge;
        \\                    simdgroup_barrier(mem_flags::mem_threadgroup);
        \\                }}
        \\                if (merged || edge == cur_start) {{
        \\                    closed = true;
        \\                    break;
        \\                }}
        \\                cur_start = edge;
        \\            }}
        \\        }}
        \\        if (closed) {{
        \\            simdgroup_barrier(mem_flags::mem_threadgroup);
        \\            for (uint pi = lane; pi < 128u; pi += 32u) {{
        \\                const uint cw = sh_cw[pi];
        \\                indices[ulong(tile) * 128ul + pi] = ushort(cw);
        \\                ((device float2*)q_tiles)[ulong(tile) * 128ul + pi] =
    , .{});
    try c.dec("cw");
    try c.w(
        \\;
        \\            }}
        \\        }} else if (lane == 0u) {{
        \\            const uint idx = atomic_fetch_add_explicit(fail_meta, 1u, memory_order_relaxed);
        \\            ((device uint*)fail_meta)[1u + ulong(idx) * 2ul] = tile_base + tile;
        \\            ((device uint*)fail_meta)[2u + ulong(idx) * 2ul] = o0;
        \\        }}
        \\    }}
        \\
    , .{});
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Sparse 1-tile-per-TG exact pinned 128-step fallback kernel for rare non-closing `FP-WAVA` tiles
/// recorded in `fail_meta` (`buffer(6)`). Re-centers every 8 steps with NaN/outlier clamping so even
/// extreme targets (`+/-1000`, `NaN`) never saturate `half` costs and always produce valid tail-biting.
pub fn fallbackPinnedSource(allocator: std.mem.Allocator, n: u32, plan: Plan) ![:0]u8 {
    return fallbackPinnedSourceEx(allocator, n, plan, false);
}

pub fn fallbackPinnedSourceEx(allocator: std.mem.Allocator, n: u32, policy: Plan, request_fp16: bool) ![:0]u8 {
    return fallbackPinnedSourceDecode(allocator, n, policy, request_fp16, .{ .codebook = .pair1, .window = policy.window });
}

pub fn fallbackPinnedSourceDecode(allocator: std.mem.Allocator, n: u32, policy: Plan, request_fp16: bool, dec: format.Decode) ![:0]u8 {
    const plan = policy.effectiveForN(n);
    if (!isValidDensePlan(n, plan, dec)) return error.RateUnsupported;
    const fp16 = request_fp16 and plan.window == .w16;
    const p = dec.pairForRate(.{ .n = n }) orelse return error.RateUnsupported;
    const fb_plan = Plan{ .window = plan.window, .tiles = 1, .threads = plan.threads, .table_rows = plan.table_rows };
    const fb_shape = shapeOf(n, fb_plan);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const c = Ctx{
        .out = &out,
        .a = allocator,
        .plan = fb_plan,
        .shape = fb_shape,
        .p = p,
        .pin_pass = 0,
        .fp16 = fp16,
        .row_stride = fp_wava_rows,
        .use_base_ptrs = false,
    };
    const sm = fb_shape.sm;
    const s0_len: u32 = @as(u32, 1) << @intCast(fb_plan.window.bits() - fb_shape.ks[0]);
    const s0_len4: u32 = s0_len / 4;
    var vs: [8][2]u8 = undefined;
    const v = variants(fb_shape.ks, &vs);
    const min_at: []const u8 = if (fb_shape.pins_device) "((device uint*)temp_costs)[fidx]" else "sh_min[0]";
    // Recenter rewrites the previous device row with different thread ownership.
    const bar_min = "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);";

    try c.w(
        \\    const uint fidx = threadgroup_position_in_grid.x;
        \\    const uint gidx = tile_base + fidx;
        \\    const uint nfail = atomic_load_explicit(fail_meta, memory_order_relaxed);
        \\    if (gidx >= nfail) return;
        \\    const uint tile = ((const device uint*)fail_meta)[1u + ulong(gidx) * 2ul];
        \\    const uint pin0 = ((const device uint*)fail_meta)[2u + ulong(gidx) * 2ul];
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float2* in0 = (const device float2*)(tiles + ulong(tile) * 256ul);
        \\    device half* row0 = (device half*)temp_edges + ulong(fidx) * {d}u * {d}u;
        \\    threadgroup ulong costs_qwords[{d}u];
        \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
        \\    threadgroup uint* sh_cw = (threadgroup uint*)costs_qwords;
        \\
    , .{ fp_wava_rows, sm, sm * fb_shape.cost_rows / 4 });
    if (!fb_shape.pins_device) try c.w("    threadgroup uint sh_min[1];\n", .{});
    try c.w(
        \\    const bool pinned = true;
        \\    const bool keep = true;
        \\    const float INF = 65504.0f;
        \\    uint curr = 0u;
        \\    {{
        \\        const uint pi = 0u;
        \\        const float2 raw0 = pair_target(in0[0]);
        \\        const float2 t_0 = select(clamp(raw0, float2(-56.0f), float2(56.0f)), float2(0.0f), isnan(raw0));
        \\        switch (VAR[0]) {{
        \\
    , .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        try c.w("        case {d}: {{", .{vi});
        try c.firstBodyEx(vv[0], vv[1], true, true);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint pi = 1u; pi < 127u; pi++) {{
        \\        if ((pi & 7u) == 0u) {{
        \\            if (tid < 32u) {{
        \\                float lmin = INF;
        \\                const threadgroup half4* c4 = (const threadgroup half4*)costs + curr * {d}u;
        \\                for (uint e4 = tid; e4 < {d}u; e4 += 32u) {{
        \\                    const half4 hv = c4[e4];
        \\                    lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
        \\                }}
        \\                const float sv = simd_min(lmin);
        \\                if (tid == 0u) {s} = as_type<uint>(sv >= INF ? 0.0f : sv);
        \\            }}
        \\            {s}
        \\            const float mc = as_type<float>({s});
        \\            threadgroup half4* c4 = (threadgroup half4*)costs + curr * {d}u;
        \\            device half4* rprev = (device half4*)(row0 + ulong(pi - 1u) * {d}u);
        \\            for (uint e4 = tid; e4 < {d}u; e4 += {d}u) {{
        \\                const float4 fv = float4(c4[e4]);
        \\                const half4 rv = half4(select(fv - mc, float4(INF), fv >= INF || isnan(fv)));
        \\                c4[e4] = rv;
        \\                rprev[e4] = rv;
        \\            }}
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        }}
        \\        const uint prev_buf = curr;
        \\        curr = {s};
        \\        const float2 raw_t = pair_target(in0[pi]);
        \\        const float2 t_0 = select(clamp(raw_t, float2(-56.0f), float2(56.0f)), float2(0.0f), isnan(raw_t));
        \\        {s}
        \\        switch (VAR[pi & 7u]) {{
        \\
    , .{ sm / 4, s0_len4, min_at, bar_min, min_at, sm / 4, sm, s0_len4, fb_plan.threads, if (fb_shape.cost_rows == 1) "0u" else "1u - curr", if (fp16) "const half2 th_0 = half2(t_0);" else "" });
    for (vs[0..v.count], 0..) |vv, vi| {
        try c.w("        case {d}: {{", .{vi});
        try c.stepBodyEx(vv[0], vv[1], true, n > 30);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\        if (pi == 126u) {{ threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }} else {{ threadgroup_barrier(mem_flags::mem_threadgroup); }}
        \\    }}
        \\    if (tid < 32u) {{
        \\        const uint lane = tid;
        \\        uint edge = pin0;
        \\        for (int pi = 127; pi >= 0; pi--) {{
        \\            const uint kn = uint(KST[(pi + 1) & 7]), kc = uint(KST[pi & 7]), s_bits = {d}u - kn;
        \\            const float2 raw_t = pair_target(in0[pi]);
        \\            const float2 t = select(clamp(raw_t, float2(-56.0f), float2(56.0f)), float2(0.0f), isnan(raw_t));
        \\            const ulong prow = ulong((pi + 127) & 127) * {d}u;
        \\            float lb = INF; uint la = 0xFFFFFFFFu;
        \\            for (uint a = lane; a < (1u << kn); a += 32u) {{
        \\                const uint cw = (a << s_bits) | edge;
        \\                const float2 v =
    , .{ fb_plan.window.bits(), sm });
    try c.dec("cw");
    try c.w(
        \\;
        \\                const float2 d = v - t;
        \\                float err;
        \\                if (pi == 0) {{
        \\                    if ((cw >> kc) != pin0) err = INF;
        \\                    else {{ err = fma(d.y, d.y, d.x * d.x); if (err > INF) err = INF; }}
        \\                }} else {{
        \\                    err = fma(d.y, d.y, fma(d.x, d.x, float(row0[prow + (cw >> kc)])));
        \\                }}
        \\                if (err < lb) {{ lb = err; la = a; }}
        \\            }}
        \\            const float sv = simd_min(lb);
        \\            const uint sa = simd_min(lb == sv ? la : 0xFFFFFFFFu);
        \\            const uint cw = ((sa == 0xFFFFFFFFu ? 0u : sa) << s_bits) | edge;
        \\            if (lane == 0u) sh_cw[uint(pi)] = cw;
        \\            edge = cw >> kc;
        \\        }}
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        for (uint pi = lane; pi < 128u; pi += 32u) {{
        \\            const uint cw = sh_cw[pi];
        \\            indices[ulong(tile) * 128ul + pi] = ushort(cw);
        \\            ((device float2*)q_tiles)[ulong(tile) * 128ul + pi] =
    , .{});
    try c.dec("cw");
    try c.w(
        \\;
        \\        }}
        \\    }}
        \\
    , .{});
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Zero-traceback, zero-`temp_edges` re-centered Viterbi SSE kernel for `globalScaleBatch`.
/// Runs `nsteps` (64 or 128) forward pair steps, re-centering once every 64 steps, and writes
/// one `float` tile SSE per tile into `q_tiles[tile]` (`buffer(2)`).
pub fn scaleScoreSource(allocator: std.mem.Allocator, n: u32, plan: Plan, nsteps: u32) ![:0]u8 {
    if ((nsteps != 64 and nsteps != 128) or plan.effectiveForN(n).window != .w16) return error.RateUnsupported;
    const p = format.pair1Pair(.{ .n = n }) orelse return error.RateUnsupported;
    const shape = shapeOf(n, plan);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const c = Ctx{
        .out = &out,
        .a = allocator,
        .plan = plan,
        .shape = shape,
        .p = p,
        .pin_pass = 0,
        .use_base_ptrs = true,
    };
    const m = plan.tiles;
    const threads = plan.threads;
    const sm = shape.sm;
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);

    const metaAt = struct {
        fn emit(cc: Ctx, idx: []const u8) !void {
            if (cc.shape.pins_device) {
                try cc.w("((device uint*)temp_costs)[grp * {d}u + ({s})]", .{ cc.plan.tiles, idx });
            } else {
                try cc.w("sh_min[{s}]", .{idx});
            }
        }
    };
    const bar_meta: []const u8 = if (shape.pins_device)
        "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
    else
        "threadgroup_barrier(mem_flags::mem_threadgroup);";

    try c.w(
        \\    (void)indices; (void)temp_edges;
        \\    const uint grp = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float2* in_base = (const device float2*)(tiles + grp * {d}u * 256u);
        \\    threadgroup ulong costs_qwords[{d}u];
        \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
        \\
    , .{ m, m * sm / 2 });
    if (!shape.pins_device) try c.w("    threadgroup uint sh_min[{d}];\n", .{m});
    try c.w(
        \\    const float INF = 65504.0f;
        \\    float shift_acc = 0.0f;
        \\    uint curr = 0u;
        \\    {{
        \\        const uint pi = 0u;
        \\        
    , .{});
    for (0..m) |j| try c.w("const float2 raw_t_{d} = in_base[{d}u + pi]; const float2 t_{d} = select(clamp(raw_t_{d}, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t_{d}) || isinf(raw_t_{d})); ", .{ j, j * pair_search.pairs, j, j, j, j });
    try c.w("\n        switch (VAR[0]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        try c.w("        case {d}: {{", .{vi});
        try c.firstBodyEx(vv[0], vv[1], false, false);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint blk = 0u; blk < {d}u; blk++) {{
        \\        if (blk > 0u) {{
        \\            const uint sc_pi = blk * 64u;
        \\            const uint sc_len4 = 1u << (14u - uint(KST[sc_pi & 7u]));
        \\            if ((tid >> 5u) < {d}u) {{
        \\                const uint j = tid >> 5u;
        \\                const uint lane = tid & 31u;
        \\                float lmin = INF;
        \\                const threadgroup half4* c4 = (const threadgroup half4*)costs + (j * 2u + curr) * {d}u;
        \\                for (uint e4 = lane; e4 < sc_len4; e4 += 32u) {{
        \\                    const half4 hv = c4[e4];
        \\                    lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
        \\                }}
        \\                const float sv = simd_min(lmin);
        \\                const float mv = sv >= INF ? 0.0f : sv;
        \\                shift_acc += mv;
        \\                if (lane == 0u)
    , .{ nsteps / 64, m, sm / 4 });
    try c.w(" ", .{});
    try metaAt.emit(c, "j");
    try c.w(
        \\ = as_type<uint>(mv);
        \\            }}
        \\            {s}
        \\            for (uint j = 0u; j < {d}u; j++) {{
        \\                const float mc = as_type<float>(
    , .{ bar_meta, m });
    try metaAt.emit(c, "j");
    try c.w(
        \\);
        \\                threadgroup half4* c4 = (threadgroup half4*)costs + (j * 2u + curr) * {d}u;
        \\                for (uint e4 = tid; e4 < sc_len4; e4 += {d}u) {{
        \\                    const float4 fv = float4(c4[e4]);
        \\                    c4[e4] = half4(select(fv - mc, float4(INF), fv >= INF));
        \\                }}
        \\            }}
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        }}
        \\        const uint sub0 = (blk == 0u) ? 1u : 0u;
        \\        for (uint sub = sub0; sub < 64u; sub++) {{
        \\            const uint pi = blk * 64u + sub;
        \\            const uint prev_buf = curr;
        \\            curr = 1u - curr;
        \\            
    , .{ sm / 4, threads });
    for (0..m) |j| try c.w("const float2 raw_t_{d} = in_base[{d}u + pi]; const float2 t_{d} = select(clamp(raw_t_{d}, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t_{d}) || isinf(raw_t_{d})); ", .{ j, j * pair_search.pairs, j, j, j, j });
    try c.w("\n            switch (VAR[pi & 7u]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        try c.w("            case {d}: {{", .{vi});
        try c.stepBodyEx(vv[0], vv[1], false, n > 30);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\            }}
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        }}
        \\    }}
        \\    if ((tid >> 5u) < {d}u) {{
        \\        const uint j = tid >> 5u;
        \\        const uint lane = tid & 31u;
        \\        const uint s_last4 = 1u << (14u - uint(KST[{d}u]));
        \\        float lmin = INF;
        \\        const threadgroup half4* c4 = (const threadgroup half4*)costs + (j * 2u + curr) * {d}u;
        \\        for (uint e4 = lane; e4 < s_last4; e4 += 32u) {{
        \\            const half4 hv = c4[e4];
        \\            lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
        \\        }}
        \\        const float sv = simd_min(lmin);
        \\        if (lane == 0u) q_tiles[grp * {d}u + j] = shift_acc + sv;
        \\    }}
        \\
    , .{ m, nsteps & 7, sm / 4, m });
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Both weights of every codeword as one half2 (low = the even weight), as u32: the table the high rates read.
pub fn decodeTableWords(allocator: std.mem.Allocator, rate: format.Rate, mode: pair_search.Pair1I8Aware) ![]u32 {
    return decodeTableWordsFor(allocator, rate, .{ .codebook = .pair1, .window = .w16 }, mode);
}

pub fn decodeTableWordsFor(allocator: std.mem.Allocator, rate: format.Rate, dec: format.Decode, mode: pair_search.Pair1I8Aware) ![]u32 {
    const p = dec.pairForRate(rate) orelse return error.RateUnsupported;
    const objective = pair_search.Objective.initDecode(rate, dec, mode);
    const words = try allocator.alloc(u32, @as(usize, 1) << @intCast(dec.window.effectiveForRate(rate).bits()));
    for (words, 0..) |*v, cw| {
        const h = objective.weights(format.decodePair(@intCast(cw), p));
        v.* = @as(u32, h[0]) | (@as(u32, h[1]) << 16);
    }
    return words;
}

// ============================================================================
// Lever 2: Polar Quantile 24x24 Sphere-Pruned Viterbi + FP-WAVA (n = 48..64)
// ============================================================================

pub const sphere_min_n: u32 = 48;
pub const sphere_max_n: u32 = 64;
pub const sphere_num_rates: usize = (sphere_max_n - sphere_min_n) / 2 + 1;
pub const sphere_grid_g: u32 = 24;
pub const sphere_num_cells: u32 = sphere_grid_g * sphere_grid_g;
pub const sphere_tiles_tg: u32 = 4;
pub const sphere_threads: u32 = sphere_tiles_tg * 32; // 1 simdgroup (32 threads) per tile, 0 TG barriers
pub const sphere_scatter_k: u32 = 2048;
pub const sphere_pull_m6: u32 = 8;
pub const sphere_pull_m7: u32 = 10;
pub const sphere_pull_m8: u32 = 14;

pub fn spherePullM(kn: u8) u32 {
    return switch (kn) {
        6 => sphere_pull_m6,
        7 => sphere_pull_m7,
        else => sphere_pull_m8,
    };
}

pub fn sphereEligible(n: u32) bool {
    return n >= sphere_min_n and n <= sphere_max_n and n % 2 == 0 and format.pair1Pair(.{ .n = n }) != null;
}

pub fn sphereUsesScatter(n: u32) bool {
    return n == 64;
}

pub fn sphereSm(n: u32) u32 {
    const ks = pair_search.ksteps(.{ .n = n });
    return @as(u32, 1) << @intCast(16 - std.mem.min(u8, &ks));
}

pub const PolarGrid = struct {
    w0: []f32,
    w1: []f32,
    radial_bounds: [sphere_grid_g + 1]f32,
    cx: [sphere_num_cells]f32,
    cy: [sphere_num_cells]f32,

    pub fn init(allocator: std.mem.Allocator, rate: format.Rate, mode: pair_search.Pair1I8Aware) !PolarGrid {
        const p = format.pair1Pair(rate) orelse return error.RateUnsupported;
        const objective = pair_search.Objective.init(rate, mode);
        const w0 = try allocator.alloc(f32, 1 << 16);
        errdefer allocator.free(w0);
        const w1 = try allocator.alloc(f32, 1 << 16);
        errdefer allocator.free(w1);
        const sr = try allocator.alloc(f32, 1 << 16);
        defer allocator.free(sr);
        for (0..1 << 16) |cw| {
            const h = objective.weights(format.decodePair(@intCast(cw), p));
            w0[cw] = format.f16BitsToF32(h[0]);
            w1[cw] = format.f16BitsToF32(h[1]);
            sr[cw] = @sqrt(w0[cw] * w0[cw] + w1[cw] * w1[cw]);
        }
        std.mem.sortUnstable(f32, sr, {}, std.sort.asc(f32));
        var radial_bounds: [sphere_grid_g + 1]f32 = undefined;
        for (0..sphere_grid_g + 1) |i| {
            radial_bounds[i] = sr[@min(i * 65536 / sphere_grid_g, 65535)];
        }
        var sx: [sphere_num_cells]f64 = @splat(0);
        var sy: [sphere_num_cells]f64 = @splat(0);
        var cnt: [sphere_num_cells]u32 = @splat(0);
        for (0..1 << 16) |cw| {
            const r = @sqrt(w0[cw] * w0[cw] + w1[cw] * w1[cw]);
            var lo: u32 = 0;
            var hi: u32 = sphere_grid_g - 1;
            while (lo < hi) {
                const mid = (lo + hi) >> 1;
                if (r > radial_bounds[mid + 1]) lo = mid + 1 else hi = mid;
            }
            var ang = std.math.atan2(w1[cw], w0[cw]);
            if (ang < 0.0) ang += 6.283185307;
            const ia_raw: u32 = @intFromFloat(@max(ang, 0.0) * (@as(f32, @floatFromInt(sphere_grid_g)) * 0.159154943));
            const ia = @min(ia_raw, sphere_grid_g - 1);
            const c = lo * sphere_grid_g + ia;
            sx[c] += w0[cw];
            sy[c] += w1[cw];
            cnt[c] += 1;
        }
        var cx: [sphere_num_cells]f32 = undefined;
        var cy: [sphere_num_cells]f32 = undefined;
        for (0..sphere_num_cells) |c| {
            if (cnt[c] > 0) {
                cx[c] = @floatCast(sx[c] / @as(f64, @floatFromInt(cnt[c])));
                cy[c] = @floatCast(sy[c] / @as(f64, @floatFromInt(cnt[c])));
            } else {
                const ir = c / sphere_grid_g;
                const ia = c % sphere_grid_g;
                const rm: f32 = 0.5 * (radial_bounds[ir] + radial_bounds[ir + 1]);
                const am: f32 = (@as(f32, @floatFromInt(ia)) + 0.5) / @as(f32, @floatFromInt(sphere_grid_g)) * 6.283185307;
                cx[c] = rm * @cos(am);
                cy[c] = rm * @sin(am);
            }
        }
        return .{ .w0 = w0, .w1 = w1, .radial_bounds = radial_bounds, .cx = cx, .cy = cy };
    }

    pub fn deinit(self: *PolarGrid, allocator: std.mem.Allocator) void {
        allocator.free(self.w0);
        allocator.free(self.w1);
    }
};

const DistCw = struct { d: f32, cw: u16 };

fn distCwLt(_: void, a: DistCw, b: DistCw) bool {
    return a.d < b.d or (a.d == b.d and a.cw < b.cw);
}

fn nthElementDistCw(items: []DistCw, nth: usize) void {
    var lo: usize = 0;
    var hi: usize = items.len;
    while (hi - lo > 1) {
        const mid = lo + (hi - lo) / 2;
        const pivot = items[mid];
        items[mid] = items[hi - 1];
        items[hi - 1] = pivot;
        var store = lo;
        for (lo..hi - 1) |i| {
            if (distCwLt({}, items[i], pivot)) {
                const tmp = items[store];
                items[store] = items[i];
                items[i] = tmp;
                store += 1;
            }
        }
        items[hi - 1] = items[store];
        items[store] = pivot;
        if (store == nth) return;
        if (store < nth) lo = store + 1 else hi = store;
    }
}

/// Builds the `[576, K]` u16 spatial top-K codeword table for Polar 24x24 scatter-side Viterbi (`n = 64`).
pub fn buildSphereScatterTable(allocator: std.mem.Allocator, grid: *const PolarGrid, k_cand: u32) ![]u16 {
    const out = try allocator.alloc(u16, @as(usize, sphere_num_cells) * k_cand);
    errdefer allocator.free(out);
    const n_threads = @min(@max(@as(usize, 1), std.Thread.getCpuCount() catch 4), 8);
    const Worker = struct {
        grid: *const PolarGrid,
        out: []u16,
        k_cand: u32,
        n_threads: usize,
        failed: std.atomic.Value(bool),

        fn run(self: *@This(), tid: usize) void {
            const buf = std.heap.page_allocator.alloc(DistCw, 1 << 16) catch {
                self.failed.store(true, .release);
                return;
            };
            defer std.heap.page_allocator.free(buf);
            var c: usize = tid;
            while (c < sphere_num_cells) : (c += self.n_threads) {
                const mx = self.grid.cx[c];
                const my = self.grid.cy[c];
                for (0..1 << 16) |cw| {
                    const dx = self.grid.w0[cw] - mx;
                    const dy = self.grid.w1[cw] - my;
                    buf[cw] = .{ .d = dx * dx + dy * dy, .cw = @intCast(cw) };
                }
                nthElementDistCw(buf, self.k_cand);
                std.mem.sortUnstable(DistCw, buf[0..self.k_cand], {}, distCwLt);
                const dst = self.out[c * self.k_cand ..][0..self.k_cand];
                for (dst, buf[0..self.k_cand]) |*d_cw, item| d_cw.* = item.cw;
            }
        }
    };
    var w = Worker{ .grid = grid, .out = out, .k_cand = k_cand, .n_threads = n_threads, .failed = .init(false) };
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..n_threads) |tid| {
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{ &w, tid }) catch {
            w.run(tid);
            continue;
        };
        spawned += 1;
    }
    w.run(0);
    for (threads[0..spawned]) |th| th.join();
    if (w.failed.load(.acquire)) return error.OutOfMemory;
    return out;
}

/// Builds the coalesced SOA `[576, M, 2^(16-kn)]` u8 pull-side per-state spatial top-M table.
/// Supports all W16 pull rates `n = 48..62` (`k_lo = 6` with `sm = 1024` or `k_lo = 7` with `sm = 512`),
/// concatenating `k_lo` and (when fractional) `k_hi = k_lo + 1` into one contiguous buffer.
pub fn buildSpherePullTables(allocator: std.mem.Allocator, grid: *const PolarGrid, n: u32) ![]u8 {
    if (n < sphere_min_n or n > 62 or n % 2 != 0) return error.RateUnsupported;
    const ks = pair_search.ksteps(.{ .n = n });
    const k_lo: u5 = @intCast(std.mem.min(u8, &ks));
    const k_hi: u5 = @intCast(std.mem.max(u8, &ks));
    const edges_lo: usize = @as(usize, 1) << (16 - k_lo);
    const edges_hi: usize = @as(usize, 1) << (16 - k_hi);
    const m_lo: u32 = spherePullM(k_lo);
    const m_hi: u32 = spherePullM(k_hi);
    const sz_lo: usize = @as(usize, sphere_num_cells) * m_lo * edges_lo;
    const sz_hi: usize = if (k_hi > k_lo) @as(usize, sphere_num_cells) * m_hi * edges_hi else 0;
    const out = try allocator.alloc(u8, sz_lo + sz_hi);
    errdefer allocator.free(out);

    const fillPull = struct {
        fn build(g: *const PolarGrid, dst_all: []u8, kn: u5, m_keep: u32) void {
            const sb: u5 = 16 - kn;
            const edges: usize = @as(usize, 1) << sb;
            const kk: usize = @as(usize, 1) << kn;
            const n_threads = @min(@max(@as(usize, 1), std.Thread.getCpuCount() catch 4), 8);
            const W = struct {
                grid: *const PolarGrid,
                dst_all: []u8,
                sb: u5,
                edges: usize,
                kk: usize,
                m_keep: usize,
                n_threads: usize,

                fn run(self: *@This(), tid: usize) void {
                    var best_d: [16]f32 = undefined;
                    var best_a: [16]u8 = undefined;
                    var c: usize = tid;
                    while (c < sphere_num_cells) : (c += self.n_threads) {
                        const mx = self.grid.cx[c];
                        const my = self.grid.cy[c];
                        const base = self.dst_all[c * self.m_keep * self.edges ..];
                        for (0..self.edges) |e| {
                            var filled: usize = 0;
                            for (0..self.kk) |a| {
                                const cw = (a << self.sb) | e;
                                const dx = self.grid.w0[cw] - mx;
                                const dy = self.grid.w1[cw] - my;
                                const dist = dx * dx + dy * dy;
                                if (filled < self.m_keep) {
                                    var pos = filled;
                                    while (pos > 0 and dist < best_d[pos - 1]) : (pos -= 1) {
                                        best_d[pos] = best_d[pos - 1];
                                        best_a[pos] = best_a[pos - 1];
                                    }
                                    best_d[pos] = dist;
                                    best_a[pos] = @intCast(a);
                                    filled += 1;
                                } else if (dist < best_d[self.m_keep - 1]) {
                                    var pos = self.m_keep - 1;
                                    while (pos > 0 and dist < best_d[pos - 1]) : (pos -= 1) {
                                        best_d[pos] = best_d[pos - 1];
                                        best_a[pos] = best_a[pos - 1];
                                    }
                                    best_d[pos] = dist;
                                    best_a[pos] = @intCast(a);
                                }
                            }
                            for (0..self.m_keep) |i| base[i * self.edges + e] = best_a[i];
                        }
                    }
                }
            };
            var w = W{ .grid = g, .dst_all = dst_all, .sb = sb, .edges = edges, .kk = kk, .m_keep = m_keep, .n_threads = n_threads };
            var threads: [8]std.Thread = undefined;
            var spawned: usize = 0;
            for (1..n_threads) |tid| {
                threads[spawned] = std.Thread.spawn(.{}, W.run, .{ &w, tid }) catch {
                    w.run(tid);
                    continue;
                };
                spawned += 1;
            }
            w.run(0);
            for (threads[0..spawned]) |th| th.join();
        }
    };

    fillPull.build(grid, out[0..sz_lo], k_lo, m_lo);
    if (k_hi > k_lo) fillPull.build(grid, out[sz_lo..], k_hi, m_hi);
    return out;
}

const polar_cell_msl =
    \\static inline uint polar_cell(float2 t, const device float* radial_bounds) {
    \\    const float2 s = select(t, float2(0.0f), isnan(t) || isinf(t));
    \\    const float r = sqrt(fma(s.y, s.y, s.x * s.x));
    \\    // Strict rank over 23 radial cuts. The last two comparisons cover a remainder of 0..2.
    \\    uint lo = (r > radial_bounds[12u]) ? 12u : 0u;
    \\    lo += (r > radial_bounds[lo + 6u]) ? 6u : 0u;
    \\    lo += (r > radial_bounds[lo + 3u]) ? 3u : 0u;
    \\    lo += (r > radial_bounds[lo + 1u]) ? 1u : 0u;
    \\    lo += (r > radial_bounds[lo + 1u]) ? 1u : 0u;
    \\    float ang = atan2(s.y, s.x);
    \\    if (ang < 0.0f) ang += 6.283185307f;
    \\    const uint ia = min(uint(max(ang, 0.0f) * (24.0f * 0.159154943f)), 23u);
    \\    return lo * 24u + ia;
    \\}
    \\
;

pub fn sphereHeader(allocator: std.mem.Allocator, n: u32) ![:0]u8 {
    const base_hdr = try header(allocator, n);
    defer allocator.free(base_hdr);
    return std.fmt.allocPrintSentinel(allocator, "{s}{s}", .{ base_hdr, polar_cell_msl }, 0);
}

/// 1-simdgroup/tile (4 tiles/TG, 128 threads, ZERO `threadgroup_barrier`) Polar 24x24 Scatter
/// Sphere-Pruned Viterbi + `FP-WAVA` for `n = 64` (`K = 2048`, `N_s = 256`).
/// Non-closing, dead-state, or extreme-outlier (`|t| > 56` / `NaN` / `Inf`) tiles are pushed to
/// `fail_meta` (`buffer(6)`) and resolved by exact dense `fallbackPinnedSource`.
pub fn sphereScatterWavaSource(allocator: std.mem.Allocator, n: u32, warm_steps: u32) ![:0]u8 {
    if (n != 64 or warm_steps == 0 or warm_steps > 127) return error.RateUnsupported;
    const p = format.pair1Pair(.{ .n = n }) orelse return error.RateUnsupported;
    const roll: u32 = (@as(u32, pair_search.pairs) - warm_steps) & 127;
    return std.fmt.allocPrintSentinel(allocator,
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint j = tid >> 5u;
        \\    const uint lane = tid & 31u;
        \\    const uint tile = threadgroup_position_in_grid.x * {d}u + j;
        \\    const device float2* in_t = (const device float2*)(tiles + ulong(tile) * 256ul);
        \\    const device ushort* cell_topk = (const device ushort*)dq_tab;
        \\    const device float* radial_bounds = (const device float*)temp_costs;
        \\    device uchar* back = (device uchar*)temp_edges + ulong(tile) * 128u * 256u;
        \\    threadgroup atomic_uint tg_curr[{d}u];
        \\    threadgroup half tg_prev[{d}u];
        \\    threadgroup atomic_uint* my_curr = tg_curr + j * 256u;
        \\    threadgroup half* my_prev = tg_prev + j * 256u;
        \\    constexpr uint EMPTY = 0x7C000000u;
        \\    constexpr float INF = 65504.0f;
        \\    bool tile_dead = false;
        \\    for (uint step = 0u; step < {d}u; step++) {{
        \\        const uint pi = (step + {d}u) & 127u;
        \\        const float2 t = in_t[pi];
        \\        if (isnan(t.x) || isnan(t.y) || isinf(t.x) || isinf(t.y) || fabs(t.x) > 56.0f || fabs(t.y) > 56.0f) tile_dead = true;
        \\        for (uint e = lane; e < 256u; e += 32u) atomic_store_explicit(&my_curr[e], EMPTY, memory_order_relaxed);
        \\        const uint cell = simd_broadcast_first(lane == 0u ? polar_cell(t, radial_bounds) : 0u);
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        const device ushort* cands = cell_topk + ulong(cell) * {d}u;
        \\        for (uint i = lane; i < {d}u; i += 32u) {{
        \\            const uint cw = uint(cands[i]);
        \\            const float pv = (step == 0u) ? 0.0f : float(my_prev[cw >> 8u]);
        \\            if (pv < INF) {{
        \\                const float2 v = pair_dec_pm(cw * 0x{x}u, {d}u, 0x{x}u, 0x{x}u);
        \\                const float2 d = v - t;
        \\                const float err = min(fma(d.y, d.y, fma(d.x, d.x, pv)), INF);
        \\                const uint pk = (uint(as_type<ushort>(half(err))) << 16u) | (cw >> 8u);
        \\                atomic_fetch_min_explicit(&my_curr[cw & 255u], pk, memory_order_relaxed);
        \\            }}
        \\        }}
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        float lmin = INF;
        \\        for (uint e = lane; e < 256u; e += 32u) {{
        \\            const uint pk = atomic_load_explicit(&my_curr[e], memory_order_relaxed);
        \\            const float cv = (pk >= EMPTY) ? INF : float(as_type<half>(ushort(pk >> 16u)));
        \\            if (cv < lmin) lmin = cv;
        \\        }}
        \\        const float mc = simd_min(lmin);
        \\        if (mc >= INF) tile_dead = true;
        \\        const float sub = (mc < INF) ? mc : 0.0f;
        \\        const bool keep = (step >= {d}u);
        \\        for (uint e = lane; e < 256u; e += 32u) {{
        \\            const uint pk = atomic_load_explicit(&my_curr[e], memory_order_relaxed);
        \\            const float cost = (pk >= EMPTY) ? INF : float(as_type<half>(ushort(pk >> 16u)));
        \\            const float cv = cost >= INF ? INF : cost - sub;
        \\            my_prev[e] = half(cv);
        \\            if (keep) back[ulong(pi) * 256u + e] = uchar(pk & 0xFFu);
        \\        }}
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\    float lb = INF; uint li = 0xFFFFFFFFu;
        \\    for (uint e = lane; e < 256u; e += 32u) {{
        \\        const float v = float(my_prev[e]);
        \\        if (v < lb) {{ lb = v; li = e; }}
        \\    }}
        \\    const float sv0 = simd_min(lb);
        \\    const uint si0 = simd_min(lb == sv0 ? li : 0xFFFFFFFFu);
        \\    if (sv0 >= INF) tile_dead = true;
        \\    // Alias sh_cw[128] + sh_saved[128] into dead my_curr (256 u32 = 512 u16), keeping my_prev intact.
        \\    threadgroup ushort* sh_cw = (threadgroup ushort*)my_curr;
        \\    threadgroup ushort* sh_saved = sh_cw + 128u;
        \\    uint closed_u = 0u;
        \\    uint o0_out = 0u;
        \\    if (lane == 0u && !tile_dead) {{
        \\        uint cur_start = (si0 == 0xFFFFFFFFu) ? 0u : si0;
        \\        uint o0 = 0u;
        \\        bool closed = false;
        \\        for (uint hop = 1u; hop <= 3u; hop++) {{
        \\            if (float(my_prev[cur_start]) >= INF) break;
        \\            uint edge = cur_start;
        \\            bool merged = false;
        \\            for (int pi = 127; pi >= 0; pi--) {{
        \\                if (hop == 2u && edge == uint(sh_saved[uint(pi)])) {{
        \\                    merged = true;
        \\                    break;
        \\                }}
        \\                const uint cw = (uint(back[ulong(pi) * 256u + edge]) << 8u) | edge;
        \\                if (hop == 1u) sh_saved[uint(pi)] = ushort(edge);
        \\                sh_cw[uint(pi)] = ushort(cw);
        \\                edge = cw >> 8u;
        \\            }}
        \\            if (hop == 1u) o0 = edge;
        \\            if (merged || edge == cur_start) {{
        \\                closed = true;
        \\                break;
        \\            }}
        \\            cur_start = edge;
        \\        }}
        \\        closed_u = closed ? 1u : 0u;
        \\        o0_out = o0;
        \\    }}
        \\    const uint ok = simd_broadcast_first(closed_u);
        \\    if (ok != 0u) {{
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        for (uint pi = lane; pi < 128u; pi += 32u) {{
        \\            const uint cw = uint(sh_cw[pi]);
        \\            indices[ulong(tile) * 128ul + pi] = ushort(cw);
        \\            ((device float2*)q_tiles)[ulong(tile) * 128ul + pi] = pair_dec_pm(cw * 0x{x}u, {d}u, 0x{x}u, 0x{x}u);
        \\        }}
        \\    }} else if (lane == 0u) {{
        \\        const uint idx = atomic_fetch_add_explicit(fail_meta, 1u, memory_order_relaxed);
        \\        ((device uint*)fail_meta)[1u + ulong(idx) * 2ul] = tile;
        \\        ((device uint*)fail_meta)[2u + ulong(idx) * 2ul] = tile_dead ? 0u : o0_out;
        \\    }}
        \\
    , .{
        sphere_tiles_tg,
        sphere_tiles_tg * 256,
        sphere_tiles_tg * 256,
        warm_steps + pair_search.pairs,
        roll,
        sphere_scatter_k,
        sphere_scatter_k,
        p.mult,
        p.rot,
        p.mask0,
        p.mask1,
        warm_steps,
        p.mult,
        p.rot,
        p.mask0,
        p.mask1,
    }, 0);
}

/// Zero-traceback, zero-`temp_back` Polar 24x24 Scatter `scale128` kernel for `n = 64`.
/// Writes one `float` tile SSE per tile to `q_tiles[tile]` (`buffer(2)`).
pub fn sphereScatterScaleSource(allocator: std.mem.Allocator, n: u32) ![:0]u8 {
    if (n != 64) return error.RateUnsupported;
    const p = format.pair1Pair(.{ .n = n }) orelse return error.RateUnsupported;
    return std.fmt.allocPrintSentinel(allocator,
        \\    (void)indices; (void)temp_edges;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint j = tid >> 5u;
        \\    const uint lane = tid & 31u;
        \\    const uint tile = threadgroup_position_in_grid.x * {d}u + j;
        \\    const device float2* in_t = (const device float2*)(tiles + tile * 256u);
        \\    const device ushort* cell_topk = (const device ushort*)dq_tab;
        \\    const device float* radial_bounds = (const device float*)temp_costs;
        \\    threadgroup atomic_uint tg_curr[{d}u];
        \\    threadgroup half tg_prev[{d}u];
        \\    threadgroup atomic_uint* my_curr = tg_curr + j * 256u;
        \\    threadgroup half* my_prev = tg_prev + j * 256u;
        \\    constexpr uint EMPTY = 0x7C000000u;
        \\    constexpr float INF = 65504.0f;
        \\    float shift_acc = 0.0f;
        \\    for (uint pi = 0u; pi < 128u; pi++) {{
        \\        const float2 raw_t = in_t[pi];
        \\        const float2 t = select(clamp(raw_t, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t) || isinf(raw_t));
        \\        for (uint e = lane; e < 256u; e += 32u) atomic_store_explicit(&my_curr[e], EMPTY, memory_order_relaxed);
        \\        const uint cell = simd_broadcast_first(lane == 0u ? polar_cell(t, radial_bounds) : 0u);
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        const device ushort* cands = cell_topk + ulong(cell) * {d}u;
        \\        for (uint i = lane; i < {d}u; i += 32u) {{
        \\            const uint cw = uint(cands[i]);
        \\            const float pv = (pi == 0u) ? 0.0f : float(my_prev[cw >> 8u]);
        \\            if (pv < INF) {{
        \\                const float2 v = pair_dec_pm(cw * 0x{x}u, {d}u, 0x{x}u, 0x{x}u);
        \\                const float2 d = v - t;
        \\                const float err = min(fma(d.y, d.y, fma(d.x, d.x, pv)), INF);
        \\                const uint pk = (uint(as_type<ushort>(half(err))) << 16u) | (cw >> 8u);
        \\                atomic_fetch_min_explicit(&my_curr[cw & 255u], pk, memory_order_relaxed);
        \\            }}
        \\        }}
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        float lmin = INF;
        \\        for (uint e = lane; e < 256u; e += 32u) {{
        \\            const uint pk = atomic_load_explicit(&my_curr[e], memory_order_relaxed);
        \\            const float cv = (pk >= EMPTY) ? INF : float(as_type<half>(ushort(pk >> 16u)));
        \\            if (cv < lmin) lmin = cv;
        \\        }}
        \\        const float mc = simd_min(lmin);
        \\        const float sub = (mc < INF) ? mc : 0.0f;
        \\        if (lane == 0u) shift_acc += mc;
        \\        for (uint e = lane; e < 256u; e += 32u) {{
        \\            const uint pk = atomic_load_explicit(&my_curr[e], memory_order_relaxed);
        \\            const float cost = (pk >= EMPTY) ? INF : float(as_type<half>(ushort(pk >> 16u)));
        \\            const float cv = cost >= INF ? INF : cost - sub;
        \\            my_prev[e] = half(cv);
        \\        }}
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    if (lane == 0u) q_tiles[tile] = shift_acc;
        \\
    , .{
        sphere_tiles_tg,
        sphere_tiles_tg * 256,
        sphere_tiles_tg * 256,
        sphere_scatter_k,
        sphere_scatter_k,
        p.mult,
        p.rot,
        p.mask0,
        p.mask1,
    }, 0);
}

/// 1-simdgroup/tile (4 tiles/TG, 128 threads, ZERO `threadgroup_barrier`, ZERO atomics, 0% dead states)
/// Polar 24x24 Pull-Side SOA Sphere-Pruned Viterbi + `FP-WAVA` + free every-step renorm for `n = 48..62`.
pub fn spherePullWavaSource(allocator: std.mem.Allocator, n: u32, warm_steps: u32) ![:0]u8 {
    if (n < sphere_min_n or n > 62 or n % 2 != 0 or warm_steps == 0 or warm_steps > 127) return error.RateUnsupported;
    const p = format.pair1Pair(.{ .n = n }) orelse return error.RateUnsupported;
    const ks = pair_search.ksteps(.{ .n = n });
    const k_lo: u8 = std.mem.min(u8, &ks);
    const k_hi: u8 = std.mem.max(u8, &ks);
    const sm: u32 = @as(u32, 1) << @intCast(16 - k_lo);
    const edges_hi: u32 = @as(u32, 1) << @intCast(16 - k_hi);
    const m_lo: u32 = spherePullM(k_lo);
    const m_hi: u32 = spherePullM(k_hi);
    const s0_len: u32 = @as(u32, 1) << @intCast(16 - ks[0]);
    const roll: u32 = (@as(u32, pair_search.pairs) - warm_steps) & 127;
    const alt_off: u64 = @as(u64, sphere_num_cells) * m_lo * sm;
    return std.fmt.allocPrintSentinel(allocator,
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint j = tid >> 5u;
        \\    const uint lane = tid & 31u;
        \\    const uint tile = threadgroup_position_in_grid.x * {d}u + j;
        \\    const device float2* in_t = (const device float2*)(tiles + ulong(tile) * 256ul);
        \\    const device uchar* top_a = (const device uchar*)dq_tab;
        \\    const device float* radial_bounds = (const device float*)temp_costs;
        \\    device uchar* back = (device uchar*)temp_edges + ulong(tile) * 128ul * {d}ul;
        \\    threadgroup half tg_costs[{d}u];
        \\    threadgroup half* my_costs = tg_costs + j * {d}u;
        \\    constexpr float INF = 65504.0f;
        \\    bool tile_dead = false;
        \\    uint curr = 0u;
        \\    float prev_min = 0.0f;
        \\    for (uint step = 0u; step < {d}u; step++) {{
        \\        const uint pi = (step + {d}u) & 127u;
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        const uint kc = uint(KST[pi & 7u]);
        \\        const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\        const uint sb = 16u - kn;
        \\        const uint edges = 1u << sb;
        \\        const float2 t = in_t[pi];
        \\        if (isnan(t.x) || isnan(t.y) || isinf(t.x) || isinf(t.y) || fabs(t.x) > 56.0f || fabs(t.y) > 56.0f) tile_dead = true;
        \\        const bool keep = (step >= {d}u);
        \\        const uint cell = simd_broadcast_first(lane == 0u ? polar_cell(t, radial_bounds) : 0u);
        \\        const uint m_keep = (kn == {d}u) ? {d}u : {d}u;
        \\        const device uchar* tab = (kn == {d}u)
        \\            ? (top_a + ulong(cell) * ({d}u * {d}u))
        \\            : (top_a + {d}ul + ulong(cell) * ({d}u * {d}u));
        \\        threadgroup half* c_prev = my_costs + prev_buf * {d}u;
        \\        threadgroup half* c_curr = my_costs + curr * {d}u;
        \\        const float pmin = (step == 0u) ? 0.0f : prev_min;
        \\        float lmin = INF;
        \\        for (uint e = lane; e < edges; e += 32u) {{
        \\            float best = INF;
        \\            uchar bf = 0u;
        \\            for (uint i = 0u; i < m_keep; i++) {{
        \\                const uint a = uint(tab[i * edges + e]);
        \\                const uint cw = (a << sb) | e;
        \\                const float pv_raw = (step == 0u) ? 0.0f : float(c_prev[cw >> kc]);
        \\                if (pv_raw >= INF) continue;
        \\                const float pv = fmax(0.0f, pv_raw - pmin);
        \\                const float2 v = pair_dec_pm(cw * 0x{x}u, {d}u, 0x{x}u, 0x{x}u);
        \\                const float2 d = v - t;
        \\                const float err = fma(d.y, d.y, fma(d.x, d.x, pv));
        \\                if (err < best) {{ best = err; bf = uchar(a); }}
        \\            }}
        \\            const half bh = half(min(best, INF));
        \\            c_curr[e] = bh;
        \\            lmin = fmin(lmin, float(bh));
        \\            if (keep) back[ulong(pi) * {d}ul + e] = bf;
        \\        }}
        \\        const float smn = simd_min(lmin);
        \\        if (smn >= INF) tile_dead = true;
        \\        prev_min = (smn < INF) ? smn : 0.0f;
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\    threadgroup half* c_end = my_costs + curr * {d}u;
        \\    float lb = INF; uint li = 0xFFFFFFFFu;
        \\    for (uint e = lane; e < {d}u; e += 32u) {{
        \\        const float v = float(c_end[e]);
        \\        if (v < lb) {{ lb = v; li = e; }}
        \\    }}
        \\    const float sv0 = simd_min(lb);
        \\    const uint si0 = simd_min(lb == sv0 ? li : 0xFFFFFFFFu);
        \\    if (sv0 >= INF) tile_dead = true;
        \\    // Alias sh_cw[128] + sh_saved[128] into the dead ping-pong buffer (sm u16 >= 512 u16 >= 256 u16).
        \\    threadgroup ushort* sh_cw = (threadgroup ushort*)(my_costs + (1u - curr) * {d}u);
        \\    threadgroup ushort* sh_saved = sh_cw + 128u;
        \\    uint closed_u = 0u;
        \\    uint o0_out = 0u;
        \\    if (lane == 0u && !tile_dead) {{
        \\        uint cur_start = (si0 == 0xFFFFFFFFu) ? 0u : si0;
        \\        uint o0 = 0u;
        \\        bool closed = false;
        \\        for (uint hop = 1u; hop <= 3u; hop++) {{
        \\            if (float(c_end[cur_start]) >= INF) break;
        \\            uint edge = cur_start;
        \\            bool merged = false;
        \\            for (int pi = 127; pi >= 0; pi--) {{
        \\                if (hop == 2u && edge == uint(sh_saved[uint(pi)])) {{
        \\                    merged = true;
        \\                    break;
        \\                }}
        \\                const uint kn = uint(KST[(pi + 1) & 7]);
        \\                const uint kc = uint(KST[pi & 7]);
        \\                const uint sb = 16u - kn;
        \\                const uint cw = (uint(back[ulong(pi) * {d}ul + edge]) << sb) | edge;
        \\                if (hop == 1u) sh_saved[uint(pi)] = ushort(edge);
        \\                sh_cw[uint(pi)] = ushort(cw);
        \\                edge = cw >> kc;
        \\            }}
        \\            if (hop == 1u) o0 = edge;
        \\            if (merged || edge == cur_start) {{
        \\                closed = true;
        \\                break;
        \\            }}
        \\            cur_start = edge;
        \\        }}
        \\        closed_u = closed ? 1u : 0u;
        \\        o0_out = o0;
        \\    }}
        \\    const uint ok = simd_broadcast_first(closed_u);
        \\    if (ok != 0u) {{
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        for (uint pi = lane; pi < 128u; pi += 32u) {{
        \\            const uint cw = uint(sh_cw[pi]);
        \\            indices[ulong(tile) * 128ul + pi] = ushort(cw);
        \\            ((device float2*)q_tiles)[ulong(tile) * 128ul + pi] = pair_dec_pm(cw * 0x{x}u, {d}u, 0x{x}u, 0x{x}u);
        \\        }}
        \\    }} else if (lane == 0u) {{
        \\        const uint idx = atomic_fetch_add_explicit(fail_meta, 1u, memory_order_relaxed);
        \\        ((device uint*)fail_meta)[1u + ulong(idx) * 2ul] = tile;
        \\        ((device uint*)fail_meta)[2u + ulong(idx) * 2ul] = tile_dead ? 0u : o0_out;
        \\    }}
        \\
    , .{
        sphere_tiles_tg,
        sm,
        sphere_tiles_tg * 2 * sm,
        2 * sm,
        warm_steps + pair_search.pairs,
        roll,
        warm_steps,
        k_lo,
        m_lo,
        m_hi,
        k_lo,
        m_lo,
        sm,
        alt_off,
        m_hi,
        edges_hi,
        sm,
        sm,
        p.mult,
        p.rot,
        p.mask0,
        p.mask1,
        sm,
        sm,
        s0_len,
        sm,
        sm,
        p.mult,
        p.rot,
        p.mask0,
        p.mask1,
    }, 0);
}

/// Zero-traceback, zero-`temp_back` Polar 24x24 Pull-SOA `scale128` kernel with free every-step renorm for `n = 48..62`.
pub fn spherePullScaleSource(allocator: std.mem.Allocator, n: u32) ![:0]u8 {
    if (n < sphere_min_n or n > 62 or n % 2 != 0) return error.RateUnsupported;
    const p = format.pair1Pair(.{ .n = n }) orelse return error.RateUnsupported;
    const ks = pair_search.ksteps(.{ .n = n });
    const k_lo: u8 = std.mem.min(u8, &ks);
    const k_hi: u8 = std.mem.max(u8, &ks);
    const sm: u32 = @as(u32, 1) << @intCast(16 - k_lo);
    const edges_hi: u32 = @as(u32, 1) << @intCast(16 - k_hi);
    const m_lo: u32 = spherePullM(k_lo);
    const m_hi: u32 = spherePullM(k_hi);
    const alt_off: u64 = @as(u64, sphere_num_cells) * m_lo * sm;
    return std.fmt.allocPrintSentinel(allocator,
        \\    (void)indices; (void)temp_edges;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint j = tid >> 5u;
        \\    const uint lane = tid & 31u;
        \\    const uint tile = threadgroup_position_in_grid.x * {d}u + j;
        \\    const device float2* in_t = (const device float2*)(tiles + tile * 256u);
        \\    const device uchar* top_a = (const device uchar*)dq_tab;
        \\    const device float* radial_bounds = (const device float*)temp_costs;
        \\    threadgroup half tg_costs[{d}u];
        \\    threadgroup half* my_costs = tg_costs + j * {d}u;
        \\    constexpr float INF = 65504.0f;
        \\    float shift_acc = 0.0f;
        \\    float prev_min = 0.0f;
        \\    uint curr = 0u;
        \\    for (uint pi = 0u; pi < 128u; pi++) {{
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        const uint kc = uint(KST[pi & 7u]);
        \\        const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\        const uint sb = 16u - kn;
        \\        const uint edges = 1u << sb;
        \\        const float2 raw_t = in_t[pi];
        \\        const float2 t = select(clamp(raw_t, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t) || isinf(raw_t));
        \\        const uint cell = simd_broadcast_first(lane == 0u ? polar_cell(t, radial_bounds) : 0u);
        \\        const uint m_keep = (kn == {d}u) ? {d}u : {d}u;
        \\        const device uchar* tab = (kn == {d}u)
        \\            ? (top_a + ulong(cell) * ({d}u * {d}u))
        \\            : (top_a + {d}ul + ulong(cell) * ({d}u * {d}u));
        \\        threadgroup half* c_prev = my_costs + prev_buf * {d}u;
        \\        threadgroup half* c_curr = my_costs + curr * {d}u;
        \\        const float pmin = (pi == 0u) ? 0.0f : prev_min;
        \\        if (pi > 0u && lane == 0u) shift_acc += pmin;
        \\        float lmin = INF;
        \\        for (uint e = lane; e < edges; e += 32u) {{
        \\            float best = INF;
        \\            for (uint i = 0u; i < m_keep; i++) {{
        \\                const uint a = uint(tab[i * edges + e]);
        \\                const uint cw = (a << sb) | e;
        \\                const float pv_raw = (pi == 0u) ? 0.0f : float(c_prev[cw >> kc]);
        \\                if (pv_raw >= INF) continue;
        \\                const float pv = fmax(0.0f, pv_raw - pmin);
        \\                const float2 v = pair_dec_pm(cw * 0x{x}u, {d}u, 0x{x}u, 0x{x}u);
        \\                const float2 d = v - t;
        \\                const float err = fma(d.y, d.y, fma(d.x, d.x, pv));
        \\                if (err < best) best = err;
        \\            }}
        \\            const half bh = half(min(best, INF));
        \\            c_curr[e] = bh;
        \\            lmin = fmin(lmin, float(bh));
        \\        }}
        \\        const float smn = simd_min(lmin);
        \\        prev_min = (smn < INF) ? smn : 0.0f;
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    if (lane == 0u) q_tiles[tile] = shift_acc + prev_min;
        \\
    , .{
        sphere_tiles_tg,
        sphere_tiles_tg * 2 * sm,
        2 * sm,
        k_lo,
        m_lo,
        m_hi,
        k_lo,
        m_lo,
        sm,
        alt_off,
        m_hi,
        edges_hi,
        sm,
        sm,
        p.mult,
        p.rot,
        p.mask0,
        p.mask1,
    }, 0);
}

pub const beam_threads: u32 = 128;
pub const beam_tail_len: u32 = 4;
pub const warp_beam_threads: u32 = 128;

/// Exact Lean-certified de Bruijn edge forgetting horizon `H_edge(16, n) = ceil(128 / n) - 1`:
/// 3 for n = 40..42, 2 for n = 44..62, and 1 for n = 64.
pub fn beamTailLen(n: u32) u32 {
    return (128 + n - 1) / n - 1;
}

pub fn warpBeamEligible(n: u32, beam: u32) bool {
    return warpBeamEligibleFor(n, beam, .{ .codebook = .pair1, .window = .w16 });
}

pub fn warpBeamEligibleFor(n: u32, beam: u32, dec: format.Decode) bool {
    if (beam != 16 and beam != 32 and beam != 64 and beam != 128) return false;
    const rate = format.Rate{ .n = n };
    const window = dec.window.effectiveForRate(rate);
    return (window == .w16 or window == .w18) and dec.pairForRate(rate) != null and (window == .w18 or !dec.needsDensePair(rate));
}

// At K3 and up the narrow beams spend enough time scoring candidates to
// benefit from the dense W18 table. Legacy rows share no cache slot with v2.
pub fn warpBeamUsesTable(rate: format.Rate, beam: u32, dec: format.Decode) bool {
    return rate.n >= 48 and beam <= 32 and dec.window.effectiveForRate(rate) == .w18 and dec.needsDensePair(rate);
}

pub fn warpBeamTiles(beam: u32) u32 {
    return switch (beam) {
        16 => 8,
        32 => 4,
        64 => 2,
        128 => 1,
        else => 1,
    };
}

/// Bitonic register-ALU PAIR1 beam kernel supporting B=16, 32, 64, 128 for PAIR1 W16 and W18:
/// - B=16: 2 tiles/simdgroup (8 tiles/TG), pure warp shuffles, zero TG RAM, zero barriers.
/// - B=32: 1 tile/simdgroup (4 tiles/TG), pure warp shuffles, zero TG RAM, zero barriers.
/// - B=64: 2 simdgroups/tile (2 tiles/TG), 1.5 KiB TG RAM for cross-warp bitonic stages only.
/// - B=128: 4 simdgroups/tile (1 tile/TG), 1.5 KiB TG RAM for cross-warp bitonic stages only.
/// Uses float32 re-centered costs, bitonic state deduplication (prevents clone collapse),
/// a 24-step wrap warmup,
/// and exact joint tail-biting closure into pin.
pub fn warpBeamSource(allocator: std.mem.Allocator, n: u32, beam: u32) ![:0]u8 {
    return warpBeamSourceDecode(allocator, n, beam, .{ .codebook = .pair1, .window = .w16 });
}

pub fn warpBeamSourceDecode(allocator: std.mem.Allocator, n: u32, beam: u32, dec: format.Decode) ![:0]u8 {
    if (!warpBeamEligibleFor(n, beam, dec)) return error.RateUnsupported;
    const window = dec.window.effectiveForRate(.{ .n = n });
    const wide = window == .w18;
    const p = dec.pairForRate(.{ .n = n }) orelse return error.RateUnsupported;
    const ks = pair_search.ksteps(.{ .n = n });
    const sb_pin: u32 = window.bits() - @as(u32, ks[0]);
    var tail_steps: u32 = 0;
    var total_tail_bits: u32 = 0;
    while (total_tail_bits < sb_pin) {
        tail_steps += 1;
        total_tail_bits += ks[(128 - tail_steps) & 7];
    }
    const free_end: u32 = 128 - tail_steps;
    const free_bits: u32 = total_tail_bits - sb_pin;
    const k_first: u32 = ks[free_end & 7];
    const fixed_first: u32 = k_first - free_bits;
    const n_free: u32 = @as(u32, 1) << @intCast(free_bits);
    const tiles_per_tg: u32 = warpBeamTiles(beam);
    const lane_shift: u32 = switch (beam) {
        16 => 4,
        32 => 5,
        64 => 6,
        128 => 7,
        else => unreachable,
    };
    const top4: u32 = 1;
    const lookup = warpBeamUsesTable(.{ .n = n }, beam, dec);
    const dev_bar: []const u8 = if (beam <= 32) "simdgroup_barrier(mem_flags::mem_device);" else "threadgroup_barrier(mem_flags::mem_device);";

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\    constexpr uint W = {d}u;
        \\    typedef {s} BeamWord;
        \\    typedef {s} Score;
        \\    typedef {s} Score2;
        \\    constexpr uint B = {d}u;
        \\    constexpr uint B_MASK = {d}u;
        \\    constexpr uint B_SHIFT = {d}u;
        \\    constexpr uint TILES_TG = {d}u;
        \\    constexpr uint USE_TOP4 = {d}u;
        \\    constexpr bool LOOKUP = {s};
        \\    constexpr uint PAIR_MULT = 0x{x}u;
        \\    constexpr uint PAIR_ROT = {d}u;
        \\    constexpr uint PAIR_M0 = 0x{x}u;
        \\    constexpr uint PAIR_M1 = 0x{x}u;
        \\    constexpr float INF_F = 1e30f;
        \\    constexpr uint FREE_END = {d}u;
        \\    constexpr uint SB_PIN = {d}u;
        \\    constexpr uint FIXED_FIRST = {d}u;
        \\    constexpr uint N_FREE = {d}u;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint sg_lane = tid & 31u;
        \\    const uint lane = tid & B_MASK;
        \\    const uint base_lane = sg_lane & ~B_MASK;
        \\    const uint tile_base_tid = tid & ~B_MASK;
        \\    const uint tile = threadgroup_position_in_grid.x * TILES_TG + (tid >> B_SHIFT);
        \\    const device float2* in_t = (const device float2*)(tiles + tile * 256u);
        \\    device BeamWord* hist_cw = (device BeamWord*)temp_edges + ulong(tile) * (128u * B);
        \\    device uchar* hist_par = (device uchar*)temp_costs + ulong(tile) * (128u * B);
        \\    (void)dq_tab;
        \\    threadgroup float tg_c[(B > 32u) ? 128u : 1u];
        \\    threadgroup uint tg_m[(B > 32u) ? 128u : 1u];
        \\    threadgroup uint tg_k[(B > 32u) ? 128u : 1u];
        \\
        \\    #define PAIR_DEC_F(P_VAL) (({{ \
        \\        const half4 _h = as_type<half4>(uint2((P_VAL) & PAIR_M0, rotate((P_VAL), PAIR_ROT) & PAIR_M1)); \
        \\        pair_score(_h.xz + _h.yw); \
        \\    }}))
        \\
        \\    #define BITONIC_SORT_F(C, M, ASC) \
        \\    do {{ \
        \\        for (uint bk = 2u; bk <= B; bk <<= 1u) {{ \
        \\            const bool up = (((lane & bk) == 0u) == (ASC)); \
        \\            for (uint bj = bk >> 1u; bj > 0u; bj >>= 1u) {{ \
        \\                float oc; \
        \\                uint om; \
        \\                if (bj < 32u) {{ \
        \\                    oc = simd_shuffle_xor(C, bj); \
        \\                    om = simd_shuffle_xor(M, bj); \
        \\                }} else {{ \
        \\                    tg_c[tid] = C; \
        \\                    tg_m[tid] = M; \
        \\                    threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\                    oc = tg_c[tid ^ bj]; \
        \\                    om = tg_m[tid ^ bj]; \
        \\                    threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\                }} \
        \\                const bool hi = (lane & bj) != 0u; \
        \\                const bool sw = up ? (hi ? (C < oc) : (C > oc)) : (hi ? (C > oc) : (C < oc)); \
        \\                if (sw) {{ C = oc; M = om; }} \
        \\            }} \
        \\        }} \
        \\    }} while (false)
        \\
        \\    #define BITONIC_MERGE_F(C, M, ASC) \
        \\    do {{ \
        \\        const bool up = (ASC); \
        \\        for (uint bj = B >> 1u; bj > 0u; bj >>= 1u) {{ \
        \\            float oc; \
        \\            uint om; \
        \\            if (bj < 32u) {{ \
        \\                oc = simd_shuffle_xor(C, bj); \
        \\                om = simd_shuffle_xor(M, bj); \
        \\            }} else {{ \
        \\                tg_c[tid] = C; \
        \\                tg_m[tid] = M; \
        \\                threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\                oc = tg_c[tid ^ bj]; \
        \\                om = tg_m[tid ^ bj]; \
        \\                threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\            }} \
        \\            const bool hi = (lane & bj) != 0u; \
        \\            const bool sw = up ? (hi ? (C < oc) : (C > oc)) : (hi ? (C > oc) : (C < oc)); \
        \\            if (sw) {{ C = oc; M = om; }} \
        \\        }} \
        \\    }} while (false)
        \\
        \\    #define TOPB_MERGE(CA, MA, CB, MB) \
        \\    do {{ \
        \\        BITONIC_SORT_F(CA, MA, true); \
        \\        BITONIC_SORT_F(CB, MB, false); \
        \\        if (CB < CA) {{ CA = CB; MA = MB; }} \
        \\    }} while (false)
        \\
        \\    #define TOPB_MERGE_BITONIC(CA, MA, CB, MB) \
        \\    do {{ \
        \\        BITONIC_MERGE_F(CA, MA, true); \
        \\        BITONIC_MERGE_F(CB, MB, false); \
        \\        if (CB < CA) {{ CA = CB; MA = MB; }} \
        \\    }} while (false)
        \\
        \\    #define DEDUP_B(C, M, SMASK) \
        \\    do {{ \
        \\        uint _k = ((C) < INF_F) ? ((M) & (SMASK)) : (0x10000u | lane); \
        \\        for (uint bk = 2u; bk <= B; bk <<= 1u) {{ \
        \\            const bool up = ((lane & bk) == 0u); \
        \\            for (uint bj = bk >> 1u; bj > 0u; bj >>= 1u) {{ \
        \\                uint ok; \
        \\                float oc; \
        \\                uint om; \
        \\                if (bj < 32u) {{ \
        \\                    ok = simd_shuffle_xor(_k, bj); \
        \\                    oc = simd_shuffle_xor(C, bj); \
        \\                    om = simd_shuffle_xor(M, bj); \
        \\                }} else {{ \
        \\                    tg_k[tid] = _k; \
        \\                    tg_c[tid] = C; \
        \\                    tg_m[tid] = M; \
        \\                    threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\                    ok = tg_k[tid ^ bj]; \
        \\                    oc = tg_c[tid ^ bj]; \
        \\                    om = tg_m[tid ^ bj]; \
        \\                    threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\                }} \
        \\                const bool hi = (lane & bj) != 0u; \
        \\                const bool gt = (_k != ok) ? (_k > ok) : ((C) > oc); \
        \\                const bool lt = (_k != ok) ? (_k < ok) : ((C) < oc); \
        \\                const bool sw = up ? (hi ? lt : gt) : (hi ? gt : lt); \
        \\                if (sw) {{ _k = ok; C = oc; M = om; }} \
        \\            }} \
        \\        }} \
        \\        uint _pk; \
        \\        if (B <= 32u) {{ \
        \\            _pk = simd_shuffle_up(_k, 1u); \
        \\        }} else {{ \
        \\            tg_k[tid] = _k; \
        \\            threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\            _pk = (lane > 0u) ? tg_k[tid - 1u] : 0xFFFFFFFFu; \
        \\            threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        }} \
        \\        if (lane > 0u && _k == _pk) {{ C = INF_F; }} \
        \\    }} while (false)
        \\
        \\    #define GROUP_MIN_F(VAL) (({{ \
        \\        float _v = (VAL); \
        \\        for (uint _o = min(B, 32u) >> 1u; _o > 0u; _o >>= 1u) _v = min(_v, simd_shuffle_xor(_v, _o)); \
        \\        if (B > 32u) {{ \
        \\            tg_c[tid] = _v; \
        \\            threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\            for (uint _s = 32u; _s < B; _s += 32u) _v = min(_v, tg_c[tile_base_tid + _s]); \
        \\            _v = min(_v, tg_c[tile_base_tid]); \
        \\            threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        }} \
        \\        _v; \
        \\    }}))
        \\
        \\    #define GROUP_MIN_U(VAL) (({{ \
        \\        uint _v = (VAL); \
        \\        for (uint _o = min(B, 32u) >> 1u; _o > 0u; _o >>= 1u) _v = min(_v, simd_shuffle_xor(_v, _o)); \
        \\        if (B > 32u) {{ \
        \\            tg_m[tid] = _v; \
        \\            threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\            for (uint _s = 32u; _s < B; _s += 32u) _v = min(_v, tg_m[tile_base_tid + _s]); \
        \\            _v = min(_v, tg_m[tile_base_tid]); \
        \\            threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        }} \
        \\        _v; \
        \\    }}))
        \\
        \\    #define GROUP_BCAST(VAL, SRC_LANE) (({{ \
        \\        uint _r; \
        \\        if (B <= 32u) {{ \
        \\            _r = simd_shuffle((VAL), base_lane | ((SRC_LANE) & B_MASK)); \
        \\        }} else {{ \
        \\            tg_m[tid] = (VAL); \
        \\            threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\            _r = tg_m[tile_base_tid + ((SRC_LANE) & B_MASK)]; \
        \\            threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        }} \
        \\        _r; \
        \\    }}))
        \\
        \\    // ── Phase 0: 24-step bitonic beam around wrap (pi = 116..127, 0..11) to pick pin at pi=0 ──
        \\    uint pin = 0u;
        \\    {{
        \\        const uint pi0 = 116u;
        \\        const uint kc0 = uint(KST[pi0 & 7u]);
        \\        const uint s_init = 1u << (W - kc0);
        \\        float cur_c = 0.0f;
        \\        ushort cur_s = ushort((lane * s_init) >> B_SHIFT);
        \\        for (uint st = 0u; st < 24u; st++) {{
        \\            const uint pi = (116u + st) & 127u;
        \\            const uint kc = uint(KST[pi & 7u]);
        \\            const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\            const uint F = 1u << kc;
        \\            const uint smask = (1u << (W - kn)) - 1u;
        \\            const float2 raw_t = pair_target(in_t[pi]);
        \\            const Score2 neg_th = -Score2(select(clamp(raw_t, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t) || isinf(raw_t)));
        \\            Score d0 = Score(65504.0f), d1 = Score(65504.0f), d2 = Score(65504.0f), d3 = Score(65504.0f);
        \\            uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
        \\            if (cur_c < INF_F) {{
        \\                const uint base_cw = uint(cur_s) << kc;
        \\                const uint base_meta = (lane << W) | base_cw;
        \\                uint p = base_cw * PAIR_MULT;
        \\                for (uint f = 0u; f < F; f++) {{
        \\                    const half4 h = as_type<half4>(uint2(p & PAIR_M0, rotate(p, PAIR_ROT) & PAIR_M1));
        \\                    const Score2 d = Score2(LOOKUP ? float2(as_type<half2>(dq_tab[base_cw | f])) : pair_score(h.xz + h.yw)) + neg_th;
        \\                    const Score d2v = min(fma(d.y, d.y, d.x * d.x), Score(65472.0f));
        \\                    if (USE_TOP4 != 0u) {{
        \\                        if (d2v < d3) {{
        \\                            if (d2v < d1) {{
        \\                                d3 = d2; m3 = m2; d2 = d1; m2 = m1;
        \\                                if (d2v < d0) {{ d1 = d0; m1 = m0; d0 = d2v; m0 = base_meta | f; }}
        \\                                else {{ d1 = d2v; m1 = base_meta | f; }}
        \\                            }} else {{
        \\                                if (d2v < d2) {{ d3 = d2; m3 = m2; d2 = d2v; m2 = base_meta | f; }}
        \\                                else {{ d3 = d2v; m3 = base_meta | f; }}
        \\                            }}
        \\                        }}
        \\                    }} else {{
        \\                        if (d2v < d0) {{ d1 = d0; m1 = m0; d0 = d2v; m0 = base_meta | f; }}
        \\                        else if (d2v < d1) {{ d1 = d2v; m1 = base_meta | f; }}
        \\                    }}
        \\                    p += PAIR_MULT;
        \\                }}
        \\            }}
        \\            float c0 = (cur_c < INF_F && d0 < Score(65504.0f)) ? (cur_c + float(d0)) : INF_F;
        \\            float c1 = (cur_c < INF_F && d1 < Score(65504.0f)) ? (cur_c + float(d1)) : INF_F;
        \\            TOPB_MERGE(c0, m0, c1, m1);
        \\            if (USE_TOP4 != 0u) {{
        \\                float c2 = (cur_c < INF_F && d2 < Score(65504.0f)) ? (cur_c + float(d2)) : INF_F;
        \\                float c3 = (cur_c < INF_F && d3 < Score(65504.0f)) ? (cur_c + float(d3)) : INF_F;
        \\                TOPB_MERGE(c2, m2, c3, m3);
        \\                TOPB_MERGE_BITONIC(c0, m0, c2, m2);
        \\            }}
        \\            DEDUP_B(c0, m0, smask);
        \\            const float mc = GROUP_MIN_F(c0);
        \\            if (c0 < INF_F) c0 -= mc;
        \\            hist_cw[st * B + lane] = BeamWord(m0 & ((1u << W) - 1u));
        \\            hist_par[st * B + lane] = uchar(m0 >> W);
        \\            cur_c = c0;
        \\            cur_s = ushort(m0 & smask);
        \\        }}
        \\        const float best_w = GROUP_MIN_F(cur_c);
        \\        const uint win = GROUP_MIN_U(cur_c == best_w ? lane : B);
        \\        uint p_local = 0u;
        \\        {s}
        \\        if (lane == 0u) {{
        \\            uint cur = win & B_MASK;
        \\            uint cw0 = 0u;
        \\            for (int st = 23; st >= 12; st--) {{
        \\                cw0 = uint(hist_cw[uint(st) * B + cur]);
        \\                cur = uint(hist_par[uint(st) * B + cur]);
        \\            }}
        \\            p_local = cw0 >> uint(KST[0]);
        \\        }}
        \\        pin = GROUP_BCAST(p_local, 0u);
        \\        {s}
        \\    }}
        \\
        \\    // ── Phase 1: Forward bitonic beam pi = 0 .. FREE_END-1, pinned at pin ──
        \\    float cur_c = INF_F;
        \\    ushort cur_s = 0u;
        \\    {{
        \\        const uint kc0 = uint(KST[0]);
        \\        const uint kn0 = uint(KST[1]);
        \\        const uint F0 = 1u << kc0;
        \\        const uint smask0 = (1u << (W - kn0)) - 1u;
        \\        const float2 raw_t0 = pair_target(in_t[0]);
        \\        const float2 neg_t0 = -select(clamp(raw_t0, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t0) || isinf(raw_t0));
        \\        float best_e = INF_F;
        \\        uint best_cw = pin << kc0;
        \\        const uint base0 = pin << kc0;
        \\        for (uint f = lane; f < F0; f += B) {{
        \\            const uint cw = base0 | f;
        \\            const uint p = cw * PAIR_MULT;
        \\            const half4 h = as_type<half4>(uint2(p & PAIR_M0, rotate(p, PAIR_ROT) & PAIR_M1));
        \\            const float2 d = pair_score(h.xz + h.yw) + neg_t0;
        \\            const float err = fma(d.y, d.y, d.x * d.x);
        \\            if (err < best_e) {{ best_e = err; best_cw = cw; }}
        \\        }}
        \\        const float mc0 = GROUP_MIN_F(best_e);
        \\        if (best_e < INF_F) best_e -= mc0;
        \\        hist_cw[lane] = BeamWord(best_cw);
        \\        hist_par[lane] = 0u;
        \\        cur_c = best_e;
        \\        cur_s = ushort(best_cw & smask0);
        \\    }}
        \\    for (uint pi = 1u; pi < FREE_END; pi++) {{
        \\        const uint kc = uint(KST[pi & 7u]);
        \\        const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\        const uint F = 1u << kc;
        \\        const uint smask = (1u << (W - kn)) - 1u;
        \\        const float2 raw_t = pair_target(in_t[pi]);
        \\        const Score2 neg_th = -Score2(select(clamp(raw_t, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t) || isinf(raw_t)));
        \\        Score d0 = Score(65504.0f), d1 = Score(65504.0f), d2 = Score(65504.0f), d3 = Score(65504.0f);
        \\        uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
        \\        if (cur_c < INF_F) {{
        \\            const uint base_cw = uint(cur_s) << kc;
        \\            const uint base_meta = (lane << W) | base_cw;
        \\            uint p = base_cw * PAIR_MULT;
        \\            for (uint f = 0u; f < F; f++) {{
        \\                const half4 h = as_type<half4>(uint2(p & PAIR_M0, rotate(p, PAIR_ROT) & PAIR_M1));
        \\                const Score2 d = Score2(LOOKUP ? float2(as_type<half2>(dq_tab[base_cw | f])) : pair_score(h.xz + h.yw)) + neg_th;
        \\                const Score d2v = min(fma(d.y, d.y, d.x * d.x), Score(65472.0f));
        \\                if (USE_TOP4 != 0u) {{
        \\                    if (d2v < d3) {{
        \\                        if (d2v < d1) {{
        \\                            d3 = d2; m3 = m2; d2 = d1; m2 = m1;
        \\                            if (d2v < d0) {{ d1 = d0; m1 = m0; d0 = d2v; m0 = base_meta | f; }}
        \\                            else {{ d1 = d2v; m1 = base_meta | f; }}
        \\                        }} else {{
        \\                            if (d2v < d2) {{ d3 = d2; m3 = m2; d2 = d2v; m2 = base_meta | f; }}
        \\                            else {{ d3 = d2v; m3 = base_meta | f; }}
        \\                        }}
        \\                    }}
        \\                }} else {{
        \\                    if (d2v < d0) {{ d1 = d0; m1 = m0; d0 = d2v; m0 = base_meta | f; }}
        \\                    else if (d2v < d1) {{ d1 = d2v; m1 = base_meta | f; }}
        \\                }}
        \\                p += PAIR_MULT;
        \\            }}
        \\        }}
        \\        float c0 = (cur_c < INF_F && d0 < Score(65504.0f)) ? (cur_c + float(d0)) : INF_F;
        \\        float c1 = (cur_c < INF_F && d1 < Score(65504.0f)) ? (cur_c + float(d1)) : INF_F;
        \\        TOPB_MERGE(c0, m0, c1, m1);
        \\        if (USE_TOP4 != 0u) {{
        \\            float c2 = (cur_c < INF_F && d2 < Score(65504.0f)) ? (cur_c + float(d2)) : INF_F;
        \\            float c3 = (cur_c < INF_F && d3 < Score(65504.0f)) ? (cur_c + float(d3)) : INF_F;
        \\            TOPB_MERGE(c2, m2, c3, m3);
        \\            TOPB_MERGE_BITONIC(c0, m0, c2, m2);
        \\        }}
        \\        DEDUP_B(c0, m0, smask);
        \\        const float mc = GROUP_MIN_F(c0);
        \\        if (c0 < INF_F) c0 -= mc;
        \\        hist_cw[pi * B + lane] = BeamWord(m0 & ((1u << W) - 1u));
        \\        hist_par[pi * B + lane] = uchar(m0 >> W);
        \\        cur_c = c0;
        \\        cur_s = ushort(m0 & smask);
        \\    }}
        \\
        \\    // ── Phase 2: Joint exact tail closure over FREE_END .. 127 into pin ──
        \\    float best_tot = 1e38f;
        \\    uint best_a = 0u;
        \\    {{
        \\        const uint kc_f = uint(KST[FREE_END & 7u]);
        \\        const uint kn_f = uint(KST[(FREE_END + 1u) & 7u]);
        \\        const uint smask_f = (1u << (W - kn_f)) - 1u;
        \\        const uint hi_fixed = (FIXED_FIRST > 0u) ? (pin >> (SB_PIN - FIXED_FIRST)) : 0u;
        \\        const float2 raw_tf = pair_target(in_t[FREE_END]);
        \\        const float2 t_f = select(clamp(raw_tf, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_tf) || isinf(raw_tf));
        \\        if (cur_c < INF_F) {{
        \\            for (uint a = 0u; a < N_FREE; a++) {{
        \\                const uint f0 = (a << FIXED_FIRST) | hi_fixed;
        \\                uint cw = (uint(cur_s) << kc_f) | f0;
        \\                float2 v = PAIR_DEC_F(cw * PAIR_MULT);
        \\                float2 d = v - t_f;
        \\                float tot = fma(d.y, d.y, fma(d.x, d.x, cur_c));
        \\                uint st_t = cw & smask_f;
        \\                uint rem_shift = SB_PIN - FIXED_FIRST;
        \\                for (uint pi = FREE_END + 1u; pi < 128u; pi++) {{
        \\                    const uint kc = uint(KST[pi & 7u]);
        \\                    const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\                    rem_shift -= kc;
        \\                    const uint f_fix = (pin >> rem_shift) & ((1u << kc) - 1u);
        \\                    cw = (st_t << kc) | f_fix;
        \\                    v = PAIR_DEC_F(cw * PAIR_MULT);
        \\                    const float2 raw_tfi = pair_target(in_t[pi]);
        \\                    const float2 tf = select(clamp(raw_tfi, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_tfi) || isinf(raw_tfi));
        \\                    const float2 df = v - tf;
        \\                    tot = fma(df.y, df.y, fma(df.x, df.x, tot));
        \\                    st_t = cw & ((1u << (W - kn)) - 1u);
        \\                }}
        \\                if (tot < best_tot) {{ best_tot = tot; best_a = a; }}
        \\            }}
        \\        }}
        \\    }}
        \\    const float gbest = GROUP_MIN_F(best_tot);
        \\    const uint win_lane = GROUP_MIN_U(best_tot == gbest ? lane : B) & B_MASK;
        \\    const uint win_a = GROUP_BCAST(best_a, win_lane);
        \\    const uint win_s = GROUP_BCAST(uint(cur_s), win_lane);
        \\
        \\    // ── Phase 3: Lane 0 traceback & emit ──
        \\    {s}
        \\    if (lane == 0u) {{
        \\        uint cur = win_lane;
        \\        for (int pi = int(FREE_END) - 1; pi >= 0; pi--) {{
        \\            const uint cw = uint(hist_cw[uint(pi) * B + cur]);
        \\            cur = uint(hist_par[uint(pi) * B + cur]);
        \\            indices[tile * 128u + uint(pi)] = ushort(cw);
        \\            ((device float2*)q_tiles)[tile * 128u + uint(pi)] = PAIR_DEC_F(cw * PAIR_MULT);
        \\        }}
        \\        const uint kc_f = uint(KST[FREE_END & 7u]);
        \\        const uint kn_f = uint(KST[(FREE_END + 1u) & 7u]);
        \\        const uint hi_fixed = (FIXED_FIRST > 0u) ? (pin >> (SB_PIN - FIXED_FIRST)) : 0u;
        \\        uint cw = (win_s << kc_f) | ((win_a << FIXED_FIRST) | hi_fixed);
        \\        indices[tile * 128u + FREE_END] = ushort(cw);
        \\        ((device float2*)q_tiles)[tile * 128u + FREE_END] = PAIR_DEC_F(cw * PAIR_MULT);
        \\        uint st_t = cw & ((1u << (W - kn_f)) - 1u);
        \\        uint rem_shift = SB_PIN - FIXED_FIRST;
        \\        for (uint pi = FREE_END + 1u; pi < 128u; pi++) {{
        \\            const uint kc = uint(KST[pi & 7u]);
        \\            const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\            rem_shift -= kc;
        \\            const uint f_fix = (pin >> rem_shift) & ((1u << kc) - 1u);
        \\            cw = (st_t << kc) | f_fix;
        \\            indices[tile * 128u + pi] = ushort(cw);
        \\            ((device float2*)q_tiles)[tile * 128u + pi] = PAIR_DEC_F(cw * PAIR_MULT);
        \\            st_t = cw & ((1u << (W - kn)) - 1u);
        \\        }}
        \\    }}
        \\    #undef GROUP_BCAST
        \\    #undef GROUP_MIN_U
        \\    #undef GROUP_MIN_F
        \\    #undef DEDUP_B
        \\    #undef TOPB_MERGE_BITONIC
        \\    #undef TOPB_MERGE
        \\    #undef BITONIC_MERGE_F
        \\    #undef BITONIC_SORT_F
        \\    #undef PAIR_DEC_F
        \\
    , .{ window.bits(), if (wide) "uint" else "ushort", if (wide) "float" else "half", if (wide) "float2" else "half2", beam, beam - 1, lane_shift, tiles_per_tg, top4, if (lookup) "true" else "false", p.mult, p.rot, p.mask0, p.mask1, free_end, sb_pin, fixed_first, n_free, dev_bar, dev_bar, dev_bar });
    return out.toOwnedSliceSentinel(allocator, 0);
}

pub fn beamEligible(n: u32, beam: u32) bool {
    if (format.pair1Pair(.{ .n = n }) == null) return false;
    if (beam < 16 or beam > 128 or (beam & (beam - 1)) != 0) return false;
    const ks = pair_search.ksteps(.{ .n = n });
    const sm = @as(u32, 1) << @intCast(16 - std.mem.min(u8, &ks));
    return sm <= 2048 and beam <= sm;
}

pub fn anyBeamEligible(n: u32, beam: u32) bool {
    return warpBeamEligible(n, beam) or beamEligible(n, beam);
}

pub fn beamSm(n: u32) u32 {
    const ks = pair_search.ksteps(.{ .n = n });
    return @as(u32, 1) << @intCast(16 - std.mem.min(u8, &ks));
}

/// Reduced-state A* beam PAIR1 Metal kernel: 1 tile per 128-thread threadgroup.
/// Phase 0: 12-step wrap beam picks `pin` at pi=0.
/// Phase 1: `TAIL_LEN = H_edge(16, n)`-step exact backward DP from `pin` computes exact tail closure cost `bcost[TAIL_LEN & 1]`.
/// Phase 2: deduplicated top-`beam` forward beam (`pi = 0 .. JOIN_PI - 1`, with per-step cost re-centering) + exact A* join at `JOIN_PI`.
/// Phase 3: traceback emits 100% valid tail-biting PAIR1 codewords and decoded weights.
pub fn beamSource(allocator: std.mem.Allocator, n: u32, beam: u32) ![:0]u8 {
    if (!beamEligible(n, beam)) return error.RateUnsupported;
    const sm = beamSm(n);
    const tail_len = beamTailLen(n);
    const join_pi = pair_search.pairs - 1 - tail_len;
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\    constexpr uint B = {d}u;
        \\    constexpr uint SM = {d}u;
        \\    constexpr uint TAIL_LEN = {d}u;
        \\    constexpr uint JOIN_PI = {d}u;
        \\    constexpr uint T = 128u;
        \\    constexpr half MAX_COST = half(65472.0f);
        \\    constexpr half INF_H = half(65504.0f);
        \\    constexpr ushort H_INF = 0x7C00u;
        \\    constexpr uint EMPTY = 0x7C000000u;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint tile = threadgroup_position_in_grid.x;
        \\    const uint lane = tid & 31u;
        \\    const uint sg = tid >> 5u;
        \\    const device float2* in_t = (const device float2*)(tiles + tile * 256u);
        \\    device ushort* tile_edges = (device ushort*)temp_edges + ulong(tile) * (128u * B + TAIL_LEN * SM);
        \\    device ushort* hist_cw = tile_edges;
        \\    device ushort* bback = tile_edges + 128u * B;
        \\    device uchar* hist_par = (device uchar*)temp_costs + ulong(tile) * (128u * B);
        \\
        \\    threadgroup atomic_uint tg_best[SM];
        \\    threadgroup half bcost[2][SM];
        \\    threadgroup ushort active_state[B];
        \\    threadgroup float active_cost[B];
        \\    threadgroup ushort next_state[B];
        \\    threadgroup float next_cost[B];
        \\    threadgroup atomic_uint tg_hist[64];
        \\    threadgroup uint tg_smin[4];
        \\    threadgroup atomic_uint tg_count;
        \\    threadgroup uint tg_cut;
        \\    threadgroup uint tg_min_h;
        \\    threadgroup uint tg_n_active;
        \\    threadgroup uint tg_pin;
        \\    threadgroup float tg_jcost[4];
        \\    threadgroup uint tg_jcw[4];
        \\    threadgroup uint tg_jpar[4];
        \\    threadgroup uint tg_jns[4];
        \\
        \\    // Macro-like inline helper lambda via block macro for selecting top-B deduplicated states from tg_best[0..s_cnt)
        \\    #define BEAM_SELECT(S_CNT, ROW_IDX, IS_INIT, S_BITS_INIT, KC_STEP) \
        \\    do {{ \
        \\        uint lmin_h = uint(H_INF); \
        \\        for (uint s = tid; s < (S_CNT); s += T) {{ \
        \\            const uint hb = atomic_load_explicit(&tg_best[s], memory_order_relaxed) >> 16u; \
        \\            if (hb < lmin_h) lmin_h = hb; \
        \\        }} \
        \\        const uint smin = simd_min(lmin_h); \
        \\        if (lane == 0u) tg_smin[sg] = smin; \
        \\        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        if (tid == 0u) {{ \
        \\            uint gm = tg_smin[0]; \
        \\            for (uint w = 1u; w < 4u; w++) gm = min(gm, tg_smin[w]); \
        \\            tg_min_h = gm; \
        \\            atomic_store_explicit(&tg_count, 0u, memory_order_relaxed); \
        \\        }} \
        \\        if (tid < 64u) atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed); \
        \\        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        const uint min_h = tg_min_h; \
        \\        for (uint s = tid; s < (S_CNT); s += T) {{ \
        \\            const uint hb = atomic_load_explicit(&tg_best[s], memory_order_relaxed) >> 16u; \
        \\            if (hb < uint(H_INF)) {{ \
        \\                const uint bin = min(63u, (hb - min_h) >> 3u); \
        \\                atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed); \
        \\            }} \
        \\        }} \
        \\        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        if (tid == 0u) {{ \
        \\            uint cum = 0u; \
        \\            uint cut = 64u; \
        \\            for (uint bin = 0u; bin < 64u; bin++) {{ \
        \\                const uint cnt = atomic_load_explicit(&tg_hist[bin], memory_order_relaxed); \
        \\                if (cum + cnt >= B) {{ cut = bin; break; }} \
        \\                cum += cnt; \
        \\            }} \
        \\            tg_cut = cut; \
        \\        }} \
        \\        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        const uint cut = tg_cut; \
        \\        for (uint s = tid; s < (S_CNT); s += T) {{ \
        \\            const uint pk = atomic_load_explicit(&tg_best[s], memory_order_relaxed); \
        \\            const uint hb = pk >> 16u; \
        \\            if (hb < uint(H_INF)) {{ \
        \\                const uint bin = min(63u, (hb - min_h) >> 3u); \
        \\                if (bin < cut) {{ \
        \\                    const uint slot = atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed); \
        \\                    if (slot < B) {{ \
        \\                        next_state[slot] = ushort(s); \
        \\                        next_cost[slot] = float(as_type<half>(ushort(hb))); \
        \\                        if (IS_INIT) {{ \
        \\                            const uint a = pk & 0xFFFFu; \
        \\                            hist_cw[(ROW_IDX) * B + slot] = ushort((a << (S_BITS_INIT)) | s); \
        \\                            hist_par[(ROW_IDX) * B + slot] = 0u; \
        \\                        }} else {{ \
        \\                            const uint par = (pk >> 8u) & 0x7Fu; \
        \\                            const uint f = pk & 0xFFu; \
        \\                            hist_cw[(ROW_IDX) * B + slot] = ushort((uint(active_state[par]) << (KC_STEP)) | f); \
        \\                            hist_par[(ROW_IDX) * B + slot] = uchar(par); \
        \\                        }} \
        \\                    }} \
        \\                }} \
        \\            }} \
        \\        }} \
        \\        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        if (cut < 64u && atomic_load_explicit(&tg_count, memory_order_relaxed) < B) {{ \
        \\            for (uint s = tid; s < (S_CNT); s += T) {{ \
        \\                const uint pk = atomic_load_explicit(&tg_best[s], memory_order_relaxed); \
        \\                const uint hb = pk >> 16u; \
        \\                if (hb < uint(H_INF)) {{ \
        \\                    const uint bin = min(63u, (hb - min_h) >> 3u); \
        \\                    if (bin == cut) {{ \
        \\                        const uint slot = atomic_fetch_add_explicit(&tg_count, 1u, memory_order_relaxed); \
        \\                        if (slot < B) {{ \
        \\                            next_state[slot] = ushort(s); \
        \\                            next_cost[slot] = float(as_type<half>(ushort(hb))); \
        \\                            if (IS_INIT) {{ \
        \\                                const uint a = pk & 0xFFFFu; \
        \\                                hist_cw[(ROW_IDX) * B + slot] = ushort((a << (S_BITS_INIT)) | s); \
        \\                                hist_par[(ROW_IDX) * B + slot] = 0u; \
        \\                            }} else {{ \
        \\                                const uint par = (pk >> 8u) & 0x7Fu; \
        \\                                const uint f = pk & 0xFFu; \
        \\                                hist_cw[(ROW_IDX) * B + slot] = ushort((uint(active_state[par]) << (KC_STEP)) | f); \
        \\                                hist_par[(ROW_IDX) * B + slot] = uchar(par); \
        \\                            }} \
        \\                        }} \
        \\                    }} \
        \\                }} \
        \\            }} \
        \\        }} \
        \\        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\        const uint na = min(atomic_load_explicit(&tg_count, memory_order_relaxed), B); \
        \\        const float min_c = (min_h < uint(H_INF)) ? float(as_type<half>(ushort(min_h))) : 0.0f; \
        \\        if (tid == 0u) tg_n_active = na; \
        \\        if (tid < na) {{ \
        \\            active_state[tid] = next_state[tid]; \
        \\            active_cost[tid] = next_cost[tid] - min_c; \
        \\        }} \
        \\        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \\    }} while (false)
        \\
        \\    // ── Phase 0: 12-step warmup beam around wrap (pi = 122..127, 0..5) to pick pin at pi=0 ──
        \\    {{
        \\        const uint pi0 = 122u;
        \\        const uint kn0 = uint(KST[(pi0 + 1u) & 7u]);
        \\        const uint sb0 = 16u - kn0;
        \\        const uint s_cnt0 = 1u << sb0;
        \\        const uint nb0 = 1u << kn0;
        \\        const float2 raw0 = in_t[pi0];
        \\        const half2 t0 = half2(select(clamp(raw0, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw0) || isinf(raw0)));
        \\        for (uint s = tid; s < s_cnt0; s += T) {{
        \\            half best_e = INF_H;
        \\            uint best_a = 0u;
        \\            for (uint a = 0u; a < nb0; a++) {{
        \\                const uint cw = (a << sb0) | s;
        \\                const half2 v = as_type<half2>(dq_tab[cw]);
        \\                const half2 d = v - t0;
        \\                const half err = min(fma(d.y, d.y, d.x * d.x), MAX_COST);
        \\                if (err < best_e) {{ best_e = err; best_a = a; }}
        \\            }}
        \\            const uint hb = uint(as_type<ushort>(best_e));
        \\            atomic_store_explicit(&tg_best[s], (hb << 16u) | best_a, memory_order_relaxed);
        \\        }}
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        BEAM_SELECT(s_cnt0, 0u, true, sb0, 0u);
        \\
        \\        for (uint st = 1u; st < 12u; st++) {{
        \\            const uint pi = (122u + st) & 127u;
        \\            const uint kc = uint(KST[pi & 7u]);
        \\            const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\            const uint F = 1u << kc;
        \\            const uint s_cnt = 1u << (16u - kn);
        \\            const uint smask = s_cnt - 1u;
        \\            const float2 raw_t = in_t[pi];
        \\            const half2 t = half2(select(clamp(raw_t, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t) || isinf(raw_t)));
        \\            for (uint s = tid; s < s_cnt; s += T) atomic_store_explicit(&tg_best[s], EMPTY, memory_order_relaxed);
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\            const uint total_e = tg_n_active * F;
        \\            for (uint e = tid; e < total_e; e += T) {{
        \\                const uint b = e >> kc;
        \\                const uint f = e & (F - 1u);
        \\                const uint cw = (uint(active_state[b]) << kc) | f;
        \\                const uint ns = cw & smask;
        \\                const half2 v = as_type<half2>(dq_tab[cw]);
        \\                const half2 d = v - t;
        \\                const half err = half(min(fma(float(d.y), float(d.y), fma(float(d.x), float(d.x), active_cost[b])), float(MAX_COST)));
        \\                const uint hb = uint(as_type<ushort>(err));
        \\                atomic_fetch_min_explicit(&tg_best[ns], (hb << 16u) | (b << 8u) | f, memory_order_relaxed);
        \\            }}
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\            BEAM_SELECT(s_cnt, st, false, 0u, kc);
        \\        }}
        \\        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\        if (tid == 0u) {{
        \\            uint cur = 0u;
        \\            float best_c = active_cost[0];
        \\            for (uint b = 1u; b < tg_n_active; b++) {{
        \\                if (active_cost[b] < best_c) {{ best_c = active_cost[b]; cur = b; }}
        \\            }}
        \\            uint cw_at_0 = 0u;
        \\            for (int st = 11; st >= 6; st--) {{
        \\                cw_at_0 = uint(hist_cw[uint(st) * B + cur]);
        \\                cur = uint(hist_par[uint(st) * B + cur]);
        \\            }}
        \\            tg_pin = cw_at_0 >> uint(KST[0]);
        \\        }}
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    const uint pin = tg_pin;
        \\
        \\    // ── Phase 1: exact backward DP from pin (pi = 127 .. JOIN_PI + 1) ──
        \\    for (uint s = tid; s < SM; s += T) bcost[0][s] = INF_H;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (tid == 0u) bcost[0][pin] = half(0.0f);
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint d = 0u; d < TAIL_LEN; d++) {{
        \\        const uint pi = 127u - d;
        \\        const uint kc = uint(KST[pi & 7u]);
        \\        const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\        const uint F = 1u << kc;
        \\        const uint sp_cnt = 1u << (16u - kc);
        \\        const uint smask_n = (1u << (16u - kn)) - 1u;
        \\        const uint cur_b = d & 1u;
        \\        const uint nxt_b = cur_b ^ 1u;
        \\        const float2 raw_t = in_t[pi];
        \\        const half2 t = half2(select(clamp(raw_t, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t) || isinf(raw_t)));
        \\        for (uint sp = tid; sp < sp_cnt; sp += T) {{
        \\            half best_e = INF_H;
        \\            uint best_cw = sp << kc;
        \\            for (uint f = 0u; f < F; f++) {{
        \\                const uint cw = (sp << kc) | f;
        \\                const uint ns = cw & smask_n;
        \\                const half bc = bcost[cur_b][ns];
        \\                if (bc >= INF_H) continue;
        \\                const half2 v = as_type<half2>(dq_tab[cw]);
        \\                const half2 diff = v - t;
        \\                const half err = half(min(fma(float(diff.y), float(diff.y), fma(float(diff.x), float(diff.x), float(bc))), float(MAX_COST)));
        \\                if (err < best_e) {{ best_e = err; best_cw = cw; }}
        \\            }}
        \\            bcost[nxt_b][sp] = best_e;
        \\            bback[d * SM + sp] = ushort(best_cw);
        \\        }}
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\    // After TAIL_LEN steps, bcost[TAIL_LEN & 1u][0..sp_cnt-1] holds exact closure cost into pin!
        \\
        \\    // ── Phase 2: Forward beam pi = 0..JOIN_PI-1, pinned at pin ──
        \\    {{
        \\        const uint kc0 = uint(KST[0]);
        \\        const uint kn0 = uint(KST[1]);
        \\        const uint F0 = 1u << kc0;
        \\        const uint s_cnt0 = 1u << (16u - kn0);
        \\        const uint smask0 = s_cnt0 - 1u;
        \\        const float2 raw0 = in_t[0];
        \\        const half2 t0 = half2(select(clamp(raw0, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw0) || isinf(raw0)));
        \\        for (uint s = tid; s < s_cnt0; s += T) atomic_store_explicit(&tg_best[s], EMPTY, memory_order_relaxed);
        \\        if (tid == 0u) {{ active_state[0] = ushort(pin); active_cost[0] = 0.0f; }}
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        for (uint f = tid; f < F0; f += T) {{
        \\            const uint cw = (pin << kc0) | f;
        \\            const uint ns = cw & smask0;
        \\            const half2 v = as_type<half2>(dq_tab[cw]);
        \\            const half2 d = v - t0;
        \\            const half err = min(fma(d.y, d.y, d.x * d.x), MAX_COST);
        \\            const uint hb = uint(as_type<ushort>(err));
        \\            atomic_fetch_min_explicit(&tg_best[ns], (hb << 16u) | f, memory_order_relaxed);
        \\        }}
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        BEAM_SELECT(s_cnt0, 0u, false, 0u, kc0);
        \\    }}
        \\    for (uint pi = 1u; pi < JOIN_PI; pi++) {{
        \\        const uint kc = uint(KST[pi & 7u]);
        \\        const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\        const uint F = 1u << kc;
        \\        const uint s_cnt = 1u << (16u - kn);
        \\        const uint smask = s_cnt - 1u;
        \\        const float2 raw_t = in_t[pi];
        \\        const half2 t = half2(select(clamp(raw_t, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t) || isinf(raw_t)));
        \\        for (uint s = tid; s < s_cnt; s += T) atomic_store_explicit(&tg_best[s], EMPTY, memory_order_relaxed);
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        const uint total_e = tg_n_active * F;
        \\        for (uint e = tid; e < total_e; e += T) {{
        \\            const uint b = e >> kc;
        \\            const uint f = e & (F - 1u);
        \\            const uint cw = (uint(active_state[b]) << kc) | f;
        \\            const uint ns = cw & smask;
        \\            const half2 v = as_type<half2>(dq_tab[cw]);
        \\            const half2 d = v - t;
        \\            const half err = half(min(fma(float(d.y), float(d.y), fma(float(d.x), float(d.x), active_cost[b])), float(MAX_COST)));
        \\            const uint hb = uint(as_type<ushort>(err));
        \\            atomic_fetch_min_explicit(&tg_best[ns], (hb << 16u) | (b << 8u) | f, memory_order_relaxed);
        \\        }}
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        BEAM_SELECT(s_cnt, pi, false, 0u, kc);
        \\    }}
        \\
        \\    // ── Exact A* join at pi = JOIN_PI into bcost[TAIL_LEN & 1u] ──
        \\    {{
        \\        const uint kc = uint(KST[JOIN_PI & 7u]);
        \\        const uint kn = uint(KST[(JOIN_PI + 1u) & 7u]);
        \\        const uint F = 1u << kc;
        \\        const uint smask = (1u << (16u - kn)) - 1u;
        \\        const float2 raw_tj = in_t[JOIN_PI];
        \\        const float2 t = select(clamp(raw_tj, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_tj) || isinf(raw_tj));
        \\        float lbest = 1e38f;
        \\        uint lcw = 0u, lpar = 0u, lns = 0u;
        \\        const uint total_e = tg_n_active * F;
        \\        for (uint e = tid; e < total_e; e += T) {{
        \\            const uint b = e >> kc;
        \\            const uint f = e & (F - 1u);
        \\            const uint cw = (uint(active_state[b]) << kc) | f;
        \\            const uint ns = cw & smask;
        \\            const half bc_h = bcost[TAIL_LEN & 1u][ns];
        \\            if (bc_h >= INF_H) continue;
        \\            const float2 v = float2(as_type<half2>(dq_tab[cw]));
        \\            const float2 d = v - t;
        \\            const float tot = fma(d.y, d.y, fma(d.x, d.x, active_cost[b])) + float(bc_h);
        \\            if (tot < lbest) {{ lbest = tot; lcw = cw; lpar = b; lns = ns; }}
        \\        }}
        \\        const float sv = simd_min(lbest);
        \\        const uint winner_lane = simd_min(lbest == sv ? lane : 32u);
        \\        const uint scw = simd_broadcast(lcw, winner_lane & 31u);
        \\        const uint spar = simd_broadcast(lpar, winner_lane & 31u);
        \\        const uint sns = simd_broadcast(lns, winner_lane & 31u);
        \\        if (lane == 0u) {{
        \\            tg_jcost[sg] = sv;
        \\            tg_jcw[sg] = scw;
        \\            tg_jpar[sg] = spar;
        \\            tg_jns[sg] = sns;
        \\        }}
        \\        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\    }}
        \\
        \\    // ── Phase 3: Thread 0 traceback & emit ──
        \\    if (tid == 0u) {{
        \\        uint best_sg = 0u;
        \\        float best_tot = tg_jcost[0];
        \\        for (uint w = 1u; w < 4u; w++) {{
        \\            if (tg_jcost[w] < best_tot) {{ best_tot = tg_jcost[w]; best_sg = w; }}
        \\        }}
        \\        const uint cw_join = tg_jcw[best_sg];
        \\        uint cur = tg_jpar[best_sg];
        \\        uint e_fwd = tg_jns[best_sg];
        \\        indices[tile * 128u + JOIN_PI] = ushort(cw_join);
        \\        const float2 v_join = float2(as_type<half2>(dq_tab[cw_join]));
        \\        q_tiles[tile * 256u + 2u * JOIN_PI] = v_join.x;
        \\        q_tiles[tile * 256u + 2u * JOIN_PI + 1u] = v_join.y;
        \\        for (int pi = int(JOIN_PI) - 1; pi >= 0; pi--) {{
        \\            const uint cw = uint(hist_cw[uint(pi) * B + cur]);
        \\            cur = uint(hist_par[uint(pi) * B + cur]);
        \\            indices[tile * 128u + uint(pi)] = ushort(cw);
        \\            const float2 v = float2(as_type<half2>(dq_tab[cw]));
        \\            q_tiles[tile * 256u + 2u * uint(pi)] = v.x;
        \\            q_tiles[tile * 256u + 2u * uint(pi) + 1u] = v.y;
        \\        }}
        \\        for (uint pi = JOIN_PI + 1u; pi < 128u; pi++) {{
        \\            const uint d = 127u - pi;
        \\            const uint cw = uint(bback[d * SM + e_fwd]);
        \\            indices[tile * 128u + pi] = ushort(cw);
        \\            const float2 v = float2(as_type<half2>(dq_tab[cw]));
        \\            q_tiles[tile * 256u + 2u * pi] = v.x;
        \\            q_tiles[tile * 256u + 2u * pi + 1u] = v.y;
        \\            const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\            e_fwd = cw & ((1u << (16u - kn)) - 1u);
        \\        }}
        \\    }}
        \\    #undef BEAM_SELECT
        \\
    , .{ beam, sm, tail_len, join_pi });
    return out.toOwnedSliceSentinel(allocator, 0);
}

test "pair_kernel: every rate's plan fits the threadgroup and its states" {
    const t = std.testing;
    var n: u32 = 24;
    while (n <= 64) : (n += 2) {
        const plan = planFor(n);
        try t.expect(isValidPlan(n, plan));
        const shape = shapeOf(n, plan);
        try t.expect(plan.tiles * 2 * shape.sm * 2 <= tg_bytes);
        try t.expect(plan.threads >= 32 * plan.tiles);
        try t.expect(plan.threads <= @as(u32, 1) << @intCast(16 - std.mem.max(u8, &shape.ks)));
        const src = try source(t.allocator, n, plan, pair_search.full_pin_pass);
        t.allocator.free(src);
        const hdr = try header(t.allocator, n);
        t.allocator.free(hdr);
    }
}

test "pair_kernel: isValidPlan and parsePlan reject malformed and out-of-bounds plans" {
    const t = std.testing;
    try t.expectEqual(@as(?Plan, .{ .tiles = 1, .threads = 1024, .table_rows = 0 }), parsePlan("1,1024,0"));
    try t.expectEqual(@as(?Plan, .{ .tiles = 4, .threads = 128, .table_rows = 256 }), parsePlan("4,128,256"));
    try t.expect(parsePlan("") == null);
    try t.expect(parsePlan("1,1024") == null);
    try t.expect(parsePlan("1,1024,0,1") == null);
    try t.expect(parsePlan("1,abc,0") == null);
    try t.expect(parsePlan("-1,1024,0") == null);

    try t.expect(isValidPlan(30, .{ .tiles = 1, .threads = 1024, .table_rows = 0 }));
    try t.expect(isValidPlan(30, .{ .tiles = 1, .threads = 512, .table_rows = 0 }));
    try t.expect(isValidPlan(34, .{ .tiles = 2, .threads = 256, .table_rows = 256 }));
    try t.expect(isValidPlan(64, .{ .tiles = 4, .threads = 128, .table_rows = 256 }));
    try t.expect(!isValidPlan(31, .{ .tiles = 1, .threads = 1024, .table_rows = 0 })); // odd rate
    try t.expect(!isValidPlan(22, .{ .tiles = 1, .threads = 1024, .table_rows = 0 })); // below range
    try t.expect(!isValidPlan(66, .{ .tiles = 1, .threads = 128, .table_rows = 0 })); // above range
    try t.expect(!isValidPlan(30, .{ .tiles = 0, .threads = 1024, .table_rows = 0 })); // zero tiles
    try t.expect(!isValidPlan(30, .{ .tiles = 2, .threads = 1024, .table_rows = 0 })); // 64 KiB > tg_bytes
    try t.expect(!isValidPlan(30, .{ .tiles = 1, .threads = 192, .table_rows = 0 })); // non-power-of-two threads
    try t.expect(!isValidPlan(30, .{ .tiles = 1, .threads = 2048, .table_rows = 0 })); // > 1024 threads
    try t.expect(!isValidPlan(30, .{ .tiles = 1, .threads = 16, .table_rows = 0 })); // < 32 threads
    try t.expect(!isValidPlan(64, .{ .tiles = 4, .threads = 64, .table_rows = 256 })); // threads < 32 * tiles
    try t.expect(!isValidPlan(64, .{ .tiles = 2, .threads = 512, .table_rows = 256 })); // > 2^(16-8) = 256
    try t.expect(!isValidPlan(32, .{ .tiles = 2, .threads = 256, .table_rows = 257 })); // table_rows > 256
    try t.expect(!isValidPlan(30, .{ .tiles = std.math.maxInt(u32), .threads = 1024, .table_rows = 0 })); // u32 overflow guard
}

test "pair_kernel: beamEligible, warpBeamEligible, and anyBeamEligible validate rates and widths" {
    const t = std.testing;
    // Cold rates n=24..38 use warpBeam (beam 16/32/64/128) but not general beam (sm=8192/4096 > 2048).
    for ([_]u32{ 24, 26, 28, 30, 32, 34, 36, 38 }) |n| {
        for ([_]u32{ 16, 32, 64, 128 }) |b| {
            try t.expect(warpBeamEligible(n, b));
            try t.expect(!beamEligible(n, b));
            try t.expect(anyBeamEligible(n, b));
        }
    }
    // Hot rates n=40..64 allow both warpBeam (16/32) and beam (16/32/64/128).
    for ([_]u32{ 40, 48, 64 }) |n| {
        for ([_]u32{ 16, 32, 64, 128 }) |b| {
            try t.expect(beamEligible(n, b));
            try t.expect(anyBeamEligible(n, b));
        }
    }
    // Invalid rates (odd, out-of-range, very large) must be rejected without panic.
    for ([_]u32{ 0, 22, 23, 25, 31, 41, 65, 66, 136, 200 }) |bad_n| {
        for ([_]u32{ 16, 32, 64, 128 }) |b| {
            try t.expect(!beamEligible(bad_n, b));
            try t.expect(!warpBeamEligible(bad_n, b));
            try t.expect(!anyBeamEligible(bad_n, b));
        }
    }
    // Invalid beam widths.
    for ([_]u32{ 0, 8, 24, 48, 256 }) |bad_b| {
        try t.expect(!beamEligible(48, bad_b));
        try t.expect(!warpBeamEligible(48, bad_b));
        try t.expect(!anyBeamEligible(48, bad_b));
    }
}

test "pair_kernel: beamSource and warpBeamSource emit mem_device barriers before traceback reads" {
    const t = std.testing;
    const wsrc = try warpBeamSource(t.allocator, 48, 32);
    defer t.allocator.free(wsrc);
    const w_phase0_tb = std.mem.indexOf(u8, wsrc, "if (lane == 0u)") orelse return error.TestUnexpectedResult;
    const w_phase0_bar = std.mem.lastIndexOf(u8, wsrc[0..w_phase0_tb], "simdgroup_barrier(mem_flags::mem_device);") orelse return error.TestUnexpectedResult;
    try t.expect(w_phase0_bar < w_phase0_tb);
    const w_phase3 = std.mem.indexOf(u8, wsrc, "Phase 3: Lane 0 traceback") orelse return error.TestUnexpectedResult;
    const w_phase3_tb = std.mem.indexOfPos(u8, wsrc, w_phase3, "if (lane == 0u)") orelse return error.TestUnexpectedResult;
    const w_phase3_bar = std.mem.indexOfPos(u8, wsrc, w_phase3, "simdgroup_barrier(mem_flags::mem_device);") orelse return error.TestUnexpectedResult;
    try t.expect(w_phase3_bar < w_phase3_tb);

    const bsrc = try beamSource(t.allocator, 48, 64);
    defer t.allocator.free(bsrc);
    const b_p0_pin = std.mem.indexOf(u8, bsrc, "cw_at_0 = uint(hist_cw[") orelse return error.TestUnexpectedResult;
    const b_p0_bar = std.mem.lastIndexOf(u8, bsrc[0..b_p0_pin], "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);") orelse return error.TestUnexpectedResult;
    try t.expect(b_p0_bar < b_p0_pin);
    const b_p3 = std.mem.indexOf(u8, bsrc, "Phase 3: Thread 0 traceback") orelse return error.TestUnexpectedResult;
    const b_p3_bar = std.mem.lastIndexOf(u8, bsrc[0..b_p3], "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);") orelse return error.TestUnexpectedResult;
    try t.expect(b_p3_bar < b_p3);
    // Also verify Phase 1 backward DP flushes device bback writes.
    const b_p1 = std.mem.indexOf(u8, bsrc, "Phase 1: exact backward DP") orelse return error.TestUnexpectedResult;
    const b_p2 = std.mem.indexOf(u8, bsrc, "Phase 2: Forward beam") orelse return error.TestUnexpectedResult;
    const b_p1_bar = std.mem.indexOfPos(u8, bsrc, b_p1, "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);") orelse return error.TestUnexpectedResult;
    try t.expect(b_p1_bar < b_p2);

    // Verify Lean-certified exact edge forgetting horizons H_edge(16, n) and warpBeam strict `<` tail trim.
    try t.expectEqual(@as(u32, 3), beamTailLen(40));
    try t.expectEqual(@as(u32, 3), beamTailLen(42));
    try t.expectEqual(@as(u32, 2), beamTailLen(44));
    try t.expectEqual(@as(u32, 2), beamTailLen(48));
    try t.expectEqual(@as(u32, 2), beamTailLen(62));
    try t.expectEqual(@as(u32, 1), beamTailLen(64));
    for ([_]u32{ 32, 42, 64 }) |n_exact| {
        const w_exact = try warpBeamSource(t.allocator, n_exact, 32);
        defer t.allocator.free(w_exact);
        try t.expect(std.mem.indexOf(u8, w_exact, "constexpr uint N_FREE = 1u;") != null);
    }
}

test "pair1 i8 low byte matches folded NAX half FMA for every codeword across all 21 rates" {
    // Universal 2^32 proof across all 21 W16 and 11 W18 rates in proof/pair1/Pair1SWAR.lean
    // (f16Fma_folded_unfolded_bit_identical, pair1_*_universal_i8_bound, nax_pack_i8_4_exact).
    const t = std.testing;
    const sample_cws = [_]u32{ 0, 1, 2, 0x00FF, 0x1234, 0x5555, 0x7FFF, 0x8000, 0xAAAA, 0xFFFF };
    const unit_obj = pair_search.Objective{ .mode = .pure, .scale = .{ .inv_sw_h_bits = format.f32ToF16Bits(1.0), .sw_f32 = 1.0 } };
    try t.expectEqual(@as(f32, 0.0), unit_obj.quantized(0.5));
    try t.expectEqual(@as(f32, 2.0), unit_obj.quantized(1.5));
    try t.expectEqual(@as(f32, -2.0), unit_obj.quantized(-1.5));
    for ([_]u32{ 24, 32, 44, 48, 64 }) |n| {
        const rate = format.Rate{ .n = n };
        const obj = pair_search.Objective.init(rate, .pure);
        const inv: f16 = @bitCast(obj.scale.inv_sw_h_bits);
        const p = format.pair1Pair(rate).?;
        try t.expectEqual(@as(f32, 0.0), obj.quantized(0.0));
        try t.expectEqual(@as(f32, 0.0), obj.quantized(-0.0));
        for (sample_cws) |cw| {
            for (format.decodePair(cw, p)) |bits| {
                const w = format.f16BitsToF32(bits);
                const h: f16 = @floatCast(w / 4096);
                const b = @mulAdd(f16, h, inv, 0.375);
                const code: i8 = @bitCast(@as(u8, @truncate(@as(u16, @bitCast(b)))));
                try t.expect(code >= -127 and code <= 127);
                const want = @as(f32, @floatFromInt(code)) * obj.scale.sw_f32;
                try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(obj.quantized(w))));
            }
        }
    }
}

test "pair1 i8 table and polar grid agree at all rates and modes" {
    // Polar radial bounds & wrap-around proved in proof/bento-pair1/PolarSphereViterbi.lean.
    const t = std.testing;
    const sample_cws = [_]usize{ 0, 1, 0x1234, 0x5555, 0xAAAA, 0xFFFF };
    for ([_]u32{ 24, 48, 64 }) |n| {
        const rate = format.Rate{ .n = n };
        const p = format.pair1Pair(rate).?;
        const obj = pair_search.Objective.init(rate, .pure);
        for ([_]pair_search.Pair1I8Aware{ .off, .blend, .pure }) |mode| {
            const words = try decodeTableWords(t.allocator, rate, mode);
            defer t.allocator.free(words);
            var grid = try PolarGrid.init(t.allocator, rate, mode);
            defer grid.deinit(t.allocator);
            try t.expectEqual(65536, words.len);
            for (0..sphere_grid_g) |j| try t.expect(grid.radial_bounds[j] <= grid.radial_bounds[j + 1]);
            for (sample_cws) |cw| {
                const word = words[cw];
                const h = format.decodePair(@intCast(cw), p);
                for (h, [_]f32{ grid.w0[cw], grid.w1[cw] }, 0..) |bits, v, lane| {
                    const w = format.f16BitsToF32(bits);
                    const q = obj.quantized(w);
                    const expected = switch (mode) {
                        .off => w,
                        .pure => q,
                        .blend => (w + q) * 0.5,
                    };
                    try t.expectEqual(format.f32ToF16Bits(expected), @as(u16, @truncate(word >> @intCast(lane * 16))));
                    try t.expectEqual(format.f16BitsToF32(format.f32ToF16Bits(expected)), v);
                }
                const r = @sqrt(grid.w0[cw] * grid.w0[cw] + grid.w1[cw] * grid.w1[cw]);
                try t.expect(r >= grid.radial_bounds[0] and r <= grid.radial_bounds[sphere_grid_g]);
            }
        }
    }
}

test "pair1 i8 midpoint retains joint error gains in one-step candidate searches" {
    // Compare the deployed half midpoint with exact joint SSE (including
    // the codeword-dependent variance) over all predecessor sets at 4 bpw.
    const rate = format.Rate{ .n = 64 };
    const p = format.pair1Pair(rate).?;
    const obj = pair_search.Objective.init(rate, .blend);
    var total = [_]f64{ 0, 0, 0 };
    for (0..256) |state| {
        const target = [_]f32{ (@as(f32, @floatFromInt(state % 16)) - 7.5) / 6, (@as(f32, @floatFromInt(state / 16)) - 7.5) / 6 };
        var best = [_]f32{ std.math.inf(f32), std.math.inf(f32), std.math.inf(f32) };
        var joint: [3]f32 = undefined;
        for (0..256) |a| {
            const raw = format.decodePair(@intCast(a * 256 + state), p);
            const mid = obj.weights(raw);
            var cost = [_]f32{ 0, 0, 0 };
            for (target, raw, mid) |x, bits, m| {
                const dw = x - format.f16BitsToF32(bits);
                const dq = x - obj.quantized(format.f16BitsToF32(bits));
                const dm = x - format.f16BitsToF32(m);
                cost[0] += dw * dw;
                cost[1] += dm * dm;
                cost[2] += (dw * dw + dq * dq) * 0.5;
            }
            for (cost, 0..) |c, k| {
                if (c < best[k]) {
                    best[k] = c;
                    joint[k] = cost[2];
                }
            }
        }
        for (&total, joint) |*sum, j| sum.* += j;
    }
    try std.testing.expect(total[0] > total[2]);
    try std.testing.expect(total[1] - total[2] < 0.1 * (total[0] - total[2]));
}

test "pair1 i8 dense search, fallback, scale and CPU oracle share table values" {
    const t = std.testing;
    const previous = pair_search.i8_aware;
    defer pair_search.i8_aware = previous;
    const rate = format.Rate{ .n = 48 };
    var plan = planFor(rate.n);
    plan.table_rows = 256;
    for ([_]pair_search.Pair1I8Aware{ .blend, .pure }) |mode| {
        pair_search.i8_aware = mode;
        const hdr = try header(t.allocator, rate.n);
        defer t.allocator.free(hdr);
        try t.expect(std.mem.indexOf(u8, hdr, "0.375h") != null);
        inline for (0..4) |i| {
            const src = try switch (i) {
                0 => sourceEx(t.allocator, rate.n, plan, 32, false),
                1 => fpWavaSource(t.allocator, rate.n, plan, 24),
                2 => fallbackPinnedSource(t.allocator, rate.n, plan),
                3 => scaleScoreSource(t.allocator, rate.n, plan, 128),
                else => unreachable,
            };
            defer t.allocator.free(src);
            try t.expect(std.mem.indexOf(u8, src, "dq_tab") != null);
            try t.expect(std.mem.indexOf(u8, src, "pair_dec_pm") == null);
        }
        var search = try pair_search.Search.init(t.allocator, rate);
        defer search.deinit(t.allocator);
        const words = try decodeTableWords(t.allocator, rate, mode);
        defer t.allocator.free(words);
        for (words, 0..) |word, cw| {
            try t.expectEqual(format.f16BitsToF32(@truncate(word)), search.w0[cw]);
            try t.expectEqual(format.f16BitsToF32(@truncate(word >> 16)), search.w1[cw]);
        }
    }
}

test "pair1 i8 hash and hybrid plan paths score via pair_score across all kernels and reject bad rates in header" {
    const t = std.testing;
    const previous = pair_search.i8_aware;
    defer pair_search.i8_aware = previous;

    for ([_]pair_search.Pair1I8Aware{ .off, .blend, .pure }) |mode| {
        pair_search.i8_aware = mode;
        for ([_]u32{ 0, 22, 25, 66 }) |bad_n| {
            try expectError(error.RateUnsupported, header(t.allocator, bad_n));
        }
        // Check table_rows == 0 (planFor(24), planFor(48)) and partial hybrid table_rows == 2 (0 < table_rows < nb).
        const cases = [_]struct { n: u32, plan: Plan, expect_dq: bool }{
            .{ .n = 24, .plan = planFor(24), .expect_dq = false },
            .{ .n = 48, .plan = planFor(48), .expect_dq = false },
            .{ .n = 48, .plan = .{ .tiles = 4, .threads = 128, .table_rows = 2 }, .expect_dq = true },
        };
        for (cases) |c| {
            try t.expect(isValidPlan(c.n, c.plan));
            const hdr = try header(t.allocator, c.n);
            defer t.allocator.free(hdr);
            if (mode == .off) {
                try t.expect(std.mem.indexOf(u8, hdr, "0.375h") == null);
            } else {
                try t.expect(std.mem.indexOf(u8, hdr, "0.375h") != null);
                try t.expect(std.mem.indexOf(u8, hdr, "as_type<char4>(b)") != null);
            }
            inline for (0..5) |k| {
                const src = try switch (k) {
                    0 => sourceEx(t.allocator, c.n, c.plan, 32, false),
                    1 => sourceEx(t.allocator, c.n, c.plan, 32, true),
                    2 => fpWavaSource(t.allocator, c.n, c.plan, 24),
                    3 => fallbackPinnedSource(t.allocator, c.n, c.plan),
                    4 => scaleScoreSource(t.allocator, c.n, c.plan, 128),
                    else => unreachable,
                };
                defer t.allocator.free(src);
                if (mode == .off) {
                    try t.expect(std.mem.indexOf(u8, src, if (k == 1) "4096.0h" else "4096.0f") != null);
                } else {
                    // Hash branch of stepBodyEx must route through pair_score, never raw 4096 scale.
                    try t.expect(std.mem.indexOf(u8, src, "pair_score(h.xz + h.yw)") != null);
                    try t.expect(std.mem.indexOf(u8, src, "4096.0f") == null);
                    try t.expect(std.mem.indexOf(u8, src, "4096.0h") == null);
                    if (c.expect_dq) {
                        try t.expect(std.mem.indexOf(u8, src, "dq_tab") != null);
                    } else {
                        try t.expect(std.mem.indexOf(u8, src, "dq_tab") == null);
                    }
                }
            }
        }
    }
}

test "pair1 window 18 exact plan sizes and int8 scoring" {
    const t = std.testing;
    const previous = pair_search.i8_aware;
    defer pair_search.i8_aware = previous;
    for ([_]pair_search.Pair1I8Aware{ .off, .blend, .pure }) |mode| {
        pair_search.i8_aware = mode;
        for ([_]u32{ 44, 48, 56, 64 }, [_]u32{ 8192, 4096, 2048, 1024 }) |n, states| {
            const plan: Plan = .{ .window = .w18, .threads = 512, .tiles = 1, .table_rows = 0 };
            try t.expect(isValidPlan(n, plan));
            try t.expectEqual(states, shapeOf(n, plan).sm);
            const hdr = try headerWindow(t.allocator, n, plan.window);
            defer t.allocator.free(hdr);
            const body = try sourceEx(t.allocator, n, plan, 32, false);
            defer t.allocator.free(body);
            try t.expectEqual(mode != .off, std.mem.indexOf(u8, hdr, "const half2 b = fma") != null);
            try t.expectEqual(mode == .blend, std.mem.indexOf(u8, hdr, "+ q) * 0.5f") != null);
            try t.expect(std.mem.indexOf(u8, body, "s_bits = 18u - kn") != null);
            try t.expect(std.mem.indexOf(u8, body, "pair_dec_pm") != null);
            try t.expect(std.mem.indexOf(u8, body, "pair_score(pair_dec_pm") == null);
        }
    }
    const w18_plan: Plan = .{ .window = .w18, .threads = 512, .tiles = 1, .table_rows = 0 };
    try expectError(error.RateUnsupported, sourceEx(t.allocator, 42, w18_plan, 32, false));
    try expectError(error.RateUnsupported, sourceEx(t.allocator, 48, w18_plan, 32, true));
    try expectError(error.RateUnsupported, fpWavaSource(t.allocator, 42, w18_plan, 16));
    try expectError(error.RateUnsupported, fallbackPinnedSource(t.allocator, 42, w18_plan));
    try expectError(error.RateUnsupported, scaleScoreSource(t.allocator, 48, w18_plan, 128));
    // W18 FP-WAVA and fallback pinned kernels emit full 18-bit s_bits and uint codeword scratch.
    for ([_]u32{ 44, 48, 56, 64 }) |n| {
        const wava = try fpWavaSource(t.allocator, n, w18_plan, if (n <= 46) 16 else 12);
        defer t.allocator.free(wava);
        try t.expect(std.mem.indexOf(u8, wava, "s_bits = 18u - kn") != null);
        try t.expect(std.mem.indexOf(u8, wava, "threadgroup uint* sh_cw") != null);
        const fb = try fallbackPinnedSource(t.allocator, n, w18_plan);
        defer t.allocator.free(fb);
        try t.expect(std.mem.indexOf(u8, fb, "s_bits = 18u - kn") != null);
        try t.expect(std.mem.indexOf(u8, fb, "threadgroup uint* sh_cw") != null);
    }
}

test "pair_kernel: fallback fences recenter and uses wide lane addresses" {
    const t = std.testing;
    const src = try fallbackPinnedSource(t.allocator, 32, planFor(32));
    defer t.allocator.free(src);
    const recenter = std.mem.indexOf(u8, src, "const float mc =") orelse return error.MissingRecenter;
    try t.expect(std.mem.endsWith(u8, std.mem.trimEnd(u8, src[0..recenter], " \n"), "mem_flags::mem_device);"));
    for ([_][]const u8{ "ulong(gidx) * 2ul", "ulong(tile) * 256ul", "ulong(tile) * 128ul", "pi < 127u", "pi == 126u" }) |part|
        try t.expect(std.mem.indexOf(u8, src, part) != null);
    const scatter = try sphereScatterWavaSource(t.allocator, 64, 8);
    defer t.allocator.free(scatter);
    const scale = try sphereScatterScaleSource(t.allocator, 64);
    defer t.allocator.free(scale);
    for ([_][]const u8{ scatter, scale }) |msl| try t.expect(std.mem.indexOf(u8, msl, "cost >= INF ? INF : cost - sub") != null);
}

// ============================================================================
// W18 Circular 2D-Grid Sphere-Pruned Viterbi + FP-WAVA + Free Every-Step Renorm
// Covers all-TG W18 rates n = 48..80 (K = 3.000..5.000, sm = 256..4096).
// ============================================================================

pub const w18_sphere_min_n: u32 = 48;
pub const w18_sphere_max_n: u32 = 80;
pub const w18_sphere_num_rates: usize = (w18_sphere_max_n - w18_sphere_min_n) / 2 + 1;

pub const W18GridHeader = extern struct {
    g_max: f32,
    inv_cell: f32,
    cell_size: f32,
    r_sq_max: f32,
    radius: u32,
    grid_g: u32,
    grid_off_u32: u32,
    _pad: u32 = 0,
};

pub const W18GridEntry = extern struct {
    cw: u32,
    h0: u16,
    h1: u16,
};

comptime {
    std.debug.assert(@sizeOf(W18GridHeader) == 32);
    std.debug.assert(@sizeOf(W18GridEntry) == 8);
}

pub fn w18SphereEligible(n: u32, dec: format.Decode) bool {
    return n >= w18_sphere_min_n and n <= w18_sphere_max_n and n % 2 == 0 and
        dec.window.effectiveForRate(.{ .n = n }) == .w18 and
        dec.pairForRate(.{ .n = n }) != null;
}

pub fn w18SphereSm(n: u32) u32 {
    const ks = pair_search.ksteps(.{ .n = n });
    return @as(u32, 1) << @intCast(18 - std.mem.min(u8, &ks));
}

pub fn w18SphereBackElemBytes(n: u32) u32 {
    const ks = pair_search.ksteps(.{ .n = n });
    return if (std.mem.max(u8, &ks) <= 8) 1 else 2;
}

pub fn w18SphereThreads(n: u32) u32 {
    const sm = w18SphereSm(n);
    return if (sm >= 2048) 256 else if (sm >= 1024) 128 else 64;
}

pub fn w18SphereGridG(n: u32) u32 {
    return if (n <= 56) 64 else 96;
}

/// Calibrated per-rate lossless 2D circular search radius r(n) for W18 n = 48..80 (K = 3.000..5.000).
/// Chosen so W18 sphere + free every-step renorm matches renormalized dense WAVA-24 within <= 0.005%
/// excess (strictly beating unnormalized dense WAVA-24) with zero fallback steps on held-out real tiles.
pub fn w18SphereRadius(n: u32) f32 {
    const table = [w18_sphere_num_rates]f32{
        0.56, 0.52, 0.50, 0.50, // n = 48, 50, 52, 54 (K = 3.000..3.375)
        0.44, 0.38, 0.38, 0.34, // n = 56, 58, 60, 62 (K = 3.500..3.875)
        0.34, 0.32, 0.32, 0.30, // n = 64, 66, 68, 70 (K = 4.000..4.375)
        0.25, 0.25, 0.24, 0.22, // n = 72, 74, 76, 78 (K = 4.500..4.875)
        0.21,                   // n = 80             (K = 5.000)
    };
    if (n < w18_sphere_min_n or n > w18_sphere_max_n or n % 2 != 0) return 0.56;
    return table[(n - w18_sphere_min_n) / 2];
}

/// Builds one packed GPU buffer `[W18GridHeader | cell_off[G*G + 1] | pad? | W18GridEntry[262144]]`
/// for the given W18 rate, table policy, and `i8_aware` scoring mode (~2.04 MiB).
pub fn buildW18SphereGrid(
    allocator: std.mem.Allocator,
    rate: format.Rate,
    dec: format.Decode,
    mode: pair_search.Pair1I8Aware,
) ![]align(8) u8 {
    if (!w18SphereEligible(rate.n, dec)) return error.RateUnsupported;
    const p = dec.pairForRate(rate) orelse return error.RateUnsupported;
    const objective = pair_search.Objective.initDecode(rate, dec, mode);
    const n_cw: usize = 1 << 18;
    const g: u32 = w18SphereGridG(rate.n);
    const n_cells: usize = @as(usize, g) * g;

    const lut_h = try allocator.alloc([2]u16, n_cw);
    defer allocator.free(lut_h);
    var max_w: f32 = 0.0;
    for (0..n_cw) |cw| {
        const h = objective.weights(format.decodePair(@intCast(cw), p));
        lut_h[cw] = h;
        const w0 = @abs(format.f16BitsToF32(h[0]));
        const w1 = @abs(format.f16BitsToF32(h[1]));
        if (w0 > max_w) max_w = w0;
        if (w1 > max_w) max_w = w1;
    }
    const g_max: f32 = @max(max_w, 3.2);
    const cell_size: f32 = (2.0 * g_max) / @as(f32, @floatFromInt(g));
    const inv_cell: f32 = @as(f32, @floatFromInt(g)) / (2.0 * g_max);
    const r_max: f32 = w18SphereRadius(rate.n);
    const radius: u32 = @intFromFloat(@ceil(r_max * inv_cell));

    const counts = try allocator.alloc(u32, n_cells);
    defer allocator.free(counts);
    @memset(counts, 0);
    const cw_cell = try allocator.alloc(u32, n_cw);
    defer allocator.free(cw_cell);
    const g_i: i32 = @intCast(g);
    for (0..n_cw) |cw| {
        const w0 = format.f16BitsToF32(lut_h[cw][0]);
        const w1 = format.f16BitsToF32(lut_h[cw][1]);
        const cx: u32 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@floor((w0 + g_max) * inv_cell))), 0, g_i - 1));
        const cy: u32 = @intCast(std.math.clamp(@as(i32, @intFromFloat(@floor((w1 + g_max) * inv_cell))), 0, g_i - 1));
        const cid = cy * g + cx;
        cw_cell[cw] = cid;
        counts[cid] += 1;
    }

    const header_u32: usize = @sizeOf(W18GridHeader) / @sizeOf(u32);
    const off_u32: usize = n_cells + 1;
    // Align W18GridEntry array to 8 bytes (even u32 count).
    const grid_off_u32: usize = (header_u32 + off_u32 + 1) & ~@as(usize, 1);
    const total_bytes: usize = grid_off_u32 * @sizeOf(u32) + n_cw * @sizeOf(W18GridEntry);
    const out = try allocator.alignedAlloc(u8, .@"8", total_bytes);
    errdefer allocator.free(out);
    @memset(out[0 .. grid_off_u32 * @sizeOf(u32)], 0);

    const hdr: *W18GridHeader = @ptrCast(@alignCast(out.ptr));
    hdr.* = .{
        .g_max = g_max,
        .inv_cell = inv_cell,
        .cell_size = cell_size,
        .r_sq_max = r_max * r_max,
        .radius = radius,
        .grid_g = g,
        .grid_off_u32 = @intCast(grid_off_u32),
    };

    const cell_off: []u32 = @as([*]u32, @ptrCast(@alignCast(out.ptr + @sizeOf(W18GridHeader))))[0..off_u32];
    cell_off[0] = 0;
    for (0..n_cells) |i| cell_off[i + 1] = cell_off[i] + counts[i];
    std.debug.assert(cell_off[n_cells] == n_cw);

    const cursor = try allocator.alloc(u32, n_cells);
    defer allocator.free(cursor);
    @memcpy(cursor, cell_off[0..n_cells]);

    const entries: []W18GridEntry = @as([*]W18GridEntry, @ptrCast(@alignCast(out.ptr + grid_off_u32 * @sizeOf(u32))))[0..n_cw];
    for (0..n_cw) |cw| {
        const cid = cw_cell[cw];
        const pos = cursor[cid];
        cursor[cid] = pos + 1;
        entries[pos] = .{ .cw = @intCast(cw), .h0 = lut_h[cw][0], .h1 = lut_h[cw][1] };
    }
    return out;
}

pub fn w18SphereHeader(allocator: std.mem.Allocator, n: u32, dec: format.Decode) ![:0]u8 {
    if (!w18SphereEligible(n, dec)) return error.RateUnsupported;
    const base = try headerDecode(allocator, n, dec);
    defer allocator.free(base);
    return std.fmt.allocPrintSentinel(allocator,
        \\{s}
        \\struct W18GridHeader {{
        \\    float g_max;
        \\    float inv_cell;
        \\    float cell_size;
        \\    float r_sq_max;
        \\    uint radius;
        \\    uint grid_g;
        \\    uint grid_off_u32;
        \\    uint _pad;
        \\}};
        \\struct W18GridEntry {{
        \\    uint cw;
        \\    half2 w;
        \\}};
        \\static inline float2 w18_sphere_target(float2 raw) {{
        \\    const float2 limit = float2({d});
        \\    return select(clamp(raw, -limit, limit), float2(0.0f), isnan(raw));
        \\}}
        \\
    , .{ base, pair_search.dense_target_limit }, 0);
}

/// W18 Circular 2D-Grid Sphere-Pruned FP-WAVA with free every-step FP16 cost renormalization.
/// ABI matches `compilePairWavaPipeline(false, ...)`:
///   buffer(0): tiles [n_tiles, 256] float
///   buffer(1): dq_tab -> packed W18GridHeader + cell_off + W18GridEntry[262144]
///   buffer(2): q_tiles [n_tiles, 256] float
///   buffer(3): indices [n_tiles, 128] ushort
///   buffer(4): temp_edges -> backpointers [n_tiles, 128, sm] (uchar for n<=64, ushort for n>=66)
///   buffer(5): temp_costs -> lut [262144] uint (packed half2 weights for fallback + output)
///   buffer(6): fail_meta [1 + 2*n_tiles] atomic_uint (chunk-local tile IDs + pin)
pub fn w18SphereWavaSource(allocator: std.mem.Allocator, n: u32, warm_steps: u32, dec: format.Decode) ![:0]u8 {
    if (!w18SphereEligible(n, dec) or warm_steps == 0 or warm_steps > 127) return error.RateUnsupported;
    const sm = w18SphereSm(n);
    const threads = w18SphereThreads(n);
    const num_sg = threads / 32;
    const use_u8 = w18SphereBackElemBytes(n) == 1;
    const roll: u32 = (@as(u32, pair_search.pairs) - warm_steps) & 127;
    const total_steps = warm_steps + pair_search.pairs;
    const ks = pair_search.ksteps(.{ .n = n });
    const end_len: u32 = @as(u32, 1) << @intCast(18 - ks[0]);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\    constexpr uint THREADS = {d}u;
        \\    constexpr uint NUM_SG = {d}u;
        \\    constexpr uint SM = {d}u;
        \\    constexpr float INF = 65504.0f;
        \\    constexpr uint PACKED_INF = (0x7BFFu << 16u) | 0xFFFFu;
        \\
        \\    const uint tile = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint sg_id = tid >> 5u;
        \\    const uint lane = tid & 31u;
        \\
        \\    const device W18GridHeader* hdr = (const device W18GridHeader*)dq_tab;
        \\    const device uint* cell_off = dq_tab + 8u;
        \\    const device W18GridEntry* grid = (const device W18GridEntry*)(dq_tab + hdr->grid_off_u32);
        \\    const device uint* lut = (const device uint*)temp_costs;
        \\    const device float2* in_t = (const device float2*)(tiles + ulong(tile) * 256ul);
        \\    device {s}* back = (device {s}*)temp_edges + ulong(tile) * 128ul * ulong(SM);
        \\
        \\    const float g_max = hdr->g_max;
        \\    const float inv_cell = hdr->inv_cell;
        \\    const float cell_sz = hdr->cell_size;
        \\    const float r_sq_max = hdr->r_sq_max;
        \\    const int G = int(hdr->grid_g);
        \\    const int R = int(hdr->radius);
        \\
        \\    threadgroup half prev_costs[SM];
        \\    threadgroup atomic_uint next_best[SM];
        \\    threadgroup ushort sh_saved[128];
        \\    threadgroup float red_val[NUM_SG];
        \\    threadgroup uint red_idx[NUM_SG];
        \\    threadgroup atomic_uint sh_any_hit[2];
        \\    threadgroup uint sh_closed;
        \\
        \\    for (uint e = tid; e < SM; e += THREADS) {{
        \\        atomic_store_explicit(&next_best[e], PACKED_INF, memory_order_relaxed);
        \\    }}
        \\    if (tid == 0u) {{
        \\        atomic_store_explicit(&sh_any_hit[0], 0u, memory_order_relaxed);
        \\        atomic_store_explicit(&sh_any_hit[1], 0u, memory_order_relaxed);
        \\    }}
        \\    if (lane == 0u) red_val[sg_id] = 0.0f;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\    for (uint step = 0u; step < {d}u; step++) {{
        \\        const uint pi = (step + {d}u) & 127u;
        \\        const bool first_free = (step == 0u);
        \\        const bool save_back = (step >= {d}u);
        \\        const uint slot = step & 1u;
        \\        const uint kc = uint(KST[pi & 7u]);
        \\        const uint kn = uint(KST[(pi + 1u) & 7u]);
        \\        const uint sb = 18u - kn;
        \\        const uint edges = 1u << sb;
        \\        const uint emask = edges - 1u;
        \\        const float2 tv = w18_sphere_target(in_t[pi]);
        \\        const float t0 = tv.x, t1 = tv.y;
        \\        const float st0 = clamp(t0, -g_max, g_max);
        \\        const float st1 = clamp(t1, -g_max, g_max);
        \\        const int cy0 = clamp(int(floor((st1 + g_max) * inv_cell)), 0, G - 1);
        \\        const int cy_lo = max(0, cy0 - R);
        \\        const int cy_hi = min(G - 1, cy0 + R);
        \\        float pmin = 0.0f;
        \\        if (!first_free) {{
        \\            float mc = INF;
        \\            for (uint s = 0u; s < NUM_SG; s++) mc = fmin(mc, red_val[s]);
        \\            pmin = (mc < INF) ? mc : 0.0f;
        \\        }}
        \\
        \\        uint local_hit = 0u;
        \\        for (int cy = cy_lo; cy <= cy_hi; cy++) {{
        \\            const float y_lo = -g_max + float(cy) * cell_sz;
        \\            const float y_hi = y_lo + cell_sz;
        \\            const float dy = (st1 < y_lo) ? (y_lo - st1) : ((st1 > y_hi) ? (st1 - y_hi) : 0.0f);
        \\            const float rem_sq = r_sq_max - dy * dy;
        \\            if (rem_sq < 0.0f) continue;
        \\            const float rx = sqrt(rem_sq);
        \\            const int cx_lo = clamp(int(floor((st0 - rx + g_max) * inv_cell)), 0, G - 1);
        \\            const int cx_hi = clamp(int(floor((st0 + rx + g_max) * inv_cell)), 0, G - 1);
        \\            const uint start = cell_off[cy * G + cx_lo];
        \\            const uint end = cell_off[cy * G + cx_hi + 1];
        \\            for (uint idx = start + tid; idx < end; idx += THREADS) {{
        \\                const W18GridEntry ge = grid[idx];
        \\                const uint pred = ge.cw >> kc;
        \\                const float pv_raw = first_free ? 0.0f : float(prev_costs[pred]);
        \\                if (pv_raw >= INF) continue;
        \\                const float pv = fmax(0.0f, pv_raw - pmin);
        \\                const float d0 = float(ge.w.x) - t0;
        \\                const float d1 = float(ge.w.y) - t1;
        \\                const float c = fma(d1, d1, fma(d0, d0, pv));
        \\                const ushort cb = as_type<ushort>(half(c));
        \\                if (cb < 0x7BFFu) {{
        \\                    const uint packed = (uint(cb) << 16u) | (ge.cw >> sb);
        \\                    atomic_fetch_min_explicit(&next_best[ge.cw & emask], packed, memory_order_relaxed);
        \\                    local_hit = 1u;
        \\                }}
        \\            }}
        \\        }}
        \\        if (local_hit) atomic_store_explicit(&sh_any_hit[slot], 1u, memory_order_relaxed);
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\        if (atomic_load_explicit(&sh_any_hit[slot], memory_order_relaxed) == 0u) {{
        \\            const uint branches = 1u << kn;
        \\            for (uint e = tid; e < edges; e += THREADS) {{
        \\                float best_c = INF;
        \\                uint best_a = 0u;
        \\                for (uint a = 0u; a < branches; a++) {{
        \\                    const uint cw = (a << sb) | e;
        \\                    const uint pred = cw >> kc;
        \\                    const float pv_raw = first_free ? 0.0f : float(prev_costs[pred]);
        \\                    if (pv_raw >= INF) continue;
        \\                    const float pv = fmax(0.0f, pv_raw - pmin);
        \\                    const half2 w = as_type<half2>(lut[cw]);
        \\                    const float d0 = float(w.x) - t0;
        \\                    const float d1 = float(w.y) - t1;
        \\                    const float c = fma(d1, d1, fma(d0, d0, pv));
        \\                    if (c < best_c) {{ best_c = c; best_a = a; }}
        \\                }}
        \\                const uint packed = (uint(as_type<ushort>(half(fmin(best_c, INF)))) << 16u) | best_a;
        \\                atomic_store_explicit(&next_best[e], packed, memory_order_relaxed);
        \\            }}
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        }}
        \\
        \\        const ulong back_base = ulong(pi) * ulong(SM);
        \\        float lmin = INF;
        \\        for (uint e = tid; e < edges; e += THREADS) {{
        \\            const uint pk = atomic_load_explicit(&next_best[e], memory_order_relaxed);
        \\            atomic_store_explicit(&next_best[e], PACKED_INF, memory_order_relaxed);
        \\            const half ch = as_type<half>(ushort(pk >> 16u));
        \\            prev_costs[e] = ch;
        \\            lmin = fmin(lmin, float(ch));
        \\            if (save_back) back[back_base + ulong(e)] = {s}(pk & {s});
        \\        }}
        \\        lmin = simd_min(lmin);
        \\        if (lane == 0u) red_val[sg_id] = lmin;
        \\        if (tid == 0u) atomic_store_explicit(&sh_any_hit[slot ^ 1u], 0u, memory_order_relaxed);
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\
        \\    float lv = INF; uint li = 0xFFFFFFFFu;
        \\    for (uint e = tid; e < {d}u; e += THREADS) {{
        \\        const float v = float(prev_costs[e]);
        \\        if (v < lv) {{ lv = v; li = e; }}
        \\    }}
        \\    for (uint off = 16u; off > 0u; off >>= 1u) {{
        \\        const float ov = simd_shuffle_down(lv, off);
        \\        const uint oi = simd_shuffle_down(li, off);
        \\        if (ov < lv || (ov == lv && oi < li)) {{ lv = ov; li = oi; }}
        \\    }}
        \\    if (lane == 0u) {{ red_val[sg_id] = lv; red_idx[sg_id] = li; }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\
        \\    threadgroup uint* sh_cw = (threadgroup uint*)next_best;
        \\    if (tid == 0u) {{
        \\        float bv = INF; uint bi = 0xFFFFFFFFu;
        \\        for (uint s = 0u; s < NUM_SG; s++) {{
        \\            if (red_val[s] < bv || (red_val[s] == bv && red_idx[s] < bi)) {{ bv = red_val[s]; bi = red_idx[s]; }}
        \\        }}
        \\        uint cur_start = (bv < INF && bi != 0xFFFFFFFFu) ? bi : 0u;
        \\        uint o0 = 0u;
        \\        bool closed = false;
        \\        if (bv < INF && bi != 0xFFFFFFFFu) {{
        \\            for (uint hop = 1u; hop <= 3u; hop++) {{
        \\                if (float(prev_costs[cur_start]) >= INF) {{
        \\                    o0 = (hop == 1u) ? 0u : o0;
        \\                    closed = false;
        \\                    break;
        \\                }}
        \\                uint edge = cur_start;
        \\                bool merged = false;
        \\                bool dead = false;
        \\                for (int pi = 127; pi >= 0; pi--) {{
        \\                    if (hop == 2u && edge == uint(sh_saved[uint(pi)])) {{
        \\                        merged = true;
        \\                        break;
        \\                    }}
        \\                    const uint kc = uint(KST[pi & 7]);
        \\                    const uint kn = uint(KST[(pi + 1) & 7]);
        \\                    const uint sb = 18u - kn;
        \\                    const uint br = uint(back[ulong(pi) * ulong(SM) + ulong(edge)]);
        \\                    if (br >= (1u << kn)) {{ dead = true; break; }}
        \\                    const uint cw = (br << sb) | edge;
        \\                    if (hop == 1u) sh_saved[uint(pi)] = ushort(edge);
        \\                    sh_cw[uint(pi)] = cw;
        \\                    edge = cw >> kc;
        \\                }}
        \\                if (dead) {{
        \\                    o0 = (hop == 1u) ? 0u : o0;
        \\                    closed = false;
        \\                    break;
        \\                }}
        \\                if (hop == 1u) o0 = edge;
        \\                if (merged || edge == cur_start) {{
        \\                    closed = true;
        \\                    break;
        \\                }}
        \\                cur_start = edge;
        \\            }}
        \\        }}
        \\        sh_closed = closed ? 1u : 0u;
        \\        if (!closed) {{
        \\            const uint idx = atomic_fetch_add_explicit(fail_meta, 1u, memory_order_relaxed);
        \\            ((device uint*)fail_meta)[1u + ulong(idx) * 2ul] = tile;
        \\            ((device uint*)fail_meta)[2u + ulong(idx) * 2ul] = o0;
        \\        }}
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if (sh_closed != 0u) {{
        \\        for (uint pi = tid; pi < 128u; pi += THREADS) {{
        \\            const uint cw = sh_cw[pi];
        \\            indices[ulong(tile) * 128ul + pi] = ushort(cw);
        \\            ((device float2*)q_tiles)[ulong(tile) * 128ul + pi] = float2(as_type<half2>(lut[cw]));
        \\        }}
        \\    }}
        \\
    , .{
        threads,
        num_sg,
        sm,
        if (use_u8) "uchar" else "ushort",
        if (use_u8) "uchar" else "ushort",
        total_steps,
        roll,
        warm_steps,
        if (use_u8) "uchar" else "ushort",
        if (use_u8) "0xFFu" else "0xFFFFu",
        end_len,
    });
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Zero-traceback 128-step W18 Circular 2D-Grid Sphere scale probe for `globalScaleBatch`.
/// ABI matches `compilePairPipeline(...)`:
///   buffer(0): tiles [n_tiles, 256] float
///   buffer(1): dq_tab -> packed W18GridHeader + cell_off + W18GridEntry[262144]
///   buffer(2): q_tiles -> tile_sse [n_tiles] float
///   buffer(5): temp_costs -> lut [262144] uint (for rare dense-step fallback)
pub fn w18SphereScaleSource(allocator: std.mem.Allocator, n: u32, dec: format.Decode) ![:0]u8 {
    if (!w18SphereEligible(n, dec)) return error.RateUnsupported;
    const sm = w18SphereSm(n);
    const threads = w18SphereThreads(n);
    const num_sg = threads / 32;
    const ks = pair_search.ksteps(.{ .n = n });
    const end_len: u32 = @as(u32, 1) << @intCast(18 - ks[0]);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\    constexpr uint THREADS = {d}u;
        \\    constexpr uint NUM_SG = {d}u;
        \\    constexpr uint SM = {d}u;
        \\    constexpr float INF = 65504.0f;
        \\    constexpr uint PACKED_INF = (0x7BFFu << 16u) | 0xFFFFu;
        \\
        \\    const uint tile = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint sg_id = tid >> 5u;
        \\    const uint lane = tid & 31u;
        \\
        \\    const device W18GridHeader* hdr = (const device W18GridHeader*)dq_tab;
        \\    const device uint* cell_off = dq_tab + 8u;
        \\    const device W18GridEntry* grid = (const device W18GridEntry*)(dq_tab + hdr->grid_off_u32);
        \\    const device uint* lut = (const device uint*)temp_costs;
        \\    const device float2* in_t = (const device float2*)(tiles + ulong(tile) * 256ul);
        \\
        \\    const float g_max = hdr->g_max;
        \\    const float inv_cell = hdr->inv_cell;
        \\    const float cell_sz = hdr->cell_size;
        \\    const float r_sq_max = hdr->r_sq_max;
        \\    const int G = int(hdr->grid_g);
        \\    const int R = int(hdr->radius);
        \\
        \\    threadgroup half prev_costs[SM];
        \\    threadgroup atomic_uint next_best[SM];
        \\    threadgroup float red_val[NUM_SG];
        \\    threadgroup atomic_uint sh_any_hit[2];
        \\
        \\    for (uint e = tid; e < SM; e += THREADS) {{
        \\        atomic_store_explicit(&next_best[e], PACKED_INF, memory_order_relaxed);
        \\    }}
        \\    if (tid == 0u) {{
        \\        atomic_store_explicit(&sh_any_hit[0], 0u, memory_order_relaxed);
        \\        atomic_store_explicit(&sh_any_hit[1], 0u, memory_order_relaxed);
        \\    }}
        \\    if (lane == 0u) red_val[sg_id] = 0.0f;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\    float total_shift = 0.0f;
        \\    for (uint step = 0u; step < 128u; step++) {{
        \\        const bool first_free = (step == 0u);
        \\        const uint slot = step & 1u;
        \\        const uint kc = uint(KST[step & 7u]);
        \\        const uint kn = uint(KST[(step + 1u) & 7u]);
        \\        const uint sb = 18u - kn;
        \\        const uint edges = 1u << sb;
        \\        const uint emask = edges - 1u;
        \\        const float2 raw_t = in_t[step];
        \\        const float2 tv = select(clamp(raw_t, float2(-120.0f), float2(120.0f)), float2(0.0f), isnan(raw_t) || isinf(raw_t));
        \\        const float t0 = tv.x, t1 = tv.y;
        \\        const float st0 = clamp(t0, -g_max, g_max);
        \\        const float st1 = clamp(t1, -g_max, g_max);
        \\        const int cy0 = clamp(int(floor((st1 + g_max) * inv_cell)), 0, G - 1);
        \\        const int cy_lo = max(0, cy0 - R);
        \\        const int cy_hi = min(G - 1, cy0 + R);
        \\        float pmin = 0.0f;
        \\        if (!first_free) {{
        \\            float mc = INF;
        \\            for (uint s = 0u; s < NUM_SG; s++) mc = fmin(mc, red_val[s]);
        \\            pmin = (mc < INF) ? mc : 0.0f;
        \\            total_shift += pmin;
        \\        }}
        \\
        \\        uint local_hit = 0u;
        \\        for (int cy = cy_lo; cy <= cy_hi; cy++) {{
        \\            const float y_lo = -g_max + float(cy) * cell_sz;
        \\            const float y_hi = y_lo + cell_sz;
        \\            const float dy = (st1 < y_lo) ? (y_lo - st1) : ((st1 > y_hi) ? (st1 - y_hi) : 0.0f);
        \\            const float rem_sq = r_sq_max - dy * dy;
        \\            if (rem_sq < 0.0f) continue;
        \\            const float rx = sqrt(rem_sq);
        \\            const int cx_lo = clamp(int(floor((st0 - rx + g_max) * inv_cell)), 0, G - 1);
        \\            const int cx_hi = clamp(int(floor((st0 + rx + g_max) * inv_cell)), 0, G - 1);
        \\            const uint start = cell_off[cy * G + cx_lo];
        \\            const uint end = cell_off[cy * G + cx_hi + 1];
        \\            for (uint idx = start + tid; idx < end; idx += THREADS) {{
        \\                const W18GridEntry ge = grid[idx];
        \\                const uint pred = ge.cw >> kc;
        \\                const float pv_raw = first_free ? 0.0f : float(prev_costs[pred]);
        \\                if (pv_raw >= INF) continue;
        \\                const float pv = fmax(0.0f, pv_raw - pmin);
        \\                const float d0 = float(ge.w.x) - t0;
        \\                const float d1 = float(ge.w.y) - t1;
        \\                const float c = fma(d1, d1, fma(d0, d0, pv));
        \\                const ushort cb = as_type<ushort>(half(c));
        \\                if (cb < 0x7BFFu) {{
        \\                    const uint packed = (uint(cb) << 16u);
        \\                    atomic_fetch_min_explicit(&next_best[ge.cw & emask], packed, memory_order_relaxed);
        \\                    local_hit = 1u;
        \\                }}
        \\            }}
        \\        }}
        \\        if (local_hit) atomic_store_explicit(&sh_any_hit[slot], 1u, memory_order_relaxed);
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
        \\        if (atomic_load_explicit(&sh_any_hit[slot], memory_order_relaxed) == 0u) {{
        \\            const uint branches = 1u << kn;
        \\            for (uint e = tid; e < edges; e += THREADS) {{
        \\                float best_c = INF;
        \\                for (uint a = 0u; a < branches; a++) {{
        \\                    const uint cw = (a << sb) | e;
        \\                    const uint pred = cw >> kc;
        \\                    const float pv_raw = first_free ? 0.0f : float(prev_costs[pred]);
        \\                    if (pv_raw >= INF) continue;
        \\                    const float pv = fmax(0.0f, pv_raw - pmin);
        \\                    const half2 w = as_type<half2>(lut[cw]);
        \\                    const float d0 = float(w.x) - t0;
        \\                    const float d1 = float(w.y) - t1;
        \\                    const float c = fma(d1, d1, fma(d0, d0, pv));
        \\                    if (c < best_c) best_c = c;
        \\                }}
        \\                atomic_store_explicit(&next_best[e], uint(as_type<ushort>(half(fmin(best_c, INF)))) << 16u, memory_order_relaxed);
        \\            }}
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        }}
        \\
        \\        float lmin = INF;
        \\        for (uint e = tid; e < edges; e += THREADS) {{
        \\            const uint pk = atomic_load_explicit(&next_best[e], memory_order_relaxed);
        \\            atomic_store_explicit(&next_best[e], PACKED_INF, memory_order_relaxed);
        \\            const half ch = as_type<half>(ushort(pk >> 16u));
        \\            prev_costs[e] = ch;
        \\            lmin = fmin(lmin, float(ch));
        \\        }}
        \\        lmin = simd_min(lmin);
        \\        if (lane == 0u) red_val[sg_id] = lmin;
        \\        if (tid == 0u) atomic_store_explicit(&sh_any_hit[slot ^ 1u], 0u, memory_order_relaxed);
        \\        threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\
        \\    if (tid == 0u) {{
        \\        float final_min = INF;
        \\        for (uint s = 0u; s < NUM_SG; s++) final_min = fmin(final_min, red_val[s]);
        \\        q_tiles[tile] = (final_min < INF) ? (total_shift + final_min) : 1e30f;
        \\    }}
        \\    (void)indices;
        \\    (void)temp_edges;
        \\    (void){d}u;
        \\
    , .{ threads, num_sg, sm, end_len });
    return out.toOwnedSliceSentinel(allocator, 0);
}

test "pair_kernel: W18 circular 2D-grid sphere geometry, grid build, and source" {
    const t = std.testing;
    const tables = @import("sushi_trellis").codebook_tables;
    const v3_dec = format.Decode{ .codebook = .pair1, .window = .w18, .table = tables.indexOf("pair1-w18-v3") };
    const v2_dec = format.Decode{ .codebook = .pair1, .window = .w16_18, .table = tables.indexOf("pair1-v2") };

    try t.expect(!w18SphereEligible(46, v3_dec));
    try t.expect(!w18SphereEligible(46, v2_dec));
    try t.expect(!w18SphereEligible(48, .{ .codebook = .pair1, .window = .w16 }));

    var n: u32 = w18_sphere_min_n;
    while (n <= w18_sphere_max_n) : (n += 2) {
        try t.expect(w18SphereEligible(n, v3_dec));
        try t.expect(w18SphereEligible(n, v2_dec));
        const sm = w18SphereSm(n);
        try t.expect(sm >= 256 and sm <= 4096);
        try t.expectEqual(@as(u32, if (n <= 64) 1 else 2), w18SphereBackElemBytes(n));
        try t.expect(w18SphereRadius(n) >= 0.20 and w18SphereRadius(n) <= 0.60);

        const hdr = try w18SphereHeader(t.allocator, n, v3_dec);
        defer t.allocator.free(hdr);
        try t.expect(std.mem.indexOf(u8, hdr, "struct W18GridEntry") != null);

        const wava = try w18SphereWavaSource(t.allocator, n, 24, v3_dec);
        defer t.allocator.free(wava);
        try t.expect(std.mem.indexOf(u8, wava, "atomic_fetch_min_explicit") != null);
        try t.expect(std.mem.indexOf(u8, wava, "sh_any_hit[slot ^ 1u]") != null);

        const scale = try w18SphereScaleSource(t.allocator, n, v3_dec);
        defer t.allocator.free(scale);
        try t.expect(std.mem.indexOf(u8, scale, "total_shift += pmin") != null);
    }

    // Verify packed 2D grid preserves all 2^18 codewords exactly once with objective weights.
    const rate = format.Rate{ .n = 64 };
    const buf = try buildW18SphereGrid(t.allocator, rate, v3_dec, .blend);
    defer t.allocator.free(buf);
    const hdr: *const W18GridHeader = @ptrCast(@alignCast(buf.ptr));
    try t.expectEqual(@as(u32, 96), hdr.grid_g);
    const cell_off: []const u32 = @as([*]const u32, @ptrCast(@alignCast(buf.ptr + @sizeOf(W18GridHeader))))[0 .. hdr.grid_g * hdr.grid_g + 1];
    try t.expectEqual(@as(u32, 0), cell_off[0]);
    try t.expectEqual(@as(u32, 1 << 18), cell_off[hdr.grid_g * hdr.grid_g]);
    const entries: []const W18GridEntry = @as([*]const W18GridEntry, @ptrCast(@alignCast(buf.ptr + hdr.grid_off_u32 * @sizeOf(u32))))[0 .. 1 << 18];
    const seen = try t.allocator.alloc(u8, 1 << 18);
    defer t.allocator.free(seen);
    @memset(seen, 0);
    const p = v3_dec.pairForRate(rate).?;
    const obj = pair_search.Objective.initDecode(rate, v3_dec, .blend);
    for (entries) |e| {
        try t.expect(e.cw < (1 << 18));
        seen[e.cw] += 1;
        const w = obj.weights(format.decodePair(e.cw, p));
        try t.expectEqual(w[0], e.h0);
        try t.expectEqual(w[1], e.h1);
    }
    for (seen) |c| try t.expectEqual(@as(u8, 1), c);

    // Verify fpWavaSourceDecode emits a device-memory barrier before periodic re-centering writes
    // even when !pins_device and !inScratch() (W16 n=48 and W18 1-tile n=48).
    const w16_n48 = try fpWavaSourceDecode(
        t.allocator,
        48,
        .{ .window = .w16, .threads = 128, .tiles = 1, .table_rows = 0 },
        32,
        false,
        .{ .codebook = .pair1, .window = .w16 },
    );
    defer t.allocator.free(w16_n48);
    const w18_n48 = try fpWavaSourceDecode(
        t.allocator,
        48,
        .{ .window = .w18, .threads = 512, .tiles = 1, .table_rows = 0 },
        32,
        false,
        v3_dec,
    );
    defer t.allocator.free(w18_n48);
    for ([_][]const u8{ w16_n48, w18_n48 }) |src| {
        const mc_pos = std.mem.indexOf(u8, src, "const float mc =") orelse return error.TestUnexpectedResult;
        const dev_bar = std.mem.lastIndexOf(u8, src[0..mc_pos], "mem_flags::mem_device") orelse return error.TestUnexpectedResult;
        try t.expect(dev_bar < mc_pos);
    }
}
