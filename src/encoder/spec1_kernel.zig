//! SPEC1 scalar trellis Metal search kernels (Split-Fallback FP-WAVA + sparse pinned fallback +
//! zero-traceback `scale256`).
//!
//! Operates on 256 scalar weights per tile (`w` in 12..16, `rate.n` even in 24..128) with exact
//! `format.decodeHashMask` arithmetic (`(cw * mult) & mask -> half2 sum * scale`), 0 format changes,
//! and 100% `--resume` / `policyKey` hot-swap compatibility.
const std = @import("std");
const format = @import("sushi_exl3").format;
const encode = @import("encode.zig");

const tg_bytes: u64 = 32768;

pub const CostMode = enum {
    /// Both ping-pong half cost rows live in threadgroup SRAM (`tiles * 2 * cost_stride * 2 <= 32 KiB`).
    tg_double,
    /// Single 16384-half cost row (`32 KiB`) in threadgroup SRAM, caching predecessors in registers (1024 threads).
    tg_single,
    /// Ping-pong half cost rows live in device `temp_costs` (`tiles == 1`).
    global,
};

pub const Plan = struct {
    tiles: u32,
    threads: u32,
    cost_mode: CostMode,
};

pub const PhasePack = struct {
    kc: u32,
    kn: u32,
    sb: u32,
    edges: u32,
    kk: u32,
    /// Group of consecutive states sharing one predecessor (`min(edges / threads, 1 << kc)` for single, or `edges / threads`).
    gsz: u32,
    /// Number of blocks per thread (`1` for tg_double/global, `edges / (threads * gsz)` for tg_single).
    blocks: u32,
    /// Backpointers packed per byte: 4 (2-bit), 2 (4-bit), or 1 (8-bit).
    pack: u32,
    bits: u32,
    row_bytes: u32,
};

pub const Shape = struct {
    w: u32,
    ks: [8]u8,
    k_min: u32,
    k_max: u32,
    sm: u32,
    edges_min: u32,
    /// Per-tile half stride in each ping-pong bank (`max(sm, 512)` for `tg_double` so dead bank aliases `sh_cw[256]+sh_saved[256]`).
    cost_stride: u32,
    /// Backpointer row stride in bytes (multiple of 4).
    row_bytes: u32,
    /// True when threadgroup SRAM cannot hold `sh_meta[tiles]` alongside `costs` and uses `temp_costs` instead.
    meta_device: bool,
    phases: [8]PhasePack,
};

fn floorPow2(x: u32) u32 {
    return if (x == 0) 0 else @as(u32, 1) << @intCast(31 - @clz(x));
}

pub fn ksteps(rate: format.Rate) [8]u8 {
    var ks: [8]u8 = undefined;
    for (&ks, 0..) |*k, i| k.* = @intCast(rate.freshBits(i));
    return ks;
}

/// Whether `rate` and `dec` can use SPEC1 Lever 1 (`FP-WAVA` + `spec1_fb256` + `scale256`).
pub fn wavaEligible(rate: format.Rate, dec: format.Decode) bool {
    if (dec.codebook != .spec1) return false;
    if (!encode.runnableRate(rate)) return false;
    const w: u32 = dec.window.bits();
    if (w < 12 or w > 16) return false;
    const code = encode.Code.of(dec, rate) orelse return false;
    if (code != .hash_mask) return false;
    const ks = ksteps(rate);
    const k_max: u32 = std.mem.max(u8, &ks);
    if (k_max >= w) return false;
    const edges_min: u32 = @as(u32, 1) << @intCast(w - k_max);
    return edges_min >= 32;
}

/// Rate-adaptive scalar warmup `W` (multiple of 8) so `FP-WAVA` matches or beats shipped `TB64`.
pub fn defaultWarmup(rate: format.Rate) u32 {
    if (rate.n <= 30) return 48;
    if (rate.n <= 62) return 32;
    if (rate.n <= 78) return 24;
    return 16;
}

fn singleRegsOk(w: u32, ks: [8]u8, threads: u32) bool {
    for (0..8) |i| {
        const kc: u32 = ks[i];
        const kn: u32 = ks[(i + 1) & 7];
        const edges: u32 = @as(u32, 1) << @intCast(w - kn);
        const kk: u32 = @as(u32, 1) << @intCast(kn);
        if (edges < threads or kk > 32) return false;
        const gsz = @min(edges / threads, @as(u32, 1) << @intCast(kc));
        if (gsz <= 1) return false;
        const blocks = edges / (threads * gsz);
        if (blocks * kk > 32) return false;
    }
    return true;
}

pub fn planFor(rate: format.Rate, window: format.Window, cap_in: u32) Plan {
    const w: u32 = window.bits();
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    const k_max: u32 = std.mem.max(u8, &ks);
    const sm: u32 = @as(u32, 1) << @intCast(w - k_min);
    const edges_min: u32 = @as(u32, 1) << @intCast(w - k_max);
    const cap = floorPow2(@min(cap_in, 1024));
    const max_t = @min(edges_min, cap);

    if (sm >= 32768) {
        return .{ .tiles = 1, .threads = @min(@as(u32, 256), max_t), .cost_mode = .global };
    }
    if (sm == 16384) {
        if (max_t >= 1024 and singleRegsOk(w, ks, 1024)) {
            return .{ .tiles = 1, .threads = 1024, .cost_mode = .tg_single };
        }
        return .{ .tiles = 1, .threads = @min(@as(u32, 256), max_t), .cost_mode = .global };
    }
    if (sm == 8192) {
        return .{ .tiles = 1, .threads = @min(@as(u32, 512), max_t), .cost_mode = .tg_double };
    }
    if (sm == 4096) {
        const tiles: u32 = if (max_t >= 64) 2 else 1;
        return .{ .tiles = tiles, .threads = @min(@as(u32, 512), max_t), .cost_mode = .tg_double };
    }
    if (sm == 2048) {
        const tiles: u32 = if (max_t >= 64) 2 else 1;
        return .{ .tiles = tiles, .threads = @min(@as(u32, 512), max_t), .cost_mode = .tg_double };
    }
    // sm <= 1024: up to 4 tiles/TG, keeping cost_stride = max(sm, 512) -> <= 16 KiB TG SRAM.
    const tiles: u32 = @min(@as(u32, 4), @max(@as(u32, 1), max_t / 32));
    const threads: u32 = @max(tiles * 32, @min(@as(u32, 256), max_t));
    return .{ .tiles = tiles, .threads = threads, .cost_mode = .tg_double };
}

pub fn fallbackPlan(plan: Plan) Plan {
    return .{
        .tiles = 1,
        .threads = plan.threads,
        .cost_mode = plan.cost_mode,
    };
}

pub fn shapeOf(rate: format.Rate, window: format.Window, plan: Plan) Shape {
    const w: u32 = window.bits();
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    const k_max: u32 = std.mem.max(u8, &ks);
    const sm: u32 = @as(u32, 1) << @intCast(w - k_min);
    const edges_min: u32 = @as(u32, 1) << @intCast(w - k_max);
    const cost_stride: u32 = if (plan.cost_mode == .tg_double) @max(sm, 512) else sm;

    var phases: [8]PhasePack = undefined;
    var max_rb: u32 = 0;
    for (0..8) |i| {
        const kc: u32 = ks[i];
        const kn: u32 = ks[(i + 1) & 7];
        const sb: u32 = w - kn;
        const edges: u32 = @as(u32, 1) << @intCast(sb);
        const kk: u32 = @as(u32, 1) << @intCast(kn);
        const gsz: u32 = if (plan.cost_mode == .tg_single)
            @min(edges / plan.threads, @as(u32, 1) << @intCast(kc))
        else
            edges / plan.threads;
        const blocks: u32 = if (plan.cost_mode == .tg_single) edges / (plan.threads * gsz) else 1;
        const pack: u32 = if (kn <= 2 and gsz >= 4) 4 else if (kn <= 4 and gsz >= 2) 2 else 1;
        const bits: u32 = if (pack == 4) 2 else if (pack == 2) 4 else 8;
        const rb: u32 = edges / pack;
        max_rb = @max(max_rb, rb);
        phases[i] = .{
            .kc = kc,
            .kn = kn,
            .sb = sb,
            .edges = edges,
            .kk = kk,
            .gsz = gsz,
            .blocks = blocks,
            .pack = pack,
            .bits = bits,
            .row_bytes = rb,
        };
    }
    const row_bytes = ((max_rb + 3) / 4) * 4;
    const meta_device: bool = switch (plan.cost_mode) {
        .tg_double => @as(u64, plan.tiles) * 2 * cost_stride * 2 + 4 * @as(u64, plan.tiles) > tg_bytes,
        .tg_single => true,
        .global => false,
    };
    return .{
        .w = w,
        .ks = ks,
        .k_min = k_min,
        .k_max = k_max,
        .sm = sm,
        .edges_min = edges_min,
        .cost_stride = cost_stride,
        .row_bytes = row_bytes,
        .meta_device = meta_device,
        .phases = phases,
    };
}

pub fn isValidPlan(rate: format.Rate, window: format.Window, plan: Plan) bool {
    const w: u32 = window.bits();
    if (w < 12 or w > 16 or !encode.runnableRate(rate)) return false;
    if (plan.tiles == 0 or plan.threads < 32 or plan.threads > 1024) return false;
    if (!std.math.isPowerOfTwo(plan.threads)) return false;
    if (@as(u64, plan.tiles) * 32 > plan.threads) return false;
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    const k_max: u32 = std.mem.max(u8, &ks);
    if (k_max >= w) return false;
    const sm: u32 = @as(u32, 1) << @intCast(w - k_min);
    const edges_min: u32 = @as(u32, 1) << @intCast(w - k_max);
    if (plan.threads > edges_min) return false;
    return switch (plan.cost_mode) {
        .tg_double => blk: {
            const stride: u64 = @max(sm, 512);
            break :blk @as(u64, plan.tiles) * 2 * stride * 2 <= tg_bytes;
        },
        .tg_single => plan.tiles == 1 and plan.threads == 1024 and sm == 16384 and singleRegsOk(w, ks, 1024),
        .global => plan.tiles == 1,
    };
}

/// Device `temp_costs` bytes per launched tile needed by `plan`/`shape`.
pub fn tempCostsBytes(shape: Shape, plan: Plan, launch_rows: usize) usize {
    return switch (plan.cost_mode) {
        .global => launch_rows * 2 * @as(usize, shape.cost_stride) * @sizeOf(u16),
        .tg_double, .tg_single => if (shape.meta_device) launch_rows * @sizeOf(u32) else 16,
    };
}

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
    std.mem.sort([2]u8, out[0..count], {}, struct {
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

fn phaseForVariant(shape: Shape, kc: u32, kn: u32) PhasePack {
    for (shape.phases) |ph| {
        if (ph.kc == kc and ph.kn == kn) return ph;
    }
    unreachable;
}

pub fn header(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, plan: Plan) ![:0]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const shape = shapeOf(rate, window, plan);
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);
    try out.appendSlice(allocator,
        \\static inline float spec1_dec_hm(uint p, uint mask, float scale) {
        \\    const half2 h = as_type<half2>(p & mask);
        \\    return float(h.x + h.y) * scale;
        \\}
        \\
    );
    try out.print(allocator, "constant uchar KST[8] = {{{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}}};\n", .{
        shape.ks[0], shape.ks[1], shape.ks[2], shape.ks[3],
        shape.ks[4], shape.ks[5], shape.ks[6], shape.ks[7],
    });
    try out.print(allocator, "constant uchar VAR[8] = {{{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}}};\n", .{
        v.of[0], v.of[1], v.of[2], v.of[3],
        v.of[4], v.of[5], v.of[6], v.of[7],
    });
    try out.print(allocator, "constant uchar PACK_SHIFT[8] = {{{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}}};\n", .{
        std.math.log2_int(u32, shape.phases[0].pack),
        std.math.log2_int(u32, shape.phases[1].pack),
        std.math.log2_int(u32, shape.phases[2].pack),
        std.math.log2_int(u32, shape.phases[3].pack),
        std.math.log2_int(u32, shape.phases[4].pack),
        std.math.log2_int(u32, shape.phases[5].pack),
        std.math.log2_int(u32, shape.phases[6].pack),
        std.math.log2_int(u32, shape.phases[7].pack),
    });
    try out.print(allocator, "constant uchar PACK_BITS[8] = {{{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}}};\n", .{
        shape.phases[0].bits, shape.phases[1].bits, shape.phases[2].bits, shape.phases[3].bits,
        shape.phases[4].bits, shape.phases[5].bits, shape.phases[6].bits, shape.phases[7].bits,
    });
    return out.toOwnedSliceSentinel(allocator, 0);
}

const EmitCtx = struct {
    out: *std.ArrayList(u8),
    a: std.mem.Allocator,
    plan: Plan,
    shape: Shape,
    hm: format.HashMask,
    is_fallback: bool = false,

    fn w(self: EmitCtx, comptime fmt: []const u8, args: anytype) !void {
        try self.out.print(self.a, fmt, args);
    }

    fn metaAt(self: EmitCtx, idx: []const u8) !void {
        if (self.shape.meta_device) {
            if (self.is_fallback) {
                try self.w("((device uint*)temp_costs)[fidx]", .{});
            } else {
                try self.w("((device uint*)temp_costs)[grp * {d}u + ({s})]", .{ self.plan.tiles, idx });
            }
        } else {
            try self.w("sh_meta[{s}]", .{idx});
        }
    }

    fn barMeta(self: EmitCtx) []const u8 {
        return if (self.shape.meta_device or self.plan.cost_mode == .global)
            "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
        else
            "threadgroup_barrier(mem_flags::mem_threadgroup);";
    }

    fn barStep(self: EmitCtx, final_step: bool) []const u8 {
        return if (final_step or self.plan.cost_mode == .global)
            "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
        else
            "threadgroup_barrier(mem_flags::mem_threadgroup);";
    }

    fn costAddr(self: EmitCtx, buf_expr: []const u8, j: usize) !void {
        switch (self.plan.cost_mode) {
            .tg_double => try self.w("costs + ({d}u + ({s})) * {d}u", .{ j * 2, buf_expr, self.shape.cost_stride }),
            .tg_single => try self.w("costs", .{}),
            .global => try self.w("costs + ulong({s}) * {d}u", .{ buf_expr, self.shape.cost_stride }),
        }
    }

    /// Emits step 0 (unpinned for FP-WAVA/scale, pinned at `pin0` for `spec1_fb256`).
    fn emitFirst(self: EmitCtx, ph: PhasePack, write_back: bool, pinned: bool) !void {
        const m = self.plan.tiles;
        const pa_step: u32 = (@as(u32, 1) << @intCast(ph.sb)) *% self.hm.mult;
        const bpb: u32 = ph.gsz / ph.pack;

        if (self.plan.cost_mode == .tg_single) {
            try self.w(
                \\
                \\            for (uint bi = 0u; bi < {d}u; bi++) {{
                \\                const uint e0 = (bi * {d}u + tid) * {d}u;
                \\                for (uint dw = 0u; dw < {d}u; dw++) {{
                \\                    uint pk = 0u;
                \\                    for (uint dd = 0u; dd < {d}u; dd++) {{
                \\                        const uint e = e0 + dw * {d}u + dd;
                \\                        float best = INF;
                \\                        uint bf = 0u;
                \\                        uint p = e * 0x{x}u;
                \\                        for (uint a = 0u; a < {d}u; a++) {{
                \\                            const uint cw = (a << {d}u) | e;
                \\                            float err = INF;
                \\
            , .{ ph.blocks, self.plan.threads, ph.gsz, bpb, ph.pack, ph.pack, self.hm.mult, ph.kk, ph.sb });
            if (pinned) {
                try self.w(
                    \\                            if ((cw >> {d}u) == pin0) {{
                    \\                                const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                    \\                                err = min(d * d, MAX_FIN);
                    \\                            }}
                    \\
                , .{ ph.kc, self.hm.mask, self.hm.scale });
            } else {
                try self.w(
                    \\                            const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                    \\                            err = min(d * d, INF);
                    \\
                , .{ self.hm.mask, self.hm.scale });
            }
            try self.w(
                \\                            if (err < best) {{ best = err; bf = a; }}
                \\                            p += 0x{x}u;
                \\                        }}
                \\                        costs[e] = half(best);
                \\                        pk |= (bf << (dd * {d}u));
                \\                    }}
                \\
            , .{ pa_step, ph.bits });
            if (write_back) {
                try self.w(
                    \\                    if (keep) back_base[ulong(ri) * {d}u + (bi * {d}u + tid) * {d}u + dw] = uchar(pk);
                    \\
                , .{ self.shape.row_bytes, self.plan.threads, bpb });
            }
            try self.w("                }}\n            }}\n", .{});
            return;
        }

        // tg_double or global
        const cost_ptr_ty: []const u8 = if (self.plan.cost_mode == .global) "device half*" else "threadgroup half*";
        try self.w("\n            const uint ebase = tid * {d}u;\n", .{ph.gsz});
        for (0..m) |j| {
            try self.w("            {s} c_dst_{d} = ", .{ cost_ptr_ty, j });
            try self.costAddr("0u", j);
            try self.w(";\n", .{});
        }
        try self.w(
            \\            for (uint dw = 0u; dw < {d}u; dw++) {{
            \\                uint pk[{d}];
            \\                for (uint j = 0u; j < {d}u; j++) pk[j] = 0u;
            \\                for (uint dd = 0u; dd < {d}u; dd++) {{
            \\                    const uint e = ebase + dw * {d}u + dd;
            \\                    float best[{d}];
            \\                    uint bf[{d}];
            \\                    for (uint j = 0u; j < {d}u; j++) {{ best[j] = INF; bf[j] = 0u; }}
            \\                    uint p = e * 0x{x}u;
            \\                    for (uint a = 0u; a < {d}u; a++) {{
            \\
        , .{ bpb, m, m, ph.pack, ph.pack, m, m, m, self.hm.mult, ph.kk });
        if (pinned) {
            try self.w(
                \\                        const uint cw = (a << {d}u) | e;
                \\                        if ((cw >> {d}u) == pin0) {{
                \\                            const float v = spec1_dec_hm(p, 0x{x}u, {d}.0f);
                \\                            const float d = v - t_0;
                \\                            const float err = min(d * d, MAX_FIN);
                \\                            if (err < best[0]) {{ best[0] = err; bf[0] = a; }}
                \\                        }}
                \\
            , .{ ph.sb, ph.kc, self.hm.mask, self.hm.scale });
        } else {
            try self.w("                        const float v = spec1_dec_hm(p, 0x{x}u, {d}.0f);\n", .{ self.hm.mask, self.hm.scale });
            for (0..m) |j| {
                try self.w(
                    \\                        {{ const float d = v - t_{d}; const float err = min(d * d, INF); if (err < best[{d}]) {{ best[{d}] = err; bf[{d}] = a; }} }}
                    \\
                , .{ j, j, j, j });
            }
        }
        try self.w(
            \\                        p += 0x{x}u;
            \\                    }}
            \\
        , .{pa_step});
        for (0..m) |j| {
            try self.w(
                \\                    c_dst_{d}[e] = half(best[{d}]);
                \\                    pk[{d}] |= (bf[{d}] << (dd * {d}u));
                \\
            , .{ j, j, j, j, ph.bits });
        }
        try self.w("                }}\n", .{});
        if (write_back) {
            for (0..m) |j| {
                try self.w(
                    \\                if (keep) back_base[{d}ul + ulong(ri) * {d}u + tid * {d}u + dw] = uchar(pk[{d}]);
                    \\
                , .{ @as(u64, j) * 256 * @as(u64, self.shape.row_bytes), self.shape.row_bytes, bpb, j });
            }
        }
        try self.w("            }}\n", .{});
    }

    /// Emits a general DP step `step >= 1`.
    fn emitStep(self: EmitCtx, ph: PhasePack, write_back: bool) !void {
        const m = self.plan.tiles;
        const pa_step: u32 = (@as(u32, 1) << @intCast(ph.sb)) *% self.hm.mult;
        const bpb: u32 = ph.gsz / ph.pack;

        if (self.plan.cost_mode == .tg_single) {
            try self.w(
                \\
                \\            half prevs[{d}][{d}];
                \\            #pragma clang loop unroll(full)
                \\            for (uint bi = 0u; bi < {d}u; bi++) {{
                \\                const uint e0 = (bi * {d}u + tid) * {d}u;
                \\                #pragma clang loop unroll(full)
                \\                for (uint pf = 0u; pf < {d}u; pf++) {{
                \\                    const uint pred = ((pf << {d}u) | e0) >> {d}u;
                \\                    prevs[bi][pf] = costs[pred];
                \\                }}
                \\            }}
                \\            threadgroup_barrier(mem_flags::mem_threadgroup);
                \\            for (uint bi = 0u; bi < {d}u; bi++) {{
                \\                const uint e0 = (bi * {d}u + tid) * {d}u;
                \\                for (uint dw = 0u; dw < {d}u; dw++) {{
                \\                    uint pk = 0u;
                \\                    for (uint dd = 0u; dd < {d}u; dd++) {{
                \\                        const uint e = e0 + dw * {d}u + dd;
                \\                        float best = INF;
                \\                        uint bf = 0u;
                \\                        uint p = e * 0x{x}u;
                \\                        #pragma clang loop unroll(full)
                \\                        for (uint a = 0u; a < {d}u; a++) {{
                \\                            const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                \\                            const float err = fma(d, d, float(prevs[bi][a]));
                \\                            if (err < best) {{ best = err; bf = a; }}
                \\                            p += 0x{x}u;
                \\                        }}
                \\                        costs[e] = half(min(best, INF));
                \\                        pk |= (bf << (dd * {d}u));
                \\                    }}
                \\
            , .{
                ph.blocks, ph.kk, ph.blocks, self.plan.threads, ph.gsz, ph.kk, ph.sb, ph.kc,
                ph.blocks, self.plan.threads, ph.gsz, bpb, ph.pack, ph.pack, self.hm.mult,
                ph.kk, self.hm.mask, self.hm.scale, pa_step, ph.bits,
            });
            if (write_back) {
                try self.w(
                    \\                    if (keep) back_base[ulong(ri) * {d}u + (bi * {d}u + tid) * {d}u + dw] = uchar(pk);
                    \\
                , .{ self.shape.row_bytes, self.plan.threads, bpb });
            }
            try self.w("                }}\n            }}\n", .{});
            return;
        }

        // tg_double or global: group `gi = min(gsz, 1 << kc)` consecutive states sharing one predecessor per `a`!
        const gi: u32 = @min(ph.gsz, @as(u32, 1) << @intCast(ph.kc));
        const cost_ptr_ty: []const u8 = if (self.plan.cost_mode == .global) "device half*" else "threadgroup half*";
        const unroll_a: []const u8 = if (ph.kk <= 16) "#pragma clang loop unroll(full)" else "";

        try self.w(
            \\
            \\            const uint ebase = tid * {d}u;
            \\            float best[{d}];
            \\
        , .{ ph.gsz, m * ph.gsz });
        if (write_back) {
            try self.w(
                \\            uchar bf[{d}];
                \\            for (uint g = 0u; g < {d}u; g++) {{ best[g] = INF; bf[g] = 0u; }}
                \\
            , .{ m * ph.gsz, m * ph.gsz });
        } else {
            try self.w("            for (uint g = 0u; g < {d}u; g++) best[g] = INF;\n", .{m * ph.gsz});
        }
        for (0..m) |j| {
            try self.w("            const {s} c_prev_{d} = ", .{ cost_ptr_ty, j });
            try self.costAddr("prev_buf", j);
            try self.w(";\n            {s} c_curr_{d} = ", .{ cost_ptr_ty, j });
            try self.costAddr("curr", j);
            try self.w(";\n", .{});
        }
        try self.w(
            \\            uint p_base = ebase * 0x{x}u;
            \\            {s}
            \\            for (uint a = 0u; a < {d}u; a++) {{
            \\                uint p = p_base;
            \\
        , .{ self.hm.mult, unroll_a, ph.kk });

        var gb: u32 = 0;
        while (gb * gi < ph.gsz) : (gb += 1) {
            try self.w("                ", .{});
            for (0..m) |j| {
                try self.w("const float prev{d}_{d} = float(c_prev_{d}[((a << {d}u) | (ebase + {d}u)) >> {d}u]); ", .{
                    j, gb, j, ph.sb, gb * gi, ph.kc,
                });
            }
            try self.w("\n", .{});
            for (gb * gi..(gb + 1) * gi) |g| {
                try self.w("                {{ const float v = spec1_dec_hm(p, 0x{x}u, {d}.0f);", .{ self.hm.mask, self.hm.scale });
                for (0..m) |j| {
                    const bi = j * ph.gsz + g;
                    if (write_back) {
                        try self.w(" {{ const float d = v - t_{d}; const float err = fma(d, d, prev{d}_{d}); if (err < best[{d}]) {{ best[{d}] = err; bf[{d}] = uchar(a); }} }}", .{
                            j, j, gb, bi, bi, bi,
                        });
                    } else {
                        try self.w(" {{ const float d = v - t_{d}; best[{d}] = fmin(best[{d}], fma(d, d, prev{d}_{d})); }}", .{
                            j, bi, bi, j, gb,
                        });
                    }
                }
                if (g + 1 < ph.gsz) {
                    try self.w(" }} p += 0x{x}u;\n", .{self.hm.mult});
                } else {
                    try self.w(" }}\n", .{});
                }
            }
        }
        try self.w("                p_base += 0x{x}u;\n            }}\n", .{pa_step});

        // Store costs (vectorized half4/half2 when aligned) and packed backpointers.
        const sw: u32 = if (ph.gsz % 4 == 0 and self.plan.cost_mode == .tg_double) 4 else if (ph.gsz % 2 == 0 and self.plan.cost_mode == .tg_double) 2 else 1;
        for (0..m) |j| {
            try self.w("            ", .{});
            if (sw == 4) {
                var v: u32 = 0;
                while (v < ph.gsz / 4) : (v += 1) {
                    const b = j * ph.gsz + v * 4;
                    try self.w("((threadgroup half4*)c_curr_{d})[(ebase >> 2u) + {d}u] = half4(min(best[{d}], INF), min(best[{d}], INF), min(best[{d}], INF), min(best[{d}], INF)); ", .{
                        j, v, b, b + 1, b + 2, b + 3,
                    });
                }
            } else if (sw == 2) {
                var v: u32 = 0;
                while (v < ph.gsz / 2) : (v += 1) {
                    const b = j * ph.gsz + v * 2;
                    try self.w("((threadgroup half2*)c_curr_{d})[(ebase >> 1u) + {d}u] = half2(min(best[{d}], INF), min(best[{d}], INF)); ", .{
                        j, v, b, b + 1,
                    });
                }
            } else {
                for (0..ph.gsz) |g| {
                    try self.w("c_curr_{d}[ebase + {d}u] = half(min(best[{d}], INF)); ", .{ j, g, j * ph.gsz + g });
                }
            }
            try self.w("\n", .{});
            if (write_back) {
                try self.w("            if (keep) {{ ", .{});
                for (0..bpb) |dw| {
                    try self.w("back_base[{d}ul + ulong(ri) * {d}u + tid * {d}u + {d}u] = uchar(", .{
                        @as(u64, j) * 256 * @as(u64, self.shape.row_bytes),
                        self.shape.row_bytes,
                        bpb,
                        dw,
                    });
                    for (0..ph.pack) |dd| {
                        const bi = j * ph.gsz + dw * ph.pack + dd;
                        if (dd > 0) try self.w(" | ", .{});
                        if (dd == 0) {
                            try self.w("uint(bf[{d}])", .{bi});
                        } else {
                            try self.w("(uint(bf[{d}]) << {d}u)", .{ bi, dd * ph.bits });
                        }
                    }
                    try self.w("); ", .{});
                }
                try self.w("}}\n", .{});
            }
        }
    }

    /// Emits cost re-centering for `s0_len` states at a step where `ri % 8 == 0`.
    fn emitRecenter(self: EmitCtx, track_dead: bool, accum_shift: bool) !void {
        const m = self.plan.tiles;
        const s0_len: u32 = @as(u32, 1) << @intCast(self.shape.w - self.shape.ks[0]);
        const s0_len4: u32 = s0_len / 4;
        const is_global = self.plan.cost_mode == .global;

        try self.w(
            \\            if ((tid >> 5u) < {d}u) {{
            \\                const uint j = tid >> 5u;
            \\                const uint lane = tid & 31u;
            \\                float lmin = INF;
            \\
        , .{m});
        if (is_global) {
            try self.w(
                \\                const device half4* c4 = (const device half4*)(costs + ulong(curr) * {d}u);
                \\
            , .{self.shape.cost_stride});
        } else if (self.plan.cost_mode == .tg_single) {
            try self.w(
                \\                const threadgroup half4* c4 = (const threadgroup half4*)costs;
                \\
            , .{});
        } else {
            try self.w(
                \\                const threadgroup half4* c4 = (const threadgroup half4*)costs + (j * 2u + curr) * {d}u;
                \\
            , .{self.shape.cost_stride / 4});
        }
        try self.w(
            \\                for (uint e4 = lane; e4 < {d}u; e4 += 32u) {{
            \\                    const half4 hv = c4[e4];
            \\                    lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
            \\                }}
            \\                const float sv = simd_min(lmin);
            \\
        , .{s0_len4});
        if (accum_shift) {
            try self.w("                const float mv = sv >= INF ? 0.0f : sv;\n                shift_acc += mv;\n", .{});
            try self.w("                if (lane == 0u) ", .{});
            try self.metaAt("j");
            try self.w(" = as_type<uint>(mv);\n", .{});
        } else {
            try self.w("                if (lane == 0u) ", .{});
            try self.metaAt("j");
            try self.w(" = as_type<uint>(sv);\n", .{});
        }
        try self.w(
            \\            }}
            \\            {s}
            \\            for (uint j = 0u; j < {d}u; j++) {{
            \\                const float mc_raw = as_type<float>(
        , .{ self.barMeta(), m });
        try self.metaAt("j");
        try self.w(");\n", .{});
        if (track_dead) {
            try self.w("                if (mc_raw >= INF) tile_dead[j] = true;\n", .{});
        }
        try self.w("                const float mc = mc_raw >= INF ? 0.0f : mc_raw;\n", .{});
        if (is_global) {
            try self.w("                device half4* c4 = (device half4*)(costs + ulong(curr) * {d}u);\n", .{self.shape.cost_stride});
        } else if (self.plan.cost_mode == .tg_single) {
            try self.w("                threadgroup half4* c4 = (threadgroup half4*)costs;\n", .{});
        } else {
            try self.w("                threadgroup half4* c4 = (threadgroup half4*)costs + (j * 2u + curr) * {d}u;\n", .{self.shape.cost_stride / 4});
        }
        try self.w(
            \\                for (uint e4 = tid; e4 < {d}u; e4 += {d}u) {{
            \\                    const float4 fv = float4(c4[e4]);
            \\                    c4[e4] = half4(select(fv - mc, float4(INF), fv >= INF));
            \\                }}
            \\            }}
            \\            {s}
            \\
        , .{ s0_len4, self.plan.threads, self.barStep(false) });
    }
};

/// Split-Fallback Fixed-Point WAVA (`FP-WAVA`) kernel body for SPEC1 (`n` even in 24..128, `w` in 12..16).
/// Runs `warm_steps` warmup steps (`256 - warm_steps .. 255`) with zero `temp_edges` writes, re-centers
/// before step 0 and every 64 main steps, runs the 256-step main pass writing packed backpointers, and
/// closes via fixed-point hops 1..3. Non-closing or outlier/NaN/Inf (`|t| > 20`) tiles are recorded in
/// `fail_meta` (`buffer(6)`) for sparse `fallbackPinnedSource`.
pub fn fpWavaSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, hm: format.HashMask, plan: Plan, warm_steps: u32) ![:0]u8 {
    if (warm_steps == 0 or warm_steps > 128 or warm_steps % 8 != 0) return error.RateUnsupported;
    const shape = shapeOf(rate, window, plan);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const c = EmitCtx{ .out = &out, .a = allocator, .plan = plan, .shape = shape, .hm = hm };
    const m = plan.tiles;
    const s0_len: u32 = @as(u32, 1) << @intCast(shape.w - shape.ks[0]);
    const s0_len4: u32 = s0_len / 4;
    const roll: u32 = (256 - warm_steps) & 255;
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);

    try c.w(
        \\    const uint grp = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float* in_base = tiles + ulong(grp * {d}u) * 256u;
        \\    device uchar* back_base = (device uchar*)temp_edges + ulong(grp * {d}u) * 256u * {d}u;
        \\
    , .{ m, m, shape.row_bytes });

    switch (plan.cost_mode) {
        .tg_double => {
            try c.w(
                \\    threadgroup ulong costs_qwords[{d}u];
                \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
                \\
            , .{m * shape.cost_stride / 2});
            if (!shape.meta_device) try c.w("    threadgroup uint sh_meta[{d}];\n", .{m});
        },
        .tg_single => {
            try c.w(
                \\    threadgroup ulong costs_qwords[{d}u];
                \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
                \\
            , .{shape.cost_stride / 4});
        },
        .global => {
            try c.w(
                \\    device half* costs = (device half*)temp_costs + ulong(grp) * 2u * {d}u;
                \\    threadgroup uint sh_meta[1];
                \\    threadgroup ushort sh_tb[512];
                \\
            , .{shape.cost_stride});
        },
    }

    try c.w(
        \\    const float INF = 65504.0f;
        \\    const uint roll = {d}u;
        \\    bool tile_dead[{d}];
        \\    for (uint j = 0u; j < {d}u; j++) tile_dead[j] = false;
        \\    uint curr = 0u;
        \\    {{
        \\        const uint ri = roll;
        \\        const bool keep = false;
        \\        (void)keep;
        \\        
    , .{ roll, m, m });
    for (0..m) |j| {
        try c.w("const float t_{d} = in_base[{d}u + ri]; if (isnan(t_{d}) || isinf(t_{d}) || fabs(t_{d}) > 20.0f) tile_dead[{d}] = true; ", .{ j, j * 256, j, j, j, j });
    }
    try c.w("\n        switch (VAR[ri & 7u]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        const ph = phaseForVariant(shape, vv[0], vv[1]);
        try c.w("        case {d}: {{", .{vi});
        try c.emitFirst(ph, false, false);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\    }}
        \\    {s}
        \\    for (uint step = 1u; step < {d}u; step++) {{
        \\        if (step == {d}u || (step > {d}u && ((step - {d}u) & 63u) == 0u)) {{
        \\
    , .{ c.barStep(false), warm_steps + 256, warm_steps, warm_steps, warm_steps });
    try c.emitRecenter(true, false);
    try c.w(
        \\        }}
        \\        const uint ri = (step + roll) & 255u;
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        (void)prev_buf;
        \\        const bool keep = (step >= {d}u);
        \\        
    , .{warm_steps});
    for (0..m) |j| {
        try c.w("const float t_{d} = in_base[{d}u + ri]; if (isnan(t_{d}) || isinf(t_{d}) || fabs(t_{d}) > 20.0f) tile_dead[{d}] = true; ", .{ j, j * 256, j, j, j, j });
    }
    try c.w("\n        switch (VAR[ri & 7u]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        const ph = phaseForVariant(shape, vv[0], vv[1]);
        try c.w("        case {d}: {{", .{vi});
        try c.emitStep(ph, true);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\        if (step == {d}u) {{ threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }} else {{ {s} }}
        \\    }}
        \\    if ((tid >> 5u) < {d}u) {{
        \\        const uint j = tid >> 5u;
        \\        const uint tile = grp * {d}u + j;
        \\        const uint lane = tid & 31u;
        \\        const device uchar* back = (const device uchar*)temp_edges + ulong(tile) * 256u * {d}u;
        \\        float lbest = INF; uint lidx = 0xFFFFFFFFu;
        \\
    , .{ warm_steps + 255, c.barStep(false), m, m, shape.row_bytes });

    switch (plan.cost_mode) {
        .tg_double => try c.w(
            \\        const threadgroup half* c_end = costs + (j * 2u + curr) * {d}u;
            \\        const threadgroup half4* c4 = (const threadgroup half4*)c_end;
            \\
        , .{shape.cost_stride}),
        .tg_single => try c.w(
            \\        const threadgroup half4* c4 = (const threadgroup half4*)costs;
            \\
        , .{}),
        .global => try c.w(
            \\        const device half* c_end = costs + ulong(curr) * {d}u;
            \\        const device half4* c4 = (const device half4*)c_end;
            \\
        , .{shape.cost_stride}),
    }

    try c.w(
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
        \\        const bool dead = tile_dead[j] || (sv0 >= INF);
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\
    , .{s0_len4});

    switch (plan.cost_mode) {
        .tg_double => try c.w(
            \\        threadgroup ushort* sh_cw = (threadgroup ushort*)(costs + (j * 2u + (1u - curr)) * {d}u);
            \\        threadgroup ushort* sh_saved = sh_cw + 256u;
            \\
        , .{shape.cost_stride}),
        .tg_single => try c.w(
            \\        threadgroup ushort* sh_cw = (threadgroup ushort*)costs;
            \\        threadgroup ushort* sh_saved = sh_cw + 256u;
            \\
        , .{}),
        .global => try c.w(
            \\        threadgroup ushort* sh_cw = sh_tb;
            \\        threadgroup ushort* sh_saved = sh_tb + 256u;
            \\
        , .{}),
    }

    try c.w(
        \\        uint closed_u = 0u;
        \\        uint o0_out = 0u;
        \\        if (lane == 0u && !dead) {{
        \\            uint cur_start = (si0 == 0xFFFFFFFFu) ? 0u : si0;
        \\            uint o0 = 0u;
        \\            bool closed = false;
        \\            for (uint hop = 1u; hop <= 3u; hop++) {{
        \\
    , .{});
    if (plan.cost_mode != .tg_single) {
        try c.w("                if (float(c_end[cur_start]) >= INF) break;\n", .{});
    }
    try c.w(
        \\                uint edge = cur_start;
        \\                bool merged = false;
        \\                for (int ri = 255; ri >= 0; ri--) {{
        \\                    if (hop == 2u && edge == uint(sh_saved[uint(ri)])) {{
        \\                        merged = true;
        \\                        break;
        \\                    }}
        \\                    const uint bph = uint(ri) & 7u;
        \\                    const uint kc = uint(KST[bph]);
        \\                    const uint kn = uint(KST[(bph + 1u) & 7u]);
        \\                    const uint sb = {d}u - kn;
        \\                    const uint psh = uint(PACK_SHIFT[bph]);
        \\                    const uint pbits = uint(PACK_BITS[bph]);
        \\                    const uint pmask = (1u << psh) - 1u;
        \\                    const uint raw_b = uint(back[ulong(ri) * {d}u + (edge >> psh)]);
        \\                    const uint bfresh = (raw_b >> ((edge & pmask) * pbits)) & ((1u << kn) - 1u);
        \\                    const uint cw = (bfresh << sb) | edge;
        \\                    if (hop == 1u) sh_saved[uint(ri)] = ushort(edge);
        \\                    sh_cw[uint(ri)] = ushort(cw);
        \\                    edge = cw >> kc;
        \\                }}
        \\                if (hop == 1u) o0 = edge;
        \\                if (merged || edge == cur_start) {{
        \\                    closed = true;
        \\                    break;
        \\                }}
        \\                cur_start = edge;
        \\            }}
        \\            closed_u = closed ? 1u : 0u;
        \\            o0_out = o0;
        \\        }}
        \\        const uint ok = simd_broadcast_first(closed_u);
        \\        if (ok != 0u) {{
        \\            simdgroup_barrier(mem_flags::mem_threadgroup);
        \\            for (uint ri = lane; ri < 256u; ri += 32u) {{
        \\                const uint cw = uint(sh_cw[ri]);
        \\                indices[tile * 256u + ri] = ushort(cw);
        \\                q_tiles[tile * 256u + ri] = spec1_dec_hm(cw * 0x{x}u, 0x{x}u, {d}.0f);
        \\            }}
        \\        }} else if (lane == 0u) {{
        \\            const uint idx = atomic_fetch_add_explicit(fail_meta, 1u, memory_order_relaxed);
        \\            ((device uint*)fail_meta)[1u + idx * 2u] = tile;
        \\            ((device uint*)fail_meta)[2u + idx * 2u] = dead ? 0u : o0_out;
        \\        }}
        \\    }}
        \\
    , .{ shape.w, shape.row_bytes, hm.mult, hm.mask, hm.scale });
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Sparse 1-tile-per-TG exact pinned 256-step fallback kernel (`spec1_fb256`) for rare non-closing or
/// outlier/NaN/Inf tiles recorded in `fail_meta` (`buffer(6)`). Sanitizes targets (`NaN -> 0`, clamp to
/// `[-56, 56]`) and re-centers every 8 steps so costs never saturate FP16 and every tile closes with
/// 100% bit-valid tail-biting (`start_state == end_state == pin0`).
pub fn fallbackPinnedSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, hm: format.HashMask, plan_in: Plan) ![:0]u8 {
    const plan = fallbackPlan(plan_in);
    const shape = shapeOf(rate, window, plan);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const c = EmitCtx{ .out = &out, .a = allocator, .plan = plan, .shape = shape, .hm = hm, .is_fallback = true };
    const s0_mask: u32 = (@as(u32, 1) << @intCast(shape.w - shape.ks[0])) - 1;
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);

    try c.w(
        \\    const uint fidx = threadgroup_position_in_grid.x;
        \\    const uint nfail = atomic_load_explicit(fail_meta, memory_order_relaxed);
        \\    if (fidx >= nfail) return;
        \\    const uint tile = ((const device uint*)fail_meta)[1u + fidx * 2u];
        \\    const uint pin0 = ((const device uint*)fail_meta)[2u + fidx * 2u] & 0x{x}u;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float* in0 = tiles + ulong(tile) * 256u;
        \\    device uchar* back_base = (device uchar*)temp_edges + ulong(fidx) * 256u * {d}u;
        \\
    , .{ s0_mask, shape.row_bytes });

    switch (plan.cost_mode) {
        .tg_double => {
            try c.w(
                \\    threadgroup ulong costs_qwords[{d}u];
                \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
                \\
            , .{shape.cost_stride / 2});
            if (!shape.meta_device) try c.w("    threadgroup uint sh_meta[1];\n", .{});
        },
        .tg_single => {
            try c.w(
                \\    threadgroup ulong costs_qwords[{d}u];
                \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
                \\
            , .{shape.cost_stride / 4});
        },
        .global => {
            try c.w(
                \\    device half* costs = (device half*)temp_costs + ulong(fidx) * 2u * {d}u;
                \\    threadgroup uint sh_meta[1];
                \\    threadgroup ushort sh_tb[256];
                \\
            , .{shape.cost_stride});
        },
    }

    try c.w(
        \\    const bool keep = true;
        \\    const float INF = 65504.0f;
        \\    const float MAX_FIN = 65472.0f;
        \\    uint curr = 0u;
        \\    {{
        \\        const uint ri = 0u;
        \\        const float raw0 = in0[0];
        \\        const float t_0 = select(clamp(raw0, -56.0f, 56.0f), 0.0f, isnan(raw0));
        \\        switch (VAR[0]) {{
        \\
    , .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        const ph = phaseForVariant(shape, vv[0], vv[1]);
        try c.w("        case {d}: {{", .{vi});
        try c.emitFirst(ph, true, true);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\    }}
        \\    {s}
        \\    for (uint ri = 1u; ri < 256u; ri++) {{
        \\        if ((ri & 7u) == 0u) {{
        \\
    , .{c.barStep(false)});
    try c.emitRecenter(false, false);
    try c.w(
        \\        }}
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        (void)prev_buf;
        \\        const float raw_t = in0[ri];
        \\        const float t_0 = select(clamp(raw_t, -56.0f, 56.0f), 0.0f, isnan(raw_t));
        \\        switch (VAR[ri & 7u]) {{
        \\
    , .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        const ph = phaseForVariant(shape, vv[0], vv[1]);
        try c.w("        case {d}: {{", .{vi});
        try c.emitStep(ph, true);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\        if (ri == 255u) {{ threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device); }} else {{ {s} }}
        \\    }}
        \\    if (tid < 32u) {{
        \\        const uint lane = tid;
        \\
    , .{c.barStep(false)});

    switch (plan.cost_mode) {
        .tg_double => try c.w("        threadgroup ushort* sh_cw = (threadgroup ushort*)(costs + (1u - curr) * {d}u);\n", .{shape.cost_stride}),
        .tg_single => try c.w("        threadgroup ushort* sh_cw = (threadgroup ushort*)costs;\n", .{}),
        .global => try c.w("        threadgroup ushort* sh_cw = sh_tb;\n", .{}),
    }

    try c.w(
        \\        if (lane == 0u) {{
        \\            uint edge = pin0;
        \\            for (int ri = 255; ri >= 0; ri--) {{
        \\                const uint bph = uint(ri) & 7u;
        \\                const uint kc = uint(KST[bph]);
        \\                const uint kn = uint(KST[(bph + 1u) & 7u]);
        \\                const uint sb = {d}u - kn;
        \\                const uint psh = uint(PACK_SHIFT[bph]);
        \\                const uint pbits = uint(PACK_BITS[bph]);
        \\                const uint pmask = (1u << psh) - 1u;
        \\                const uint raw_b = uint(back_base[ulong(ri) * {d}u + (edge >> psh)]);
        \\                const uint bfresh = (raw_b >> ((edge & pmask) * pbits)) & ((1u << kn) - 1u);
        \\                const uint cw = (bfresh << sb) | edge;
        \\                sh_cw[uint(ri)] = ushort(cw);
        \\                edge = cw >> kc;
        \\            }}
        \\        }}
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        for (uint ri = lane; ri < 256u; ri += 32u) {{
        \\            const uint cw = uint(sh_cw[ri]);
        \\            indices[tile * 256u + ri] = ushort(cw);
        \\            q_tiles[tile * 256u + ri] = spec1_dec_hm(cw * 0x{x}u, 0x{x}u, {d}.0f);
        \\        }}
        \\    }}
        \\
    , .{ shape.w, shape.row_bytes, hm.mult, hm.mask, hm.scale });
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Zero-traceback, zero-`temp_edges` re-centered 256-step Viterbi SSE kernel for `SPEC1` `globalScaleBatch`.
/// Writes one `float` tile SSE per tile to `q_tiles[tile]` (`buffer(2)`).
pub fn scaleScoreSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, hm: format.HashMask, plan: Plan) ![:0]u8 {
    const shape = shapeOf(rate, window, plan);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const c = EmitCtx{ .out = &out, .a = allocator, .plan = plan, .shape = shape, .hm = hm };
    const m = plan.tiles;
    const s0_len: u32 = @as(u32, 1) << @intCast(shape.w - shape.ks[0]);
    const s0_len4: u32 = s0_len / 4;
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);

    try c.w(
        \\    (void)indices; (void)temp_edges;
        \\    const uint grp = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float* in_base = tiles + ulong(grp * {d}u) * 256u;
        \\
    , .{m});

    switch (plan.cost_mode) {
        .tg_double => {
            try c.w(
                \\    threadgroup ulong costs_qwords[{d}u];
                \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
                \\
            , .{m * shape.cost_stride / 2});
            if (!shape.meta_device) try c.w("    threadgroup uint sh_meta[{d}];\n", .{m});
        },
        .tg_single => {
            try c.w(
                \\    threadgroup ulong costs_qwords[{d}u];
                \\    threadgroup half* costs = (threadgroup half*)costs_qwords;
                \\
            , .{shape.cost_stride / 4});
        },
        .global => {
            try c.w(
                \\    device half* costs = (device half*)temp_costs + ulong(grp) * 2u * {d}u;
                \\    threadgroup uint sh_meta[1];
                \\
            , .{shape.cost_stride});
        },
    }

    try c.w(
        \\    const float INF = 65504.0f;
        \\    float shift_acc = 0.0f;
        \\    uint curr = 0u;
        \\    {{
        \\        const uint ri = 0u;
        \\        
    , .{});
    for (0..m) |j| try c.w("const float t_{d} = in_base[{d}u + ri]; ", .{ j, j * 256 });
    try c.w("\n        switch (VAR[0]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        const ph = phaseForVariant(shape, vv[0], vv[1]);
        try c.w("        case {d}: {{", .{vi});
        try c.emitFirst(ph, false, false);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\    }}
        \\    {s}
        \\    for (uint ri = 1u; ri < 256u; ri++) {{
        \\        if ((ri & 31u) == 0u) {{
        \\
    , .{c.barStep(false)});
    try c.emitRecenter(false, true);
    try c.w(
        \\        }}
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        (void)prev_buf;
        \\        
    , .{});
    for (0..m) |j| try c.w("const float t_{d} = in_base[{d}u + ri]; ", .{ j, j * 256 });
    try c.w("\n        switch (VAR[ri & 7u]) {{\n", .{});
    for (vs[0..v.count], 0..) |vv, vi| {
        const ph = phaseForVariant(shape, vv[0], vv[1]);
        try c.w("        case {d}: {{", .{vi});
        try c.emitStep(ph, false);
        try c.w(" }} break;\n", .{});
    }
    try c.w(
        \\        }}
        \\        {s}
        \\    }}
        \\    if ((tid >> 5u) < {d}u) {{
        \\        const uint j = tid >> 5u;
        \\        const uint lane = tid & 31u;
        \\        float lmin = INF;
        \\
    , .{ c.barStep(false), m });

    switch (plan.cost_mode) {
        .tg_double => try c.w("        const threadgroup half4* c4 = (const threadgroup half4*)costs + (j * 2u + curr) * {d}u;\n", .{shape.cost_stride / 4}),
        .tg_single => try c.w("        const threadgroup half4* c4 = (const threadgroup half4*)costs;\n", .{}),
        .global => try c.w("        const device half4* c4 = (const device half4*)(costs + ulong(curr) * {d}u);\n", .{shape.cost_stride}),
    }

    try c.w(
        \\        for (uint e4 = lane; e4 < {d}u; e4 += 32u) {{
        \\            const half4 hv = c4[e4];
        \\            lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
        \\        }}
        \\        const float sv = simd_min(lmin);
        \\        if (lane == 0u) q_tiles[grp * {d}u + j] = shift_acc + sv;
        \\    }}
        \\
    , .{ s0_len4, m });
    return out.toOwnedSliceSentinel(allocator, 0);
}

// ============================================================================
// Lever 2: 1D Sorted Pull (`sg_pull_soa`) + FP-WAVA + scale256 (K = 5..8)
// ============================================================================

/// Whether `rate` and `dec` are eligible for Lever 2 1D Sorted Pull (`K >= 5`, `n = 80..128`, `w15`/`w16`).
pub fn pullEligible(rate: format.Rate, dec: format.Decode) bool {
    if (!wavaEligible(rate, dec)) return false;
    if (dec.window != .w15 and dec.window != .w16) return false;
    if (rate.n < 80 or rate.n > 128) return false;
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    const k_max: u32 = std.mem.max(u8, &ks);
    return k_min >= 5 and k_max <= 8;
}

pub fn pullSm(rate: format.Rate, window: format.Window) u32 {
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    return @as(u32, 1) << @intCast(window.bits() - k_min);
}

/// 1 simdgroup (32 threads) per tile, 0 `threadgroup_barrier`s: 4 tiles/TG for `sm <= 1024` (<= 16 KiB),
/// 2 tiles/TG for `sm == 2048` (16 KiB, 2 TGs/core).
pub fn pullTilesPerTg(rate: format.Rate, window: format.Window) u32 {
    return if (pullSm(rate, window) >= 2048) 2 else 4;
}

pub fn pullThreads(rate: format.Rate, window: format.Window) u32 {
    return pullTilesPerTg(rate, window) * 32;
}

/// Number of closest sorted incoming edges scanned per state `e` at branch width `kn` (`5..8`).
pub fn pullWindowM(kn: u32) u32 {
    _ = kn;
    return 8;
}

/// Number of closest sorted incoming edges scanned during fast zero-traceback `scale256`.
pub const pull_scale_m: u32 = 8;

const SortedEdge = struct { w: f32, h16: u16, a: u8 };

fn sortedEdgeLt(_: void, x: SortedEdge, y: SortedEdge) bool {
    return x.w < y.w or (x.w == y.w and x.a < y.a);
}

/// Builds the coalesced SOA `[kk][edges]` u32 1D-sorted incoming-edge table(s) for `(hm, window, k_min, has_k_max)`.
/// Each entry packs `(uint(a) << 16) | uint(f16_bits(w))` sorted in ascending order of scalar weight `w`
/// per outgoing state `e in [0, 2^(w - kn))`.
/// Size: `128 KiB` (`w15`) or `256 KiB` (`w16`) for integer rates; `2x` when `has_k_max` is true (mixed rates).
pub fn buildPullTables(allocator: std.mem.Allocator, hm: format.HashMask, window: format.Window, k_min: u5, has_k_max: bool) ![]u32 {
    const w: u5 = @intCast(window.bits());
    const table_elems: usize = @as(usize, 1) << w;
    const total_elems: usize = if (has_k_max) 2 * table_elems else table_elems;
    const out = try allocator.alloc(u32, total_elems);
    errdefer allocator.free(out);

    const fillOne = struct {
        fn build(dst: []u32, hm_v: format.HashMask, w_bits: u5, kn: u5) void {
            const sb: u5 = w_bits - kn;
            const edges: usize = @as(usize, 1) << sb;
            const kk: usize = @as(usize, 1) << kn;
            var tmp: [256]SortedEdge = undefined;
            for (0..edges) |e| {
                for (0..kk) |a| {
                    const cw: u16 = @intCast((a << sb) | e);
                    const h16 = format.decodeHashMask(cw, hm_v);
                    tmp[a] = .{ .w = format.f16BitsToF32(h16), .h16 = h16, .a = @intCast(a) };
                }
                std.mem.sortUnstable(SortedEdge, tmp[0..kk], {}, sortedEdgeLt);
                for (0..kk) |r| {
                    dst[r * edges + e] = (@as(u32, tmp[r].a) << 16) | @as(u32, tmp[r].h16);
                }
            }
        }
    };

    fillOne.build(out[0..table_elems], hm, w, k_min);
    if (has_k_max) fillOne.build(out[table_elems..], hm, w, k_min + 1);
    return out;
}

pub fn pullHeader(allocator: std.mem.Allocator, rate: format.Rate) ![:0]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const ks = ksteps(rate);
    try out.appendSlice(allocator,
        \\static inline float spec1_dec_hm(uint p, uint mask, float scale) {
        \\    const half2 h = as_type<half2>(p & mask);
        \\    return float(h.x + h.y) * scale;
        \\}
        \\
    );
    try out.print(allocator, "constant uchar KST[8] = {{{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}}};\n", .{
        ks[0], ks[1], ks[2], ks[3], ks[4], ks[5], ks[6], ks[7],
    });
    return out.toOwnedSliceSentinel(allocator, 0);
}

fn emitPullBranchSearch(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    w: u32,
    kn: u32,
    tab_expr: []const u8,
    m_keep: u32,
    write_back: bool,
) !void {
    const sb: u32 = w - kn;
    const edges: u32 = @as(u32, 1) << @intCast(sb);
    const kk: u32 = @as(u32, 1) << @intCast(kn);
    const half_m: u32 = m_keep / 2;
    const max_start: u32 = kk - m_keep;

    try out.print(allocator,
        \\            const device uint* tab = {s};
        \\            for (uint e = lane; e < {d}u; e += 32u) {{
        \\                uint lo = 0u;
        \\                #pragma clang loop unroll(full)
        \\                for (uint sb_step = {d}u; sb_step > 0u; sb_step >>= 1u) {{
        \\                    const uint probe = lo + sb_step;
        \\                    const float wv = float(as_type<half>(ushort(tab[(probe - 1u) * {d}u + e])));
        \\                    lo = (wv < t_bs) ? probe : lo;
        \\                }}
        \\                const uint start = min(lo > {d}u ? (lo - {d}u) : 0u, {d}u);
        \\                float best = INF;
        \\
    , .{ tab_expr, edges, kk / 2, edges, half_m, half_m, max_start });
    if (write_back) try out.appendSlice(allocator, "                uchar bf = 0u;\n");
    try out.print(allocator,
        \\                #pragma clang loop unroll(full)
        \\                for (uint i = 0u; i < {d}u; i++) {{
        \\                    const uint entry = tab[(start + i) * {d}u + e];
        \\                    const float wv = float(as_type<half>(ushort(entry)));
        \\                    const uint a = entry >> 16u;
        \\                    const float pv = (step == 0u) ? 0.0f : float(c_prev[((a << {d}u) | e) >> kc]);
        \\                    const float d = wv - t;
        \\                    const float err = fma(d, d, pv);
        \\
    , .{ m_keep, edges, sb });
    if (write_back) {
        try out.appendSlice(allocator,
            \\                    if (err < best) { best = err; bf = uchar(a); }
            \\                }
            \\                c_curr[e] = half(min(best, INF));
            \\                if (keep) back[ulong(ri) * SM + e] = bf;
            \\            }
            \\
        );
    } else {
        try out.appendSlice(allocator,
            \\                    if (err < best) best = err;
            \\                }
            \\                c_curr[e] = half(min(best, INF));
            \\            }
            \\
        );
    }
}

/// 1-simdgroup/tile (ZERO `threadgroup_barrier`, ZERO `atomic_min`, ZERO dead states)
/// 1D Sorted Pull SOA + `FP-WAVA` kernel body for `SPEC1` `K = 5..8` (`n = 80..128`, `w15`/`w16`).
pub fn pullWavaSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, hm: format.HashMask, warm_steps: u32) ![:0]u8 {
    if (warm_steps == 0 or warm_steps > 128 or warm_steps % 8 != 0) return error.RateUnsupported;
    const w: u32 = window.bits();
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    const k_max: u32 = std.mem.max(u8, &ks);
    const has_k_max = k_max > k_min;
    const sm: u32 = @as(u32, 1) << @intCast(w - k_min);
    const cost_stride: u32 = @max(sm, 512);
    const tiles_tg: u32 = pullTilesPerTg(rate, window);
    const s0_len: u32 = @as(u32, 1) << @intCast(w - ks[0]);
    const roll: u32 = (256 - warm_steps) & 255;
    const table_elems: u64 = @as(u64, 1) << @intCast(w);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\    constexpr uint SM = {d}u;
        \\    constexpr uint CSTRIDE = {d}u;
        \\    constexpr float INF = 65504.0f;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint j = tid >> 5u;
        \\    const uint lane = tid & 31u;
        \\    const uint tile = threadgroup_position_in_grid.x * {d}u + j;
        \\    const device float* in_t = tiles + ulong(tile) * 256u;
        \\    const device uint* pull_tab = dq_tab;
        \\    device uchar* back = (device uchar*)temp_edges + ulong(tile) * 256u * SM;
        \\    threadgroup half tg_costs[{d}u];
        \\    threadgroup half* my_costs = tg_costs + j * (2u * CSTRIDE);
        \\    bool tile_dead = false;
        \\    uint curr = 0u;
        \\    for (uint step = 0u; step < {d}u; step++) {{
        \\        if (step == {d}u || (step > {d}u && ((step - {d}u) & 63u) == 0u)) {{
        \\            threadgroup half* c_rec = my_costs + curr * CSTRIDE;
        \\            float lmin = INF;
        \\            for (uint e = lane; e < {d}u; e += 32u) lmin = fmin(lmin, float(c_rec[e]));
        \\            const float mc = simd_min(lmin);
        \\            if (mc >= INF) tile_dead = true;
        \\            const float sub = (mc < INF) ? mc : 0.0f;
        \\            for (uint e = lane; e < {d}u; e += 32u) {{
        \\                const float fv = float(c_rec[e]);
        \\                c_rec[e] = half(fv >= INF ? INF : (fv - sub));
        \\            }}
        \\            simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        }}
        \\        const uint ri = (step + {d}u) & 255u;
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        const uint kc = uint(KST[ri & 7u]);
        \\        const uint kn = uint(KST[(ri + 1u) & 7u]);
        \\        (void)kn;
        \\        const float t = in_t[ri];
        \\        if (isnan(t) || isinf(t) || fabs(t) > 20.0f) tile_dead = true;
        \\        const float t_bs = isnan(t) ? 0.0f : t;
        \\        const bool keep = (step >= {d}u);
        \\        threadgroup half* c_prev = my_costs + prev_buf * CSTRIDE;
        \\        threadgroup half* c_curr = my_costs + curr * CSTRIDE;
        \\
    , .{ sm, cost_stride, tiles_tg, tiles_tg * 2 * cost_stride, warm_steps + 256, warm_steps, warm_steps, warm_steps, s0_len, s0_len, roll, warm_steps });

    if (!has_k_max) {
        try emitPullBranchSearch(&out, allocator, w, k_min, "pull_tab", pullWindowM(k_min), true);
    } else {
        try out.print(allocator, "        if (kn == {d}u) {{\n", .{k_min});
        try emitPullBranchSearch(&out, allocator, w, k_min, "pull_tab", pullWindowM(k_min), true);
        try out.appendSlice(allocator, "        } else {\n");
        var alt_buf: [64]u8 = undefined;
        const alt_expr = std.fmt.bufPrint(&alt_buf, "pull_tab + {d}ul", .{table_elems}) catch unreachable;
        try emitPullBranchSearch(&out, allocator, w, k_max, alt_expr, pullWindowM(k_max), true);
        try out.appendSlice(allocator, "        }\n");
    }

    try out.print(allocator,
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\    threadgroup half* c_end = my_costs + curr * CSTRIDE;
        \\    float lb = INF; uint li = 0xFFFFFFFFu;
        \\    for (uint e = lane; e < {d}u; e += 32u) {{
        \\        const float v = float(c_end[e]);
        \\        if (v < lb) {{ lb = v; li = e; }}
        \\    }}
        \\    const float sv0 = simd_min(lb);
        \\    const uint si0 = simd_min(lb == sv0 ? li : 0xFFFFFFFFu);
        \\    if (sv0 >= INF) tile_dead = true;
        \\    // Alias sh_cw[256] + sh_saved[256] into dead ping-pong bank (CSTRIDE >= 512), keeping c_end intact.
        \\    threadgroup ushort* sh_cw = (threadgroup ushort*)(my_costs + (1u - curr) * CSTRIDE);
        \\    threadgroup ushort* sh_saved = sh_cw + 256u;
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
        \\            for (int ri = 255; ri >= 0; ri--) {{
        \\                if (hop == 2u && edge == uint(sh_saved[uint(ri)])) {{
        \\                    merged = true;
        \\                    break;
        \\                }}
        \\                const uint bph = uint(ri) & 7u;
        \\                const uint kc = uint(KST[bph]);
        \\                const uint kn = uint(KST[(bph + 1u) & 7u]);
        \\                const uint sb = {d}u - kn;
        \\                const uint cw = (uint(back[ulong(ri) * SM + edge]) << sb) | edge;
        \\                if (hop == 1u) sh_saved[uint(ri)] = ushort(edge);
        \\                sh_cw[uint(ri)] = ushort(cw);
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
        \\        for (uint ri = lane; ri < 256u; ri += 32u) {{
        \\            const uint cw = uint(sh_cw[ri]);
        \\            indices[tile * 256u + ri] = ushort(cw);
        \\            q_tiles[tile * 256u + ri] = spec1_dec_hm(cw * 0x{x}u, 0x{x}u, {d}.0f);
        \\        }}
        \\    }} else if (lane == 0u) {{
        \\        const uint idx = atomic_fetch_add_explicit(fail_meta, 1u, memory_order_relaxed);
        \\        ((device uint*)fail_meta)[1u + idx * 2u] = tile;
        \\        ((device uint*)fail_meta)[2u + idx * 2u] = tile_dead ? 0u : o0_out;
        \\    }}
        \\
    , .{ s0_len, w, hm.mult, hm.mask, hm.scale });
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Zero-traceback, zero-`temp_edges` 1-SG/tile 1D Sorted Pull `scale256` kernel for `SPEC1` `K = 5..8`.
pub fn pullScaleSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window) ![:0]u8 {
    const w: u32 = window.bits();
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    const k_max: u32 = std.mem.max(u8, &ks);
    const has_k_max = k_max > k_min;
    const sm: u32 = @as(u32, 1) << @intCast(w - k_min);
    const cost_stride: u32 = @max(sm, 512);
    const tiles_tg: u32 = pullTilesPerTg(rate, window);
    const s0_len: u32 = @as(u32, 1) << @intCast(w - ks[0]);
    const table_elems: u64 = @as(u64, 1) << @intCast(w);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\    (void)indices; (void)temp_edges;
        \\    constexpr uint CSTRIDE = {d}u;
        \\    constexpr float INF = 65504.0f;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const uint j = tid >> 5u;
        \\    const uint lane = tid & 31u;
        \\    const uint tile = threadgroup_position_in_grid.x * {d}u + j;
        \\    const device float* in_t = tiles + ulong(tile) * 256u;
        \\    const device uint* pull_tab = dq_tab;
        \\    threadgroup half tg_costs[{d}u];
        \\    threadgroup half* my_costs = tg_costs + j * (2u * CSTRIDE);
        \\    float shift_acc = 0.0f;
        \\    uint curr = 0u;
        \\    for (uint step = 0u; step < 256u; step++) {{
        \\        if (step > 0u && (step & 31u) == 0u) {{
        \\            threadgroup half* c_rec = my_costs + curr * CSTRIDE;
        \\            float lmin = INF;
        \\            for (uint e = lane; e < {d}u; e += 32u) lmin = fmin(lmin, float(c_rec[e]));
        \\            const float mc = simd_min(lmin);
        \\            const float sub = (mc < INF) ? mc : 0.0f;
        \\            if (lane == 0u) shift_acc += sub;
        \\            for (uint e = lane; e < {d}u; e += 32u) {{
        \\                const float fv = float(c_rec[e]);
        \\                c_rec[e] = half(fv >= INF ? INF : (fv - sub));
        \\            }}
        \\            simdgroup_barrier(mem_flags::mem_threadgroup);
        \\        }}
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        const uint kc = uint(KST[step & 7u]);
        \\        const uint kn = uint(KST[(step + 1u) & 7u]);
        \\        (void)kn;
        \\        const float t = in_t[step];
        \\        const float t_bs = isnan(t) ? 0.0f : t;
        \\        threadgroup half* c_prev = my_costs + prev_buf * CSTRIDE;
        \\        threadgroup half* c_curr = my_costs + curr * CSTRIDE;
        \\
    , .{ cost_stride, tiles_tg, tiles_tg * 2 * cost_stride, s0_len, s0_len });

    if (!has_k_max) {
        try emitPullBranchSearch(&out, allocator, w, k_min, "pull_tab", pull_scale_m, false);
    } else {
        try out.print(allocator, "        if (kn == {d}u) {{\n", .{k_min});
        try emitPullBranchSearch(&out, allocator, w, k_min, "pull_tab", pull_scale_m, false);
        try out.appendSlice(allocator, "        } else {\n");
        var alt_buf: [64]u8 = undefined;
        const alt_expr = std.fmt.bufPrint(&alt_buf, "pull_tab + {d}ul", .{table_elems}) catch unreachable;
        try emitPullBranchSearch(&out, allocator, w, k_max, alt_expr, pull_scale_m, false);
        try out.appendSlice(allocator, "        }\n");
    }

    try out.print(allocator,
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\    }}
        \\    threadgroup half* c_end = my_costs + curr * CSTRIDE;
        \\    float lmin = INF;
        \\    for (uint e = lane; e < {d}u; e += 32u) lmin = fmin(lmin, float(c_end[e]));
        \\    const float sv = simd_min(lmin);
        \\    if (lane == 0u) q_tiles[tile] = shift_acc + sv;
        \\
    , .{s0_len});
    return out.toOwnedSliceSentinel(allocator, 0);
}

test "spec1_kernel: 1D Sorted Pull table sorting, packing, and TG SRAM invariants hold across K=5..8 w15/w16" {
    const t = std.testing;
    const codebook_tables = @import("sushi_exl3").codebook_tables;
    const decs = [_]format.Decode{
        .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") },
        .{ .codebook = .spec1, .window = .w16, .table = codebook_tables.indexOf("spec1-w16") },
    };
    for (decs) |dec| {
        const w: u5 = @intCast(dec.window.bits());
        try t.expect(!pullEligible(.{ .n = 64 }, dec));
        try t.expect(!pullEligible(.{ .n = 78 }, dec));
        for ([_]u32{ 80, 88, 96, 104, 112, 120, 128 }) |n| {
            const rate = format.Rate{ .n = n };
            try t.expect(pullEligible(rate, dec));
            const sm = pullSm(rate, dec.window);
            const cstride = @max(sm, 512);
            const tiles = pullTilesPerTg(rate, dec.window);
            try t.expect(@as(u64, tiles) * 2 * cstride * 2 <= tg_bytes);

            const hm = dec.hashMask(rate).?;
            const ks = ksteps(rate);
            const k_min: u5 = @intCast(std.mem.min(u8, &ks));
            const has_k_max = std.mem.max(u8, &ks) > k_min;
            const tab = try buildPullTables(t.allocator, hm, dec.window, k_min, has_k_max);
            defer t.allocator.free(tab);

            // Verify sorted weights and exact codeword bijection for state e=0 and e=edges-1.
            const sb: u5 = w - k_min;
            const edges: usize = @as(usize, 1) << sb;
            const kk: usize = @as(usize, 1) << k_min;
            for ([_]usize{ 0, edges - 1 }) |e| {
                var prev_w: f32 = -std.math.inf(f32);
                var seen: [256]bool = @splat(false);
                for (0..kk) |r| {
                    const entry = tab[r * edges + e];
                    const a: u8 = @intCast(entry >> 16);
                    const h16: u16 = @truncate(entry);
                    const cw: u16 = @intCast((@as(usize, a) << sb) | e);
                    try t.expectEqual(format.decodeHashMask(cw, hm), h16);
                    const wf = format.f16BitsToF32(h16);
                    try t.expect(wf >= prev_w);
                    prev_w = wf;
                    try t.expect(!seen[a]);
                    seen[a] = true;
                }
            }

            // Verify mem_device fence before lane-0 traceback in generated MSL.
            const src = try pullWavaSource(t.allocator, rate, dec.window, hm, defaultWarmup(rate));
            defer t.allocator.free(src);
            try t.expect(std.mem.indexOf(u8, src, "simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)") != null);
        }
    }
}

test "spec1_kernel: every spec1-w15 and spec1-w16 rate produces a valid plan fitting 32 KiB TG SRAM" {
    const t = std.testing;
    const codebook_tables = @import("sushi_exl3").codebook_tables;
    const decs = [_]format.Decode{
        .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") },
        .{ .codebook = .spec1, .window = .w16, .table = codebook_tables.indexOf("spec1-w16") },
    };
    for (decs) |dec| {
        var n: u32 = 24;
        while (n <= 128) : (n += 2) {
            const rate = format.Rate{ .n = n };
            try t.expect(wavaEligible(rate, dec));
            for ([_]u32{ 1024, 512, 256, 128, 64, 32 }) |cap| {
                const plan = planFor(rate, dec.window, cap);
                try t.expect(isValidPlan(rate, dec.window, plan));
                try t.expect(plan.threads <= cap);
                const fb = fallbackPlan(plan);
                try t.expect(isValidPlan(rate, dec.window, fb));
                const s_main = shapeOf(rate, dec.window, plan);
                const s_fb = shapeOf(rate, dec.window, fb);
                try t.expectEqual(s_main.row_bytes, s_fb.row_bytes);
            }
        }
    }
}

test "spec1_kernel: generated FP-WAVA and fallback sources include mem_device fence before traceback" {
    const t = std.testing;
    const codebook_tables = @import("sushi_exl3").codebook_tables;
    const dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    for ([_]u32{ 24, 32, 48, 64, 80, 96, 128 }) |n| {
        const rate = format.Rate{ .n = n };
        const hm = dec.hashMask(rate).?;
        const plan = planFor(rate, dec.window, 1024);
        const wava = try fpWavaSource(t.allocator, rate, dec.window, hm, plan, defaultWarmup(rate));
        defer t.allocator.free(wava);
        try t.expect(std.mem.indexOf(u8, wava, "mem_flags::mem_device") != null);
        const fb = try fallbackPinnedSource(t.allocator, rate, dec.window, hm, plan);
        defer t.allocator.free(fb);
        try t.expect(std.mem.indexOf(u8, fb, "mem_flags::mem_device") != null);
        const sc = try scaleScoreSource(t.allocator, rate, dec.window, hm, plan);
        defer t.allocator.free(sc);
        try t.expect(std.mem.indexOf(u8, sc, "shift_acc") != null);
    }
}
