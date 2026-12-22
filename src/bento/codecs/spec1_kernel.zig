//! SPEC1 scalar trellis Metal search kernels:
//! - Lever 1: Split-Fallback Fixed-Point WAVA (`FP-WAVA`) + sparse pinned fallback (`spec1_fb256`) +
//!   zero-traceback `scale256` across all runnable rates (`K = 1.5..8`, `n = 24..128` even, `w = 12..16`).
//! - Lever 2: 1-simdgroup/tile (`0` TG barriers, `0` atomics, `0` dead states) 1D Sorted Pull (`sg_pull_soa`)
//!   with 128-bin quantile LUT + `FP-WAVA` + `scale256` for `K = 5..8` (`n = 80..128` even, `w15`/`w16`).
//!
//! Zero format changes and 100% `--resume` / `policyKey` hot-swap compatible.
const std = @import("std");
const format = @import("sushi_trellis").format;
const encode = @import("encode.zig");

const tg_bytes: u64 = 32768;

pub const CostMode = enum {
    /// Both ping-pong half cost rows live in threadgroup SRAM (`2 * cost_stride * 2 <= 32 KiB`).
    tg_double,
    /// Single half cost row (`sm * 2 <= 32 KiB`, `sm in {8192, 16384}`) in threadgroup SRAM, caching predecessors in registers (1024 threads).
    tg_single,
    /// Ping-pong half cost rows live in device `temp_costs`.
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
    /// Consecutive states sharing one predecessor (`min(edges / threads, 1 << kc)` for single, or `edges / threads`).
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
    /// True when threadgroup SRAM cannot hold `sh_meta[1]` alongside `costs` and uses `temp_costs` instead.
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
/// Certified strictly above `H(15, K)` / `H(16, K)` (`Spec1WavaForgetting.lean`: `all_runnable_rates_horizon_and_warmup`),
/// with `K=3` kept at `32` (`>= 6.4x H(16,3)`) for heavy-tail DP mixing parity (`<= 0.05%` MSRE vs TB64),
/// `K=4` tightened `24->16` (`5.3x H`), and `K=6..8` tightened `16->8` (`4x-8x H`).
pub fn defaultWarmup(rate: format.Rate) u32 {
    if (rate.n <= 30) return 48;
    if (rate.n <= 62) return 32;
    if (rate.n <= 94) return 16;
    return 8;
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

/// Zero-spill 1-tile/TG plans for dense `SPEC1` `FP-WAVA` / `spec1_fb256` / `scale256`:
/// - `sm == 16384` or `8192` with `cap >= 1024`: 1024-thread `.tg_single` (16-32 KiB TG SRAM, high occupancy).
/// - `sm <= 4096`: `.tg_double` (`<= 16 KiB` TG SRAM, 256-512 threads, 2 scalar registers `best`/`bf` -> 0 register spill!).
/// - `sm == 32768` (or `sm == 16384` when `cap < 1024`): `.global`.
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
        if (max_t >= 1024 and singleRegsOk(w, ks, 1024)) {
            return .{ .tiles = 1, .threads = 1024, .cost_mode = .tg_single };
        }
        return .{ .tiles = 1, .threads = @min(@as(u32, 256), max_t), .cost_mode = .tg_double };
    }
    if (sm == 4096) {
        return .{ .tiles = 1, .threads = @min(@as(u32, 256), max_t), .cost_mode = .tg_double };
    }
    return .{ .tiles = 1, .threads = @min(@as(u32, 256), max_t), .cost_mode = .tg_double };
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
        .tg_single => @as(u64, cost_stride) * 2 + 4 > tg_bytes,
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
    if (plan.tiles != 1 or plan.threads < 32 or plan.threads > 1024) return false;
    if (!std.math.isPowerOfTwo(plan.threads)) return false;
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
            break :blk 2 * stride * 2 <= tg_bytes;
        },
        .tg_single => plan.threads == 1024 and (sm == 8192 or sm == 16384) and singleRegsOk(w, ks, 1024),
        .global => true,
    };
}

/// Device `temp_costs` bytes needed by `plan`/`shape`.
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

    fn metaAt(self: EmitCtx) []const u8 {
        return if (self.shape.meta_device)
            (if (self.is_fallback) "((device uint*)temp_costs)[fidx]" else "((device uint*)temp_costs)[tile]")
        else
            "sh_meta[0]";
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

    /// Emits step 0 (unpinned for FP-WAVA/scale, pinned at `pin0` for `spec1_fb256`).
    fn emitFirst(self: EmitCtx, ph: PhasePack, write_back: bool, pinned: bool) !void {
        const pa_step: u32 = (@as(u32, 1) << @intCast(ph.sb)) *% self.hm.mult;
        const bpb: u32 = ph.gsz / ph.pack;
        const dst_expr: []const u8 = if (self.plan.cost_mode == .tg_single) "costs" else "costs";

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
                \\                            float err = INF;
                \\
            , .{ ph.blocks, self.plan.threads, ph.gsz, bpb, ph.pack, ph.pack, self.hm.mult, ph.kk });
            if (pinned) {
                try self.w(
                    \\                            const uint cw = (a << {d}u) | e;
                    \\                            if ((cw >> {d}u) == pin0) {{
                    \\                                const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                    \\                                err = min(d * d, MAX_FIN);
                    \\                            }}
                    \\
                , .{ ph.sb, ph.kc, self.hm.mask, self.hm.scale });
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
                \\                        {s}[e] = half(best);
                \\                        pk |= (bf << (dd * {d}u));
                \\                    }}
                \\
            , .{ pa_step, dst_expr, ph.bits });
            if (write_back) {
                try self.w(
                    \\                    back_base[ulong(ri) * {d}u + (bi * {d}u + tid) * {d}u + dw] = uchar(pk);
                    \\
                , .{ self.shape.row_bytes, self.plan.threads, bpb });
            }
            try self.w("                }}\n            }}\n", .{});
            return;
        }

        // tg_double or global (tiles == 1, curr == 0)
        try self.w(
            \\
            \\            const uint ebase = tid * {d}u;
            \\            for (uint dw = 0u; dw < {d}u; dw++) {{
            \\                uint pk = 0u;
            \\                for (uint dd = 0u; dd < {d}u; dd++) {{
            \\                    const uint e = ebase + dw * {d}u + dd;
            \\                    float best = INF;
            \\                    uint bf = 0u;
            \\                    uint p = e * 0x{x}u;
            \\                    for (uint a = 0u; a < {d}u; a++) {{
            \\
        , .{ ph.gsz, bpb, ph.pack, ph.pack, self.hm.mult, ph.kk });
        if (pinned) {
            try self.w(
                \\                        const uint cw = (a << {d}u) | e;
                \\                        if ((cw >> {d}u) == pin0) {{
                \\                            const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                \\                            const float err = min(d * d, MAX_FIN);
                \\                            if (err < best) {{ best = err; bf = a; }}
                \\                        }}
                \\
            , .{ ph.sb, ph.kc, self.hm.mask, self.hm.scale });
        } else {
            try self.w(
                \\                        const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                \\                        const float err = min(d * d, INF);
                \\                        if (err < best) {{ best = err; bf = a; }}
                \\
            , .{ self.hm.mask, self.hm.scale });
        }
        try self.w(
            \\                        p += 0x{x}u;
            \\                    }}
            \\                    costs[e] = half(best);
            \\                    pk |= (bf << (dd * {d}u));
            \\                }}
            \\
        , .{ pa_step, ph.bits });
        if (write_back) {
            try self.w(
                \\                back_base[ulong(ri) * {d}u + tid * {d}u + dw] = uchar(pk);
                \\
            , .{ self.shape.row_bytes, bpb });
        }
        try self.w("            }}\n", .{});
    }

    /// Zero-spill DP step `step >= 1`: outer loop over states with only 2 scalar registers (`best`, `bf`),
    /// caching `prevs[kk]` in registers per `gi`-aligned state block.
    fn emitStep(self: EmitCtx, ph: PhasePack, write_back: bool) !void {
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
                \\
            , .{ ph.blocks, ph.kk, ph.blocks, self.plan.threads, ph.gsz, ph.kk, ph.sb, ph.kc });

            // Fast float4/half4 vectorized path when `pack == 4` (`K = 1.5, 2`) using `dq_tab` (`buffer(1)`).
            if (ph.pack == 4) {
                try self.w(
                    \\            #pragma clang loop unroll(full)
                    \\            for (uint bi = 0u; bi < {d}u; bi++) {{
                    \\                const uint e0 = (bi * {d}u + tid) * {d}u;
                    \\                for (uint dw = 0u; dw < {d}u; dw++) {{
                    \\                    const uint ew = e0 + dw * 4u;
                    \\                    float4 best_v;
                    \\                    ushort4 best_f = ushort4(0u);
                    \\                    {{
                    \\                        const float pv = float(prevs[bi][0]);
                    \\                        const half4 q = *((const device half4*)(dq_tab_h + ew));
                    \\                        const float4 dh = float4(q) - t_0;
                    \\                        best_v = fmin(float4(INF), fma(dh, dh, float4(pv)));
                    \\                    }}
                    \\                    #pragma clang loop unroll(full)
                    \\                    for (uint a = 1u; a < {d}u; a++) {{
                    \\                        const float pv = float(prevs[bi][a]);
                    \\                        const half4 q = *((const device half4*)(dq_tab_h + (a << {d}u) + ew));
                    \\                        const float4 dh = float4(q) - t_0;
                    \\                        const float4 err = fma(dh, dh, float4(pv));
                    \\                        const bool4 lt = err < best_v;
                    \\                        best_v = select(best_v, err, lt);
                    \\                        best_f = select(best_f, ushort4(a), lt);
                    \\                    }}
                    \\                    ((threadgroup half4*)costs)[ew >> 2u] = half4(best_v);
                    \\
                , .{ ph.blocks, self.plan.threads, ph.gsz, bpb, ph.kk, ph.sb });
                if (write_back) {
                    try self.w(
                        \\                    back_base[ulong(ri) * {d}u + (bi * {d}u + tid) * {d}u + dw] = uchar(uint(best_f.x) | (uint(best_f.y) << 2u) | (uint(best_f.z) << 4u) | (uint(best_f.w) << 6u));
                        \\
                    , .{ self.shape.row_bytes, self.plan.threads, bpb });
                }
                try self.w("                }}\n            }}\n", .{});
                return;
            }

            // Vectorized float4/half4 path for `pack == 2` (`K = 3, w16`, `gsz == 8`, `bpb == 4`): coalesced 32-bit `uint` store.
            if (ph.pack == 2 and ph.gsz == 8) {
                try self.w(
                    \\            #pragma clang loop unroll(full)
                    \\            for (uint bi = 0u; bi < {d}u; bi++) {{
                    \\                const uint e0 = (bi * {d}u + tid) * 8u;
                    \\                uint pk32 = 0u;
                    \\                #pragma clang loop unroll(full)
                    \\                for (uint v4 = 0u; v4 < 2u; v4++) {{
                    \\                    const uint ew = e0 + v4 * 4u;
                    \\                    float4 best_v;
                    \\                    ushort4 best_f = ushort4(0u);
                    \\                    {{
                    \\                        const float pv = float(prevs[bi][0]);
                    \\                        const half4 q = *((const device half4*)(dq_tab_h + ew));
                    \\                        const float4 dh = float4(q) - t_0;
                    \\                        best_v = fmin(float4(INF), fma(dh, dh, float4(pv)));
                    \\                    }}
                    \\                    #pragma clang loop unroll(full)
                    \\                    for (uint a = 1u; a < {d}u; a++) {{
                    \\                        const float pv = float(prevs[bi][a]);
                    \\                        const half4 q = *((const device half4*)(dq_tab_h + (a << {d}u) + ew));
                    \\                        const float4 dh = float4(q) - t_0;
                    \\                        const float4 err = fma(dh, dh, float4(pv));
                    \\                        const bool4 lt = err < best_v;
                    \\                        best_v = select(best_v, err, lt);
                    \\                        best_f = select(best_f, ushort4(a), lt);
                    \\                    }}
                    \\                    ((threadgroup half4*)costs)[ew >> 2u] = half4(best_v);
                    \\                    pk32 |= (uint(best_f.x) | (uint(best_f.y) << 4u) | (uint(best_f.z) << 8u) | (uint(best_f.w) << 12u)) << (v4 * 16u);
                    \\                }}
                    \\
                , .{ ph.blocks, self.plan.threads, ph.kk, ph.sb });
                if (write_back) {
                    try self.w(
                        \\                ((device uint*)(back_base + ulong(ri) * {d}u))[bi * {d}u + tid] = pk32;
                        \\
                    , .{ self.shape.row_bytes, self.plan.threads });
                } else {
                    try self.w("                (void)pk32;\n", .{});
                }
                try self.w("            }}\n", .{});
                return;
            }

            try self.w(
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
                \\                            const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                \\                            const float err = fma(d, d, float(prevs[bi][a]));
                \\                            if (err < best) {{ best = err; bf = a; }}
                \\                            p += 0x{x}u;
                \\                        }}
                \\                        costs[e] = half(min(best, INF));
                \\                        pk |= (bf << (dd * {d}u));
                \\                    }}
                \\
            , .{ ph.blocks, self.plan.threads, ph.gsz, bpb, ph.pack, ph.pack, self.hm.mult, ph.kk, self.hm.mask, self.hm.scale, pa_step, ph.bits });
            if (write_back) {
                try self.w(
                    \\                    back_base[ulong(ri) * {d}u + (bi * {d}u + tid) * {d}u + dw] = uchar(pk);
                    \\
                , .{ self.shape.row_bytes, self.plan.threads, bpb });
            }
            try self.w("                }}\n            }}\n", .{});
            return;
        }

        // tg_double or global (tiles == 1): zero-spill scalar loop over states with `prevs` cached per `gi`-block!
        const gi: u32 = @min(ph.gsz, @as(u32, 1) << @intCast(ph.kc));
        const cache_prev = gi > 1 and ph.kk <= 32;
        const cost_ptr_ty: []const u8 = if (self.plan.cost_mode == .global) "device half*" else "threadgroup half*";
        const unroll_a: []const u8 = if (ph.kk <= 8) "#pragma clang loop unroll(full)" else "";

        try self.w(
            \\
            \\            const uint ebase = tid * {d}u;
            \\            const {s} c_prev = costs + ulong(prev_buf) * {d}u;
            \\            {s} c_curr = costs + ulong(curr) * {d}u;
            \\
        , .{ ph.gsz, cost_ptr_ty, self.shape.cost_stride, cost_ptr_ty, self.shape.cost_stride });

        const blocks_g = ph.gsz / gi;
        const dw_per_gb = gi / ph.pack;
        if (cache_prev and gi >= ph.pack) {
            if (write_back and dw_per_gb % 4 == 0 and bpb % 4 == 0) {
                const w32_per_gb = dw_per_gb / 4;
                try self.w(
                    \\            for (uint gb = 0u; gb < {d}u; gb++) {{
                    \\                const uint e0 = ebase + gb * {d}u;
                    \\                float prevs[{d}];
                    \\                for (uint pf = 0u; pf < {d}u; pf++) {{
                    \\                    prevs[pf] = float(c_prev[((pf << {d}u) | e0) >> {d}u]);
                    \\                }}
                    \\                for (uint w32 = 0u; w32 < {d}u; w32++) {{
                    \\                    uint pk32 = 0u;
                    \\                    for (uint wb = 0u; wb < 4u; wb++) {{
                    \\                        const uint dw = w32 * 4u + wb;
                    \\                        uint pk = 0u;
                    \\                        for (uint dd = 0u; dd < {d}u; dd++) {{
                    \\                            const uint e = e0 + dw * {d}u + dd;
                    \\                            float best = INF;
                    \\                            uint bf = 0u;
                    \\                            uint p = e * 0x{x}u;
                    \\                            {s}
                    \\                            for (uint a = 0u; a < {d}u; a++) {{
                    \\                                const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                    \\                                const float err = fma(d, d, prevs[a]);
                    \\                                if (err < best) {{ best = err; bf = a; }}
                    \\                                p += 0x{x}u;
                    \\                            }}
                    \\                            c_curr[e] = half(min(best, INF));
                    \\                            pk |= (bf << (dd * {d}u));
                    \\                        }}
                    \\                        pk32 |= (pk << (wb * 8u));
                    \\                    }}
                    \\                    ((device uint*)(back_base + ulong(ri) * {d}u))[tid * {d}u + gb * {d}u + w32] = pk32;
                    \\                }}
                    \\            }}
                    \\
                , .{ blocks_g, gi, ph.kk, ph.kk, ph.sb, ph.kc, w32_per_gb, ph.pack, ph.pack, self.hm.mult, unroll_a, ph.kk, self.hm.mask, self.hm.scale, pa_step, ph.bits, self.shape.row_bytes, bpb / 4, w32_per_gb });
                return;
            }
            try self.w(
                \\            for (uint gb = 0u; gb < {d}u; gb++) {{
                \\                const uint e0 = ebase + gb * {d}u;
                \\                float prevs[{d}];
                \\                for (uint pf = 0u; pf < {d}u; pf++) {{
                \\                    prevs[pf] = float(c_prev[((pf << {d}u) | e0) >> {d}u]);
                \\                }}
                \\                for (uint dw = 0u; dw < {d}u; dw++) {{
                \\                    uint pk = 0u;
                \\                    for (uint dd = 0u; dd < {d}u; dd++) {{
                \\                        const uint e = e0 + dw * {d}u + dd;
                \\                        float best = INF;
                \\                        uint bf = 0u;
                \\                        uint p = e * 0x{x}u;
                \\                        {s}
                \\                        for (uint a = 0u; a < {d}u; a++) {{
                \\                            const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                \\                            const float err = fma(d, d, prevs[a]);
                \\                            if (err < best) {{ best = err; bf = a; }}
                \\                            p += 0x{x}u;
                \\                        }}
                \\                        c_curr[e] = half(min(best, INF));
                \\                        pk |= (bf << (dd * {d}u));
                \\                    }}
                \\
            , .{ blocks_g, gi, ph.kk, ph.kk, ph.sb, ph.kc, dw_per_gb, ph.pack, ph.pack, self.hm.mult, unroll_a, ph.kk, self.hm.mask, self.hm.scale, pa_step, ph.bits });
            if (write_back) {
                try self.w(
                    \\                    back_base[ulong(ri) * {d}u + tid * {d}u + gb * {d}u + dw] = uchar(pk);
                    \\
                , .{ self.shape.row_bytes, bpb, dw_per_gb });
            }
            try self.w("                }}\n            }}\n", .{});
        } else {
            try self.w(
                \\            for (uint dw = 0u; dw < {d}u; dw++) {{
                \\                uint pk = 0u;
                \\                for (uint dd = 0u; dd < {d}u; dd++) {{
                \\                    const uint e = ebase + dw * {d}u + dd;
                \\                    float best = INF;
                \\                    uint bf = 0u;
                \\                    uint p = e * 0x{x}u;
                \\                    {s}
                \\                    for (uint a = 0u; a < {d}u; a++) {{
                \\                        const float d = spec1_dec_hm(p, 0x{x}u, {d}.0f) - t_0;
                \\                        const float err = fma(d, d, float(c_prev[((a << {d}u) | e) >> {d}u]));
                \\                        if (err < best) {{ best = err; bf = a; }}
                \\                        p += 0x{x}u;
                \\                    }}
                \\                    c_curr[e] = half(min(best, INF));
                \\                    pk |= (bf << (dd * {d}u));
                \\                }}
                \\
            , .{ bpb, ph.pack, ph.pack, self.hm.mult, unroll_a, ph.kk, self.hm.mask, self.hm.scale, ph.sb, ph.kc, pa_step, ph.bits });
            if (write_back) {
                try self.w(
                    \\                back_base[ulong(ri) * {d}u + tid * {d}u + dw] = uchar(pk);
                    \\
                , .{ self.shape.row_bytes, bpb });
            }
            try self.w("            }}\n", .{});
        }
    }

    /// Emits cost re-centering for `s0_len` states at a step where `ri % 8 == 0`.
    fn emitRecenter(self: EmitCtx, track_dead: bool, accum_shift: bool) !void {
        const s0_len: u32 = @as(u32, 1) << @intCast(self.shape.w - self.shape.ks[0]);
        const s0_len4: u32 = s0_len / 4;
        const is_global = self.plan.cost_mode == .global;

        try self.w("            if (tid < 32u) {{\n                float lmin = INF;\n", .{});
        if (is_global) {
            try self.w("                const device half4* c4 = (const device half4*)(costs + ulong(curr) * {d}u);\n", .{self.shape.cost_stride});
        } else if (self.plan.cost_mode == .tg_single) {
            try self.w("                const threadgroup half4* c4 = (const threadgroup half4*)costs;\n", .{});
        } else {
            try self.w("                const threadgroup half4* c4 = (const threadgroup half4*)costs + curr * {d}u;\n", .{self.shape.cost_stride / 4});
        }
        try self.w(
            \\                for (uint e4 = tid; e4 < {d}u; e4 += 32u) {{
            \\                    const half4 hv = c4[e4];
            \\                    lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
            \\                }}
            \\                const float sv = simd_min(lmin);
            \\
        , .{s0_len4});
        if (accum_shift) {
            try self.w("                const float mv = sv >= INF ? 0.0f : sv;\n                shift_acc += mv;\n                if (tid == 0u) {s} = as_type<uint>(mv);\n", .{self.metaAt()});
        } else {
            try self.w("                if (tid == 0u) {s} = as_type<uint>(sv);\n", .{self.metaAt()});
        }
        try self.w(
            \\            }}
            \\            {s}
            \\            const float mc_raw = as_type<float>({s});
            \\
        , .{ self.barMeta(), self.metaAt() });
        if (track_dead) try self.w("            if (mc_raw >= INF) tile_dead = true;\n", .{});
        try self.w("            const float mc = mc_raw >= INF ? 0.0f : mc_raw;\n", .{});
        if (is_global) {
            try self.w("            device half4* c4 = (device half4*)(costs + ulong(curr) * {d}u);\n", .{self.shape.cost_stride});
        } else if (self.plan.cost_mode == .tg_single) {
            try self.w("            threadgroup half4* c4 = (threadgroup half4*)costs;\n", .{});
        } else {
            try self.w("            threadgroup half4* c4 = (threadgroup half4*)costs + curr * {d}u;\n", .{self.shape.cost_stride / 4});
        }
        try self.w(
            \\            for (uint e4 = tid; e4 < {d}u; e4 += {d}u) {{
            \\                const float4 fv = float4(c4[e4]);
            \\                c4[e4] = half4(select(fv - mc, float4(INF), fv >= INF));
            \\            }}
            \\            {s}
            \\
        , .{ s0_len4, self.plan.threads, self.barStep(false) });
    }
};

/// Whether `plan` reads the F16 decode table `dq_tab` in `buffer(1)`.
pub fn planNeedsDecodeTable(plan: Plan) bool {
    return plan.cost_mode == .tg_single;
}

/// Split-Fallback Fixed-Point WAVA (`FP-WAVA`) kernel body for SPEC1 (`n` even in 24..128, `w` in 12..16).
pub fn fpWavaSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, hm: format.HashMask, plan: Plan, warm_steps: u32) ![:0]u8 {
    if (warm_steps == 0 or warm_steps > 128 or warm_steps % 8 != 0) return error.RateUnsupported;
    const shape = shapeOf(rate, window, plan);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const c = EmitCtx{ .out = &out, .a = allocator, .plan = plan, .shape = shape, .hm = hm };
    const s0_len: u32 = @as(u32, 1) << @intCast(shape.w - shape.ks[0]);
    const s0_len4: u32 = s0_len / 4;
    const roll: u32 = (256 - warm_steps) & 255;
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);

    try c.w(
        \\    const uint tile = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float* in_base = tiles + ulong(tile) * 256u;
        \\    const device half* dq_tab_h = (const device half*)dq_tab;
        \\    (void)dq_tab_h;
        \\    device uchar* back_base = (device uchar*)temp_edges + ulong(tile) * 256u * {d}u;
        \\
    , .{shape.row_bytes});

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
            if (!shape.meta_device) try c.w("    threadgroup uint sh_meta[1];\n", .{});
        },
        .global => {
            try c.w(
                \\    device half* costs = (device half*)temp_costs + ulong(tile) * 2u * {d}u;
                \\    threadgroup uint sh_meta[1];
                \\    threadgroup ushort sh_tb[512];
                \\
            , .{shape.cost_stride});
        },
    }

    try c.w(
        \\    const float INF = 65504.0f;
        \\    const uint roll = {d}u;
        \\    bool tile_dead = false;
        \\    uint curr = 0u;
        \\    {{
        \\        const uint ri = roll;
        \\        (void)ri;
        \\        const float t_0 = in_base[roll];
        \\        if (isnan(t_0) || isinf(t_0) || fabs(t_0) > 20.0f) tile_dead = true;
        \\
    , .{roll});
    if (v.count == 1) {
        const ph = phaseForVariant(shape, vs[0][0], vs[0][1]);
        try c.emitFirst(ph, false, false);
    } else {
        try c.w("        switch (VAR[roll & 7u]) {{\n", .{});
        for (vs[0..v.count], 0..) |vv, vi| {
            const ph = phaseForVariant(shape, vv[0], vv[1]);
            try c.w("        case {d}: {{", .{vi});
            try c.emitFirst(ph, false, false);
            try c.w(" }} break;\n", .{});
        }
        try c.w("        }}\n", .{});
    }
    try c.w(
        \\    }}
        \\    {s}
        \\    // Pass 0 (warmup): zero backpointer writes.
        \\    for (uint step = 1u; step < {d}u; step++) {{
        \\        const uint ri = (step + roll) & 255u;
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        (void)prev_buf;
        \\        const float t_0 = in_base[ri];
        \\        if (isnan(t_0) || isinf(t_0) || fabs(t_0) > 20.0f) tile_dead = true;
        \\
    , .{ c.barStep(false), warm_steps });
    if (v.count == 1) {
        const ph = phaseForVariant(shape, vs[0][0], vs[0][1]);
        try c.emitStep(ph, false);
    } else {
        try c.w("        switch (VAR[ri & 7u]) {{\n", .{});
        for (vs[0..v.count], 0..) |vv, vi| {
            const ph = phaseForVariant(shape, vv[0], vv[1]);
            try c.w("        case {d}: {{", .{vi});
            try c.emitStep(ph, false);
            try c.w(" }} break;\n", .{});
        }
        try c.w("        }}\n", .{});
    }
    try c.w(
        \\        {s}
        \\    }}
        \\    // Main 256-step pass in 4x64 chunks: re-center once every 64 steps (0 branches inside the 64-step hot loop!)
        \\    // to preserve full F16 mantissa precision and match/beat shipped TB64 MSE across all K=1.5..8.
        \\    for (uint blk = 0u; blk < 4u; blk++) {{
        \\
    , .{c.barStep(false)});
    try c.emitRecenter(true, false);
    try c.w(
        \\        for (uint off = 0u; off < 64u; off++) {{
        \\            const uint ri = blk * 64u + off;
        \\            const uint prev_buf = curr;
        \\            curr = 1u - curr;
        \\            (void)prev_buf;
        \\            const float t_0 = in_base[ri];
        \\            if (isnan(t_0) || isinf(t_0) || fabs(t_0) > 20.0f) tile_dead = true;
        \\
    , .{});
    if (v.count == 1) {
        const ph = phaseForVariant(shape, vs[0][0], vs[0][1]);
        try c.emitStep(ph, true);
    } else {
        try c.w("            switch (VAR[ri & 7u]) {{\n", .{});
        for (vs[0..v.count], 0..) |vv, vi| {
            const ph = phaseForVariant(shape, vv[0], vv[1]);
            try c.w("            case {d}: {{", .{vi});
            try c.emitStep(ph, true);
            try c.w(" }} break;\n", .{});
        }
        try c.w("            }}\n", .{});
    }
    try c.w(
        \\            {s}
        \\        }}
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        \\    if (tid < 32u) {{
        \\        const uint lane = tid;
        \\        float lbest = INF; uint lidx = 0xFFFFFFFFu;
        \\
    , .{c.barStep(false)});

    switch (plan.cost_mode) {
        .tg_double => try c.w(
            \\        const threadgroup half* c_end = costs + curr * {d}u;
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
        \\        const bool dead = tile_dead || (sv0 >= INF);
        \\        simdgroup_barrier(mem_flags::mem_threadgroup);
        \\
    , .{s0_len4});

    switch (plan.cost_mode) {
        .tg_double => try c.w(
            \\        threadgroup ushort* sh_cw = (threadgroup ushort*)(costs + (1u - curr) * {d}u);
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
        \\            for (uint hop = 1u; hop <= 8u; hop++) {{
        \\
    , .{});
    if (plan.cost_mode != .tg_single) {
        try c.w("                if (float(c_end[cur_start]) >= INF) break;\n", .{});
    }
    try c.w(
        \\                uint edge = cur_start;
        \\                bool merged = false;
        \\                for (int ri = 255; ri >= 0; ri--) {{
        \\                    if (hop >= 2u && edge == uint(sh_saved[uint(ri)])) {{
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
        \\                    const uint raw_b = uint(back_base[ulong(ri) * {d}u + (edge >> psh)]);
        \\                    const uint bfresh = (raw_b >> ((edge & pmask) * pbits)) & ((1u << kn) - 1u);
        \\                    const uint cw = (bfresh << sb) | edge;
        \\                    sh_saved[uint(ri)] = ushort(edge);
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
/// outlier/NaN/Inf tiles recorded in `fail_meta` (`buffer(6)`).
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
        \\    const device half* dq_tab_h = (const device half*)dq_tab;
        \\    (void)dq_tab_h;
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
            if (!shape.meta_device) try c.w("    threadgroup uint sh_meta[1];\n", .{});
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
        \\    const float INF = 65504.0f;
        \\    const float MAX_FIN = 65472.0f;
        \\    uint curr = 0u;
        \\    {{
        \\        const uint ri = 0u;
        \\        const float raw0 = in0[0];
        \\        const float t_0 = select(clamp(raw0, -56.0f, 56.0f), 0.0f, isnan(raw0));
        \\
    , .{});
    if (v.count == 1) {
        const ph = phaseForVariant(shape, vs[0][0], vs[0][1]);
        try c.emitFirst(ph, true, true);
    } else {
        try c.w("        switch (VAR[0]) {{\n", .{});
        for (vs[0..v.count], 0..) |vv, vi| {
            const ph = phaseForVariant(shape, vv[0], vv[1]);
            try c.w("        case {d}: {{", .{vi});
            try c.emitFirst(ph, true, true);
            try c.w(" }} break;\n", .{});
        }
        try c.w("        }}\n", .{});
    }
    try c.w(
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
        \\
    , .{});
    if (v.count == 1) {
        const ph = phaseForVariant(shape, vs[0][0], vs[0][1]);
        try c.emitStep(ph, true);
    } else {
        try c.w("        switch (VAR[ri & 7u]) {{\n", .{});
        for (vs[0..v.count], 0..) |vv, vi| {
            const ph = phaseForVariant(shape, vv[0], vv[1]);
            try c.w("        case {d}: {{", .{vi});
            try c.emitStep(ph, true);
            try c.w(" }} break;\n", .{});
        }
        try c.w("        }}\n", .{});
    }
    try c.w(
        \\        {s}
        \\    }}
        \\    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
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
pub fn scaleScoreSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, hm: format.HashMask, plan: Plan) ![:0]u8 {
    const shape = shapeOf(rate, window, plan);
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const c = EmitCtx{ .out = &out, .a = allocator, .plan = plan, .shape = shape, .hm = hm };
    const s0_len: u32 = @as(u32, 1) << @intCast(shape.w - shape.ks[0]);
    const s0_len4: u32 = s0_len / 4;
    var vs: [8][2]u8 = undefined;
    const v = variants(shape.ks, &vs);

    try c.w(
        \\    (void)indices; (void)temp_edges;
        \\    const uint tile = threadgroup_position_in_grid.x;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\    const device float* in_base = tiles + ulong(tile) * 256u;
        \\    const device half* dq_tab_h = (const device half*)dq_tab;
        \\    (void)dq_tab_h;
        \\
    , .{});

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
            if (!shape.meta_device) try c.w("    threadgroup uint sh_meta[1];\n", .{});
        },
        .global => {
            try c.w(
                \\    device half* costs = (device half*)temp_costs + ulong(tile) * 2u * {d}u;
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
        \\        (void)ri;
        \\        const float raw_t = in_base[0];
        \\        const float t_0 = select(clamp(raw_t, -120.0f, 120.0f), 0.0f, isnan(raw_t) || isinf(raw_t));
        \\
    , .{});
    if (v.count == 1) {
        const ph = phaseForVariant(shape, vs[0][0], vs[0][1]);
        try c.emitFirst(ph, false, false);
    } else {
        try c.w("        switch (VAR[0]) {{\n", .{});
        for (vs[0..v.count], 0..) |vv, vi| {
            const ph = phaseForVariant(shape, vv[0], vv[1]);
            try c.w("        case {d}: {{", .{vi});
            try c.emitFirst(ph, false, false);
            try c.w(" }} break;\n", .{});
        }
        try c.w("        }}\n", .{});
    }
    try c.w(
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
        \\        const float raw_t = in_base[ri];
        \\        const float t_0 = select(clamp(raw_t, -120.0f, 120.0f), 0.0f, isnan(raw_t) || isinf(raw_t));
        \\
    , .{});
    if (v.count == 1) {
        const ph = phaseForVariant(shape, vs[0][0], vs[0][1]);
        try c.emitStep(ph, false);
    } else {
        try c.w("        switch (VAR[ri & 7u]) {{\n", .{});
        for (vs[0..v.count], 0..) |vv, vi| {
            const ph = phaseForVariant(shape, vv[0], vv[1]);
            try c.w("        case {d}: {{", .{vi});
            try c.emitStep(ph, false);
            try c.w(" }} break;\n", .{});
        }
        try c.w("        }}\n", .{});
    }
    try c.w(
        \\        {s}
        \\    }}
        \\    if (tid < 32u) {{
        \\        float lmin = INF;
        \\
    , .{c.barStep(false)});

    switch (plan.cost_mode) {
        .tg_double => try c.w("        const threadgroup half4* c4 = (const threadgroup half4*)costs + curr * {d}u;\n", .{shape.cost_stride / 4}),
        .tg_single => try c.w("        const threadgroup half4* c4 = (const threadgroup half4*)costs;\n", .{}),
        .global => try c.w("        const device half4* c4 = (const device half4*)(costs + ulong(curr) * {d}u);\n", .{shape.cost_stride}),
    }

    try c.w(
        \\        for (uint e4 = tid; e4 < {d}u; e4 += 32u) {{
        \\            const half4 hv = c4[e4];
        \\            lmin = fmin(lmin, fmin(fmin(float(hv.x), float(hv.y)), fmin(float(hv.z), float(hv.w))));
        \\        }}
        \\        const float sv = simd_min(lmin);
        \\        if (tid == 0u) q_tiles[tile] = shift_acc + sv;
        \\    }}
        \\
    , .{s0_len4});
    return out.toOwnedSliceSentinel(allocator, 0);
}

// ============================================================================
// Lever 2: 1D Sorted Pull (`sg_pull_soa`) + 128-bin LUT + FP-WAVA + scale256 (K = 5..8)
// ============================================================================

pub const pull_num_bins: u32 = 128;
pub const pull_window_m: u32 = 8;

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

/// Number of simdgroups collaborating on one tile in Lever 2 (`1` tile/TG, up to 256 threads/tile):
/// maximizes per-tile parallelism so both `globalScaleBatch` (small sampled batches) and large `lm_head`
/// batches saturate all GPU cores with `1..8` states per thread (`<= 8 KiB` TG SRAM -> max resident TGs/core).
pub fn pullSgsPerTile(rate: format.Rate, window: format.Window) u32 {
    const ks = ksteps(rate);
    const k_max: u32 = std.mem.max(u8, &ks);
    const edges_min: u32 = @as(u32, 1) << @intCast(window.bits() - k_max);
    return @max(@as(u32, 1), @min(edges_min, 256) / 32);
}

pub fn pullTilesPerTg(rate: format.Rate, window: format.Window) u32 {
    _ = rate;
    _ = window;
    return 1;
}

pub fn pullThreads(rate: format.Rate, window: format.Window) u32 {
    return pullTilesPerTg(rate, window) * pullSgsPerTile(rate, window) * 32;
}

pub fn pullWindowM(kn: u32) u32 {
    if (kn >= 8) return 24;
    if (kn == 7) return 12;
    return pull_window_m;
}

const SortedEdge = struct { w: f32, h16: u16, a: u8 };

fn sortedEdgeLt(_: void, x: SortedEdge, y: SortedEdge) bool {
    return x.w < y.w or (x.w == y.w and x.a < y.a);
}

pub const PullTables = struct {
    /// Coalesced SOA `[kk][edges]` u32 packed `(a << 16) | f16_bits(w)` (`128 KiB` for w15, `256 KiB` for w16; 2x if `has_k_max`).
    sorted: []u32,
    /// `128` f32 quantile upper bounds (`512` bytes) followed by `uchar[128 * edges]` window starts (`+ 128 * edges_max` if `has_k_max`).
    bin_meta: []u8,

    pub fn deinit(self: *PullTables, allocator: std.mem.Allocator) void {
        allocator.free(self.sorted);
        allocator.free(self.bin_meta);
    }
};

/// Builds the coalesced SOA 1D-sorted incoming-edge table + 128-bin quantile window-start LUT for `(hm, window, k_min, has_k_max)`.
pub fn buildPullTables(allocator: std.mem.Allocator, hm: format.HashMask, window: format.Window, k_min: u5, has_k_max: bool) !PullTables {
    const w: u5 = @intCast(window.bits());
    const table_elems: usize = @as(usize, 1) << w;
    const total_elems: usize = if (has_k_max) 2 * table_elems else table_elems;
    const sorted = try allocator.alloc(u32, total_elems);
    errdefer allocator.free(sorted);

    // 1. Compute 128 equal-mass global quantile bounds over all 2^w decoded scalar weights.
    const all_w = try allocator.alloc(f32, table_elems);
    defer allocator.free(all_w);
    for (0..table_elems) |cw| {
        all_w[cw] = format.f16BitsToF32(format.decodeHashMask(@intCast(cw), hm));
    }
    std.mem.sortUnstable(f32, all_w, {}, std.sort.asc(f32));

    var q_bounds: [pull_num_bins]f32 = undefined;
    var bin_mids: [pull_num_bins]f32 = undefined;
    for (0..pull_num_bins) |b| {
        const hi_idx = ((b + 1) * table_elems) / pull_num_bins - 1;
        q_bounds[b] = if (b + 1 == pull_num_bins) std.math.inf(f32) else all_w[hi_idx];
    }
    bin_mids[0] = -std.math.inf(f32);
    for (1..pull_num_bins - 1) |b| {
        bin_mids[b] = 0.5 * (q_bounds[b - 1] + q_bounds[b]);
    }
    bin_mids[pull_num_bins - 1] = std.math.inf(f32);

    const edges_min: usize = @as(usize, 1) << (w - k_min);
    const edges_max: usize = if (has_k_max) @as(usize, 1) << (w - (k_min + 1)) else 0;
    const bounds_bytes: usize = pull_num_bins * @sizeOf(f32);
    const bin_bytes_min: usize = @as(usize, pull_num_bins) * edges_min;
    const bin_bytes_max: usize = @as(usize, pull_num_bins) * edges_max;
    const bin_meta = try allocator.alloc(u8, bounds_bytes + bin_bytes_min + bin_bytes_max);
    errdefer allocator.free(bin_meta);
    @memcpy(bin_meta[0..bounds_bytes], std.mem.sliceAsBytes(&q_bounds));

    const fillOne = struct {
        fn build(dst: []u32, bin_dst: []u8, mids: *const [pull_num_bins]f32, hm_v: format.HashMask, w_bits: u5, kn: u5) void {
            const sb: u5 = w_bits - kn;
            const edges: usize = @as(usize, 1) << sb;
            const kk: usize = @as(usize, 1) << kn;
            const m: usize = pullWindowM(kn);
            const half_m: usize = m / 2;
            const max_start: usize = kk - m;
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
                for (0..pull_num_bins) |b| {
                    const target = mids[b];
                    var lo: usize = 0;
                    var step_b: usize = kk >> 1;
                    while (step_b > 0) : (step_b >>= 1) {
                        const probe = lo + step_b;
                        if (tmp[probe - 1].w < target) lo = probe;
                    }
                    const start = @min(if (lo > half_m) lo - half_m else 0, max_start);
                    bin_dst[b * edges + e] = @intCast(start);
                }
            }
        }
    };

    fillOne.build(sorted[0..table_elems], bin_meta[bounds_bytes .. bounds_bytes + bin_bytes_min], &bin_mids, hm, w, k_min);
    if (has_k_max) {
        fillOne.build(sorted[table_elems..], bin_meta[bounds_bytes + bin_bytes_min ..], &bin_mids, hm, w, k_min + 1);
    }
    return .{ .sorted = sorted, .bin_meta = bin_meta };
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
        \\static inline uint spec1_bin128(float t, const device float* q_bounds) {
        \\    const float tb = isnan(t) ? 0.0f : t;
        \\    uint b = 0u;
        \\    if (q_bounds[b + 63u] < tb) b += 64u;
        \\    if (q_bounds[b + 31u] < tb) b += 32u;
        \\    if (q_bounds[b + 15u] < tb) b += 16u;
        \\    if (q_bounds[b + 7u]  < tb) b += 8u;
        \\    if (q_bounds[b + 3u]  < tb) b += 4u;
        \\    if (q_bounds[b + 1u]  < tb) b += 2u;
        \\    if (q_bounds[b]       < tb) b += 1u;
        \\    return b;
        \\}
        \\
    );
    try out.print(allocator, "constant uchar KST[8] = {{{d}, {d}, {d}, {d}, {d}, {d}, {d}, {d}}};\n", .{
        ks[0], ks[1], ks[2], ks[3], ks[4], ks[5], ks[6], ks[7],
    });
    return out.toOwnedSliceSentinel(allocator, 0);
}

fn emitPullLutScan(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    w: u32,
    kn: u32,
    stride: u32,
    tab_expr: []const u8,
    bin_row_expr: []const u8,
    write_back: bool,
    track_step_min: bool,
    two_stage: bool,
) !void {
    const sb: u32 = w - kn;
    const edges: u32 = @as(u32, 1) << @intCast(sb);
    const kk: u32 = @as(u32, 1) << @intCast(kn);
    const m: u32 = pullWindowM(kn);
    const max_start: u32 = kk - m;

    if (two_stage and m > pull_window_m) {
        // Lean-certified zero-extra-load 2-stage pull (`Spec1PullQuantile.lean`: `window_viterbi_exact_certificate`):
        // Stage 1 scans the centered 8-entry core; Stage 2 expands left/right wings only when the in-register
        // endpoint lower bound `fma(w_end - t, w_end - t, p_min)` does not certify optimality over `[start, start + M)`.
        const m_fast: u32 = pull_window_m;
        const pad: u32 = (m - m_fast) / 2;
        const max_core_off: u32 = m - m_fast;
        try out.print(allocator,
            \\            const device uint* tab = {s};
            \\            const device uchar* bstarts = {s};
            \\            const uint lo_off = (bin <= 2u) ? 0u : min((bin - 2u) * 2u, {d}u);
            \\            const uint hi_off = (bin >= 125u) ? {d}u : ({d}u - min((125u - bin) * 2u, {d}u));
            \\            for (uint e = lane; e < {d}u; e += {d}u) {{
            \\                const uint start = uint(bstarts[e]);
            \\                const uint core_off = (start == 0u) ? lo_off : ((start == {d}u) ? hi_off : {d}u);
            \\                const uint core = start + core_off;
            \\                float best = INF;
            \\
        , .{ tab_expr, bin_row_expr, pad, max_core_off, max_core_off, pad, edges, stride, max_start, pad });
        if (write_back) try out.appendSlice(allocator, "                uchar bf = 0u;\n");
        try out.print(allocator,
            \\                float w_lo = 0.0f;
            \\                float w_hi = 0.0f;
            \\                #pragma clang loop unroll(full)
            \\                for (uint i = 0u; i < {d}u; i++) {{
            \\                    const uint entry = tab[(core + i) * {d}u + e];
            \\                    const float wv = float(as_type<half>(ushort(entry)));
            \\                    if (i == 0u) w_lo = wv;
            \\                    if (i == {d}u) w_hi = wv;
            \\                    const uint a = entry >> 16u;
            \\                    const float pv = (step == 0u) ? 0.0f : float(c_prev[((a << {d}u) | e) >> kc]);
            \\                    const float d = wv - t;
            \\                    const float err = fma(d, d, pv);
            \\
        , .{ m_fast, edges, m_fast - 1, sb });
        if (write_back) {
            try out.appendSlice(allocator, "                    if (err < best) { best = err; bf = uchar(a); }\n                }\n");
        } else {
            try out.appendSlice(allocator, "                    if (err < best) best = err;\n                }\n");
        }
        // Left wing `[start, core)`: reverse scan with `<=` on finite ties keeps bit-exact left-to-right tie order.
        try out.print(allocator,
            \\                const float d_lo = w_lo - t;
            \\                if (core_off > 0u && !(w_lo <= t && best < fma(d_lo, d_lo, p_min))) {{
            \\                    for (uint i = core_off; i > 0u; i--) {{
            \\                        const uint entry = tab[(start + i - 1u) * {d}u + e];
            \\                        const float wv = float(as_type<half>(ushort(entry)));
            \\                        const uint a = entry >> 16u;
            \\                        const float pv = (step == 0u) ? 0.0f : float(c_prev[((a << {d}u) | e) >> kc]);
            \\                        const float d = wv - t;
            \\                        const float err = fma(d, d, pv);
            \\
        , .{ edges, sb });
        if (write_back) {
            try out.appendSlice(allocator, "                        if (err <= best && err < INF) { best = err; bf = uchar(a); }\n                    }\n                }\n");
        } else {
            try out.appendSlice(allocator, "                        if (err < best) best = err;\n                    }\n                }\n");
        }
        // Right wing `[core + 8, start + M)`: forward scan with strict `<`.
        try out.print(allocator,
            \\                const float d_hi = w_hi - t;
            \\                if (core_off < {d}u && !(t <= w_hi && best <= fma(d_hi, d_hi, p_min))) {{
            \\                    for (uint i = core_off + {d}u; i < {d}u; i++) {{
            \\                        const uint entry = tab[(start + i) * {d}u + e];
            \\                        const float wv = float(as_type<half>(ushort(entry)));
            \\                        const uint a = entry >> 16u;
            \\                        const float pv = (step == 0u) ? 0.0f : float(c_prev[((a << {d}u) | e) >> kc]);
            \\                        const float d = wv - t;
            \\                        const float err = fma(d, d, pv);
            \\
        , .{ max_core_off, m_fast, m, edges, sb });
        if (write_back) {
            try out.appendSlice(allocator, "                        if (err < best) { best = err; bf = uchar(a); }\n                    }\n                }\n");
        } else {
            try out.appendSlice(allocator, "                        if (err < best) best = err;\n                    }\n                }\n");
        }
        try out.appendSlice(allocator, "                const half bh = half(min(best, INF));\n                c_curr[e] = bh;\n");
        if (track_step_min) try out.appendSlice(allocator, "                step_min = fmin(step_min, float(bh));\n");
        if (write_back) try out.appendSlice(allocator, "                if (keep) back[ulong(ri) * SM + e] = bf;\n");
        try out.appendSlice(allocator, "            }\n");
        return;
    }

    try out.print(allocator,
        \\            const device uint* tab = {s};
        \\            const device uchar* bstarts = {s};
        \\            for (uint e = lane; e < {d}u; e += {d}u) {{
        \\                const uint start = uint(bstarts[e]);
        \\                float best = INF;
        \\
    , .{ tab_expr, bin_row_expr, edges, stride });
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
    , .{ m, edges, sb });
    if (write_back) {
        try out.appendSlice(allocator, "                    if (err < best) { best = err; bf = uchar(a); }\n                }\n");
    } else {
        try out.appendSlice(allocator, "                    if (err < best) best = err;\n                }\n");
    }
    try out.appendSlice(allocator, "                const half bh = half(min(best, INF));\n                c_curr[e] = bh;\n");
    if (track_step_min) try out.appendSlice(allocator, "                step_min = fmin(step_min, float(bh));\n");
    if (write_back) try out.appendSlice(allocator, "                if (keep) back[ulong(ri) * SM + e] = bf;\n");
    try out.appendSlice(allocator, "            }\n");
}

/// 1D Sorted Pull SOA (128-bin quantile LUT, `M=8` / 2-stage `K=7,8`, ZERO `atomic_min`, ZERO dead states) + `FP-WAVA` kernel body
/// for `SPEC1` `K = 5..8` (`n = 80..128`, `w15`/`w16`).
/// Uses 1-SG/tile (`0` TG barriers) for `sm <= 512` and 4/8-SG/tile for `sm in {1024, 2048}` to maximize occupancy.
pub fn pullWavaSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, hm: format.HashMask, warm_steps: u32) ![:0]u8 {
    return pullWavaSourceMode(allocator, rate, window, hm, warm_steps, true);
}

fn pullWavaSourceMode(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, hm: format.HashMask, warm_steps: u32, allow_two_stage: bool) ![:0]u8 {
    if (warm_steps == 0 or warm_steps > 128 or warm_steps % 8 != 0) return error.RateUnsupported;
    const w: u32 = window.bits();
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    const k_max: u32 = std.mem.max(u8, &ks);
    const has_k_max = k_max > k_min;
    const track_min = allow_two_stage and k_max >= 7;
    const sm: u32 = @as(u32, 1) << @intCast(w - k_min);
    const edges_max: u32 = if (has_k_max) @as(u32, 1) << @intCast(w - k_max) else sm;
    const cost_stride: u32 = @max(sm, 512);
    const sgs: u32 = pullSgsPerTile(rate, window);
    std.debug.assert(sgs <= 8);
    const tiles_tg: u32 = pullTilesPerTg(rate, window);
    const stride: u32 = sgs * 32;
    const s0_len: u32 = @as(u32, 1) << @intCast(w - ks[0]);
    const roll: u32 = (256 - warm_steps) & 255;
    const table_elems: u64 = @as(u64, 1) << @intCast(w);
    const bounds_bytes: u64 = @as(u64, pull_num_bins) * @sizeOf(f32);
    const bin_bytes_min: u64 = @as(u64, pull_num_bins) * sm;
    const step_bar: []const u8 = if (sgs > 1) "threadgroup_barrier(mem_flags::mem_threadgroup);" else "simdgroup_barrier(mem_flags::mem_threadgroup);";
    const end_bar: []const u8 = if (sgs > 1) "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);" else "simdgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);";

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\    constexpr uint SM = {d}u;
        \\    constexpr uint CSTRIDE = {d}u;
        \\    constexpr float INF = 65504.0f;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\
    , .{ sm, cost_stride });
    if (sgs == 1) {
        try out.print(allocator,
            \\    const uint j = tid >> 5u;
            \\    const uint lane = tid & 31u;
            \\    const uint tile = threadgroup_position_in_grid.x * {d}u + j;
            \\    threadgroup half tg_costs[{d}u];
            \\    threadgroup half* my_costs = tg_costs + j * (2u * CSTRIDE);
            \\
        , .{ tiles_tg, tiles_tg * 2 * cost_stride });
    } else {
        try out.print(allocator,
            \\    const uint lane = tid;
            \\    const uint tile = threadgroup_position_in_grid.x;
            \\    threadgroup half tg_costs[{d}u];
            \\    threadgroup half* my_costs = tg_costs;
            \\    threadgroup uint sh_meta[1];
            \\
        , .{2 * cost_stride});
        if (track_min) try out.appendSlice(allocator, "    threadgroup float sh_sg_min[2][8];\n");
    }
    try out.print(allocator,
        \\    const device float* in_t = tiles + ulong(tile) * 256u;
        \\    const device uint* pull_tab = dq_tab;
        \\    const device float* q_bounds = (const device float*)temp_costs;
        \\    const device uchar* bin_starts = ((const device uchar*)temp_costs) + {d}ul;
        \\    device uchar* back = (device uchar*)temp_edges + ulong(tile) * 256u * SM;
        \\    bool tile_dead = false;
        \\    uint curr = 0u;
        \\
    , .{bounds_bytes});
    if (track_min) try out.appendSlice(allocator, "    float p_min = 0.0f;\n");
    try out.print(allocator,
        \\    for (uint step = 0u; step < {d}u; step++) {{
        \\
    , .{warm_steps + 256});
    if (track_min and sgs > 1) try out.appendSlice(allocator, "        bool just_recentered = false;\n");
    try out.print(allocator,
        \\        if (step == {d}u || (step > {d}u && ((step - {d}u) & 63u) == 0u)) {{
        \\            threadgroup half* c_rec = my_costs + curr * CSTRIDE;
        \\
    , .{ warm_steps, warm_steps, warm_steps });
    if (sgs == 1) {
        try out.print(allocator,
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
            \\
        , .{ s0_len, s0_len });
        if (track_min) try out.appendSlice(allocator, "            p_min = 0.0f;\n");
    } else {
        try out.print(allocator,
            \\            if (tid < 32u) {{
            \\                float lmin = INF;
            \\                for (uint e = tid; e < {d}u; e += 32u) lmin = fmin(lmin, float(c_rec[e]));
            \\                const float sv = simd_min(lmin);
            \\                if (tid == 0u) sh_meta[0] = as_type<uint>(sv);
            \\            }}
            \\            threadgroup_barrier(mem_flags::mem_threadgroup);
            \\            const float mc = as_type<float>(sh_meta[0]);
            \\            if (mc >= INF) tile_dead = true;
            \\            const float sub = (mc < INF) ? mc : 0.0f;
            \\            for (uint e = tid; e < {d}u; e += {d}u) {{
            \\                const float fv = float(c_rec[e]);
            \\                c_rec[e] = half(fv >= INF ? INF : (fv - sub));
            \\            }}
            \\            threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
        , .{ s0_len, s0_len, stride });
        if (track_min) try out.appendSlice(allocator, "            just_recentered = true;\n            p_min = 0.0f;\n");
    }
    try out.print(allocator,
        \\        }}
        \\        const uint ri = (step + {d}u) & 255u;
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        const uint kc = uint(KST[ri & 7u]);
        \\        const uint kn = uint(KST[(ri + 1u) & 7u]);
        \\        (void)kn;
        \\        const float t = in_t[ri];
        \\        if (isnan(t) || isinf(t) || fabs(t) > 20.0f) tile_dead = true;
        \\        const uint bin = simd_broadcast_first((tid & 31u) == 0u ? spec1_bin128(t, q_bounds) : 0u);
        \\        const bool keep = (step >= {d}u);
        \\        threadgroup half* c_prev = my_costs + prev_buf * CSTRIDE;
        \\        threadgroup half* c_curr = my_costs + curr * CSTRIDE;
        \\
    , .{ roll, warm_steps });
    if (track_min) {
        if (sgs > 1) {
            try out.print(allocator,
                \\        if (step > 0u && !just_recentered) {{
                \\            float pm = sh_sg_min[prev_buf][0];
                \\            #pragma clang loop unroll(full)
                \\            for (uint sg = 1u; sg < {d}u; sg++) pm = fmin(pm, sh_sg_min[prev_buf][sg]);
                \\            p_min = pm;
                \\        }}
                \\
            , .{sgs});
        }
        try out.appendSlice(allocator, "        float step_min = INF;\n");
    }

    var bmin_buf: [64]u8 = undefined;
    const bmin_expr = std.fmt.bufPrint(&bmin_buf, "bin_starts + ulong(bin) * {d}u", .{sm}) catch unreachable;
    if (!has_k_max) {
        try emitPullLutScan(&out, allocator, w, k_min, stride, "pull_tab", bmin_expr, true, track_min, allow_two_stage and k_min >= 7);
    } else {
        try out.print(allocator, "        if (kn == {d}u) {{\n", .{k_min});
        try emitPullLutScan(&out, allocator, w, k_min, stride, "pull_tab", bmin_expr, true, track_min, allow_two_stage and k_min >= 7);
        try out.appendSlice(allocator, "        } else {\n");
        var alt_buf: [64]u8 = undefined;
        const alt_expr = std.fmt.bufPrint(&alt_buf, "pull_tab + {d}ul", .{table_elems}) catch unreachable;
        var bmax_buf: [80]u8 = undefined;
        const bmax_expr = std.fmt.bufPrint(&bmax_buf, "bin_starts + {d}ul + ulong(bin) * {d}u", .{ bin_bytes_min, edges_max }) catch unreachable;
        try emitPullLutScan(&out, allocator, w, k_max, stride, alt_expr, bmax_expr, true, track_min, allow_two_stage and k_max >= 7);
        try out.appendSlice(allocator, "        }\n");
    }
    if (track_min) {
        if (sgs == 1) {
            try out.appendSlice(allocator, "        p_min = simd_min(step_min);\n");
        } else {
            try out.appendSlice(allocator,
                \\        {
                \\            const float sg_min = simd_min(step_min);
                \\            if ((tid & 31u) == 0u) sh_sg_min[curr][tid >> 5u] = sg_min;
                \\        }
                \\
            );
        }
    }

    try out.print(allocator,
        \\        {s}
        \\    }}
        \\    {s}
        \\
    , .{ step_bar, end_bar });
    if (sgs > 1) try out.appendSlice(allocator, "    if (tid < 32u) {\n");
    try out.print(allocator,
        \\    const uint tb_lane = tid & 31u;
        \\    threadgroup half* c_end = my_costs + curr * CSTRIDE;
        \\    float lb = INF; uint li = 0xFFFFFFFFu;
        \\    for (uint e = tb_lane; e < {d}u; e += 32u) {{
        \\        const float v = float(c_end[e]);
        \\        if (v < lb) {{ lb = v; li = e; }}
        \\    }}
        \\    const float sv0 = simd_min(lb);
        \\    const uint si0 = simd_min(lb == sv0 ? li : 0xFFFFFFFFu);
        \\    if (sv0 >= INF) tile_dead = true;
        \\    threadgroup ushort* sh_cw = (threadgroup ushort*)(my_costs + (1u - curr) * CSTRIDE);
        \\    threadgroup ushort* sh_saved = sh_cw + 256u;
        \\    uint closed_u = 0u;
        \\    uint o0_out = 0u;
        \\    if (tb_lane == 0u && !tile_dead) {{
        \\        uint cur_start = (si0 == 0xFFFFFFFFu) ? 0u : si0;
        \\        uint o0 = 0u;
        \\        bool closed = false;
        \\        for (uint hop = 1u; hop <= 8u; hop++) {{
        \\            if (float(c_end[cur_start]) >= INF) break;
        \\            uint edge = cur_start;
        \\            bool merged = false;
        \\            for (int ri = 255; ri >= 0; ri--) {{
        \\                if (hop >= 2u && edge == uint(sh_saved[uint(ri)])) {{
        \\                    merged = true;
        \\                    break;
        \\                }}
        \\                const uint bph = uint(ri) & 7u;
        \\                const uint kc = uint(KST[bph]);
        \\                const uint kn = uint(KST[(bph + 1u) & 7u]);
        \\                const uint sb = {d}u - kn;
        \\                const uint cw = (uint(back[ulong(ri) * SM + edge]) << sb) | edge;
        \\                sh_saved[uint(ri)] = ushort(edge);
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
        \\        for (uint ri = tb_lane; ri < 256u; ri += 32u) {{
        \\            const uint cw = uint(sh_cw[ri]);
        \\            indices[tile * 256u + ri] = ushort(cw);
        \\            q_tiles[tile * 256u + ri] = spec1_dec_hm(cw * 0x{x}u, 0x{x}u, {d}.0f);
        \\        }}
        \\    }} else if (tb_lane == 0u) {{
        \\        const uint idx = atomic_fetch_add_explicit(fail_meta, 1u, memory_order_relaxed);
        \\        ((device uint*)fail_meta)[1u + idx * 2u] = tile;
        \\        ((device uint*)fail_meta)[2u + idx * 2u] = tile_dead ? 0u : o0_out;
        \\    }}
        \\
    , .{ s0_len, w, hm.mult, hm.mask, hm.scale });
    if (sgs > 1) try out.appendSlice(allocator, "    }\n");
    return out.toOwnedSliceSentinel(allocator, 0);
}

/// Zero-traceback, zero-`temp_edges` 1D Sorted Pull (128-bin LUT, 2-stage for `K=7,8`) `scale256` kernel for `SPEC1` `K = 5..8`.
pub fn pullScaleSource(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window) ![:0]u8 {
    return pullScaleSourceMode(allocator, rate, window, true);
}

fn pullScaleSourceMode(allocator: std.mem.Allocator, rate: format.Rate, window: format.Window, allow_two_stage: bool) ![:0]u8 {
    const w: u32 = window.bits();
    const ks = ksteps(rate);
    const k_min: u32 = std.mem.min(u8, &ks);
    const k_max: u32 = std.mem.max(u8, &ks);
    const has_k_max = k_max > k_min;
    const track_min = allow_two_stage and k_max >= 7;
    const sm: u32 = @as(u32, 1) << @intCast(w - k_min);
    const edges_max: u32 = if (has_k_max) @as(u32, 1) << @intCast(w - k_max) else sm;
    const cost_stride: u32 = @max(sm, 512);
    const sgs: u32 = pullSgsPerTile(rate, window);
    std.debug.assert(sgs <= 8);
    const tiles_tg: u32 = pullTilesPerTg(rate, window);
    const stride: u32 = sgs * 32;
    const s0_len: u32 = @as(u32, 1) << @intCast(w - ks[0]);
    const table_elems: u64 = @as(u64, 1) << @intCast(w);
    const bounds_bytes: u64 = @as(u64, pull_num_bins) * @sizeOf(f32);
    const bin_bytes_min: u64 = @as(u64, pull_num_bins) * sm;
    const step_bar: []const u8 = if (sgs > 1) "threadgroup_barrier(mem_flags::mem_threadgroup);" else "simdgroup_barrier(mem_flags::mem_threadgroup);";

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.print(allocator,
        \\    (void)indices; (void)temp_edges;
        \\    constexpr uint CSTRIDE = {d}u;
        \\    constexpr float INF = 65504.0f;
        \\    const uint tid = thread_position_in_threadgroup.x;
        \\
    , .{cost_stride});
    if (sgs == 1) {
        try out.print(allocator,
            \\    const uint j = tid >> 5u;
            \\    const uint lane = tid & 31u;
            \\    const uint tile = threadgroup_position_in_grid.x * {d}u + j;
            \\    threadgroup half tg_costs[{d}u];
            \\    threadgroup half* my_costs = tg_costs + j * (2u * CSTRIDE);
            \\
        , .{ tiles_tg, tiles_tg * 2 * cost_stride });
    } else {
        try out.print(allocator,
            \\    const uint lane = tid;
            \\    const uint tile = threadgroup_position_in_grid.x;
            \\    threadgroup half tg_costs[{d}u];
            \\    threadgroup half* my_costs = tg_costs;
            \\    threadgroup uint sh_meta[1];
            \\
        , .{2 * cost_stride});
        if (track_min) try out.appendSlice(allocator, "    threadgroup float sh_sg_min[2][8];\n");
    }
    try out.print(allocator,
        \\    const device float* in_t = tiles + ulong(tile) * 256u;
        \\    const device uint* pull_tab = dq_tab;
        \\    const device float* q_bounds = (const device float*)temp_costs;
        \\    const device uchar* bin_starts = ((const device uchar*)temp_costs) + {d}ul;
        \\    float shift_acc = 0.0f;
        \\    uint curr = 0u;
        \\
    , .{bounds_bytes});
    if (track_min) try out.appendSlice(allocator, "    float p_min = 0.0f;\n");
    try out.appendSlice(allocator,
        \\    for (uint step = 0u; step < 256u; step++) {
        \\
    );
    if (track_min and sgs > 1) try out.appendSlice(allocator, "        bool just_recentered = false;\n");
    try out.appendSlice(allocator,
        \\        if (step > 0u && (step & 31u) == 0u) {
        \\            threadgroup half* c_rec = my_costs + curr * CSTRIDE;
        \\
    );
    if (sgs == 1) {
        try out.print(allocator,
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
            \\
        , .{ s0_len, s0_len });
        if (track_min) try out.appendSlice(allocator, "            p_min = 0.0f;\n");
    } else {
        try out.print(allocator,
            \\            if (tid < 32u) {{
            \\                float lmin = INF;
            \\                for (uint e = tid; e < {d}u; e += 32u) lmin = fmin(lmin, float(c_rec[e]));
            \\                const float sv = simd_min(lmin);
            \\                const float mv = (sv < INF) ? sv : 0.0f;
            \\                if (tid == 0u) {{ shift_acc += mv; sh_meta[0] = as_type<uint>(mv); }}
            \\            }}
            \\            threadgroup_barrier(mem_flags::mem_threadgroup);
            \\            const float sub = as_type<float>(sh_meta[0]);
            \\            for (uint e = tid; e < {d}u; e += {d}u) {{
            \\                const float fv = float(c_rec[e]);
            \\                c_rec[e] = half(fv >= INF ? INF : (fv - sub));
            \\            }}
            \\            threadgroup_barrier(mem_flags::mem_threadgroup);
            \\
        , .{ s0_len, s0_len, stride });
        if (track_min) try out.appendSlice(allocator, "            just_recentered = true;\n            p_min = 0.0f;\n");
    }
    try out.appendSlice(allocator,
        \\        }
        \\        const uint prev_buf = curr;
        \\        curr = 1u - curr;
        \\        const uint kc = uint(KST[step & 7u]);
        \\        const uint kn = uint(KST[(step + 1u) & 7u]);
        \\        (void)kn;
        \\        const float raw_t = in_t[step];
        \\        const float t = select(clamp(raw_t, -120.0f, 120.0f), 0.0f, isnan(raw_t) || isinf(raw_t));
        \\        const uint bin = simd_broadcast_first((tid & 31u) == 0u ? spec1_bin128(t, q_bounds) : 0u);
        \\        threadgroup half* c_prev = my_costs + prev_buf * CSTRIDE;
        \\        threadgroup half* c_curr = my_costs + curr * CSTRIDE;
        \\
    );
    if (track_min) {
        if (sgs > 1) {
            try out.print(allocator,
                \\        if (step > 0u && !just_recentered) {{
                \\            float pm = sh_sg_min[prev_buf][0];
                \\            #pragma clang loop unroll(full)
                \\            for (uint sg = 1u; sg < {d}u; sg++) pm = fmin(pm, sh_sg_min[prev_buf][sg]);
                \\            p_min = pm;
                \\        }}
                \\
            , .{sgs});
        }
        try out.appendSlice(allocator, "        float step_min = INF;\n");
    }

    var bmin_buf: [64]u8 = undefined;
    const bmin_expr = std.fmt.bufPrint(&bmin_buf, "bin_starts + ulong(bin) * {d}u", .{sm}) catch unreachable;
    if (!has_k_max) {
        try emitPullLutScan(&out, allocator, w, k_min, stride, "pull_tab", bmin_expr, false, track_min, allow_two_stage and k_min >= 7);
    } else {
        try out.print(allocator, "        if (kn == {d}u) {{\n", .{k_min});
        try emitPullLutScan(&out, allocator, w, k_min, stride, "pull_tab", bmin_expr, false, track_min, allow_two_stage and k_min >= 7);
        try out.appendSlice(allocator, "        } else {\n");
        var alt_buf: [64]u8 = undefined;
        const alt_expr = std.fmt.bufPrint(&alt_buf, "pull_tab + {d}ul", .{table_elems}) catch unreachable;
        var bmax_buf: [80]u8 = undefined;
        const bmax_expr = std.fmt.bufPrint(&bmax_buf, "bin_starts + {d}ul + ulong(bin) * {d}u", .{ bin_bytes_min, edges_max }) catch unreachable;
        try emitPullLutScan(&out, allocator, w, k_max, stride, alt_expr, bmax_expr, false, track_min, allow_two_stage and k_max >= 7);
        try out.appendSlice(allocator, "        }\n");
    }
    if (track_min) {
        if (sgs == 1) {
            try out.appendSlice(allocator, "        p_min = simd_min(step_min);\n");
        } else {
            try out.appendSlice(allocator,
                \\        {
                \\            const float sg_min = simd_min(step_min);
                \\            if ((tid & 31u) == 0u) sh_sg_min[curr][tid >> 5u] = sg_min;
                \\        }
                \\
            );
        }
    }

    try out.print(allocator,
        \\        {s}
        \\    }}
        \\
    , .{step_bar});
    if (sgs > 1) try out.appendSlice(allocator, "    if (tid < 32u) {\n");
    try out.print(allocator,
        \\    const uint tb_lane = tid & 31u;
        \\    threadgroup half* c_end = my_costs + curr * CSTRIDE;
        \\    float lmin = INF;
        \\    for (uint e = tb_lane; e < {d}u; e += 32u) lmin = fmin(lmin, float(c_end[e]));
        \\    const float sv = simd_min(lmin);
        \\    if (tb_lane == 0u) q_tiles[tile] = shift_acc + sv;
        \\
    , .{s0_len});
    if (sgs > 1) try out.appendSlice(allocator, "    }\n");
    return out.toOwnedSliceSentinel(allocator, 0);
}

test "spec1_kernel: every spec1-w15 and spec1-w16 rate produces a valid plan fitting 32 KiB TG SRAM" {
    const t = std.testing;
    const codebook_tables = @import("sushi_trellis").codebook_tables;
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
    const codebook_tables = @import("sushi_trellis").codebook_tables;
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

test "spec1_kernel: 1D Sorted Pull table sorting, 128-bin LUT bounds, and TG SRAM invariants hold across K=5..8 w15/w16" {
    const t = std.testing;
    const codebook_tables = @import("sushi_trellis").codebook_tables;
    const decs = [_]format.Decode{
        .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") },
        .{ .codebook = .spec1, .window = .w16, .table = codebook_tables.indexOf("spec1-w16") },
    };
    const rates = [_]u32{ 80, 88, 96, 104, 112, 120, 128 };
    for (decs) |dec| {
        try t.expect(!pullEligible(.{ .n = 64 }, dec));
        try t.expect(!pullEligible(.{ .n = 78 }, dec));
    }
    const Job = struct {
        decs: []const format.Decode,
        next: std.atomic.Value(usize) = .init(0),
        err: ?anyerror = null,
        err_mu: std.c.pthread_mutex_t = .{},

        fn work(self: *@This()) void {
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.decs.len * rates.len) return;
                self.checkOne(self.decs[idx / rates.len], rates[idx % rates.len]) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.err_mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.err_mu);
                    return;
                };
            }
        }

        fn checkOne(_: *@This(), dec: format.Decode, n: u32) !void {
            const w: u5 = @intCast(dec.window.bits());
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
            var tabs = try buildPullTables(t.allocator, hm, dec.window, k_min, has_k_max);
            defer tabs.deinit(t.allocator);

            const sb: u5 = w - k_min;
            const edges: usize = @as(usize, 1) << sb;
            const kk: usize = @as(usize, 1) << k_min;
            for ([_]usize{ 0, edges - 1 }) |e| {
                var prev_w: f32 = -std.math.inf(f32);
                var seen: [256]bool = @splat(false);
                for (0..kk) |r| {
                    const entry = tabs.sorted[r * edges + e];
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
                // Verify 128-bin LUT starts are monotonic and within [0, kk - pullWindowM(k_min)].
                const bstarts = tabs.bin_meta[pull_num_bins * @sizeOf(f32) ..];
                var prev_s: u8 = 0;
                for (0..pull_num_bins) |b| {
                    const s = bstarts[b * edges + e];
                    try t.expect(s >= prev_s);
                    try t.expect(s <= kk - pullWindowM(k_min));
                    prev_s = s;
                }
            }

            const src = try pullWavaSource(t.allocator, rate, dec.window, hm, defaultWarmup(rate));
            defer t.allocator.free(src);
            try t.expect(std.mem.indexOf(u8, src, "mem_flags::mem_device") != null);
        }
    };
    var job = Job{ .decs = &decs };
    const n_workers = @min(std.Thread.getCpuCount() catch 4, 8);
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_workers - 1) |_| {
        threads[spawned] = std.Thread.spawn(.{}, Job.work, .{&job}) catch break;
        spawned += 1;
    }
    job.work();
    for (threads[0..spawned]) |th| th.join();
    if (job.err) |e| return e;
}

// Anchors `Spec1WavaForgetting.lean` (`all_runnable_rates_horizon_and_warmup`) and
// `Spec1PullQuantile.lean` (`spec1Bin128_exact`, `pullWindowStart_mono_and_bounded`).
test "spec1_kernel: tightened defaultWarmup and dead-clamp removal match Lean proofs" {
    const t = std.testing;
    const codebook_tables = @import("sushi_trellis").codebook_tables;
    try t.expectEqual(@as(u32, 48), defaultWarmup(.{ .n = 24 }));
    try t.expectEqual(@as(u32, 48), defaultWarmup(.{ .n = 30 }));
    try t.expectEqual(@as(u32, 32), defaultWarmup(.{ .n = 32 }));
    try t.expectEqual(@as(u32, 32), defaultWarmup(.{ .n = 48 }));
    try t.expectEqual(@as(u32, 32), defaultWarmup(.{ .n = 62 }));
    try t.expectEqual(@as(u32, 16), defaultWarmup(.{ .n = 64 }));
    try t.expectEqual(@as(u32, 16), defaultWarmup(.{ .n = 80 }));
    try t.expectEqual(@as(u32, 16), defaultWarmup(.{ .n = 94 }));
    try t.expectEqual(@as(u32, 8), defaultWarmup(.{ .n = 96 }));
    try t.expectEqual(@as(u32, 8), defaultWarmup(.{ .n = 112 }));
    try t.expectEqual(@as(u32, 8), defaultWarmup(.{ .n = 128 }));

    const dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") };
    const rate = format.Rate{ .n = 128 };
    const hdr = try pullHeader(t.allocator, rate);
    defer t.allocator.free(hdr);
    try t.expect(std.mem.indexOf(u8, hdr, "min(b, 127u)") == null);
    const wava = try pullWavaSource(t.allocator, rate, dec.window, dec.hashMask(rate).?, defaultWarmup(rate));
    defer t.allocator.free(wava);
    try t.expect(std.mem.indexOf(u8, wava, "min(uint(bstarts[e])") == null);
    const scale = try pullScaleSource(t.allocator, rate, dec.window);
    defer t.allocator.free(scale);
    try t.expect(std.mem.indexOf(u8, scale, "min(uint(bstarts[e])") == null);
}

// Verifies `Spec1PullQuantile.lean` (`window_viterbi_exact_certificate`): 2-stage pull at K=7,8 is
// bit-exact with 1-stage pull across both `pullWavaSource` and `pullScaleSource` on GPU.
test "spec1_kernel: K=7,8 2-stage pull is bit-exact with 1-stage pull on GPU for w15 and w16" {
    const metal_ctx = @import("../core/metal_ctx.zig");
    try metal_ctx.requireGpu();
    const t = std.testing;
    const codebook_tables = @import("sushi_trellis").codebook_tables;
    const ctx = try metal_ctx.default();

    const n_tiles: usize = 64;
    const tile_len: usize = encode.tile_len;
    const tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
    defer t.allocator.free(tiles);
    var prng = std.Random.DefaultPrng.init(0x5EC1_257A);
    const rng = prng.random();
    for (0..n_tiles) |ti| {
        for (0..tile_len) |i| {
            var v = rng.floatNorm(f32);
            if (ti >= 24 and ti < 56 and (i % 7 == 0)) v *= 3.5;
            tiles[ti * tile_len + i] = v;
        }
    }
    // Boundary/outlier tiles to exercise extreme bins (0, 127), clamping, and dead-tile handling.
    @memset(tiles[56 * tile_len .. 57 * tile_len], -4.5);
    @memset(tiles[57 * tile_len .. 58 * tile_len], 4.5);
    @memset(tiles[58 * tile_len .. 59 * tile_len], 25.0);
    @memset(tiles[59 * tile_len .. 60 * tile_len], -25.0);
    @memset(tiles[60 * tile_len .. 61 * tile_len], 195.0);
    tiles[61 * tile_len + 13] = std.math.nan(f32);
    tiles[62 * tile_len + 29] = std.math.inf(f32);
    tiles[63 * tile_len + 41] = -std.math.inf(f32);

    const in_bytes = n_tiles * tile_len * @sizeOf(f32);
    const in_entry = try ctx.acquirePooled(in_bytes);
    defer ctx.releasePooled(in_entry);
    @memcpy(in_entry.buf.bytes()[0..in_bytes], std.mem.sliceAsBytes(tiles));

    const decs = [_]format.Decode{
        .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") },
        .{ .codebook = .spec1, .window = .w16, .table = codebook_tables.indexOf("spec1-w16") },
    };

    const wrapKernel = struct {
        fn compile(alloc: std.mem.Allocator, c: *metal_ctx.Ctx, key: []const u8, hdr: [:0]const u8, body: [:0]const u8) !@import("tensor_host").metal.Pipeline {
            const full_src = try std.fmt.allocPrintSentinel(alloc,
                \\#include <metal_stdlib>
                \\using namespace metal;
                \\{s}
                \\kernel void spec1_entry(
                \\    const device float* tiles [[buffer(0)]],
                \\    const device uint* dq_tab [[buffer(1)]],
                \\    device float* q_tiles [[buffer(2)]],
                \\    device ushort* indices [[buffer(3)]],
                \\    device uint* temp_edges [[buffer(4)]],
                \\    device uint* temp_costs [[buffer(5)]],
                \\    device atomic_uint* fail_meta [[buffer(6)]],
                \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                \\    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
                \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]])
                \\{{
                \\    (void)dq_tab;
                \\    (void)temp_costs;
                \\    (void)fail_meta;
                \\    (void)thread_index_in_simdgroup;
                \\    (void)simdgroup_index_in_threadgroup;
                \\{s}
                \\}}
                \\
            , .{ hdr, body }, 0);
            defer alloc.free(full_src);
            return c.getOrCompile(key, full_src, "spec1_entry", true);
        }
    };

    // Build all 8 table sets and compile all 32 Metal pipelines in parallel across worker threads.
    const pull_rates = [_]u32{ 104, 112, 120, 128 };
    const Pipeline = @import("tensor_host").metal.Pipeline;
    const Prepared = struct {
        tabs: ?PullTables = null,
        pipe1: Pipeline = undefined,
        pipe2: Pipeline = undefined,
        spipe1: Pipeline = undefined,
        spipe2: Pipeline = undefined,
    };
    var prepped: [decs.len * pull_rates.len]Prepared = @splat(.{});
    defer for (&prepped) |*p| if (p.tabs) |*tb| tb.deinit(t.allocator);

    const PrepWork = struct {
        ctx: *metal_ctx.Ctx,
        decs: []const format.Decode,
        prepped: []Prepared,
        next: std.atomic.Value(usize) = .init(0),
        err: ?anyerror = null,
        mu: std.c.pthread_mutex_t = .{},

        fn work(self: *@This()) void {
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.prepped.len) return;
                self.prepOne(idx) catch |e| {
                    _ = std.c.pthread_mutex_lock(&self.mu);
                    if (self.err == null) self.err = e;
                    _ = std.c.pthread_mutex_unlock(&self.mu);
                    return;
                };
            }
        }

        fn prepOne(self: *@This(), idx: usize) !void {
            const dec = self.decs[idx / pull_rates.len];
            const n = pull_rates[idx % pull_rates.len];
            const rate = format.Rate{ .n = n };
            const hm = dec.hashMask(rate).?;
            const warm = defaultWarmup(rate);
            const ks = ksteps(rate);
            const k_min: u5 = @intCast(std.mem.min(u8, &ks));
            const has_k_max = std.mem.max(u8, &ks) > k_min;
            self.prepped[idx].tabs = try buildPullTables(t.allocator, hm, dec.window, k_min, has_k_max);

            const hdr = try pullHeader(t.allocator, rate);
            defer t.allocator.free(hdr);
            const src_1s = try pullWavaSourceMode(t.allocator, rate, dec.window, hm, warm, false);
            defer t.allocator.free(src_1s);
            const src_2s = try pullWavaSourceMode(t.allocator, rate, dec.window, hm, warm, true);
            defer t.allocator.free(src_2s);
            const sc_1s = try pullScaleSourceMode(t.allocator, rate, dec.window, false);
            defer t.allocator.free(sc_1s);
            const sc_2s = try pullScaleSourceMode(t.allocator, rate, dec.window, true);
            defer t.allocator.free(sc_2s);

            var kbuf: [96]u8 = undefined;
            const key1 = std.fmt.bufPrint(&kbuf, "test_pull1s_wava_n{d}_w{d}_W{d}", .{ n, dec.window.bits(), warm }) catch unreachable;
            self.prepped[idx].pipe1 = try wrapKernel.compile(t.allocator, self.ctx, key1, hdr, src_1s);
            const key2 = std.fmt.bufPrint(&kbuf, "test_pull2s_wava_n{d}_w{d}_W{d}", .{ n, dec.window.bits(), warm }) catch unreachable;
            self.prepped[idx].pipe2 = try wrapKernel.compile(t.allocator, self.ctx, key2, hdr, src_2s);
            const skey1 = std.fmt.bufPrint(&kbuf, "test_pull1s_scale_n{d}_w{d}", .{ n, dec.window.bits() }) catch unreachable;
            self.prepped[idx].spipe1 = try wrapKernel.compile(t.allocator, self.ctx, skey1, hdr, sc_1s);
            const skey2 = std.fmt.bufPrint(&kbuf, "test_pull2s_scale_n{d}_w{d}", .{ n, dec.window.bits() }) catch unreachable;
            self.prepped[idx].spipe2 = try wrapKernel.compile(t.allocator, self.ctx, skey2, hdr, sc_2s);
        }
    };
    var pw = PrepWork{ .ctx = ctx, .decs = &decs, .prepped = &prepped };
    const n_workers = @min(prepped.len, std.Thread.getCpuCount() catch 4);
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..n_workers - 1) |_| {
        threads[spawned] = std.Thread.spawn(.{}, PrepWork.work, .{&pw}) catch break;
        spawned += 1;
    }
    pw.work();
    for (threads[0..spawned]) |th| th.join();
    if (pw.err) |e| return e;

    for (decs, 0..) |dec, di| {
        for (pull_rates, 0..) |n, ri| {
            const p_idx = di * pull_rates.len + ri;
            const rate = format.Rate{ .n = n };
            const sm = pullSm(rate, dec.window);
            const threads_per_tg = pullThreads(rate, dec.window);
            const tabs = prepped[p_idx].tabs.?;

            const sorted_bytes = tabs.sorted.len * @sizeOf(u32);
            const sorted_entry = try ctx.acquirePooled(sorted_bytes);
            defer ctx.releasePooled(sorted_entry);
            @memcpy(sorted_entry.buf.bytes()[0..sorted_bytes], std.mem.sliceAsBytes(tabs.sorted));
            const meta_entry = try ctx.acquirePooled(tabs.bin_meta.len);
            defer ctx.releasePooled(meta_entry);
            @memcpy(meta_entry.buf.bytes()[0..tabs.bin_meta.len], tabs.bin_meta);

            const pipe1 = prepped[p_idx].pipe1;
            const pipe2 = prepped[p_idx].pipe2;

            const q_bytes = n_tiles * tile_len * @sizeOf(f32);
            const idx_bytes = n_tiles * tile_len * @sizeOf(u16);
            const back_bytes = n_tiles * 256 * @as(usize, sm);
            const fail_bytes = (1 + n_tiles * 2) * @sizeOf(u32);

            const q1 = try ctx.acquirePooled(q_bytes);
            defer ctx.releasePooled(q1);
            const idx1 = try ctx.acquirePooled(idx_bytes);
            defer ctx.releasePooled(idx1);
            const q2 = try ctx.acquirePooled(q_bytes);
            defer ctx.releasePooled(q2);
            const idx2 = try ctx.acquirePooled(idx_bytes);
            defer ctx.releasePooled(idx2);
            const back = try ctx.acquirePooled(back_bytes);
            defer ctx.releasePooled(back);
            const fail1 = try ctx.acquirePooled(fail_bytes);
            defer ctx.releasePooled(fail1);
            const fail2 = try ctx.acquirePooled(fail_bytes);
            defer ctx.releasePooled(fail2);

            @memset(q1.buf.bytes()[0..q_bytes], 0);
            @memset(idx1.buf.bytes()[0..idx_bytes], 0);
            @memset(fail1.buf.bytes()[0..fail_bytes], 0);
            const p1 = ctx.begin();
            p1.pipeline(pipe1);
            p1.buffer(in_entry.buf, 0, 0);
            p1.buffer(sorted_entry.buf, 0, 1);
            p1.buffer(q1.buf, 0, 2);
            p1.buffer(idx1.buf, 0, 3);
            p1.buffer(back.buf, 0, 4);
            p1.buffer(meta_entry.buf, 0, 5);
            p1.buffer(fail1.buf, 0, 6);
            p1.dispatchGroups(.{ .x = n_tiles }, .{ .x = threads_per_tg });
            try p1.commit().wait();

            @memset(q2.buf.bytes()[0..q_bytes], 0);
            @memset(idx2.buf.bytes()[0..idx_bytes], 0);
            @memset(fail2.buf.bytes()[0..fail_bytes], 0);
            const p2 = ctx.begin();
            p2.pipeline(pipe2);
            p2.buffer(in_entry.buf, 0, 0);
            p2.buffer(sorted_entry.buf, 0, 1);
            p2.buffer(q2.buf, 0, 2);
            p2.buffer(idx2.buf, 0, 3);
            p2.buffer(back.buf, 0, 4);
            p2.buffer(meta_entry.buf, 0, 5);
            p2.buffer(fail2.buf, 0, 6);
            p2.dispatchGroups(.{ .x = n_tiles }, .{ .x = threads_per_tg });
            try p2.commit().wait();

            const f1: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, fail1.buf.bytes()[0..fail_bytes]));
            const f2: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, fail2.buf.bytes()[0..fail_bytes]));
            try t.expectEqual(f1[0], f2[0]);
            try t.expectEqualSlices(u8, idx1.buf.bytes()[0..idx_bytes], idx2.buf.bytes()[0..idx_bytes]);
            try t.expectEqualSlices(u8, q1.buf.bytes()[0..q_bytes], q2.buf.bytes()[0..q_bytes]);

            // 2. Scale pull: 1-stage vs 2-stage bit-exact parity.
            const spipe1 = prepped[p_idx].spipe1;
            const spipe2 = prepped[p_idx].spipe2;

            const sc_bytes = n_tiles * @sizeOf(f32);
            @memset(q1.buf.bytes()[0..sc_bytes], 0);
            @memset(q2.buf.bytes()[0..sc_bytes], 0);
            const sp1 = ctx.begin();
            sp1.pipeline(spipe1);
            sp1.buffer(in_entry.buf, 0, 0);
            sp1.buffer(sorted_entry.buf, 0, 1);
            sp1.buffer(q1.buf, 0, 2);
            sp1.buffer(idx1.buf, 0, 3);
            sp1.buffer(back.buf, 0, 4);
            sp1.buffer(meta_entry.buf, 0, 5);
            sp1.buffer(fail1.buf, 0, 6);
            sp1.dispatchGroups(.{ .x = n_tiles }, .{ .x = threads_per_tg });
            try sp1.commit().wait();

            const sp2 = ctx.begin();
            sp2.pipeline(spipe2);
            sp2.buffer(in_entry.buf, 0, 0);
            sp2.buffer(sorted_entry.buf, 0, 1);
            sp2.buffer(q2.buf, 0, 2);
            sp2.buffer(idx2.buf, 0, 3);
            sp2.buffer(back.buf, 0, 4);
            sp2.buffer(meta_entry.buf, 0, 5);
            sp2.buffer(fail2.buf, 0, 6);
            sp2.dispatchGroups(.{ .x = n_tiles }, .{ .x = threads_per_tg });
            try sp2.commit().wait();

            try t.expectEqualSlices(u8, q1.buf.bytes()[0..sc_bytes], q2.buf.bytes()[0..sc_bytes]);
        }
    }
}
