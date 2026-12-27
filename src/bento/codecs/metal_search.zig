const std = @import("std");
const timeline = @import("tensor_host").timeline;
const metal_ctx = @import("../core/metal_ctx.zig");
const metal = metal_ctx.metal;
const format = @import("sushi_trellis").format;
const encode = @import("encode.zig");
const quantize = @import("quantize.zig");
const st = @import("../core/safetensors.zig");
const stages_mod = @import("../core/stages.zig");
const gpu_factor = @import("gpu_factor.zig");
const pair_search = @import("pair_search.zig");
const pair_kernel = @import("pair_kernel.zig");
const spec1_kernel = @import("spec1_kernel.zig");
const types = @import("types.zig");
const expectError = @import("../core/test_expect.zig").expectError;
pub const Pool = @import("../core/pool.zig").Pool;

pub const tile_len = encode.tile_len;
const max_scratch_bytes: usize = 2048 * 1024 * 1024;
const launch_tiles_cap: usize = 4096;

pub const Error = types.metal_search.Error;

const Phase = struct {
    k: u32,
    kr: u32,
    kk: u32,
    edges: u32,
    gsz: u32,
    blocks: u32,
    cache_prev: bool,
    bits: u32,
    pack: u32,
    elem_bits: u32,
    row_bytes: u32,
};

const Plan = struct {
    period: usize,
    phases: [8]Phase,
    edges_max: u32,
    threads: u32,
    row_bytes: u32,
    row_words: u32,
    global_costs: bool,
    single_costs: bool,
    table: bool,
    /// K1.5 at window 15 (fresh bits 1, 2): each 2-bit step and the 1-bit step after it run as one, the 2-bit
    /// step's costs kept in registers, so the threadgroup row holds only the 1-bit step's 8192 costs.
    pairs: bool = false,
};

const pair_window = 15;
const pair_row = 1 << (pair_window - 2);

/// Apple GPUs give a threadgroup 32 KB; scratch (pin, argmin reduction, pass-1 states) aliases the dead cost row.
const single_cost_bytes = 32 * 1024;
const single_prev_regs = 32;
// The most a threadgroup can hold on any Apple GPU; a pipeline may allow fewer.
const device_threads = 1024;
const single_threads = device_threads;
const plain_threads = 256;

/// Wide windows keep one cost row in threadgroup memory, read a decode table and run 1024 threads per tile
/// when every phase's predecessor costs fit in registers; other plans keep both rows and hash every codeword.
fn buildPlan(rate: format.Rate, dec: format.Decode, max_threads: u32) Error!Plan {
    var wide = try planFor(rate, dec, @min(single_threads, floorPow2(max_threads)));
    wide.pairs = wide.single_costs and wide.threads == 1024 and dec.window.bits() == pair_window and wide.period == 2 and
        wide.phases[0].k == 1 and wide.phases[1].k == 2;
    if (wide.single_costs) return wide;
    return planFor(rate, dec, @min(plain_threads, floorPow2(max_threads)));
}

// PAIR1 has its own pair-step plan. The scalar planner cannot size W18 scratch.
fn validateSearch(rate: format.Rate, dec: format.Decode) Error!void {
    if (dec.isPair1V2() or dec.isPair1W18V3() or dec.window == .w18 or dec.window == .w16_18) {
        if (!encode.pairSearchable(dec, rate)) return error.RateUnsupported;
        return;
    }
    _ = try buildPlan(rate, dec, device_threads);
}

fn floorPow2(x: u32) u32 {
    return if (x == 0) 0 else @as(u32, 1) << @intCast(31 - @clz(x));
}

fn planFor(rate: format.Rate, dec: format.Decode, max_threads: u32) Error!Plan {
    if (!encode.runnableRate(rate)) return error.RateUnsupported;
    const w: u32 = dec.window.bits();
    if (w < 12 or w > 16) return error.WindowUnsupported;
    if (!encode.searchable(dec, rate)) return error.CodebookUnsupported;
    const period: usize = 16 / std.math.gcd(@as(u32, 16), rate.n);
    var pattern: [8]u32 = undefined;
    var kmin: u32 = 32;
    var kmax: u32 = 0;
    for (0..period) |i| {
        const k: u32 = @intCast(rate.freshBits(i));
        pattern[i] = k;
        kmin = @min(kmin, k);
        kmax = @max(kmax, k);
    }
    if (kmax >= w) return error.WindowTooNarrow;
    const edges_max = @as(u32, 1) << @intCast(w - kmin);
    const threads = @min(max_threads, @as(u32, 1) << @intCast(w - kmax));
    var phases: [8]Phase = undefined;
    var max_rb: u32 = 0;
    for (0..period) |i| {
        const k = pattern[i];
        const k_next = pattern[(i + 1) % period];
        const kr = w - k_next;
        const edges = @as(u32, 1) << @intCast(kr);
        const kk = @as(u32, 1) << @intCast(k_next);
        const gsz_raw = @min(edges / threads, @as(u32, 1) << @intCast(k));
        const cache_prev = gsz_raw > 1 and kk <= 32;
        const gsz: u32 = if (cache_prev) gsz_raw else 1;
        const blocks = edges / (threads * gsz);
        const bits = k_next;
        var pack: u32 = 1;
        while (pack * 2 <= gsz and pack * 2 * bits <= 32) pack *= 2;
        const width = pack * bits;
        const elem_bits: u32 = if (width <= 8) 8 else if (width <= 16) 16 else 32;
        const row_bytes = (edges / pack) * (elem_bits / 8);
        max_rb = @max(max_rb, row_bytes);
        phases[i] = .{
            .k = k,
            .kr = kr,
            .kk = kk,
            .edges = edges,
            .gsz = gsz,
            .blocks = blocks,
            .cache_prev = cache_prev,
            .bits = bits,
            .pack = pack,
            .elem_bits = elem_bits,
            .row_bytes = row_bytes,
        };
    }
    const row_bytes = ((max_rb + 3) / 4) * 4;
    var single = max_threads == single_threads and (w - kmin) > 12 and edges_max * 2 <= single_cost_bytes;
    for (phases[0..period]) |ph| {
        if (!ph.cache_prev or ph.blocks * ph.kk > single_prev_regs) single = false;
    }
    return .{
        .period = period,
        .phases = phases,
        .edges_max = edges_max,
        .threads = threads,
        .row_bytes = row_bytes,
        .row_words = row_bytes / 4,
        .global_costs = (w - kmin) > 12 and !single,
        .single_costs = single,
        .table = single,
    };
}

fn appendDecodeExpr(out: *std.ArrayList(u8), allocator: std.mem.Allocator, code: encode.Code, cw_in: []const u8, dst: []const u8) !void {
    switch (code) {
        // One half sum rounding, then the power-of-two rescale, exactly as `format.decodeHashMask`.
        .hash_mask => |hm| try out.print(allocator,
            \\                uint dq_r = ({s} * 0x{X}u) & 0x{X}u;
            \\                half2 dq_h2 = as_type<half2>(dq_r);
            \\                float {s} = float(dq_h2.x + dq_h2.y) * {d}.0f;
            \\
        , .{ cw_in, hm.mult, hm.mask, dst, hm.scale }),
    }
}

fn appendPtrElem(out: *std.ArrayList(u8), allocator: std.mem.Allocator, ph: Phase, row: []const u8) !void {
    if (ph.elem_bits == 8) {
        try out.print(allocator, "(edge_ptr + ulong({s}) * ROW_BYTES)", .{row});
    } else if (ph.elem_bits == 16) {
        try out.print(allocator, "((device ushort*)(edge_ptr + ulong({s}) * ROW_BYTES))", .{row});
    } else {
        try out.print(allocator, "((device uint*)(edge_ptr + ulong({s}) * ROW_BYTES))", .{row});
    }
}

fn appendPtrRead(out: *std.ArrayList(u8), allocator: std.mem.Allocator, ph: Phase, row: []const u8, edge: []const u8) !void {
    const shift = std.math.log2_int(u32, ph.pack);
    try out.appendSlice(allocator, "(");
    if (ph.pack > 1) try out.appendSlice(allocator, "(");
    try out.appendSlice(allocator, "uint(");
    try appendPtrElem(out, allocator, ph, row);
    if (shift > 0) {
        try out.print(allocator, "[({s} >> {d}u)])", .{ edge, shift });
    } else {
        try out.print(allocator, "[{s}])", .{edge});
    }
    if (ph.pack > 1) {
        try out.print(allocator, " >> (({s} & {d}u) * {d}u))", .{ edge, ph.pack - 1, ph.bits });
    }
    try out.print(allocator, " & {d}u)", .{ph.kk - 1});
}

/// The last step of a pass: 255, or in pass 0 of a shortened pin pass 2A - 1.
fn lastStep(buf: []u8, pin_pass: u32, suffix: []const u8) []const u8 {
    if (pin_pass == encode.full_pin_pass) return std.fmt.bufPrint(buf, "255{s}", .{suffix}) catch unreachable;
    return std.fmt.bufPrint(buf, "(pass == 0u ? {d}{s} : 255{s})", .{ 2 * pin_pass - 1, suffix, suffix }) catch unreachable;
}

fn appendDecode(out: *std.ArrayList(u8), allocator: std.mem.Allocator, code: encode.Code, table: bool, cw_in: []const u8, dst: []const u8) !void {
    if (table) return out.print(allocator, "                float {s} = float(dq_tab[{s}]);\n", .{ dst, cw_in });
    try appendDecodeExpr(out, allocator, code, cw_in, dst);
}

/// A single-buffer step whose edges are scored a packed word at a time: each 4-edge vector loads
/// `half4` codewords from the decode table, scores in `float4` with branchless `select`, stores
/// `half4` costs to threadgroup memory, and compares candidates in ascending fresh order so the
/// choices match the scalar loop bit for bit.
fn appendVecStep(out: *std.ArrayList(u8), allocator: std.mem.Allocator, ph: Phase, pos: []const u8) !void {
    const cast = if (ph.elem_bits == 8) "uchar" else if (ph.elem_bits == 16) "ushort" else "uint";
    try out.print(allocator,
        \\            for (uint bi = 0u; bi < {d}u; bi++) {{
        \\                uint e0 = (bi * THREADS + tid) * {d}u;
        \\                for (uint dw = 0u; dw < {d}u; dw++) {{
        \\                    uint ew = e0 + dw * {d}u;
        \\                    uint pk = 0u;
        \\                    #pragma clang loop unroll(full)
        \\                    for (uint v = 0u; v < {d}u; v++) {{
        \\                        float4 best_v;
        \\                        ushort4 best_f = ushort4(0u);
        \\                        {{
        \\                            float pv = float(prevs[bi][0]);
        \\                            half4 q = *((const device half4*)(dq_tab + ew + v * 4u));
        \\                            float4 dh = float4(q) - target;
        \\                            best_v = fmin(float4(H_INF_F), fma(dh, dh, float4(pv)));
        \\                        }}
        \\                        #pragma clang loop unroll(full)
        \\                        for (uint fresh = 1u; fresh < {d}u; fresh++) {{
        \\                            float pv = float(prevs[bi][fresh]);
        \\                            half4 q = *((const device half4*)(dq_tab + (fresh << {d}u) + ew + v * 4u));
        \\                            float4 dh = float4(q) - target;
        \\                            float4 err = fma(dh, dh, float4(pv));
        \\                            bool4 lt = err < best_v;
        \\                            best_v = select(best_v, err, lt);
        \\                            best_f = select(best_f, ushort4(fresh), lt);
        \\                        }}
        \\                        ((threadgroup half4*)costs)[(ew >> 2) + v] = half4(best_v);
        \\                        pk |= (uint(best_f.x) | (uint(best_f.y) << {d}u) | (uint(best_f.z) << {d}u) | (uint(best_f.w) << {d}u)) << (v * {d}u);
        \\                    }}
        \\                    uint widx = (bi * THREADS + tid) * {d}u + dw;
        \\                    
    , .{ ph.blocks, ph.gsz, ph.gsz / ph.pack, ph.pack, ph.pack / 4, ph.kk, ph.kr, ph.bits, 2 * ph.bits, 3 * ph.bits, 4 * ph.bits, ph.gsz / ph.pack });
    try appendPtrElem(out, allocator, ph, pos);
    try out.print(allocator, "[widx] = {s}(pk);\n                }}\n            }}\n", .{cast});
}

fn appendEdgeLoop(
    out: *std.ArrayList(u8),
    allocator: std.mem.Allocator,
    ph: Phase,
    code: encode.Code,
    plan: Plan,
    cost_store: []const u8,
    prev_cost_load: []const u8,
    first: bool,
    pos: []const u8,
) !void {
    const unroll = if (!first and ph.cache_prev) "#pragma clang loop unroll(full)" else "";
    const single = plan.single_costs and !first;
    if (single) {
        try out.print(allocator,
            \\            half prevs[{d}][{d}];
            \\            #pragma clang loop unroll(full)
            \\            for (uint bi = 0u; bi < {d}u; bi++) {{
            \\                uint e0 = (bi * THREADS + tid) * {d}u;
            \\                #pragma clang loop unroll(full)
            \\                for (uint pf = 0u; pf < {d}u; pf++) {{
            \\                    uint pred = ((pf << {d}u) | e0) >> {d}u;
            \\                    prevs[bi][pf] = {s};
            \\                }}
            \\            }}
            \\            threadgroup_barrier(mem_flags::mem_threadgroup);
            \\            #pragma clang loop unroll(full)
            \\
        , .{ ph.blocks, ph.kk, ph.blocks, ph.gsz, ph.kk, ph.kr, ph.k, prev_cost_load });
        if (plan.table and ph.pack % 4 == 0) return appendVecStep(out, allocator, ph, pos);
    }
    try out.print(allocator, "            for (uint bi = 0u; bi < {d}u; bi++) {{\n                uint e0 = (bi * THREADS + tid) * {d}u;\n", .{ ph.blocks, ph.gsz });
    if (!first and ph.cache_prev and !single) {
        try out.print(allocator,
            \\                float prevs[{d}];
            \\                {s}
            \\                for (uint pf = 0u; pf < {d}u; pf++) {{
            \\                    uint pred = ((pf << {d}u) | e0) >> {d}u;
            \\                    prevs[pf] = float({s});
            \\                }}
            \\
        , .{ ph.kk, unroll, ph.kk, ph.kr, ph.k, prev_cost_load });
    }
    try out.print(allocator,
        \\                for (uint dw = 0u; dw < {d}u; dw++) {{
        \\                    uint pk = 0u;
        \\                    for (uint dd = 0u; dd < {d}u; dd++) {{
        \\                    uint e = e0 + dw * {d}u + dd;
        \\                    float best = H_INF_F;
        \\                    uint best_fresh = 0u;
        \\                    {s}
        \\                    for (uint fresh = 0u; fresh < {d}u; fresh++) {{
        \\                        uint cw = (fresh << {d}u) + e;
        \\
    , .{ ph.gsz / ph.pack, ph.pack, ph.pack, unroll, ph.kk, ph.kr });
    if (first or !ph.cache_prev) {
        try out.print(allocator, "                        uint pred = cw >> {d}u;\n", .{ph.k});
    }
    if (first) {
        try out.appendSlice(allocator,
            \\                    float err;
            \\                    if (pinned && pred != pin) {
            \\                        err = H_INF_F;
            \\                    } else {
            \\
        );
        try appendDecode(out, allocator, code, plan.table, "cw", "dq_val");
        try out.appendSlice(allocator,
            \\                        float dh = dq_val - target;
            \\                        err = dh * dh;
            \\                        if (err > H_INF_F) err = H_INF_F;
            \\                    }
            \\
        );
    } else {
        try appendDecode(out, allocator, code, plan.table, "cw", "dq_val");
        const prev_val = if (single) "prevs[bi][fresh]" else if (ph.cache_prev) "prevs[fresh]" else prev_cost_load;
        if (ph.cache_prev and !single) {
            try out.print(allocator,
                \\                        float dh = dq_val - target;
                \\                        float err = fma(dh, dh, {s});
                \\
            , .{prev_val});
        } else {
            try out.print(allocator,
                \\                        float dh = dq_val - target;
                \\                        float err = fma(dh, dh, float({s}));
                \\
            , .{prev_val});
        }
    }
    const cast = if (ph.elem_bits == 8) "uchar" else if (ph.elem_bits == 16) "ushort" else "uint";
    try out.print(allocator,
        \\                        if (err < best) {{
        \\                            best = err;
        \\                            best_fresh = fresh;
        \\                        }}
        \\                    }}
        \\                    {s} = half(best);
        \\                    pk |= best_fresh << (dd * {d}u);
        \\                    }}
        \\                    uint widx = (bi * THREADS + tid) * {d}u + dw;
        \\                    
    , .{ cost_store, ph.bits, ph.gsz / ph.pack });
    try appendPtrElem(out, allocator, ph, pos);
    try out.print(allocator, "[widx] = {s}(pk);\n                }}\n            }}\n", .{cast});
}

/// Steps 1..255 of a pass for a `pairs` plan. Thread `tid` owns the 2-bit step's edges m = f1 << 12 | (4 tid + d)
/// and the 1-bit step's edges 8 tid .. 8 tid + 7; a 2-bit edge feeds exactly the two 1-bit edges 2 j and 2 j + 1 of
/// j = m & 4095, so no thread needs another's registers. Every cost is rounded through half as the row would round
/// it, candidates are compared in the same order and the choices are packed in each phase's own layout. The last
/// step is a 2-bit one: pass 0 reduces its argmin across the threadgroup into the dead row.
fn appendPairSteps(out: *std.ArrayList(u8), allocator: std.mem.Allocator, pin_pass: u32) !void {
    var last_buf: [48]u8 = undefined;
    const last = lastStep(&last_buf, pin_pass, "u");
    const two_bit =
        \\            float pv[2][4];
        \\            #pragma clang loop unroll(full)
        \\            for (uint f0 = 0u; f0 < 2u; f0++) {
        \\                #pragma clang loop unroll(full)
        \\                for (uint f1 = 0u; f1 < 4u; f1++) pv[f0][f1] = float(costs[(f0 << 12) | (f1 << 10) | tid]);
        \\            }
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\            float mid[4][4];
        \\            device uchar* row_a = edge_ptr + ulong(ri_a) * ROW_BYTES;
        \\            #pragma clang loop unroll(full)
        \\            for (uint f1 = 0u; f1 < 4u; f1++) {
        \\                half4 c0 = *((const device half4*)(dq_tab + (f1 << 12) + 4u * tid));
        \\                half4 c1 = *((const device half4*)(dq_tab + (1u << 14) + (f1 << 12) + 4u * tid));
        \\                uint pk = 0u;
        \\                #pragma clang loop unroll(full)
        \\                for (uint d = 0u; d < 4u; d++) {
        \\                    float best = H_INF_F;
        \\                    uint best_fresh = 0u;
        \\                    float dh0 = float(c0[d]) - ta;
        \\                    float err0 = fma(dh0, dh0, pv[0][f1]);
        \\                    if (err0 < best) { best = err0; best_fresh = 0u; }
        \\                    float dh1 = float(c1[d]) - ta;
        \\                    float err1 = fma(dh1, dh1, pv[1][f1]);
        \\                    if (err1 < best) { best = err1; best_fresh = 1u; }
        \\                    mid[f1][d] = float(half(best));
        \\                    pk |= best_fresh << d;
        \\                }
        \\                row_a[(f1 << 10) | tid] = uchar(pk);
        \\            }
        \\
    ;
    try out.print(allocator,
        \\        for (uint step = 1u; step < {s}; step += 2u) {{
        \\            uint ri_a = (step + roll) & 255u;
        \\            uint ri_b = (step + 1u + roll) & 255u;
        \\            float ta = in_tile[ri_a];
        \\            float tb = in_tile[ri_b];
        \\
    , .{last});
    try out.appendSlice(allocator, two_bit);
    try out.appendSlice(allocator,
        \\            device uchar* row_b = edge_ptr + ulong(ri_b) * ROW_BYTES;
        \\            half4 fin[4][2];
        \\            #pragma clang loop unroll(full)
        \\            for (uint f1 = 0u; f1 < 4u; f1++) {
        \\                fin[f1][0] = *((const device half4*)(dq_tab + (f1 << 13) + 8u * tid));
        \\                fin[f1][1] = *((const device half4*)(dq_tab + (f1 << 13) + 8u * tid + 4u));
        \\            }
        \\            #pragma clang loop unroll(full)
        \\            for (uint q = 0u; q < 4u; q++) {
        \\                uint pk = 0u;
        \\                #pragma clang loop unroll(full)
        \\                for (uint h = 0u; h < 2u; h++) {
        \\                    float best = H_INF_F;
        \\                    uint best_fresh = 0u;
        \\                    #pragma clang loop unroll(full)
        \\                    for (uint f1 = 0u; f1 < 4u; f1++) {
        \\                        float dh = float(fin[f1][(2u * q + h) >> 2][(2u * q + h) & 3u]) - tb;
        \\                        float err = fma(dh, dh, mid[f1][q]);
        \\                        if (err < best) { best = err; best_fresh = f1; }
        \\                    }
        \\                    costs[8u * tid + 2u * q + h] = half(best);
        \\                    pk |= best_fresh << (2u * h);
        \\                }
        \\                row_b[4u * tid + q] = uchar(pk);
        \\            }
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        }
        \\        {
        \\
    );
    try out.print(allocator,
        \\            uint ri_a = ({s} + roll) & 255u;
        \\            float ta = in_tile[ri_a];
        \\
    , .{last});
    try out.appendSlice(allocator, two_bit);
    try out.appendSlice(allocator,
        \\            if (pass == 0u) {
        \\                float best = H_INF_F;
        \\                uint best_e = 0xFFFFFFFFu;
        \\                #pragma clang loop unroll(full)
        \\                for (uint f1 = 0u; f1 < 4u; f1++) {
        \\                    #pragma clang loop unroll(full)
        \\                    for (uint d = 0u; d < 4u; d++) {
        \\                        if (mid[f1][d] < best) { best = mid[f1][d]; best_e = (f1 << 12) | (4u * tid + d); }
        \\                    }
        \\                }
        \\                for (ushort off = 16; off > 0; off >>= 1) {
        \\                    float v = simd_shuffle_down(best, off);
        \\                    uint e = simd_shuffle_down(best_e, off);
        \\                    if (v < best || (v == best && e < best_e)) { best = v; best_e = e; }
        \\                }
        \\                if (thread_index_in_simdgroup == 0u) {
        \\                    cost_words[2u * simdgroup_index_in_threadgroup] = as_type<uint>(best);
        \\                    cost_words[2u * simdgroup_index_in_threadgroup + 1u] = best_e;
        \\                }
        \\            }
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\        }
        \\
    );
}

fn buildKernelSource(allocator: std.mem.Allocator, plan: Plan, code: encode.Code, pin_pass: u32) ![:0]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var last_buf: [48]u8 = undefined;
    const pass_last = lastStep(&last_buf, pin_pass, "");
    var steps_buf: [48]u8 = undefined;
    const pass_steps = if (pin_pass == encode.full_pin_pass) "256u" else std.fmt.bufPrint(&steps_buf, "(pass == 0u ? {d}u : 256u)", .{2 * pin_pass}) catch unreachable;
    const alias_costs = plan.pairs or plan.single_costs or (!plan.global_costs and plan.edges_max >= 128);
    const cost_store = if (plan.single_costs)
        "costs[e]"
    else if (plan.global_costs)
        "costs[ulong(curr) * EDGES + e]"
    else if (alias_costs)
        "costs[curr * EDGES + e]"
    else
        "costs[curr][e]";
    const prev_cost_load = if (plan.single_costs)
        "costs[pred]"
    else if (plan.global_costs)
        "costs[ulong(prev_buf) * EDGES + pred]"
    else if (alias_costs)
        "costs[prev_buf * EDGES + pred]"
    else
        "costs[prev_buf][pred]";
    const barrier = if (plan.global_costs)
        "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);"
    else
        "threadgroup_barrier(mem_flags::mem_threadgroup);";

    try out.print(allocator,
        \\#define EDGES {d}u
        \\#define ROW_BYTES {d}u
        \\#define THREADS {d}u
        \\#define H_INF_F 65504.0f
        \\
        \\    uint tile = threadgroup_position_in_grid.x;
        \\    uint tid = thread_position_in_threadgroup.x;
        \\
    , .{ plan.edges_max, plan.row_bytes, plan.threads });
    if (plan.period > 1) {
        try out.print(allocator, "    const uchar K_TAB[{d}] = {{", .{plan.period});
        for (0..plan.period) |i| try out.print(allocator, "{s}{d}", .{ if (i == 0) "" else ", ", plan.phases[i].k });
        try out.print(allocator, "}};\n    const uchar KR_TAB[{d}] = {{", .{plan.period});
        for (0..plan.period) |i| try out.print(allocator, "{s}{d}", .{ if (i == 0) "" else ", ", plan.phases[i].kr });
        try out.appendSlice(allocator, "};\n");
    }
    try out.appendSlice(allocator,
        \\    const device float* in_tile = tiles + tile * 256u;
        \\    device float* out_tile = q_tiles + tile * 256u;
        \\    device ushort* out_idx = indices + tile * 256u;
        \\    device uchar* edge_ptr = (device uchar*)temp_edges + ulong(tile) * 256u * ROW_BYTES;
        \\
    );
    if (alias_costs) {
        const cost_words_len: u32 = if (plan.pairs) pair_row / 2 else if (plan.single_costs) plan.edges_max / 2 else plan.edges_max;
        try out.print(allocator,
            \\    threadgroup ulong cost_qwords[{d}u];
            \\    threadgroup uint* cost_words = (threadgroup uint*)cost_qwords;
            \\    threadgroup half* costs = (threadgroup half*)cost_qwords;
            \\    threadgroup uint* sh_red = cost_words;
            \\    threadgroup ushort* sh_encoded = (threadgroup ushort*)cost_qwords;
            \\    threadgroup uint& sh_pin = cost_words[0];
            \\
        , .{cost_words_len / 2});
    } else {
        if (plan.global_costs) {
            try out.appendSlice(allocator, "    device half* costs = temp_costs + ulong(tile) * 2u * EDGES;\n");
        } else {
            try out.appendSlice(allocator, "    threadgroup half costs[2][EDGES];\n");
        }
        try out.appendSlice(allocator,
            \\    threadgroup uint sh_scratch[128u];
            \\    threadgroup uint* sh_red = sh_scratch;
            \\    threadgroup ushort* sh_encoded = (threadgroup ushort*)sh_scratch;
            \\    threadgroup uint& sh_pin = sh_scratch[0];
            \\
        );
    }
    try out.appendSlice(allocator,
        \\    uint pin = 0u;
        \\    bool pinned = false;
        \\
        \\    for (uint pass = 0u; pass < 2u; pass++) {
        \\        uint curr = 0u;
        \\
    );
    try out.print(allocator,
        \\        uint roll = pass == 0u ? {d}u : 0u;
        \\        float target = in_tile[roll];
        \\
    , .{tile_len - pin_pass});
    try appendEdgeLoop(&out, allocator, plan.phases[0], code, plan, cost_store, prev_cost_load, true, "roll");
    if (plan.pairs) {
        try out.print(allocator, "        {s}\n", .{barrier});
        try appendPairSteps(&out, allocator, pin_pass);
    } else {
        try out.print(allocator,
            \\        {s}
            \\        for (uint step = 1u; step < {s}; step++) {{
            \\            uint ri = (step + roll) & 255u;
            \\            uint prev_buf = curr;
            \\            curr = 1u - curr;
            \\            float target = in_tile[ri];
            \\
        , .{ barrier, pass_steps });
        if (plan.period == 1) {
            try appendEdgeLoop(&out, allocator, plan.phases[0], code, plan, cost_store, prev_cost_load, false, "ri");
        } else {
            try out.print(allocator, "            uint ph = ri & {d}u;\n            ", .{plan.period - 1});
            for (0..plan.period) |i| {
                if (i > 0) try out.appendSlice(allocator, " else ");
                if (i + 1 < plan.period) try out.print(allocator, "if (ph == {d}u) ", .{i});
                try out.appendSlice(allocator, "{\n");
                try appendEdgeLoop(&out, allocator, plan.phases[i], code, plan, cost_store, prev_cost_load, false, "ri");
                try out.appendSlice(allocator, "            }");
            }
            try out.appendSlice(allocator, "\n");
        }
        try out.print(allocator,
            \\            {s}
            \\        }}
            \\
        , .{barrier});
    }
    const n_sg = plan.threads / 32;
    const simd_start = @min(@as(u32, 16), plan.threads / 2);
    if (!plan.pairs) {
        const final_edges = plan.phases[plan.period - 1].edges;
        try out.print(allocator,
            \\        float argmin_best = H_INF_F;
            \\        uint argmin_e = 0xFFFFFFFFu;
            \\        if (pass == 0u) {{
            \\            for (uint e = tid; e < {d}u; e += THREADS) {{
            \\                float v = float({s});
            \\                if (v < argmin_best) {{ argmin_best = v; argmin_e = e; }}
            \\            }}
            \\            for (ushort off = {d}; off > 0; off >>= 1) {{
            \\                float v = simd_shuffle_down(argmin_best, off);
            \\                uint e = simd_shuffle_down(argmin_e, off);
            \\                if (v < argmin_best || (v == argmin_best && e < argmin_e)) {{ argmin_best = v; argmin_e = e; }}
            \\            }}
            \\
        , .{ final_edges, cost_store, simd_start });
        if (n_sg > 1) {
            if (alias_costs) try out.appendSlice(allocator, "            threadgroup_barrier(mem_flags::mem_threadgroup);\n");
            try out.appendSlice(allocator,
                \\            if (thread_index_in_simdgroup == 0u) {
                \\                sh_red[2u * simdgroup_index_in_threadgroup] = as_type<uint>(argmin_best);
                \\                sh_red[2u * simdgroup_index_in_threadgroup + 1u] = argmin_e;
                \\            }
                \\            threadgroup_barrier(mem_flags::mem_threadgroup);
                \\
            );
        }
        try out.appendSlice(allocator, "        }\n");
    }
    try out.appendSlice(allocator,
        \\        if (tid == 0u) {
        \\            uint edge = pin;
        \\            if (pass == 0u) {
        \\
    );
    if (plan.pairs or n_sg > 1) {
        const groups: u32 = if (plan.pairs) 32 else n_sg;
        try out.print(allocator,
            \\                float best = H_INF_F;
            \\                uint best_e = 0xFFFFFFFFu;
            \\                for (uint g = 0u; g < {d}u; g++) {{
            \\                    float v = as_type<float>(sh_red[2u * g]);
            \\                    uint e = sh_red[2u * g + 1u];
            \\                    if (v < best || (v == best && e < best_e)) {{
            \\                        best = v;
            \\                        best_e = e;
            \\                    }}
            \\                }}
            \\                edge = best_e == 0xFFFFFFFFu ? 0u : best_e;
            \\
        , .{groups});
    } else {
        try out.appendSlice(allocator, "                edge = argmin_e == 0xFFFFFFFFu ? 0u : argmin_e;\n");
    }
    try out.print(allocator,
        \\            }}
        \\            for (int step_i = {s}; step_i >= 0; step_i--) {{
        \\                uint ri = (uint(step_i) + roll) & 255u;
        \\
    , .{pass_last});
    if (plan.period == 1) {
        try out.appendSlice(allocator, "                uint state = (");
        try appendPtrRead(&out, allocator, plan.phases[0], "ri", "edge");
        try out.print(allocator, " << {d}u) | edge;\n                edge = state >> {d}u;\n", .{ plan.phases[0].kr, plan.phases[0].k });
    } else {
        try out.print(allocator, "                uint bph = ri & {d}u;\n                uint bfresh;\n                ", .{plan.period - 1});
        for (0..plan.period) |i| {
            if (i > 0) try out.appendSlice(allocator, " else ");
            if (i + 1 < plan.period) try out.print(allocator, "if (bph == {d}u) ", .{i});
            try out.appendSlice(allocator, "{ bfresh = ");
            try appendPtrRead(&out, allocator, plan.phases[i], "ri", "edge");
            try out.appendSlice(allocator, "; }");
        }
        try out.appendSlice(allocator,
            \\
            \\                uint state = (bfresh << uint(KR_TAB[bph])) | edge;
            \\                edge = state >> uint(K_TAB[bph]);
            \\
        );
    }
    try out.appendSlice(allocator,
        \\                if (pass == 1u) {
        \\                    sh_encoded[ri] = ushort(state);
        \\                } else if (ri == 0u) {
        \\                    break;
        \\                }
        \\            }
        \\            if (pass == 0u) sh_pin = edge;
        \\        }
        \\        if (pass == 0u) {
        \\
    );
    try out.print(allocator,
        \\            {s}
        \\            pin = sh_pin;
        \\            pinned = true;
        \\            {s}
        \\        }} else {{
        \\            threadgroup_barrier(mem_flags::mem_threadgroup);
        \\            for (uint ti = tid; ti < 256u; ti += THREADS) {{
        \\                uint state = uint(sh_encoded[ti]);
        \\                out_idx[ti] = ushort(state);
        \\
    , .{ barrier, if (alias_costs) "threadgroup_barrier(mem_flags::mem_threadgroup);" else "" });
    try appendDecodeExpr(&out, allocator, code, "state", "dq_out");
    try out.appendSlice(allocator,
        \\                out_tile[ti] = dq_out;
        \\            }
        \\        }
        \\    }
        \\
    );
    return out.toOwnedSliceSentinel(allocator, 0);
}

var cache_mu: std.c.pthread_mutex_t = .{};
var dummy_buf_cached: ?metal.Buffer = null;

fn dummyBuf(ctx: *metal_ctx.Ctx) Error!metal.Buffer {
    _ = std.c.pthread_mutex_lock(&cache_mu);
    defer _ = std.c.pthread_mutex_unlock(&cache_mu);
    if (dummy_buf_cached) |b| return b;
    const b = try ctx.dev.alloc(16);
    dummy_buf_cached = b;
    return b;
}

fn getKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, dec: format.Decode, plan: Plan, pin_pass: u32) Error!metal.Pipeline {
    const code = encode.Code.of(dec, rate) orelse return error.CodebookUnsupported;
    var name_buf: [160]u8 = undefined;
    var code_buf: [48]u8 = undefined;
    const code_tag = switch (code) {
        .hash_mask => |hm| std.fmt.bufPrint(&code_buf, "{s}_{x}_{x}_{d}", .{ @tagName(dec.codebook), hm.mult, hm.mask, hm.scale }) catch unreachable,
    };
    var pin_buf: [16]u8 = undefined;
    const pin_tag = if (pin_pass == encode.full_pin_pass) "" else std.fmt.bufPrint(&pin_buf, "_pin{d}", .{pin_pass}) catch unreachable;
    const key = std.fmt.bufPrint(&name_buf, "trellis_search_n{d}_{s}_w{d}_t{d}{s}{s}", .{
        rate.n,
        code_tag,
        dec.window.bits(),
        plan.threads,
        if (plan.pairs) "_pairs" else if (plan.single_costs) "_single" else "",
        pin_tag,
    }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;

    const body = try buildKernelSource(allocator, plan, code, pin_pass);
    defer allocator.free(body);
    const full_src = try std.fmt.allocPrintSentinel(allocator,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void trellis_search(
        \\    const device float* tiles [[buffer(0)]],
        \\    const device half* dq_tab [[buffer(1)]],
        \\    device float* q_tiles [[buffer(2)]],
        \\    device ushort* indices [[buffer(3)]],
        \\    device uint* temp_edges [[buffer(4)]],
        \\    device half* temp_costs [[buffer(5)]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        \\    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]])
        \\{{
        \\    (void)dq_tab;
        \\    (void)temp_costs;
        \\    (void)thread_index_in_simdgroup;
        \\    (void)simdgroup_index_in_threadgroup;
        \\{s}
        \\}}
        \\
    , .{body}, 0);
    defer allocator.free(full_src);
    return ctx.getOrCompile(key, full_src, "trellis_search", true);
}

const TableCacheEntry = struct {
    key: struct { encode.Code, format.Window },
    buf: metal.Buffer,
};
var cached_tables: std.ArrayListUnmanaged(TableCacheEntry) = .empty;

/// Every codeword's decoded value as F16, from the same expression the search hashes, so a table read
/// scores exactly what the hash would.
fn decodeTable(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, code: encode.Code, window: format.Window) Error!metal.Buffer {
    const key: @FieldType(TableCacheEntry, "key") = .{ code, window };
    {
        _ = std.c.pthread_mutex_lock(&cache_mu);
        defer _ = std.c.pthread_mutex_unlock(&cache_mu);
        for (cached_tables.items) |entry| if (std.meta.eql(entry.key, key)) return entry.buf;
    }

    var src = std.ArrayList(u8).empty;
    defer src.deinit(allocator);
    try src.appendSlice(allocator,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void trellis_decode_table(
        \\    device half* table [[buffer(0)]],
        \\    uint3 thread_position_in_grid [[thread_position_in_grid]])
        \\{
        \\    uint cw = thread_position_in_grid.x;
        \\
    );
    try appendDecodeExpr(&src, allocator, code, "cw", "value");
    try src.appendSlice(allocator,
        \\    table[cw] = half(value);
        \\}
        \\
    );
    const full_src = try src.toOwnedSliceSentinel(allocator, 0);
    defer allocator.free(full_src);

    var name_buf: [128]u8 = undefined;
    const pipe_key = switch (code) {
        .hash_mask => |hm| std.fmt.bufPrint(&name_buf, "trellis_decode_table_{s}_{x}_{x}_{d}", .{ @tagName(code), hm.mult, hm.mask, hm.scale }) catch unreachable,
    };
    const pipe = try ctx.getOrCompile(pipe_key, full_src, "trellis_decode_table", true);

    const codewords: usize = @as(usize, 1) << @intCast(window.bits());
    const table_bytes = codewords * @sizeOf(u16);
    const table_buf = try ctx.allocTracked(table_bytes);
    errdefer ctx.releaseTracked(table_buf, table_bytes);
    const pass = ctx.begin();
    pass.pipeline(pipe);
    pass.buffer(table_buf, 0, 0);
    pass.dispatch(.{ .x = codewords }, .{ .x = 256 });
    try pass.commit().wait();

    _ = std.c.pthread_mutex_lock(&cache_mu);
    defer _ = std.c.pthread_mutex_unlock(&cache_mu);
    for (cached_tables.items) |entry| if (std.meta.eql(entry.key, key)) {
        ctx.releaseTracked(table_buf, table_bytes);
        return entry.buf;
    };
    try cached_tables.append(std.heap.c_allocator, .{ .key = key, .buf = table_buf });
    return table_buf;
}

/// Plan override for `enc.pair1` microbenches and plan-invariance tests; validated by `pair_kernel.isValidPlan` and
/// never changes output codewords.
pub var pair_plan_override: ?pair_kernel.Plan = null;
/// Test seam / fast beam width for PAIR1 (0 = exact exhaustive Viterbi; 16/32/64/128 = A* reduced-state beam).
pub var pair_beam_override: ?u32 = null;

/// Test seam for gate/up suh sharing across identical-Hessian jobs in `prepareBatch`.
pub var share_gate_up_suh_override: ?bool = null;

fn parseEnvU32(name: [*:0]const u8) ?u32 {
    const raw = std.c.getenv(name) orelse return null;
    return std.fmt.parseInt(u32, std.mem.span(raw), 10) catch null;
}

pub fn envEnabled(name: [*:0]const u8) bool {
    const raw = std.c.getenv(name) orelse return false;
    const s = std.mem.span(raw);
    return s.len > 0 and !std.mem.eql(u8, s, "0") and !std.ascii.eqlIgnoreCase(s, "false");
}

fn shareGateUpSuh() bool {
    if (share_gate_up_suh_override) |v| return v;
    if (build_options.test_seams) return false;
    return envEnabled("SUSHI_ENCODER_SHARE_GATE_UP_SUH");
}

pub fn activePairBeam(n: u32) u32 {
    if (pair_beam_override) |b| return b;
    if (n <= 40) {
        if (parseEnvU32("SUSHI_ENCODER_PAIR1_BEAM_COLD")) |cold| return cold;
    }
    return parseEnvU32("SUSHI_ENCODER_PAIR1_BEAM") orelse 0;
}

fn compilePairPipeline(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, key: []const u8, hdr: [:0]const u8, body: [:0]const u8) Error!metal.Pipeline {
    const full_src = try std.fmt.allocPrintSentinel(allocator,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\kernel void pair1_entry(
        \\    const device float* tiles [[buffer(0)]],
        \\    const device uint* dq_tab [[buffer(1)]],
        \\    device float* q_tiles [[buffer(2)]],
        \\    device ushort* indices [[buffer(3)]],
        \\    device uint* temp_edges [[buffer(4)]],
        \\    device uint* temp_costs [[buffer(5)]],
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        \\    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]])
        \\{{
        \\    (void)dq_tab;
        \\    (void)temp_costs;
        \\    (void)thread_index_in_simdgroup;
        \\    (void)simdgroup_index_in_threadgroup;
        \\{s}
        \\}}
        \\
    , .{ hdr, body }, 0);
    defer allocator.free(full_src);
    return ctx.getOrCompile(key, full_src, "pair1_entry", true);
}

fn getPairBeamKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, beam: u32) Error!metal.Pipeline {
    return getPairBeamKernelFor(allocator, ctx, n, beam, .{ .codebook = .pair1, .window = .w16 });
}

fn getPairBeamKernelFor(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, beam: u32, dec: format.Decode) Error!metal.Pipeline {
    const is_warp = pair_kernel.warpBeamEligibleFor(n, beam, dec);
    var name_buf: [64]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_{s}_n{d}_b{d}_w{d}_{d}", .{ @tagName(pair_search.i8_aware), if (is_warp) "wbeam" else "beam", n, beam, dec.window.bits(), dec.table orelse 255 }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = (if (is_warp) pair_kernel.warpBeamSourceDecode(allocator, n, beam, dec) else pair_kernel.beamSource(allocator, n, beam)) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.headerDecode(allocator, n, dec);
    defer allocator.free(hdr);
    return compilePairPipeline(allocator, ctx, key, hdr, src);
}

pub var pair_fp16_override: ?bool = null;
/// PAIR1 WAVA warmup override. Null follows the selected table policy, 0 forces
/// two passes and 8..64 selects an explicit warmup in pair steps.
pub var pair_wava_override: ?u32 = null;
/// Override for PAIR1 zero-traceback `scale128` fast scale probe in `globalScaleBatch` (`null` = auto).
pub var pair_scale_fast_override: ?bool = null;
/// Override for PAIR1 Sphere-Pruned Viterbi + FP-WAVA (W16 Polar 24x24 at `n = 48..64`,
/// W18 circular 2D-grid at `n = 48..80`; `null` = auto).
pub var pair_sphere_override: ?bool = null;

pub fn pairUseSphere(n: u32) bool {
    if (!pair_kernel.sphereEligible(n)) return false;
    if (pair_sphere_override) |v| return v;
    if (std.c.getenv("SUSHI_ENCODER_PAIR1_SPHERE") != null) return envEnabled("SUSHI_ENCODER_PAIR1_SPHERE");
    return true;
}

pub fn pairUseW18Sphere(rate: format.Rate, dec: format.Decode) bool {
    if (!pair_kernel.w18SphereEligible(rate.n, dec)) return false;
    if (pair_sphere_override) |v| return v;
    if (std.c.getenv("SUSHI_ENCODER_PAIR1_SPHERE") != null) return envEnabled("SUSHI_ENCODER_PAIR1_SPHERE");
    return true;
}

pub fn defaultOn(raw: ?[*:0]const u8) bool {
    const value = raw orelse return true;
    return @import("tensor_host").io_util.diagEnvValueOn(value) and !std.ascii.eqlIgnoreCase(std.mem.span(value), "false");
}

fn pairUseIndirectFb() bool {
    return defaultOn(std.c.getenv("SUSHI_ENCODER_PAIR1_INDIRECT_FB"));
}

const prep_fb_source =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\kernel void pair1_prep_fb_indirect(
    \\    const device uint* fail_meta [[buffer(0)]],
    \\    device uint* indirect_args [[buffer(1)]],
    \\    constant uint& max_tgs [[buffer(2)]],
    \\    constant uint& max_rows [[buffer(3)]]) {
    \\    const uint nfail = min(min(fail_meta[0], max_rows), max_tgs);
    \\    indirect_args[0] = nfail;
    \\    indirect_args[1] = 1u;
    \\    indirect_args[2] = 1u;
    \\}
;

// The counter and tile IDs are u32. The largest per-row allocation is 256 floats.
fn paddedPairRows(tiles: usize, group: usize) Error!usize {
    const limit = @min(std.math.maxInt(u32), std.math.maxInt(usize) / (tile_len * @sizeOf(f32)));
    if (group == 0 or tiles > limit / group * group) return error.GeometryUnsupported;
    return (tiles + group - 1) / group * group;
}

fn inlineCapacity(rows: usize, scratch: usize, tile_bytes: usize) usize {
    return @min(rows, @max(64, scratch / tile_bytes));
}

fn fallbackTail(failed: usize, rows: usize, inline_cap: usize) struct { start: usize, end: usize } {
    const end = @min(failed, rows);
    return .{ .start = @min(end, inline_cap), .end = end };
}

fn pairUseFp16() bool {
    if (pair_fp16_override) |v| return v;
    return (parseEnvU32("SUSHI_ENCODER_PAIR1_FP16") orelse 0) != 0;
}

/// FP-WAVA default warmup: 32 pair steps (8-step aligned, beats 2-pass pin32 across all W16 and W18 rates).
pub fn defaultPairWavaWarm(n: u32, window: format.Window) u32 {
    _ = n;
    _ = window;
    return 32;
}

pub fn activePairWavaWindow(n: u32, window: format.Window, pin_pass: u32) u32 {
    return pairWavaWarm(n, window, pin_pass, true);
}

// A new table must keep producing the same packs unless the caller opts in.
// Only the W18 kernels support the wider table rows in WAVA and pinned recovery.
fn pairWavaFor(rate: format.Rate, dec: format.Decode, pin_pass: u32) u32 {
    const dense = dec.needsDensePair(rate);
    if (dense and dec.window.effectiveForRate(rate) != .w18) return 0;
    return pairWavaWarm(rate.n, dec.window, pin_pass, !dense);
}

fn pairWavaWarm(n: u32, window: format.Window, pin_pass: u32, auto: bool) u32 {
    if (pair_wava_override) |v| return if (v >= 8 and v <= 64) v else 0;
    if (pin_pass != encode.default_pin_pass) return 0;
    const value = if (std.c.getenv("SUSHI_ENCODER_PAIR1_WAVA")) |raw| std.mem.span(raw) else null;
    return pairWavaSetting(n, window, auto, value);
}

fn pairWavaSetting(n: u32, window: format.Window, auto: bool, value: ?[]const u8) u32 {
    if (value) |s| {
        if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")) return 0;
        if (std.fmt.parseInt(u32, s, 10)) |w| {
            if (w >= 8 and w <= 64) return w;
            if (w == 1) return defaultPairWavaWarm(n, window);
        } else |_| {}
    }
    return if (auto) defaultPairWavaWarm(n, window) else 0;
}

pub fn activePairWava(n: u32, pin_pass: u32) u32 {
    return activePairWavaWindow(n, .w16, pin_pass);
}

pub fn pairUseFastScale(pin_pass: u32) bool {
    if (pair_scale_fast_override) |v| return v;
    if (pin_pass != encode.default_pin_pass) return false;
    if (std.c.getenv("SUSHI_ENCODER_PAIR1_SCALE_FAST") != null) return envEnabled("SUSHI_ENCODER_PAIR1_SCALE_FAST");
    return true;
}

/// Override for SPEC1 Split-Fallback Fixed-Point WAVA warmup steps (`null` = auto rate-adaptive W
/// when pin_pass == default_pin_pass; `0` = exact 2-pass TB; multiple of 8 in `8..128` = forced W).
pub var spec1_wava_override: ?u32 = null;
/// Override for SPEC1 zero-traceback `scale256` fast scale probe in `globalScaleBatch` (`null` = auto).
pub var spec1_scale_fast_override: ?bool = null;
/// Override for SPEC1 Lever 2 1D Sorted Pull (`sg_pull_soa`) at `K = 5..8` (`null` = auto).
pub var spec1_pull_override: ?bool = null;

pub fn spec1UsePull(rate: format.Rate, dec: format.Decode) bool {
    if (!spec1_kernel.pullEligible(rate, dec)) return false;
    if (spec1_pull_override) |v| return v;
    if (std.c.getenv("SUSHI_ENCODER_SPEC1_PULL") != null) return envEnabled("SUSHI_ENCODER_SPEC1_PULL");
    // At K = 5 (kk = 32), exact dense Lever 1 FP-WAVA (ALU hash) beats 1D Sorted Pull memory loads;
    // at K >= 6 (kk >= 64..256), 1D Sorted Pull delivers 2.5x-12x GPU speedup.
    return rate.n >= 96;
}

pub fn activeSpec1Wava(rate: format.Rate, dec: format.Decode, pin_pass: u32) u32 {
    if (!spec1_kernel.wavaEligible(rate, dec)) return 0;
    if (spec1_wava_override) |v| return if (v >= 8 and v <= 128 and v % 8 == 0) v else 0;
    if (pin_pass != encode.default_pin_pass) return 0;
    if (std.c.getenv("SUSHI_ENCODER_SPEC1_WAVA")) |raw| {
        const s = std.mem.span(raw);
        if (s.len == 0 or std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")) return 0;
        if (std.fmt.parseInt(u32, s, 10)) |w| {
            if (w >= 8 and w <= 128 and w % 8 == 0) return w;
        } else |_| {}
    }
    return spec1_kernel.defaultWarmup(rate);
}

pub fn spec1UseFastScale(rate: format.Rate, dec: format.Decode, pin_pass: u32) bool {
    if (!spec1_kernel.wavaEligible(rate, dec)) return false;
    if (spec1_scale_fast_override) |v| return v;
    if (pin_pass != encode.default_pin_pass) return false;
    if (std.c.getenv("SUSHI_ENCODER_SPEC1_SCALE_FAST") != null) return envEnabled("SUSHI_ENCODER_SPEC1_SCALE_FAST");
    return true;
}

fn compileSpec1Pipeline(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, key: []const u8, hdr: [:0]const u8, body: [:0]const u8) Error!metal.Pipeline {
    const full_src = try std.fmt.allocPrintSentinel(allocator,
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
        \\    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
        \\    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
        \\    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
        \\    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]])
        \\{{
        \\    (void)dq_tab;
        \\    (void)temp_costs;
        \\    (void)thread_index_in_simdgroup;
        \\    (void)simdgroup_index_in_threadgroup;
        \\{s}
        \\}}
        \\
    , .{ hdr, body }, 0);
    defer allocator.free(full_src);
    return ctx.getOrCompile(key, full_src, "spec1_entry", true);
}

fn compileSpec1Pipeline7(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, key: []const u8, hdr: [:0]const u8, body: [:0]const u8) Error!metal.Pipeline {
    const full_src = try std.fmt.allocPrintSentinel(allocator,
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
    defer allocator.free(full_src);
    return ctx.getOrCompile(key, full_src, "spec1_entry", true);
}

fn getSpec1WavaKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, window: format.Window, hm: format.HashMask, plan: spec1_kernel.Plan, warm_steps: u32) Error!metal.Pipeline {
    var name_buf: [144]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "spec1_fpwava_n{d}_w{d}_{x}_{x}_{d}_g{d}_t{d}_m{d}_W{d}", .{
        rate.n, window.bits(), hm.mult, hm.mask, hm.scale, plan.tiles, plan.threads, @backingInt(plan.cost_mode), warm_steps,
    }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = spec1_kernel.fpWavaSource(allocator, rate, window, hm, plan, warm_steps) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try spec1_kernel.header(allocator, rate, window, plan);
    defer allocator.free(hdr);
    return compileSpec1Pipeline7(allocator, ctx, key, hdr, src);
}

fn getSpec1FallbackKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, window: format.Window, hm: format.HashMask, plan: spec1_kernel.Plan) Error!metal.Pipeline {
    const fb = spec1_kernel.fallbackPlan(plan);
    var name_buf: [144]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "spec1_fb256_n{d}_w{d}_{x}_{x}_{d}_t{d}_m{d}", .{
        rate.n, window.bits(), hm.mult, hm.mask, hm.scale, fb.threads, @backingInt(fb.cost_mode),
    }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = spec1_kernel.fallbackPinnedSource(allocator, rate, window, hm, plan) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try spec1_kernel.header(allocator, rate, window, fb);
    defer allocator.free(hdr);
    return compileSpec1Pipeline7(allocator, ctx, key, hdr, src);
}

fn getSpec1ScaleKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, window: format.Window, hm: format.HashMask, plan: spec1_kernel.Plan) Error!metal.Pipeline {
    var name_buf: [144]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "spec1_scale256_n{d}_w{d}_{x}_{x}_{d}_g{d}_t{d}_m{d}", .{
        rate.n, window.bits(), hm.mult, hm.mask, hm.scale, plan.tiles, plan.threads, @backingInt(plan.cost_mode),
    }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = spec1_kernel.scaleScoreSource(allocator, rate, window, hm, plan) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try spec1_kernel.header(allocator, rate, window, plan);
    defer allocator.free(hdr);
    return compileSpec1Pipeline(allocator, ctx, key, hdr, src);
}

fn getSpec1PullWavaKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, window: format.Window, hm: format.HashMask, warm_steps: u32) Error!metal.Pipeline {
    var name_buf: [144]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "spec1_pull_wava_n{d}_w{d}_{x}_{x}_{d}_W{d}", .{
        rate.n, window.bits(), hm.mult, hm.mask, hm.scale, warm_steps,
    }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = spec1_kernel.pullWavaSource(allocator, rate, window, hm, warm_steps) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try spec1_kernel.pullHeader(allocator, rate);
    defer allocator.free(hdr);
    return compileSpec1Pipeline7(allocator, ctx, key, hdr, src);
}

fn getSpec1PullScaleKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, window: format.Window) Error!metal.Pipeline {
    var name_buf: [80]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "spec1_pull_scale256_n{d}_w{d}", .{ rate.n, window.bits() }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = spec1_kernel.pullScaleSource(allocator, rate, window) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try spec1_kernel.pullHeader(allocator, rate);
    defer allocator.free(hdr);
    return compileSpec1Pipeline(allocator, ctx, key, hdr, src);
}

const Spec1PullKey = struct {
    hm: format.HashMask,
    window: format.Window,
    k_min: u5,
    has_k_max: bool,
};
const Spec1PullBufs = struct {
    sorted: metal.Buffer,
    bin_meta: metal.Buffer,
};
const Spec1PullEntry = struct {
    key: Spec1PullKey,
    bufs: Spec1PullBufs,
};
var spec1_pull_tables: std.ArrayListUnmanaged(Spec1PullEntry) = .empty;

/// Process-lifetime non-evicting GPU cache of 1D Sorted Pull SOA + 128-bin quantile LUT buffers.
/// Protected by `cache_mu`; duplicate allocations from concurrent init races are released via `ctx.releaseTracked`
/// (Metal 4 stall-quarantine safe).
fn getSpec1PullTables(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, window: format.Window, hm: format.HashMask) Error!Spec1PullBufs {
    const ks = spec1_kernel.ksteps(rate);
    const k_min: u5 = @intCast(std.mem.min(u8, &ks));
    const has_k_max = std.mem.max(u8, &ks) > k_min;
    const key = Spec1PullKey{ .hm = hm, .window = window, .k_min = k_min, .has_k_max = has_k_max };
    {
        _ = std.c.pthread_mutex_lock(&cache_mu);
        defer _ = std.c.pthread_mutex_unlock(&cache_mu);
        for (spec1_pull_tables.items) |entry| if (std.meta.eql(entry.key, key)) return entry.bufs;
    }

    var tabs = try spec1_kernel.buildPullTables(allocator, hm, window, k_min, has_k_max);
    defer tabs.deinit(allocator);
    const sorted_bytes = tabs.sorted.len * @sizeOf(u32);
    const sorted_buf = try ctx.allocTracked(sorted_bytes);
    errdefer ctx.releaseTracked(sorted_buf, sorted_bytes);
    @memcpy(sorted_buf.bytes()[0..sorted_bytes], std.mem.sliceAsBytes(tabs.sorted));

    const meta_bytes = tabs.bin_meta.len;
    const meta_buf = try ctx.allocTracked(meta_bytes);
    errdefer ctx.releaseTracked(meta_buf, meta_bytes);
    @memcpy(meta_buf.bytes()[0..meta_bytes], tabs.bin_meta);

    const built = Spec1PullBufs{ .sorted = sorted_buf, .bin_meta = meta_buf };
    _ = std.c.pthread_mutex_lock(&cache_mu);
    defer _ = std.c.pthread_mutex_unlock(&cache_mu);
    for (spec1_pull_tables.items) |entry| if (std.meta.eql(entry.key, key)) {
        ctx.releaseTracked(meta_buf, meta_bytes);
        ctx.releaseTracked(sorted_buf, sorted_bytes);
        return entry.bufs;
    };
    try spec1_pull_tables.append(std.heap.c_allocator, .{ .key = key, .bufs = built });
    return built;
}

fn getPairKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, dec: format.Decode, plan_in: pair_kernel.Plan, pin: u32) Error!metal.Pipeline {
    var plan = plan_in;
    plan.window = plan_in.window.effectiveForRate(.{ .n = n });
    const fp16 = !dec.needsDensePair(.{ .n = n }) and plan.window == .w16 and pairUseFp16();
    var name_buf: [80]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_search_w{d}_n{d}_g{d}_t{d}_r{d}_pin{d}{s}{s}", .{ @tagName(pair_search.i8_aware), plan.window.bits(), n, plan.tiles, plan.threads, plan.table_rows, pin, if (fp16) "_h16" else "", if (dec.isPair1W18V3()) "_w18v3" else if (dec.isPair1V2()) "_v2" else "" }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = pair_kernel.sourceDecode(allocator, n, plan, pin, fp16, dec) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.headerDecode(allocator, n, dec);
    defer allocator.free(hdr);
    return compilePairPipeline(allocator, ctx, key, hdr, src);
}

fn compilePairWavaPipeline(comptime tile_base: bool, allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, key: []const u8, hdr: [:0]const u8, body: [:0]const u8) Error!metal.Pipeline {
    const full_src = try std.fmt.allocPrintSentinel(allocator,
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\{s}
        \\kernel void pair1_entry(
        \\    const device float* tiles [[buffer(0)]],
        \\    const device uint* dq_tab [[buffer(1)]],
        \\    device float* q_tiles [[buffer(2)]],
        \\    device ushort* indices [[buffer(3)]],
        \\    device uint* temp_edges [[buffer(4)]],
        \\    device uint* temp_costs [[buffer(5)]],
        \\    device atomic_uint* fail_meta [[buffer(6)]],
        \\    {s}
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
    , .{ hdr, if (tile_base) "constant uint& tile_base [[buffer(7)]]," else "", body }, 0);
    defer allocator.free(full_src);
    return ctx.getOrCompile(key, full_src, "pair1_entry", true);
}

fn getPairWavaBp4N24Kernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, warm_steps: u32) Error!metal.Pipeline {
    var name_buf: [80]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_fpwava_bp4_n24_w{d}_h16", .{ @tagName(pair_search.i8_aware), warm_steps }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = pair_kernel.fpWavaBp4N24Source(allocator, warm_steps) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.header(allocator, 24);
    defer allocator.free(hdr);
    return compilePairWavaPipeline(true, allocator, ctx, key, hdr, src);
}

fn getPairWavaKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, plan_in: pair_kernel.Plan, warm_steps: u32) Error!metal.Pipeline {
    return getPairWavaKernelFor(allocator, ctx, n, plan_in, warm_steps, .{ .codebook = .pair1, .window = plan_in.window });
}

fn getPairWavaKernelFor(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, plan_in: pair_kernel.Plan, warm_steps: u32, dec: format.Decode) Error!metal.Pipeline {
    var plan = plan_in;
    plan.window = plan_in.window.effectiveForRate(.{ .n = n });
    const fp16 = plan.window == .w16 and pairUseFp16();
    var name_buf: [80]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_fpwava_w{d}_n{d}_g{d}_t{d}_r{d}_w{d}{s}_{d}", .{ @tagName(pair_search.i8_aware), plan.window.bits(), n, plan.tiles, plan.threads, plan.table_rows, warm_steps, if (fp16) "_h16" else "", dec.table orelse 255 }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = pair_kernel.fpWavaSourceDecode(allocator, n, plan, warm_steps, fp16, dec) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.headerDecode(allocator, n, dec);
    defer allocator.free(hdr);
    return compilePairWavaPipeline(true, allocator, ctx, key, hdr, src);
}

fn getPairFallbackKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, plan_in: pair_kernel.Plan) Error!metal.Pipeline {
    return getPairFallbackKernelFor(allocator, ctx, n, plan_in, .{ .codebook = .pair1, .window = plan_in.window });
}

fn getPairFallbackKernelFor(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, plan_in: pair_kernel.Plan, dec: format.Decode) Error!metal.Pipeline {
    var plan = plan_in;
    plan.window = plan_in.window.effectiveForRate(.{ .n = n });
    const fp16 = plan.window == .w16 and pairUseFp16();
    var name_buf: [80]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_fb128_w{d}_n{d}_t{d}_r{d}{s}_{d}", .{ @tagName(pair_search.i8_aware), plan.window.bits(), n, plan.threads, plan.table_rows, if (fp16) "_h16" else "", dec.table orelse 255 }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = pair_kernel.fallbackPinnedSourceDecode(allocator, n, plan, fp16, dec) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.headerDecode(allocator, n, dec);
    defer allocator.free(hdr);
    return compilePairWavaPipeline(true, allocator, ctx, key, hdr, src);
}

fn getPairScaleKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, plan: pair_kernel.Plan, nsteps: u32) Error!metal.Pipeline {
    var name_buf: [80]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_scale{d}_n{d}_g{d}_t{d}_r{d}", .{ @tagName(pair_search.i8_aware), nsteps, n, plan.tiles, plan.threads, plan.table_rows }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = pair_kernel.scaleScoreSource(allocator, n, plan, nsteps) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.header(allocator, n);
    defer allocator.free(hdr);
    return compilePairPipeline(allocator, ctx, key, hdr, src);
}

fn getPairSphereWavaKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, warm_steps: u32) Error!metal.Pipeline {
    var name_buf: [80]u8 = undefined;
    const kind = if (pair_kernel.sphereUsesScatter(n)) "scat" else "pull";
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_sphere_{s}_wava_n{d}_w{d}", .{ @tagName(pair_search.i8_aware), kind, n, warm_steps }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = (if (pair_kernel.sphereUsesScatter(n))
        pair_kernel.sphereScatterWavaSource(allocator, n, warm_steps)
    else
        pair_kernel.spherePullWavaSource(allocator, n, warm_steps)) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.sphereHeader(allocator, n);
    defer allocator.free(hdr);
    return compilePairWavaPipeline(false, allocator, ctx, key, hdr, src);
}

fn getPairSphereScaleKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32) Error!metal.Pipeline {
    var name_buf: [80]u8 = undefined;
    const kind = if (pair_kernel.sphereUsesScatter(n)) "scat" else "pull";
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_sphere_{s}_scale128_n{d}", .{ @tagName(pair_search.i8_aware), kind, n }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = (if (pair_kernel.sphereUsesScatter(n))
        pair_kernel.sphereScatterScaleSource(allocator, n)
    else
        pair_kernel.spherePullScaleSource(allocator, n)) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.sphereHeader(allocator, n);
    defer allocator.free(hdr);
    return compilePairPipeline(allocator, ctx, key, hdr, src);
}

const SphereTables = struct {
    radial_bounds: metal.Buffer,
    lookup: metal.Buffer,
    radial_cap: usize,
    lookup_cap: usize,
};

var sphere_tables: [3 * pair_kernel.sphere_num_rates]?SphereTables = @splat(null);

/// Process-lifetime non-evicting GPU cache of Polar 24x24 lookup tables for `n = 48..64`.
/// Protected by `cache_mu`; duplicate allocations from concurrent init races are released through
/// `ctx.releaseTracked` (Metal 4 stall-quarantine safe).
fn getSphereTables(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate) Error!SphereTables {
    if (!pair_kernel.sphereEligible(rate.n)) return error.RateUnsupported;
    const idx: usize = @as(usize, @backingInt(pair_search.i8_aware)) * pair_kernel.sphere_num_rates + (rate.n - pair_kernel.sphere_min_n) / 2;
    {
        _ = std.c.pthread_mutex_lock(&cache_mu);
        defer _ = std.c.pthread_mutex_unlock(&cache_mu);
        if (sphere_tables[idx]) |t| return t;
    }

    var grid = try pair_kernel.PolarGrid.init(allocator, rate, pair_search.i8_aware);
    defer grid.deinit(allocator);

    const radial_bytes = grid.radial_bounds.len * @sizeOf(f32);
    const radial_buf = try ctx.allocTracked(radial_bytes);
    errdefer ctx.releaseTracked(radial_buf, radial_bytes);
    @memcpy(radial_buf.bytes()[0..radial_bytes], std.mem.sliceAsBytes(&grid.radial_bounds));

    var lookup_buf: metal.Buffer = undefined;
    var lookup_bytes: usize = 0;
    if (pair_kernel.sphereUsesScatter(rate.n)) {
        const topk = try pair_kernel.buildSphereScatterTable(allocator, &grid, pair_kernel.sphere_scatter_k);
        defer allocator.free(topk);
        lookup_bytes = topk.len * @sizeOf(u16);
        lookup_buf = try ctx.allocTracked(lookup_bytes);
        @memcpy(lookup_buf.bytes()[0..lookup_bytes], std.mem.sliceAsBytes(topk));
    } else {
        const pull = try pair_kernel.buildSpherePullTables(allocator, &grid, rate.n);
        defer allocator.free(pull);
        lookup_bytes = pull.len;
        lookup_buf = try ctx.allocTracked(lookup_bytes);
        @memcpy(lookup_buf.bytes()[0..lookup_bytes], pull);
    }
    errdefer ctx.releaseTracked(lookup_buf, lookup_bytes);

    const built = SphereTables{
        .radial_bounds = radial_buf,
        .lookup = lookup_buf,
        .radial_cap = radial_bytes,
        .lookup_cap = lookup_bytes,
    };
    _ = std.c.pthread_mutex_lock(&cache_mu);
    defer _ = std.c.pthread_mutex_unlock(&cache_mu);
    if (sphere_tables[idx]) |existing| {
        ctx.releaseTracked(lookup_buf, lookup_bytes);
        ctx.releaseTracked(radial_buf, radial_bytes);
        return existing;
    }
    sphere_tables[idx] = built;
    return built;
}

fn getPairW18SphereWavaKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, warm_steps: u32, dec: format.Decode) Error!metal.Pipeline {
    var name_buf: [96]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_w18sphere_wava_n{d}_w{d}_{d}", .{ @tagName(pair_search.i8_aware), n, warm_steps, dec.table orelse 255 }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = pair_kernel.w18SphereWavaSource(allocator, n, warm_steps, dec) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.w18SphereHeader(allocator, n, dec);
    defer allocator.free(hdr);
    return compilePairWavaPipeline(false, allocator, ctx, key, hdr, src);
}

fn getPairW18SphereScaleKernel(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, n: u32, dec: format.Decode) Error!metal.Pipeline {
    var name_buf: [96]u8 = undefined;
    const key = std.fmt.bufPrint(&name_buf, "pair1_{s}_w18sphere_scale128_n{d}_{d}", .{ @tagName(pair_search.i8_aware), n, dec.table orelse 255 }) catch unreachable;
    if (ctx.getCached(key)) |p| return p;
    const src = pair_kernel.w18SphereScaleSource(allocator, n, dec) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else error.RateUnsupported;
    defer allocator.free(src);
    const hdr = try pair_kernel.w18SphereHeader(allocator, n, dec);
    defer allocator.free(hdr);
    return compilePairPipeline(allocator, ctx, key, hdr, src);
}

const W18SphereTables = struct {
    grid_buf: metal.Buffer,
    grid_cap: usize,
};

fn w18TableSlot(dec: format.Decode) usize {
    return if (dec.isPair1W18V3()) 2 else if (dec.isPair1V2()) 1 else 0;
}

// Separate cache slots for all 3 distinct W18 tables: pair1-w16-v1 (0), pair1-v2 (1), pair1-w18-v3 (2).
var w18_sphere_tables: [3][3][pair_kernel.w18_sphere_num_rates]?W18SphereTables = @splat(@splat(@splat(null)));

/// Process-lifetime non-evicting GPU cache of W18 circular 2D-grid lookup buffers (`n = 48..80`).
fn getW18SphereTables(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, dec: format.Decode) Error!W18SphereTables {
    if (!pair_kernel.w18SphereEligible(rate.n, dec)) return error.RateUnsupported;
    const tab_slot: usize = w18TableSlot(dec);
    const mode_slot: usize = @backingInt(pair_search.i8_aware);
    const rate_slot: usize = (rate.n - pair_kernel.w18_sphere_min_n) / 2;
    {
        _ = std.c.pthread_mutex_lock(&cache_mu);
        defer _ = std.c.pthread_mutex_unlock(&cache_mu);
        if (w18_sphere_tables[tab_slot][mode_slot][rate_slot]) |t| return t;
    }

    const bytes = try pair_kernel.buildW18SphereGrid(allocator, rate, dec, pair_search.i8_aware);
    defer allocator.free(bytes);

    const grid_buf = try ctx.allocTracked(bytes.len);
    errdefer ctx.releaseTracked(grid_buf, bytes.len);
    @memcpy(grid_buf.bytes()[0..bytes.len], bytes);

    const built = W18SphereTables{ .grid_buf = grid_buf, .grid_cap = bytes.len };
    _ = std.c.pthread_mutex_lock(&cache_mu);
    defer _ = std.c.pthread_mutex_unlock(&cache_mu);
    if (w18_sphere_tables[tab_slot][mode_slot][rate_slot]) |existing| {
        ctx.releaseTracked(grid_buf, bytes.len);
        return existing;
    }
    w18_sphere_tables[tab_slot][mode_slot][rate_slot] = built;
    return built;
}

var pair_tables: [3][21]?metal.Buffer = @splat(@splat(null));
// W18 v1, v2, and v3 differ across n = 48..64. Keep table identity, scoring mode, and rate in the cache key.
var wide_tables: [3][3][25]?metal.Buffer = @splat(@splat(@splat(null)));

fn pairTable(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate) Error!metal.Buffer {
    return cachedPairTable(allocator, ctx, rate, .{ .codebook = .pair1, .window = .w16 });
}

fn cachedPairTable(allocator: std.mem.Allocator, ctx: *metal_ctx.Ctx, rate: format.Rate, dec: format.Decode) Error!metal.Buffer {
    const mode = pair_search.i8_aware;
    const slot = if (dec.window == .w18)
        &wide_tables[w18TableSlot(dec)][@backingInt(mode)][(rate.n - 32) / 2]
    else
        &pair_tables[@backingInt(mode)][(rate.n - 24) / 2];
    {
        _ = std.c.pthread_mutex_lock(&cache_mu);
        defer _ = std.c.pthread_mutex_unlock(&cache_mu);
        if (slot.*) |t| return t;
    }
    const words = try pair_kernel.decodeTableWordsFor(allocator, rate, dec, mode);
    defer allocator.free(words);
    const bytes = std.mem.sliceAsBytes(words);
    const buf = try ctx.allocTracked(bytes.len);
    @memcpy(buf.bytes()[0..bytes.len], bytes);
    _ = std.c.pthread_mutex_lock(&cache_mu);
    defer _ = std.c.pthread_mutex_unlock(&cache_mu);
    if (slot.*) |existing| {
        ctx.releaseTracked(buf, bytes.len);
        return existing;
    }
    slot.* = buf;
    return buf;
}

fn useBp4(n: u32, plan: pair_kernel.Plan) bool {
    return n == 24 and plan.window.effectiveForRate(.{ .n = n }) == .w16 and pairUseFp16() and
        plan.tiles == 1 and plan.threads == 1024 and plan.table_rows >= 8;
}

// Keep quantization outside the default dense DP loop (including scale and fallback),
// while honoring explicit `pair_plan_override` plans verbatim.
fn pairPlan(n: u32) pair_kernel.Plan {
    if (pair_plan_override) |p| return p;
    var plan = pair_kernel.planFor(n);
    if (plan.table_rows == 0 and (pair_search.i8_aware != .off or (n == 24 and pairUseFp16()))) plan.table_rows = 256;
    return plan;
}

// Keep the one-tile kernel when sharing lookups would leave too few groups to fill the GPU.
const min_wide_groups = 48;

fn widePairPlan(n: u32, dense: bool, count: usize, cap: u32) pair_kernel.Plan {
    const plan = pair_kernel.denseWidePlan(n);
    if (dense and count >= min_wide_groups * plan.tiles and cap >= 32 * plan.tiles) return plan;
    return .{ .window = .w18, .threads = if (n < 40) 1024 else if (n > 72) 256 else 512, .tiles = 1, .table_rows = 0 };
}

fn pairTileGroup(rate: format.Rate, dec: format.Decode) usize {
    if (dec.codebook == .spec1 and spec1_kernel.wavaEligible(rate, dec)) {
        if (spec1UsePull(rate, dec)) return @as(usize, spec1_kernel.pullTilesPerTg(rate, dec.window));
        const plan = spec1_kernel.planFor(rate, dec.window, device_threads);
        return @max(@as(usize, 1), @as(usize, plan.tiles));
    }
    if (dec.codebook != .pair1) return 1;
    const beam = activePairBeam(rate.n);
    if (pair_kernel.warpBeamEligibleFor(rate.n, beam, dec)) return pair_kernel.warpBeamTiles(beam);
    if (dec.window.effectiveForRate(rate) == .w18) return if (dec.needsDensePair(rate)) pair_kernel.denseWidePlan(rate.n).tiles else 1;
    if (dec.needsDensePair(rate)) return 1;
    const plan = pairPlan(rate.n);
    return @max(@as(usize, 1), @as(usize, plan.tiles));
}

/// Persistent unified-memory ping-pong ring slot shared directly between CPU Accelerate LDLQ
/// (`Lane.prepareBlas` / `LdlqUnpack`) and GPU trellis/PAIR1 search kernels (zero staging copies).
const RingSlot = struct {
    in_tiles: metal_ctx.ReusableBuf = .{},
    out_q: metal_ctx.ReusableBuf = .{},
    out_idx: metal_ctx.ReusableBuf = .{},
    temp_edges: metal_ctx.ReusableBuf = .{},
    temp_costs: metal_ctx.ReusableBuf = .{},
    fail_meta: metal_ctx.ReusableBuf = .{},
    fb_indirect: metal_ctx.ReusableBuf = .{},

    fn deinit(self: *RingSlot, ctx: *metal_ctx.Ctx) void {
        self.in_tiles.deinit(ctx);
        self.out_q.deinit(ctx);
        self.out_idx.deinit(ctx);
        self.temp_edges.deinit(ctx);
        self.temp_costs.deinit(ctx);
        self.fail_meta.deinit(ctx);
        self.fb_indirect.deinit(ctx);
    }
};

/// Searches `tiles` (`n_tiles * 256` row-major 16x16 tiles) on the Metal GPU, packs the chosen
/// codewords into `packed_out` (`n_tiles * rate.n`), and if `recon` is provided writes the decoded
/// row-major values into `recon`.
pub fn encodeTiles(
    allocator: std.mem.Allocator,
    rate: format.Rate,
    dec: format.Decode,
    tiles: []const f32,
    packed_out: []u16,
    recon: ?[]f32,
    pin_pass: u32,
) Error!void {
    if (packed_out.len != tiles.len / tile_len * rate.n) {
        try validateSearch(rate, dec);
        return if (tiles.len == 0) error.EmptyTensor else error.ShapeMismatch;
    }
    var search = try Search.submit(allocator, null, rate, dec, tiles, recon != null, pin_pass);
    defer search.deinit();
    try search.collect(null, packed_out, recon);
}

const SearchTrace = struct {
    enabled: bool = false,
    start_ns: u64 = 0,
    kernel: []const u8 = "",
    fb_kernel: []const u8 = "",
    dec: format.Decode = .{ .codebook = .spec1 },
    pin_pass: u32 = 0,
    tensors: u64 = 1,
    tiles: u64 = 0,

    fn emit(self: SearchTrace, rate: format.Rate, span: [2]u64, kernel_override: ?[]const u8, tiles_override: ?u64) void {
        if (!self.enabled) return;
        emitBentoSearch(rate, self.dec, kernel_override orelse self.kernel, span, self.tensors, tiles_override orelse self.tiles, self.pin_pass);
    }
};

fn emitBentoSearch(rate: format.Rate, dec: format.Decode, kernel: []const u8, span: [2]u64, tensors: u64, tiles: u64, pin_pass: u32) void {
    timeline.recordBentoSearch(
        stages_mod.currentLayer(),
        span[0],
        span[1],
        kernel,
        @tagName(dec.codebook),
        @as(f64, @floatFromInt(rate.n)) / 16.0,
        dec.window.effectiveForRate(rate).bits(),
        tensors,
        tiles,
        pin_pass,
    );
}

fn waitCommittedSpan(c: metal.Committed, trace_on: bool, fallback_start_ns: u64) metal.Error![2]u64 {
    if (!trace_on) {
        try c.wait();
        return .{ 0, 0 };
    }
    defer c.release();
    c.waitDone();
    if (c.failed()) return error.MetalCommand;
    if (c.hasTiming()) {
        const span = c.gpuSpan();
        if (std.math.isFinite(span[0]) and std.math.isFinite(span[1]) and span[0] > 0 and span[1] > span[0] and span[1] < 1e10) {
            const ts_ns: u64 = @intFromFloat(span[0] * 1e9);
            const dur_ns: u64 = @intFromFloat((span[1] - span[0]) * 1e9);
            return .{ ts_ns, dur_ns };
        }
    }
    const end_ns = timeline.nowNs();
    return .{ fallback_start_ns, end_ns -| fallback_start_ns };
}

/// One `encodeTiles` call split in two: `submit` queues every launch on the GPU and returns, so the
/// caller can work on the host until `collect` waits for the codes.
pub const Search = struct {
    ctx: *metal_ctx.Ctx,
    rate: format.Rate,
    n_tiles: usize,
    /// PAIR1: `idx_ptr` holds 128 pair codewords per tile, expanded to scalar windows on unpacking.
    pair: bool = false,
    owns_bufs: bool = true,
    in_entry: metal_ctx.PoolEntry = undefined,
    q_entry: metal_ctx.PoolEntry = undefined,
    idx_entry: metal_ctx.PoolEntry = undefined,
    edges_entry: metal_ctx.PoolEntry = undefined,
    costs_entry: metal_ctx.PoolEntry = undefined,
    q_ptr: [*]const f32,
    idx_ptr: [*]const u16,
    committed: ?metal.Committed = null,
    trace: SearchTrace = .{},
    wait_error: ?Error = null,
    // waitEval handles the suffix beyond the GPU-resolved prefix.
    fb_inline_cap: usize = 0,
    fb_indirect_entry: ?metal_ctx.PoolEntry = null,
    owns_fail_meta: bool = false,
    fail_meta_entry: metal_ctx.PoolEntry = undefined,
    fail_meta_buf: metal.Buffer = undefined,
    fail_meta_ptr: ?[*]u32 = null,
    fb_pipe: ?metal.Pipeline = null,
    fb_threads: u32 = 0,
    fb_in_buf: metal.Buffer = undefined,
    fb_dq_buf: metal.Buffer = undefined,
    fb_q_buf: metal.Buffer = undefined,
    fb_idx_buf: metal.Buffer = undefined,
    fb_edges_buf: metal.Buffer = undefined,
    fb_costs_buf: metal.Buffer = undefined,
    fb_start: usize = 0,
    fb_rows: usize = 0,
    fb_max_batch: usize = 0,
    fb_has_tile_base: bool = false,
    fb_idx_stride: usize = pair_search.pairs,
    fb_alloc_edges: bool = false,
    fb_edge_bytes_per_tile: usize = 0,

    pub fn submit(allocator: std.mem.Allocator, pool: ?*Pool, rate: format.Rate, dec: format.Decode, tiles: []const f32, want_recon: bool, pin_pass: u32) Error!Search {
        return submitCapped(allocator, pool, rate, dec, tiles, want_recon, pin_pass, device_threads);
    }

    /// Asks for `max_threads` per threadgroup, clamping directly against `pipeline.max_threads`.
    pub fn submitCapped(allocator: std.mem.Allocator, pool: ?*Pool, rate: format.Rate, dec: format.Decode, tiles: []const f32, want_recon: bool, pin_pass: u32, max_threads: u32) Error!Search {
        return submitRawTensors(allocator, pool, rate, dec, tiles, true, want_recon, false, pin_pass, max_threads, null, 1);
    }

    fn submitRaw(
        allocator: std.mem.Allocator,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        tiles: []const f32,
        want_idx: bool,
        want_recon: bool,
        pre_permuted: bool,
        pin_pass: u32,
        max_threads: u32,
        ring_slot: ?*RingSlot,
    ) Error!Search {
        return submitRawTensors(allocator, pool, rate, dec, tiles, want_idx, want_recon, pre_permuted, pin_pass, max_threads, ring_slot, 1);
    }

    fn submitRawTensors(
        allocator: std.mem.Allocator,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        tiles: []const f32,
        want_idx: bool,
        want_recon: bool,
        pre_permuted: bool,
        pin_pass: u32,
        max_threads: u32,
        ring_slot: ?*RingSlot,
        tensors: u64,
    ) Error!Search {
        _ = want_idx;
        _ = want_recon;
        if (dec.codebook == .pair1) return submitPair(allocator, pool, rate, dec, tiles, pre_permuted, pin_pass, max_threads, ring_slot, tensors);
        var cap = @min(max_threads, device_threads);
        if (!encode.validPinPass(pin_pass)) return error.PinPassUnsupported;
        if (tiles.len == 0) return error.EmptyTensor;
        if (tiles.len % tile_len != 0) return error.ShapeMismatch;

        if (dec.codebook == .spec1 and cap >= 32) {
            const wava_warm = activeSpec1Wava(rate, dec, pin_pass);
            if (wava_warm > 0) {
                if (spec1UsePull(rate, dec) and cap >= spec1_kernel.pullThreads(rate, dec.window)) {
                    return submitSpec1Pull(allocator, pool, rate, dec, tiles, pre_permuted, wava_warm, cap, ring_slot, pin_pass, tensors);
                }
                return submitSpec1Wava(allocator, pool, rate, dec, tiles, pre_permuted, wava_warm, cap, ring_slot, pin_pass, tensors);
            }
        }
        var plan = try buildPlan(rate, dec, cap);

        const ctx = try metal_ctx.default();
        var pipe = try getKernel(allocator, ctx, rate, dec, plan, pin_pass);
        if (plan.threads > pipe.max_threads) {
            cap = @intCast(@min(pipe.max_threads, device_threads));
            plan = try buildPlan(rate, dec, cap);
            pipe = try getKernel(allocator, ctx, rate, dec, plan, pin_pass);
        }
        const dq_buf = if (plan.table) try decodeTable(allocator, ctx, encode.Code.of(dec, rate).?, dec.window) else try dummyBuf(ctx);

        const n_tiles: usize = tiles.len / tile_len;
        const per_tile_bytes: usize = 256 * @as(usize, plan.row_bytes) +
            (if (plan.global_costs) 2 * @as(usize, plan.edges_max) * 2 else 0);
        const max_batch: usize = @max(@as(usize, 1), @min(launch_tiles_cap, max_scratch_bytes / per_tile_bytes));
        const launch_cap: usize = @min(n_tiles, max_batch);

        const in_bytes: usize = n_tiles * tile_len * @sizeOf(f32);
        const q_bytes: usize = n_tiles * tile_len * @sizeOf(f32);
        const idx_bytes: usize = n_tiles * tile_len * @sizeOf(u16);
        const edges_bytes: usize = launch_cap * 256 * @as(usize, plan.row_bytes);
        const costs_bytes: usize = if (plan.global_costs) launch_cap * 2 * @as(usize, plan.edges_max) * @sizeOf(u16) else 16;

        return dispatchPrepared(ctx, pool, rate, dec, "trellis_search", pin_pass, tensors, pipe, dq_buf, tiles, n_tiles, n_tiles, max_batch, 1, plan.threads, tile_len, in_bytes, q_bytes, idx_bytes, edges_bytes, costs_bytes, pre_permuted, false, ring_slot);
    }

    fn submitPair(
        allocator: std.mem.Allocator,
        pool: ?*Pool,
        rate: format.Rate,
        policy: format.Decode,
        tiles: []const f32,
        pre_permuted: bool,
        pin_pass: u32,
        cap: u32,
        ring_slot: ?*RingSlot,
        tensors: u64,
    ) Error!Search {
        if (!encode.pairSearchable(policy, rate)) return error.CodebookUnsupported;
        const dec = policy.effectiveForRate(rate);
        if (!encode.validPinPass(pin_pass)) return error.PinPassUnsupported;
        if (tiles.len == 0) return error.EmptyTensor;
        if (tiles.len % tile_len != 0) return error.ShapeMismatch;

        const ctx = try metal_ctx.default();
        const dense = dec.needsDensePair(rate);
        const beam = activePairBeam(rate.n);
        if (cap >= pair_kernel.warp_beam_threads and pair_kernel.warpBeamEligibleFor(rate.n, beam, dec)) {
            return submitPairBeam(allocator, ctx, pool, rate, dec, tiles, pre_permuted, beam, ring_slot, pin_pass, tensors);
        }
        const n_tiles = tiles.len / tile_len;
        var plan: pair_kernel.Plan = if (dec.window == .w18)
            widePairPlan(rate.n, dense, n_tiles, cap)
        else if (dense)
            .{ .threads = 1024, .tiles = 1, .table_rows = 0 }
        else
            pairPlan(rate.n);
        if (!pair_kernel.isValidDensePlan(rate.n, plan, dec)) return error.GeometryUnsupported;
        while (plan.threads > cap and plan.threads / 2 >= 32 * plan.tiles) plan.threads /= 2;
        if (plan.threads > cap or !pair_kernel.isValidDensePlan(rate.n, plan, dec)) return error.GeometryUnsupported;

        const wava_warm = pairWavaFor(rate, dec, pin_pass);
        if (wava_warm > 0) {
            if (dec.window == .w16 and pair_plan_override == null and cap >= pair_kernel.sphere_threads and pairUseSphere(rate.n)) {
                return submitPairSphere(allocator, ctx, pool, rate, dec, tiles, pre_permuted, plan, wava_warm, ring_slot, pin_pass, tensors);
            }
            if (dec.window == .w18 and pair_plan_override == null and cap >= pair_kernel.w18SphereThreads(rate.n) and pairUseW18Sphere(rate, dec)) {
                return submitPairW18Sphere(allocator, ctx, pool, rate, dec, tiles, pre_permuted, plan, wava_warm, ring_slot, pin_pass, tensors, cap);
            }
            return submitPairWava(allocator, ctx, pool, rate, dec, tiles, pre_permuted, plan, wava_warm, ring_slot, pin_pass, tensors, .{ .indirect = pairUseIndirectFb() });
        }

        var pipe = try getPairKernel(allocator, ctx, rate.n, dec, plan, pin_pass / 2);
        while (plan.threads > pipe.max_threads) {
            const pmax: u32 = @intCast(@min(pipe.max_threads, device_threads));
            if (dec.window == .w18) plan = widePairPlan(rate.n, dense, n_tiles, pmax);
            while (plan.threads > pmax and plan.threads / 2 >= 32 * plan.tiles) plan.threads /= 2;
            if (plan.threads > pmax or !pair_kernel.isValidDensePlan(rate.n, plan, dec)) return error.GeometryUnsupported;
            pipe = try getPairKernel(allocator, ctx, rate.n, dec, plan, pin_pass / 2);
        }

        const shape = pair_kernel.shapeOf(rate.n, plan);
        const dq_buf = if (plan.table_rows > 0) try cachedPairTable(allocator, ctx, rate, dec) else try dummyBuf(ctx);
        const group: usize = plan.tiles;
        const total_rows = try paddedPairRows(n_tiles, group);
        const per_tile_bytes: usize = pair_search.pairs * @as(usize, shape.sm) * 2;
        const max_batch: usize = @max(group, @min(launch_tiles_cap, max_scratch_bytes / per_tile_bytes) / group * group);
        const launch_rows: usize = (@min(n_tiles, max_batch) + group - 1) / group * group;

        const in_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const q_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const idx_bytes: usize = total_rows * pair_search.pairs * @sizeOf(u16);
        const edges_bytes: usize = launch_rows * pair_search.pairs * @as(usize, shape.sm) * 2;
        const costs_bytes: usize = if (shape.pins_device) launch_rows * @sizeOf(u32) else 16;

        return dispatchPrepared(ctx, pool, rate, dec, "pair1_search", pin_pass, tensors, pipe, dq_buf, tiles, n_tiles, total_rows, max_batch, group, plan.threads, pair_search.pairs, in_bytes, q_bytes, idx_bytes, edges_bytes, costs_bytes, pre_permuted, true, ring_slot);
    }

    fn submitPairSphere(
        allocator: std.mem.Allocator,
        ctx: *metal_ctx.Ctx,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        tiles: []const f32,
        pre_permuted: bool,
        dense_plan_in: pair_kernel.Plan,
        warm_steps: u32,
        ring_slot: ?*RingSlot,
        pin_pass: u32,
        tensors: u64,
    ) Error!Search {
        const pipe = try getPairSphereWavaKernel(allocator, ctx, rate.n, warm_steps);
        if (pair_kernel.sphere_threads > pipe.max_threads) return error.GeometryUnsupported;
        var fb_plan = dense_plan_in;
        var fb_pipe = try getPairFallbackKernel(allocator, ctx, rate.n, fb_plan);
        const fb_max_thr: u32 = @intCast(@min(fb_pipe.max_threads, device_threads));
        if (fb_plan.threads > fb_max_thr) {
            while (fb_plan.threads > fb_max_thr and fb_plan.threads / 2 >= 32 * fb_plan.tiles) fb_plan.threads /= 2;
            if (fb_plan.threads > fb_max_thr or !pair_kernel.isValidPlan(rate.n, fb_plan)) return error.GeometryUnsupported;
            fb_pipe = try getPairFallbackKernel(allocator, ctx, rate.n, fb_plan);
        }

        const tables = try getSphereTables(allocator, ctx, rate);
        const fb_dq_buf = if (fb_plan.table_rows > 0) try pairTable(allocator, ctx, rate) else try dummyBuf(ctx);
        const dummy = try dummyBuf(ctx);
        const sm = pair_kernel.sphereSm(rate.n);
        const n_tiles: usize = tiles.len / tile_len;
        const group: usize = pair_kernel.sphere_tiles_tg;
        const total_rows = try paddedPairRows(n_tiles, group);
        const per_tile_bytes: usize = pair_search.pairs * @as(usize, sm);
        const max_batch: usize = @max(group, @min(launch_tiles_cap, max_scratch_bytes / per_tile_bytes) / group * group);
        const launch_rows: usize = (@min(n_tiles, max_batch) + group - 1) / group * group;

        const in_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const q_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const idx_bytes: usize = total_rows * pair_search.pairs * @sizeOf(u16);
        const fb_tile_bytes = pair_kernel.fp_wava_rows * @as(usize, sm) * 2;
        const wava_bytes = launch_rows * per_tile_bytes;
        const inline_cap = if (pairUseIndirectFb()) inlineCapacity(launch_rows, wava_bytes, fb_tile_bytes) else 0;
        const back_bytes = @max(wava_bytes, inline_cap * fb_tile_bytes);
        const fail_meta_bytes: usize = (1 + launch_rows * 2) * @sizeOf(u32);

        var in_buf: metal.Buffer = undefined;
        var q_buf: metal.Buffer = undefined;
        var idx_buf: metal.Buffer = undefined;
        var back_buf: metal.Buffer = undefined;
        var fail_meta_buf: metal.Buffer = undefined;

        var owns_bufs = true;
        var owns_fail_meta = false;
        var in_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (in_entry) |e| ctx.releasePooled(e);
        var q_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (q_entry) |e| ctx.releasePooled(e);
        var idx_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (idx_entry) |e| ctx.releasePooled(e);
        var edges_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (edges_entry) |e| ctx.releasePooled(e);
        var costs_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (costs_entry) |e| ctx.releasePooled(e);
        var fail_meta_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (fail_meta_entry) |e| ctx.releasePooled(e);

        if (ring_slot) |slot| {
            owns_bufs = false;
            const need_in = @max(in_bytes, 16);
            if (slot.in_tiles.buf != null and slot.in_tiles.cap < need_in) {
                const old_buf = slot.in_tiles.buf.?;
                const old_cap = slot.in_tiles.cap;
                const new_buf = try ctx.allocTracked(need_in);
                const new_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, new_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = new_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else {
                    @memcpy(new_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(new_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
                ctx.releaseTracked(old_buf, old_cap);
                slot.in_tiles.buf = new_buf;
                slot.in_tiles.cap = need_in;
                in_buf = new_buf;
            } else {
                in_buf = try slot.in_tiles.ensure(ctx, in_bytes);
                const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else if (in_f32.ptr != tiles.ptr) {
                    @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
            }
            q_buf = try slot.out_q.ensure(ctx, q_bytes);
            idx_buf = try slot.out_idx.ensure(ctx, idx_bytes);
            back_buf = try slot.temp_edges.ensure(ctx, back_bytes);
            fail_meta_buf = try slot.fail_meta.ensure(ctx, fail_meta_bytes);
        } else {
            in_entry = try ctx.acquirePooled(in_bytes);
            q_entry = try ctx.acquirePooled(q_bytes);
            idx_entry = try ctx.acquirePooled(idx_bytes);
            edges_entry = try ctx.acquirePooled(back_bytes);
            costs_entry = try ctx.acquirePooled(16);
            fail_meta_entry = try ctx.acquirePooled(fail_meta_bytes);
            owns_fail_meta = true;

            in_buf = in_entry.?.buf;
            q_buf = q_entry.?.buf;
            idx_buf = idx_entry.?.buf;
            back_buf = edges_entry.?.buf;
            fail_meta_buf = fail_meta_entry.?.buf;

            const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
            if (!pre_permuted) {
                var perm: [tile_len]usize = undefined;
                format.tensorCorePerm(&perm);
                var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                runChunks(pool, n_tiles, &gather, Permute.gather);
            } else {
                @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
            }
            if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
        }

        const fail_meta_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, fail_meta_buf.bytes()[0..fail_meta_bytes]));
        const trace_on = timeline.enabled();
        const q_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, q_buf.bytes()[0..q_bytes]));
        const idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, idx_buf.bytes()[0..idx_bytes]));
        var search = Search{
            .ctx = ctx,
            .rate = rate,
            .n_tiles = n_tiles,
            .pair = true,
            .owns_bufs = owns_bufs,
            .in_entry = in_entry orelse undefined,
            .q_entry = q_entry orelse undefined,
            .idx_entry = idx_entry orelse undefined,
            .edges_entry = edges_entry orelse undefined,
            .costs_entry = costs_entry orelse undefined,
            .q_ptr = q_f32.ptr,
            .idx_ptr = idx_u16.ptr,
            .trace = if (trace_on) .{
                .enabled = true,
                .start_ns = 0,
                .kernel = "pair1_sphere_wava",
                .fb_kernel = "pair1_fb128",
                .dec = dec,
                .pin_pass = pin_pass,
                .tensors = tensors,
                .tiles = 0,
            } else .{},
            .owns_fail_meta = owns_fail_meta,
            .fail_meta_entry = fail_meta_entry orelse undefined,
            .fail_meta_buf = fail_meta_buf,
            .fail_meta_ptr = fail_meta_u32.ptr,
            .fb_inline_cap = inline_cap,
            .fb_pipe = fb_pipe,
            .fb_threads = fb_plan.threads,
            .fb_in_buf = in_buf,
            .fb_dq_buf = fb_dq_buf,
            .fb_q_buf = q_buf,
            .fb_idx_buf = idx_buf,
            .fb_edges_buf = back_buf,
            .fb_costs_buf = dummy,
            .fb_max_batch = if (inline_cap > 0) inline_cap else @max(@as(usize, 1), @min(launch_rows, max_scratch_bytes / fb_tile_bytes)),
            .fb_has_tile_base = true,
            .fb_idx_stride = pair_search.pairs,
            .fb_alloc_edges = inline_cap == 0,
            .fb_edge_bytes_per_tile = fb_tile_bytes,
        };
        const indirect = try search.prepareIndirect(ring_slot);
        errdefer if (search.fb_indirect_entry) |e| ctx.releasePooled(e);

        var start: usize = 0;
        while (start < n_tiles) {
            const count = @min(max_batch, n_tiles - start);
            const rows = (count + group - 1) / group * group;
            const is_last = (start + count >= n_tiles);
            fail_meta_u32[0] = 0;

            search.fb_start = start;
            search.fb_rows = rows;
            search.fb_inline_cap = @min(rows, inline_cap);
            search.fail_meta_ptr = fail_meta_u32.ptr;
            search.trace.enabled = trace_on;
            search.trace.tiles = count;
            search.trace.start_ns = if (trace_on) timeline.nowNs() else 0;
            const pass = ctx.begin();
            // Order this lane after the previous command buffer on the Metal 4 queue.
            if (indirect != null and pass.isMetal4()) pass.waitFence(.{ .raw = null });
            pass.pipeline(pipe);
            pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
            pass.buffer(tables.lookup, 0, 1);
            pass.buffer(q_buf, start * tile_len * @sizeOf(f32), 2);
            pass.buffer(idx_buf, start * pair_search.pairs * @sizeOf(u16), 3);
            pass.buffer(back_buf, 0, 4);
            pass.buffer(tables.radial_bounds, 0, 5);
            pass.buffer(fail_meta_buf, 0, 6);
            pass.dispatchGroups(.{ .x = rows / group }, .{ .x = pair_kernel.sphere_threads });
            if (indirect) |fb| search.dispatchFallback(pass, fb);
            search.committed = pass.commitWithTiming(trace_on);
            // Sphere failure indices are chunk-local. Drain before resetting metadata.
            if (!is_last) try search.waitEval(null, true, true);
            start += count;
        }
        return search;
    }

    fn submitPairW18Sphere(
        allocator: std.mem.Allocator,
        ctx: *metal_ctx.Ctx,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        tiles: []const f32,
        pre_permuted: bool,
        dense_plan_in: pair_kernel.Plan,
        warm_steps: u32,
        ring_slot: ?*RingSlot,
        pin_pass: u32,
        tensors: u64,
        cap: u32,
    ) Error!Search {
        const sp_threads = pair_kernel.w18SphereThreads(rate.n);
        const pipe = try getPairW18SphereWavaKernel(allocator, ctx, rate.n, warm_steps, dec);
        if (sp_threads > pipe.max_threads) return error.GeometryUnsupported;

        var fb_plan = if (dec.needsDensePair(rate)) pair_kernel.denseWidePlan(rate.n) else dense_plan_in;
        fb_plan.tiles = 1;
        if (!pair_kernel.isValidDensePlan(rate.n, fb_plan, dec)) {
            fb_plan = dense_plan_in;
            fb_plan.tiles = 1;
        }
        while (fb_plan.threads > cap and fb_plan.threads / 2 >= 32) fb_plan.threads /= 2;
        if (fb_plan.threads > cap or !pair_kernel.isValidDensePlan(rate.n, fb_plan, dec)) {
            fb_plan = dense_plan_in;
            fb_plan.tiles = 1;
            while (fb_plan.threads > cap and fb_plan.threads / 2 >= 32) fb_plan.threads /= 2;
        }
        var fb_pipe = try getPairFallbackKernelFor(allocator, ctx, rate.n, fb_plan, dec);
        const fb_max_thr: u32 = @intCast(@min(fb_pipe.max_threads, cap));
        if (fb_plan.threads > fb_max_thr) {
            while (fb_plan.threads > fb_max_thr and fb_plan.threads / 2 >= 32) fb_plan.threads /= 2;
            if (fb_plan.threads > fb_max_thr or !pair_kernel.isValidDensePlan(rate.n, fb_plan, dec)) return error.GeometryUnsupported;
            fb_pipe = try getPairFallbackKernelFor(allocator, ctx, rate.n, fb_plan, dec);
        }

        const tables = try getW18SphereTables(allocator, ctx, rate, dec);
        const lut_buf = try cachedPairTable(allocator, ctx, rate, dec);
        const dummy = try dummyBuf(ctx);
        const sm = pair_kernel.w18SphereSm(rate.n);
        const elem_bytes = pair_kernel.w18SphereBackElemBytes(rate.n);
        const n_tiles: usize = tiles.len / tile_len;
        const per_tile_bytes: usize = pair_search.pairs * @as(usize, sm) * @as(usize, elem_bytes);
        const max_batch: usize = @max(@as(usize, 1), @min(launch_tiles_cap, max_scratch_bytes / per_tile_bytes));
        const launch_rows: usize = @min(n_tiles, max_batch);

        const in_bytes: usize = n_tiles * tile_len * @sizeOf(f32);
        const q_bytes: usize = n_tiles * tile_len * @sizeOf(f32);
        const idx_bytes: usize = n_tiles * pair_search.pairs * @sizeOf(u16);
        const fb_tile_bytes = pair_kernel.fp_wava_rows * @as(usize, sm) * 2;
        const wava_bytes = launch_rows * per_tile_bytes;
        const inline_cap = if (pairUseIndirectFb()) inlineCapacity(launch_rows, wava_bytes, fb_tile_bytes) else 0;
        const back_bytes = @max(wava_bytes, inline_cap * fb_tile_bytes);
        const fail_meta_bytes: usize = (1 + launch_rows * 2) * @sizeOf(u32);

        var in_buf: metal.Buffer = undefined;
        var q_buf: metal.Buffer = undefined;
        var idx_buf: metal.Buffer = undefined;
        var back_buf: metal.Buffer = undefined;
        var fail_meta_buf: metal.Buffer = undefined;

        var owns_bufs = true;
        var owns_fail_meta = false;
        var in_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (in_entry) |e| ctx.releasePooled(e);
        var q_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (q_entry) |e| ctx.releasePooled(e);
        var idx_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (idx_entry) |e| ctx.releasePooled(e);
        var edges_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (edges_entry) |e| ctx.releasePooled(e);
        var costs_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (costs_entry) |e| ctx.releasePooled(e);
        var fail_meta_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (fail_meta_entry) |e| ctx.releasePooled(e);

        if (ring_slot) |slot| {
            owns_bufs = false;
            const need_in = @max(in_bytes, 16);
            if (slot.in_tiles.buf != null and slot.in_tiles.cap < need_in) {
                const old_buf = slot.in_tiles.buf.?;
                const old_cap = slot.in_tiles.cap;
                const new_buf = try ctx.allocTracked(need_in);
                const new_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, new_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = new_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else {
                    @memcpy(new_f32[0 .. n_tiles * tile_len], tiles);
                }
                ctx.releaseTracked(old_buf, old_cap);
                slot.in_tiles.buf = new_buf;
                slot.in_tiles.cap = need_in;
                in_buf = new_buf;
            } else {
                in_buf = try slot.in_tiles.ensure(ctx, in_bytes);
                const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else if (in_f32.ptr != tiles.ptr) {
                    @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
                }
            }
            q_buf = try slot.out_q.ensure(ctx, q_bytes);
            idx_buf = try slot.out_idx.ensure(ctx, idx_bytes);
            back_buf = try slot.temp_edges.ensure(ctx, back_bytes);
            fail_meta_buf = try slot.fail_meta.ensure(ctx, fail_meta_bytes);
        } else {
            in_entry = try ctx.acquirePooled(in_bytes);
            q_entry = try ctx.acquirePooled(q_bytes);
            idx_entry = try ctx.acquirePooled(idx_bytes);
            edges_entry = try ctx.acquirePooled(back_bytes);
            costs_entry = try ctx.acquirePooled(16);
            fail_meta_entry = try ctx.acquirePooled(fail_meta_bytes);
            owns_fail_meta = true;

            in_buf = in_entry.?.buf;
            q_buf = q_entry.?.buf;
            idx_buf = idx_entry.?.buf;
            back_buf = edges_entry.?.buf;
            fail_meta_buf = fail_meta_entry.?.buf;

            const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
            if (!pre_permuted) {
                var perm: [tile_len]usize = undefined;
                format.tensorCorePerm(&perm);
                var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                runChunks(pool, n_tiles, &gather, Permute.gather);
            } else {
                @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
            }
        }

        const fail_meta_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, fail_meta_buf.bytes()[0..fail_meta_bytes]));
        const trace_on = timeline.enabled();
        const q_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, q_buf.bytes()[0..q_bytes]));
        const idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, idx_buf.bytes()[0..idx_bytes]));
        var search = Search{
            .ctx = ctx,
            .rate = rate,
            .n_tiles = n_tiles,
            .pair = true,
            .owns_bufs = owns_bufs,
            .in_entry = in_entry orelse undefined,
            .q_entry = q_entry orelse undefined,
            .idx_entry = idx_entry orelse undefined,
            .edges_entry = edges_entry orelse undefined,
            .costs_entry = costs_entry orelse undefined,
            .q_ptr = q_f32.ptr,
            .idx_ptr = idx_u16.ptr,
            .trace = if (trace_on) .{
                .enabled = true,
                .start_ns = 0,
                .kernel = "pair1_w18_sphere_wava",
                .fb_kernel = "pair1_fb128",
                .dec = dec,
                .pin_pass = pin_pass,
                .tensors = tensors,
                .tiles = 0,
            } else .{},
            .owns_fail_meta = owns_fail_meta,
            .fail_meta_entry = fail_meta_entry orelse undefined,
            .fail_meta_buf = fail_meta_buf,
            .fail_meta_ptr = fail_meta_u32.ptr,
            .fb_inline_cap = inline_cap,
            .fb_pipe = fb_pipe,
            .fb_threads = fb_plan.threads,
            .fb_in_buf = in_buf,
            .fb_dq_buf = if (fb_plan.table_rows > 0) lut_buf else dummy,
            .fb_q_buf = q_buf,
            .fb_idx_buf = idx_buf,
            .fb_edges_buf = back_buf,
            .fb_costs_buf = dummy,
            .fb_max_batch = if (inline_cap > 0) inline_cap else @max(@as(usize, 1), @min(launch_rows, max_scratch_bytes / fb_tile_bytes)),
            .fb_has_tile_base = true,
            .fb_idx_stride = pair_search.pairs,
            .fb_alloc_edges = inline_cap == 0,
            .fb_edge_bytes_per_tile = fb_tile_bytes,
        };
        const indirect = try search.prepareIndirect(ring_slot);
        errdefer if (search.fb_indirect_entry) |e| ctx.releasePooled(e);

        var start: usize = 0;
        while (start < n_tiles) {
            const count = @min(max_batch, n_tiles - start);
            const is_last = (start + count >= n_tiles);
            fail_meta_u32[0] = 0;

            search.fb_start = start;
            search.fb_rows = count;
            search.fb_inline_cap = @min(count, inline_cap);
            search.fail_meta_ptr = fail_meta_u32.ptr;
            search.trace.enabled = trace_on;
            search.trace.tiles = count;
            search.trace.start_ns = if (trace_on) timeline.nowNs() else 0;
            const pass = ctx.begin();
            if (indirect != null and pass.isMetal4()) pass.waitFence(.{ .raw = null });
            pass.pipeline(pipe);
            pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
            pass.buffer(tables.grid_buf, 0, 1);
            pass.buffer(q_buf, start * tile_len * @sizeOf(f32), 2);
            pass.buffer(idx_buf, start * pair_search.pairs * @sizeOf(u16), 3);
            pass.buffer(back_buf, 0, 4);
            pass.buffer(lut_buf, 0, 5);
            pass.buffer(fail_meta_buf, 0, 6);
            pass.dispatchGroups(.{ .x = count }, .{ .x = sp_threads });
            if (indirect) |fb| search.dispatchFallback(pass, fb);
            search.committed = pass.commitWithTiming(trace_on);
            if (!is_last) try search.waitEval(null, true, true);
            start += count;
        }
        return search;
    }

    fn submitSpec1Pull(
        allocator: std.mem.Allocator,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        tiles: []const f32,
        pre_permuted: bool,
        warm_steps: u32,
        cap_in: u32,
        ring_slot: ?*RingSlot,
        pin_pass: u32,
        tensors: u64,
    ) Error!Search {
        const hm = (encode.Code.of(dec, rate) orelse return error.CodebookUnsupported).hash_mask;
        const ctx = try metal_ctx.default();
        const pull_threads = spec1_kernel.pullThreads(rate, dec.window);
        const pipe = try getSpec1PullWavaKernel(allocator, ctx, rate, dec.window, hm, warm_steps);
        if (pull_threads > pipe.max_threads) {
            return submitSpec1Wava(allocator, pool, rate, dec, tiles, pre_permuted, warm_steps, cap_in, ring_slot, pin_pass, tensors);
        }
        var fb_plan = spec1_kernel.fallbackPlan(spec1_kernel.planFor(rate, dec.window, cap_in));
        var fb_pipe = try getSpec1FallbackKernel(allocator, ctx, rate, dec.window, hm, fb_plan);
        const fb_max_thr: u32 = @intCast(@min(fb_pipe.max_threads, cap_in));
        if (fb_plan.threads > fb_max_thr) {
            fb_plan = spec1_kernel.fallbackPlan(spec1_kernel.planFor(rate, dec.window, fb_max_thr));
            if (!spec1_kernel.isValidPlan(rate, dec.window, fb_plan)) return error.GeometryUnsupported;
            fb_pipe = try getSpec1FallbackKernel(allocator, ctx, rate, dec.window, hm, fb_plan);
        }

        const pull_bufs = try getSpec1PullTables(allocator, ctx, rate, dec.window, hm);
        const dummy = try dummyBuf(ctx);
        const sm = spec1_kernel.pullSm(rate, dec.window);
        const fb_shape = spec1_kernel.shapeOf(rate, dec.window, fb_plan);
        std.debug.assert(fb_shape.row_bytes == sm and !fb_shape.meta_device and fb_plan.cost_mode == .tg_double);

        const n_tiles: usize = tiles.len / tile_len;
        const group: usize = spec1_kernel.pullTilesPerTg(rate, dec.window);
        const total_rows: usize = (n_tiles + group - 1) / group * group;
        const per_tile_bytes: usize = 256 * @as(usize, sm);
        const max_batch: usize = @max(group, @min(launch_tiles_cap, max_scratch_bytes / per_tile_bytes) / group * group);
        const launch_rows: usize = (@min(n_tiles, max_batch) + group - 1) / group * group;

        const in_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const q_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const idx_bytes: usize = total_rows * tile_len * @sizeOf(u16);
        const back_bytes: usize = launch_rows * per_tile_bytes;
        const fail_meta_bytes: usize = (1 + launch_rows * 2) * @sizeOf(u32);

        var in_buf: metal.Buffer = undefined;
        var q_buf: metal.Buffer = undefined;
        var idx_buf: metal.Buffer = undefined;
        var back_buf: metal.Buffer = undefined;
        var fail_meta_buf: metal.Buffer = undefined;

        var owns_bufs = true;
        var owns_fail_meta = false;
        var in_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (in_entry) |e| ctx.releasePooled(e);
        var q_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (q_entry) |e| ctx.releasePooled(e);
        var idx_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (idx_entry) |e| ctx.releasePooled(e);
        var edges_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (edges_entry) |e| ctx.releasePooled(e);
        var costs_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (costs_entry) |e| ctx.releasePooled(e);
        var fail_meta_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (fail_meta_entry) |e| ctx.releasePooled(e);

        if (ring_slot) |slot| {
            owns_bufs = false;
            const need_in = @max(in_bytes, 16);
            if (slot.in_tiles.buf != null and slot.in_tiles.cap < need_in) {
                const old_buf = slot.in_tiles.buf.?;
                const old_cap = slot.in_tiles.cap;
                const new_buf = try ctx.allocTracked(need_in);
                const new_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, new_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = new_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else {
                    @memcpy(new_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(new_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
                ctx.releaseTracked(old_buf, old_cap);
                slot.in_tiles.buf = new_buf;
                slot.in_tiles.cap = need_in;
                in_buf = new_buf;
            } else {
                in_buf = try slot.in_tiles.ensure(ctx, in_bytes);
                const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else if (in_f32.ptr != tiles.ptr) {
                    @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
            }
            q_buf = try slot.out_q.ensure(ctx, q_bytes);
            idx_buf = try slot.out_idx.ensure(ctx, idx_bytes);
            back_buf = try slot.temp_edges.ensure(ctx, back_bytes);
            fail_meta_buf = try slot.fail_meta.ensure(ctx, fail_meta_bytes);
        } else {
            in_entry = try ctx.acquirePooled(in_bytes);
            q_entry = try ctx.acquirePooled(q_bytes);
            idx_entry = try ctx.acquirePooled(idx_bytes);
            edges_entry = try ctx.acquirePooled(back_bytes);
            costs_entry = try ctx.acquirePooled(16);
            fail_meta_entry = try ctx.acquirePooled(fail_meta_bytes);
            owns_fail_meta = true;

            in_buf = in_entry.?.buf;
            q_buf = q_entry.?.buf;
            idx_buf = idx_entry.?.buf;
            back_buf = edges_entry.?.buf;
            fail_meta_buf = fail_meta_entry.?.buf;

            const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
            if (!pre_permuted) {
                var perm: [tile_len]usize = undefined;
                format.tensorCorePerm(&perm);
                var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                runChunks(pool, n_tiles, &gather, Permute.gather);
            } else {
                @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
            }
            if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
        }

        const fail_meta_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, fail_meta_buf.bytes()[0..fail_meta_bytes]));
        var committed: ?metal.Committed = null;
        var last_start: usize = 0;
        var last_rows: usize = 0;
        var last_count: usize = 0;
        const trace_on = timeline.enabled();
        var last_start_ns: u64 = 0;

        var start: usize = 0;
        while (start < n_tiles) {
            const count = @min(max_batch, n_tiles - start);
            const rows = (count + group - 1) / group * group;
            const is_last = (start + count >= n_tiles);
            fail_meta_u32[0] = 0;

            const chunk_start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
            const pass = ctx.begin();
            pass.pipeline(pipe);
            pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
            pass.buffer(pull_bufs.sorted, 0, 1);
            pass.buffer(q_buf, start * tile_len * @sizeOf(f32), 2);
            pass.buffer(idx_buf, start * tile_len * @sizeOf(u16), 3);
            pass.buffer(back_buf, 0, 4);
            pass.buffer(pull_bufs.bin_meta, 0, 5);
            pass.buffer(fail_meta_buf, 0, 6);
            pass.dispatchGroups(.{ .x = rows / group }, .{ .x = pull_threads });
            const c = pass.commitWithTiming(trace_on);
            if (!is_last) {
                const span = try waitCommittedSpan(c, trace_on, chunk_start_ns);
                if (trace_on) emitBentoSearch(rate, dec, "spec1_pull_wava", span, tensors, count, pin_pass);
                const nfail = @min(@as(usize, fail_meta_u32[0]), rows);
                if (nfail > 0) {
                    const fb_start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
                    const fb_pass = ctx.begin();
                    fb_pass.pipeline(fb_pipe);
                    fb_pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
                    fb_pass.buffer(dummy, 0, 1);
                    fb_pass.buffer(q_buf, start * tile_len * @sizeOf(f32), 2);
                    fb_pass.buffer(idx_buf, start * tile_len * @sizeOf(u16), 3);
                    fb_pass.buffer(back_buf, 0, 4);
                    fb_pass.buffer(dummy, 0, 5);
                    fb_pass.buffer(fail_meta_buf, 0, 6);
                    fb_pass.dispatchGroups(.{ .x = nfail }, .{ .x = fb_plan.threads });
                    const fb_span = try waitCommittedSpan(fb_pass.commitWithTiming(trace_on), trace_on, fb_start_ns);
                    if (trace_on) emitBentoSearch(rate, dec, "spec1_fb", fb_span, tensors, nfail, pin_pass);
                }
            } else {
                committed = c;
                last_start = start;
                last_rows = rows;
                last_count = count;
                last_start_ns = chunk_start_ns;
            }
            start += count;
        }

        const q_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, q_buf.bytes()[0..q_bytes]));
        const idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, idx_buf.bytes()[0..idx_bytes]));
        return .{
            .ctx = ctx,
            .rate = rate,
            .n_tiles = n_tiles,
            .pair = false,
            .owns_bufs = owns_bufs,
            .in_entry = in_entry orelse undefined,
            .q_entry = q_entry orelse undefined,
            .idx_entry = idx_entry orelse undefined,
            .edges_entry = edges_entry orelse undefined,
            .costs_entry = costs_entry orelse undefined,
            .q_ptr = q_f32.ptr,
            .idx_ptr = idx_u16.ptr,
            .committed = committed,
            .trace = if (trace_on) .{
                .enabled = true,
                .start_ns = last_start_ns,
                .kernel = "spec1_pull_wava",
                .fb_kernel = "spec1_fb",
                .dec = dec,
                .pin_pass = pin_pass,
                .tensors = tensors,
                .tiles = last_count,
            } else .{},
            .owns_fail_meta = owns_fail_meta,
            .fail_meta_entry = fail_meta_entry orelse undefined,
            .fail_meta_buf = fail_meta_buf,
            .fail_meta_ptr = fail_meta_u32.ptr,
            .fb_pipe = fb_pipe,
            .fb_threads = fb_plan.threads,
            .fb_in_buf = in_buf,
            .fb_dq_buf = dummy,
            .fb_q_buf = q_buf,
            .fb_idx_buf = idx_buf,
            .fb_edges_buf = back_buf,
            .fb_costs_buf = dummy,
            .fb_start = last_start,
            .fb_rows = last_rows,
            .fb_idx_stride = tile_len,
            .fb_alloc_edges = false,
            .fb_edge_bytes_per_tile = per_tile_bytes,
        };
    }

    fn submitSpec1Wava(
        allocator: std.mem.Allocator,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        tiles: []const f32,
        pre_permuted: bool,
        warm_steps: u32,
        cap_in: u32,
        ring_slot: ?*RingSlot,
        pin_pass: u32,
        tensors: u64,
    ) Error!Search {
        const hm = (encode.Code.of(dec, rate) orelse return error.CodebookUnsupported).hash_mask;
        const ctx = try metal_ctx.default();
        var plan = spec1_kernel.planFor(rate, dec.window, cap_in);
        if (!spec1_kernel.isValidPlan(rate, dec.window, plan)) return error.GeometryUnsupported;
        var pipe = try getSpec1WavaKernel(allocator, ctx, rate, dec.window, hm, plan, warm_steps);
        var fb_pipe = try getSpec1FallbackKernel(allocator, ctx, rate, dec.window, hm, plan);
        const min_max_thr: u32 = @intCast(@min(@min(pipe.max_threads, fb_pipe.max_threads), cap_in));
        if (plan.threads > min_max_thr) {
            plan = spec1_kernel.planFor(rate, dec.window, min_max_thr);
            if (!spec1_kernel.isValidPlan(rate, dec.window, plan)) return error.GeometryUnsupported;
            pipe = try getSpec1WavaKernel(allocator, ctx, rate, dec.window, hm, plan, warm_steps);
            fb_pipe = try getSpec1FallbackKernel(allocator, ctx, rate, dec.window, hm, plan);
        }

        const shape = spec1_kernel.shapeOf(rate, dec.window, plan);
        const dummy = try dummyBuf(ctx);
        const dq_buf = if (spec1_kernel.planNeedsDecodeTable(plan)) try decodeTable(allocator, ctx, .{ .hash_mask = hm }, dec.window) else dummy;
        const n_tiles: usize = tiles.len / tile_len;
        const group: usize = plan.tiles;
        const total_rows: usize = (n_tiles + group - 1) / group * group;
        const per_tile_bytes: usize = 256 * @as(usize, shape.row_bytes) +
            (if (plan.cost_mode == .global) 2 * @as(usize, shape.cost_stride) * @sizeOf(u16) else 0);
        const max_batch: usize = @max(group, @min(launch_tiles_cap, max_scratch_bytes / per_tile_bytes) / group * group);
        const launch_rows: usize = (@min(n_tiles, max_batch) + group - 1) / group * group;

        const in_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const q_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const idx_bytes: usize = total_rows * tile_len * @sizeOf(u16);
        const edges_bytes: usize = launch_rows * 256 * @as(usize, shape.row_bytes);
        const costs_bytes: usize = spec1_kernel.tempCostsBytes(shape, plan, launch_rows);
        const fail_meta_bytes: usize = (1 + launch_rows * 2) * @sizeOf(u32);

        var in_buf: metal.Buffer = undefined;
        var q_buf: metal.Buffer = undefined;
        var idx_buf: metal.Buffer = undefined;
        var edges_buf: metal.Buffer = undefined;
        var costs_buf: metal.Buffer = undefined;
        var fail_meta_buf: metal.Buffer = undefined;

        var owns_bufs = true;
        var owns_fail_meta = false;
        var in_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (in_entry) |e| ctx.releasePooled(e);
        var q_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (q_entry) |e| ctx.releasePooled(e);
        var idx_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (idx_entry) |e| ctx.releasePooled(e);
        var edges_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (edges_entry) |e| ctx.releasePooled(e);
        var costs_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (costs_entry) |e| ctx.releasePooled(e);
        var fail_meta_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (fail_meta_entry) |e| ctx.releasePooled(e);

        if (ring_slot) |slot| {
            owns_bufs = false;
            const need_in = @max(in_bytes, 16);
            if (slot.in_tiles.buf != null and slot.in_tiles.cap < need_in) {
                const old_buf = slot.in_tiles.buf.?;
                const old_cap = slot.in_tiles.cap;
                const new_buf = try ctx.allocTracked(need_in);
                const new_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, new_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = new_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else {
                    @memcpy(new_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(new_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
                ctx.releaseTracked(old_buf, old_cap);
                slot.in_tiles.buf = new_buf;
                slot.in_tiles.cap = need_in;
                in_buf = new_buf;
            } else {
                in_buf = try slot.in_tiles.ensure(ctx, in_bytes);
                const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else if (in_f32.ptr != tiles.ptr) {
                    @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
            }
            q_buf = try slot.out_q.ensure(ctx, q_bytes);
            idx_buf = try slot.out_idx.ensure(ctx, idx_bytes);
            edges_buf = try slot.temp_edges.ensure(ctx, edges_bytes);
            costs_buf = try slot.temp_costs.ensure(ctx, costs_bytes);
            fail_meta_buf = try slot.fail_meta.ensure(ctx, fail_meta_bytes);
        } else {
            in_entry = try ctx.acquirePooled(in_bytes);
            q_entry = try ctx.acquirePooled(q_bytes);
            idx_entry = try ctx.acquirePooled(idx_bytes);
            edges_entry = try ctx.acquirePooled(edges_bytes);
            costs_entry = try ctx.acquirePooled(costs_bytes);
            fail_meta_entry = try ctx.acquirePooled(fail_meta_bytes);
            owns_fail_meta = true;

            in_buf = in_entry.?.buf;
            q_buf = q_entry.?.buf;
            idx_buf = idx_entry.?.buf;
            edges_buf = edges_entry.?.buf;
            costs_buf = costs_entry.?.buf;
            fail_meta_buf = fail_meta_entry.?.buf;

            const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
            if (!pre_permuted) {
                var perm: [tile_len]usize = undefined;
                format.tensorCorePerm(&perm);
                var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                runChunks(pool, n_tiles, &gather, Permute.gather);
            } else {
                @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
            }
            if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
        }

        const fail_meta_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, fail_meta_buf.bytes()[0..fail_meta_bytes]));
        var committed: ?metal.Committed = null;
        var last_start: usize = 0;
        var last_rows: usize = 0;
        var last_count: usize = 0;
        const trace_on = timeline.enabled();
        var last_start_ns: u64 = 0;

        var start: usize = 0;
        while (start < n_tiles) {
            const count = @min(max_batch, n_tiles - start);
            const rows = (count + group - 1) / group * group;
            const is_last = (start + count >= n_tiles);
            fail_meta_u32[0] = 0;

            const chunk_start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
            const pass = ctx.begin();
            pass.pipeline(pipe);
            pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
            pass.buffer(dq_buf, 0, 1);
            pass.buffer(q_buf, start * tile_len * @sizeOf(f32), 2);
            pass.buffer(idx_buf, start * tile_len * @sizeOf(u16), 3);
            pass.buffer(edges_buf, 0, 4);
            pass.buffer(costs_buf, 0, 5);
            pass.buffer(fail_meta_buf, 0, 6);
            pass.dispatchGroups(.{ .x = rows / group }, .{ .x = plan.threads });
            const c = pass.commitWithTiming(trace_on);
            if (!is_last) {
                const span = try waitCommittedSpan(c, trace_on, chunk_start_ns);
                if (trace_on) emitBentoSearch(rate, dec, "spec1_fpwava", span, tensors, count, pin_pass);
                const nfail = @min(@as(usize, fail_meta_u32[0]), rows);
                if (nfail > 0) {
                    const fb_start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
                    const fb_pass = ctx.begin();
                    fb_pass.pipeline(fb_pipe);
                    fb_pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
                    fb_pass.buffer(dq_buf, 0, 1);
                    fb_pass.buffer(q_buf, start * tile_len * @sizeOf(f32), 2);
                    fb_pass.buffer(idx_buf, start * tile_len * @sizeOf(u16), 3);
                    fb_pass.buffer(edges_buf, 0, 4);
                    fb_pass.buffer(costs_buf, 0, 5);
                    fb_pass.buffer(fail_meta_buf, 0, 6);
                    fb_pass.dispatchGroups(.{ .x = nfail }, .{ .x = plan.threads });
                    const fb_span = try waitCommittedSpan(fb_pass.commitWithTiming(trace_on), trace_on, fb_start_ns);
                    if (trace_on) emitBentoSearch(rate, dec, "spec1_fb", fb_span, tensors, nfail, pin_pass);
                }
            } else {
                committed = c;
                last_start = start;
                last_rows = rows;
                last_count = count;
                last_start_ns = chunk_start_ns;
            }
            start += count;
        }

        const q_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, q_buf.bytes()[0..q_bytes]));
        const idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, idx_buf.bytes()[0..idx_bytes]));
        return .{
            .ctx = ctx,
            .rate = rate,
            .n_tiles = n_tiles,
            .pair = false,
            .owns_bufs = owns_bufs,
            .in_entry = in_entry orelse undefined,
            .q_entry = q_entry orelse undefined,
            .idx_entry = idx_entry orelse undefined,
            .edges_entry = edges_entry orelse undefined,
            .costs_entry = costs_entry orelse undefined,
            .q_ptr = q_f32.ptr,
            .idx_ptr = idx_u16.ptr,
            .committed = committed,
            .trace = if (trace_on) .{
                .enabled = true,
                .start_ns = last_start_ns,
                .kernel = "spec1_fpwava",
                .fb_kernel = "spec1_fb",
                .dec = dec,
                .pin_pass = pin_pass,
                .tensors = tensors,
                .tiles = last_count,
            } else .{},
            .owns_fail_meta = owns_fail_meta,
            .fail_meta_entry = fail_meta_entry orelse undefined,
            .fail_meta_buf = fail_meta_buf,
            .fail_meta_ptr = fail_meta_u32.ptr,
            .fb_pipe = fb_pipe,
            .fb_threads = plan.threads,
            .fb_in_buf = in_buf,
            .fb_dq_buf = dq_buf,
            .fb_q_buf = q_buf,
            .fb_idx_buf = idx_buf,
            .fb_edges_buf = edges_buf,
            .fb_costs_buf = costs_buf,
            .fb_start = last_start,
            .fb_rows = last_rows,
            .fb_idx_stride = tile_len,
            .fb_alloc_edges = false,
            .fb_edge_bytes_per_tile = 256 * @as(usize, shape.row_bytes),
        };
    }

    fn submitPairWava(
        allocator: std.mem.Allocator,
        ctx: *metal_ctx.Ctx,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        tiles: []const f32,
        pre_permuted: bool,
        plan_in: pair_kernel.Plan,
        warm_steps: u32,
        ring_slot: ?*RingSlot,
        pin_pass: u32,
        tensors: u64,
        limits: struct { indirect: bool, launch: usize = launch_tiles_cap, prefix: usize = launch_tiles_cap },
    ) Error!Search {
        var plan = plan_in;
        const fp16 = plan.window.effectiveForRate(rate) == .w16 and pairUseFp16();
        var use_bp4 = useBp4(rate.n, plan);
        var pipe = if (use_bp4)
            try getPairWavaBp4N24Kernel(allocator, ctx, warm_steps)
        else
            try getPairWavaKernelFor(allocator, ctx, rate.n, plan, warm_steps, dec);
        var fb_pipe = try getPairFallbackKernelFor(allocator, ctx, rate.n, plan, dec);
        while (plan.threads > @min(pipe.max_threads, fb_pipe.max_threads)) {
            const min_max_thr: u32 = @intCast(@min(@min(pipe.max_threads, fb_pipe.max_threads), device_threads));
            if (plan.window == .w18 and min_max_thr < 32 * plan.tiles) plan.tiles = 1;
            while (plan.threads > min_max_thr and plan.threads / 2 >= 32 * plan.tiles) plan.threads /= 2;
            if (plan.threads > min_max_thr or !pair_kernel.isValidDensePlan(rate.n, plan, dec)) return error.GeometryUnsupported;
            use_bp4 = false;
            pipe = try getPairWavaKernelFor(allocator, ctx, rate.n, plan, warm_steps, dec);
            fb_pipe = try getPairFallbackKernelFor(allocator, ctx, rate.n, plan, dec);
        }

        const shape = pair_kernel.shapeOf(rate.n, plan);
        const dq_buf = if (plan.table_rows > 0) try cachedPairTable(allocator, ctx, rate, dec) else try dummyBuf(ctx);
        const n_tiles: usize = tiles.len / tile_len;
        const group: usize = plan.tiles;
        const total_rows = try paddedPairRows(n_tiles, group);
        const fb_edge_bytes: usize = pair_kernel.fp_wava_rows * @as(usize, shape.sm) * 2;
        const per_tile_bytes: usize = if (use_bp4) pair_kernel.bp4_n24_tile_bytes else fb_edge_bytes;
        const max_batch: usize = @max(group, @min(limits.launch, max_scratch_bytes / per_tile_bytes) / group * group);
        const launch_rows: usize = (@min(n_tiles, max_batch) + group - 1) / group * group;

        const in_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const q_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const idx_bytes: usize = total_rows * pair_search.pairs * @sizeOf(u16);
        const wava_bytes = launch_rows * per_tile_bytes;
        const inline_cap = if (limits.indirect) @min(limits.prefix, inlineCapacity(total_rows, wava_bytes, fb_edge_bytes)) else 0;
        const edges_bytes = @max(wava_bytes, @max(inline_cap, 1) * fb_edge_bytes);
        const fb_max_batch = edges_bytes / fb_edge_bytes;
        var fallback = plan;
        fallback.tiles = 1;
        const costs_bytes: usize = if (shape.pins_device or pair_kernel.shapeOf(rate.n, fallback).pins_device) @max(launch_rows, fb_max_batch) * @sizeOf(u32) else 16;
        // Worst-case 100% non-closing tiles across the entire lane: 1 atomic count + 2 u32s (global tile, o0) per tile.
        const fail_meta_bytes: usize = (1 + total_rows * 2) * @sizeOf(u32);

        var in_buf: metal.Buffer = undefined;
        var q_buf: metal.Buffer = undefined;
        var idx_buf: metal.Buffer = undefined;
        var edges_buf: metal.Buffer = undefined;
        var costs_buf: metal.Buffer = undefined;
        var fail_meta_buf: metal.Buffer = undefined;

        var owns_bufs = true;
        var owns_fail_meta = false;
        var in_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (in_entry) |e| ctx.releasePooled(e);
        var q_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (q_entry) |e| ctx.releasePooled(e);
        var idx_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (idx_entry) |e| ctx.releasePooled(e);
        var edges_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (edges_entry) |e| ctx.releasePooled(e);
        var costs_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (costs_entry) |e| ctx.releasePooled(e);
        var fail_meta_entry: ?metal_ctx.PoolEntry = null;
        errdefer if (fail_meta_entry) |e| ctx.releasePooled(e);

        if (ring_slot) |slot| {
            owns_bufs = false;
            const need_in = @max(in_bytes, 16);
            if (slot.in_tiles.buf != null and slot.in_tiles.cap < need_in) {
                const old_buf = slot.in_tiles.buf.?;
                const old_cap = slot.in_tiles.cap;
                const new_buf = try ctx.allocTracked(need_in);
                const new_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, new_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = new_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else {
                    @memcpy(new_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(new_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
                ctx.releaseTracked(old_buf, old_cap);
                slot.in_tiles.buf = new_buf;
                slot.in_tiles.cap = need_in;
                in_buf = new_buf;
            } else {
                in_buf = try slot.in_tiles.ensure(ctx, in_bytes);
                const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else if (in_f32.ptr != tiles.ptr) {
                    @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
            }
            q_buf = try slot.out_q.ensure(ctx, q_bytes);
            idx_buf = try slot.out_idx.ensure(ctx, idx_bytes);
            edges_buf = try slot.temp_edges.ensure(ctx, edges_bytes);
            costs_buf = try slot.temp_costs.ensure(ctx, costs_bytes);
            fail_meta_buf = try slot.fail_meta.ensure(ctx, fail_meta_bytes);
        } else {
            in_entry = try ctx.acquirePooled(in_bytes);
            q_entry = try ctx.acquirePooled(q_bytes);
            idx_entry = try ctx.acquirePooled(idx_bytes);
            edges_entry = try ctx.acquirePooled(edges_bytes);
            costs_entry = try ctx.acquirePooled(costs_bytes);
            fail_meta_entry = try ctx.acquirePooled(fail_meta_bytes);
            owns_fail_meta = true;

            in_buf = in_entry.?.buf;
            q_buf = q_entry.?.buf;
            idx_buf = idx_entry.?.buf;
            edges_buf = edges_entry.?.buf;
            costs_buf = costs_entry.?.buf;
            fail_meta_buf = fail_meta_entry.?.buf;

            const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
            if (!pre_permuted) {
                var perm: [tile_len]usize = undefined;
                format.tensorCorePerm(&perm);
                var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                runChunks(pool, n_tiles, &gather, Permute.gather);
            } else {
                @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
            }
            if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
        }

        const fail_meta_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, fail_meta_buf.bytes()[0..fail_meta_bytes]));
        fail_meta_u32[0] = 0;
        const trace_on = timeline.enabled();

        const q_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, q_buf.bytes()[0..q_bytes]));
        const idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, idx_buf.bytes()[0..idx_bytes]));
        var search = Search{
            .ctx = ctx,
            .rate = rate,
            .n_tiles = n_tiles,
            .pair = true,
            .owns_bufs = owns_bufs,
            .in_entry = in_entry orelse undefined,
            .q_entry = q_entry orelse undefined,
            .idx_entry = idx_entry orelse undefined,
            .edges_entry = edges_entry orelse undefined,
            .costs_entry = costs_entry orelse undefined,
            .q_ptr = q_f32.ptr,
            .idx_ptr = idx_u16.ptr,
            .trace = if (trace_on) .{
                .enabled = true,
                .kernel = if (use_bp4) "pair1_fpwava_bp4_h16" else if (fp16) "pair1_fpwava_h16" else "pair1_fpwava",
                .fb_kernel = if (fp16) "pair1_fb128_h16" else "pair1_fb128",
                .dec = dec,
                .pin_pass = pin_pass,
                .tensors = tensors,
                .tiles = n_tiles,
            } else .{},
            .owns_fail_meta = owns_fail_meta,
            .fail_meta_entry = fail_meta_entry orelse undefined,
            .fail_meta_buf = fail_meta_buf,
            .fail_meta_ptr = fail_meta_u32.ptr,
            .fb_inline_cap = inline_cap,
            .fb_pipe = fb_pipe,
            .fb_threads = plan.threads,
            .fb_in_buf = in_buf,
            .fb_dq_buf = dq_buf,
            .fb_q_buf = q_buf,
            .fb_idx_buf = idx_buf,
            .fb_edges_buf = edges_buf,
            .fb_costs_buf = costs_buf,
            .fb_start = 0,
            .fb_rows = total_rows,
            .fb_max_batch = fb_max_batch,
            .fb_has_tile_base = true,
        };
        const indirect = try search.prepareIndirect(ring_slot);
        if (trace_on) search.trace.start_ns = timeline.nowNs();
        const pass = ctx.begin();
        // Order this lane after the previous command buffer on the Metal 4 queue.
        if (indirect != null and pass.isMetal4()) pass.waitFence(.{ .raw = null });
        pass.pipeline(pipe);
        var start: usize = 0;
        while (start < n_tiles) {
            const count = @min(max_batch, n_tiles - start);
            const rows = (count + group - 1) / group * group;
            if (start > 0 and !pass.isMetal4()) pass.memoryBarrier();
            pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
            pass.buffer(dq_buf, 0, 1);
            pass.buffer(q_buf, start * tile_len * @sizeOf(f32), 2);
            pass.buffer(idx_buf, start * pair_search.pairs * @sizeOf(u16), 3);
            pass.buffer(edges_buf, 0, 4);
            pass.buffer(costs_buf, 0, 5);
            pass.buffer(fail_meta_buf, 0, 6);
            const tile_base_u32: u32 = @intCast(start);
            pass.bytes(std.mem.asBytes(&tile_base_u32), 7);
            pass.dispatchGroups(.{ .x = rows / group }, .{ .x = plan.threads });
            start += count;
        }
        // Every launch appends global tile indices to the same lane-wide failure list.
        if (indirect) |fb| search.dispatchFallback(pass, fb);
        search.committed = pass.commitWithTiming(trace_on);
        return search;
    }

    fn submitPairBeam(
        allocator: std.mem.Allocator,
        ctx: *metal_ctx.Ctx,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        tiles: []const f32,
        pre_permuted: bool,
        beam: u32,
        ring_slot: ?*RingSlot,
        pin_pass: u32,
        tensors: u64,
    ) Error!Search {
        const is_warp = pair_kernel.warpBeamEligibleFor(rate.n, beam, dec);
        const pipe = try getPairBeamKernelFor(allocator, ctx, rate.n, beam, dec);
        const tg_threads: u32 = if (is_warp) pair_kernel.warp_beam_threads else pair_kernel.beam_threads;
        if (tg_threads > pipe.max_threads) return error.GeometryUnsupported;
        const dq_buf = if (!is_warp or pair_kernel.warpBeamUsesTable(rate, beam, dec))
            try cachedPairTable(allocator, ctx, rate, dec)
        else
            try dummyBuf(ctx);
        const sm = pair_kernel.beamSm(rate.n);
        const n_tiles: usize = tiles.len / tile_len;
        const group: usize = if (is_warp) pair_kernel.warpBeamTiles(beam) else 1;
        const total_rows = try paddedPairRows(n_tiles, group);
        const edge_elems: usize = if (is_warp) 128 * @as(usize, beam) else 128 * @as(usize, beam) + @as(usize, pair_kernel.beamTailLen(rate.n)) * @as(usize, sm);
        const par_elems: usize = 128 * @as(usize, beam);
        const word_bytes: usize = if (dec.window == .w18) @sizeOf(u32) else @sizeOf(u16);
        const per_tile_bytes = edge_elems * word_bytes + par_elems;
        const max_batch: usize = @max(group, @min(launch_tiles_cap, max_scratch_bytes / per_tile_bytes) / group * group);
        const launch_rows: usize = (@min(n_tiles, max_batch) + group - 1) / group * group;

        const in_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const q_bytes: usize = total_rows * tile_len * @sizeOf(f32);
        const idx_bytes: usize = total_rows * pair_search.pairs * @sizeOf(u16);
        const edges_bytes: usize = launch_rows * edge_elems * word_bytes;
        const costs_bytes: usize = launch_rows * par_elems;

        return dispatchPrepared(ctx, pool, rate, dec, if (is_warp) "pair1_wbeam" else "pair1_beam", pin_pass, tensors, pipe, dq_buf, tiles, n_tiles, total_rows, max_batch, group, tg_threads, pair_search.pairs, in_bytes, q_bytes, idx_bytes, edges_bytes, costs_bytes, pre_permuted, true, ring_slot);
    }

    fn dispatchPrepared(
        ctx: *metal_ctx.Ctx,
        pool: ?*Pool,
        rate: format.Rate,
        dec: format.Decode,
        kernel: []const u8,
        pin_pass: u32,
        tensors: u64,
        pipe: metal.Pipeline,
        dq_buf: metal.Buffer,
        tiles: []const f32,
        n_tiles: usize,
        total_rows: usize,
        max_batch: usize,
        group: usize,
        tg_threads: u32,
        idx_stride: usize,
        in_bytes: usize,
        q_bytes: usize,
        idx_bytes: usize,
        edges_bytes: usize,
        costs_bytes: usize,
        pre_permuted: bool,
        pair: bool,
        ring_slot: ?*RingSlot,
    ) Error!Search {
        var in_buf: metal.Buffer = undefined;
        var q_buf: metal.Buffer = undefined;
        var idx_buf: metal.Buffer = undefined;
        var edges_buf: metal.Buffer = undefined;
        var costs_buf: metal.Buffer = undefined;

        var owns_bufs = true;
        var in_entry: metal_ctx.PoolEntry = undefined;
        var q_entry: metal_ctx.PoolEntry = undefined;
        var idx_entry: metal_ctx.PoolEntry = undefined;
        var edges_entry: metal_ctx.PoolEntry = undefined;
        var costs_entry: metal_ctx.PoolEntry = undefined;

        if (ring_slot) |slot| {
            owns_bufs = false;
            // Fast zero-copy path: `tiles` may already point into `slot.in_tiles` when `pre_permuted` is true.
            // If `slot.in_tiles` must grow while `tiles` aliases it, allocate the larger buffer and copy
            // `tiles` before releasing the old buffer so we never dereference freed memory.
            const need_in = @max(in_bytes, 16);
            if (slot.in_tiles.buf != null and slot.in_tiles.cap < need_in) {
                const old_buf = slot.in_tiles.buf.?;
                const old_cap = slot.in_tiles.cap;
                const new_buf = try ctx.allocTracked(need_in);
                const new_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, new_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = new_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else {
                    @memcpy(new_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(new_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
                // Release the old buffer only after copying out of it (in case `tiles` aliases it).
                ctx.releaseTracked(old_buf, old_cap);
                slot.in_tiles.buf = new_buf;
                slot.in_tiles.cap = need_in;
                in_buf = new_buf;
            } else {
                in_buf = try slot.in_tiles.ensure(ctx, in_bytes);
                const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
                if (!pre_permuted) {
                    var perm: [tile_len]usize = undefined;
                    format.tensorCorePerm(&perm);
                    var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                    runChunks(pool, n_tiles, &gather, Permute.gather);
                } else if (in_f32.ptr != tiles.ptr) {
                    @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
                }
                if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
            }
            q_buf = try slot.out_q.ensure(ctx, q_bytes);
            idx_buf = try slot.out_idx.ensure(ctx, idx_bytes);
            edges_buf = try slot.temp_edges.ensure(ctx, edges_bytes);
            costs_buf = try slot.temp_costs.ensure(ctx, costs_bytes);
        } else {
            in_entry = try ctx.acquirePooled(in_bytes);
            errdefer ctx.releasePooled(in_entry);
            q_entry = try ctx.acquirePooled(q_bytes);
            errdefer ctx.releasePooled(q_entry);
            idx_entry = try ctx.acquirePooled(idx_bytes);
            errdefer ctx.releasePooled(idx_entry);
            edges_entry = try ctx.acquirePooled(edges_bytes);
            errdefer ctx.releasePooled(edges_entry);
            costs_entry = try ctx.acquirePooled(costs_bytes);
            errdefer ctx.releasePooled(costs_entry);

            in_buf = in_entry.buf;
            q_buf = q_entry.buf;
            idx_buf = idx_entry.buf;
            edges_buf = edges_entry.buf;
            costs_buf = costs_entry.buf;

            const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
            if (!pre_permuted) {
                var perm: [tile_len]usize = undefined;
                format.tensorCorePerm(&perm);
                var gather = Permute{ .src = tiles, .dst = in_f32[0 .. n_tiles * tile_len], .perm = &perm };
                runChunks(pool, n_tiles, &gather, Permute.gather);
            } else {
                @memcpy(in_f32[0 .. n_tiles * tile_len], tiles);
            }
            if (total_rows > n_tiles) @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
        }

        const trace_on = timeline.enabled();
        const start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
        const pass = ctx.begin();
        pass.pipeline(pipe);
        var start: usize = 0;
        while (start < n_tiles) {
            const count = @min(max_batch, n_tiles - start);
            const rows = (count + group - 1) / group * group;
            if (start > 0 and !pass.isMetal4()) pass.memoryBarrier();
            pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
            pass.buffer(dq_buf, 0, 1);
            pass.buffer(q_buf, start * tile_len * @sizeOf(f32), 2);
            pass.buffer(idx_buf, start * idx_stride * @sizeOf(u16), 3);
            pass.buffer(edges_buf, 0, 4);
            pass.buffer(costs_buf, 0, 5);
            pass.dispatchGroups(.{ .x = rows / group }, .{ .x = tg_threads });
            start += count;
        }
        const committed = pass.commitWithTiming(trace_on);
        const q_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, q_buf.bytes()[0..q_bytes]));
        const idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, idx_buf.bytes()[0..idx_bytes]));
        return .{
            .ctx = ctx,
            .rate = rate,
            .n_tiles = n_tiles,
            .pair = pair,
            .owns_bufs = owns_bufs,
            .in_entry = in_entry,
            .q_entry = q_entry,
            .idx_entry = idx_entry,
            .edges_entry = edges_entry,
            .costs_entry = costs_entry,
            .q_ptr = q_f32.ptr,
            .idx_ptr = idx_u16.ptr,
            .committed = committed,
            .trace = if (trace_on) .{
                .enabled = true,
                .start_ns = start_ns,
                .kernel = kernel,
                .fb_kernel = "",
                .dec = dec,
                .pin_pass = pin_pass,
                .tensors = tensors,
                .tiles = n_tiles,
            } else .{},
        };
    }

    fn bindFallback(self: *const Search, pass: metal.Pass, edges: metal.Buffer, base: usize) void {
        pass.buffer(self.fb_in_buf, self.fb_start * tile_len * @sizeOf(f32), 0);
        pass.buffer(self.fb_dq_buf, 0, 1);
        pass.buffer(self.fb_q_buf, self.fb_start * tile_len * @sizeOf(f32), 2);
        pass.buffer(self.fb_idx_buf, self.fb_start * self.fb_idx_stride * @sizeOf(u16), 3);
        pass.buffer(edges, 0, 4);
        pass.buffer(self.fb_costs_buf, 0, 5);
        pass.buffer(self.fail_meta_buf, 0, 6);
        if (self.fb_has_tile_base) {
            const fb_base_u32: u32 = @intCast(base);
            pass.bytes(std.mem.asBytes(&fb_base_u32), 7);
        }
    }

    const IndirectFb = struct { prep: metal.Pipeline, args: metal.Buffer };

    fn prepareIndirect(self: *Search, ring: ?*RingSlot) Error!?IndirectFb {
        if (self.fb_inline_cap == 0) return null;
        const name = "pair1_prep_fb_indirect";
        const prep = try self.ctx.getOrCompile(name, prep_fb_source, name, true);
        const args = if (ring) |slot| try slot.fb_indirect.ensure(self.ctx, 16) else blk: {
            self.fb_indirect_entry = try self.ctx.acquirePooled(16);
            break :blk self.fb_indirect_entry.?.buf;
        };
        return .{ .prep = prep, .args = args };
    }

    fn dispatchFallback(self: *const Search, pass: metal.Pass, fb: IndirectFb) void {
        // Queue.begin uses a serial Metal 4 encoder. Both dispatch methods insert
        // a device-visible dispatch barrier there, including before indirect reads.
        if (!pass.isMetal4()) pass.memoryBarrier();
        pass.pipeline(fb.prep);
        pass.buffer(self.fail_meta_buf, 0, 0);
        pass.buffer(fb.args, 0, 1);
        pass.constant(@as(u32, @intCast(self.fb_inline_cap)), 2);
        pass.constant(@as(u32, @intCast(self.fb_rows)), 3);
        pass.dispatchGroups(.{ .x = 1 }, .{ .x = 1 });
        if (!pass.isMetal4()) pass.memoryBarrier();
        pass.pipeline(self.fb_pipe.?);
        self.bindFallback(pass, self.fb_edges_buf, 0);
        pass.dispatchGroupsIndirect(fb.args, 0, .{ .x = self.fb_threads });
    }

    fn waitEval(self: *Search, pool: ?*Pool, want_idx: bool, want_recon: bool) Error!void {
        if (self.wait_error) |err| return err;
        _ = want_idx;
        _ = want_recon;
        self.finishEval(pool) catch |err| {
            self.wait_error = err;
            return err;
        };
    }

    fn finishEval(self: *Search, pool: ?*Pool) Error!void {
        const trace_on = self.trace.enabled;
        defer self.trace.enabled = false;
        const t0 = stages_mod.nowNs();
        if (self.committed) |c| {
            self.committed = null;
            const span = try waitCommittedSpan(c, trace_on, self.trace.start_ns);
            if (trace_on) self.trace.emit(self.rate, span, null, null);
        }
        if (self.fail_meta_ptr) |fm| {
            self.fail_meta_ptr = null;
            const tail = fallbackTail(fm[0], self.fb_rows, self.fb_inline_cap);
            const nfail = tail.end - tail.start;
            if (nfail > 0) {
                const pipeline = self.fb_pipe orelse return error.MetalCommand;
                const batch_lim = if (self.fb_max_batch > 0) self.fb_max_batch else nfail;
                const fb_edges_tiles = @min(nfail, batch_lim);
                var lazy_edges: ?metal_ctx.PoolEntry = null;
                defer if (lazy_edges) |le| self.ctx.releasePooled(le);
                const fb_edges_buf = if (self.fb_alloc_edges) blk: {
                    const le = try self.ctx.acquirePooled(fb_edges_tiles * self.fb_edge_bytes_per_tile);
                    lazy_edges = le;
                    break :blk le.buf;
                } else self.fb_edges_buf;
                const fb_start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
                const fb_pass = self.ctx.begin();
                if (self.fb_inline_cap > 0 and fb_pass.isMetal4()) fb_pass.waitFence(.{ .raw = null });
                fb_pass.pipeline(pipeline);
                var fb_off = tail.start;
                while (fb_off < tail.end) {
                    const fb_cnt = @min(batch_lim, tail.end - fb_off);
                    if (fb_off > tail.start and !fb_pass.isMetal4()) fb_pass.memoryBarrier();
                    self.bindFallback(fb_pass, fb_edges_buf, fb_off);
                    fb_pass.dispatchGroups(.{ .x = fb_cnt }, .{ .x = self.fb_threads });
                    fb_off += fb_cnt;
                }
                const fb_span = try waitCommittedSpan(fb_pass.commitWithTiming(trace_on), trace_on, fb_start_ns);
                if (trace_on) self.trace.emit(self.rate, fb_span, self.trace.fb_kernel, nfail);
            }
        }
        stages_mod.waitedSince(t0);
        // The pool may still run work started before the wait; unpacking needs it.
        if (pool) |p| p.wait();
    }

    pub fn collect(self: *Search, pool: ?*Pool, packed_out: ?[]u16, recon: ?[]f32) Error!void {
        if (packed_out) |p| if (p.len != self.n_tiles * self.rate.n) return error.ShapeMismatch;
        if (recon) |r| if (r.len != self.n_tiles * tile_len) return error.ShapeMismatch;
        var perm: [tile_len]usize = undefined;
        format.tensorCorePerm(&perm);
        var ks: [tile_len]u8 = undefined;
        if (packed_out != null) {
            for (&ks, 0..) |*k, i| k.* = @intCast(self.rate.freshBits(i));
        }
        try self.waitEval(pool, packed_out != null, recon != null);
        if (packed_out == null and recon == null) return;
        var unpack = Unpack{
            .rate = self.rate,
            .ks = &ks,
            .perm = &perm,
            .states = self.idx_ptr,
            .values = self.q_ptr,
            .packed_out = packed_out,
            .pair = self.pair,
            .recon = recon,
        };
        runChunks(pool, self.n_tiles, &unpack, Unpack.run);
    }

    pub fn deinit(self: *Search) void {
        if (self.committed) |c| {
            self.committed = null;
            c.wait() catch {};
        }
        if (self.fb_indirect_entry) |entry| {
            self.ctx.releasePooled(entry);
            self.fb_indirect_entry = null;
        }
        if (self.owns_fail_meta) {
            self.ctx.releasePooled(self.fail_meta_entry);
            self.owns_fail_meta = false;
        }
        if (self.owns_bufs) {
            self.ctx.releasePooled(self.costs_entry);
            self.ctx.releasePooled(self.edges_entry);
            self.ctx.releasePooled(self.idx_entry);
            self.ctx.releasePooled(self.q_entry);
            self.ctx.releasePooled(self.in_entry);
        }
    }
};

const Permute = struct {
    src: []const f32,
    dst: []f32,
    perm: *const [tile_len]usize,

    fn gather(self: *Permute, lo: usize, hi: usize) void {
        for (lo..hi) |ti| {
            const from = self.src[ti * tile_len ..][0..tile_len];
            for (self.dst[ti * tile_len ..][0..tile_len], self.perm) |*v, p| v.* = from[p];
        }
    }
};

const Unpack = struct {
    rate: format.Rate,
    ks: *const [tile_len]u8,
    perm: *const [tile_len]usize,
    states: [*]const u16,
    values: [*]const f32,
    packed_out: ?[]u16,
    recon: ?[]f32,
    pair: bool = false,

    fn run(self: *Unpack, lo: usize, hi: usize) void {
        const n = self.rate.n;
        for (lo..hi) |ti| {
            if (self.packed_out) |po| {
                var expanded: [tile_len]u16 = undefined;
                const states_ptr: *const [tile_len]u16 = if (self.pair) blk: {
                    var ks: [tile_len]u8 = undefined;
                    pair_search.expandScalar(self.rate, @ptrCast(self.states + ti * pair_search.pairs), &expanded, &ks);
                    break :blk &expanded;
                } else @ptrCast(self.states + ti * tile_len);
                encode.Encoder.packStates(self.rate, self.ks, states_ptr, po[ti * n ..][0..n]);
            }
            if (self.recon) |r| {
                const q = self.values + ti * tile_len;
                const dst = r[ti * tile_len ..][0..tile_len];
                for (self.perm, 0..) |p, i| dst[p] = q[i];
            }
        }
    }
};

const chunk_tiles = 64;

/// body(ctx, lo, hi) over `count` tiles in chunks of `chunk_tiles`, on the pool when there is one.
fn runChunks(pool: ?*Pool, count: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize, usize) void) void {
    const Wrap = struct {
        ctx: @TypeOf(ctx),
        count: usize,
        fn one(self: *const @This(), c: usize) void {
            body(self.ctx, c * chunk_tiles, @min(self.count, (c + 1) * chunk_tiles));
        }
    };
    const w = Wrap{ .ctx = ctx, .count = count };
    const chunks = (count + chunk_tiles - 1) / chunk_tiles;
    if (pool) |p| p.run(chunks, &w, Wrap.one) else for (0..chunks) |c| w.one(c);
}

fn maxProbeTiles(raw_tiles: usize, tile_group: usize) usize {
    return raw_tiles + tile_group - 1;
}

fn sampleTilesTc(allocator: std.mem.Allocator, inner: []const f32, rows: usize, cols: usize, perm: *const [tile_len]usize, include_extreme: bool) ![]f32 {
    const coords = try quantize.sampleScaleTileCoords(allocator, inner, rows, cols, include_extreme);
    defer allocator.free(coords);
    const out = try allocator.alloc(f32, coords.len * tile_len);
    for (coords, 0..) |coord, ti| {
        const r0 = coord.tk * 16;
        const c0 = coord.tn * 16;
        const dst = out[ti * tile_len ..][0..tile_len];
        for (dst, perm) |*v, pm| v.* = inner[(r0 + (pm >> 4)) * cols + c0 + (pm & 15)];
    }
    return out;
}

/// One global scale per tensor for several same-shaped tensors (`quantize.globalScale` on each): every
/// golden-section probe of all tensors is one search launch, and each tensor walks the probes it would alone.
pub fn globalScaleBatch(
    allocator: std.mem.Allocator,
    pool: ?*Pool,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
    inners: []const []const f32,
    rows: usize,
    cols: usize,
    out: []f32,
) Error!void {
    return scaleBatch(allocator, pool, rate, dec, pin_pass, inners, rows, cols, out, null);
}

fn waitProbe(pending: metal.Committed, tail: ?*Overlap, trace_on: bool, trace_start_ns: u64) Error![2]u64 {
    if (tail) |prev| {
        prev.advance() catch |err| {
            pending.wait() catch {};
            return err;
        };
    }
    const t0 = stages_mod.nowNs();
    const span = try waitCommittedSpan(pending, trace_on, trace_start_ns);
    stages_mod.waitedSince(t0);
    return span;
}

fn selectCoarseScaleIndex(scores: []const f64, count: usize, b: usize) usize {
    var best_c: usize = 0;
    var best_mse = scores[b];
    for (1..quantize.g_scale_coarse_count) |gi| {
        const mse = scores[gi * count + b];
        if (quantize.isBetterFinite(mse, best_mse)) {
            best_mse = mse;
            best_c = gi;
        }
    }
    return best_c;
}

fn acceptScaleVertices(out: []f32, best: []const f64, vertices: []const f32, measured: []const f64) void {
    for (out, best, vertices, measured) |*g, mse, vertex, score| {
        if (quantize.isBetterOrEqFinite(score, mse)) g.* = vertex;
    }
}

fn scaleBatch(
    allocator: std.mem.Allocator,
    pool: ?*Pool,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
    inners: []const []const f32,
    rows: usize,
    cols: usize,
    out: []f32,
    overlap: ?*Overlap,
) Error!void {
    if (rows == 0 or cols == 0) return error.EmptyTensor;
    if (rows % 128 != 0 or cols % 128 != 0) return error.GeometryUnsupported;
    if (out.len != inners.len) return error.ShapeMismatch;
    for (inners) |inner| if (inner.len != rows * cols) return error.ShapeMismatch;
    try validateSearch(rate, dec);
    const count = inners.len;
    if (count == 0) return;

    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    var inv_perm: [tile_len]usize = undefined;
    for (perm, 0..) |p, j| inv_perm[p] = j;

    const use_v2 = quantize.gScaleV2Enabled();
    const samples = try allocator.alloc([]f32, count);
    defer allocator.free(samples);
    var made: usize = 0;
    defer for (samples[0..made]) |sm| allocator.free(sm);
    while (made < count) : (made += 1) samples[made] = try sampleTilesTc(allocator, inners[made], rows, cols, &perm, use_v2);
    const per = samples[0].len;
    const n_sample = per / tile_len;
    const n_sub = (n_sample + 2) / 3;
    const per_sub = n_sub * tile_len;
    const ctx = try metal_ctx.default();
    var ring: RingSlot = .{};
    defer ring.deinit(ctx);
    // Fast scale can select a wider or non-power-of-two group (up to device_threads / 32)
    // than the traceback kernel. Reserve `raw + tile_group - 1` so `roundUp(n_tiles, group)`
    // never triggers a `ring.in_tiles.ensure` reallocation while `scaled` is borrowed.
    const tile_group = @max(pairTileGroup(rate, dec), device_threads / 32);
    const raw_probe_tiles = if (use_v2)
        @max(quantize.g_scale_coarse_count * count * n_sub, quantize.g_scale_fine_count * count * n_sample)
    else
        2 * count * n_sample;
    const max_probe_tiles = maxProbeTiles(raw_probe_tiles, tile_group);
    const max_probes = if (use_v2) quantize.g_scale_coarse_count * count else 2 * count;
    _ = try ring.in_tiles.ensure(ctx, max_probe_tiles * tile_len * @sizeOf(f32));
    const scaled_all = ring.in_tiles.slice(f32, max_probe_tiles * tile_len);
    const scaled = scaled_all[0 .. raw_probe_tiles * tile_len];
    const scores = try allocator.alloc(f64, max_probes);
    defer allocator.free(scores);

    const Probe = struct {
        fn run(
            a: std.mem.Allocator,
            pl: ?*Pool,
            r: format.Rate,
            d: format.Decode,
            pp: u32,
            sm: []const []f32,
            gs: []const f32,
            scl: []f32,
            sc: []f64,
            inv_p: *const [tile_len]usize,
            n_samp: usize,
            slot: *RingSlot,
            tail: ?*Overlap,
        ) Error!void {
            const cnt = sm.len;
            const n_probes = gs.len;
            const n = sm[0].len;
            const ScaleJob = struct {
                sm: []const []f32,
                gs: []const f32,
                scl: []f32,
                cnt: usize,
                n: usize,
                fn work(self: *const @This(), p_idx: usize) void {
                    const sample = self.sm[p_idx % self.cnt];
                    const g = self.gs[p_idx];
                    quantize.scaleInto(self.scl[p_idx * self.n ..][0..self.n], sample, g);
                }
            };
            const scale_job = ScaleJob{ .sm = sm, .gs = gs, .scl = scl, .cnt = cnt, .n = n };
            runParallel(pl, n_probes, &scale_job, ScaleJob.work);
            if (d.codebook == .pair1 and d.window.effectiveForRate(r) == .w18 and activePairBeam(r.n) == 0 and pairWavaFor(r, d, pp) > 0 and pair_plan_override == null and pairUseFastScale(pp) and pairUseW18Sphere(r, d)) {
                const eff_dec = d.effectiveForRate(r);
                const mctx = try metal_ctx.default();
                const tg_threads = pair_kernel.w18SphereThreads(r.n);
                const pipe = try getPairW18SphereScaleKernel(a, mctx, r.n, eff_dec);
                if (tg_threads <= pipe.max_threads) {
                    const dummy = try dummyBuf(mctx);
                    const tables = try getW18SphereTables(a, mctx, r, eff_dec);
                    const lut_buf = try cachedPairTable(a, mctx, r, eff_dec);
                    const n_tiles: usize = n_probes * n_samp;
                    const max_batch: usize = launch_tiles_cap;
                    const in_bytes: usize = n_tiles * tile_len * @sizeOf(f32);
                    const in_buf = try slot.in_tiles.ensure(mctx, in_bytes);
                    const sse_bytes: usize = n_tiles * @sizeOf(f32);
                    const sse_buf = try slot.out_q.ensure(mctx, sse_bytes);

                    const trace_on = timeline.enabled();
                    const trace_start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
                    const pass = mctx.begin();
                    pass.pipeline(pipe);
                    var start: usize = 0;
                    while (start < n_tiles) {
                        const count_b = @min(max_batch, n_tiles - start);
                        if (start > 0 and !pass.isMetal4()) pass.memoryBarrier();
                        pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
                        pass.buffer(tables.grid_buf, 0, 1);
                        pass.buffer(sse_buf, start * @sizeOf(f32), 2);
                        pass.buffer(dummy, 0, 3);
                        pass.buffer(dummy, 0, 4);
                        pass.buffer(lut_buf, 0, 5);
                        pass.dispatchGroups(.{ .x = count_b }, .{ .x = tg_threads });
                        start += count_b;
                    }
                    const span = try waitProbe(pass.commitWithTiming(trace_on), tail, trace_on, trace_start_ns);
                    if (trace_on) emitBentoSearch(r, d, "pair1_w18_sphere_scale", span, cnt, n_tiles, pp);

                    const tile_sse: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, sse_buf.bytes()[0..sse_bytes]));
                    for (0..n_probes) |p_idx| {
                        const g = @as(f64, gs[p_idx]);
                        const base_tile = p_idx * n_samp;
                        var sse: f64 = 0;
                        for (tile_sse[base_tile .. base_tile + n_samp]) |v| sse += @as(f64, v);
                        sc[p_idx] = sse / (g * g * @as(f64, @floatFromInt(n_samp * tile_len)));
                    }
                    return;
                }
            }
            if (d.codebook == .pair1 and d.window.effectiveForRate(r) == .w16 and !d.needsDensePair(r) and activePairBeam(r.n) == 0 and pairUseFastScale(pp)) {
                const mctx = try metal_ctx.default();
                const use_sphere = pair_plan_override == null and pairUseSphere(r.n);
                var plan = pairPlan(r.n);
                if (!use_sphere and !pair_kernel.isValidPlan(r.n, plan)) return error.GeometryUnsupported;
                var pipe = if (use_sphere)
                    try getPairSphereScaleKernel(a, mctx, r.n)
                else
                    try getPairScaleKernel(a, mctx, r.n, plan, 128);
                const tg_threads: u32 = if (use_sphere) blk: {
                    if (pair_kernel.sphere_threads > pipe.max_threads) return error.GeometryUnsupported;
                    break :blk pair_kernel.sphere_threads;
                } else blk: {
                    if (plan.threads > pipe.max_threads) {
                        const pmax: u32 = @intCast(@min(pipe.max_threads, device_threads));
                        while (plan.threads > pmax and plan.threads / 2 >= 32 * plan.tiles) plan.threads /= 2;
                        if (plan.threads > pmax or !pair_kernel.isValidPlan(r.n, plan)) return error.GeometryUnsupported;
                        pipe = try getPairScaleKernel(a, mctx, r.n, plan, 128);
                    }
                    break :blk plan.threads;
                };
                const dummy = try dummyBuf(mctx);
                const n_tiles: usize = n_probes * n_samp;
                const group: usize = if (use_sphere) pair_kernel.sphere_tiles_tg else plan.tiles;
                const total_rows: usize = (n_tiles + group - 1) / group * group;
                const max_batch: usize = @max(group, launch_tiles_cap / group * group);
                const launch_rows: usize = (@min(n_tiles, max_batch) + group - 1) / group * group;

                var buf1: metal.Buffer = dummy;
                var buf5: metal.Buffer = dummy;
                if (use_sphere) {
                    const tables = try getSphereTables(a, mctx, r);
                    buf1 = tables.lookup;
                    buf5 = tables.radial_bounds;
                } else {
                    const shape = pair_kernel.shapeOf(r.n, plan);
                    buf1 = if (plan.table_rows > 0) try pairTable(a, mctx, r) else dummy;
                    buf5 = if (shape.pins_device) try slot.temp_costs.ensure(mctx, launch_rows * @sizeOf(u32)) else dummy;
                }

                const in_bytes: usize = total_rows * tile_len * @sizeOf(f32);
                const in_buf = try slot.in_tiles.ensure(mctx, in_bytes);
                if (total_rows > n_tiles) {
                    const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
                    @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
                }
                const sse_bytes: usize = total_rows * @sizeOf(f32);
                const sse_buf = try slot.out_q.ensure(mctx, sse_bytes);

                const trace_on = timeline.enabled();
                const trace_start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
                const pass = mctx.begin();
                pass.pipeline(pipe);
                var start: usize = 0;
                while (start < n_tiles) {
                    const count_b = @min(max_batch, n_tiles - start);
                    const rows_b = (count_b + group - 1) / group * group;
                    if (start > 0 and !pass.isMetal4()) pass.memoryBarrier();
                    pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
                    pass.buffer(buf1, 0, 1);
                    pass.buffer(sse_buf, start * @sizeOf(f32), 2);
                    pass.buffer(dummy, 0, 3);
                    pass.buffer(dummy, 0, 4);
                    pass.buffer(buf5, 0, 5);
                    pass.dispatchGroups(.{ .x = rows_b / group }, .{ .x = tg_threads });
                    start += count_b;
                }
                const span = try waitProbe(pass.commitWithTiming(trace_on), tail, trace_on, trace_start_ns);
                if (trace_on) emitBentoSearch(r, d, if (use_sphere) "pair1_sphere_scale" else "pair1_scale", span, cnt, n_tiles, pp);

                const tile_sse: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, sse_buf.bytes()[0..sse_bytes]));
                for (0..n_probes) |p_idx| {
                    const g = @as(f64, gs[p_idx]);
                    const base_tile = p_idx * n_samp;
                    var sse: f64 = 0;
                    for (tile_sse[base_tile .. base_tile + n_samp]) |v| sse += @as(f64, v);
                    sc[p_idx] = sse / (g * g * @as(f64, @floatFromInt(n_samp * tile_len)));
                }
                return;
            }
            if (d.codebook == .spec1 and spec1UseFastScale(r, d, pp)) {
                const hm = (encode.Code.of(d, r) orelse return error.CodebookUnsupported).hash_mask;
                const mctx = try metal_ctx.default();
                var use_pull = spec1UsePull(r, d);
                var plan = spec1_kernel.planFor(r, d.window, device_threads);
                var pipe: metal.Pipeline = undefined;
                if (use_pull) {
                    pipe = try getSpec1PullScaleKernel(a, mctx, r, d.window);
                    if (spec1_kernel.pullThreads(r, d.window) > pipe.max_threads) {
                        use_pull = false;
                    }
                }
                if (!use_pull) {
                    if (!spec1_kernel.isValidPlan(r, d.window, plan)) return error.GeometryUnsupported;
                    pipe = try getSpec1ScaleKernel(a, mctx, r, d.window, hm, plan);
                    if (plan.threads > pipe.max_threads) {
                        const pmax: u32 = @intCast(@min(pipe.max_threads, device_threads));
                        plan = spec1_kernel.planFor(r, d.window, pmax);
                        if (!spec1_kernel.isValidPlan(r, d.window, plan)) return error.GeometryUnsupported;
                        pipe = try getSpec1ScaleKernel(a, mctx, r, d.window, hm, plan);
                    }
                }
                const tg_threads: u32 = if (use_pull) spec1_kernel.pullThreads(r, d.window) else plan.threads;
                const dummy = try dummyBuf(mctx);
                const n_tiles: usize = n_probes * n_samp;
                const group: usize = if (use_pull) spec1_kernel.pullTilesPerTg(r, d.window) else plan.tiles;
                const total_rows: usize = (n_tiles + group - 1) / group * group;
                const per_tile_costs: usize = if (!use_pull and plan.cost_mode == .global)
                    2 * @as(usize, spec1_kernel.shapeOf(r, d.window, plan).cost_stride) * @sizeOf(u16)
                else
                    1;
                const max_batch: usize = @max(group, @min(launch_tiles_cap, max_scratch_bytes / per_tile_costs) / group * group);
                const launch_rows: usize = (@min(n_tiles, max_batch) + group - 1) / group * group;

                var buf1 = dummy;
                var costs_buf = dummy;
                if (use_pull) {
                    const pull_bufs = try getSpec1PullTables(a, mctx, r, d.window, hm);
                    buf1 = pull_bufs.sorted;
                    costs_buf = pull_bufs.bin_meta;
                } else {
                    if (spec1_kernel.planNeedsDecodeTable(plan)) {
                        buf1 = try decodeTable(a, mctx, .{ .hash_mask = hm }, d.window);
                    }
                    const shape = spec1_kernel.shapeOf(r, d.window, plan);
                    if (plan.cost_mode == .global or shape.meta_device) {
                        const costs_bytes = spec1_kernel.tempCostsBytes(shape, plan, launch_rows);
                        costs_buf = try slot.temp_costs.ensure(mctx, costs_bytes);
                    }
                }

                const in_bytes: usize = total_rows * tile_len * @sizeOf(f32);
                const in_buf = try slot.in_tiles.ensure(mctx, in_bytes);
                if (total_rows > n_tiles) {
                    const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_buf.bytes()[0..in_bytes]));
                    @memset(in_f32[n_tiles * tile_len .. total_rows * tile_len], 0);
                }
                const sse_bytes: usize = total_rows * @sizeOf(f32);
                const sse_buf = try slot.out_q.ensure(mctx, sse_bytes);

                const trace_on = timeline.enabled();
                const trace_start_ns: u64 = if (trace_on) timeline.nowNs() else 0;
                const pass = mctx.begin();
                pass.pipeline(pipe);
                var start: usize = 0;
                while (start < n_tiles) {
                    const count_b = @min(max_batch, n_tiles - start);
                    const rows_b = (count_b + group - 1) / group * group;
                    if (start > 0 and !pass.isMetal4()) pass.memoryBarrier();
                    pass.buffer(in_buf, start * tile_len * @sizeOf(f32), 0);
                    pass.buffer(buf1, 0, 1);
                    pass.buffer(sse_buf, start * @sizeOf(f32), 2);
                    pass.buffer(dummy, 0, 3);
                    pass.buffer(dummy, 0, 4);
                    pass.buffer(costs_buf, 0, 5);
                    pass.dispatchGroups(.{ .x = rows_b / group }, .{ .x = tg_threads });
                    start += count_b;
                }
                const span = try waitProbe(pass.commitWithTiming(trace_on), tail, trace_on, trace_start_ns);
                if (trace_on) emitBentoSearch(r, d, if (use_pull) "spec1_pull_scale" else "spec1_scale", span, cnt, n_tiles, pp);

                const tile_sse: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, sse_buf.bytes()[0..sse_bytes]));
                for (0..n_probes) |p_idx| {
                    const g = @as(f64, gs[p_idx]);
                    const base_tile = p_idx * n_samp;
                    var sse: f64 = 0;
                    for (tile_sse[base_tile .. base_tile + n_samp]) |v| sse += @as(f64, v);
                    sc[p_idx] = sse / (g * g * @as(f64, @floatFromInt(n_samp * tile_len)));
                }
                return;
            }
            var search = try Search.submitRawTensors(a, pl, r, d, scl[0 .. n_probes * n], false, true, true, pp, device_threads, slot, cnt);
            defer search.deinit();
            if (tail) |prev| try prev.advance();
            try search.waitEval(pl, false, true);
            const ScoreJob = struct {
                sm: []const []f32,
                gs: []const f32,
                q_ptr: [*]const f32,
                inv_p: *const [tile_len]usize,
                sc: []f64,
                cnt: usize,
                n_samp: usize,
                fn work(self: *const @This(), p_idx: usize) void {
                    const sample = self.sm[p_idx % self.cnt];
                    const g = self.gs[p_idx];
                    const base_tile = p_idx * self.n_samp;
                    var sse: f64 = 0;
                    for (0..self.n_samp) |ti| {
                        const qt = self.q_ptr + (base_tile + ti) * tile_len;
                        const st_tile = sample[ti * tile_len ..][0..tile_len];
                        var t_sse: f64 = 0;
                        for (self.inv_p) |j| {
                            const dd = qt[j] / g - st_tile[j];
                            t_sse += @as(f64, dd * dd);
                        }
                        sse += t_sse;
                    }
                    self.sc[p_idx] = sse / @as(f64, @floatFromInt(self.n_samp * tile_len));
                }
            };
            const score_job = ScoreJob{
                .sm = sm,
                .gs = gs,
                .q_ptr = search.q_ptr,
                .inv_p = inv_p,
                .sc = sc,
                .cnt = cnt,
                .n_samp = n_samp,
            };
            runParallel(pl, n_probes, &score_job, ScoreJob.work);
        }
    };

    if (use_v2) {
        const sub_samples = try allocator.alloc([]f32, count);
        defer allocator.free(sub_samples);
        var sub_made: usize = 0;
        defer for (sub_samples[0..sub_made]) |sm| allocator.free(sm);
        while (sub_made < count) : (sub_made += 1) {
            const sub = try allocator.alloc(f32, per_sub);
            sub_samples[sub_made] = sub;
            const full = samples[sub_made];
            for (0..n_sub) |si| {
                @memcpy(sub[si * tile_len ..][0..tile_len], full[si * 3 * tile_len ..][0..tile_len]);
            }
        }
        const probes = try allocator.alloc(f32, max_probes);
        defer allocator.free(probes);
        // Stage 1: batched 10-point coarse grid across [0.1..1.9] on ::3 tile subsample (1 GPU sync).
        for (quantize.g_scale_coarse_grid, 0..) |g, gi| {
            @memset(probes[gi * count ..][0..count], g);
        }
        const s1_len = quantize.g_scale_coarse_count * count * per_sub;
        try Probe.run(allocator, pool, rate, dec, pin_pass, sub_samples, probes[0 .. quantize.g_scale_coarse_count * count], scaled[0..s1_len], scores[0 .. quantize.g_scale_coarse_count * count], &inv_perm, n_sub, &ring, overlap);
        const fines = try allocator.alloc([quantize.g_scale_fine_count]f32, count);
        defer allocator.free(fines);
        for (0..count) |b| {
            const best_c = selectCoarseScaleIndex(scores, count, b);
            fines[b] = quantize.gScaleFineGrid(quantize.g_scale_coarse_grid[best_c]);
            for (0..quantize.g_scale_fine_count) |fi| {
                probes[fi * count + b] = fines[b][fi];
            }
        }
        // Stage 2: batched 5-point fine grid (step = 0.075) around each tensor's coarse argmin on full sample (1 GPU sync).
        const s2_probes = quantize.g_scale_fine_count * count;
        const s2_len = s2_probes * per;
        try Probe.run(allocator, pool, rate, dec, pin_pass, samples, probes[0..s2_probes], scaled[0..s2_len], scores[0..s2_probes], &inv_perm, n_sample, &ring, overlap);
        var verify = false;
        for (0..count) |b| {
            var ys: [quantize.g_scale_fine_count]f64 = undefined;
            for (0..quantize.g_scale_fine_count) |fi| ys[fi] = scores[fi * count + b];
            const best = quantize.argminFinite(&ys);
            out[b] = fines[b][best];
            scores[b] = ys[best];
            probes[b] = quantize.gScaleParabolicFit(fines[b], ys);
            verify = verify or probes[b] != out[b];
        }
        if (verify) {
            const measured = scores[count .. 2 * count];
            try Probe.run(allocator, pool, rate, dec, pin_pass, samples, probes[0..count], scaled[0 .. count * per], measured, &inv_perm, n_sample, &ring, overlap);
            acceptScaleVertices(out, scores[0..count], probes[0..count], measured);
        }
        return;
    }

    const bracket = quantize.gScaleBracket(dec.codebook);
    const steps = scaleSteps(bracket);
    const states = try allocator.alloc(ScaleState, count);
    defer allocator.free(states);
    @memset(states, ScaleState.init(bracket));
    const probes = try allocator.alloc(f32, 2 * count);
    defer allocator.free(probes);
    // Batch both independent initial golden-section probes (x1, x2) into a single GPU launch.
    for (states, 0..) |st_, b| {
        probes[b] = st_.x1;
        probes[count + b] = st_.x2;
    }
    try Probe.run(allocator, pool, rate, dec, pin_pass, samples, probes[0 .. 2 * count], scaled, scores[0 .. 2 * count], &inv_perm, n_sample, &ring, overlap);
    for (states, 0..) |*st_, b| {
        st_.f1 = scores[b];
        st_.f2 = scores[count + b];
    }
    for (0..steps) |step| {
        const last = step + 1 == steps;
        for (states, probes[0..count]) |*state, *probe| {
            if (state.narrow(last)) |next| probe.* = next;
        }
        if (last) {
            // Only the midpoint survives. Still service the previous bank's pending lane.
            if (overlap) |prev| try prev.advance();
            break;
        }
        try Probe.run(allocator, pool, rate, dec, pin_pass, samples, probes[0..count], scaled[0 .. count * per], scores[0..count], &inv_perm, n_sample, &ring, overlap);
        for (states, scores[0..count], probes[0..count]) |*state, score, probe| state.rotate(probe, score);
    }
    for (states, out) |st_, *o| o.* = (st_.a + st_.b) / 2.0;
}

const scale_ratio64 = 2.0 - (1.0 + @sqrt(@as(f64, 5.0))) / 2.0;
const scale_ratio: f32 = @floatCast(scale_ratio64);

fn scaleSteps(bracket: [2]f32) usize {
    var width: f64 = bracket[1] - bracket[0];
    var steps: usize = 0;
    while (width > 0.03 and steps < 8) : (steps += 1) width *= 1.0 - scale_ratio64;
    return steps;
}

const ScaleState = struct {
    a: f32,
    b: f32,
    x1: f32,
    x2: f32,
    f1: f64 = 0,
    f2: f64 = 0,

    fn init(bracket: [2]f32) ScaleState {
        const a, const b = bracket;
        return .{ .a = a, .b = b, .x1 = a + scale_ratio * (b - a), .x2 = b - scale_ratio * (b - a) };
    }

    fn narrow(self: *ScaleState, last: bool) ?f32 {
        const left = self.f1 < self.f2;
        if (left) self.b = self.x2 else self.a = self.x1;
        if (last) return null;
        const delta = scale_ratio * (self.b - self.a);
        return if (left) self.a + delta else self.b - delta;
    }

    fn rotate(self: *ScaleState, probe: f32, score: f64) void {
        if (self.f1 < self.f2) {
            self.x2 = self.x1;
            self.f2 = self.f1;
            self.x1 = probe;
            self.f1 = score;
        } else {
            self.x1 = self.x2;
            self.f1 = self.f2;
            self.x2 = probe;
            self.f2 = score;
        }
    }
};

const LdlqStep = struct { i: usize, chunk: usize, bi: usize, bj: usize, height: usize, tk: usize, last_in_chunk: bool };

fn ldlqSteps(allocator: std.mem.Allocator, rows: usize) ![]LdlqStep {
    var list: std.ArrayList(LdlqStep) = .empty;
    errdefer list.deinit(allocator);
    var j = rows;
    while (j > 0) {
        const i = j -| 128;
        const chunk = j - i;
        var bj = chunk;
        while (bj > 0) : (bj -= 16) {
            const bi = bj -| 16;
            try list.append(allocator, .{ .i = i, .chunk = chunk, .bi = bi, .bj = bj, .height = bj - bi, .tk = (i + bi) / 16, .last_in_chunk = bi == 0 });
        }
        j = i;
    }
    return list.toOwnedSlice(allocator);
}

// ReleaseFast bento uses the process C allocator. Never retain a caller's
// arena or diagnostic allocator across batches. Only idle slabs occupy slots.
fn SlabPool(comptime T: type, comptime capacity: usize, comptime max_bytes: usize) type {
    return struct {
        allocator: std.mem.Allocator = std.heap.c_allocator,
        mutex: std.c.pthread_mutex_t = .{},
        slots: [capacity][]T = @splat(&.{}),

        fn accepts(self: *@This(), a: std.mem.Allocator) bool {
            return a.vtable == self.allocator.vtable and (a.vtable == std.heap.c_allocator.vtable or a.ptr == self.allocator.ptr);
        }

        fn take(self: *@This(), a: std.mem.Allocator, len: usize) ![]T {
            if (self.accepts(a)) {
                _ = std.c.pthread_mutex_lock(&self.mutex);
                defer _ = std.c.pthread_mutex_unlock(&self.mutex);
                for (&self.slots) |*slot| {
                    if (slot.len >= len) {
                        const buf = slot.*;
                        slot.* = &.{};
                        return buf;
                    }
                }
            }
            return a.alloc(T, len);
        }

        fn put(self: *@This(), a: std.mem.Allocator, buf: []T) void {
            var discard = buf;
            if (self.accepts(a) and buf.len <= max_bytes / @sizeOf(T)) {
                _ = std.c.pthread_mutex_lock(&self.mutex);
                defer _ = std.c.pthread_mutex_unlock(&self.mutex);
                var smallest = &self.slots[0];
                for (&self.slots) |*slot| {
                    if (slot.len < smallest.len) smallest = slot;
                }
                if (smallest.len < buf.len) std.mem.swap([]T, smallest, &discard);
            }
            a.free(discard);
        }

        fn deinit(self: *@This()) void {
            for (self.slots) |buf| self.allocator.free(buf);
        }
    };
}

// A 16-expert gate/up batch can have 32 distinct factors. Rotation leases
// peak at the concurrent worker count, feedback leases at the tensor count.
var rotation_slabs: SlabPool(f64, 32, 128 << 20) = .{};
var feedback_slabs: SlabPool(f32, 32, 64 << 20) = .{};

const Ldlq = struct {
    allocator: std.mem.Allocator,
    slab: []f32,
    rows: usize,
    cols: usize,
    inner: []const f32,
    l: []const f32,
    rec: []f32,
    prod: []f32,
    comp: []f32,
    err_blk: []f32,
    defer_err_blk: []f32,
    l_blk: []f32,
    defer_next: usize = 0,
    defer_end: usize = 0,
    defer_rows: usize = 0,
    defer_chunk: usize = 0,
    defer_i: usize = 0,

    fn init(allocator: std.mem.Allocator, inner: []const f32, l: []const f32, rows: usize, cols: usize) !Ldlq {
        if (rows == 0 or cols == 0) return error.EmptyTensor;
        if (rows % 16 != 0 or cols % 16 != 0) return error.GeometryUnsupported;
        if (inner.len != (std.math.mul(usize, rows, cols) catch return error.ShapeMismatch) or
            l.len != (std.math.mul(usize, rows, rows) catch return error.ShapeMismatch)) return error.ShapeMismatch;
        // Unpack overwrites each row before use. Only errors survive the chunk boundary.
        const block = ldlq_chunk * cols;
        const len = rows * cols + 3 * block + 16 * cols + rows * ldlq_chunk;
        const slab = try feedback_slabs.take(allocator, len);
        var rest = slab[0..len];
        return .{
            .allocator = allocator,
            .slab = slab,
            .rows = rows,
            .cols = cols,
            .inner = inner,
            .l = l,
            .prod = cut(&rest, rows * cols),
            .rec = cut(&rest, block),
            .comp = cut(&rest, 16 * cols),
            .err_blk = cut(&rest, block),
            .defer_err_blk = cut(&rest, block),
            .l_blk = rest,
        };
    }

    fn cut(rest: *[]f32, len: usize) []f32 {
        const prefix = rest.*[0..len];
        rest.* = rest.*[len..];
        return prefix;
    }

    fn deinit(self: *Ldlq) void {
        feedback_slabs.put(self.allocator, self.slab);
    }

    // The bottom chunk has no predecessors. First-touch the remaining product
    // rows on feed workers as they become live instead of clearing a bank at launch.
    fn loadProduct(self: *Ldlq, step: LdlqStep) void {
        const start = (step.i + step.bi) * self.cols;
        if (step.i + step.chunk == self.rows) {
            @memset(self.comp, 0);
        } else {
            @memcpy(self.comp, self.prod[start..][0..self.comp.len]);
        }
    }

    fn cacheError(self: *Ldlq, i: usize, m: usize) void {
        const off = m * self.cols;
        subRowVec(self.err_blk[off..][0 .. ldlq_feedback_rows * self.cols], self.inner[i * self.cols + off ..], self.rec[off..]);
    }

    fn finishErrors(self: *Ldlq, i: usize) void {
        // prepare already cached the other seven blocks. Keep deferred readers
        // on the finished chunk while prepare fills the next.
        self.cacheError(i, 0);
        std.mem.swap([]f32, &self.err_blk, &self.defer_err_blk);
    }

    fn prepare(self: *Ldlq, step: LdlqStep, tiles_out: []f32) void {
        const cols = self.cols;
        const rows = self.rows;
        const i = step.i;
        const height = step.height;
        const comp = self.comp;
        self.loadProduct(step);
        const width = step.chunk - step.bj;
        if (width != 0) {
            const err = self.err_blk[step.bj * cols .. step.chunk * cols];
            self.cacheError(i, step.bj);
            var lt: [16 * ldlq_chunk]f32 = undefined;
            transposeBlock(lt[0 .. height * width], self.l[(i + step.bj) * rows + i + step.bi ..], rows, height, width);
            feedbackUpdate(comp, cols, err, lt[0 .. height * width], width);
        }
        for (0..height) |r| addRowVec(comp[r * cols ..][0..cols], self.inner[(i + step.bi + r) * cols ..][0..cols]);
        gatherFeedback(tiles_out, comp, cols);
    }

    fn prepareBlas(self: *Ldlq, step: LdlqStep, tiles_out: []f32) void {
        const cols = self.cols;
        const rows = self.rows;
        const i = step.i;
        const height = step.height;
        const comp = self.comp;
        self.loadProduct(step);
        if (step.bj < step.chunk) {
            self.cacheError(i, step.bj);
            const k_len = step.chunk - step.bj;
            if (comptime builtin.os.tag == .macos) {
                cblas_sgemm(
                    cblas_row_major,
                    cblas_trans,
                    cblas_no_trans,
                    @intCast(height),
                    @intCast(cols),
                    @intCast(k_len),
                    1.0,
                    self.l.ptr + (i + step.bj) * rows + i + step.bi,
                    @intCast(rows),
                    self.err_blk.ptr + step.bj * cols,
                    @intCast(cols),
                    1.0,
                    comp.ptr,
                    @intCast(cols),
                );
            } else {
                for (step.bj..step.chunk) |m| {
                    const eb = self.err_blk[m * cols ..][0..cols];
                    for (0..height) |r| {
                        const lv = self.l[(i + m) * rows + i + step.bi + r];
                        for (comp[r * cols ..][0..cols], eb) |*cv, e| cv.* = @mulAdd(f32, lv, e, cv.*);
                    }
                }
            }
        }
        for (0..height) |r| addRowVec(comp[r * cols ..][0..cols], self.inner[(i + step.bi + r) * cols ..][0..cols]);
        gatherFeedback(tiles_out, comp, cols);
    }

    fn feedRowsBlas(self: *Ldlq, lo: usize, hi: usize, chunk: usize, src_i: usize, err_src: []const f32) void {
        if (lo >= hi) return;
        const cols = self.cols;
        if (src_i + chunk == self.rows) @memset(self.prod[lo * cols .. hi * cols], 0);
        const rows = self.rows;
        if (comptime builtin.os.tag == .macos) {
            cblas_sgemm(
                cblas_row_major,
                cblas_trans,
                cblas_no_trans,
                @intCast(hi - lo),
                @intCast(cols),
                @intCast(chunk),
                1.0,
                self.l.ptr + src_i * rows + lo,
                @intCast(rows),
                err_src.ptr,
                @intCast(cols),
                1.0,
                self.prod.ptr + lo * cols,
                @intCast(cols),
            );
        } else {
            transposeBlock(self.l_blk[0 .. (hi - lo) * chunk], self.l[src_i * rows + lo ..], rows, hi - lo, chunk);
            feedbackUpdate(self.prod[lo * cols .. hi * cols], cols, err_src[0 .. chunk * cols], self.l_blk[0 .. (hi - lo) * chunk], chunk);
        }
    }

    fn commitChunkBlas(self: *Ldlq, step: LdlqStep) void {
        if (self.defer_next < self.defer_end) {
            self.feedRowsBlas(self.defer_next, self.defer_end, self.defer_chunk, self.defer_i, self.defer_err_blk);
            self.defer_next = self.defer_end;
        }
        const i = step.i;
        if (i == 0) return;
        const chunk = step.chunk;
        self.finishErrors(i);
        const near = i -| ldlq_chunk;
        self.feedRowsBlas(near, i, chunk, i, self.defer_err_blk);
        self.defer_next = 0;
        self.defer_end = near;
        self.defer_rows = near;
        self.defer_chunk = chunk;
        self.defer_i = i;
    }

    fn feedDeferredBlas(self: *Ldlq) void {
        if (self.defer_next >= self.defer_end) return;
        const hi = @min(self.defer_end, self.defer_next + self.defer_rows);
        self.feedRowsBlas(self.defer_next, hi, self.defer_chunk, self.defer_i, self.defer_err_blk);
        self.defer_next = hi;
    }

    fn commitChunk(self: *Ldlq, step: LdlqStep) void {
        const i = step.i;
        // A finished chunk's error reaches the next chunk's rows at once and the rows above it in `feedDeferred`
        // slices over that chunk's steps, off the step's critical path; each row still takes the chunks in order.
        if (self.defer_next < self.defer_end) {
            self.feedRows(self.defer_next, self.defer_end, self.defer_chunk);
            self.defer_next = self.defer_end;
        }
        if (i > 0) {
            const chunk = step.chunk;
            self.finishErrors(i);
            transposeBlock(self.l_blk[0 .. i * chunk], self.l[i * self.rows ..], self.rows, i, chunk);
            const near = i -| ldlq_chunk;
            self.defer_i = i;
            self.feedRows(near, i, chunk);
            const steps_next = (i - near + ldlq_feedback_rows - 1) / ldlq_feedback_rows;
            self.defer_next = 0;
            self.defer_end = near;
            self.defer_rows = (near + steps_next - 1) / steps_next;
            self.defer_chunk = chunk;
        }
    }

    fn feedDeferred(self: *Ldlq) void {
        if (self.defer_next >= self.defer_end) return;
        const hi = @min(self.defer_end, self.defer_next + self.defer_rows);
        self.feedRows(self.defer_next, hi, self.defer_chunk);
        self.defer_next = hi;
    }

    fn feedRows(self: *Ldlq, lo: usize, hi: usize, chunk: usize) void {
        const cols = self.cols;
        if (self.defer_i + chunk == self.rows) @memset(self.prod[lo * cols .. hi * cols], 0);
        feedbackUpdate(self.prod[lo * cols .. hi * cols], cols, self.defer_err_blk[0 .. chunk * cols], self.l_blk[lo * chunk .. hi * chunk], chunk);
    }
};

const ldlq_feedback_rows = 16;

const Quad = @Vector(4, f32);

inline fn transpose4(x: [4]Quad) [4]Quad {
    const a = @shuffle(f32, x[0], x[1], [4]i32{ 0, -1, 1, -2 });
    const b = @shuffle(f32, x[2], x[3], [4]i32{ 0, -1, 1, -2 });
    const c = @shuffle(f32, x[0], x[1], [4]i32{ 2, -3, 3, -4 });
    const d = @shuffle(f32, x[2], x[3], [4]i32{ 2, -3, 3, -4 });
    return .{
        @shuffle(f32, a, b, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(f32, a, b, [4]i32{ 2, 3, -3, -4 }),
        @shuffle(f32, c, d, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(f32, c, d, [4]i32{ 2, 3, -3, -4 }),
    };
}

/// tensorCorePerm pairs rows (2g, 2g+1) with the same pair eight rows below.
fn gatherFeedback(dst: []f32, src: []const f32, cols: usize) void {
    for (0..cols / 16) |tn| {
        const tile = dst[tn * tile_len ..][0..tile_len];
        for (0..4) |g| {
            inline for (0..4) |q| {
                var x: [4]Quad = undefined;
                inline for (0..4) |k| {
                    const row = 2 * g + (k / 2) * 8 + k % 2;
                    x[k] = src[row * cols + tn * 16 + q * 4 ..][0..4].*;
                }
                const y = transpose4(x);
                inline for (0..4) |k| tile[((q % 2 * 4 + k) * 4 + g) * 8 + q / 2 * 4 ..][0..4].* = y[k];
            }
        }
    }
}

/// dst[r * chunk + m] = src[m * stride + r] for r < rows, m < chunk, in 32x32 tiles so both sides stay in cache.
fn transposeBlock(dst: []f32, src: []const f32, stride: usize, rows: usize, chunk: usize) void {
    std.debug.assert(chunk % 4 == 0);
    const t = 32;
    var m0: usize = 0;
    while (m0 < chunk) : (m0 += t) {
        var r0: usize = 0;
        while (r0 < rows) : (r0 += t) {
            const end = @min(r0 + t, rows);
            var m = m0;
            while (m < @min(m0 + t, chunk)) : (m += 4) {
                var r = r0;
                while (r + 4 <= end) : (r += 4) {
                    var x: [4]Quad = undefined;
                    inline for (0..4) |k| x[k] = src[(m + k) * stride + r ..][0..4].*;
                    const y = transpose4(x);
                    inline for (0..4) |k| dst[(r + k) * chunk + m ..][0..4].* = y[k];
                }
                while (r < end) : (r += 1) {
                    inline for (0..4) |k| dst[r * chunk + m + k] = src[(m + k) * stride + r];
                }
            }
        }
    }
}

const ldlq_chunk = 128;
const FeedLanes = @Vector(16, f32);

inline fn subRowVec(dst: []f32, a: []const f32, b: []const f32) void {
    var c: usize = 0;
    while (c + 16 <= dst.len) : (c += 16) {
        dst[c..][0..16].* = @as(FeedLanes, a[c..][0..16].*) - @as(FeedLanes, b[c..][0..16].*);
    }
    while (c < dst.len) : (c += 1) dst[c] = a[c] - b[c];
}

inline fn fmaRowVec(dst: []f32, err: []const f32, lv: f32) void {
    const lvv: FeedLanes = @splat(lv);
    var c: usize = 0;
    while (c + 16 <= dst.len) : (c += 16) {
        dst[c..][0..16].* = @mulAdd(FeedLanes, lvv, @as(FeedLanes, err[c..][0..16].*), @as(FeedLanes, dst[c..][0..16].*));
    }
    while (c < dst.len) : (c += 1) dst[c] = @mulAdd(f32, lv, err[c], dst[c]);
}

inline fn addRowVec(dst: []f32, src: []const f32) void {
    var c: usize = 0;
    while (c + 16 <= dst.len) : (c += 16) {
        dst[c..][0..16].* = @as(FeedLanes, src[c..][0..16].*) + @as(FeedLanes, dst[c..][0..16].*);
    }
    while (c < dst.len) : (c += 1) dst[c] = src[c] + dst[c];
}

/// prod[r] += sum over m of lt[r][m] * err[m], each element accumulated in ascending m with one fused multiply-add
/// per term, so every value matches the row-at-a-time loop bit for bit.
fn feedbackUpdate(prod: []f32, cols: usize, err: []const f32, lt: []const f32, chunk: usize) void {
    const rows = prod.len / cols;
    var r: usize = 0;
    while (r < rows) : (r += 2) {
        const pair = r + 1 < rows;
        var c0: usize = 0;
        while (c0 < cols) : (c0 += 32) {
            const p0 = prod[r * cols + c0 ..];
            var a00: FeedLanes = p0[0..16].*;
            var a01: FeedLanes = p0[16..32].*;
            var a10: FeedLanes = if (pair) prod[(r + 1) * cols + c0 ..][0..16].* else @splat(0);
            var a11: FeedLanes = if (pair) prod[(r + 1) * cols + c0 + 16 ..][0..16].* else @splat(0);
            const l0row = lt[r * chunk ..][0..chunk];
            const l1row = if (pair) lt[(r + 1) * chunk ..][0..chunk] else l0row;
            for (0..chunk) |m| {
                const e0: FeedLanes = err[m * cols + c0 ..][0..16].*;
                const e1: FeedLanes = err[m * cols + c0 + 16 ..][0..16].*;
                const l0: FeedLanes = @splat(l0row[m]);
                const l1: FeedLanes = @splat(l1row[m]);
                a00 = @mulAdd(FeedLanes, l0, e0, a00);
                a01 = @mulAdd(FeedLanes, l0, e1, a01);
                a10 = @mulAdd(FeedLanes, l1, e0, a10);
                a11 = @mulAdd(FeedLanes, l1, e1, a11);
            }
            p0[0..16].* = a00;
            p0[16..32].* = a01;
            if (pair) {
                prod[(r + 1) * cols + c0 ..][0..16].* = a10;
                prod[(r + 1) * cols + c0 + 16 ..][0..16].* = a11;
            }
        }
    }
}

pub const TensorJob = types.metal_search.TensorJob;

fn workerCount(jobs: usize) usize {
    const cpus = @import("../core/pool.zig").cpuCount();
    return @max(1, @min(jobs, @min(cpus, 64)));
}

fn parallelFor(count: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize) void) void {
    const workers = workerCount(count);
    if (workers <= 1) {
        for (0..count) |i| body(ctx, i);
        return;
    }
    const Shared = struct {
        next: std.atomic.Value(usize) = .init(0),
        count: usize,
        ctx: @TypeOf(ctx),
        fn run(self: *@This()) void {
            while (true) {
                const i = self.next.fetchAdd(1, .monotonic);
                if (i >= self.count) return;
                body(self.ctx, i);
            }
        }
    };
    var shared = Shared{ .count = count, .ctx = ctx };
    var threads: [64]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned + 1 < workers) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(.{}, Shared.run, .{&shared}) catch break;
    }
    shared.run();
    for (threads[0..spawned]) |th| th.join();
}

/// The host half of `quantizeBatch` for `jobs`: regularized inner matrices and LDL factors. It makes no MLX
/// call, so it can run on any thread beside a GPU search. At float32 precision the factors stay unbuilt: the
/// damped Hessians wait in `damped` for `finishBatch` to factor them on the GPU.
pub const Prepared = types.metal_search.Prepared;

const Prep = struct {
    jobs: []const TensorJob,
    in: usize,
    out: usize,
    mode: quantize.OutScales,
    precision: gpu_factor.Precision,
    allocator: std.mem.Allocator,
    reg: []quantize.Regularized,
    l: [][]f32,
    diag_b: [][]f32,
    damped: [][]f32,
    means: []f64,
    factor_owner: []const usize,
    failed: []?Error,
    single_threaded_blas: bool = false,
    rot_pool: ?*Pool = null,

    fn runReg(self: *Prep, b: usize) void {
        if (self.factor_owner[b] != b) return;
        self.regularize(b, null);
    }

    fn runRegFollower(self: *Prep, b: usize) void {
        const ow = self.factor_owner[b];
        if (ow == b or self.failed[ow] != null) return;
        self.regularize(b, self.reg[ow].suh);
    }

    fn regularize(self: *Prep, b: usize, fixed: ?[]const f32) void {
        const job = self.jobs[b];
        var stack: [8192]f32 = undefined;
        const hdiag = if (self.in <= stack.len) stack[0..self.in] else self.allocator.alloc(f32, self.in) catch |e| return self.fail(b, e);
        defer if (self.in > stack.len) self.allocator.free(hdiag);
        for (hdiag, 0..) |*d, i| d.* = job.h[i * self.in + i];
        self.reg[b] = quantize.regularizeScaledWithSuh(self.allocator, job.w, self.in, self.out, job.sign_in, job.sign_out, self.mode, hdiag, job.out_scales, fixed) catch |e| return self.fail(b, e);
    }

    fn runRot(self: *Prep, b: usize) void {
        if (self.failed[b] != null or self.factor_owner[b] != b) return;
        const job = self.jobs[b];
        if (self.precision == .f32) {
            const rotated = quantize.rotatedHessianF32(self.allocator, job.h, self.reg[b].suh) catch |e| return self.fail(b, e);
            self.means[b] = quantize.dampDiagonal(rotated, self.in);
            self.damped[b] = rotated;
            return;
        }
        const slab = rotation_slabs.take(self.allocator, job.h.len) catch |e| return self.fail(b, e);
        defer rotation_slabs.put(self.allocator, slab);
        const rotated = slab[0..job.h.len];
        quantize.rotatedHessianIntoOn(self.rot_pool, rotated, job.h, self.reg[b].suh) catch |e| return self.fail(b, e);
        self.l[b] = self.allocator.alloc(f32, rotated.len) catch |e| return self.fail(b, e);
        const do_refit = quantize.svhRefitEnabled();
        if (do_refit) {
            self.diag_b[b] = self.allocator.alloc(f32, self.in * 16) catch |e| return self.fail(b, e);
        }
        const blas_scope = BlasSingleThreadScope.enter(self.single_threaded_blas);
        defer blas_scope.exit();
        const db_opt: ?[]f32 = if (do_refit) self.diag_b[b] else null;
        quantize.factorRotated(self.rot_pool, self.allocator, self.l[b], db_opt, rotated, self.in) catch |e| return self.fail(b, e);
    }

    fn fail(self: *Prep, b: usize, e: Error) void {
        self.failed[b] = e;
    }
};

pub fn prepareBatch(allocator: std.mem.Allocator, pool: ?*Pool, jobs: []const TensorJob, in: usize, out: usize, mode: quantize.OutScales, precision: gpu_factor.Precision) Error!Prepared {
    if (in == 0 or out == 0) return error.EmptyTensor;
    if (in % 128 != 0 or out % 128 != 0) return error.GeometryUnsupported;
    for (jobs) |job| {
        if (job.w.len != in * out or job.h.len != in * in or job.sign_in.len != in or job.sign_out.len != out) return error.ShapeMismatch;
        if (job.out_scales) |sc| if (sc.len != out) return error.ShapeMismatch;
    }
    const count = jobs.len;
    const reg = try allocator.alloc(quantize.Regularized, count);
    errdefer allocator.free(reg);
    const l = try allocator.alloc([]f32, count);
    errdefer allocator.free(l);
    const diag_b = try allocator.alloc([]f32, count);
    errdefer allocator.free(diag_b);
    const damped = try allocator.alloc([]f32, count);
    errdefer allocator.free(damped);
    const means = try allocator.alloc(f64, count);
    errdefer allocator.free(means);
    @memset(means, 0);
    const factor_owner = try allocator.alloc(usize, count);
    errdefer allocator.free(factor_owner);
    const share_h_suh = shareGateUpSuh();
    var has_followers = false;
    for (0..count) |b| {
        factor_owner[b] = b;
        if (share_h_suh) {
            for (0..b) |prev| {
                if (factor_owner[prev] == prev and jobs[b].h.ptr == jobs[prev].h.ptr) {
                    factor_owner[b] = prev;
                    has_followers = true;
                    break;
                }
            }
        }
    }
    const failed = try allocator.alloc(?Error, count);
    defer allocator.free(failed);
    @memset(failed, null);
    for (reg, l, diag_b, damped) |*r, *lb, *db, *d| {
        r.* = .{ .inner = &.{}, .suh = &.{}, .svh = &.{} };
        lb.* = &.{};
        db.* = &.{};
        d.* = &.{};
    }
    errdefer for (reg, l, diag_b, damped) |*r, lb, db, d| {
        r.deinit(allocator);
        allocator.free(lb);
        allocator.free(db);
        allocator.free(d);
    };
    var prep = Prep{ .jobs = jobs, .in = in, .out = out, .mode = mode, .precision = precision, .allocator = allocator, .reg = reg, .l = l, .diag_b = diag_b, .damped = damped, .means = means, .factor_owner = factor_owner, .failed = failed };
    runParallel(pool, count, &prep, Prep.runReg);
    if (has_followers) {
        runParallel(pool, count, &prep, Prep.runRegFollower);
    } else {
        for (0..count) |b| {
            if (failed[b] != null) continue;
            for (0..b) |prev| {
                if (failed[prev] == null and factor_owner[prev] == prev and jobs[b].h.ptr == jobs[prev].h.ptr and std.mem.eql(f32, reg[b].suh, reg[prev].suh)) {
                    factor_owner[b] = prev;
                    break;
                }
            }
        }
    }
    var n_owners: usize = 0;
    for (0..count) |b| {
        if (failed[b] == null and factor_owner[b] == b) n_owners += 1;
    }
    prep.single_threaded_blas = n_owners > 1;
    if (count == 1) {
        prep.rot_pool = pool;
        prep.runRot(0);
    } else {
        runParallel(pool, count, &prep, Prep.runRot);
    }
    for (failed) |f| if (f) |e| return e;
    return .{ .allocator = allocator, .in = in, .out = out, .reg = reg, .l = l, .diag_b = diag_b, .damped = damped, .means = means, .factor_owner = factor_owner, .precision = precision };
}

fn runParallel(pool: ?*Pool, count: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize) void) void {
    if (pool) |p| p.run(count, ctx, body) else parallelFor(count, ctx, body);
}

/// Main-thread work the LDLQ runs between its steps while the GPU has a search queued: `step` does one
/// piece and returns whether more remain. It charges its own stage time.
pub const Side = types.metal_search.Side;

/// The GPU half of `quantizeBatch`: the global scale and the LDLQ search of every prepared tensor.
pub fn finishBatch(
    allocator: std.mem.Allocator,
    pool: ?*Pool,
    prepared: *Prepared,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
    stages: ?*stages_mod.Stages,
    results: []quantize.Quantized,
    side: ?Side,
) anyerror!void {
    if (results.len != prepared.reg.len) return error.ShapeMismatch;
    if (results.len == 0) {
        _ = try buildPlan(rate, dec, device_threads);
        return;
    }
    const batch = try startBatch(allocator, pool, prepared, rate, dec, pin_pass, stages, results, null);
    errdefer for (results) |*q| q.deinit(allocator);
    defer batch.deinit();
    try batch.run(side, null);
}

/// Advance one previously submitted lane while a scale probe is in flight. Both use the
/// same host pool, so finish any deferred update before returning to the probe's scorer.
const Overlap = struct {
    batch: *Batch,
    lap: *stages_mod.Lap,

    fn advance(self: *Overlap) Error!void {
        if (self.batch.remaining() <= 1) return;
        self.lap.mark(.scale);
        errdefer if (self.batch.pool) |p| p.wait();
        try self.batch.advance();
        if (self.batch.pool) |p| p.wait();
        self.lap.skip();
    }
};

/// On success the caller owns the result buffers. Keep them and prepared alive until batch.deinit.
/// Note: `startBatch` scales each `prepared.reg[b].inner` in place by the global scale `gs[b]`, so
/// callers reusing a `Prepared` across multiple `startBatch`/`finishBatch` calls must restore
/// `prepared.reg[b].inner` before each subsequent call.
pub fn startBatch(
    allocator: std.mem.Allocator,
    pool: ?*Pool,
    prepared: *Prepared,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
    stages: ?*stages_mod.Stages,
    results: []quantize.Quantized,
    previous: ?*Batch,
) Error!*Batch {
    const count = prepared.reg.len;
    if (results.len != count or prepared.l.len != count or prepared.diag_b.len != count or prepared.damped.len != count or prepared.factor_owner.len != count) return error.ShapeMismatch;
    try validateSearch(rate, dec);
    if (count == 0) return error.EmptyTensor;
    const in = prepared.in;
    const out = prepared.out;
    var lap = stages_mod.Lap.start(stages);
    if (prepared.precision == .f32) {
        const expected_sq = in * in;
        if (prepared.damped[0].len > 0) {
            for (prepared.factor_owner, 0..) |ow, b| {
                if (ow >= count) return error.ShapeMismatch;
                if (ow == b and (prepared.damped[b].len != expected_sq or prepared.l[b].len != 0)) return error.ShapeMismatch;
            }
            var uniq_n: usize = 0;
            for (prepared.factor_owner, 0..) |ow, b| if (ow == b) {
                uniq_n += 1;
            };
            if (uniq_n == count) {
                try gpu_factor.factorBatchWithDiag(prepared.allocator, @ptrCast(prepared.damped), prepared.means, in, .{}, &prepared.factor_stats, prepared.l, prepared.diag_b);
            } else {
                const u_idx = try allocator.alloc(usize, uniq_n);
                defer allocator.free(u_idx);
                const u_damped = try allocator.alloc([]const f32, uniq_n);
                defer allocator.free(u_damped);
                const u_means = try allocator.alloc(f64, uniq_n);
                defer allocator.free(u_means);
                const u_l = try allocator.alloc([]f32, uniq_n);
                defer allocator.free(u_l);
                const u_db = try allocator.alloc([]f32, uniq_n);
                defer allocator.free(u_db);
                var ui: usize = 0;
                for (prepared.factor_owner, 0..) |ow, b| {
                    if (ow == b) {
                        u_idx[ui] = b;
                        u_damped[ui] = prepared.damped[b];
                        u_means[ui] = prepared.means[b];
                        u_l[ui] = &.{};
                        u_db[ui] = &.{};
                        ui += 1;
                    }
                }
                try gpu_factor.factorBatchWithDiag(prepared.allocator, u_damped, u_means, in, .{}, &prepared.factor_stats, u_l, u_db);
                for (u_idx, u_l, u_db) |b, lf, dbf| {
                    prepared.l[b] = lf;
                    prepared.diag_b[b] = dbf;
                }
            }
            for (prepared.damped) |*d| {
                prepared.allocator.free(d.*);
                d.* = &.{};
            }
            lap.mark(.factor);
        } else {
            for (prepared.factor_owner, 0..) |ow, b| {
                if (ow >= count) return error.ShapeMismatch;
                if (ow == b and (prepared.damped[b].len != 0 or prepared.l[b].len != expected_sq)) return error.ShapeMismatch;
            }
        }
    }
    const inners = try allocator.alloc([]const f32, count);
    defer allocator.free(inners);
    for (inners, prepared.reg) |*o, r| o.* = r.inner;
    const gs = try allocator.alloc(f32, count);
    defer allocator.free(gs);
    var overlap: Overlap = undefined;
    if (previous) |prev| overlap = .{ .batch = prev, .lap = &lap };
    try scaleBatch(allocator, pool, rate, dec, pin_pass, inners, in, out, gs, if (previous != null) &overlap else null);
    // The first search reads only the last 16 rows. Scale the rest under that dispatch.
    const split = (in - 16) * out;
    const ScaleInner = struct {
        reg: []quantize.Regularized,
        gs: []const f32,
        lo: usize,
        hi: usize,
        fn run(self: *const @This(), b: usize) void {
            const inner = self.reg[b].inner[self.lo..self.hi];
            quantize.scaleInto(inner, inner, self.gs[b]);
        }
    };
    var scale_inner = ScaleInner{ .reg = prepared.reg, .gs = gs, .lo = split, .hi = in * out };
    runParallel(pool, count, &scale_inner, ScaleInner.run);
    lap.mark(.scale);

    var made: usize = 0;
    const packed_out = try allocator.alloc([]u16, count);
    errdefer allocator.free(packed_out);
    errdefer for (packed_out[0..made]) |p| allocator.free(p);
    while (made < count) : (made += 1) packed_out[made] = try allocator.alloc(u16, in / 16 * (out / 16) * rate.n);
    const ls = try allocator.alloc([]const f32, count);
    defer allocator.free(ls);
    for (ls, prepared.factor_owner) |*o, ow| o.* = prepared.l[ow];
    const batch = try startSearch(allocator, pool, rate, dec, pin_pass, inners, ls, in, out, packed_out, &lap, prepared.precision == .f32);
    errdefer batch.destroySearch();
    scale_inner.lo = 0;
    scale_inner.hi = split;
    runParallel(pool, count, &scale_inner, ScaleInner.run);
    lap.mark(.scale);

    batch.prepared = prepared;
    batch.results = results;
    batch.save_rec = quantize.svhRefitEnabled();
    var done: usize = 0;
    errdefer for (results[0..done]) |r| {
        allocator.free(r.suh);
        allocator.free(r.svh);
    };
    while (done < count) : (done += 1) {
        const suh = try allocator.alloc(u16, in);
        errdefer allocator.free(suh);
        for (suh, prepared.reg[done].suh) |*o, v| o.* = format.f32ToF16Bits(v / gs[done]);
        const svh = try allocator.alloc(u16, out);
        for (svh, prepared.reg[done].svh) |*o, v| o.* = format.f32ToF16Bits(v);
        results[done] = .{ .packed_out = packed_out[done], .suh = suh, .svh = svh, .g = gs[done] };
    }
    lap.mark(.pack);
    return batch;
}

/// Quantizes `jobs` (all `in` x `out`) together: the per-tensor host stages run on worker threads and
/// the search launches carry one 16-row step of many tensors. Each tensor's bytes equal `quantizeTensor`
/// on that tensor alone.
pub fn quantizeBatch(
    allocator: std.mem.Allocator,
    jobs: []const TensorJob,
    in: usize,
    out: usize,
    rate: format.Rate,
    dec: format.Decode,
    mode: quantize.OutScales,
    stages: ?*stages_mod.Stages,
    results: []quantize.Quantized,
) Error!void {
    if (results.len != jobs.len) return error.ShapeMismatch;
    try validateSearch(rate, dec);
    var lap = stages_mod.Lap.start(stages);
    var prepared = try prepareBatch(allocator, null, jobs, in, out, mode, .f64);
    defer prepared.deinit();
    lap.mark(.prep);
    // Without a side job only the search's own errors can surface.
    finishBatch(allocator, null, &prepared, rate, dec, encode.full_pin_pass, stages, results, null) catch |e| return @errorCast(e);
}

/// One lane's tensors through the LDLQ steps: host feedback before each step's search, commit after.
/// `tiles` points directly into `ring.in_tiles` (unified memory) for zero-copy CPU->GPU handoff.
const Lane = struct {
    states: []Ldlq,
    packed_out: []const []u16,
    tiles: []f32,
    ring: *RingSlot,
    stride: usize,
    single_threaded_blas: bool = false,
    step: LdlqStep = undefined,
    search: ?Search = null,

    fn prepare(self: *Lane, b: usize) void {
        self.states[b].prepare(self.step, self.tiles[b * self.stride ..][0..self.stride]);
    }

    fn prepareBlas(self: *Lane, b: usize) void {
        const scope = BlasSingleThreadScope.enter(self.single_threaded_blas);
        defer scope.exit();
        self.states[b].prepareBlas(self.step, self.tiles[b * self.stride ..][0..self.stride]);
    }

    fn commitChunk(self: *Lane, b: usize) void {
        self.states[b].commitChunk(self.step);
    }

    fn commitChunkBlas(self: *Lane, b: usize) void {
        const scope = BlasSingleThreadScope.enter(self.single_threaded_blas);
        defer scope.exit();
        self.states[b].commitChunkBlas(self.step);
    }

    fn feedDeferred(self: *Lane, b: usize) void {
        self.states[b].feedDeferred();
    }

    fn feedDeferredBlas(self: *Lane, b: usize) void {
        const scope = BlasSingleThreadScope.enter(self.single_threaded_blas);
        defer scope.exit();
        self.states[b].feedDeferredBlas();
    }
};

/// Fast 64-bit accumulator packer for PAIR1 codewords: bit-exact to `pair_search.expandScalar` + `encode.Encoder.packStates`.
fn packPairFast(ksteps: *const [8]u8, cws: *const [pair_search.pairs]u16, out: []u16) void {
    var acc: u64 = 0;
    var bits: u6 = 0;
    var w_idx: usize = 0;
    for (0..pair_search.pairs) |j| {
        const kc: u6 = @intCast(ksteps[j & 7]);
        const mask: u64 = (@as(u64, 1) << kc) - 1;
        acc = (acc << kc) | (@as(u64, cws[j]) & mask);
        bits += kc;
        if (bits >= 32) {
            bits -= 32;
            const word: u32 = @truncate(acc >> bits);
            out[w_idx * 2 + 1] = @truncate(word >> 16);
            out[w_idx * 2] = @truncate(word);
            w_idx += 1;
        }
    }
    if (bits > 0) {
        const word: u32 = @truncate(acc << (@as(u6, 32) - bits));
        if (w_idx * 2 + 1 < out.len) out[w_idx * 2 + 1] = @truncate(word >> 16);
        if (w_idx * 2 < out.len) out[w_idx * 2] = @truncate(word);
    }
}

/// Fast 64-bit accumulator packer for scalar states: bit-exact to `encode.Encoder.packStates`.
fn packStatesFast(ks: *const [tile_len]u8, states: *const [tile_len]u16, out: []u16) void {
    var acc: u64 = 0;
    var bits: u6 = 0;
    var w_idx: usize = 0;
    for (0..tile_len) |t| {
        const k: u6 = @intCast(ks[t]);
        const mask: u64 = (@as(u64, 1) << k) - 1;
        acc = (acc << k) | (@as(u64, states[t]) & mask);
        bits += k;
        if (bits >= 32) {
            bits -= 32;
            const word: u32 = @truncate(acc >> bits);
            out[w_idx * 2 + 1] = @truncate(word >> 16);
            out[w_idx * 2] = @truncate(word);
            w_idx += 1;
        }
    }
    if (bits > 0) {
        const word: u32 = @truncate(acc << (@as(u6, 32) - bits));
        if (w_idx * 2 + 1 < out.len) out[w_idx * 2 + 1] = @truncate(word >> 16);
        if (w_idx * 2 < out.len) out[w_idx * 2] = @truncate(word);
    }
}

const LdlqUnpack = struct {
    rate: format.Rate,
    ks: *const [tile_len]u8,
    pair_ks: [8]u8,
    perm: *const [tile_len]usize,
    states_in: [*]const u16,
    values_in: [*]const f32,
    start_tile: usize,
    out_tiles: usize,
    cols: usize,
    step: LdlqStep,
    states: []Ldlq,
    packed_out: []const []u16,
    pair: bool,
    save_rec: bool = false,

    fn run(self: *const @This(), lo: usize, hi: usize) void {
        const n = self.rate.n;
        const row_base = self.step.bi;
        // loadProduct consumed these rows. Deferred updates target earlier chunks only.
        const prod_row_base = self.step.i + row_base;
        for (lo..hi) |ti| {
            const gti = self.start_tile + ti;
            const b = gti / self.out_tiles;
            const tn = gti % self.out_tiles;
            const dst_pack = self.packed_out[b][(self.step.tk * self.out_tiles + tn) * n ..][0..n];
            if (self.pair) {
                packPairFast(&self.pair_ks, @ptrCast(self.states_in + ti * pair_search.pairs), dst_pack);
            } else {
                packStatesFast(self.ks, @ptrCast(self.states_in + ti * tile_len), dst_pack);
            }
            const q = self.values_in + ti * tile_len;
            const rec = self.states[b].rec;
            const col_base = tn * 16;
            if (self.save_rec) {
                const prod_dst = self.states[b].prod;
                for (self.perm, 0..) |p, idx| {
                    const val = q[idx];
                    const r = p >> 4;
                    const c = col_base + (p & 15);
                    rec[(row_base + r) * self.cols + c] = val;
                    prod_dst[(prod_row_base + r) * self.cols + c] = val;
                }
            } else {
                for (self.perm, 0..) |p, idx| rec[(row_base + (p >> 4)) * self.cols + col_base + (p & 15)] = q[idx];
            }
        }
    }
};

const ldlq_lanes = 2;

const builtin = @import("builtin");
const build_options = @import("build_options");
const cblas_row_major: c_int = 101;
const cblas_no_trans: c_int = 111;
const cblas_trans: c_int = 112;
const blas_threading_multi: c_uint = 0;
const blas_threading_single: c_uint = 1;
extern "c" fn BLASSetThreading(threading: c_uint) c_int;
extern "c" fn BLASGetThreading() c_uint;

/// Per-thread RAII scope for Apple Accelerate `BLASSetThreading(SINGLE_THREADED)`.
/// `BLASSetThreading` is thread-local on macOS, so each worker thread must set and restore it around its own
/// `cblas_sgemm` calls to avoid GCD oversubscription when outer `Pool` threads run in parallel.
const BlasSingleThreadScope = struct {
    active: bool,
    prev: c_uint,

    fn enter(enable: bool) BlasSingleThreadScope {
        if (comptime builtin.os.tag != .macos) return .{ .active = false, .prev = 0 };
        if (!enable) return .{ .active = false, .prev = 0 };
        const prev = BLASGetThreading();
        if (prev == blas_threading_single) return .{ .active = false, .prev = prev };
        _ = BLASSetThreading(blas_threading_single);
        return .{ .active = true, .prev = prev };
    }

    fn exit(self: BlasSingleThreadScope) void {
        if (comptime builtin.os.tag != .macos) return;
        if (self.active) _ = BLASSetThreading(self.prev);
    }
};
extern "c" fn cblas_sgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

/// Two lanes alternate on a 2-slot unified-memory zero-copy ping-pong ring so the GPU searches
/// one lane's step while CPU Accelerate `cblas_sgemm` feeds the other.
fn startSearch(
    allocator: std.mem.Allocator,
    pool: ?*Pool,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
    inners: []const []const f32,
    ls: []const []const f32,
    rows: usize,
    cols: usize,
    packed_out: []const []u16,
    lap: *stages_mod.Lap,
    gpu_feedback: bool,
) Error!*Batch {
    const count = inners.len;
    const states = try allocator.alloc(Ldlq, count);
    errdefer allocator.free(states);
    var made: usize = 0;
    errdefer for (states[0..made]) |*st_| st_.deinit();
    while (made < count) : (made += 1) states[made] = try Ldlq.init(allocator, inners[made], ls[made], rows, cols);
    const steps = try ldlqSteps(allocator, rows);
    errdefer allocator.free(steps);
    const out_tiles = cols / 16;
    const stride = out_tiles * tile_len;
    const ctx = try metal_ctx.default();
    const batch = try allocator.create(Batch);
    errdefer allocator.destroy(batch);
    batch.* = .{
        .allocator = allocator,
        .pool = pool,
        .ctx = ctx,
        .rate = rate,
        .dec = dec,
        .pin_pass = pin_pass,
        .states = states,
        .steps = steps,
        .cols = cols,
        .packed_out = packed_out,
        .stages = lap.stages,
        .gpu_feedback = gpu_feedback,
        .pair_ks = pair_search.ksteps(rate),
    };
    format.tensorCorePerm(&batch.perm);
    for (&batch.ks, 0..) |*k, i| k.* = @intCast(rate.freshBits(i));
    const rings = &batch.rings;
    errdefer for (rings) |*r| r.deinit(ctx);

    // Small batches underfill the GPU when split. Overlap larger W16 WAVA lanes
    // only when each can dispatch its own fallback without a host round trip.
    const wava_single_lane = dec.codebook == .pair1 and pairWavaFor(rate, dec, pin_pass) > 0 and
        (dec.window.effectiveForRate(rate) == .w18 or pair_kernel.anyBeamEligible(rate.n, activePairBeam(rate.n)) or
            !pairUseIndirectFb() or parseEnvU32("SUSHI_ENCODER_PAIR1_LANES") == 1);
    const n_split = if (wava_single_lane or count * out_tiles <= 2048) @as(usize, 1) else @max(1, @min(ldlq_lanes, count));
    var single_threaded_blas = false;
    if (gpu_feedback) {
        for (0..n_split) |li| {
            const range = [2]usize{ li * count / n_split, (li + 1) * count / n_split };
            if (range[1] - range[0] > 1) {
                single_threaded_blas = true;
                break;
            }
        }
    }
    const tile_group = pairTileGroup(rate, dec);
    const lanes_buf = &batch.lanes;
    var n_lanes: usize = 0;
    for (0..n_split) |li| {
        const range = [2]usize{ li * count / n_split, (li + 1) * count / n_split };
        if (range[0] == range[1]) continue;
        const ln_tiles = (range[1] - range[0]) * out_tiles;
        const padded_tiles = ((ln_tiles + tile_group - 1) / tile_group) * tile_group;
        _ = try rings[n_lanes].in_tiles.ensure(ctx, padded_tiles * tile_len * @sizeOf(f32));
        lanes_buf[n_lanes] = .{
            .states = states[range[0]..range[1]],
            .packed_out = packed_out[range[0]..range[1]],
            .tiles = rings[n_lanes].in_tiles.slice(f32, padded_tiles * tile_len)[0 .. ln_tiles * tile_len],
            .ring = &rings[n_lanes],
            .stride = stride,
            .single_threaded_blas = single_threaded_blas,
        };
        n_lanes += 1;
    }
    batch.n_lanes = n_lanes;
    const lanes = lanes_buf[0..n_lanes];
    errdefer for (lanes) |*ln| if (ln.search) |*sr| sr.deinit();
    for (lanes) |*ln| try batch.launch(ln, steps[0]);
    lap.mark(.feedback);
    return batch;
}

/// Pinned because lanes borrow the permutation and ring buffers. Only the submitting
/// thread advances the cursor. Each lane consumes its own previous reconstruction.
pub const Batch = struct {
    allocator: std.mem.Allocator,
    pool: ?*Pool,
    ctx: *metal_ctx.Ctx,
    rate: format.Rate,
    dec: format.Decode,
    pin_pass: u32,
    states: []Ldlq,
    steps: []LdlqStep,
    cols: usize,
    packed_out: []const []u16,
    stages: ?*stages_mod.Stages,
    gpu_feedback: bool,
    perm: [tile_len]usize = undefined,
    ks: [tile_len]u8 = undefined,
    pair_ks: [8]u8,
    rings: [ldlq_lanes]RingSlot = .{ .{}, .{} },
    lanes: [ldlq_lanes]Lane = undefined,
    n_lanes: usize = 0,
    cursor: usize = 0,
    prepared: ?*Prepared = null,
    results: []quantize.Quantized = &.{},
    save_rec: bool = false,
    refitted: bool = false,
    submit: *const fn (*Batch, *Lane) Error!void = submitMetal,

    fn submitMetal(self: *Batch, ln: *Lane) Error!void {
        ln.search = try Search.submitRawTensors(self.allocator, self.pool, self.rate, self.dec, ln.tiles, true, true, true, self.pin_pass, device_threads, ln.ring, ln.states.len);
        ln.tiles = ln.ring.in_tiles.slice(f32, ln.tiles.len);
    }

    fn launch(self: *Batch, ln: *Lane, step: LdlqStep) Error!void {
        ln.step = step;
        if (self.gpu_feedback) {
            runParallel(self.pool, ln.states.len, ln, Lane.prepareBlas);
        } else {
            runParallel(self.pool, ln.states.len, ln, Lane.prepare);
        }
        try self.submit(self, ln);
    }

    pub fn deinit(self: *Batch) void {
        self.allocator.free(self.packed_out);
        self.destroySearch();
    }

    fn destroySearch(self: *Batch) void {
        if (self.pool) |p| p.wait();
        for (self.lanes[0..self.n_lanes]) |*ln| if (ln.search) |*sr| sr.deinit();
        for (&self.rings) |*r| r.deinit(self.ctx);
        for (self.states) |*st_| st_.deinit();
        self.allocator.free(self.states);
        self.allocator.free(self.steps);
        self.allocator.destroy(self);
    }

    fn remaining(self: *const Batch) usize {
        return self.steps.len * self.n_lanes - self.cursor;
    }

    /// Leave one lane per golden-section advance (initial pair and up to eight
    /// bracket updates) and one for the next bank's first search, only if prep is ready.
    pub fn run(self: *Batch, side: ?Side, next: ?*@import("../core/pool.zig").Event) anyerror!void {
        defer if (self.pool) |p| p.wait();
        var work = side;
        while (self.remaining() != 0) {
            if (self.cursor % self.n_lanes == 0) {
                if (work) |job| {
                    if (!try job.step(job.ctx)) work = null;
                }
                if (work == null and self.remaining() <= 10 and next != null and next.?.isSet()) break;
            }
            try self.advance();
        }
    }

    fn advance(self: *Batch) Error!void {
        if (self.remaining() == 0) return;
        var lap = stages_mod.Lap.start(self.stages);
        const k = self.cursor / self.n_lanes;
        const step = self.steps[k];
        const ln = &self.lanes[self.cursor % self.n_lanes];
        const pool = self.pool;
        const gpu_feedback = self.gpu_feedback;
        var sr = ln.search.?;
        ln.search = null;
        defer sr.deinit();
        try sr.waitEval(pool, true, true);
        const unpack = LdlqUnpack{
            .rate = self.rate,
            .ks = &self.ks,
            .pair_ks = self.pair_ks,
            .perm = &self.perm,
            .states_in = sr.idx_ptr,
            .values_in = sr.q_ptr,
            .start_tile = 0,
            .out_tiles = self.cols / 16,
            .cols = self.cols,
            .step = step,
            .states = ln.states,
            .packed_out = ln.packed_out,
            .pair = sr.pair,
            .save_rec = self.save_rec,
        };
        runChunks(pool, sr.n_tiles, &unpack, LdlqUnpack.run);
        lap.mark(.search);
        if (step.last_in_chunk) {
            if (gpu_feedback) {
                runParallel(pool, ln.states.len, ln, Lane.commitChunkBlas);
            } else {
                runParallel(pool, ln.states.len, ln, Lane.commitChunk);
            }
        }
        if (k + 1 < self.steps.len) try self.launch(ln, self.steps[k + 1]);
        // The deferred range is identical for every tensor in this lane.
        if (ln.states[0].defer_next < ln.states[0].defer_end) {
            if (gpu_feedback) {
                if (pool) |p| p.start(ln.states.len, ln, Lane.feedDeferredBlas) else for (0..ln.states.len) |b| ln.feedDeferredBlas(b);
            } else {
                if (pool) |p| p.start(ln.states.len, ln, Lane.feedDeferred) else for (0..ln.states.len) |b| ln.feedDeferred(b);
            }
        }
        lap.mark(.feedback);
        self.cursor += 1;
        if (self.remaining() == 0 and !self.refitted) {
            self.refitted = true;
            try self.refitAll();
        }
    }

    fn refitAll(self: *Batch) Error!void {
        if (!self.save_rec) return;
        const prep = self.prepared orelse return;
        if (self.results.len != self.states.len) return;
        if (self.pool) |p| p.wait();
        const need_db = prep.in * 16;
        for (self.states, 0..) |st_, b| {
            const ow = prep.factor_owner[b];
            const db = prep.diag_b[ow];
            if (db.len != need_db) continue;
            _ = try quantize.refitSvhFromLd(
                self.allocator,
                st_.inner,
                st_.prod,
                prep.l[ow],
                db,
                prep.reg[b].suh,
                self.results[b].suh,
                prep.reg[b].svh,
                self.results[b].g,
                prep.in,
                prep.out,
                self.results[b].svh,
            );
        }
    }
};

pub fn quantizeTensor(
    allocator: std.mem.Allocator,
    w: []const f32,
    h: []const f32,
    in: usize,
    out: usize,
    sign_in: []const f32,
    sign_out: []const f32,
    rate: format.Rate,
    dec: format.Decode,
    mode: quantize.OutScales,
    stages: ?*stages_mod.Stages,
) Error!quantize.Quantized {
    var result: [1]quantize.Quantized = undefined;
    try quantizeBatch(allocator, &.{.{ .w = w, .h = h, .sign_in = sign_in, .sign_out = sign_out }}, in, out, rate, dec, mode, stages, &result);
    return result[0];
}

pub fn quantizeNamed(
    allocator: std.mem.Allocator,
    w: []const f32,
    h: []const f32,
    in: usize,
    out: usize,
    seed: u64,
    name: []const u8,
    rate: format.Rate,
    dec: format.Decode,
    mode: quantize.OutScales,
    stages: ?*stages_mod.Stages,
) Error!quantize.Quantized {
    if (in == 0 or out == 0) return error.EmptyTensor;
    if (in % 128 != 0 or out % 128 != 0) return error.GeometryUnsupported;
    if (w.len != in * out or h.len != in * in) return error.ShapeMismatch;
    try validateSearch(rate, dec);
    const both = try quantize.signs(allocator, seed, name, in + out);
    defer allocator.free(both);
    return quantizeTensor(allocator, w, h, in, out, both[0..in], both[in..], rate, dec, mode, stages);
}

test "metal_search: invalid rate, window or slice length is refused by name" {
    const t = std.testing;
    const spec1_w15: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    var tile: [tile_len]f32 = @splat(0);
    var out: [32]u16 = undefined;
    try expectError(error.RateUnsupported, encodeTiles(t.allocator, .{ .n = 22 }, spec1_w15, &tile, out[0..22], null, encode.full_pin_pass));
    try expectError(error.RateUnsupported, encodeTiles(t.allocator, .{ .n = 33 }, spec1_w15, &tile, &out, null, encode.full_pin_pass));
    try expectError(error.RateUnsupported, encodeTiles(t.allocator, .{ .n = 130 }, spec1_w15, &tile, &out, null, encode.full_pin_pass));
    try expectError(error.WindowUnsupported, encodeTiles(t.allocator, .{ .n = 32 }, .{ .codebook = .spec1, .window = .w11, .table = spec1_w15.table }, &tile, &out, null, encode.full_pin_pass));
    try expectError(error.EmptyTensor, encodeTiles(t.allocator, .{ .n = 32 }, spec1_w15, tile[0..0], out[0..0], null, encode.full_pin_pass));
    try expectError(error.ShapeMismatch, encodeTiles(t.allocator, .{ .n = 32 }, spec1_w15, tile[0..100], &out, null, encode.full_pin_pass));
    try expectError(error.ShapeMismatch, encodeTiles(t.allocator, .{ .n = 32 }, spec1_w15, &tile, out[0..16], null, encode.full_pin_pass));
    for ([_]format.Decode{
        .{ .codebook = .mcg, .window = .w15 },
        .{ .codebook = .mul1, .window = .w15 },
        .{ .codebook = .std1, .window = .w15, .table = @import("sushi_trellis").codebook_tables.indexOf("std1") },
        .{ .codebook = .alpha, .window = .w15 },
    }) |retired| {
        try expectError(error.CodebookUnsupported, encodeTiles(t.allocator, .{ .n = 32 }, retired, &tile, &out, null, encode.full_pin_pass));
    }
}

test "metal_search: every admitted rate and window matches the CPU search code for code" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(20261017);
    const r = prng.random();
    const n_tiles = 4;
    var tiles: [n_tiles * tile_len]f32 = undefined;
    for (0..tile_len * 2) |i| tiles[i] = r.floatNorm(f32);
    @memset(tiles[tile_len * 2 .. tile_len * 3], 0);
    for (tile_len * 3..tile_len * 4) |i| tiles[i] = r.floatNorm(f32) * (if (i % 7 == 0) @as(f32, 3.0) else @as(f32, 0.5));

    const spec1 = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15");
    const spec1_16 = @import("sushi_trellis").codebook_tables.indexOf("spec1-w16");
    const Case = struct { dec: format.Decode, n: u32 };
    const cases = [_]Case{
        // All 5 windows across SPEC1: pairs (w15, n=24), 256-thread (w13/w14), global_costs (w16), and n=128.
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1 }, .n = 24 },
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1 }, .n = 32 },
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1 }, .n = 48 },
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1 }, .n = 128 },
        .{ .dec = .{ .codebook = .spec1, .window = .w13, .table = spec1 }, .n = 40 },
        .{ .dec = .{ .codebook = .spec1, .window = .w14, .table = spec1 }, .n = 48 },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 }, .n = 24 },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 }, .n = 32 },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 }, .n = 64 },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 }, .n = 80 },
        .{ .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_16 }, .n = 40 },
        .{ .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_16 }, .n = 64 },
        .{ .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_16 }, .n = 96 },
    };
    const Job = struct { ci: usize, ti: usize };
    var jobs: [cases.len * n_tiles]Job = undefined;
    var n_jobs: usize = 0;
    // Schedule the slowest windows (w16, w15, ...) first so worker threads finish evenly while the GPU runs.
    var wbits: u32 = 16;
    while (wbits >= 12) : (wbits -= 1) {
        for (cases, 0..) |c, ci| {
            if (!encode.searchable(c.dec, .{ .n = c.n }) or c.dec.window.bits() != wbits) continue;
            for (0..n_tiles) |ti| {
                jobs[n_jobs] = .{ .ci = ci, .ti = ti };
                n_jobs += 1;
            }
        }
    }
    const want_packed = try t.allocator.alloc([n_tiles][128]u16, cases.len);
    defer t.allocator.free(want_packed);
    const want_recon = try t.allocator.alloc([n_tiles][tile_len]f32, cases.len);
    defer t.allocator.free(want_recon);

    const CpuCtx = struct {
        alloc: std.mem.Allocator,
        cases: []const Case,
        jobs: []const Job,
        tiles: []const f32,
        want_packed: [][n_tiles][128]u16,
        want_recon: [][n_tiles][tile_len]f32,
        next: std.atomic.Value(usize),
        failed: std.atomic.Value(bool),

        fn work(self: *@This()) void {
            var cur_ci: ?usize = null;
            var cur_enc: ?encode.Encoder = null;
            defer if (cur_enc) |*e| e.deinit();
            while (true) {
                if (self.failed.load(.monotonic)) break;
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.jobs.len) break;
                const j = self.jobs[idx];
                const c = self.cases[j.ci];
                if (cur_ci != j.ci) {
                    if (cur_enc) |*e| {
                        e.deinit();
                        cur_enc = null;
                        cur_ci = null;
                    }
                    cur_enc = encode.Encoder.init(self.alloc, .{ .n = c.n }, c.dec) catch {
                        self.failed.store(true, .release);
                        return;
                    };
                    cur_ci = j.ci;
                }
                _ = cur_enc.?.encodeTile(
                    self.tiles[j.ti * tile_len ..][0..tile_len],
                    self.want_packed[j.ci][j.ti][0..c.n],
                    &self.want_recon[j.ci][j.ti],
                ) catch {
                    self.failed.store(true, .release);
                    return;
                };
            }
        }
    };
    var cpu_ctx: CpuCtx = .{
        .alloc = t.allocator,
        .cases = &cases,
        .jobs = jobs[0..n_jobs],
        .tiles = &tiles,
        .want_packed = want_packed,
        .want_recon = want_recon,
        .next = .init(0),
        .failed = .init(false),
    };
    const n_workers = @min(@min(n_jobs, std.Thread.getCpuCount() catch 4), 8);
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    for (0..n_workers) |wi| {
        threads[wi] = std.Thread.spawn(.{}, CpuCtx.work, .{&cpu_ctx}) catch break;
        spawned += 1;
    }

    const got_packed = try t.allocator.alloc([n_tiles][128]u16, cases.len);
    defer t.allocator.free(got_packed);
    const got_recon = try t.allocator.alloc([n_tiles][tile_len]f32, cases.len);
    defer t.allocator.free(got_recon);
    for (cases, 0..) |c, ci| {
        const rate = format.Rate{ .n = c.n };
        const dec = c.dec;
        if (!encode.searchable(dec, rate)) {
            try t.expect(dec.codebook.tabledHashMask() and c.n > 64);
            try expectError(error.CodebookUnsupported, encode.Encoder.init(t.allocator, rate, dec));
            continue;
        }
        const gp = try t.allocator.alloc(u16, n_tiles * c.n);
        defer t.allocator.free(gp);
        const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(gr);
        try encodeTiles(t.allocator, rate, dec, &tiles, gp, gr, encode.full_pin_pass);
        for (0..n_tiles) |ti| {
            @memcpy(got_packed[ci][ti][0..c.n], gp[ti * c.n ..][0..c.n]);
            @memcpy(&got_recon[ci][ti], gr[ti * tile_len ..][0..tile_len]);
            var decoded: [tile_len]u16 = undefined;
            format.decodeTile(gp[ti * c.n ..][0..c.n], rate, dec, &decoded);
            for (gr[ti * tile_len ..][0..tile_len], decoded) |rv, dv| {
                try t.expectEqual(format.f32ToF16Bits(rv), dv);
            }
        }
    }
    cpu_ctx.work();
    for (threads[0..spawned]) |th| th.join();
    spawned = 0;
    try t.expect(!cpu_ctx.failed.load(.acquire));

    for (cases, 0..) |c, ci| {
        if (!encode.searchable(c.dec, .{ .n = c.n })) continue;
        for (0..n_tiles) |ti| {
            try t.expectEqualSlices(u16, want_packed[ci][ti][0..c.n], got_packed[ci][ti][0..c.n]);
            try t.expectEqualSlices(f32, &want_recon[ci][ti], &got_recon[ci][ti]);
        }
    }
}

test "metal_search: the 1024-thread single-cost plan needs 1024 threads and a lower pipeline limit plans another" {
    const t = std.testing;
    const dec = format.Decode{ .codebook = .spec1, .window = .w15, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    // K2 runs the single-cost plan and K1.5 its paired steps; both need all 1024 threads.
    for ([_]u32{ 32, 24 }) |n| {
        const rate = format.Rate{ .n = n };
        const wide = try buildPlan(rate, dec, 1024);
        try t.expect(wide.single_costs);
        try t.expectEqual(n == 24, wide.pairs);
        try t.expectEqual(@as(u32, 1024), wide.threads);
        for ([_]u32{ 832, 640, 384, 256 }) |limit| {
            const plan = try buildPlan(rate, dec, limit);
            try t.expect(!plan.single_costs and !plan.pairs);
            try t.expect(plan.threads <= limit);
        }
    }
}

test "metal_search: a pipeline limit below the launch size searches the same codes at a smaller threadgroup" {
    try metal_ctx.requireGpu();
    spec1_wava_override = 0;
    defer spec1_wava_override = null;
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(20261019);
    const r = prng.random();
    const n_tiles = 3;
    var tiles: [n_tiles * tile_len]f32 = undefined;
    for (&tiles) |*v| v.* = r.floatNorm(f32);
    const spec1 = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15");
    const Case = struct { n: u32, dec: format.Decode, pin_pass: u32 = encode.full_pin_pass };
    const cases = [_]Case{
        .{ .n = 32, .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 } },
        .{ .n = 40, .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 } },
        .{ .n = 32, .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1 } },
        .{ .n = 24, .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 }, .pin_pass = encode.default_pin_pass },
        .{ .n = 32, .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 }, .pin_pass = encode.default_pin_pass },
        .{ .n = 128, .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1 } },
    };
    const caps = [_]u32{ 2048, 832, 384, 128 };
    const want_packed = try t.allocator.alloc([n_tiles][128]u16, cases.len);
    defer t.allocator.free(want_packed);
    const want_recon = try t.allocator.alloc([n_tiles][tile_len]f32, cases.len);
    defer t.allocator.free(want_recon);
    const CpuCtx = struct {
        alloc: std.mem.Allocator,
        cases: []const Case,
        tiles: []const f32,
        want_packed: [][n_tiles][128]u16,
        want_recon: [][n_tiles][tile_len]f32,
        next: std.atomic.Value(usize),
        failed: std.atomic.Value(bool),

        fn work(self: *@This()) void {
            var cur_ci: ?usize = null;
            var cur_enc: ?encode.Encoder = null;
            defer if (cur_enc) |*e| e.deinit();
            const total = self.cases.len * n_tiles;
            while (true) {
                if (self.failed.load(.monotonic)) break;
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= total) break;
                const ci = idx / n_tiles;
                const ti = idx % n_tiles;
                const c = self.cases[ci];
                if (cur_ci != ci) {
                    if (cur_enc) |*e| {
                        e.deinit();
                        cur_enc = null;
                        cur_ci = null;
                    }
                    cur_enc = encode.Encoder.initPinned(self.alloc, .{ .n = c.n }, c.dec, c.pin_pass) catch {
                        self.failed.store(true, .release);
                        return;
                    };
                    cur_ci = ci;
                }
                _ = cur_enc.?.encodeTile(
                    self.tiles[ti * tile_len ..][0..tile_len],
                    self.want_packed[ci][ti][0..c.n],
                    &self.want_recon[ci][ti],
                ) catch {
                    self.failed.store(true, .release);
                    return;
                };
            }
        }
    };
    var cpu_ctx: CpuCtx = .{
        .alloc = t.allocator,
        .cases = &cases,
        .tiles = &tiles,
        .want_packed = want_packed,
        .want_recon = want_recon,
        .next = .init(0),
        .failed = .init(false),
    };
    const n_workers = @min(@min(cases.len * n_tiles, std.Thread.getCpuCount() catch 4), 8);
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    for (0..n_workers) |wi| {
        threads[wi] = std.Thread.spawn(.{}, CpuCtx.work, .{&cpu_ctx}) catch break;
        spawned += 1;
    }

    const got_packed = try t.allocator.alloc([caps.len][n_tiles][128]u16, cases.len);
    defer t.allocator.free(got_packed);
    const got_recon = try t.allocator.alloc([caps.len][n_tiles][tile_len]f32, cases.len);
    defer t.allocator.free(got_recon);
    // 832 and 384 are limits an M2 Pro reports. An M5 never refuses a plan, so the retry itself runs in the gpu_factor test.
    for (cases, 0..) |c, ci| {
        const rate = format.Rate{ .n = c.n };
        const dec = c.dec;
        const gp = try t.allocator.alloc(u16, n_tiles * c.n);
        defer t.allocator.free(gp);
        const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(gr);
        for (caps, 0..) |cap, k| {
            var search = try Search.submitCapped(t.allocator, null, rate, dec, &tiles, true, c.pin_pass, cap);
            defer search.deinit();
            try search.collect(null, gp, gr);
            for (0..n_tiles) |ti| {
                @memcpy(got_packed[ci][k][ti][0..c.n], gp[ti * c.n ..][0..c.n]);
                @memcpy(&got_recon[ci][k][ti], gr[ti * tile_len ..][0..tile_len]);
            }
        }
    }
    cpu_ctx.work();
    for (threads[0..spawned]) |th| th.join();
    spawned = 0;
    try t.expect(!cpu_ctx.failed.load(.acquire));

    for (cases, 0..) |c, ci| {
        for (0..caps.len) |k| {
            for (0..n_tiles) |ti| {
                try t.expectEqualSlices(u16, want_packed[ci][ti][0..c.n], got_packed[ci][k][ti][0..c.n]);
                try t.expectEqualSlices(f32, &want_recon[ci][ti], &got_recon[ci][k][ti]);
            }
        }
    }
}

test "metal_search: full tensor LDLQ and global scale match the CPU quantizer code for code" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    var file = try st.parse(t.allocator, st.tensor);
    defer file.deinit(t.allocator);
    const fx_in = 256;
    const fx_out = 128;
    const w_raw = st.slice(f16, file.tensors.get("W").?);
    const h_raw = st.slice(f16, file.tensors.get("H").?);
    const w = try t.allocator.alloc(f32, fx_in * fx_out);
    defer t.allocator.free(w);
    for (w, w_raw) |*o, v| o.* = @floatCast(v);
    const h_full = try t.allocator.alloc(f32, fx_in * fx_in);
    defer t.allocator.free(h_full);
    for (h_full, h_raw) |*o, v| o.* = @floatCast(v);

    const spec1_tid = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15");
    const Config = struct { dec: format.Decode, n: u32, rows: usize, mode: quantize.OutScales };
    const configs = [_]Config{
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1_tid }, .n = 32, .rows = 256, .mode = .auto },
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1_tid }, .n = 40, .rows = 256, .mode = .always },
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1_tid }, .n = 24, .rows = 256, .mode = .never },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1_tid }, .n = 40, .rows = 128, .mode = .auto },
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1_tid }, .n = 64, .rows = 128, .mode = .always },
    };
    const sign_out = st.slice(f32, file.tensors.get("sign_out").?);
    // Pre-build each config's H submatrix and kick off the heavy w15/n40 CPU reference on a background
    // thread immediately so it overlaps all other configs' GPU + CPU work.
    var hs: [configs.len][]f32 = undefined;
    var hs_made: usize = 0;
    defer for (hs[0..hs_made]) |hb| t.allocator.free(hb);
    for (configs, 0..) |c, ci| {
        hs[ci] = try t.allocator.alloc(f32, c.rows * c.rows);
        hs_made += 1;
        for (0..c.rows) |i| @memcpy(hs[ci][i * c.rows ..][0..c.rows], h_full[i * fx_in ..][0..c.rows]);
    }
    const RefJob = struct {
        alloc: std.mem.Allocator,
        w: []const f32,
        h: []const f32,
        rows: usize,
        sign_in: []const f32,
        sign_out: []const f32,
        rate: format.Rate,
        dec: format.Decode,
        mode: quantize.OutScales,
        result: ?quantize.Quantized = null,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            self.result = cpuQuantizeTensorParallel(self.alloc, self.w, self.h, self.rows, fx_out, self.sign_in, self.sign_out, self.rate, self.dec, self.mode) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var ref_jobs: [configs.len]RefJob = undefined;
    var ref_threads: [configs.len]?std.Thread = @splat(null);
    defer {
        for (&ref_threads) |*mt| if (mt.*) |th| th.join();
        for (&ref_jobs) |*rj| if (rj.result) |*rq| rq.deinit(t.allocator);
    }
    for (configs, 0..) |c, ci| {
        const sign_in = st.slice(f32, file.tensors.get(if (c.rows == 256) "sign_in_r256" else "sign_in_r128").?);
        ref_jobs[ci] = .{
            .alloc = t.allocator,
            .w = w[0 .. c.rows * fx_out],
            .h = hs[ci],
            .rows = c.rows,
            .sign_in = sign_in,
            .sign_out = sign_out,
            .rate = .{ .n = c.n },
            .dec = c.dec,
            .mode = c.mode,
        };
    }
    // Launch w15/n40 (config 3) first so it starts immediately while GPU runs all 5 configs.
    const launch_order = [_]usize{ 3, 0, 1, 2, 4 };
    for (launch_order) |ci| {
        ref_threads[ci] = std.Thread.spawn(.{}, RefJob.run, .{&ref_jobs[ci]}) catch null;
    }

    var gpu_qs: [configs.len]?quantize.Quantized = @splat(null);
    defer for (&gpu_qs) |*mq| if (mq.*) |*q| q.deinit(t.allocator);
    for (configs, 0..) |c, ci| {
        const sign_in = st.slice(f32, file.tensors.get(if (c.rows == 256) "sign_in_r256" else "sign_in_r128").?);
        gpu_qs[ci] = try quantizeTensor(t.allocator, w[0 .. c.rows * fx_out], hs[ci], c.rows, fx_out, sign_in, sign_out, .{ .n = c.n }, c.dec, c.mode, null);
    }
    for (0..configs.len) |ci| {
        if (ref_threads[ci]) |th| {
            th.join();
            ref_threads[ci] = null;
        } else {
            ref_jobs[ci].run();
        }
        if (ref_jobs[ci].err) |e| return e;
        const want = ref_jobs[ci].result.?;
        const q = gpu_qs[ci].?;
        try t.expectEqualSlices(u16, want.packed_out, q.packed_out);
        try t.expectEqualSlices(u16, want.suh, q.suh);
        try t.expectEqualSlices(u16, want.svh, q.svh);
        try t.expectApproxEqAbs(want.g, q.g, 1e-5);
    }
}

test "metal_search: a Flash-Next sized tensor quantizes near its source at K1.5 and K2.5" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    var fast_gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = true, .stack_trace_frames = 0 }) = .{};
    var fast_gpa_deinited = false;
    defer if (!fast_gpa_deinited) {
        _ = fast_gpa.deinit();
    };
    const alloc = fast_gpa.allocator();
    {
        const in = 2560;
        const out = 640;
        const w = try alloc.alloc(f32, in * out);
        defer alloc.free(w);
        const n_chunks: usize = 8;
        const total = in * out;
        const chunk = (total + n_chunks - 1) / n_chunks;
        const Fill = struct {
            fn run(slice: []f32, seed: u64) void {
                var p = std.Random.DefaultPrng.init(seed);
                const rr = p.random();
                for (slice) |*v| v.* = rr.floatNorm(f32) * 0.02;
            }
        };
        var threads: [n_chunks - 1]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..n_chunks - 1) |tid| {
            const lo = tid * chunk;
            const hi = @min(lo + chunk, total);
            if (lo >= hi) continue;
            threads[spawned] = std.Thread.spawn(.{}, Fill.run, .{ w[lo..hi], 2560 + tid }) catch {
                Fill.run(w[lo..hi], 2560 + tid);
                continue;
            };
            spawned += 1;
        }
        const last_lo = (n_chunks - 1) * chunk;
        if (last_lo < total) Fill.run(w[last_lo..total], 2560 + (n_chunks - 1));
        for (threads[0..spawned]) |th| th.join();
        const h = try alloc.alloc(f32, in * in);
        defer alloc.free(h);
        @memset(h, 0);
        for (0..in) |i| h[i * in + i] = 1;
        const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
        const both = try quantize.signs(alloc, 7, "language_model.model.layers.0.mlp.switch_mlp.gate_proj.e0", in + out);
        defer alloc.free(both);
        const jobs = [_]TensorJob{.{ .w = w, .h = h, .sign_in = both[0..in], .sign_out = both[in..] }};
        const pool = try Pool.init(alloc, @min(std.Thread.getCpuCount() catch 4, 8));
        defer pool.deinit();
        var prepared = try prepareBatch(alloc, pool, &jobs, in, out, .auto, .f32);
        defer prepared.deinit();
        const orig_inner = try alloc.dupe(f32, prepared.reg[0].inner);
        defer alloc.free(orig_inner);
        const decoded = try alloc.alloc(u16, in * out);
        defer alloc.free(decoded);
        for ([_]u32{ 24, 40 }, 0..) |n, idx| {
            if (idx > 0) @memcpy(prepared.reg[0].inner, orig_inner);
            var out_q: [1]quantize.Quantized = undefined;
            try finishBatch(alloc, pool, &prepared, .{ .n = n }, dec, encode.full_pin_pass, null, &out_q, null);
            var q = out_q[0];
            defer q.deinit(alloc);
            // `reconstructPublic` is block-separable across 128-row Hadamard strips; run strips in parallel on `pool`.
            const strips = in / 128;
            const strip_words = (128 / 16) * (out / 16) * n;
            const ReconCtx = struct {
                alloc: std.mem.Allocator,
                packed_out: []const u16,
                suh: []const u16,
                svh: []const u16,
                rate: format.Rate,
                dec: format.Decode,
                decoded: []u16,
                strip_words: usize,
                failed: std.atomic.Value(bool) = .init(false),

                fn run(self: *@This(), b: usize) void {
                    format.reconstructPublic(
                        self.alloc,
                        self.packed_out[b * self.strip_words ..][0..self.strip_words],
                        self.suh[b * 128 ..][0..128],
                        self.svh,
                        128,
                        out,
                        self.rate,
                        self.dec,
                        self.decoded[b * 128 * out ..][0 .. 128 * out],
                    ) catch {
                        self.failed.store(true, .release);
                    };
                }
            };
            var rctx = ReconCtx{
                .alloc = alloc,
                .packed_out = q.packed_out,
                .suh = q.suh,
                .svh = q.svh,
                .rate = .{ .n = n },
                .dec = dec,
                .decoded = decoded,
                .strip_words = strip_words,
            };
            pool.run(strips, &rctx, ReconCtx.run);
            try t.expect(!rctx.failed.load(.acquire));
            var num: f64 = 0;
            var den: f64 = 0;
            for (w, decoded) |wv, bits| {
                const d = @as(f64, format.f16BitsToF32(bits)) - wv;
                num += d * d;
                den += @as(f64, wv) * wv;
            }
            try t.expect(@sqrt(num / den) < 0.6);
        }
    }
    fast_gpa_deinited = true;
    if (fast_gpa.deinit() != .ok) return error.MemoryLeakDetected;
}

test "metal_search: a batch of tensors quantizes to the same bytes as one tensor at a time" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    var file = try st.parse(t.allocator, st.tensor);
    defer file.deinit(t.allocator);
    const in = 256;
    const out = 128;
    const w_raw = st.slice(f16, file.tensors.get("W").?);
    const h_raw = st.slice(f16, file.tensors.get("H").?);
    const batch = 3;
    var ws: [batch][]f32 = undefined;
    var signs_in: [batch][]f32 = undefined;
    var signs_out: [batch][]f32 = undefined;
    var jobs: [batch]TensorJob = undefined;
    const h = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h);
    for (h, h_raw) |*o, v| o.* = @floatCast(v);
    for (0..batch) |b| {
        ws[b] = try t.allocator.alloc(f32, in * out);
        for (ws[b], w_raw, 0..) |*o, v, i| o.* = @as(f32, @floatCast(v)) * (1.0 + 0.25 * @as(f32, @floatFromInt(b))) + 0.001 * @as(f32, @floatFromInt((i * 7 + b) % 5));
        const both = try quantize.signs(t.allocator, 100 + b, "batch", in + out);
        signs_in[b] = both;
        signs_out[b] = both[in..];
        jobs[b] = .{ .w = ws[b], .h = h, .sign_in = both[0..in], .sign_out = both[in..] };
    }
    defer for (0..batch) |b| {
        t.allocator.free(ws[b]);
        t.allocator.free(signs_in[b]);
    };

    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    var got: [batch]quantize.Quantized = undefined;
    try quantizeBatch(t.allocator, &jobs, in, out, rate, dec, .auto, null, &got);
    defer for (&got) |*q| q.deinit(t.allocator);
    for (jobs, got) |job, g| {
        var want = try quantizeTensor(t.allocator, job.w, job.h, in, out, job.sign_in, job.sign_out, rate, dec, .auto, null);
        defer want.deinit(t.allocator);
        try t.expectEqualSlices(u16, want.packed_out, g.packed_out);
        try t.expectEqualSlices(u16, want.suh, g.suh);
        try t.expectEqualSlices(u16, want.svh, g.svh);
        try t.expectEqual(want.g, g.g);
    }
}

/// Parallel test helper bit-identical to `quantize.quantizeNamed`: distributes independent `encodeTile` calls
/// across a persistent worker pool while keeping `globalScale` SSE accumulation and `ldlq` feedback exact.
fn cpuQuantizeNamedParallel(
    allocator: std.mem.Allocator,
    w: []const f32,
    h: []const f32,
    in: usize,
    out: usize,
    seed: u64,
    name: []const u8,
    rate: format.Rate,
    dec: format.Decode,
    mode: quantize.OutScales,
) !quantize.Quantized {
    const both = try quantize.signs(allocator, seed, name, in + out);
    defer allocator.free(both);
    return cpuQuantizeTensorParallel(allocator, w, h, in, out, both[0..in], both[in..], rate, dec, mode);
}

fn cpuQuantizeTensorParallel(
    allocator: std.mem.Allocator,
    w: []const f32,
    h: []const f32,
    in: usize,
    out: usize,
    sign_in: []const f32,
    sign_out: []const f32,
    rate: format.Rate,
    dec: format.Decode,
    mode: quantize.OutScales,
) !quantize.Quantized {
    const hdiag = try allocator.alloc(f32, in);
    defer allocator.free(hdiag);
    for (hdiag, 0..) |*d, i| d.* = h[i * in + i];
    var reg = try quantize.regularize(allocator, w, in, out, sign_in, sign_out, mode, hdiag);
    defer reg.deinit(allocator);
    const l = try allocator.alloc(f32, h.len);
    defer allocator.free(l);
    const db = if (quantize.svhRefitEnabled()) try allocator.alloc(f32, in * 16) else null;
    defer if (db) |blocks| allocator.free(blocks);
    {
        const rotated = try allocator.alloc(f64, h.len);
        defer allocator.free(rotated);
        try quantize.rotatedHessianInto(rotated, h, reg.suh);
        try quantize.factorRotated(null, allocator, l, db, rotated, in);
    }

    const n_workers = @max(@as(usize, 1), @min(std.Thread.getCpuCount() catch 4, 16));
    const encoders = try allocator.alloc(encode.Encoder, n_workers);
    defer allocator.free(encoders);
    var made_enc: usize = 0;
    defer for (encoders[0..made_enc]) |*e| e.deinit();
    while (made_enc < n_workers) : (made_enc += 1) encoders[made_enc] = try encode.Encoder.init(allocator, rate, dec);
    const scratches = try allocator.alloc(u16, n_workers * rate.n);
    defer allocator.free(scratches);

    const pool = try Pool.init(allocator, if (n_workers > 1) n_workers - 1 else 0);
    defer pool.deinit();

    // Exact globalScale sample tiles (`quantize.globalScale`).
    const use_v2 = quantize.gScaleV2Enabled();
    const coords = try quantize.sampleScaleTileCoords(allocator, reg.inner, in, out, use_v2);
    defer allocator.free(coords);
    const g_tiles = try allocator.alloc([tile_len]f32, coords.len);
    defer allocator.free(g_tiles);
    for (coords, g_tiles) |coord, *tile| {
        const r0 = coord.tk * 16;
        const c0 = coord.tn * 16;
        for (0..16) |r| @memcpy(tile[r * 16 ..][0..16], reg.inner[(r0 + r) * out + c0 ..][0..16]);
    }
    const recon_tiles = try allocator.alloc([tile_len]f32, g_tiles.len);
    defer allocator.free(recon_tiles);

    const EncSlots = struct {
        encoders: []encode.Encoder,
        scratches: []u16,
        rate_n: usize,
        busy: std.atomic.Value(u32),

        fn acquire(self: *@This()) usize {
            while (true) {
                const cur = self.busy.load(.acquire);
                const free = ~cur;
                const slot: usize = @ctz(free);
                std.debug.assert(slot < self.encoders.len);
                const bit: u32 = @as(u32, 1) << @intCast(slot);
                if (self.busy.cmpxchgWeak(cur, cur | bit, .acquire, .monotonic) == null) return slot;
            }
        }

        fn release(self: *@This(), slot: usize) void {
            const bit: u32 = @as(u32, 1) << @intCast(slot);
            _ = self.busy.fetchAnd(~bit, .release);
        }
    };
    var enc_slots: EncSlots = .{ .encoders = encoders, .scratches = scratches, .rate_n = rate.n, .busy = .init(0) };

    const ScoreRunner = struct {
        slots: *EncSlots,
        tiles: []const [tile_len]f32,
        recons: [][tile_len]f32,
        tile_stride: usize = 1,
        g: f32,
        failed: std.atomic.Value(bool),

        fn run(self: *@This(), out_i: usize) void {
            const ti = out_i * self.tile_stride;
            const s_idx = self.slots.acquire();
            defer self.slots.release(s_idx);
            var scaled: [tile_len]f32 = undefined;
            for (&scaled, self.tiles[ti]) |*o, v| o.* = v * self.g;
            const sc = self.slots.scratches[s_idx * self.slots.rate_n ..][0..self.slots.rate_n];
            _ = self.slots.encoders[s_idx].encodeTile(&scaled, sc, &self.recons[out_i]) catch {
                self.failed.store(true, .release);
            };
        }

        fn eval(self: *@This(), pl: *Pool, g: f32, tile_stride: usize) !f64 {
            const n_eval = (self.tiles.len + tile_stride - 1) / tile_stride;
            self.g = g;
            self.tile_stride = tile_stride;
            pl.run(n_eval, self, run);
            if (self.failed.load(.acquire)) return error.EncodeFailed;
            // Exact per-tile f64 reduction order matching `quantize.globalScale`.
            var sse: f64 = 0;
            for (0..n_eval) |out_i| {
                const tile = self.tiles[out_i * tile_stride];
                const recon = self.recons[out_i];
                var t_sse: f64 = 0;
                for (recon, tile) |rv, v| {
                    const d = rv / g - v;
                    t_sse += @as(f64, d * d);
                }
                sse += t_sse;
            }
            return sse / @as(f64, @floatFromInt(n_eval * tile_len));
        }
    };
    var scorer: ScoreRunner = .{ .slots = &enc_slots, .tiles = g_tiles, .recons = recon_tiles, .g = 1, .failed = .init(false) };

    const g: f32 = if (use_v2) blk: {
        var best_c: usize = 0;
        var best_c_mse: f64 = std.math.inf(f64);
        for (quantize.g_scale_coarse_grid, 0..) |gv, i| {
            const mse = try scorer.eval(pool, gv, 3);
            if (quantize.isBetterFinite(mse, best_c_mse)) {
                best_c_mse = mse;
                best_c = i;
            }
        }
        const fine = quantize.gScaleFineGrid(quantize.g_scale_coarse_grid[best_c]);
        var mse2: [quantize.g_scale_fine_count]f64 = undefined;
        var best_f: usize = 0;
        for (fine, 0..) |gv, i| {
            mse2[i] = try scorer.eval(pool, gv, 1);
            if (quantize.isBetterFinite(mse2[i], mse2[best_f])) best_f = i;
        }
        const cand = quantize.gScaleParabolicFit(fine, mse2);
        if (cand != fine[best_f]) {
            const cand_mse = try scorer.eval(pool, cand, 1);
            if (quantize.isBetterOrEqFinite(cand_mse, mse2[best_f])) break :blk cand;
        }
        break :blk fine[best_f];
    } else blk: {
        const g_scale_tol = 0.03;
        const g_scale_max_evals = 10;
        const resphi64: f64 = 2.0 - (1.0 + @sqrt(5.0)) / 2.0;
        const resphi: f32 = @floatCast(resphi64);
        const bracket = quantize.gScaleBracket(dec.codebook);
        var a: f32 = bracket[0];
        var b: f32 = bracket[1];
        var x1 = a + resphi * (b - a);
        var x2 = b - resphi * (b - a);
        var f1 = try scorer.eval(pool, x1, 1);
        var f2 = try scorer.eval(pool, x2, 1);
        var width: f64 = @as(f64, bracket[1]) - @as(f64, bracket[0]);
        var steps: usize = 0;
        while (width > g_scale_tol and steps < g_scale_max_evals - 2) : (steps += 1) {
            width *= 1.0 - resphi64;
        }
        for (0..steps) |_| {
            const left = f1 < f2;
            const a_n = if (left) a else x1;
            const b_n = if (left) x2 else b;
            const probe = if (left) a_n + resphi * (b_n - a_n) else b_n - resphi * (b_n - a_n);
            const fp = try scorer.eval(pool, probe, 1);
            a = a_n;
            b = b_n;
            if (left) {
                x2 = x1;
                f2 = f1;
                x1 = probe;
                f1 = fp;
            } else {
                x1 = x2;
                f1 = f2;
                x2 = probe;
                f2 = fp;
            }
        }
        break :blk (a + b) / 2.0;
    };
    const tk_total = in / 16;
    const tn_total = out / 16;
    for (reg.inner) |*v| v.* *= g;

    const packed_out = try allocator.alloc(u16, tk_total * tn_total * rate.n);
    errdefer allocator.free(packed_out);
    const rec = try allocator.alloc(f32, in * out);
    defer allocator.free(rec);
    @memset(rec, 0);
    const prod = try allocator.alloc(f32, in * out);
    defer allocator.free(prod);
    @memset(prod, 0);
    const comp = try allocator.alloc(f32, 16 * out);
    defer allocator.free(comp);
    const err_row = try allocator.alloc(f32, out);
    defer allocator.free(err_row);

    const LdlqStepRunner = struct {
        slots: *EncSlots,
        comp: []const f32,
        rec: []f32,
        packed_out: []u16,
        cols: usize,
        out_tiles: usize,
        row_base: usize,
        tk: usize,
        failed: std.atomic.Value(bool),

        fn run(self: *@This(), tn: usize) void {
            const s_idx = self.slots.acquire();
            defer self.slots.release(s_idx);
            var tile: [tile_len]f32 = undefined;
            for (0..16) |r| @memcpy(tile[r * 16 ..][0..16], self.comp[r * self.cols + tn * 16 ..][0..16]);
            var tile_rec: [tile_len]f32 = undefined;
            const n = self.slots.rate_n;
            _ = self.slots.encoders[s_idx].encodeTile(&tile, self.packed_out[(self.tk * self.out_tiles + tn) * n ..][0..n], &tile_rec) catch {
                self.failed.store(true, .release);
                return;
            };
            for (0..16) |r| @memcpy(self.rec[(self.row_base + r) * self.cols + tn * 16 ..][0..16], tile_rec[r * 16 ..][0..16]);
        }
    };
    var ldlq_runner: LdlqStepRunner = .{
        .slots = &enc_slots,
        .comp = comp,
        .rec = rec,
        .packed_out = packed_out,
        .cols = out,
        .out_tiles = tn_total,
        .row_base = 0,
        .tk = 0,
        .failed = .init(false),
    };

    var j = in;
    while (j > 0) {
        const i = j -| 128;
        const chunk = j - i;
        var bj = chunk;
        while (bj > 0) : (bj -= 16) {
            const bi = bj -| 16;
            const height = bj - bi;
            @memcpy(comp[0 .. height * out], prod[(i + bi) * out ..][0 .. height * out]);
            for (bj..chunk) |m| {
                for (err_row, reg.inner[(i + m) * out ..][0..out], rec[(i + m) * out ..][0..out]) |*e, wv, rv| e.* = wv - rv;
                for (0..height) |r| {
                    const lv = l[(i + m) * in + i + bi + r];
                    for (comp[r * out ..][0..out], err_row) |*c, e| c.* = @mulAdd(f32, lv, e, c.*);
                }
            }
            for (0..height) |r| for (comp[r * out ..][0..out], reg.inner[(i + bi + r) * out ..][0..out]) |*c, wv| {
                c.* = wv + c.*;
            };
            ldlq_runner.row_base = i + bi;
            ldlq_runner.tk = (i + bi) / 16;
            pool.run(tn_total, &ldlq_runner, LdlqStepRunner.run);
            if (ldlq_runner.failed.load(.acquire)) return error.EncodeFailed;
        }
        if (i > 0) {
            for (0..chunk) |m| {
                for (err_row, reg.inner[(i + m) * out ..][0..out], rec[(i + m) * out ..][0..out]) |*e, wv, rv| e.* = wv - rv;
                for (0..i) |r| {
                    const lv = l[(i + m) * in + r];
                    for (prod[r * out ..][0..out], err_row) |*c, e| c.* = @mulAdd(f32, lv, e, c.*);
                }
            }
        }
        j = i;
    }

    const suh = try allocator.alloc(u16, in);
    errdefer allocator.free(suh);
    for (suh, reg.suh) |*o, v| o.* = format.f32ToF16Bits(v / g);
    const svh = try allocator.alloc(u16, out);
    errdefer allocator.free(svh);
    for (svh, reg.svh) |*o, v| o.* = format.f32ToF16Bits(v);
    if (db) |blocks| {
        _ = try quantize.refitSvhFromLd(allocator, reg.inner, rec, l, blocks, reg.suh, suh, reg.svh, g, in, out, svh);
    }
    return .{ .packed_out = packed_out, .suh = suh, .svh = svh, .g = g };
}

test "metal_search: parallel CPU reference helper matches quantize.quantizeNamed byte for byte" {
    const t = std.testing;
    const in = 128;
    const out = 128;
    var prng = std.Random.DefaultPrng.init(0x128128);
    const r = prng.random();
    const w = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w);
    for (w) |*v| v.* = r.floatNorm(f32) * 0.02;
    const h = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h);
    @memset(h, 0);
    for (0..in) |i| h[i * in + i] = 1.0 + 0.01 * @as(f32, @floatFromInt(i % 7));
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = comptime @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    const SerialJob = struct {
        alloc: std.mem.Allocator,
        w: []const f32,
        h: []const f32,
        result: ?quantize.Quantized = null,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            self.result = quantize.quantizeNamed(self.alloc, self.w, self.h, in, out, 5, "parity", rate, dec, .auto) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var serial_job: SerialJob = .{ .alloc = t.allocator, .w = w, .h = h };
    const serial_thread: ?std.Thread = std.Thread.spawn(.{}, SerialJob.run, .{&serial_job}) catch null;
    var serial_joined = false;
    defer {
        if (!serial_joined) if (serial_thread) |th| th.join();
        if (serial_job.result) |*sr| sr.deinit(t.allocator);
    }
    if (serial_thread == null) SerialJob.run(&serial_job);
    var parallel = try cpuQuantizeNamedParallel(t.allocator, w, h, in, out, 5, "parity", rate, dec, .auto);
    defer parallel.deinit(t.allocator);
    if (serial_thread) |th| {
        th.join();
        serial_joined = true;
    }
    if (serial_job.err) |e| return e;
    const serial = serial_job.result.?;
    try t.expectEqualSlices(u16, serial.packed_out, parallel.packed_out);
    try t.expectEqualSlices(u16, serial.suh, parallel.suh);
    try t.expectEqualSlices(u16, serial.svh, parallel.svh);
    try t.expectEqual(serial.g, parallel.g);
}

test "metal_search: a tensor of several 128-row chunks quantizes to the CPU quantizer's bytes at SPEC1 and GPU PAIR1 matches fixtures" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const in = 512;
    const out = 128;
    var prng = std.Random.DefaultPrng.init(512);
    const r = prng.random();
    const w = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w);
    for (w) |*v| v.* = r.floatNorm(f32) * 0.02;
    const x = try t.allocator.alloc(f32, in * 24);
    defer t.allocator.free(x);
    for (x) |*v| v.* = r.floatNorm(f32);
    const h = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h);
    if (comptime builtin.os.tag == .macos) {
        const blas = struct {
            extern "c" fn cblas_ssyrk(order: c_int, uplo: c_int, transpose: c_int, n: c_int, k: c_int, alpha: f32, a: [*]const f32, lda: c_int, beta: f32, c: [*]f32, ldc: c_int) void;
        };
        blas.cblas_ssyrk(cblas_row_major, 122, cblas_no_trans, @intCast(in), 24, 1.0, x.ptr, 24, 0.0, h.ptr, @intCast(in));
        for (0..in) |i| {
            h[i * in + i] += 0.05;
            for (0..i) |j| h[j * in + i] = h[i * in + j];
        }
    } else {
        for (0..in) |i| for (i..in) |j| {
            var acc: f32 = if (i == j) 0.05 else 0;
            for (0..24) |m| acc += x[i * 24 + m] * x[j * 24 + m];
            h[i * in + j] = acc;
            h[j * in + i] = acc;
        };
    }
    const rate_spec1 = format.Rate{ .n = 32 };
    const dec_spec1 = format.Decode{ .codebook = .spec1, .window = .w12, .table = comptime @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    // Run the pure-CPU reference quantization concurrently while the main thread runs GPU SPEC1 and PAIR1 checks.
    const RefJob = struct {
        alloc: std.mem.Allocator,
        w: []const f32,
        h: []const f32,
        result: ?quantize.Quantized = null,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            self.result = cpuQuantizeNamedParallel(self.alloc, self.w, self.h, in, out, 5, "chunks", rate_spec1, dec_spec1, .auto) catch |e| {
                self.err = e;
                return;
            };
        }
    };
    var ref_job: RefJob = .{ .alloc = t.allocator, .w = w, .h = h };
    var ref_thread: ?std.Thread = std.Thread.spawn(.{}, RefJob.run, .{&ref_job}) catch null;
    defer {
        if (ref_thread) |th| th.join();
        if (ref_job.result) |*q| q.deinit(t.allocator);
    }
    var got_spec1 = try quantizeNamed(t.allocator, w, h, in, out, 5, "chunks", rate_spec1, dec_spec1, .auto, null);
    defer got_spec1.deinit(t.allocator);

    const pair1: format.Decode = .{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };
    const n_tiles = pair_search.fixture_tiles;
    const per_rate = n_tiles * (tile_len * 4 + pair_search.pairs * 2 + tile_len * 4);
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    pair_wava_override = 0;
    defer pair_wava_override = null;
    for (pair_search.fixtures) |fx| {
        for ([_]u32{ 24, 28, 30, 32, 34, 36, 38, 40, 48, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            const base = fx.raw[(n - 24) / 2 * per_rate ..][0..per_rate];
            const tiles_b = base[0 .. n_tiles * tile_len * 4];
            const idx_b = base[tiles_b.len..][0 .. n_tiles * pair_search.pairs * 2];
            const q_b = base[tiles_b.len + idx_b.len ..];
            var row_tiles: [n_tiles * tile_len]f32 = undefined;
            for (0..n_tiles) |ti| {
                for (perm, 0..) |p, i| {
                    row_tiles[ti * tile_len + p] = pair_search.readF32(tiles_b, ti * tile_len + i);
                }
            }
            const got_packed = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(got_packed);
            var got_recon: [n_tiles * tile_len]f32 = undefined;
            try encodeTiles(t.allocator, rate, pair1, &row_tiles, got_packed, &got_recon, fx.pin * 2);
            var want_packed: [64]u16 = undefined;
            for (0..n_tiles) |ti| {
                var cws: [pair_search.pairs]u16 = undefined;
                for (&cws, 0..) |*cw, j| cw.* = std.mem.readInt(u16, idx_b[(ti * pair_search.pairs + j) * 2 ..][0..2], .little);
                var states: [tile_len]u16 = undefined;
                var ks: [tile_len]u8 = undefined;
                pair_search.expandScalar(rate, &cws, &states, &ks);
                encode.Encoder.packStates(rate, &ks, &states, want_packed[0..n]);
                try t.expectEqualSlices(u16, want_packed[0..n], got_packed[ti * n ..][0..n]);
                for (perm, 0..) |p, i| {
                    try t.expectEqual(@as(u32, @bitCast(pair_search.readF32(q_b, ti * tile_len + i))), @as(u32, @bitCast(got_recon[ti * tile_len + p])));
                }
            }
        }
    }

    if (ref_thread) |th| {
        th.join();
        ref_thread = null;
    } else {
        ref_job.run();
    }
    if (ref_job.err) |e| return e;
    const want_spec1 = ref_job.result.?;
    try t.expectEqualSlices(u16, want_spec1.packed_out, got_spec1.packed_out);
    try t.expectEqualSlices(u16, want_spec1.suh, got_spec1.suh);
    try t.expectEqualSlices(u16, want_spec1.svh, got_spec1.svh);
}

/// tr((W - What)^T H (W - What)) / tr(W^T H W): the error LDLQ minimizes, in the public basis.
fn hessianError(allocator: std.mem.Allocator, w: []const f32, decoded: []const u16, h: []const f32, in: usize, out: usize) !f64 {
    const d = try allocator.alloc(f64, in * out);
    defer allocator.free(d);
    for (d, w, decoded) |*o, wv, bits| o.* = @as(f64, format.f16BitsToF32(bits)) - wv;
    var num: f64 = 0;
    var den: f64 = 0;
    for (0..in) |i| for (0..in) |k| {
        const hv: f64 = h[i * in + k];
        if (hv == 0) continue;
        for (0..out) |c| {
            num += d[i * out + c] * hv * d[k * out + c];
            den += @as(f64, w[i * out + c]) * hv * w[k * out + c];
        }
    };
    return num / den;
}

test "metal_search: a float32 GPU factor quantizes as well as the float64 factor" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    var file = try st.parse(t.allocator, st.tensor);
    defer file.deinit(t.allocator);
    const in = 256;
    const out = 128;
    const w_raw = st.slice(f16, file.tensors.get("W").?);
    const h_raw = st.slice(f16, file.tensors.get("H").?);
    const h = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h);
    for (h, h_raw) |*o, v| o.* = @floatCast(v);
    const w = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w);
    for (w, w_raw) |*o, v| o.* = @floatCast(v);
    const both = try quantize.signs(t.allocator, 5, "factor32", in + out);
    defer t.allocator.free(both);
    const jobs = [_]TensorJob{.{ .w = w, .h = h, .sign_in = both[0..in], .sign_out = both[in..] }};
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };

    var want: [1]quantize.Quantized = undefined;
    try quantizeBatch(t.allocator, &jobs, in, out, rate, dec, .auto, null, &want);
    defer want[0].deinit(t.allocator);
    var prepared = try prepareBatch(t.allocator, null, &jobs, in, out, .auto, .f32);
    defer prepared.deinit();
    var got: [1]quantize.Quantized = undefined;
    try finishBatch(t.allocator, null, &prepared, rate, dec, encode.full_pin_pass, null, &got, null);
    defer got[0].deinit(t.allocator);
    try t.expectEqual(@as(usize, 0), prepared.factor_stats.fallbacks);

    var errs: [2]f64 = undefined;
    for ([_]quantize.Quantized{ want[0], got[0] }, &errs) |q, *e| {
        const decoded = try t.allocator.alloc(u16, in * out);
        defer t.allocator.free(decoded);
        try format.reconstructPublic(t.allocator, q.packed_out, q.suh, q.svh, in, out, rate, dec, decoded);
        e.* = try hessianError(t.allocator, w, decoded, h, in, out);
    }
    try t.expect(errs[1] <= errs[0] * 1.02);
}

test "metal_search: a shortened pin pass picks the reference search's codes, code for code" {
    spec1_wava_override = 0;
    defer spec1_wava_override = null;
    const t = std.testing;
    var fx = try encode.PinFixture.load(t.allocator);
    defer fx.deinit();
    const n_tiles = fx.tiles.len / tile_len;
    for (encode.pin_cases) |c| {
        const rate = format.Rate{ .n = c.n };
        const got = try t.allocator.alloc(u16, n_tiles * c.n);
        defer t.allocator.free(got);
        const exact = try t.allocator.alloc(u16, n_tiles * c.n);
        defer t.allocator.free(exact);
        try encodeTiles(t.allocator, rate, c.dec, fx.tiles, got, null, c.pin_pass);
        try encodeTiles(t.allocator, rate, c.dec, fx.tiles, exact, null, encode.full_pin_pass);
        for (0..n_tiles) |ti| {
            var want: [64]u16 = undefined;
            fx.packedTile(c, ti, want[0..c.n]);
            try t.expectEqualSlices(u16, want[0..c.n], got[ti * c.n ..][0..c.n]);
        }
        try t.expect(!std.mem.eql(u16, got, exact));
    }
}

test "metal_search: a pin pass outside the admitted set is refused by name" {
    const t = std.testing;
    const spec1_w15: format.Decode = .{ .codebook = .spec1, .window = .w15, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    var tile: [tile_len]f32 = @splat(0);
    var out: [32]u16 = undefined;
    for ([_]u32{ 0, 8, 24, 144 }) |a| {
        try expectError(error.PinPassUnsupported, encodeTiles(t.allocator, .{ .n = 32 }, spec1_w15, &tile, &out, null, a));
    }
}

test "metal_search: a shortened pin pass reaches the global scale and the LDLQ search" {
    const t = std.testing;
    var file = try st.parse(t.allocator, st.tensor);
    defer file.deinit(t.allocator);
    const in = 256;
    const out = 128;
    const w_raw = st.slice(f16, file.tensors.get("W").?);
    const h_raw = st.slice(f16, file.tensors.get("H").?);
    const h = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h);
    for (h, h_raw) |*o, v| o.* = @floatCast(v);
    const w = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w);
    for (w, w_raw) |*o, v| o.* = @floatCast(v);
    const both = try quantize.signs(t.allocator, 5, "pin", in + out);
    defer t.allocator.free(both);
    const jobs = [_]TensorJob{.{ .w = w, .h = h, .sign_in = both[0..in], .sign_out = both[in..] }};
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };

    var results: [2]quantize.Quantized = undefined;
    for ([_]u32{ encode.full_pin_pass, 32 }, &results) |a, *r| {
        var prepared = try prepareBatch(t.allocator, null, &jobs, in, out, .auto, .f64);
        defer prepared.deinit();
        var one: [1]quantize.Quantized = undefined;
        try finishBatch(t.allocator, null, &prepared, rate, dec, a, null, &one, null);
        r.* = one[0];
    }
    defer for (&results) |*r| r.deinit(t.allocator);
    try t.expect(!std.mem.eql(u16, results[0].packed_out, results[1].packed_out));
}

test "metal_search: the blocked feedback update equals the row-at-a-time loop bit for bit" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(91);
    const r = prng.random();
    const rows = 7;
    const cols = 64;
    const chunk = 128;
    const prod = try t.allocator.alloc(f32, rows * cols);
    defer t.allocator.free(prod);
    const want = try t.allocator.alloc(f32, rows * cols);
    defer t.allocator.free(want);
    const err = try t.allocator.alloc(f32, chunk * cols);
    defer t.allocator.free(err);
    const lt = try t.allocator.alloc(f32, rows * chunk);
    defer t.allocator.free(lt);
    for (prod, want) |*p, *w| {
        p.* = r.floatNorm(f32);
        w.* = p.*;
    }
    for (err) |*v| v.* = r.floatNorm(f32) * 1e-2;
    for (lt) |*v| v.* = r.floatNorm(f32) * 3;
    for (0..chunk) |m| for (0..rows) |row| {
        const lv = lt[row * chunk + m];
        for (want[row * cols ..][0..cols], err[m * cols ..][0..cols]) |*c, e| c.* = @mulAdd(f32, lv, e, c.*);
    };
    feedbackUpdate(prod, cols, err, lt, chunk);
    for (want, prod) |a, b| try t.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
}

test "metal_search: parallel argmin and backward decode match CPU oracle on tied and overflow tiles across all plan shapes" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n_tiles = 4;
    var tiles: [n_tiles * tile_len]f32 = undefined;
    // Tile 0: all zeros (dense ties); Tile 1: constant; Tile 2: extreme +/-1000 (every edge clamps to H_INF_F); Tile 3: alternating +/-500.
    @memset(tiles[0..tile_len], 0);
    @memset(tiles[tile_len .. tile_len * 2], 0.75);
    @memset(tiles[tile_len * 2 .. tile_len * 3], 1000.0);
    for (tile_len * 3..tile_len * 4) |i| tiles[i] = if (i % 2 == 0) 500.0 else -500.0;

    const spec1_w15 = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15");
    const spec1_w16 = @import("sushi_trellis").codebook_tables.indexOf("spec1-w16");
    const Case = struct { dec: format.Decode, n: u32 };
    const cases = [_]Case{
        // single_costs 1024t (alias_costs), pairs 1024t, plain 256t (alias_costs), plain 16t (<1 simdgroup, sh_scratch), global_costs 256t (sh_scratch).
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1_w15 }, .n = 40 },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1_w15 }, .n = 24 },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1_w15 }, .n = 48 },
        .{ .dec = .{ .codebook = .spec1, .window = .w12, .table = spec1_w15 }, .n = 128 },
        .{ .dec = .{ .codebook = .spec1, .window = .w16, .table = spec1_w16 }, .n = 24 },
    };
    const want_p = try t.allocator.alloc([n_tiles][128]u16, cases.len);
    defer t.allocator.free(want_p);
    const want_r = try t.allocator.alloc([n_tiles][tile_len]f32, cases.len);
    defer t.allocator.free(want_r);
    const CpuWork = struct {
        cases: []const Case,
        tiles: *const [n_tiles * tile_len]f32,
        want_p: [][n_tiles][128]u16,
        want_r: [][n_tiles][tile_len]f32,
        next: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(bool) = .init(false),

        fn run(self: *@This()) void {
            var gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (gpa.deinit() != .ok) self.failed.store(true, .release);
            const wa = gpa.allocator();
            while (true) {
                const idx = self.next.fetchAdd(1, .monotonic);
                if (idx >= self.cases.len * n_tiles) return;
                const ci = idx / n_tiles;
                const ti = idx % n_tiles;
                const c = self.cases[ci];
                var enc = encode.Encoder.init(wa, .{ .n = c.n }, c.dec) catch {
                    self.failed.store(true, .release);
                    return;
                };
                defer enc.deinit();
                _ = enc.encodeTile(self.tiles[ti * tile_len ..][0..tile_len], self.want_p[ci][ti][0..c.n], &self.want_r[ci][ti]) catch {
                    self.failed.store(true, .release);
                    return;
                };
            }
        }
    };
    var cpu_work = CpuWork{ .cases = &cases, .tiles = &tiles, .want_p = want_p, .want_r = want_r };
    const n_workers = @min(cases.len * n_tiles, @min(std.Thread.getCpuCount() catch 4, 8));
    var threads: [8]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    for (0..n_workers) |_| {
        threads[spawned] = std.Thread.spawn(.{}, CpuWork.run, .{&cpu_work}) catch break;
        spawned += 1;
    }

    const got_p = try t.allocator.alloc([n_tiles][128]u16, cases.len);
    defer t.allocator.free(got_p);
    const got_r = try t.allocator.alloc([n_tiles][tile_len]f32, cases.len);
    defer t.allocator.free(got_r);
    for (cases, 0..) |c, ci| {
        const rate = format.Rate{ .n = c.n };
        const gp = try t.allocator.alloc(u16, n_tiles * c.n);
        defer t.allocator.free(gp);
        const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(gr);
        try encodeTiles(t.allocator, rate, c.dec, &tiles, gp, gr, encode.full_pin_pass);
        for (0..n_tiles) |ti| {
            @memcpy(got_p[ci][ti][0..c.n], gp[ti * c.n ..][0..c.n]);
            @memcpy(&got_r[ci][ti], gr[ti * tile_len ..][0..tile_len]);
        }
    }
    cpu_work.run();
    for (threads[0..spawned]) |th| th.join();
    spawned = 0;
    try t.expect(!cpu_work.failed.load(.acquire));

    for (cases, 0..) |c, ci| {
        for (0..n_tiles) |ti| {
            try t.expectEqualSlices(u16, want_p[ci][ti][0..c.n], got_p[ci][ti][0..c.n]);
            try t.expectEqualSlices(f32, &want_r[ci][ti], &got_r[ci][ti]);
        }
    }
}

test "metal_search: 16-lane subRowVec, fmaRowVec, and addRowVec match scalar bit for bit" {
    const t = std.testing;
    const alloc = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x41d0_7731);
    const rnd = prng.random();
    const lens = [_]usize{ 0, 1, 7, 15, 16, 17, 31, 32, 33, 128, 257 };
    const specials = [_]f32{ 0.0, -0.0, 1.0, -1.0, 1e-30, -1e-30, 1e10, -1e10 };
    for (lens) |n| {
        const a = try alloc.alloc(f32, n);
        defer alloc.free(a);
        const b = try alloc.alloc(f32, n);
        defer alloc.free(b);
        const want = try alloc.alloc(f32, n);
        defer alloc.free(want);
        const got = try alloc.alloc(f32, n);
        defer alloc.free(got);
        for (a, b, 0..) |*av, *bv, idx| {
            if (idx < specials.len) {
                av.* = specials[idx];
                bv.* = specials[(idx + 3) % specials.len];
            } else {
                av.* = rnd.floatNorm(f32) * 3.0;
                bv.* = rnd.floatNorm(f32) * 3.0;
            }
        }
        // subRowVec
        for (want, a, b) |*w, av, bv| w.* = av - bv;
        subRowVec(got, a, b);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));

        // fmaRowVec
        const lv: f32 = -0.375;
        @memcpy(want, a);
        @memcpy(got, a);
        for (want, b) |*w, bv| w.* = @mulAdd(f32, lv, bv, w.*);
        fmaRowVec(got, b, lv);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));

        // addRowVec
        @memcpy(want, a);
        @memcpy(got, a);
        for (want, b) |*w, bv| w.* = bv + w.*;
        addRowVec(got, b);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
    }
}

test "metal_search: pair_plan_override keeps PAIR1 codes byte-identical and refuses invalid plans" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    defer pair_plan_override = null;
    pair_sphere_override = false;
    defer pair_sphere_override = null;

    const pair1: format.Decode = .{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };
    const n_tiles: usize = 4;
    var tiles: [n_tiles * tile_len]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x814_0030);
    for (&tiles) |*v| v.* = prng.random().floatNorm(f32);

    // Invalid overrides must fail cleanly with GeometryUnsupported before kernel compilation.
    const bad_cases = [_]struct { n: u32, plan: pair_kernel.Plan }{
        .{ .n = 30, .plan = .{ .tiles = 0, .threads = 1024, .table_rows = 0 } },
        .{ .n = 30, .plan = .{ .tiles = 2, .threads = 1024, .table_rows = 0 } },
        .{ .n = 30, .plan = .{ .tiles = 1, .threads = 192, .table_rows = 0 } },
        .{ .n = 64, .plan = .{ .tiles = 2, .threads = 512, .table_rows = 256 } },
    };
    var bad_out: [n_tiles * 64]u16 = undefined;
    for (bad_cases) |bc| {
        pair_plan_override = bc.plan;
        try expectError(error.GeometryUnsupported, encodeTiles(t.allocator, .{ .n = bc.n }, pair1, &tiles, bad_out[0 .. n_tiles * bc.n], null, encode.default_pin_pass));
    }

    // Valid alternative plans must produce byte-identical packed codes and reconstructions.
    const Case = struct { n: u32, alt: pair_kernel.Plan };
    const cases = [_]Case{
        .{ .n = 30, .alt = .{ .tiles = 1, .threads = 512, .table_rows = 0 } },
        .{ .n = 34, .alt = .{ .tiles = 2, .threads = 512, .table_rows = 256 } },
        .{ .n = 36, .alt = .{ .tiles = 2, .threads = 128, .table_rows = 256 } },
        .{ .n = 64, .alt = .{ .tiles = 2, .threads = 128, .table_rows = 256 } },
    };
    // Prewarm default + alternative PAIR1 WAVA/fallback pipelines in parallel across threads.
    {
        const ctx = try metal_ctx.default();
        const Warm = struct {
            ctx: *metal_ctx.Ctx,
            cases: []const Case,
            next: std.atomic.Value(usize) = .init(0),
            fn run(self: *@This()) void {
                while (true) {
                    const idx = self.next.fetchAdd(1, .monotonic);
                    if (idx >= self.cases.len * 2) return;
                    const c = self.cases[idx / 2];
                    const plan = if (idx % 2 == 0) pairPlan(c.n) else c.alt;
                    const w = defaultPairWavaWarm(c.n, .w16);
                    _ = getPairWavaKernel(std.heap.c_allocator, self.ctx, c.n, plan, w) catch {};
                    _ = getPairFallbackKernel(std.heap.c_allocator, self.ctx, c.n, plan) catch {};
                }
            }
        };
        var warm = Warm{ .ctx = ctx, .cases = &cases };
        var wthreads: [7]std.Thread = undefined;
        var wspawned: usize = 0;
        for (0..7) |_| {
            wthreads[wspawned] = std.Thread.spawn(.{}, Warm.run, .{&warm}) catch break;
            wspawned += 1;
        }
        warm.run();
        for (wthreads[0..wspawned]) |th| th.join();
    }
    for (cases) |c| {
        const rate: format.Rate = .{ .n = c.n };
        var want_p: [n_tiles * 64]u16 = undefined;
        var got_p: [n_tiles * 64]u16 = undefined;
        var want_r: [n_tiles * tile_len]f32 = undefined;
        var got_r: [n_tiles * tile_len]f32 = undefined;

        pair_plan_override = null;
        try encodeTiles(t.allocator, rate, pair1, &tiles, want_p[0 .. n_tiles * c.n], &want_r, encode.default_pin_pass);
        pair_plan_override = c.alt;
        try encodeTiles(t.allocator, rate, pair1, &tiles, got_p[0 .. n_tiles * c.n], &got_r, encode.default_pin_pass);

        try t.expectEqualSlices(u16, want_p[0 .. n_tiles * c.n], got_p[0 .. n_tiles * c.n]);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&want_r), std.mem.sliceAsBytes(&got_r));
    }
}

test "metal_search: PAIR1 beam search emits valid tail-biting tiles and tracks exhaustive MSE" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const n_tiles = 16;
    var tiles: [n_tiles * tile_len]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xB3A0_1214);
    const rng = prng.random();
    for (&tiles) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.85);
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };

    // Prewarm all 20 (n, beam) + 5 WAVA + 5 exact PAIR1 pipelines in parallel across threads.
    {
        const beam_rates = [_]u32{ 40, 44, 48, 56, 64 };
        const beams = [_]u32{ 16, 32, 64, 128 };
        const ctx = try metal_ctx.default();
        const Warm = struct {
            ctx: *metal_ctx.Ctx,
            next: std.atomic.Value(usize) = .init(0),
            fn run(self: *@This()) void {
                while (true) {
                    const idx = self.next.fetchAdd(1, .monotonic);
                    if (idx >= beam_rates.len * (beams.len + 2)) return;
                    const ri = idx / (beams.len + 2);
                    const sub = idx % (beams.len + 2);
                    const n = beam_rates[ri];
                    if (sub < beams.len) {
                        _ = getPairBeamKernel(std.heap.c_allocator, self.ctx, n, beams[sub]) catch {};
                    } else if (sub == beams.len) {
                        const plan = pairPlan(n);
                        _ = getPairKernel(std.heap.c_allocator, self.ctx, n, .{ .codebook = .pair1 }, plan, encode.default_pin_pass / 2) catch {};
                    } else {
                        const w = defaultPairWavaWarm(n, .w16);
                        if (pair_kernel.sphereEligible(n)) {
                            _ = getPairSphereWavaKernel(std.heap.c_allocator, self.ctx, n, w) catch {};
                        } else {
                            _ = getPairWavaKernel(std.heap.c_allocator, self.ctx, n, pairPlan(n), w) catch {};
                        }
                    }
                }
            }
        };
        var warm = Warm{ .ctx = ctx };
        var wthreads: [7]std.Thread = undefined;
        var wspawned: usize = 0;
        for (0..7) |_| {
            wthreads[wspawned] = std.Thread.spawn(.{}, Warm.run, .{&warm}) catch break;
            wspawned += 1;
        }
        warm.run();
        for (wthreads[0..wspawned]) |th| th.join();
    }

    // 1. Verify bit-exact tail-biting closure + pack/unpack roundtrip across uniform and mixed rates.
    for ([_]u32{ 40, 44, 48, 56, 64 }) |n| {
        const rate = format.Rate{ .n = n };
        const gp = try t.allocator.alloc(u16, n_tiles * n);
        defer t.allocator.free(gp);
        const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(gr);
        const ex_p = try t.allocator.alloc(u16, n_tiles * n);
        defer t.allocator.free(ex_p);
        const ex_r = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(ex_r);

        pair_beam_override = 0;
        defer pair_beam_override = null;
        try encodeTiles(t.allocator, rate, dec, &tiles, ex_p, ex_r, encode.default_pin_pass);
        var ex_mse: f64 = 0;
        for (tiles, ex_r) |a, b| ex_mse += @as(f64, a - b) * @as(f64, a - b);

        for ([_]u32{ 16, 32, 64, 128 }) |beam| {
            pair_beam_override = beam;
            try encodeTiles(t.allocator, rate, dec, &tiles, gp, gr, encode.default_pin_pass);
            // Verify Sushi's actual runtime PAIR1 decoder decodes `gp` back to `gr` bit-for-bit!
            var beam_mse: f64 = 0;
            for (0..n_tiles) |ti| {
                var dec_bits: [tile_len]u16 = undefined;
                format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                for (0..tile_len) |i| {
                    try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                    const diff = @as(f64, tiles[ti * tile_len + i] - gr[ti * tile_len + i]);
                    beam_mse += diff * diff;
                }
            }
            const ratio = beam_mse / ex_mse;
            const max_ratio: f64 = if (beam >= 128) 1.16 else if (beam >= 64) 1.18 else if (beam >= 32) 1.35 else 1.50;
            try t.expect(ratio < max_ratio);
        }

        // Also verify exact exhaustive FP16 inner loop tracks exact FP32 TB32 within 0.5% MSE.
        pair_beam_override = 0;
        pair_wava_override = 0;
        defer pair_wava_override = null;
        pair_fp16_override = false;
        defer pair_fp16_override = null;
        try encodeTiles(t.allocator, rate, dec, &tiles, ex_p, ex_r, encode.default_pin_pass);
        var tb32_mse: f64 = 0;
        for (tiles, ex_r) |a, b| tb32_mse += @as(f64, a - b) * @as(f64, a - b);
        pair_fp16_override = true;
        try encodeTiles(t.allocator, rate, dec, &tiles, gp, gr, encode.default_pin_pass);
        var fp16_mse: f64 = 0;
        for (0..n_tiles) |ti| {
            var dec_bits: [tile_len]u16 = undefined;
            format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
            for (0..tile_len) |i| {
                try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                const diff = @as(f64, tiles[ti * tile_len + i] - gr[ti * tile_len + i]);
                fp16_mse += diff * diff;
            }
        }
        try t.expect(fp16_mse / tb32_mse < 1.005);
        pair_fp16_override = false;
        pair_wava_override = null;
    }
}

test "metal_search: convert Accelerate BLAS LDLQ prepare and commitChunk match reference across multiple chunks" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(20261214);
    const r = prng.random();
    const rows: usize = 384;
    const cols: usize = 256;
    const inner = try t.allocator.alloc(f32, rows * cols);
    defer t.allocator.free(inner);
    const l = try t.allocator.alloc(f32, rows * rows);
    defer t.allocator.free(l);
    @memset(l, 0);
    for (inner) |*v| v.* = r.floatNorm(f32);
    for (0..rows) |row| {
        const blk_end = (row / 16) * 16;
        for (0..blk_end) |col| l[row * rows + col] = r.floatNorm(f32) * 0.05;
    }
    var ref_st = try Ldlq.init(t.allocator, inner, l, rows, cols);
    defer ref_st.deinit();
    var blas_st = try Ldlq.init(t.allocator, inner, l, rows, cols);
    defer blas_st.deinit();
    @memset(ref_st.slab, std.math.nan(f32));
    @memset(blas_st.slab, std.math.nan(f32));
    const steps = try ldlqSteps(t.allocator, rows);
    defer t.allocator.free(steps);
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    const stride = (cols / 16) * tile_len;
    const ref_tiles = try t.allocator.alloc(f32, stride);
    defer t.allocator.free(ref_tiles);
    const blas_tiles = try t.allocator.alloc(f32, stride);
    defer t.allocator.free(blas_tiles);

    for (steps) |step| {
        ref_st.prepare(step, ref_tiles);
        blas_st.prepareBlas(step, blas_tiles);
        for (ref_tiles, blas_tiles) |a, b| try t.expectApproxEqAbs(a, b, 1e-4);
        // Simulate quantization by rounding the prepared tiles into rec.
        const row_base = step.bi;
        for (0..cols / 16) |tn| {
            const src = ref_tiles[tn * tile_len ..][0..tile_len];
            const col_base = tn * 16;
            for (perm, 0..) |p, idx| {
                const qv = @round(src[idx] * 4.0) * 0.25;
                ref_st.rec[(row_base + (p >> 4)) * cols + col_base + (p & 15)] = qv;
                blas_st.rec[(row_base + (p >> 4)) * cols + col_base + (p & 15)] = qv;
            }
        }
        if (step.last_in_chunk) {
            ref_st.commitChunk(step);
            blas_st.commitChunkBlas(step);
            blas_st.feedDeferredBlas();
        }
        ref_st.feedDeferred();
    }
}

test "metal_search: fast 64-bit bit-packers match reference packStates byte for byte" {
    const t = std.testing;
    var prng = std.Random.DefaultPrng.init(20261215);
    const r = prng.random();
    for ([_]u32{ 24, 26, 30, 32, 40, 44, 48, 56, 64 }) |n| {
        const rate = format.Rate{ .n = n };
        var cws: [pair_search.pairs]u16 = undefined;
        for (&cws) |*c| c.* = r.int(u16);
        var expanded: [tile_len]u16 = undefined;
        var ks: [tile_len]u8 = undefined;
        pair_search.expandScalar(rate, &cws, &expanded, &ks);
        const want = try t.allocator.alloc(u16, n);
        defer t.allocator.free(want);
        const got_pair = try t.allocator.alloc(u16, n);
        defer t.allocator.free(got_pair);
        const got_scalar = try t.allocator.alloc(u16, n);
        defer t.allocator.free(got_scalar);
        encode.Encoder.packStates(rate, &ks, &expanded, want);
        const pair_ks = pair_search.ksteps(rate);
        packPairFast(&pair_ks, &cws, got_pair);
        packStatesFast(&ks, &expanded, got_scalar);
        try t.expectEqualSlices(u16, want, got_pair);
        try t.expectEqualSlices(u16, want, got_scalar);
    }
}

test "metal_search: prepareBatch cleans up without double-free on non-SPD Hessian and FailingAllocator" {
    const t = std.testing;
    const in: usize = 128;
    const out: usize = 128;
    const w = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w);
    const h_bad = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h_bad);
    const h_good = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h_good);
    const sign_in = try t.allocator.alloc(f32, in);
    defer t.allocator.free(sign_in);
    const sign_out = try t.allocator.alloc(f32, out);
    defer t.allocator.free(sign_out);
    var prng = std.Random.DefaultPrng.init(0x1054_0001);
    const r = prng.random();
    for (w) |*v| v.* = r.floatNorm(f32) * 0.25;
    for (sign_in) |*v| v.* = if (r.boolean()) 1.0 else -1.0;
    for (sign_out) |*v| v.* = if (r.boolean()) 1.0 else -1.0;
    @memset(h_bad, 0);
    @memset(h_good, 0);
    for (0..in) |i| {
        h_bad[i * in + i] = -10.0; // non-SPD -> HessianNotPositiveDefinite
        h_good[i * in + i] = 1.0;
    }

    // 1. Non-SPD failure under testing.allocator for count = 1 and count = 2 (shared h.ptr, with & without suh share).
    const bad_job = TensorJob{ .w = w, .h = h_bad, .sign_in = sign_in, .sign_out = sign_out, .out_scales = null };
    try expectError(error.HessianNotPositiveDefinite, prepareBatch(t.allocator, null, &.{bad_job}, in, out, .never, .f64));
    for ([_]bool{ false, true }) |share_suh| {
        share_gate_up_suh_override = share_suh;
        defer share_gate_up_suh_override = null;
        try expectError(error.HessianNotPositiveDefinite, prepareBatch(t.allocator, null, &.{ bad_job, bad_job }, in, out, .never, .f64));
    }

    // 2. FailingAllocator sweep for count = 1 and count = 2 (shared h.ptr, f32 & f64).
    const good_job = TensorJob{ .w = w, .h = h_good, .sign_in = sign_in, .sign_out = sign_out, .out_scales = null };
    const job_sets = [_][]const TensorJob{ &.{good_job}, &.{ good_job, good_job } };
    for (job_sets) |jobs| {
        for ([_]bool{ false, true }) |share_suh| {
            share_gate_up_suh_override = share_suh;
            defer share_gate_up_suh_override = null;
            var fail_idx: usize = 0;
            while (fail_idx < 64) : (fail_idx += 1) {
                var fa = std.testing.FailingAllocator.init(t.allocator, .{ .fail_index = fail_idx });
                if (prepareBatch(fa.allocator(), null, jobs, in, out, .never, .f32)) |*p| {
                    var prepared = p.*;
                    prepared.deinit();
                    break;
                } else |err| {
                    try t.expectEqual(error.OutOfMemory, err);
                }
            }
            try t.expect(fail_idx > 0 and fail_idx < 64);
        }
    }
}

test "metal_search: PAIR1 beam search handles cold rates n=32,34,38 and extreme outlier saturation bit-exact" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };

    // Prewarm all cold & outlier (n, beam) beam kernels in parallel across threads.
    {
        const all_rates = [_]u32{ 24, 26, 28, 30, 32, 34, 38, 40, 48, 64 };
        const all_beams = [_]u32{ 16, 32, 64, 128 };
        const ctx = try metal_ctx.default();
        const Warm = struct {
            ctx: *metal_ctx.Ctx,
            next: std.atomic.Value(usize) = .init(0),
            fn run(self: *@This()) void {
                while (true) {
                    const idx = self.next.fetchAdd(1, .monotonic);
                    if (idx >= all_rates.len * all_beams.len) return;
                    const n = all_rates[idx / all_beams.len];
                    const b = all_beams[idx % all_beams.len];
                    if (pair_kernel.anyBeamEligible(n, b)) {
                        _ = getPairBeamKernel(std.heap.c_allocator, self.ctx, n, b) catch {};
                    }
                }
            }
        };
        var warm = Warm{ .ctx = ctx };
        var wthreads: [7]std.Thread = undefined;
        var wspawned: usize = 0;
        for (0..7) |_| {
            wthreads[wspawned] = std.Thread.spawn(.{}, Warm.run, .{&warm}) catch break;
            wspawned += 1;
        }
        warm.run();
        for (wthreads[0..wspawned]) |th| th.join();
    }

    // 1. Cold rates n=24..38 dispatch via warpBeamSource (beam 16, 32) and round-trip bit-exact.
    {
        const n_tiles = 8;
        var tiles: [n_tiles * tile_len]f32 = undefined;
        var prng = std.Random.DefaultPrng.init(0x1054_0032);
        for (&tiles) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.85);
        for ([_]u32{ 24, 26, 28, 30, 32, 34, 38 }) |n| {
            const rate = format.Rate{ .n = n };
            const gp = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(gp);
            const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(gr);
            for ([_]u32{ 16, 32, 64, 128 }) |beam| {
                try t.expect(pair_kernel.warpBeamEligible(n, beam));
                try t.expect(pair_kernel.anyBeamEligible(n, beam));
                pair_beam_override = beam;
                defer pair_beam_override = null;
                try encodeTiles(t.allocator, rate, dec, &tiles, gp, gr, encode.default_pin_pass);
                for (0..n_tiles) |ti| {
                    var dec_bits: [tile_len]u16 = undefined;
                    format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                    for (0..tile_len) |i| {
                        try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                    }
                }
            }
        }
    }

    // 2. Extreme outlier tiles (uniform 25.0, uniform 195.0, tail/head 200.0 spikes, negative -195.0)
    // must never break trellis-chain or tail-biting closure on warpBeam or beamSource.
    {
        const n_tiles = 4;
        var perm: [tile_len]usize = undefined;
        format.tensorCorePerm(&perm);
        var tiles: [n_tiles * tile_len]f32 = @splat(0);
        // Tile 0: uniform 25.0 (cumulative cost saturates FP16 mid-tile)
        @memset(tiles[0..tile_len], 25.0);
        // Tile 1: uniform 195.0 (single-pair squared error > 65504 without clamp)
        @memset(tiles[tile_len .. 2 * tile_len], 195.0);
        // Tile 2: 200.0 spikes specifically on trellis pairs 0 and 123..127 (pin & tail closure)
        for (0..tile_len) |idx| {
            const pi = idx / 2;
            if (pi == 0 or pi >= 123) tiles[2 * tile_len + perm[idx]] = 200.0;
        }
        // Tile 3: negative -195.0 uniform
        @memset(tiles[3 * tile_len .. 4 * tile_len], -195.0);

        for ([_]u32{ 24, 28, 32, 40, 48, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            const gp = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(gp);
            const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(gr);
            for ([_]u32{ 16, 32, 64, 128 }) |beam| {
                if (!pair_kernel.anyBeamEligible(n, beam)) continue;
                pair_beam_override = beam;
                defer pair_beam_override = null;
                try encodeTiles(t.allocator, rate, dec, &tiles, gp, gr, encode.default_pin_pass);
                for (0..n_tiles) |ti| {
                    var dec_bits: [tile_len]u16 = undefined;
                    format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                    for (0..tile_len) |i| {
                        try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                    }
                }
            }
        }
    }
}

test "metal_search: PAIR1 beam high-concurrency stress (4096 tiles) is 100% bit-exact" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };
    const n_tiles: usize = 4096;
    const tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
    defer t.allocator.free(tiles);
    var prng = std.Random.DefaultPrng.init(0x1054_4096);
    for (tiles) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * 0.9);
    const rate = format.Rate{ .n = 48 };
    const gp = try t.allocator.alloc(u16, n_tiles * rate.n);
    defer t.allocator.free(gp);
    const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
    defer t.allocator.free(gr);
    for ([_]u32{ 32, 64 }) |beam| {
        pair_beam_override = beam;
        defer pair_beam_override = null;
        try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);
        for (0..n_tiles) |ti| {
            var dec_bits: [tile_len]u16 = undefined;
            format.decodeTile(gp[ti * rate.n ..][0..rate.n], rate, dec, &dec_bits);
            for (0..tile_len) |i| {
                try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
            }
        }
    }
}

test "metal_search: BlasSingleThreadScope applies thread-local SINGLE_THREADED on Pool workers and restores" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const t = std.testing;
    const pool = try Pool.init(t.allocator, 4);
    defer pool.deinit();

    const Probe = struct {
        inside: [16]c_uint = @splat(99),
        after: [16]c_uint = @splat(99),
        before: [16]c_uint = @splat(99),

        fn run(self: *@This(), idx: usize) void {
            self.before[idx] = BLASGetThreading();
            {
                const scope = BlasSingleThreadScope.enter(true);
                defer scope.exit();
                self.inside[idx] = BLASGetThreading();
            }
            self.after[idx] = BLASGetThreading();
        }
    };
    var probe = Probe{};
    pool.run(16, &probe, Probe.run);
    for (0..16) |i| {
        try t.expectEqual(blas_threading_single, probe.inside[i]);
        try t.expectEqual(probe.before[i], probe.after[i]);
    }
}

test "metal_search: activePairBeam COLD=0 override and envEnabled parse 0/empty/false cleanly" {
    const t = std.testing;
    const c_env = struct {
        extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
        extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    };
    const saveEnv = struct {
        fn save(a: std.mem.Allocator, name: [*:0]const u8) !?[:0]u8 {
            return if (std.c.getenv(name)) |v| try a.dupeSentinel(u8, std.mem.span(v), 0) else null;
        }
        fn restore(a: std.mem.Allocator, name: [*:0]const u8, saved: ?[:0]u8) void {
            if (saved) |v| {
                _ = c_env.setenv(name, v, 1);
                a.free(v);
            } else {
                _ = c_env.unsetenv(name);
            }
        }
    };

    const prev_beam = try saveEnv.save(t.allocator, "SUSHI_ENCODER_PAIR1_BEAM");
    defer saveEnv.restore(t.allocator, "SUSHI_ENCODER_PAIR1_BEAM", prev_beam);
    const prev_cold = try saveEnv.save(t.allocator, "SUSHI_ENCODER_PAIR1_BEAM_COLD");
    defer saveEnv.restore(t.allocator, "SUSHI_ENCODER_PAIR1_BEAM_COLD", prev_cold);
    const prev_share = try saveEnv.save(t.allocator, "SUSHI_ENCODER_SHARE_GATE_UP_SUH");
    defer saveEnv.restore(t.allocator, "SUSHI_ENCODER_SHARE_GATE_UP_SUH", prev_share);

    pair_beam_override = null;
    _ = c_env.setenv("SUSHI_ENCODER_PAIR1_BEAM", "32", 1);
    _ = c_env.setenv("SUSHI_ENCODER_PAIR1_BEAM_COLD", "0", 1);
    try t.expectEqual(@as(u32, 0), activePairBeam(32));
    try t.expectEqual(@as(u32, 0), activePairBeam(40));
    try t.expectEqual(@as(u32, 32), activePairBeam(42));
    try t.expectEqual(@as(u32, 32), activePairBeam(64));

    _ = c_env.unsetenv("SUSHI_ENCODER_PAIR1_BEAM_COLD");
    try t.expectEqual(@as(u32, 32), activePairBeam(32));
    _ = c_env.unsetenv("SUSHI_ENCODER_PAIR1_BEAM");
    try t.expectEqual(@as(u32, 0), activePairBeam(48));

    _ = c_env.unsetenv("SUSHI_ENCODER_SHARE_GATE_UP_SUH");
    try t.expect(!envEnabled("SUSHI_ENCODER_SHARE_GATE_UP_SUH"));
    _ = c_env.setenv("SUSHI_ENCODER_SHARE_GATE_UP_SUH", "", 1);
    try t.expect(!envEnabled("SUSHI_ENCODER_SHARE_GATE_UP_SUH"));
    _ = c_env.setenv("SUSHI_ENCODER_SHARE_GATE_UP_SUH", "0", 1);
    try t.expect(!envEnabled("SUSHI_ENCODER_SHARE_GATE_UP_SUH"));
    _ = c_env.setenv("SUSHI_ENCODER_SHARE_GATE_UP_SUH", "false", 1);
    try t.expect(!envEnabled("SUSHI_ENCODER_SHARE_GATE_UP_SUH"));
    _ = c_env.setenv("SUSHI_ENCODER_SHARE_GATE_UP_SUH", "1", 1);
    try t.expect(envEnabled("SUSHI_ENCODER_SHARE_GATE_UP_SUH"));
}

test "metal_search: PAIR1 fp16 inner loop scaled-tile (4x and 8x) MSE measurement" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };
    const n_tiles: usize = 16;
    var tiles: [n_tiles * tile_len]f32 = undefined;
    for ([_]f64{ 4.0, 8.0 }) |scale| {
        var prng = std.Random.DefaultPrng.init(0x1054_F160);
        for (&tiles) |*v| v.* = @floatCast(prng.random().floatNorm(f64) * scale);
        for ([_]u32{ 24, 32, 40 }) |n| {
            const rate = format.Rate{ .n = n };
            const ex_p = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(ex_p);
            const ex_r = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(ex_r);
            const fp_p = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(fp_p);
            const fp_r = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(fp_r);

            pair_beam_override = 0;
            defer pair_beam_override = null;
            pair_wava_override = 0;
            defer pair_wava_override = null;
            pair_fp16_override = false;
            defer pair_fp16_override = null;
            try encodeTiles(t.allocator, rate, dec, &tiles, ex_p, ex_r, encode.default_pin_pass);
            pair_fp16_override = true;
            try encodeTiles(t.allocator, rate, dec, &tiles, fp_p, fp_r, encode.default_pin_pass);

            var ex_mse: f64 = 0;
            var fp_mse: f64 = 0;
            for (0..n_tiles) |ti| {
                var dec_bits: [tile_len]u16 = undefined;
                format.decodeTile(fp_p[ti * n ..][0..n], rate, dec, &dec_bits);
                for (0..tile_len) |i| {
                    try t.expectEqual(format.f16BitsToF32(dec_bits[i]), fp_r[ti * tile_len + i]);
                    const de = @as(f64, tiles[ti * tile_len + i] - ex_r[ti * tile_len + i]);
                    const df = @as(f64, tiles[ti * tile_len + i] - fp_r[ti * tile_len + i]);
                    ex_mse += de * de;
                    fp_mse += df * df;
                }
            }
            // Measured ratios stay < 1.002 even at 8*N(0,1) across n=24,32,40; keep < 1.005 guard.
            const ratio = fp_mse / ex_mse;
            try t.expect(ratio < 1.005);
        }
    }
}

test "metal_search: factor_owner dedup shares Cholesky factors cleanly on exact suh match and SUSHI_ENCODER_SHARE_GATE_UP_SUH" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const in: usize = 128;
    const out: usize = 128;
    var prng = std.Random.DefaultPrng.init(0x1054_DED0);
    const r = prng.random();

    const w0 = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w0);
    const w1 = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(w1);
    const h = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(h);
    const sign_in0 = try t.allocator.alloc(f32, in);
    defer t.allocator.free(sign_in0);
    const sign_in1 = try t.allocator.alloc(f32, in);
    defer t.allocator.free(sign_in1);
    const sign_out = try t.allocator.alloc(f32, out);
    defer t.allocator.free(sign_out);
    for (w0) |*v| v.* = r.floatNorm(f32) * 0.3;
    for (w1) |*v| v.* = r.floatNorm(f32) * 0.3;
    for (sign_in0) |*v| v.* = if (r.boolean()) 1.0 else -1.0;
    for (sign_in1) |*v| v.* = if (r.boolean()) 1.0 else -1.0;
    for (sign_out) |*v| v.* = if (r.boolean()) 1.0 else -1.0;
    @memset(h, 0);
    for (0..in) |i| h[i * in + i] = 1.0 + @as(f32, @floatFromInt(i % 5)) * 0.25;

    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };

    // 1. Default mode: identical (h.ptr, w, sign_in) deduplicates factor_owner[1] == 0.
    {
        share_gate_up_suh_override = false;
        defer share_gate_up_suh_override = null;
        const job = TensorJob{ .w = w0, .h = h, .sign_in = sign_in0, .sign_out = sign_out, .out_scales = null };
        var prep = try prepareBatch(t.allocator, null, &.{ job, job }, in, out, .auto, .f32);
        defer prep.deinit();
        try t.expectEqual(@as(usize, 0), prep.factor_owner[0]);
        try t.expectEqual(@as(usize, 0), prep.factor_owner[1]);
        try t.expect(prep.damped[0].len == in * in);
        try t.expectEqual(@as(usize, 0), prep.damped[1].len);
        var res: [2]quantize.Quantized = undefined;
        try finishBatch(t.allocator, null, &prep, rate, dec, encode.default_pin_pass, null, &res, null);
        defer for (&res) |*q| q.deinit(t.allocator);
        try t.expect(prep.l[0].len == in * in);
        try t.expectEqual(@as(usize, 0), prep.l[1].len);
        try t.expectEqualSlices(u16, res[0].packed_out, res[1].packed_out);
    }

    // 2. Shared gate/up suh mode: distinct w and sign_in sharing h.ptr deduplicates factor_owner[1] == 0,
    // shares pre-scale suh, and retains independent global scales gs.
    {
        share_gate_up_suh_override = true;
        defer share_gate_up_suh_override = null;
        const j0 = TensorJob{ .w = w0, .h = h, .sign_in = sign_in0, .sign_out = sign_out, .out_scales = null };
        const j1 = TensorJob{ .w = w1, .h = h, .sign_in = sign_in1, .sign_out = sign_out, .out_scales = null };
        var prep = try prepareBatch(t.allocator, null, &.{ j0, j1 }, in, out, .auto, .f32);
        defer prep.deinit();
        try t.expectEqual(@as(usize, 0), prep.factor_owner[0]);
        try t.expectEqual(@as(usize, 0), prep.factor_owner[1]);
        try t.expectEqualSlices(f32, prep.reg[0].suh, prep.reg[1].suh);
        try t.expectEqual(@as(usize, 0), prep.damped[1].len);
        var res: [2]quantize.Quantized = undefined;
        try finishBatch(t.allocator, null, &prep, rate, dec, encode.default_pin_pass, null, &res, null);
        defer for (&res) |*q| q.deinit(t.allocator);
        try t.expect(prep.l[0].len == in * in);
        try t.expectEqual(@as(usize, 0), prep.l[1].len);
        try t.expect(!std.mem.eql(u16, res[0].packed_out, res[1].packed_out));
    }
}

test "metal_search: PAIR1 beam=16 group=8 RingSlot padding, aliased growth, and LDLQ batch parity" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .pair1, .window = .w16 };
    try t.expectEqual(@as(usize, 8), pair_kernel.warpBeamTiles(16));

    pair_beam_override = 16;
    defer pair_beam_override = null;

    var prng = std.Random.DefaultPrng.init(0xBE16_0008);
    const rng = prng.random();
    const ctx = try metal_ctx.default();

    // 1. Direct aliased RingSlot growth when ring.in_tiles is initially sized for n_tiles (4 or 12,
    //    not a multiple of group=8) while tiles aliases slot.in_tiles (pre_permuted=true).
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    for ([_]usize{ 4, 12 }) |n_tiles| {
        const raw_tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(raw_tiles);
        for (raw_tiles) |*v| v.* = rng.floatNorm(f32) * 0.75;

        const ref_packed = try t.allocator.alloc(u16, n_tiles * rate.n);
        defer t.allocator.free(ref_packed);
        const ref_recon = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(ref_recon);
        try encodeTiles(t.allocator, rate, dec, raw_tiles, ref_packed, ref_recon, encode.default_pin_pass);

        var ring: RingSlot = .{};
        defer ring.deinit(ctx);
        // Deliberately under-size ring.in_tiles to exact n_tiles (< total_rows = ceil(n_tiles/8)*8)
        // so dispatchPrepared must reallocate while `aliased` points inside the old buffer.
        const small_buf = try ring.in_tiles.ensure(ctx, n_tiles * tile_len * @sizeOf(f32));
        const aliased: []f32 = @alignCast(std.mem.bytesAsSlice(f32, small_buf.bytes()[0 .. n_tiles * tile_len * @sizeOf(f32)]));
        for (0..n_tiles) |ti| {
            const src = raw_tiles[ti * tile_len ..][0..tile_len];
            const dst = aliased[ti * tile_len ..][0..tile_len];
            for (dst, perm) |*dv, p| dv.* = src[p];
        }
        var search = try Search.submitRaw(t.allocator, null, rate, dec, aliased, true, true, true, encode.default_pin_pass, device_threads, &ring);
        defer search.deinit();
        const got_packed = try t.allocator.alloc(u16, n_tiles * rate.n);
        defer t.allocator.free(got_packed);
        const got_recon = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(got_recon);
        try search.collect(null, got_packed, got_recon);
        try t.expectEqualSlices(u16, ref_packed, got_packed);
        try t.expectEqualSlices(f32, ref_recon, got_recon);
    }

    // 2. End-to-end prepareBatch + finishBatch (globalScaleBatch + ldlqBatch) for 128x128:
    //    (a) PAIR1 beam=16 (group=8) at n=32, and
    //    (b) custom pair_plan_override with tiles=12 (group=12 > cols/16=8) at n=56.
    {
        const rows: usize = 128;
        const cols: usize = 128;
        const w = try t.allocator.alloc(f32, rows * cols);
        defer t.allocator.free(w);
        const h = try t.allocator.alloc(f32, rows * rows);
        defer t.allocator.free(h);
        const sign_in = try t.allocator.alloc(f32, rows);
        defer t.allocator.free(sign_in);
        const sign_out = try t.allocator.alloc(f32, cols);
        defer t.allocator.free(sign_out);
        for (w) |*v| v.* = rng.floatNorm(f32) * 0.25;
        for (sign_in) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
        for (sign_out) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
        @memset(h, 0);
        for (0..rows) |i| h[i * rows + i] = 1.0 + @as(f32, @floatFromInt(i % 7)) * 0.1;

        const job = TensorJob{ .w = w, .h = h, .sign_in = sign_in, .sign_out = sign_out, .out_scales = null };

        // (a) beam=16 (group=8)
        {
            var prep = try prepareBatch(t.allocator, null, &.{job}, rows, cols, .auto, .f32);
            defer prep.deinit();
            var res: [1]quantize.Quantized = undefined;
            try finishBatch(t.allocator, null, &prep, rate, dec, encode.default_pin_pass, null, &res, null);
            defer res[0].deinit(t.allocator);
            try t.expectEqual((rows / 16) * (cols / 16) * rate.n, res[0].packed_out.len);
            try t.expect(std.math.isFinite(res[0].g) and res[0].g > 0);
        }

        // (b) custom pair_plan_override with tiles=12 (group=12 > cols/16=8)
        {
            const rate56 = format.Rate{ .n = 56 };
            const plan12 = pair_kernel.Plan{ .tiles = 12, .threads = 512, .table_rows = 256 };
            try t.expect(pair_kernel.isValidPlan(rate56.n, plan12));
            pair_beam_override = 0;
            pair_plan_override = plan12;
            defer pair_plan_override = null;
            var prep = try prepareBatch(t.allocator, null, &.{job}, rows, cols, .auto, .f32);
            defer prep.deinit();
            var res: [1]quantize.Quantized = undefined;
            try finishBatch(t.allocator, null, &prep, rate56, dec, encode.default_pin_pass, null, &res, null);
            defer res[0].deinit(t.allocator);
            try t.expectEqual((rows / 16) * (cols / 16) * rate56.n, res[0].packed_out.len);
            try t.expect(std.math.isFinite(res[0].g) and res[0].g > 0);
        }
    }
}

test "metal_search: PAIR1 FP-WAVA + pair1_fb128 + scale128 emit 0 BadTB across rates, ragged tails, and outliers" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };

    // 1. 64 mixed Gaussian + heavy-tail tiles across uniform & mixed-ks rates: 0 BadTB + MSE parity vs TB32.
    {
        const n_tiles: usize = 64;
        const tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(tiles);
        var prng = std.Random.DefaultPrng.init(0xFA7A_2026);
        const rng = prng.random();
        for (0..n_tiles) |ti| {
            for (0..tile_len) |i| {
                var v = rng.floatNorm(f32);
                if (ti >= n_tiles / 2 and (i % 13 == 0)) v = @abs(v) * 3.5;
                tiles[ti * tile_len + i] = v;
            }
        }
        for ([_]u32{ 24, 28, 32, 40, 48, 56, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            const gp = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(gp);
            const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(gr);
            const ref_p = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(ref_p);
            const ref_r = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(ref_r);

            pair_wava_override = 0;
            defer pair_wava_override = null;
            try encodeTiles(t.allocator, rate, dec, tiles, ref_p, ref_r, encode.default_pin_pass);

            pair_wava_override = null;
            try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);

            var wava_mse: f64 = 0;
            var tb32_mse: f64 = 0;
            for (0..n_tiles) |ti| {
                var dec_bits: [tile_len]u16 = undefined;
                format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                for (0..tile_len) |i| {
                    try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                    const dw = @as(f64, tiles[ti * tile_len + i] - gr[ti * tile_len + i]);
                    const dr = @as(f64, tiles[ti * tile_len + i] - ref_r[ti * tile_len + i]);
                    wava_mse += dw * dw;
                    tb32_mse += dr * dr;
                }
            }
            const ratio = wava_mse / tb32_mse;
            try t.expect(ratio < 1.005);
        }
    }

    // 2. Ragged tile counts (1, 3, 5, 7) and extreme outliers (+25, +195, -195, +1000, NaN, Inf, 1-coord +270) -> 0 BadTB + non-zero fallback accuracy.
    {
        var prng = std.Random.DefaultPrng.init(0xFA7A_BAD7);
        for ([_]u32{ 24, 32, 40, 48, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            for ([_]usize{ 1, 3, 5, 7 }) |nt| {
                const tiles = try t.allocator.alloc(f32, nt * tile_len);
                defer t.allocator.free(tiles);
                for (tiles) |*v| v.* = prng.random().floatNorm(f32);
                if (nt >= 5) {
                    @memset(tiles[0..tile_len], 25.0);
                    @memset(tiles[tile_len .. 2 * tile_len], 195.0);
                    @memset(tiles[2 * tile_len .. 3 * tile_len], -195.0);
                    @memset(tiles[3 * tile_len .. 4 * tile_len], 1000.0);
                    tiles[4 * tile_len] = std.math.nan(f32);
                }
                if (nt >= 7) {
                    tiles[5 * tile_len + 100] = 270.0;
                    tiles[6 * tile_len + 100] = std.math.inf(f32);
                }
                const gp = try t.allocator.alloc(u16, nt * n);
                defer t.allocator.free(gp);
                const gr = try t.allocator.alloc(f32, nt * tile_len);
                defer t.allocator.free(gr);
                try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);
                for (0..nt) |ti| {
                    var dec_bits: [tile_len]u16 = undefined;
                    format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                    for (0..tile_len) |i| {
                        try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                    }
                }
                if (nt >= 5) {
                    const ref_ext_p = try t.allocator.alloc(u16, 4 * n);
                    defer t.allocator.free(ref_ext_p);
                    const ref_ext_r = try t.allocator.alloc(f32, 4 * tile_len);
                    defer t.allocator.free(ref_ext_r);
                    pair_wava_override = 0;
                    defer pair_wava_override = null;
                    try encodeTiles(t.allocator, rate, dec, tiles[0 .. 4 * tile_len], ref_ext_p, ref_ext_r, encode.default_pin_pass);
                    for (0..4) |k| {
                        var sum_wava: f64 = 0;
                        var sum_ref: f64 = 0;
                        for (0..tile_len) |i| {
                            sum_wava += gr[k * tile_len + i];
                            sum_ref += ref_ext_r[k * tile_len + i];
                        }
                        const mw = sum_wava / @as(f64, tile_len);
                        const mr = sum_ref / @as(f64, tile_len);
                        if (k == 2) {
                            try t.expect(mw < -1.0);
                            try t.expect(mw <= mr * 0.90);
                        } else {
                            try t.expect(mw > 1.0);
                            try t.expect(mw >= mr * 0.90);
                        }
                    }
                }
                if (nt >= 7) {
                    // Single outlier / NaN / Inf must trigger fallback without zeroing out the 255 normal coordinates.
                    const ref_p = try t.allocator.alloc(u16, 3 * n);
                    defer t.allocator.free(ref_p);
                    const ref_r = try t.allocator.alloc(f32, 3 * tile_len);
                    defer t.allocator.free(ref_r);
                    pair_wava_override = 0;
                    defer pair_wava_override = null;
                    try encodeTiles(t.allocator, rate, dec, tiles[4 * tile_len .. 7 * tile_len], ref_p, ref_r, encode.default_pin_pass);
                    const bad_pos = [_]usize{ 0, 100, 100 };
                    for (0..3) |k| {
                        var mse_wava: f64 = 0;
                        var mse_ref: f64 = 0;
                        for (0..tile_len) |i| {
                            if (i == bad_pos[k]) continue;
                            const x = tiles[(4 + k) * tile_len + i];
                            const dw = @as(f64, x - gr[(4 + k) * tile_len + i]);
                            const dr = @as(f64, x - ref_r[k * tile_len + i]);
                            mse_wava += dw * dw;
                            mse_ref += dr * dr;
                        }
                        try t.expect(mse_wava <= mse_ref * 1.15);
                    }
                }
            }
        }
    }

    // 3. globalScaleBatch fast scale128 matches exact TB32 scale closely across rates.
    {
        const rows: usize = 256;
        const cols: usize = 256;
        const inner = try t.allocator.alloc(f32, rows * cols);
        defer t.allocator.free(inner);
        var prng = std.Random.DefaultPrng.init(0x5CA1_E128);
        for (inner) |*v| v.* = prng.random().floatNorm(f32);
        const inners = [_][]const f32{inner};
        for ([_]u32{ 24, 40, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            var g_fast: [1]f32 = undefined;
            var g_exact: [1]f32 = undefined;
            pair_scale_fast_override = true;
            defer pair_scale_fast_override = null;
            try globalScaleBatch(t.allocator, null, rate, dec, encode.default_pin_pass, &inners, rows, cols, &g_fast);
            pair_scale_fast_override = false;
            try globalScaleBatch(t.allocator, null, rate, dec, encode.default_pin_pass, &inners, rows, cols, &g_exact);
            try t.expect(std.math.isFinite(g_fast[0]) and g_fast[0] > 0.1);
            try t.expect(@abs(g_fast[0] - g_exact[0]) / g_exact[0] < 0.05);
        }
    }
}

test "metal_search: PAIR1 Polar 24x24 Sphere-Pruned + FP-WAVA emits 0 BadTB, handles outliers/NaN/Inf, and matches TB32 MSRE" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };

    // Prewarm sphere WAVA, sphere scale, exact TB32, and fallback pipelines in parallel.
    {
        const sph_rates = [_]u32{ 48, 50, 52, 54, 56, 58, 60, 62, 64 };
        const ctx = try metal_ctx.default();
        const Warm = struct {
            ctx: *metal_ctx.Ctx,
            next: std.atomic.Value(usize) = .init(0),
            fn run(self: *@This()) void {
                while (true) {
                    const idx = self.next.fetchAdd(1, .monotonic);
                    if (idx >= sph_rates.len * 4) return;
                    const n = sph_rates[idx / 4];
                    const plan = pairPlan(n);
                    switch (idx % 4) {
                        0 => _ = getPairSphereWavaKernel(std.heap.c_allocator, self.ctx, n, defaultPairWavaWarm(n, .w16)) catch {},
                        1 => _ = getPairKernel(std.heap.c_allocator, self.ctx, n, .{ .codebook = .pair1 }, plan, encode.default_pin_pass / 2) catch {},
                        2 => _ = getPairFallbackKernel(std.heap.c_allocator, self.ctx, n, plan) catch {},
                        else => {
                            if (n == 48 or n == 56 or n == 60 or n == 64) {
                                _ = getPairSphereScaleKernel(std.heap.c_allocator, self.ctx, n) catch {};
                                _ = getPairWavaKernel(std.heap.c_allocator, self.ctx, n, plan, defaultPairWavaWarm(n, .w16)) catch {};
                            }
                        },
                    }
                }
            }
        };
        var warm = Warm{ .ctx = ctx };
        var wthreads: [7]std.Thread = undefined;
        var wspawned: usize = 0;
        for (0..7) |_| {
            wthreads[wspawned] = std.Thread.spawn(.{}, Warm.run, .{&warm}) catch break;
            wspawned += 1;
        }
        warm.run();
        for (wthreads[0..wspawned]) |th| th.join();
    }

    // 1. 64 mixed Gaussian + heavy-tail MoE tiles across ALL sphere rates n = 48..64.
    {
        const n_tiles: usize = 64;
        const tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(tiles);
        var prng = std.Random.DefaultPrng.init(0x5F3E_2424);
        const rng = prng.random();
        for (0..n_tiles) |ti| {
            for (0..tile_len) |i| {
                var v = rng.floatNorm(f32);
                if (ti >= n_tiles / 2 and (i % 11 == 0)) v = @abs(v) * 3.5;
                tiles[ti * tile_len + i] = v;
            }
        }
        for ([_]u32{ 48, 50, 52, 54, 56, 58, 60, 62, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            const gp = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(gp);
            const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(gr);
            const ref_p = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(ref_p);
            const ref_r = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(ref_r);

            pair_wava_override = 0;
            defer pair_wava_override = null;
            pair_sphere_override = false;
            defer pair_sphere_override = null;
            try encodeTiles(t.allocator, rate, dec, tiles, ref_p, ref_r, encode.default_pin_pass);

            pair_wava_override = null;
            pair_sphere_override = true;
            try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);

            var sph_mse: f64 = 0;
            var tb32_mse: f64 = 0;
            for (0..n_tiles) |ti| {
                var dec_bits: [tile_len]u16 = undefined;
                format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                for (0..tile_len) |i| {
                    try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                    const ds = @as(f64, tiles[ti * tile_len + i] - gr[ti * tile_len + i]);
                    const dr = @as(f64, tiles[ti * tile_len + i] - ref_r[ti * tile_len + i]);
                    sph_mse += ds * ds;
                    tb32_mse += dr * dr;
                }
            }
            const ratio = sph_mse / tb32_mse;
            const limit: f64 = if (n == 64) 1.003 else 1.006;
            try t.expect(ratio < limit);
        }
    }

    // 2. Ragged tile counts + extreme outliers (+25, +195, -195, +1000, NaN, +Inf, -Inf) trigger exact dense fallback -> 0 BadTB!
    {
        var prng = std.Random.DefaultPrng.init(0x5F3E_BAD7);
        for ([_]u32{ 48, 56, 60, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            for ([_]usize{ 1, 3, 7 }) |nt| {
                const tiles = try t.allocator.alloc(f32, nt * tile_len);
                defer t.allocator.free(tiles);
                for (tiles) |*v| v.* = prng.random().floatNorm(f32);
                if (nt == 7) {
                    @memset(tiles[0..tile_len], 25.0);
                    @memset(tiles[tile_len .. 2 * tile_len], 195.0);
                    @memset(tiles[2 * tile_len .. 3 * tile_len], -195.0);
                    @memset(tiles[3 * tile_len .. 4 * tile_len], 1000.0);
                    tiles[4 * tile_len] = std.math.nan(f32);
                    tiles[5 * tile_len] = std.math.inf(f32);
                    tiles[6 * tile_len] = -std.math.inf(f32);
                }
                const gp = try t.allocator.alloc(u16, nt * n);
                defer t.allocator.free(gp);
                const gr = try t.allocator.alloc(f32, nt * tile_len);
                defer t.allocator.free(gr);
                try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);
                for (0..nt) |ti| {
                    var dec_bits: [tile_len]u16 = undefined;
                    format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                    for (0..tile_len) |i| {
                        try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                    }
                }
            }
        }
    }

    // 3. Sphere fast scale128 matches exact TB32 scale across n = 48, 56, 60, 64.
    {
        const rows: usize = 256;
        const cols: usize = 256;
        const inner = try t.allocator.alloc(f32, rows * cols);
        defer t.allocator.free(inner);
        var prng = std.Random.DefaultPrng.init(0x5F3E_5CA1);
        for (inner) |*v| v.* = prng.random().floatNorm(f32);
        const inners = [_][]const f32{inner};
        for ([_]u32{ 48, 56, 60, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            var g_sph: [1]f32 = undefined;
            var g_ref: [1]f32 = undefined;
            pair_sphere_override = true;
            defer pair_sphere_override = null;
            pair_scale_fast_override = true;
            defer pair_scale_fast_override = null;
            try globalScaleBatch(t.allocator, null, rate, dec, encode.default_pin_pass, &inners, rows, cols, &g_sph);
            pair_sphere_override = false;
            pair_scale_fast_override = false;
            try globalScaleBatch(t.allocator, null, rate, dec, encode.default_pin_pass, &inners, rows, cols, &g_ref);
            // On a tiny 256x256 N(0,1) matrix, the flat SSE(g) basin around g~1.0 allows ~6.5% argmin drift
            // between M=8 sphere pull scale (0.9828) and exact TB32 / FP-WAVA W=12 (1.0517) at n=56.
            try t.expect(std.math.isFinite(g_sph[0]) and g_sph[0] > 0.1);
            try t.expect(@abs(g_sph[0] - g_ref[0]) / g_ref[0] < 0.08);
        }
    }
}

test "metal_search: SPEC1 FP-WAVA + spec1_fb256 + scale256 emit 0 BadTB, match TB64 MSRE, and preserve pin_pass fallback" {
    try metal_ctx.requireGpu();
    spec1_pull_override = false;
    defer spec1_pull_override = null;
    const t = std.testing;
    const codebook_tables = @import("sushi_trellis").codebook_tables;
    const decs = [_]format.Decode{
        .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") },
        .{ .codebook = .spec1, .window = .w16, .table = codebook_tables.indexOf("spec1-w16") },
    };

    // Prewarm all SPEC1 FP-WAVA, fallback, scale256, and exact TB64 pipelines in parallel.
    {
        const wava_rates = [_]u32{ 24, 32, 48, 64, 80, 96, 128 };
        const ctx = try metal_ctx.default();
        const Warm = struct {
            ctx: *metal_ctx.Ctx,
            decs: []const format.Decode,
            next: std.atomic.Value(usize) = .init(0),
            fn run(self: *@This()) void {
                while (true) {
                    const idx = self.next.fetchAdd(1, .monotonic);
                    if (idx >= self.decs.len * wava_rates.len * 4) return;
                    const pair_i = idx / 4;
                    const kind = idx % 4;
                    const dec = self.decs[pair_i / wava_rates.len];
                    const n = wava_rates[pair_i % wava_rates.len];
                    const rate = format.Rate{ .n = n };
                    const hm = dec.hashMask(rate).?;
                    const plan = spec1_kernel.planFor(rate, dec.window, device_threads);
                    switch (kind) {
                        0 => _ = getSpec1WavaKernel(std.heap.c_allocator, self.ctx, rate, dec.window, hm, plan, spec1_kernel.defaultWarmup(rate)) catch {},
                        1 => _ = getSpec1FallbackKernel(std.heap.c_allocator, self.ctx, rate, dec.window, hm, plan) catch {},
                        2 => {
                            if (n == 32 or n == 64 or n == 96 or n == 128) {
                                _ = getSpec1ScaleKernel(std.heap.c_allocator, self.ctx, rate, dec.window, hm, plan) catch {};
                            }
                        },
                        else => {
                            const ex_plan = buildPlan(rate, dec, device_threads) catch continue;
                            _ = getKernel(std.heap.c_allocator, self.ctx, rate, dec, ex_plan, encode.default_pin_pass) catch {};
                        },
                    }
                }
            }
        };
        var warm = Warm{ .ctx = ctx, .decs = &decs };
        var wthreads: [7]std.Thread = undefined;
        var wspawned: usize = 0;
        for (0..7) |_| {
            wthreads[wspawned] = std.Thread.spawn(.{}, Warm.run, .{&warm}) catch break;
            wspawned += 1;
        }
        warm.run();
        for (wthreads[0..wspawned]) |th| th.join();
    }

    // 1. 64 mixed Gaussian + heavy-tail tiles across spec1-w15 & spec1-w16, K = 1.5, 2, 3, 4, 5, 6, 8.
    {
        const n_tiles: usize = 64;
        const tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(tiles);
        var prng = std.Random.DefaultPrng.init(0x5EC1_2026);
        const rng = prng.random();
        for (0..n_tiles) |ti| {
            for (0..tile_len) |i| {
                var v = rng.floatNorm(f32);
                if (ti >= n_tiles / 2 and (i % 13 == 0)) v = @abs(v) * 3.5;
                tiles[ti * tile_len + i] = v;
            }
        }
        for (decs) |dec| {
            for ([_]u32{ 24, 32, 48, 64, 80, 96, 128 }) |n| {
                const rate = format.Rate{ .n = n };
                const gp = try t.allocator.alloc(u16, n_tiles * n);
                defer t.allocator.free(gp);
                const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
                defer t.allocator.free(gr);
                const ref_p = try t.allocator.alloc(u16, n_tiles * n);
                defer t.allocator.free(ref_p);
                const ref_r = try t.allocator.alloc(f32, n_tiles * tile_len);
                defer t.allocator.free(ref_r);

                spec1_wava_override = 0;
                defer spec1_wava_override = null;
                try encodeTiles(t.allocator, rate, dec, tiles, ref_p, ref_r, encode.default_pin_pass);

                spec1_wava_override = null;
                try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);

                var wava_mse: f64 = 0;
                var tb64_mse: f64 = 0;
                for (0..n_tiles) |ti| {
                    var dec_bits: [tile_len]u16 = undefined;
                    format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                    for (0..tile_len) |i| {
                        try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                        const dw = @as(f64, tiles[ti * tile_len + i] - gr[ti * tile_len + i]);
                        const dr = @as(f64, tiles[ti * tile_len + i] - ref_r[ti * tile_len + i]);
                        wava_mse += dw * dw;
                        tb64_mse += dr * dr;
                    }
                }
                const ratio = wava_mse / tb64_mse;
                try t.expect(ratio <= 1.0005);
            }
        }
    }

    // 2. Ragged tile counts (1, 3, 7), extreme outliers (+25, +195, -195, +1000, NaN, +Inf, -Inf), and capped TG -> 0 BadTB.
    {
        var prng = std.Random.DefaultPrng.init(0x5EC1_BAD7);
        for (decs) |dec| {
            for ([_]u32{ 24, 32, 64, 96, 128 }) |n| {
                const rate = format.Rate{ .n = n };
                for ([_]usize{ 1, 3, 7 }) |nt| {
                    const tiles = try t.allocator.alloc(f32, nt * tile_len);
                    defer t.allocator.free(tiles);
                    for (tiles) |*v| v.* = prng.random().floatNorm(f32);
                    if (nt == 7) {
                        @memset(tiles[0..tile_len], 25.0);
                        @memset(tiles[tile_len .. 2 * tile_len], 195.0);
                        @memset(tiles[2 * tile_len .. 3 * tile_len], -195.0);
                        @memset(tiles[3 * tile_len .. 4 * tile_len], 1000.0);
                        tiles[4 * tile_len] = std.math.nan(f32);
                        tiles[5 * tile_len] = std.math.inf(f32);
                        tiles[6 * tile_len] = -std.math.inf(f32);
                    }
                    const gp = try t.allocator.alloc(u16, nt * n);
                    defer t.allocator.free(gp);
                    const gr = try t.allocator.alloc(f32, nt * tile_len);
                    defer t.allocator.free(gr);
                    try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);
                    for (0..nt) |ti| {
                        var dec_bits: [tile_len]u16 = undefined;
                        format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                        for (0..tile_len) |i| {
                            try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                        }
                    }
                    // Also verify capped TG (e.g. cap = 128 forces tg_single -> global fallback cleanly).
                    if (nt == 3) {
                        var sr = try Search.submitCapped(t.allocator, null, rate, dec, tiles, true, encode.default_pin_pass, 128);
                        defer sr.deinit();
                        try sr.collect(null, gp, gr);
                        for (0..nt) |ti| {
                            var dec_bits: [tile_len]u16 = undefined;
                            format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                            for (0..tile_len) |i| {
                                try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Explicit non-default pin_pass (32, 128) cleanly falls back to exact 2-pass search (bit-exact).
    {
        const n_tiles: usize = 4;
        var tiles: [n_tiles * tile_len]f32 = undefined;
        var prng = std.Random.DefaultPrng.init(0x5EC1_F111);
        for (&tiles) |*v| v.* = prng.random().floatNorm(f32);
        const rate = format.Rate{ .n = 64 };
        const dec = decs[0];
        const gp = try t.allocator.alloc(u16, n_tiles * rate.n);
        defer t.allocator.free(gp);
        const ref = try t.allocator.alloc(u16, n_tiles * rate.n);
        defer t.allocator.free(ref);
        for ([_]u32{ 32, encode.full_pin_pass }) |pp| {
            spec1_wava_override = null;
            try encodeTiles(t.allocator, rate, dec, &tiles, gp, null, pp);
            spec1_wava_override = 0;
            defer spec1_wava_override = null;
            try encodeTiles(t.allocator, rate, dec, &tiles, ref, null, pp);
            try t.expectEqualSlices(u16, ref, gp);
        }
    }

    // 4. globalScaleBatch fast scale256 matches exact TB64 scale across spec1-w15 & spec1-w16.
    {
        const rows: usize = 256;
        const cols: usize = 256;
        const inner = try t.allocator.alloc(f32, rows * cols);
        defer t.allocator.free(inner);
        var prng = std.Random.DefaultPrng.init(0x5EC1_5CA1);
        for (inner) |*v| v.* = prng.random().floatNorm(f32);
        const inners = [_][]const f32{inner};
        for (decs) |dec| {
            for ([_]u32{ 32, 64, 96, 128 }) |n| {
                const rate = format.Rate{ .n = n };
                var g_fast: [1]f32 = undefined;
                var g_exact: [1]f32 = undefined;
                spec1_scale_fast_override = true;
                defer spec1_scale_fast_override = null;
                try globalScaleBatch(t.allocator, null, rate, dec, encode.default_pin_pass, &inners, rows, cols, &g_fast);
                spec1_scale_fast_override = false;
                try globalScaleBatch(t.allocator, null, rate, dec, encode.default_pin_pass, &inners, rows, cols, &g_exact);
                try t.expect(std.math.isFinite(g_fast[0]) and g_fast[0] > 0.1);
                try t.expect(@abs(g_fast[0] - g_exact[0]) / g_exact[0] < 0.05);
            }
        }
    }
}

test "metal_search: SPEC1 1D Sorted Pull + FP-WAVA + scale256 emit 0 BadTB, match TB64 MSRE <= 0.05%, and handle outliers/LDLQ" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const codebook_tables = @import("sushi_trellis").codebook_tables;
    const decs = [_]format.Decode{
        .{ .codebook = .spec1, .window = .w15, .table = codebook_tables.indexOf("spec1-w15") },
        .{ .codebook = .spec1, .window = .w16, .table = codebook_tables.indexOf("spec1-w16") },
    };

    // Prewarm all 14 (dec, rate) 1D Sorted Pull tables AND pull/exact/fallback/scale pipelines in parallel.
    {
        const pull_rates = [_]u32{ 80, 88, 96, 104, 112, 120, 128 };
        const ctx = try metal_ctx.default();
        const Warm = struct {
            ctx: *metal_ctx.Ctx,
            decs: []const format.Decode,
            next: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(bool) = .init(false),

            fn run(self: *@This()) void {
                while (true) {
                    const idx = self.next.fetchAdd(1, .monotonic);
                    if (idx >= self.decs.len * pull_rates.len * 4) return;
                    const pair_i = idx / 4;
                    const kind = idx % 4;
                    const dec = self.decs[pair_i / pull_rates.len];
                    const n = pull_rates[pair_i % pull_rates.len];
                    const rate = format.Rate{ .n = n };
                    const hm = dec.hashMask(rate).?;
                    switch (kind) {
                        0 => {
                            _ = getSpec1PullTables(std.heap.c_allocator, self.ctx, rate, dec.window, hm) catch {
                                self.failed.store(true, .release);
                                return;
                            };
                        },
                        1 => _ = getSpec1PullWavaKernel(std.heap.c_allocator, self.ctx, rate, dec.window, hm, spec1_kernel.defaultWarmup(rate)) catch {},
                        2 => {
                            if (n == 80 or n == 96 or n == 128) {
                                _ = getSpec1PullScaleKernel(std.heap.c_allocator, self.ctx, rate, dec.window) catch {};
                            }
                            const fb_plan = spec1_kernel.planFor(rate, dec.window, device_threads);
                            _ = getSpec1FallbackKernel(std.heap.c_allocator, self.ctx, rate, dec.window, hm, fb_plan) catch {};
                        },
                        else => {
                            const ex_plan = buildPlan(rate, dec, device_threads) catch continue;
                            _ = getKernel(std.heap.c_allocator, self.ctx, rate, dec, ex_plan, encode.default_pin_pass) catch {};
                        },
                    }
                }
            }
        };
        var warm = Warm{ .ctx = ctx, .decs = &decs };
        const nw = @min(decs.len * pull_rates.len * 4, @min(std.Thread.getCpuCount() catch 4, 8));
        var wthreads: [8]std.Thread = undefined;
        var wspawned: usize = 0;
        for (0..nw - 1) |_| {
            wthreads[wspawned] = std.Thread.spawn(.{}, Warm.run, .{&warm}) catch break;
            wspawned += 1;
        }
        warm.run();
        for (wthreads[0..wspawned]) |th| th.join();
        try t.expect(!warm.failed.load(.acquire));
    }

    // 1. 64 mixed Gaussian + heavy-tail MoE tiles across spec1-w15 & spec1-w16, ALL K = 5, 5.5, 6, 6.5, 7, 7.5, 8.
    {
        const n_tiles: usize = 64;
        const tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(tiles);
        var prng = std.Random.DefaultPrng.init(0x5EC1_9011);
        const rng = prng.random();
        for (0..n_tiles) |ti| {
            for (0..tile_len) |i| {
                var v = rng.floatNorm(f32);
                if (ti >= n_tiles / 2 and (i % 11 == 0)) v = @abs(v) * 3.5;
                tiles[ti * tile_len + i] = v;
            }
        }
        for (decs) |dec| {
            for ([_]u32{ 80, 88, 96, 104, 112, 120, 128 }) |n| {
                const rate = format.Rate{ .n = n };
                try t.expect(spec1_kernel.pullEligible(rate, dec));
                const gp = try t.allocator.alloc(u16, n_tiles * n);
                defer t.allocator.free(gp);
                const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
                defer t.allocator.free(gr);
                const ref_p = try t.allocator.alloc(u16, n_tiles * n);
                defer t.allocator.free(ref_p);
                const ref_r = try t.allocator.alloc(f32, n_tiles * tile_len);
                defer t.allocator.free(ref_r);

                spec1_wava_override = 0;
                defer spec1_wava_override = null;
                spec1_pull_override = false;
                defer spec1_pull_override = null;
                try encodeTiles(t.allocator, rate, dec, tiles, ref_p, ref_r, encode.default_pin_pass);

                spec1_wava_override = null;
                spec1_pull_override = true;
                try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);

                var pull_mse: f64 = 0;
                var tb64_mse: f64 = 0;
                for (0..n_tiles) |ti| {
                    var dec_bits: [tile_len]u16 = undefined;
                    format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                    for (0..tile_len) |i| {
                        try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                        const dp = @as(f64, tiles[ti * tile_len + i] - gr[ti * tile_len + i]);
                        const dr = @as(f64, tiles[ti * tile_len + i] - ref_r[ti * tile_len + i]);
                        pull_mse += dp * dp;
                        tb64_mse += dr * dr;
                    }
                }
                const ratio = pull_mse / tb64_mse;
                try t.expect(ratio <= 1.0005);
            }
        }
    }

    // 1b. Multi-chunk (> launch_tiles_cap = 4096) with embedded outliers in BOTH chunk 0 and chunk 1 + aliased RingSlot growth -> 0 BadTB!
    {
        const n_tiles: usize = launch_tiles_cap + 7; // 4103 tiles: chunk 0 = 4096, chunk 1 = 7 (ragged!)
        const tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(tiles);
        {
            const n_chunks: usize = 8;
            const chunk = (tiles.len + n_chunks - 1) / n_chunks;
            const Fill = struct {
                fn run(slice: []f32, seed: u64) void {
                    var p = std.Random.DefaultPrng.init(seed);
                    const rr = p.random();
                    for (slice) |*v| v.* = rr.floatNorm(f32) * 0.9;
                }
            };
            var fthreads: [n_chunks - 1]std.Thread = undefined;
            var fspawned: usize = 0;
            for (0..n_chunks - 1) |tid| {
                const lo = tid * chunk;
                const hi = @min(lo + chunk, tiles.len);
                if (lo >= hi) continue;
                fthreads[fspawned] = std.Thread.spawn(.{}, Fill.run, .{ tiles[lo..hi], 0x5EC1_4103 +% tid }) catch {
                    Fill.run(tiles[lo..hi], 0x5EC1_4103 +% tid);
                    continue;
                };
                fspawned += 1;
            }
            const last_lo = (n_chunks - 1) * chunk;
            if (last_lo < tiles.len) Fill.run(tiles[last_lo..], 0x5EC1_4103 +% (n_chunks - 1));
            for (fthreads[0..fspawned]) |th| th.join();
        }
        // Inject fallback-triggering outliers in chunk 0 (tile 3, 4095) AND chunk 1 (tile 4096, 4102).
        @memset(tiles[3 * tile_len .. 4 * tile_len], 195.0);
        tiles[4095 * tile_len] = std.math.nan(f32);
        @memset(tiles[4096 * tile_len .. 4097 * tile_len], -195.0);
        tiles[4102 * tile_len] = std.math.inf(f32);

        for ([_]struct { dec: format.Decode, n: u32, pull: bool }{
            .{ .dec = decs[0], .n = 64, .pull = false }, // Commit 1 multi-chunk (K=4 w15)
            .{ .dec = decs[0], .n = 96, .pull = true }, // Commit 2 multi-chunk (K=6 w15)
            .{ .dec = decs[1], .n = 128, .pull = true }, // Commit 2 multi-chunk (K=8 w16)
        }) |c| {
            spec1_pull_override = c.pull;
            defer spec1_pull_override = null;
            const rate = format.Rate{ .n = c.n };
            const gp = try t.allocator.alloc(u16, n_tiles * c.n);
            defer t.allocator.free(gp);
            const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(gr);
            try encodeTiles(t.allocator, rate, c.dec, tiles, gp, gr, encode.default_pin_pass);
            for ([_]usize{ 0, 3, 127, 4094, 4095, 4096, 4101, 4102 }) |ti| {
                var dec_bits: [tile_len]u16 = undefined;
                format.decodeTile(gp[ti * c.n ..][0..c.n], rate, c.dec, &dec_bits);
                for (0..tile_len) |i| {
                    try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                }
            }
        }

        // Aliased RingSlot growth when slot.in_tiles is initially sized for exact n_tiles=5 (not multiple of group=4).
        const ctx = try metal_ctx.default();
        var perm: [tile_len]usize = undefined;
        format.tensorCorePerm(&perm);
        const nt_small: usize = 5;
        const rate96 = format.Rate{ .n = 96 };
        const raw_small = tiles[0 .. nt_small * tile_len];
        const ref_p = try t.allocator.alloc(u16, nt_small * rate96.n);
        defer t.allocator.free(ref_p);
        const ref_r = try t.allocator.alloc(f32, nt_small * tile_len);
        defer t.allocator.free(ref_r);
        try encodeTiles(t.allocator, rate96, decs[0], raw_small, ref_p, ref_r, encode.default_pin_pass);

        var ring: RingSlot = .{};
        defer ring.deinit(ctx);
        const small_buf = try ring.in_tiles.ensure(ctx, nt_small * tile_len * @sizeOf(f32));
        const aliased: []f32 = @alignCast(std.mem.bytesAsSlice(f32, small_buf.bytes()[0 .. nt_small * tile_len * @sizeOf(f32)]));
        for (0..nt_small) |ti| {
            const src = raw_small[ti * tile_len ..][0..tile_len];
            const dst = aliased[ti * tile_len ..][0..tile_len];
            for (dst, perm) |*dv, p| dv.* = src[p];
        }
        var sr = try Search.submitRaw(t.allocator, null, rate96, decs[0], aliased, true, true, true, encode.default_pin_pass, device_threads, &ring);
        defer sr.deinit();
        const got_p = try t.allocator.alloc(u16, nt_small * rate96.n);
        defer t.allocator.free(got_p);
        const got_r = try t.allocator.alloc(f32, nt_small * tile_len);
        defer t.allocator.free(got_r);
        try sr.collect(null, got_p, got_r);
        try t.expectEqualSlices(u16, ref_p, got_p);
        try t.expectEqualSlices(f32, ref_r, got_r);
    }

    // 2. Ragged tile counts (1, 3, 5, 7) + extreme outliers (+25, +195, -195, +1000, NaN, +Inf, -Inf) -> 0 BadTB.
    {
        var prng = std.Random.DefaultPrng.init(0x5EC1_9BAD);
        for (decs) |dec| {
            for ([_]u32{ 80, 96, 128 }) |n| {
                const rate = format.Rate{ .n = n };
                for ([_]usize{ 1, 3, 5, 7 }) |nt| {
                    const tiles = try t.allocator.alloc(f32, nt * tile_len);
                    defer t.allocator.free(tiles);
                    for (tiles) |*v| v.* = prng.random().floatNorm(f32);
                    if (nt == 7) {
                        @memset(tiles[0..tile_len], 25.0);
                        @memset(tiles[tile_len .. 2 * tile_len], 195.0);
                        @memset(tiles[2 * tile_len .. 3 * tile_len], -195.0);
                        @memset(tiles[3 * tile_len .. 4 * tile_len], 1000.0);
                        tiles[4 * tile_len] = std.math.nan(f32);
                        tiles[5 * tile_len] = std.math.inf(f32);
                        tiles[6 * tile_len] = -std.math.inf(f32);
                    }
                    const gp = try t.allocator.alloc(u16, nt * n);
                    defer t.allocator.free(gp);
                    const gr = try t.allocator.alloc(f32, nt * tile_len);
                    defer t.allocator.free(gr);
                    spec1_pull_override = true;
                    defer spec1_pull_override = null;
                    try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);
                    for (0..nt) |ti| {
                        var dec_bits: [tile_len]u16 = undefined;
                        format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                        for (0..tile_len) |i| {
                            try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                        }
                    }
                }
            }
        }
    }

    // 3. Fast 1D Pull scale256 matches exact TB64 scale + full prepareBatch/finishBatch LDLQ end-to-end.
    {
        const rows: usize = 256;
        const cols: usize = 256;
        const inner = try t.allocator.alloc(f32, rows * cols);
        defer t.allocator.free(inner);
        const h = try t.allocator.alloc(f32, rows * rows);
        defer t.allocator.free(h);
        const sign_in = try t.allocator.alloc(f32, rows);
        defer t.allocator.free(sign_in);
        const sign_out = try t.allocator.alloc(f32, cols);
        defer t.allocator.free(sign_out);
        var prng = std.Random.DefaultPrng.init(0x5EC1_95CA);
        const rng = prng.random();
        for (inner) |*v| v.* = rng.floatNorm(f32) * 0.25;
        for (sign_in) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
        for (sign_out) |*v| v.* = if (rng.boolean()) 1.0 else -1.0;
        @memset(h, 0);
        for (0..rows) |i| h[i * rows + i] = 1.0 + @as(f32, @floatFromInt(i % 7)) * 0.1;

        const inners = [_][]const f32{inner};
        for (decs) |dec| {
            for ([_]u32{ 80, 96, 128 }) |n| {
                const rate = format.Rate{ .n = n };
                var g_pull: [1]f32 = undefined;
                var g_ref: [1]f32 = undefined;
                spec1_pull_override = true;
                defer spec1_pull_override = null;
                spec1_scale_fast_override = true;
                defer spec1_scale_fast_override = null;
                try globalScaleBatch(t.allocator, null, rate, dec, encode.default_pin_pass, &inners, rows, cols, &g_pull);
                spec1_scale_fast_override = false;
                spec1_wava_override = 0;
                defer spec1_wava_override = null;
                try globalScaleBatch(t.allocator, null, rate, dec, encode.default_pin_pass, &inners, rows, cols, &g_ref);
                try t.expect(std.math.isFinite(g_pull[0]) and g_pull[0] > 0.1);
                try t.expect(@abs(g_pull[0] - g_ref[0]) / g_ref[0] < 0.05);
            }
        }

        // End-to-end LDLQ batch with RingSlot + 1D Pull at K=6 w15 & K=8 w16.
        const job = TensorJob{ .w = inner, .h = h, .sign_in = sign_in, .sign_out = sign_out, .out_scales = null };
        for ([_]struct { dec: format.Decode, n: u32 }{
            .{ .dec = decs[0], .n = 96 },
            .{ .dec = decs[1], .n = 128 },
        }) |c| {
            var prep = try prepareBatch(t.allocator, null, &.{job}, rows, cols, .auto, .f32);
            defer prep.deinit();
            var res: [1]quantize.Quantized = undefined;
            try finishBatch(t.allocator, null, &prep, .{ .n = c.n }, c.dec, encode.default_pin_pass, null, &res, null);
            defer res[0].deinit(t.allocator);
            try t.expectEqual((rows / 16) * (cols / 16) * c.n, res[0].packed_out.len);
            try t.expect(std.math.isFinite(res[0].g) and res[0].g > 0);
        }
    }
}

test "metal_search: timeline trace emits bento.search on gpu lane when enabled" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    var tmp_dir = t.tmpDir(.{});
    defer tmp_dir.cleanup();

    var path_buf: [512]u8 = undefined;
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir_path = try tmp_dir.dir.realPathFileAlloc(io, ".", t.allocator);
    defer t.allocator.free(dir_path);
    const slice = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/search.jsonl", .{dir_path});
    path_buf[slice.len] = 0;
    const full: [*:0]const u8 = path_buf[0..slice.len :0];

    const n_tiles: usize = 2;
    var tiles: [n_tiles * tile_len]f32 = @splat(0.25);
    const rate = format.Rate{ .n = 32 };
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };
    var packed_out: [n_tiles * 32]u16 = undefined;

    // Disabled run leaves trace unpopulated.
    timeline.closeForTest();
    try encodeTiles(t.allocator, rate, dec, &tiles, &packed_out, null, encode.default_pin_pass);

    try timeline.openPathForTest(full);
    defer timeline.closeForTest();

    {
        const scope = stages_mod.LayerScope.enter(5);
        defer scope.exit();
        try encodeTiles(t.allocator, rate, dec, &tiles, &packed_out, null, encode.default_pin_pass);
        const mixed = format.Decode{ .codebook = .pair1, .window = .w16_18, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-v2") };
        emitBentoSearch(rate, mixed, "pair1_scale", .{ 1, 1 }, 1, n_tiles, encode.default_pin_pass);
    }
    timeline.flush();

    try t.expectEqual(@as(u64, 0), timeline.droppedCount());
    const data = try tmp_dir.dir.readFileAlloc(io, "search.jsonl", t.allocator, .limited(64 * 1024));
    defer t.allocator.free(data);

    var found_search = false;
    var found_scale = false;
    var it = std.mem.tokenizeScalar(u8, data, '\n');
    while (it.next()) |line| {
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, line, .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        if (!std.mem.eql(u8, obj.get("event").?.string, "bento.search")) continue;
        try t.expectEqual(@as(i64, 1), obj.get("v").?.integer);
        try t.expectEqualStrings("gpu", obj.get("lane").?.string);
        try t.expectEqual(@as(i64, 5), obj.get("layer").?.integer);
        const meta = obj.get("meta").?.object;
        try t.expectEqualStrings("pair1", meta.get("codebook").?.string);
        try t.expectEqual(@as(i64, 16), meta.get("window").?.integer);
        try t.expectEqual(@as(i64, 1), meta.get("tensors").?.integer);
        try t.expectEqual(@as(i64, @intCast(n_tiles)), meta.get("tiles").?.integer);
        try t.expectEqual(@as(i64, @intCast(encode.default_pin_pass)), meta.get("pin_pass").?.integer);
        if (std.mem.eql(u8, meta.get("kernel").?.string, "pair1_scale")) found_scale = true else found_search = true;
    }
    try t.expect(found_search and found_scale);
}

test "convert: staggered LDLQ lanes match serial CPU Viterbi across deferred chunks byte for byte" {
    const t = std.testing;
    const a = t.allocator;
    const rows = 384;
    const cols = 32;
    const stride = 16 * cols;
    const rate = format.Rate{ .n = 16 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    var enc = try encode.Encoder.initPinned(a, rate, dec, 16);
    defer enc.deinit();
    // Use real CPU paths and reconstructions in place of a Metal command buffer.
    const Host = struct {
        batch: Batch,
        encoder: *encode.Encoder,
        idx: [2][stride]u16 = undefined,

        fn submit(batch: *Batch, ln: *Lane) Error!void {
            const self: *@This() = @fieldParentPtr("batch", batch);
            const codes = &self.idx[@intFromBool(ln == &batch.lanes[1])];
            for (0..cols / 16) |tile| {
                const base = tile * tile_len;
                var x: [tile_len]f32 = undefined;
                for (batch.perm, 0..) |p, j| x[p] = ln.tiles[base + j];
                var words: [rate.n]u16 = undefined;
                _ = try self.encoder.encodeTile(&x, &words, null);
                for (self.encoder.path, 0..) |cw, j| {
                    codes[base + j] = cw;
                    ln.tiles[base + j] = self.encoder.table[cw];
                }
            }
            ln.search = .{ .ctx = undefined, .rate = rate, .owns_bufs = false, .n_tiles = cols / 16, .idx_ptr = codes, .q_ptr = ln.tiles.ptr };
        }
    };
    const pool = try Pool.init(a, 2);
    defer pool.deinit();
    var rng = std.Random.DefaultPrng.init(831);
    var l: [rows * rows]f32 = undefined;
    for (&l) |*v| v.* = rng.random().floatNorm(f32) * 0.03;
    const steps = try ldlqSteps(a, rows);
    defer a.free(steps);
    var raw: [2][rows * cols]f32 = undefined;
    var tiles: [2][stride]f32 = undefined;
    var output: [2][rows * cols / tile_len * rate.n]u16 = undefined;
    var packed_out = [_][]u16{ &output[0], &output[1] };
    var states: [2]Ldlq = undefined;
    var made: usize = 0;
    defer for (states[0..made]) |*st_| st_.deinit();
    defer pool.wait();
    var host = Host{ .encoder = &enc, .batch = .{
        .allocator = a,
        .pool = pool,
        .ctx = undefined,
        .rate = rate,
        .dec = dec,
        .pin_pass = 16,
        .states = &states,
        .steps = steps,
        .cols = cols,
        .packed_out = &packed_out,
        .stages = null,
        .gpu_feedback = false,
        .perm = enc.perm,
        .ks = enc.ks,
        .pair_ks = undefined,
        .n_lanes = 2,
        .save_rec = true,
        .submit = Host.submit,
    } };
    const batch = &host.batch;
    for (&batch.lanes, 0..) |*ln, b| {
        for (&raw[b]) |*v| v.* = rng.random().floatNorm(f32);
        quantize.scaleInto(&raw[b], &raw[b], 0.731);
        states[b] = try Ldlq.init(a, &raw[b], &l, rows, cols);
        made += 1;
        ln.* = .{ .states = states[b..][0..1], .packed_out = packed_out[b..][0..1], .tiles = &tiles[b], .ring = undefined, .stride = stride };
        try batch.launch(ln, steps[0]);
    }
    var ready: @import("../core/pool.zig").Event = .{};
    ready.signal();
    try batch.run(null, &ready);
    try t.expectEqual(@as(usize, 10), batch.remaining());
    var lap = stages_mod.Lap.start(null);
    var tail = Overlap{ .batch = batch, .lap = &lap };
    for (0..9) |_| try tail.advance();
    try t.expectEqual(@as(usize, 1), batch.remaining());
    try batch.run(null, null);

    @import("../core/pool.zig").setCpuCap(1);
    defer @import("../core/pool.zig").setCpuCap(null);
    var wants: [2][rows * cols / tile_len * rate.n]u16 = undefined;
    var reconstructed: [2][rows * cols]f32 = undefined;
    const LdlqRef = struct {
        rec: *[rows * cols]f32,
        inner: *const [rows * cols]f32,
        l: *const [rows * rows]f32,
        want: *[rows * cols / tile_len * rate.n]u16,
        dec: format.Decode,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            var gpa: std.heap.DebugAllocator(.{ .safety = true, .thread_safe = false, .stack_trace_frames = 0 }) = .init;
            defer if (gpa.deinit() != .ok and self.err == null) {
                self.err = error.MemoryLeakDetected;
            };
            const wa = gpa.allocator();
            var e = encode.Encoder.initPinned(wa, rate, self.dec, 16) catch |err| {
                self.err = err;
                return;
            };
            defer e.deinit();
            quantize.ldlq(wa, &e, self.inner, self.l, rows, cols, self.want, self.rec) catch |err| {
                self.err = err;
                return;
            };
        }
    };
    var ref1 = LdlqRef{ .inner = &raw[1], .l = &l, .want = &wants[1], .rec = &reconstructed[1], .dec = dec };
    var th1 = std.Thread.spawn(.{}, LdlqRef.run, .{&ref1}) catch null;
    defer if (th1) |th| th.join();
    try quantize.ldlq(a, &enc, &raw[0], &l, rows, cols, &wants[0], &reconstructed[0]);
    if (th1) |th| {
        th.join();
        th1 = null;
    } else {
        ref1.run();
    }
    if (ref1.err) |e| return e;
    for (&reconstructed, &states) |*want, *state| try t.expectEqualSlices(f32, want, state.prod);
    for (wants, packed_out) |want, got| try t.expectEqualSlices(u16, &want, got);
}

test "convert: Batch.run drains async feedDeferred pool on side error and matches staggered BLAS feedback" {
    const t = std.testing;
    const a = t.allocator;
    const rows = 384;
    const cols = 32;
    const stride = 16 * cols;
    const rate = format.Rate{ .n = 16 };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    var enc = try encode.Encoder.initPinned(a, rate, dec, 16);
    defer enc.deinit();
    const Host = struct {
        batch: Batch,
        encoder: *encode.Encoder,
        idx: [2][stride]u16 = undefined,

        fn submit(batch: *Batch, ln: *Lane) Error!void {
            const self: *@This() = @fieldParentPtr("batch", batch);
            const codes = &self.idx[@intFromBool(ln == &batch.lanes[1])];
            for (0..cols / 16) |tile| {
                const base = tile * tile_len;
                var x: [tile_len]f32 = undefined;
                for (batch.perm, 0..) |p, j| x[p] = ln.tiles[base + j];
                var words: [rate.n]u16 = undefined;
                _ = try self.encoder.encodeTile(&x, &words, null);
                for (self.encoder.path, 0..) |cw, j| {
                    codes[base + j] = cw;
                    ln.tiles[base + j] = self.encoder.table[cw];
                }
            }
            ln.search = .{ .ctx = undefined, .rate = rate, .owns_bufs = false, .n_tiles = cols / 16, .idx_ptr = codes, .q_ptr = ln.tiles.ptr };
        }
    };
    const pool = try Pool.init(a, 2);
    defer pool.deinit();
    var rng = std.Random.DefaultPrng.init(832);
    var l: [rows * rows]f32 = undefined;
    for (&l) |*v| v.* = rng.random().floatNorm(f32) * 0.03;
    const steps = try ldlqSteps(a, rows);
    defer a.free(steps);
    var raw: [2][rows * cols]f32 = undefined;
    for (&raw) |*r| {
        for (r) |*v| v.* = rng.random().floatNorm(f32);
        quantize.scaleInto(r, r, 0.731);
    }

    // 1. Failing `side` right after chunk 0 commits (while `pool.start(feedDeferred)` is in flight)
    //    must wait for `pool` to become completely idle before `Batch.run` returns.
    {
        var tiles: [2][stride]f32 = undefined;
        var output: [2][rows * cols / tile_len * rate.n]u16 = undefined;
        var packed_out = [_][]u16{ &output[0], &output[1] };
        var states: [2]Ldlq = undefined;
        var made: usize = 0;
        defer for (states[0..made]) |*st_| st_.deinit();
        var host = Host{ .encoder = &enc, .batch = .{
            .allocator = a,
            .pool = pool,
            .ctx = undefined,
            .rate = rate,
            .dec = dec,
            .pin_pass = 16,
            .states = &states,
            .steps = steps,
            .cols = cols,
            .packed_out = &packed_out,
            .stages = null,
            .gpu_feedback = false,
            .perm = enc.perm,
            .ks = enc.ks,
            .pair_ks = undefined,
            .n_lanes = 2,
            .submit = Host.submit,
        } };
        const batch = &host.batch;
        for (&batch.lanes, 0..) |*ln, b| {
            states[b] = try Ldlq.init(a, &raw[b], &l, rows, cols);
            made += 1;
            ln.* = .{ .states = states[b..][0..1], .packed_out = packed_out[b..][0..1], .tiles = &tiles[b], .ring = undefined, .stride = stride };
            try batch.launch(ln, steps[0]);
        }
        const FailAfterCommit = struct {
            calls: usize = 0,
            fn step(ctx: *anyopaque) anyerror!bool {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.calls += 1;
                // Call 9 runs at cursor=16, immediately after chunk 0's `feedDeferred` was started on `pool`.
                if (self.calls == 9) return error.SideJobBoom;
                return true;
            }
        };
        var fail_side = FailAfterCommit{};
        try expectError(error.SideJobBoom, batch.run(.{ .ctx = &fail_side, .step = FailAfterCommit.step }, null));
        // Pool must already be idle (no manual `pool.wait()`), safe to dispatch immediately before `states.deinit()`.
        try t.expectEqual(@as(usize, 0), pool.busy);
        var hits: [16]std.atomic.Value(u32) = undefined;
        for (&hits) |*h| h.* = .init(0);
        const ProbeJob = struct {
            fn work(hs: *[16]std.atomic.Value(u32), i: usize) void {
                _ = hs[i].fetchAdd(1, .monotonic);
            }
        };
        pool.run(hits.len, &hits, ProbeJob.work);
        for (&hits) |*h| try t.expectEqual(@as(u32, 1), h.load(.monotonic));
    }

    // 2. Staggered `gpu_feedback = true` (`prepareBlas`/`commitChunkBlas`/`feedDeferredBlas`)
    //    matches serial `gpu_feedback = true` byte for byte across lazy `prod` clear and `Overlap`.
    var blas_staggered: [2][rows * cols / tile_len * rate.n]u16 = undefined;
    var blas_serial: [2][rows * cols / tile_len * rate.n]u16 = undefined;
    for ([_]bool{ true, false }) |stagger| {
        var tiles: [2][stride]f32 = undefined;
        const out_arr = if (stagger) &blas_staggered else &blas_serial;
        var packed_out = [_][]u16{ &out_arr[0], &out_arr[1] };
        var states: [2]Ldlq = undefined;
        var made: usize = 0;
        defer for (states[0..made]) |*st_| st_.deinit();
        var host = Host{ .encoder = &enc, .batch = .{
            .allocator = a,
            .pool = pool,
            .ctx = undefined,
            .rate = rate,
            .dec = dec,
            .pin_pass = 16,
            .states = &states,
            .steps = steps,
            .cols = cols,
            .packed_out = &packed_out,
            .stages = null,
            .gpu_feedback = true,
            .perm = enc.perm,
            .ks = enc.ks,
            .pair_ks = undefined,
            .n_lanes = 2,
            .submit = Host.submit,
        } };
        const batch = &host.batch;
        for (&batch.lanes, 0..) |*ln, b| {
            states[b] = try Ldlq.init(a, &raw[b], &l, rows, cols);
            made += 1;
            ln.* = .{ .states = states[b..][0..1], .packed_out = packed_out[b..][0..1], .tiles = &tiles[b], .ring = undefined, .stride = stride, .single_threaded_blas = true };
            try batch.launch(ln, steps[0]);
        }
        if (stagger) {
            var ready: @import("../core/pool.zig").Event = .{};
            ready.signal();
            try batch.run(null, &ready);
            try t.expectEqual(@as(usize, 10), batch.remaining());
            var lap = stages_mod.Lap.start(null);
            var tail = Overlap{ .batch = batch, .lap = &lap };
            for (0..9) |_| try tail.advance();
            try t.expectEqual(@as(usize, 1), batch.remaining());
            try batch.run(null, null);
        } else {
            try batch.run(null, null);
        }
    }
    for (&blas_serial, &blas_staggered) |want, got| try t.expectEqualSlices(u16, &want, &got);
}

test "metal_search: PAIR1-W18 FP-WAVA + W18 fallback emit 0 BadTB, match TB32 MSE, and handle NaN/Inf/outliers" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const dec_w18 = format.Decode{ .codebook = .pair1, .window = .w18, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };
    const dec_mix = format.Decode{ .codebook = .pair1, .window = .w16_18, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };

    for (0..25) |i| {
        const n: u32 = @intCast(32 + 2 * i);
        try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(n, .w18));
    }
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(24, .w16));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(32, .w16));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(42, .w16));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(44, .w16));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(62, .w16));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(64, .w16));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(44, .w18));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(46, .w18));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(48, .w18));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(64, .w18));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(44, .w16_18));
    try t.expectEqual(@as(u32, 32), defaultPairWavaWarm(48, .w16_18));

    // 1. 32 mixed Gaussian + heavy-tail tiles across W18 rates n = 44, 48, 56, 64: 0 BadTB + MSE parity vs exact 2-pass pin_pass=64.
    {
        const n_tiles: usize = 32;
        const tiles = try t.allocator.alloc(f32, n_tiles * tile_len);
        defer t.allocator.free(tiles);
        var prng = std.Random.DefaultPrng.init(0x718E_2026);
        const rng = prng.random();
        for (0..n_tiles) |ti| {
            for (0..tile_len) |i| {
                var v = rng.floatNorm(f32);
                if (ti >= n_tiles / 2 and (i % 13 == 0)) v = @abs(v) * 3.5;
                tiles[ti * tile_len + i] = v;
            }
        }
        for ([_]u32{ 44, 48, 56, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            const dec = if (n == 48) dec_mix else dec_w18;
            const gp = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(gp);
            const gr = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(gr);
            const ref_p = try t.allocator.alloc(u16, n_tiles * n);
            defer t.allocator.free(ref_p);
            const ref_r = try t.allocator.alloc(f32, n_tiles * tile_len);
            defer t.allocator.free(ref_r);

            pair_wava_override = 0;
            defer pair_wava_override = null;
            try encodeTiles(t.allocator, rate, dec, tiles, ref_p, ref_r, encode.default_pin_pass);

            pair_wava_override = null;
            try encodeTiles(t.allocator, rate, dec, tiles, gp, gr, encode.default_pin_pass);

            var wava_mse: f64 = 0;
            var exact_mse: f64 = 0;
            for (0..n_tiles) |ti| {
                var dec_bits: [tile_len]u16 = undefined;
                format.decodeTile(gp[ti * n ..][0..n], rate, dec, &dec_bits);
                for (0..tile_len) |i| {
                    try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                    const dw = @as(f64, tiles[ti * tile_len + i] - gr[ti * tile_len + i]);
                    const dr = @as(f64, tiles[ti * tile_len + i] - ref_r[ti * tile_len + i]);
                    wava_mse += dw * dw;
                    exact_mse += dr * dr;
                }
            }
            try t.expect(wava_mse / exact_mse < 1.005);
        }
    }

    // 2. Extreme outliers + NaN/+Inf/-Inf trigger W18 fallback cleanly with 0 BadTB and finite reconstructions.
    {
        var prng = std.Random.DefaultPrng.init(0x718E_BAD7);
        for ([_]u32{ 44, 48, 64 }) |n| {
            const rate = format.Rate{ .n = n };
            const nt: usize = 7;
            const tiles = try t.allocator.alloc(f32, nt * tile_len);
            defer t.allocator.free(tiles);
            for (tiles) |*v| v.* = prng.random().floatNorm(f32);
            @memset(tiles[0..tile_len], 25.0);
            @memset(tiles[tile_len .. 2 * tile_len], 195.0);
            @memset(tiles[2 * tile_len .. 3 * tile_len], -195.0);
            @memset(tiles[3 * tile_len .. 4 * tile_len], 1000.0);
            tiles[4 * tile_len] = std.math.nan(f32);
            tiles[5 * tile_len + 100] = std.math.inf(f32);
            tiles[6 * tile_len + 100] = -std.math.inf(f32);

            const gp = try t.allocator.alloc(u16, nt * n);
            defer t.allocator.free(gp);
            const gr = try t.allocator.alloc(f32, nt * tile_len);
            defer t.allocator.free(gr);
            try encodeTiles(t.allocator, rate, dec_w18, tiles, gp, gr, encode.default_pin_pass);
            for (0..nt) |ti| {
                var dec_bits: [tile_len]u16 = undefined;
                format.decodeTile(gp[ti * n ..][0..n], rate, dec_w18, &dec_bits);
                for (0..tile_len) |i| {
                    try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[ti * tile_len + i]);
                }
            }
        }
    }
}

test "metal_search: beamSource exact H_edge tail trim and sphereScale NaN/Inf guards compile and run cleanly" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const ctx = try metal_ctx.default();
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };

    // 1. Direct GPU execution of beamSource across odd (3, 1) and even (2) H_edge tail lengths + NaN/Inf/high-variance tiles.
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    const n_tiles: usize = 5;
    var tiles: [n_tiles * tile_len]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xBEA1_7A11);
    for (0..tile_len) |i| tiles[i] = prng.random().floatNorm(f32);
    @memset(tiles[tile_len .. 2 * tile_len], 40.0); // high-variance tile that would saturate without re-centering
    @memset(tiles[2 * tile_len .. 3 * tile_len], 0.5);
    tiles[2 * tile_len + 7] = std.math.nan(f32);
    tiles[2 * tile_len + 249] = std.math.nan(f32); // tail step NaN
    @memset(tiles[3 * tile_len .. 4 * tile_len], -0.5);
    tiles[3 * tile_len + 13] = std.math.inf(f32);
    tiles[3 * tile_len + 250] = -std.math.inf(f32);
    for (4 * tile_len..5 * tile_len) |i| tiles[i] = prng.random().floatNorm(f32) * 3.0;

    for ([_]u32{ 40, 44, 48, 64 }) |n| {
        const rate = format.Rate{ .n = n };
        const beam: u32 = 32;
        const sm = pair_kernel.beamSm(n);
        const tail_len = pair_kernel.beamTailLen(n);
        const src = try pair_kernel.beamSource(t.allocator, n, beam);
        defer t.allocator.free(src);
        const hdr = try pair_kernel.header(t.allocator, n);
        defer t.allocator.free(hdr);
        var key_buf: [64]u8 = undefined;
        const key = std.fmt.bufPrint(&key_buf, "test_beam_direct_n{d}_b{d}", .{ n, beam }) catch unreachable;
        const pipe = try compilePairPipeline(t.allocator, ctx, key, hdr, src);
        const dq_buf = try pairTable(t.allocator, ctx, rate);

        const in_e = try ctx.acquirePooled(n_tiles * tile_len * @sizeOf(f32));
        defer ctx.releasePooled(in_e);
        const q_e = try ctx.acquirePooled(n_tiles * tile_len * @sizeOf(f32));
        defer ctx.releasePooled(q_e);
        const idx_e = try ctx.acquirePooled(n_tiles * pair_search.pairs * @sizeOf(u16));
        defer ctx.releasePooled(idx_e);
        const edge_elems: usize = 128 * @as(usize, beam) + @as(usize, tail_len) * @as(usize, sm);
        const edges_e = try ctx.acquirePooled(n_tiles * edge_elems * @sizeOf(u16));
        defer ctx.releasePooled(edges_e);
        const costs_e = try ctx.acquirePooled(n_tiles * 128 * @as(usize, beam));
        defer ctx.releasePooled(costs_e);

        const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_e.buf.bytes()[0 .. n_tiles * tile_len * @sizeOf(f32)]));
        for (0..n_tiles) |ti| {
            for (perm, 0..) |p, i| in_f32[ti * tile_len + i] = tiles[ti * tile_len + p];
        }
        const pass = ctx.begin();
        pass.pipeline(pipe);
        pass.buffer(in_e.buf, 0, 0);
        pass.buffer(dq_buf, 0, 1);
        pass.buffer(q_e.buf, 0, 2);
        pass.buffer(idx_e.buf, 0, 3);
        pass.buffer(edges_e.buf, 0, 4);
        pass.buffer(costs_e.buf, 0, 5);
        pass.dispatchGroups(.{ .x = n_tiles }, .{ .x = pair_kernel.beam_threads });
        try pass.commit().wait();

        const idx_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, idx_e.buf.bytes()[0 .. n_tiles * pair_search.pairs * @sizeOf(u16)]));
        const q_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, q_e.buf.bytes()[0 .. n_tiles * tile_len * @sizeOf(f32)]));
        for (0..n_tiles) |ti| {
            var states: [tile_len]u16 = undefined;
            var ks: [tile_len]u8 = undefined;
            pair_search.expandScalar(rate, idx_u16[ti * pair_search.pairs ..][0..pair_search.pairs], &states, &ks);
            var packed_tile: [64]u16 = undefined;
            encode.Encoder.packStates(rate, &ks, &states, packed_tile[0..n]);
            var dec_bits: [tile_len]u16 = undefined;
            format.decodeTile(packed_tile[0..n], rate, dec, &dec_bits);
            for (perm, 0..) |p, i| {
                const rv = q_f32[ti * tile_len + i];
                try t.expect(std.math.isFinite(rv));
                try t.expectEqual(format.f16BitsToF32(dec_bits[p]), rv);
            }
        }
    }

    // 2. sphereScatterScaleSource (n=64) and spherePullScaleSource (n=60) stay finite and unpolluted on NaN/Inf tiles.
    for ([_]u32{ 60, 64 }) |n| {
        const rate = format.Rate{ .n = n };
        const pipe = try getPairSphereScaleKernel(t.allocator, ctx, n);
        const tables = try getSphereTables(t.allocator, ctx, rate);
        const dummy = try dummyBuf(ctx);
        const rows: usize = pair_kernel.sphere_tiles_tg;
        const in_e = try ctx.acquirePooled(rows * tile_len * @sizeOf(f32));
        defer ctx.releasePooled(in_e);
        const sse_e = try ctx.acquirePooled(rows * @sizeOf(f32));
        defer ctx.releasePooled(sse_e);

        const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_e.buf.bytes()[0 .. rows * tile_len * @sizeOf(f32)]));
        @memset(in_f32, 0.25);
        in_f32[1 * tile_len + 10] = std.math.nan(f32);
        in_f32[2 * tile_len + 20] = std.math.inf(f32);
        in_f32[3 * tile_len + 30] = -std.math.inf(f32);

        const pass = ctx.begin();
        pass.pipeline(pipe);
        pass.buffer(in_e.buf, 0, 0);
        pass.buffer(tables.lookup, 0, 1);
        pass.buffer(sse_e.buf, 0, 2);
        pass.buffer(dummy, 0, 3);
        pass.buffer(dummy, 0, 4);
        pass.buffer(tables.radial_bounds, 0, 5);
        pass.dispatchGroups(.{ .x = 1 }, .{ .x = pair_kernel.sphere_threads });
        try pass.commit().wait();

        const sse: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, sse_e.buf.bytes()[0 .. rows * @sizeOf(f32)]));
        for (sse) |v| {
            try t.expect(std.math.isFinite(v));
            try t.expect(v >= 0.0 and v < 1000.0); // must not accumulate INF (65504.0f) per NaN/Inf step
        }
    }
}

test "splithunt: warpBeamSource preserves valid tail-biting when pi=0 target is a huge finite outlier (1e20f)" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };
    const rate = format.Rate{ .n = 48 };

    var tiles: [tile_len]f32 = @splat(0.25);
    // Put 1e20f at tensorCorePerm[0] so after gather it lands at in_t[0].x (pi=0 in warpBeamSource).
    // pi=0 omits clamp(-120, 120) so d.x*d.x overflows to +Inf > INF_F (1e30f), leaving all lanes dead -> BadTB!
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    tiles[perm[0]] = 1e20;

    var gp: [48]u16 = undefined;
    var gr: [tile_len]f32 = undefined;
    pair_beam_override = 32;
    defer pair_beam_override = null;
    try encodeTiles(t.allocator, rate, dec, &tiles, &gp, &gr, encode.default_pin_pass);

    var dec_bits: [tile_len]u16 = undefined;
    format.decodeTile(&gp, rate, dec, &dec_bits);
    for (0..tile_len) |i| {
        try t.expectEqual(format.f16BitsToF32(dec_bits[i]), gr[i]);
    }
}

test "splithunt2: PAIR1 sphereScatterScaleSource (n=64) and spherePullScaleSource (n=56) must clamp finite outliers" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const ctx = try metal_ctx.default();
    const dummy = try dummyBuf(ctx);

    // PAIR1 sphereScatterScaleSource (n=64) & spherePullScaleSource (n=56) sanitize NaN/Inf to 0,
    // but omit finite outlier clamping -> a single 1e20f at pi=0 overflows half to INF (65504),
    // leaving my_prev=INF so ALL 127 remaining normal steps become dead (scatter adds 65504 per step -> 8.3e6)!
    for ([_]u32{ 56, 64 }) |n| {
        const rate = format.Rate{ .n = n };
        const pipe = try getPairSphereScaleKernel(t.allocator, ctx, n);
        const tables = try getSphereTables(t.allocator, ctx, rate);
        const rows: usize = pair_kernel.sphere_tiles_tg;
        const in_e = try ctx.acquirePooled(rows * tile_len * @sizeOf(f32));
        defer ctx.releasePooled(in_e);
        const sse_e = try ctx.acquirePooled(rows * @sizeOf(f32));
        defer ctx.releasePooled(sse_e);

        const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_e.buf.bytes()[0 .. rows * tile_len * @sizeOf(f32)]));
        @memset(in_f32, 0.25);
        in_f32[1 * tile_len + 0] = 1e20; // single huge finite outlier at step 0

        const pass = ctx.begin();
        pass.pipeline(pipe);
        pass.buffer(in_e.buf, 0, 0);
        pass.buffer(tables.lookup, 0, 1);
        pass.buffer(sse_e.buf, 0, 2);
        pass.buffer(dummy, 0, 3);
        pass.buffer(dummy, 0, 4);
        pass.buffer(tables.radial_bounds, 0, 5);
        pass.dispatchGroups(.{ .x = 1 }, .{ .x = pair_kernel.sphere_threads });
        try pass.commit().wait();

        const sse: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, sse_e.buf.bytes()[0 .. rows * @sizeOf(f32)]));
        // Must not kill the remaining 127 steps to INF (65504 per step in scatter -> 8.3e6, or 65504 dead tile in pull)!
        try t.expect(std.math.isFinite(sse[1]) and sse[1] < 65504.0);
    }
}

test "splithunt2: SPEC1 pullScaleSource (K=7) must sanitize NaN/Inf and clamp finite outliers" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const ctx = try metal_ctx.default();
    const dummy = try dummyBuf(ctx);

    // SPEC1 pullScaleSource (K=7, w16) neither sanitizes NaN/Inf nor clamps finite outliers ->
    // a single NaN / +Inf / 1e20f at step 0 kills every state to INF (65504)!
    const dec = format.Decode{ .codebook = .spec1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w16") };
    const rate = format.Rate{ .n = 112 }; // K=7 -> pullScaleSource
    const hm = (encode.Code.of(dec, rate) orelse return error.CodebookUnsupported).hash_mask;
    const pipe = try getSpec1PullScaleKernel(t.allocator, ctx, rate, dec.window);
    const pull_bufs = try getSpec1PullTables(t.allocator, ctx, rate, dec.window, hm);
    const in_e = try ctx.acquirePooled(4 * tile_len * @sizeOf(f32));
    defer ctx.releasePooled(in_e);
    const sse_e = try ctx.acquirePooled(4 * @sizeOf(f32));
    defer ctx.releasePooled(sse_e);

    const in_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, in_e.buf.bytes()[0 .. 4 * tile_len * @sizeOf(f32)]));
    @memset(in_f32, 0.25);
    in_f32[1 * tile_len + 0] = std.math.nan(f32);
    in_f32[2 * tile_len + 0] = std.math.inf(f32);
    in_f32[3 * tile_len + 0] = 1e20;

    const pass = ctx.begin();
    pass.pipeline(pipe);
    pass.buffer(in_e.buf, 0, 0);
    pass.buffer(pull_bufs.sorted, 0, 1);
    pass.buffer(sse_e.buf, 0, 2);
    pass.buffer(dummy, 0, 3);
    pass.buffer(dummy, 0, 4);
    pass.buffer(pull_bufs.bin_meta, 0, 5);
    pass.dispatchGroups(.{ .x = 4 }, .{ .x = spec1_kernel.pullThreads(rate, dec.window) });
    try pass.commit().wait();

    const sse: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, sse_e.buf.bytes()[0 .. 4 * @sizeOf(f32)]));
    for (sse) |v| {
        try t.expect(std.math.isFinite(v) and v >= 0.0 and v < 65504.0);
    }
}

test "pair_kernel: indirect fallback default and opt-out" {
    try std.testing.expect(defaultOn(null));
    try std.testing.expect(defaultOn("1"));
    try std.testing.expect(!defaultOn(""));
    try std.testing.expect(!defaultOn("0"));
    try std.testing.expect(!defaultOn("00"));
    try std.testing.expect(!defaultOn("FaLsE"));
}

test "pair_kernel: fallback scratch and exact overflow ranges" {
    const t = std.testing;
    try t.expectEqual(64, inlineCapacity(4096, 32 * 1024, 1024));
    try t.expectEqual(128, inlineCapacity(4096, 128 * 1024 + 1, 1024));
    try t.expectEqual(3, inlineCapacity(3, 1024, 1024));
    for ([_]usize{ 0, 1, 63, 64, 65, 4096, 4097 }) |failed| {
        const tail = fallbackTail(failed, 4096, 64);
        try t.expectEqual(@min(failed, 64), tail.start);
        try t.expectEqual(@min(failed, 4096), tail.end);
        try t.expectEqual(@min(failed, 4096) -| 64, tail.end - tail.start);
    }
    try t.expectEqual(0, fallbackTail(9, 10, 0).start);
}

test "metal_search_cpu: failed overflow recovery is terminal across collect retries" {
    var failures = [_]u32{ 2, 0, 0, 1, 0 };
    var search = Search{
        .ctx = undefined,
        .rate = .{ .n = 24 },
        .n_tiles = 2,
        .idx_ptr = undefined,
        .q_ptr = undefined,
        .fail_meta_ptr = &failures,
        .fb_rows = 2,
        .fb_inline_cap = 1,
    };
    // A suffix with no bound pipeline must fail before touching the queue.
    try expectError(error.MetalCommand, search.waitEval(null, false, false));
    try std.testing.expect(search.fail_meta_ptr == null);
    try expectError(error.MetalCommand, search.collect(null, null, null));
}

test "pair_kernel: W16 BP4 and W18 wide WAVA stay active with FP16 requested" {
    const t = std.testing;
    const prev = pair_fp16_override;
    const warm = pair_wava_override;
    defer {
        pair_fp16_override = prev;
        pair_wava_override = warm;
    }
    pair_fp16_override = true;
    pair_wava_override = 24;
    try t.expectEqual(24, activePairWavaWindow(24, .w16_18, encode.default_pin_pass));
    try t.expect(useBp4(24, pairPlan(24)));
    for ([_]u32{ 24, 26, 28, 30 }) |n| try t.expectEqual(32, defaultPairWavaWarm(n, .w16));
    const bp = try pair_kernel.fpWavaBp4N24Source(t.allocator, 24);
    defer t.allocator.free(bp);
    try t.expect(std.mem.indexOf(u8, bp, "tile_base + grp") != null);
    try t.expect(std.mem.indexOf(u8, bp, "ulong(idx) * 2ul") != null);
    pair_wava_override = 12;
    try t.expectEqual(12, activePairWavaWindow(48, .w16_18, encode.default_pin_pass));
    const wide = try pair_kernel.fpWavaSourceEx(t.allocator, 48, .{ .window = .w16_18, .tiles = 1, .threads = 512, .table_rows = 0 }, 12, true);
    defer t.allocator.free(wide);
    for ([_][]const u8{ "float best[", "18u - kn", "pi != 127u", "tile_base + tile" }) |part|
        try t.expect(std.mem.indexOf(u8, wide, part) != null);
}

test "metal_search_cpu: lane padding cannot wrap the failure counter" {
    const max = std.math.maxInt(u32);
    try std.testing.expectEqual(max, try paddedPairRows(max, 1));
    try expectError(error.GeometryUnsupported, paddedPairRows(max, 4));
    try expectError(error.GeometryUnsupported, paddedPairRows(std.math.maxInt(usize), 1));
}

test "metal_search_cpu: nine probes preserve the ten-probe golden midpoint for every branch sequence" {
    const bracket = quantize.gScaleBracket(.pair1);
    const steps = scaleSteps(bracket);
    try std.testing.expectEqual(8, steps);
    for (0..256) |choices| {
        var ref = ScaleState.init(bracket);
        var actual = ref;
        var probes: usize = 2;
        for (0..steps) |i| {
            const left = choices & (@as(usize, 1) << @intCast(i)) != 0;
            if (left) {
                ref.b = ref.x2;
                ref.x2 = ref.x1;
                ref.x1 = ref.a + scale_ratio * (ref.b - ref.a);
            } else {
                ref.a = ref.x1;
                ref.x1 = ref.x2;
                ref.x2 = ref.b - scale_ratio * (ref.b - ref.a);
            }
            actual.f1 = if (left) 0 else 1;
            actual.f2 = 1;
            const next = actual.narrow(i + 1 == steps) orelse break;
            probes += 1;
            actual.rotate(next, 0);
        }
        try std.testing.expectEqual(9, probes);
        try std.testing.expectEqual((ref.a + ref.b) / 2, (actual.a + actual.b) / 2);
    }
}

test "metal_search: PAIR1 indirect fallback matches host recovery across ragged BP4 chunks" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const ctx = try metal_ctx.default();
    const rate = format.Rate{ .n = 24 };
    const dec = format.Decode{ .codebook = .pair1, .window = .w16, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w16-v1") };
    const plan = pair_kernel.Plan{ .tiles = 1, .threads = 1024, .table_rows = 256 };
    const prev_fp16 = pair_fp16_override;
    const prev_mode = pair_search.i8_aware;
    defer {
        pair_fp16_override = prev_fp16;
        pair_search.i8_aware = prev_mode;
    }
    pair_fp16_override = true;
    pair_search.i8_aware = .off;
    const cap = 3;
    const max_rows = 11;
    var tiles: [max_rows * tile_len]f32 = undefined;
    var random = std.Random.DefaultPrng.init(0xB1E2);
    var ring = RingSlot{};
    defer ring.deinit(ctx);
    const output = try ring.out_q.ensure(ctx, tiles.len * @sizeOf(f32));
    for ([_]usize{ 0, 1, cap - 1, cap, cap + 1, max_rows }) |failed| {
        const rows = @max(failed, 1);
        const input = tiles[0 .. rows * tile_len];
        if (failed == 0) {
            // Codeword zero gives a zero-cost closed path with the lowest endpoint.
            const zero = format.decodePair(0, format.pair1Pair(rate).?);
            for (input, 0..) |*v, i| v.* = format.f16BitsToF32(zero[i % 2]);
        } else {
            // The final pair saturates every BP4 survivor. Pinned recovery clamps it.
            for (input, 0..) |*v, i| v.* = if (i % tile_len == tile_len - 1) 1000 else random.random().floatNorm(f32);
        }

        var expected: [max_rows * rate.n]u16 = undefined;
        var actual: [max_rows * rate.n]u16 = undefined;
        var recon: [tiles.len]f32 = undefined;
        var reference: [tiles.len]f32 = undefined;
        const words = rows * rate.n;
        for ([_]bool{ false, true }) |indirect| {
            @memset(output.bytes(), 0xff);
            var search = try Search.submitPairWava(t.allocator, ctx, null, rate, dec, input, true, plan, 24, &ring, encode.default_pin_pass, 1, .{
                .indirect = indirect,
                .launch = if (indirect) 4 else max_rows,
                .prefix = cap,
            });
            defer search.deinit();
            try t.expectEqual(if (indirect) @min(rows, cap) else 0, search.fb_inline_cap);
            const pending = search.committed.?;
            search.committed = null;
            try pending.wait();
            const meta = search.fail_meta_ptr.?;
            try t.expectEqual(failed, meta[0]);
            if (!indirect and search.fb_threads == 1024) {
                // Before recovery reuses scratch, inspect all eight parents in the final word.
                const words_per_tile = pair_kernel.bp4_n24_tile_bytes / @sizeOf(u32);
                const parents = ring.temp_edges.slice(u32, rows * words_per_tile);
                if (failed != 0) {
                    for (0..rows) |row| try t.expectEqual(0x88888888, parents[(row + 1) * words_per_tile - 1]);
                } else {
                    try t.expectEqual(0, parents[127 * 1024] & 15);
                }
            }
            const prefix = if (indirect) @min(failed, cap) else 0;
            if (indirect) {
                const args = ring.fb_indirect.slice(u32, 3);
                try t.expectEqualSlices(u32, &.{ @intCast(prefix), 1, 1 }, args);
            }
            var seen: [max_rows]bool = @splat(false);
            for (0..failed) |ticket| {
                const tile = meta[1 + 2 * ticket];
                try t.expect(tile < rows and !seen[tile]);
                seen[tile] = true;
                try t.expectEqual(ticket < prefix, std.math.isFinite(search.q_ptr[tile * tile_len]));
            }
            if (indirect) {
                try search.collect(null, actual[0..words], recon[0..input.len]);
            } else {
                try search.collect(null, expected[0..words], reference[0..input.len]);
            }
        }
        try t.expectEqualSlices(u16, expected[0..words], actual[0..words]);
        try t.expectEqualSlices(f32, reference[0..input.len], recon[0..input.len]);
        for (0..rows) |tile| {
            const packed_tile = actual[tile * rate.n ..][0..rate.n];
            for (0..tile) |other| try t.expect(!std.mem.eql(u16, packed_tile, actual[other * rate.n ..][0..rate.n]));
            var decoded: [tile_len]u16 = undefined;
            format.decodeTile(packed_tile, rate, dec, &decoded);
            for (decoded, recon[tile * tile_len ..][0..tile_len]) |bits, got| try t.expectEqual(format.f16BitsToF32(bits), got);
        }
    }
}

test "metal_search_cpu: ldlq SIMD tiles follow tensorCorePerm bit for bit" {
    const cols = 48;
    var src: [16 * cols]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @floatFromInt(i);
    var dst: [src.len]f32 = undefined;
    var perm: [tile_len]usize = undefined;
    format.tensorCorePerm(&perm);
    gatherFeedback(&dst, &src, cols);
    for (0..cols / 16) |tn| {
        for (perm, 0..) |p, k| try std.testing.expectEqual(src[(p >> 4) * cols + tn * 16 + (p & 15)], dst[tn * tile_len + k]);
    }
}

test "metal_search_cpu: ldlq slab leases are exclusive and reuse larger buffers" {
    const a = std.testing.allocator;
    var pool = SlabPool(f32, 2, 4096){ .allocator = a };
    defer pool.deinit();
    const first = try pool.take(a, 64);
    const second = try pool.take(a, 64);
    defer pool.put(a, second);
    try std.testing.expect(first.ptr != second.ptr);
    pool.put(a, first);
    const small = try pool.take(a, 32);
    defer pool.put(a, small);
    try std.testing.expectEqual(first.ptr, small.ptr);
    const other = try pool.take(a, 128);
    pool.put(a, other);
}

test "metal_search_cpu: ldlq rejects partial feedback tiles before leasing scratch" {
    const t = std.testing;
    for ([_][2]usize{ .{ 15, 16 }, .{ 16, 17 } }) |shape| {
        try expectError(error.GeometryUnsupported, Ldlq.init(t.allocator, &.{}, &.{}, shape[0], shape[1]));
    }
}

test "metal_search_cpu: ldlq slabs isolate allocators across shrink, growth and eviction" {
    const t = std.testing;
    var pool: SlabPool(f64, 1, 4096) = .{};
    defer pool.deinit();
    const c = std.heap.c_allocator;
    const first = try pool.take(c, 256);
    pool.put(c, first);
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    for ([_]std.mem.Allocator{ t.allocator, arena.allocator(), std.heap.page_allocator }) |a| {
        const other = try pool.take(a, 128);
        defer pool.put(a, other);
        try t.expect(other.ptr != first.ptr);
        try t.expectEqual(128, other.len);
    }
    const small = try pool.take(c, 81);
    try t.expectEqual(first.ptr, small.ptr);
    pool.put(c, small);
    const large = try pool.take(c, 400);
    pool.put(c, large);
    const oversize = try pool.take(c, 513);
    pool.put(c, oversize);
    const reused = try pool.take(c, 256);
    defer pool.put(c, reused);
    try t.expectEqual(large.ptr, reused.ptr);
    try t.expectEqual(400, reused.len);
}

test "metal_search_cpu: quantize large input diagonal falls back to heap scratch" {
    const a = std.testing.allocator;
    const rows = 8192 + 128;
    const cols = 128;
    // Only touch the diagonal of this virtual mapping.
    const h = try std.heap.page_allocator.alloc(f32, rows * rows);
    defer std.heap.page_allocator.free(h);
    for (0..rows) |i| h[i * rows + i] = 1;
    const w = try a.alloc(f32, rows * cols);
    defer a.free(w);
    @memset(w, 1);
    const signs: [rows]f32 = @splat(1);
    var reg: [1]quantize.Regularized = undefined;
    var failed: [1]?Error = .{null};
    var prep = Prep{
        .allocator = a,
        .in = rows,
        .out = cols,
        .mode = .auto,
        .precision = .f64,
        .jobs = &.{.{ .w = w, .h = h, .sign_in = &signs, .sign_out = signs[0..cols] }},
        .reg = &reg,
        .failed = &failed,
        .factor_owner = &.{0},
        .l = &.{},
        .diag_b = &.{},
        .damped = &.{},
        .means = &.{},
    };
    prep.runReg(0);
    if (failed[0]) |err| return err;
    defer reg[0].deinit(a);
    try std.testing.expectEqual(reg[0].suh[0], reg[0].suh[rows - 1]);
    try std.testing.expect(std.math.isFinite(reg[0].inner[(rows - 128) * cols]));
}

test "metal_search_cpu: prepareBatch single-job .f64 parallel rot_pool matches serial bit for bit" {
    const t = std.testing;
    const alloc = t.allocator;
    const in: usize = 512;
    const out: usize = 128;

    var rng = std.Random.DefaultPrng.init(0xF64B_A7C4);
    const rand = rng.random();
    const w = try alloc.alloc(f32, in * out);
    defer alloc.free(w);
    for (w) |*v| v.* = rand.floatNorm(f32) * 0.05;

    const h = try alloc.alloc(f32, in * in);
    defer alloc.free(h);
    for (0..in) |i| {
        h[i * in + i] = @as(f32, @floatFromInt(in)) * 0.25 + 1.0 + rand.float(f32);
        for (i + 1..in) |j| {
            const v = (rand.float(f32) - 0.5) * 0.05;
            h[i * in + j] = v;
            h[j * in + i] = v;
        }
    }

    const both = try quantize.signs(alloc, 19, "test.prepareBatch.f64.rot_pool", in + out);
    defer alloc.free(both);
    const job = [_]TensorJob{.{ .w = w, .h = h, .sign_in = both[0..in], .sign_out = both[in..] }};

    const pool = try Pool.init(alloc, 4);
    defer pool.deinit();

    var par = try prepareBatch(alloc, pool, &job, in, out, .auto, .f64);
    defer par.deinit();
    var ser = try prepareBatch(alloc, null, &job, in, out, .auto, .f64);
    defer ser.deinit();

    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ser.reg[0].inner), std.mem.sliceAsBytes(par.reg[0].inner));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ser.reg[0].suh), std.mem.sliceAsBytes(par.reg[0].suh));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ser.reg[0].svh), std.mem.sliceAsBytes(par.reg[0].svh));
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ser.l[0]), std.mem.sliceAsBytes(par.l[0]));
}

test "shard: quantizeNamed written and loaded matches its reconstruction and stays near the weight" {
    const shard = @import("../core/shard.zig");
    const t = std.testing;
    const io = t.io;
    const in: usize = 128;
    const out: usize = 128;
    var prng = std.Random.DefaultPrng.init(29);
    const r = prng.random();
    const weight = try t.allocator.alloc(f32, in * out);
    defer t.allocator.free(weight);
    const hessian = try t.allocator.alloc(f32, in * in);
    defer t.allocator.free(hessian);
    for (weight) |*v| v.* = r.floatNorm(f32) * 0.05;
    for (0..in) |i| for (0..in) |j| {
        var s: f32 = if (i == j) 0.05 else 0;
        for (0..16) |m| s += weight[i * out + m] * weight[j * out + m];
        hessian[i * in + j] = s;
    };
    const dec = format.Decode{ .codebook = .spec1, .window = .w12, .table = @import("sushi_trellis").codebook_tables.indexOf("spec1-w15") };
    const rate = format.Rate{ .n = 32 };
    try metal_ctx.requireGpu();
    var q = try quantizeNamed(t.allocator, weight, hessian, in, out, 3, "language_model.model.layers.0.mlp.switch_mlp.gate_proj.e0", rate, dec, .never, null);
    defer q.deinit(t.allocator);
    const memory = try t.allocator.alloc(u16, in * out);
    defer t.allocator.free(memory);
    try format.reconstructPublic(t.allocator, q.packed_out, q.suh, q.svh, in, out, rate, dec, memory);
    const bank = shard.Bank{ .experts = 1, .in_features = in, .out_features = out, .trellis = q.packed_out, .suh = q.suh, .svh = q.svh };
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var quant_buf: [160]u8 = undefined;
    _ = try shard.writeLayer(t.allocator, io, tmp.dir, "language_model.model", 0, .{ .gate = bank, .up = bank, .down = bank, .rate = rate, .dec = dec }, &quant_buf);
    const raw = try tmp.dir.readFileAlloc(io, "layer-0.safetensors", t.allocator, .limited(1 << 22));
    defer t.allocator.free(raw);
    const aligned = try t.allocator.alignedAlloc(u8, .of(u16), raw.len);
    defer t.allocator.free(aligned);
    @memcpy(aligned, raw);
    var file = try st.parse(t.allocator, aligned);
    defer file.deinit(t.allocator);
    const loaded = try t.allocator.alloc(u16, in * out);
    defer t.allocator.free(loaded);
    try format.reconstructPublic(t.allocator, st.slice(u16, file.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.trellis").?), st.slice(u16, file.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.suh").?), st.slice(u16, file.tensors.get("language_model.model.layers.0.mlp.switch_mlp.gate_proj.svh").?), in, out, rate, dec, loaded);
    try t.expectEqualSlices(u16, memory, loaded);
    var num: f64 = 0;
    var den: f64 = 0;
    for (weight, loaded) |src_w, bits| {
        const d = @as(f64, format.f16BitsToF32(bits)) - src_w;
        num += d * d;
        den += @as(f64, src_w) * src_w;
    }
    const rel = @sqrt(num / den);
    // K2 on these weights: the tile fixtures at n=32 spend about 20 squared error over 256
    // unit-scale weights (RMS ~0.28). LDLQ does not multiply that by more than about 2, so
    // a public relative RMS of 0.75 is the failure line, not a tuned fit.
    if (!(rel < 0.75)) return error.QuantizedErrorTooLarge;
}

test "metal_search_cpu: P1P2 unique scale tiles across tiny and rectangular grids" {
    const a = std.testing.allocator;
    var inner: [128 * 256]f32 = @splat(0);
    for ([_][2]usize{ .{ 16, 16 }, .{ 16, 32 }, .{ 32, 32 }, .{ 64, 16 }, .{ 128, 256 } }) |shape| {
        const rows, const cols = shape;
        const data = inner[0 .. rows * cols];
        const coords = try quantize.sampleScaleTileCoords(a, data, rows, cols, true);
        defer a.free(coords);
        var seen: [128]bool = @splat(false);
        for (coords) |c| {
            try std.testing.expect(c.tk < rows / 16 and c.tn < cols / 16);
            const i = c.tk * (cols / 16) + c.tn;
            try std.testing.expect(!seen[i]);
            seen[i] = true;
        }
        data[0] = 100;
        const spike = try quantize.sampleScaleTileCoords(a, data, rows, cols, true);
        defer a.free(spike);
        try std.testing.expectEqual(coords.len, spike.len);
        data[0] = 0;
    }
}

test "metal_search_cpu: P1P2 legacy factor retains refit blocks" {
    const old = quantize.g_scale_v2_override;
    const refit = quantize.svh_refit_override;
    defer quantize.g_scale_v2_override = old;
    defer quantize.svh_refit_override = refit;
    quantize.g_scale_v2_override = false;
    quantize.svh_refit_override = true;
    const n = 128;
    const ones: [n]f32 = @splat(1);
    const w: [n * n]f32 = @splat(1);
    var h: [n * n]f32 = @splat(0);
    for (0..n) |i| h[i * n + i] = 1;
    const job = TensorJob{ .w = &w, .h = &h, .sign_in = &ones, .sign_out = &ones };
    var prep = try prepareBatch(std.testing.allocator, null, &.{job}, n, n, .never, .f64);
    defer prep.deinit();
    try std.testing.expectEqual(n * 16, prep.diag_b[0].len);
    try std.testing.expect(std.math.isFinite(quantize.blockDiagCondSqrt(prep.diag_b[0], n)));
}

test "metal_search_cpu: P1P2 verify fitted vertices per tensor against discrete scores" {
    var out = [_]f32{ 0.9, 0.7, 1.1 };
    acceptScaleVertices(&out, &.{ 1, 2, 3 }, &.{ 0.91, 0.71, 1.11 }, &.{ 1.1, 1.9, std.math.nan(f64) });
    try std.testing.expectEqualSlices(f32, &.{ 0.9, 0.71, 1.1 }, &out);
}

test "metal_search_cpu: P1P2 maxProbeTiles covers non-power-of-two tile groups without reallocation" {
    const cap_group = device_threads / 32;
    for ([_]usize{ 1, 16, 32, 33, 160, 224, 1120 }) |raw| {
        const reserved = maxProbeTiles(raw, cap_group);
        for (1..cap_group + 1) |group| {
            const total_rows = ((raw + group - 1) / group) * group;
            try std.testing.expect(total_rows <= reserved);
        }
    }
}

test "metal_search_cpu: P2 acceptScaleVertices replaces NaN discrete best with finite verified vertex" {
    var out = [_]f32{0.75};
    acceptScaleVertices(&out, &.{std.math.nan(f64)}, &.{0.90}, &.{0.12});
    try std.testing.expectEqual(@as(f32, 0.90), out[0]);
}

test "metal_search_cpu: P2 scale selection ignores NaN at index 0 in stage 1 and stage 2" {
    const count: usize = 2;
    var coarse: [quantize.g_scale_coarse_count * count]f64 = @splat(1.0);
    coarse[0] = std.math.nan(f64);
    coarse[3 * count + 0] = 0.2;
    coarse[1] = 0.9;
    coarse[5 * count + 1] = 0.1;
    try std.testing.expectEqual(@as(usize, 3), selectCoarseScaleIndex(&coarse, count, 0));
    try std.testing.expectEqual(@as(usize, 5), selectCoarseScaleIndex(&coarse, count, 1));

    const fine = [quantize.g_scale_fine_count]f64{ std.math.nan(f64), 0.7, 0.15, 0.4, 0.8 };
    try std.testing.expectEqual(@as(usize, 2), quantize.argminFinite(&fine));
}

test "metal_search: PAIR1 v2 Metal search matches CPU words and reconstruction across both windows" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const tables = @import("sushi_trellis").codebook_tables;
    const dec = format.Decode{ .codebook = .pair1, .window = .w16_18, .table = tables.indexOf("pair1-v2") };
    const previous = pair_search.i8_aware;
    defer pair_search.i8_aware = previous;
    var prng = std.Random.DefaultPrng.init(0xa261);
    var tile: [tile_len]f32 = undefined;
    for (&tile) |*x| x.* = prng.random().floatNorm(f32);
    for ([_]u32{ 16, 22, 24, 48, 74, 80 }) |n| {
        pair_search.i8_aware = if (n == 22 or n == 74) .off else .blend;
        const rate = format.Rate{ .n = n };
        var got: [80]u16 = undefined;
        var want: [80]u16 = undefined;
        var recon: [tile_len]f32 = undefined;
        var reference: [tile_len]f32 = undefined;
        try encodeTiles(t.allocator, rate, dec, &tile, got[0..n], &recon, encode.default_pin_pass);
        var cpu = try encode.Encoder.initPinned(t.allocator, rate, dec, encode.default_pin_pass);
        defer cpu.deinit();
        _ = try cpu.encodeTile(&tile, want[0..n], &reference);
        try t.expectEqualSlices(u16, want[0..n], got[0..n]);
        try t.expectEqualSlices(f32, &reference, &recon);
    }
}

test "metal_search: PAIR1 v2 Metal outliers preserve the normal coordinates and match CPU" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const dec = format.Decode{ .codebook = .pair1, .window = .w16_18, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-v2") };
    const previous = pair_search.i8_aware;
    defer pair_search.i8_aware = previous;
    var prng = std.Random.DefaultPrng.init(0x4d19b5);
    var tile: [tile_len]f32 = undefined;
    for (&tile) |*x| x.* = prng.random().floatNorm(f32);
    tile[0] = 270;
    for ([_]u32{ 24, 74 }) |n| {
        const rate = format.Rate{ .n = n };
        pair_search.i8_aware = if (n == 24) .blend else .off;
        if (n == 74) {
            tile[1] = std.math.nan(f32);
            tile[100] = -std.math.inf(f32);
        }
        var got: [80]u16 = undefined;
        var want: [80]u16 = undefined;
        var recon: [tile_len]f32 = undefined;
        try encodeTiles(t.allocator, rate, dec, &tile, got[0..n], &recon, encode.default_pin_pass);
        var sse: f32 = 0;
        for (tile[1..], recon[1..]) |x, y| {
            if (!std.math.isFinite(x)) continue;
            sse += (x - y) * (x - y);
        }
        try t.expect(sse < 100);
        var cpu = try encode.Encoder.initPinned(t.allocator, rate, dec, encode.default_pin_pass);
        defer cpu.deinit();
        _ = try cpu.encodeTile(&tile, want[0..n], null);
        try t.expectEqualSlices(u16, want[0..n], got[0..n]);
    }
}

test "metal_search: pair1-w18-v3 uses a bounded row and matches CPU across a table switch" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const tables = @import("sushi_trellis").codebook_tables;
    const v3: format.Decode = .{ .codebook = .pair1, .window = .w18, .table = tables.indexOf("pair1-w18-v3") };
    const old = pair_search.i8_aware;
    defer pair_search.i8_aware = old;
    pair_search.i8_aware = .blend;
    pair_wava_override = 0;
    defer pair_wava_override = null;
    var prng = std.Random.DefaultPrng.init(0x443800);
    var tile: [tile_len]f32 = undefined;
    for (&tile) |*x| x.* = prng.random().floatNorm(f32);
    for ([_]u32{ 32, 38, 40, 44, 44, 80 }, 0..) |n, i| {
        var dec = v3;
        if (i == 3) dec.table = tables.indexOf("pair1-w16-v1");
        const rate = format.Rate{ .n = n };
        const shape = pair_kernel.shapeOf(n, .{ .window = .w18, .threads = 512, .tiles = 1, .table_rows = 0 });
        try t.expectEqual(@as(u32, if (n < 40) 1 else 2), shape.cost_rows);
        try t.expect(shape.sm * shape.cost_rows * @sizeOf(f16) <= 32768);
        var got: [80]u16 = undefined;
        var want: [80]u16 = undefined;
        var recon: [tile_len]f32 = undefined;
        var reference: [tile_len]f32 = undefined;
        try encodeTiles(t.allocator, rate, dec, &tile, got[0..n], &recon, encode.default_pin_pass);
        var cpu = try encode.Encoder.initPinned(t.allocator, rate, dec, encode.default_pin_pass);
        defer cpu.deinit();
        _ = try cpu.encodeTile(&tile, want[0..n], &reference);
        try t.expectEqualSlices(u16, want[0..n], got[0..n]);
        try t.expectEqualSlices(f32, &reference, &recon);
    }
}

test "metal_search: W18 table search respects the thread cap and small batches" {
    const t = std.testing;
    const dec = format.Decode{ .codebook = .pair1, .window = .w18, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w18-v3") };
    for (0..25) |k| {
        const n: u32 = @intCast(32 + k * 2);
        const plan = pair_kernel.denseWidePlan(n);
        const count = min_wide_groups * plan.tiles;
        try t.expect(pair_kernel.isValidDensePlan(n, plan, dec));
        try t.expectEqual(plan, widePairPlan(n, true, count, plan.threads));
        try t.expectEqual(1, widePairPlan(n, true, count - 1, plan.threads).tiles);
        try t.expectEqual(1, widePairPlan(n, true, count, 32 * plan.tiles - 1).tiles);
        try t.expectEqual(1, widePairPlan(n, false, count, plan.threads).tiles);
    }
}

test "metal_search: W18 table search accounts for each cached table once" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const ctx = try metal_ctx.default();
    const rate = format.Rate{ .n = 34 };
    const dec = format.Decode{ .codebook = .pair1, .window = .w18, .table = @import("sushi_trellis").codebook_tables.indexOf("pair1-w18-v3") };
    const old = pair_search.i8_aware;
    defer pair_search.i8_aware = old;
    pair_search.i8_aware = .pure;
    const before = ctx.pool.snapshot().live_bytes;
    const first = try cachedPairTable(t.allocator, ctx, rate, dec);
    const again = try cachedPairTable(t.allocator, ctx, rate, dec);
    try t.expectEqual(first.bytes().ptr, again.bytes().ptr);
    try t.expectEqual(before + (1 << 20), ctx.pool.snapshot().live_bytes);
}

test "metal_search: W18 table search matches pinned CPU across groups, modes and table changes" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const tables = @import("sushi_trellis").codebook_tables;
    const v3 = tables.indexOf("pair1-w18-v3");
    const v2 = tables.indexOf("pair1-v2");
    const old = pair_search.i8_aware;
    defer pair_search.i8_aware = old;
    var prng = std.Random.DefaultPrng.init(0x4477ab);
    const max_count = min_wide_groups * 8 + 1;
    const tiles = try t.allocator.alloc(f32, max_count * tile_len);
    defer t.allocator.free(tiles);
    for (tiles) |*x| x.* = prng.random().floatNorm(f32);
    const recon = try t.allocator.alloc(f32, tiles.len);
    defer t.allocator.free(recon);
    const packed_words = try t.allocator.alloc(u16, max_count * 80);
    defer t.allocator.free(packed_words);
    const Case = struct { n: u32, table: u8, mode: pair_search.Pair1I8Aware };
    for ([_]Case{
        .{ .n = 48, .table = v2, .mode = .blend },
        .{ .n = 48, .table = v3, .mode = .blend },
        .{ .n = 48, .table = v3, .mode = .pure },
        .{ .n = 48, .table = v3, .mode = .off },
        .{ .n = 38, .table = v3, .mode = .blend },
        .{ .n = 42, .table = v3, .mode = .blend },
        .{ .n = 58, .table = v3, .mode = .blend },
        .{ .n = 78, .table = v2, .mode = .blend },
    }) |case| {
        const rate = format.Rate{ .n = case.n };
        const dec = format.Decode{ .codebook = .pair1, .window = .w18, .table = case.table };
        pair_search.i8_aware = case.mode;
        const group = pairTileGroup(rate, dec);
        const count = min_wide_groups * group + 1;
        const pin = 32;
        try encodeTiles(t.allocator, rate, dec, tiles[0 .. count * tile_len], packed_words[0 .. count * case.n], recon[0 .. count * tile_len], pin);
        var cpu = try encode.Encoder.initPinned(t.allocator, rate, dec, pin);
        defer cpu.deinit();
        // Sample the last full lane and the only live lane of the padded group.
        for ([_]usize{ count - 2, count - 1 }) |j| {
            var want: [80]u16 = undefined;
            var reference: [tile_len]f32 = undefined;
            const base = j * tile_len;
            _ = try cpu.encodeTile(tiles[base..][0..tile_len], want[0..case.n], &reference);
            try t.expectEqualSlices(u16, want[0..case.n], packed_words[j * case.n ..][0..case.n]);
            try t.expectEqualSlices(f32, &reference, recon[base..][0..tile_len]);
        }
    }
}

test "metal_search_cpu: W18 shortcuts require an explicit setting on the new tables" {
    const t = std.testing;
    for ([_]?[]const u8{ null, "", "0", "false", "2", "7", "65", "invalid" }) |value| {
        try t.expectEqual(0, pairWavaSetting(32, .w18, false, value));
    }
    try t.expectEqual(32, pairWavaSetting(32, .w18, false, "1"));
    try t.expectEqual(8, pairWavaSetting(48, .w16_18, false, "8"));
    try t.expectEqual(64, pairWavaSetting(80, .w18, false, "64"));
    try t.expectEqual(32, pairWavaSetting(44, .w18, true, null));
    try t.expectEqual(32, pairWavaSetting(48, .w16, true, null));
}

test "metal_search: W18 shortcuts close the trellis and reconstruct the packed weights" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const tables = @import("sushi_trellis").codebook_tables;
    const prior_mode = pair_search.i8_aware;
    const prior_beam = pair_beam_override;
    const prior_wava = pair_wava_override;
    const prior_fp16 = pair_fp16_override;
    defer {
        pair_search.i8_aware = prior_mode;
        pair_beam_override = prior_beam;
        pair_wava_override = prior_wava;
        pair_fp16_override = prior_fp16;
    }
    pair_fp16_override = true;
    const ctx = try metal_ctx.default();
    const count = min_wide_groups * 8 + 1;
    const tiles = try t.allocator.alloc(f32, count * tile_len);
    defer t.allocator.free(tiles);
    const recon = try t.allocator.alloc(f32, tiles.len);
    defer t.allocator.free(recon);
    const codes = try t.allocator.alloc(u16, count * 80);
    defer t.allocator.free(codes);
    var prng = std.Random.DefaultPrng.init(0x18beaf);
    for (tiles) |*x| x.* = prng.random().floatNorm(f32);
    @memset(tiles[0..tile_len], 0);
    tiles[tile_len] = std.math.nan(f32);
    tiles[tile_len + 1] = -std.math.inf(f32);
    tiles[tile_len + 2] = 270;
    const Case = struct { n: u32, beam: u32, mode: pair_search.Pair1I8Aware, v2: bool = false };
    for ([_]Case{
        .{ .n = 32, .beam = 16, .mode = .blend },
        .{ .n = 42, .beam = 32, .mode = .pure },
        .{ .n = 48, .beam = 64, .mode = .blend, .v2 = true },
        .{ .n = 48, .beam = 64, .mode = .blend },
        .{ .n = 58, .beam = 32, .mode = .off },
        .{ .n = 74, .beam = 16, .mode = .blend, .v2 = true },
        .{ .n = 80, .beam = 128, .mode = .pure },
    }) |case| {
        const rate = format.Rate{ .n = case.n };
        const dec = format.Decode{ .codebook = .pair1, .window = if (case.v2) .w16_18 else .w18, .table = if (case.v2) tables.indexOf("pair1-v2") else tables.indexOf("pair1-w18-v3") };
        pair_search.i8_aware = case.mode;
        const objective = pair_search.Objective.initDecode(rate, dec, case.mode);
        for ([_]u32{ 0, case.beam }) |beam| {
            pair_wava_override = 24;
            pair_beam_override = beam;
            const nt = if (beam == 0) min_wide_groups * pair_kernel.denseWidePlan(case.n).tiles + 1 else @as(u32, 9);
            var search = try Search.submit(t.allocator, null, rate, dec, tiles[0 .. nt * tile_len], true, encode.default_pin_pass);
            defer search.deinit();
            try t.expectEqual(beam == 0, search.fail_meta_ptr != null);
            if (beam != 0) try t.expect(pair_kernel.warpBeamEligibleFor(case.n, beam, dec));
            try search.collect(null, codes[0 .. nt * case.n], recon[0 .. nt * tile_len]);
            for (0..nt) |j| {
                var decoded: [tile_len]u16 = undefined;
                format.decodeTile(codes[j * case.n ..][0..case.n], rate, dec, &decoded);
                for (0..tile_len / 2) |k| {
                    const bits = objective.weights(decoded[2 * k ..][0..2].*);
                    for (bits, 0..) |x, i| try t.expectEqual(format.f16BitsToF32(x), recon[j * tile_len + 2 * k + i]);
                }
            }

            if (beam != 0) continue;
            // A small batch uses the hash path when sphere is off. Verify dense WAVA
            // parity between hash and grouped paths, and verify W18 sphere quality & closure.
            const short = 17;
            const subset = tiles[0 .. short * tile_len];
            var words: [short * 80]u16 = undefined;
            const prev_sphere = pair_sphere_override;
            defer pair_sphere_override = prev_sphere;
            pair_sphere_override = false;
            var dense_ref_codes: [short * 80]u16 = undefined;
            {
                var ref_s = try Search.submit(t.allocator, null, rate, dec, subset, true, encode.default_pin_pass);
                defer ref_s.deinit();
                try ref_s.collect(null, dense_ref_codes[0 .. short * case.n], null);
            }
            {
                var other = try Search.submitPairWava(t.allocator, ctx, null, rate, dec.effectiveForRate(rate), subset, false, pair_kernel.denseWidePlan(case.n), 24, null, encode.default_pin_pass, 1, .{ .indirect = false, .launch = 8 });
                defer other.deinit();
                try other.collect(null, words[0 .. short * case.n], null);
                try t.expectEqualSlices(u16, dense_ref_codes[0 .. short * case.n], words[0 .. short * case.n]);
            }
            pair_sphere_override = prev_sphere;
            // Check the quality of the low and high ends against two-pass search.
            if (case.n == 32 or case.n == 48 or case.n == 80) {
                const ref = try t.allocator.alloc(f32, nt * tile_len);
                defer t.allocator.free(ref);
                pair_wava_override = 0;
                try encodeTiles(t.allocator, rate, dec, tiles[0 .. nt * tile_len], codes[0 .. nt * case.n], ref, encode.default_pin_pass);
                var reference: f64 = 0;
                var wava: f64 = 0;
                for (2 * tile_len..ref.len) |i| {
                    const x: f64 = tiles[i];
                    reference += (x - ref[i]) * (x - ref[i]);
                    wava += (x - recon[i]) * (x - recon[i]);
                }
                try t.expect(wava < 1.005 * reference);
            }
        }
    }
}

test "metal_search: W18 circular 2D-grid sphere covers n=48..80, fast scale, and quality" {
    try metal_ctx.requireGpu();
    const t = std.testing;
    const tables = @import("sushi_trellis").codebook_tables;
    const prior_mode = pair_search.i8_aware;
    const prior_beam = pair_beam_override;
    const prior_wava = pair_wava_override;
    const prior_sphere = pair_sphere_override;
    const prior_scale = pair_scale_fast_override;
    defer {
        pair_search.i8_aware = prior_mode;
        pair_beam_override = prior_beam;
        pair_wava_override = prior_wava;
        pair_sphere_override = prior_sphere;
        pair_scale_fast_override = prior_scale;
    }
    pair_beam_override = 0;
    pair_wava_override = 24;
    pair_sphere_override = true;
    pair_scale_fast_override = true;
    pair_search.i8_aware = .off;

    const nt: usize = 64;
    const tiles = try t.allocator.alloc(f32, nt * tile_len);
    defer t.allocator.free(tiles);
    const recon = try t.allocator.alloc(f32, tiles.len);
    defer t.allocator.free(recon);
    const dense_recon = try t.allocator.alloc(f32, tiles.len);
    defer t.allocator.free(dense_recon);
    const codes = try t.allocator.alloc(u16, nt * 80);
    defer t.allocator.free(codes);
    var prng = std.Random.DefaultPrng.init(0x518518);
    for (tiles) |*x| x.* = prng.random().floatNorm(f32);
    @memset(tiles[0..tile_len], 0);
    tiles[tile_len] = std.math.nan(f32);
    tiles[tile_len + 1] = std.math.inf(f32);
    tiles[tile_len + 2] = -300.0;

    const v3_dec = format.Decode{ .codebook = .pair1, .window = .w18, .table = tables.indexOf("pair1-w18-v3") };
    var n: u32 = pair_kernel.w18_sphere_min_n;
    while (n <= pair_kernel.w18_sphere_max_n) : (n += 2) {
        const rate = format.Rate{ .n = n };
        pair_sphere_override = true;
        try encodeTiles(t.allocator, rate, v3_dec, tiles, codes[0 .. nt * n], recon, encode.default_pin_pass);
        const obj = pair_search.Objective.initDecode(rate, v3_dec, .off);
        for (0..nt) |j| {
            var decoded: [tile_len]u16 = undefined;
            format.decodeTile(codes[j * n ..][0..n], rate, v3_dec, &decoded);
            for (0..tile_len / 2) |k| {
                const bits = obj.weights(decoded[2 * k ..][0..2].*);
                for (bits, 0..) |x, i| try t.expectEqual(format.f16BitsToF32(x), recon[j * tile_len + 2 * k + i]);
            }
        }
        // Quality parity vs renormalized dense WAVA-24 on normal tiles (2..nt) at key rates.
        if (n == 48 or n == 56 or n == 64 or n == 72 or n == 80) {
            pair_sphere_override = false;
            try encodeTiles(t.allocator, rate, v3_dec, tiles, codes[0 .. nt * n], dense_recon, encode.default_pin_pass);
            var sp_mse: f64 = 0;
            var dn_mse: f64 = 0;
            for (2 * tile_len..tiles.len) |i| {
                const x: f64 = tiles[i];
                sp_mse += (x - recon[i]) * (x - recon[i]);
                dn_mse += (x - dense_recon[i]) * (x - dense_recon[i]);
            }
            try t.expect(sp_mse <= 1.003 * dn_mse);
        }
    }

    // Verify 3-way W18 table cache isolation (pair1-w16-v1 vs pair1-v2 vs pair1-w18-v3)
    // under the SAME i8_aware mode across .off, .blend, .pure and nt = 1 at n = 48, 64.
    const v1_w18_dec = format.Decode{ .codebook = .pair1, .window = .w18, .table = tables.indexOf("pair1-w16-v1") };
    const v2_auto_dec = format.Decode{ .codebook = .pair1, .window = .w16_18, .table = tables.indexOf("pair1-v2") };
    for ([_]pair_search.Pair1I8Aware{ .off, .blend, .pure }) |mode| {
        pair_search.i8_aware = mode;
        for ([_]u32{ 48, 64 }) |nr| {
            const rate = format.Rate{ .n = nr };
            for ([_]format.Decode{ v1_w18_dec, v2_auto_dec, v3_dec }) |dec_case| {
                const eff = dec_case.effectiveForRate(rate);
                const obj = pair_search.Objective.initDecode(rate, eff, mode);
                for ([_]usize{ 1, 8 }) |cnt| {
                    pair_sphere_override = true;
                    try encodeTiles(t.allocator, rate, dec_case, tiles[0 .. cnt * tile_len], codes[0 .. cnt * nr], recon[0 .. cnt * tile_len], encode.default_pin_pass);
                    for (0..cnt) |j| {
                        var decoded: [tile_len]u16 = undefined;
                        format.decodeTile(codes[j * nr ..][0..nr], rate, eff, &decoded);
                        for (0..tile_len / 2) |k| {
                            const bits = obj.weights(decoded[2 * k ..][0..2].*);
                            for (bits, 0..) |x, i| try t.expectEqual(format.f16BitsToF32(x), recon[j * tile_len + 2 * k + i]);
                        }
                    }
                }
            }
        }
    }
    pair_search.i8_aware = .off;

    // Verify W18 sphere fast scale matches slow scale within 2% (including extreme outlier/NaN/Inf tiles).
    const inner = try t.allocator.alloc(f32, 128 * 128);
    defer t.allocator.free(inner);
    for (inner) |*x| x.* = prng.random().floatNorm(f32);
    const inners = [_][]const f32{inner};
    var g_fast = [_]f32{0};
    var g_slow = [_]f32{0};
    pair_sphere_override = true;
    pair_scale_fast_override = true;
    try globalScaleBatch(t.allocator, null, .{ .n = 64 }, v3_dec, encode.default_pin_pass, &inners, 128, 128, &g_fast);
    pair_scale_fast_override = false;
    try globalScaleBatch(t.allocator, null, .{ .n = 64 }, v3_dec, encode.default_pin_pass, &inners, 128, 128, &g_slow);
    try t.expect(g_fast[0] > 0 and g_slow[0] > 0);
    try t.expect(@abs(g_fast[0] - g_slow[0]) / g_slow[0] < 0.02);

    // Outlier resilience on w18SphereScaleSource (NaN, ±Inf, ±1000 must stay finite & positive).
    inner[0] = 1000.0;
    inner[1] = -1000.0;
    inner[2] = std.math.nan(f32);
    inner[3] = std.math.inf(f32);
    inner[4] = -std.math.inf(f32);
    pair_sphere_override = true;
    pair_scale_fast_override = true;
    try globalScaleBatch(t.allocator, null, .{ .n = 64 }, v3_dec, encode.default_pin_pass, &inners, 128, 128, &g_fast);
    try t.expect(std.math.isFinite(g_fast[0]) and g_fast[0] > 0.1 and g_fast[0] < 3.0);
}
