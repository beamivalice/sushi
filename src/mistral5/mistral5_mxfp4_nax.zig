//! Block-32 MXFP4 routed prefill. The only activation stored between the
//! projections is sorted INT8 plus one FP32 scale per block.
const std = @import("std");

const api = @import("../tensor/api.zig");
const mlp = @import("mistral5_mlp.zig");
const Arr = api.Arr;
const input = mlp.input;
const output = mlp.output;

pub const min_nax_rows = 16;
pub fn isAvailable(rows: usize) bool {
    return rows >= min_nax_rows and @import("sushi_device").current().has(.matrix_g17);
}

pub const quant_source =
    \\uint i=thread_position_in_grid.x;
    \\float v=float(x[i]);
    \\float sx=precise::divide(simd_max(abs(v)),127.0f);
    \\q[i]=sx==0 ? 0 : int8_t(rint(clamp(precise::divide(v,sx),-127.0f,127.0f)));
    \\if(thread_index_in_simdgroup==0) scales[i/32]=sx;
;

// One histogram per batch. A flattened slot encodes both token and rank.
// Only bucket placement uses atomics. Both projections reuse the same permutation.
pub const sort_source =
    \\threadgroup atomic_uint cursor[512];
    \\threadgroup uint2 totals[17];
    \\uint e=thread_index_in_threadgroup, lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    \\uint count=uint(ids_shape[0])*uint(ids_shape[1]);
    \\uint capacity=min(count,(count+63)/64+uint(EXPERTS)-1);
    \\atomic_store_explicit(cursor+e,0u,memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=e;i<count;i+=512)
    \\    atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\uint n=atomic_load_explicit(cursor+e,memory_order_relaxed);
    \\uint2 size=uint2(n,(n+63)/64);
    \\uint2 base=simd_prefix_exclusive_sum(size);
    \\if(lane==31) totals[sg]=base+size;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=0;i<sg;i++) base+=totals[i];
    \\atomic_store_explicit(cursor+e,base.x,memory_order_relaxed);
    \\for(uint j=0;j<size.y;j++){
    \\    uint i=3*(base.y+j);
    \\    windows[i]=e;
    \\    windows[i+1]=base.x+64*j;
    \\    windows[i+2]=min(64u,n-64*j);
    \\}
    \\if(e==511) totals[16]=base+size;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(e+totals[16].y<capacity) windows[3*(e+totals[16].y)+2]=0;
    \\for(uint i=e;i<count;i+=512){
    \\    uint pos=atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
    \\    slots[pos]=i;
    \\}
;

pub const gemm_header =
    \\using namespace mpp::tensor_ops;
    \\constant int8_t MXFP4_I8_LUT[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
    \\inline uint unpack4(ushort v){
    \\    return as_type<uint>(char4(MXFP4_I8_LUT[v&15],MXFP4_I8_LUT[(v>>4)&15],
    \\                               MXFP4_I8_LUT[(v>>8)&15],MXFP4_I8_LUT[v>>12]));
    \\}
    \\inline float4 weight_scale(uchar4 e){
    \\    return as_type<float4>(select(uint4(e)<<23,uint4(0x00400000u),uint4(e)==0));
    \\}
    \\inline float4 relu2(float4 v,float limit){
    \\    float4 c=limit*precise::tanh(float4(bfloat4(v))/limit);
    \\    float4 r=max(float4(bfloat4(c)),0.0f);
    \\    return float4(bfloat4(r*r));
    \\}
;

// A 64x64 group has eight 16x32 MPP tiles. Each K=32 dot is bounded by
// 32*127*12 = 48768, exact in i32 and f32. Adjacent blocks have independent
// activation scales, so combining their integer sums would lose precision.
pub const gemm_source =
    \\uint win=threadgroup_position_in_grid.y*3, live=windows[win+2];
    \\if(!live) return;
    \\uint start=windows[win+1], N=w_shape[1], K=x_shape[1], blocks=K/32;
    \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    \\uint ox=((lane&1)+((lane>>2)&2))*4, oy=((lane>>1)&3)+((lane>>2)&4);
    \\uint tile=threadgroup_position_in_grid.x*64, col=(sg&1)*32+ox;
    \\uint m=(sg>>1)*16, row=m+oy;
    \\uint r0=start+min(row,live-1), r1=start+min(row+8,live-1);
    \\uint a0=FUSE_ACT?slots[r0]/uint(TOPK):r0, a1=FUSE_ACT?slots[r1]/uint(TOPK):r1;
    \\size_t bank=size_t(windows[win])*N+tile;
    \\threadgroup uint bT_tg[2][8][2][32];
    \\alignas(4) threadgroup uchar exps[2][64];
    \\constexpr auto desc=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
    \\matmul2d<desc,execution_simdgroup> op;
    \\float4 acc[4]={};
    \\for(uint k=0;k<blocks;k++){
    \\    uint buf=k&1;
    \\    size_t wr=bank+(sg&3)*16+oy;
    \\    size_t p=wr*(K/2)+k*16+(sg>>2)*8+ox/2;
    \\    bT_tg[buf][sg][0][lane]=unpack4(*(const device ushort*)(w+p));
    \\    bT_tg[buf][sg][1][lane]=unpack4(*(const device ushort*)(w+p+8*(K/2)));
    \\    if(sg<2) exps[buf][sg*32+lane]=ws[(bank+sg*32+lane)*blocks+k];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(m<live){
    \\        auto left=op.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    \\        auto right=op.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    \\        auto c=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,metal::remove_addrspace_t<decltype(right)>,int32_t>();
    \\        thread uint *ap=(thread uint*)&left, *bp=(thread uint*)&right;
    \\        const device int8_t *x0=x+size_t(a0)*K+k*32+ox;
    \\        const device int8_t *x1=x+size_t(a1)*K+k*32+ox;
    \\        ap[0]=*(const device uint*)x0; ap[1]=*(const device uint*)x1;
    \\        ap[2]=*(const device uint*)(x0+16); ap[3]=*(const device uint*)(x1+16);
    \\        #pragma clang loop unroll(full)
    \\        for(uint j=0;j<8;j++) bp[j]=bT_tg[buf][(j&4)+(sg&1)*2+((j>>1)&1)][j&1][lane];
    \\        op.run(left,right,c);
    \\        float s0=0.5f*xs[size_t(a0)*blocks+k], s1=0.5f*xs[size_t(a1)*blocks+k];
    \\        #pragma clang loop unroll(full)
    \\        for(uint j=0;j<2;j++){
    \\            float4 sw=weight_scale(*(threadgroup uchar4*)(exps[buf]+col+16*j));
    \\            #pragma clang loop unroll(full)
    \\            for(uint i=0;i<4;i++){
    \\                acc[2*j][i]=fma(float(c[8*j+i]),s0*sw[i],acc[2*j][i]);
    \\                acc[2*j+1][i]=fma(float(c[8*j+4+i]),s1*sw[i],acc[2*j+1][i]);
    \\            }
    \\        }
    \\    }
    \\}
    \\if(m>=live) return;
    \\#pragma clang loop unroll(full)
    \\for(uint j=0;j<2;j++){
    \\    uint r=row+j*8;
    \\    float4 lo=acc[j], hi=acc[j+2];
    \\    if(FUSE_ACT){
    \\        lo=relu2(lo,as_type<float>(CLAMP));
    \\        hi=relu2(hi,as_type<float>(CLAMP));
    \\        float4 v=max(lo,hi);
    \\        float peak=max(max(v.x,v.y),max(v.z,v.w));
    \\        peak=max(peak,simd_shuffle_xor(peak,1));
    \\        peak=max(peak,simd_shuffle_xor(peak,8));
    \\        float sx=precise::divide(peak,127.0f);
    \\        if(r<live){
    \\            size_t off=size_t(start+r)*N+tile+col;
    \\            if(ox==0) qs[off/32]=sx;
    \\            *(device char4*)(q+off)=sx==0?char4(0):char4(rint(min(precise::divide(lo,float4(sx)),127.0f)));
    \\            *(device char4*)(q+off+16)=sx==0?char4(0):char4(rint(min(precise::divide(hi,float4(sx)),127.0f)));
    \\        }
    \\    }else if(r<live){
    \\        size_t off=size_t(slots[start+r])*N+tile+col;
    \\        *(device float4*)(pairs+off)=lo;
    \\        *(device float4*)(pairs+off+16)=hi;
    \\    }
    \\}
;

pub const mix_source =
    \\uint i=thread_position_in_grid.x, n=pairs_shape[1], t=i/n;
    \\float sum=0;
    \\for(uint k=0;k<uint(TOPK);k++) sum=fma(weights[t*uint(TOPK)+k],pairs[size_t(t*uint(TOPK)+k)*n+i%n],sum);
    \\out[i]=sum;
;

pub const specs: []const mlp.custom.KernelSpec = &.{
    .{
        .name = "m5_mxfp4_quant_act_i8",
        .source = quant_source,
        .inputs = &.{.{ .name = "x", .ty = .{ .param = "X" } }},
        .outputs = &.{ output("q", .int8), output("scales", .float32) },
        .params = &.{.{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }},
    },
    .{
        .name = "m5_mxfp4_sort_routes",
        .source = sort_source,
        .inputs = &.{input("ids", .uint32)},
        .outputs = &.{ output("slots", .uint32), output("windows", .uint32) },
        .params = &.{.{ .name = "EXPERTS", .kind = .fc_int }},
    },
    .{
        .name = "m5_mxfp4_nax_i8_gemm",
        .nax = true,
        .header = gemm_header,
        .source = gemm_source,
        .inputs = &.{ input("x", .int8), input("xs", .float32), input("w", .uint8), input("ws", .uint8), input("slots", .uint32), input("windows", .uint32) },
        .outputs = &.{ output("q", .int8), output("qs", .float32), output("pairs", .float32) },
        .params = &.{ .{ .name = "TOPK", .kind = .fc_int }, .{ .name = "FUSE_ACT", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int } },
    },
    .{
        .name = "m5_mxfp4_mix",
        .source = mix_source,
        .inputs = &.{ input("pairs", .float32), input("weights", .float32) },
        .outputs = &.{output("out", .float32)},
        .params = &.{.{ .name = "TOPK", .kind = .fc_int }},
    },
};

fn project(x: Arr, xs: Arr, w: Arr, ws: Arr, routes: [2]Arr, up: bool, limit: f32) ![3]Arr {
    const n = api.getShape(w)[1];
    const rows: c_int = @intCast(api.size(routes[0]));
    const windows = api.getShape(routes[1])[0];
    var cfg: api.KernelConfig = .{ .grid = .{ n * 4, windows, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addTemplate("TOPK", .{ .int = api.getShape(routes[0])[1] });
    try cfg.addTemplate("FUSE_ACT", .{ .boolean = up });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(limit) });
    // Fixed signature for both directions. Unused outputs occupy one element each.
    try cfg.addOutput(if (up) &.{ rows, n } else &.{1}, .int8);
    try cfg.addOutput(if (up) &.{ rows, @divExact(n, 32) } else &.{1}, .float32);
    try cfg.addOutput(if (up) &.{1} else &.{ rows, n }, .float32);
    return api.launch3(try mlp.kernel(specs[2]), &.{ x, xs, w, ws, routes[0], routes[1] }, &cfg);
}

/// Returns [tokens, latent] f32 before the BF16 cast and latent RMS norm.
/// IDs are router-produced expert indices in [0,E). Each slot is token*top_k+rank.
pub fn forwardRoutedNax(latent_in: Arr, ids: Arr, weights: Arr, w1: Arr, w1_scale: Arr, w2: Arr, w2_scale: Arr, clamp_scale: f32) !Arr {
    const dims = api.getShape(latent_in);
    if (dims.len != 2 or dims[0] <= 0 or (api.dtype(latent_in) != .float32 and api.dtype(latent_in) != .bfloat16)) return error.TensorShape;
    const t = dims[0];
    const l = dims[1];
    const bank = api.getShape(w1);
    if (bank.len != 3 or bank[0] <= 0 or bank[0] > 512) return error.TensorShape;
    if (!(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    const h = bank[1];
    for ([_]c_int{ l, h }) |width| {
        if (width <= 0 or width > std.math.maxInt(c_int) / 4 or @rem(width, 64) != 0) return error.TensorShape;
    }
    const experts = bank[0];
    const id_shape = api.getShape(ids);
    if (id_shape.len != 2 or id_shape[1] <= 0 or id_shape[1] > @min(experts, 16)) return error.TensorShape;
    const topk = id_shape[1];
    if (t > @divTrunc(std.math.maxInt(c_int), l)) return error.TensorShape;
    try mlp.check(ids, .uint32, &.{ t, topk });
    try mlp.check(weights, .float32, &.{ t, topk });
    try mlp.check(w1, .uint8, &.{ experts, h, @divExact(l, 2) });
    try mlp.check(w1_scale, .uint8, &.{ experts, h, @divExact(l, 32) });
    try mlp.check(w2, .uint8, &.{ experts, l, @divExact(h, 2) });
    try mlp.check(w2_scale, .uint8, &.{ experts, l, @divExact(h, 32) });
    if (!@import("sushi_device").current().has(.matrix_g17)) return error.TensorUnsupported;

    var sort_cfg: api.KernelConfig = .{ .grid = .{ 512, 1, 1 }, .group = .{ 512, 1, 1 } };
    const count = t * topk;
    // Each expert can waste at most 63 lanes in its final window.
    const capacity = @min(count, @divTrunc(count + 63, 64) + experts - 1);
    try sort_cfg.addTemplate("EXPERTS", .{ .int = experts });
    try sort_cfg.addOutput(id_shape, .uint32);
    try sort_cfg.addOutput(&.{ capacity, 3 }, .uint32);
    const routes = try api.launch2(try mlp.kernel(specs[1]), &.{ids}, &sort_cfg);
    defer for (routes) |a| api.free(a);

    var cfg: api.KernelConfig = .{ .grid = .{ t * l, 1, 1 }, .group = .{ @min(t * l, 256), 1, 1 } };
    try cfg.addOutput(dims, .int8);
    try cfg.addOutput(&.{ t, @divExact(l, 32) }, .float32);
    const hidden = blk: {
        const x = try api.launch2(try mlp.kernel(specs[0]), &.{latent_in}, &cfg);
        defer for (x) |a| api.free(a);
        break :blk try project(x[0], x[1], w1, w1_scale, routes, true, clamp_scale);
    };
    const pairs = blk: {
        defer for (hidden) |a| api.free(a);
        const result = try project(hidden[0], hidden[1], w2, w2_scale, routes, false, clamp_scale);
        api.free(result[0]);
        api.free(result[1]);
        break :blk result[2];
    };
    defer api.free(pairs);

    var mix: api.KernelConfig = .{ .grid = cfg.grid, .group = cfg.group };
    try mix.addTemplate("TOPK", .{ .int = topk });
    try mix.addOutput(dims, .float32);
    return api.launch1(try mlp.kernel(specs[3]), &.{ pairs, weights }, &mix);
}

const lut = [_]i8{ 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

fn scale(e: u8) f32 {
    return if (e == 0) 0x1p-127 else @bitCast(@as(u32, e) << 23);
}

fn decode(code: usize) f32 {
    const values = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    return if (code & 8 != 0) -values[code & 7] else values[code & 7];
}

const Block = struct { x: [32]i8, sx: f32 };

fn quant(x: *const [32]f32) Block {
    var peak: f32 = 0;
    for (x) |v| peak = @max(peak, @abs(v));
    var b = Block{ .x = @splat(0), .sx = peak / 127 };
    if (b.sx != 0) for (x, &b.x) |v, *q| {
        const y = v / b.sx;
        const f = @floor(y);
        const n: i32 = @intFromFloat(f);
        q.* = @intCast(n + @as(i32, @intFromBool(y - f > 0.5 or (y - f == 0.5 and n & 1 != 0))));
    };
    return b;
}

fn dot(x: []const Block, w: []const u8, s: []const u8) f32 {
    var acc: f32 = 0;
    for (x, s, 0..) |*b, e, k| {
        var sum: i32 = 0;
        for (w[k * 16 ..][0..16], 0..) |p, i| {
            sum += @as(i32, b.x[i * 2]) * lut[p & 15] + @as(i32, b.x[i * 2 + 1]) * lut[p >> 4];
        }
        acc = @mulAdd(f32, @floatFromInt(sum), 0.5 * b.sx * scale(e), acc);
    }
    return acc;
}

fn bf(v: f32) f32 {
    const bits: u32 = @bitCast(v);
    return @bitCast((bits +% 0x7fff +% ((bits >> 16) & 1)) & 0xffff0000);
}

fn activate(v: f32) f32 {
    const r = @max(0, bf(16 * std.math.tanh(bf(v) / 16)));
    return bf(r * r);
}

// Generate one packed row at a time so both paths see the same bank without storing it.
fn projection(random: std.Random, x: []const f32, approx: []const f32, y: []f32, est: []f32, weight: ?f32) void {
    var blocks: [7168 / 32]Block = undefined;
    const q = blocks[0 .. x.len / 32];
    for (q, 0..) |*b, i| b.* = quant(approx[i * 32 ..][0..32]);
    var packed_row: [7168 / 2]u8 = undefined;
    var scales: [7168 / 32]u8 = undefined;
    const w = packed_row[0 .. x.len / 2];
    const s = scales[0..q.len];
    for (y, est) |*ref, *got| {
        random.bytes(w);
        random.bytes(s);
        for (s) |*e| e.* = 118 + (e.* & 3);
        var value: f32 = 0;
        for (x, 0..) |v, k| {
            const code = (w[k / 2] >> @as(u3, @intCast(4 * (k % 2)))) & 15;
            value += v * (decode(code) * scale(s[k / 32]));
        }
        const result = dot(q, w, s);
        if (weight) |p| {
            ref.* += p * value;
            got.* += p * result;
        } else {
            ref.* = activate(value);
            got.* = activate(result);
        }
    }
}

fn compare(comptime l: usize, comptime h: usize) !void {
    var prng = std.Random.DefaultPrng.init(1254);
    const random = prng.random();
    var x: [l]f32 = undefined;
    for (&x) |*v| v.* = bf(random.float(f32) * 2 - 1);
    var a: [h]f32 = undefined;
    var b: [h]f32 = undefined;
    var y: [l]f32 = @splat(0);
    var est: [l]f32 = @splat(0);
    for (1..11) |i| {
        projection(random, &x, &x, &a, &b, null);
        projection(random, &a, &b, &y, &est, @as(f32, @floatFromInt(i)) * 3.16 / 55);
    }
    var norm: f64 = 0;
    var other: f64 = 0;
    var cross: f64 = 0;
    var peak: f32 = 0;
    var err: f32 = 0;
    for (y, est) |v, z| {
        norm += v * v;
        other += z * z;
        cross += v * z;
        peak = @max(peak, @abs(v));
        err = @max(err, @abs(v - z));
    }
    try std.testing.expect(cross / @sqrt(norm * other) > 0.9995);
    try std.testing.expect(err / peak < 0.03);
}

test "M5 MXFP4 doubled codes across UE8M0, including signed zeros" {
    for (0..256) |e| {
        const sw = scale(@intCast(e));
        const want: f32 = if (e == 255) std.math.inf(f32) else std.math.ldexp(@as(f32, 1), @as(i32, @intCast(e)) - 127);
        try std.testing.expectEqual(want, sw);
        for (0..16) |code| {
            const a = decode(code) * want;
            const b = @as(f32, @floatFromInt(lut[code])) * 0.5 * sw;
            try std.testing.expect(a == b or (std.math.isNan(a) and std.math.isNan(b)));
        }
    }
}

test "M5 MXFP4 exact integer block, packing, zero and nearest even" {
    var x: [32]f32 = @splat(0);
    try std.testing.expectEqual(0, quant(&x).sx);
    x[0] = 127;
    x[1] = -2.5;
    const q = quant(&x);
    try std.testing.expectEqual(-2, q.x[1]);
    try std.testing.expectEqual(75.5, dot(&.{q}, &@as([16]u8, @splat(0xf1)), &.{127}));
    @memset(&x, -127);
    const wide: [32]u8 = @splat(0x22);
    try std.testing.expectEqual(125.0 / 256.0 - 32 * 127 * 16, dot(&.{ q, quant(&x) }, &wide, &.{ 119, 131 }));
    try std.testing.expectEqual(32 * 127 * 12, dot(&.{quant(&x)}, &@as([16]u8, @splat(0xff)), &.{128}));
}

test "M5 MXFP4 two projections with ten weighted routes at Nano and Flash widths" {
    try compare(768, 4096);
    try compare(1536, 7168);
}
