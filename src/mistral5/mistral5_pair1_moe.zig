//! Resident W16 PAIR1. Router ids index contiguous groups in packed order.
//! Each group can choose its own padded hidden width and independent projection rates.
const std = @import("std");
const format = @import("sushi_exl3").format;
pub const rates = [_]u32{ 24, 28, 32, 36, 40, 44, 48, 56, 64 };

/// Scalar counterpart of the SIMD funnel, with wrap confined to one tile.
pub fn decodePair(tile: []const u16, j: usize) [2]u16 {
    const n: u32 = @intCast(tile.len);
    const end = (j + 1) * tile.len / 8;
    const last = (end - 1) / 32;
    const prev = if (last == 0) tile.len / 2 - 1 else last - 1;
    const lo = std.mem.readInt(u32, std.mem.sliceAsBytes(tile)[last * 4 ..][0..4], .little);
    const hi = std.mem.readInt(u32, std.mem.sliceAsBytes(tile)[prev * 4 ..][0..4], .little);
    const cw: u16 = @truncate((@as(u64, hi) << 32 | lo) >> @intCast(32 * (last + 1) - end));
    return format.decodePair(cw, format.pair1Pair(.{ .n = n }).?);
}

fn bf(x: f32) f32 {
    const b: u32 = @bitCast(x);
    return @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000);
}

pub fn activation(x: f32) f32 {
    const y = @max(0, bf(16 * std.math.tanh(bf(x) / 16)));
    return bf(y * y);
}

pub fn transform(x: []f32, signs: []const f16, input_side: bool) void {
    if (input_side) for (x, signs) |*v, s| {
        v.* *= s;
    };
    var base: usize = 0;
    while (base < x.len) : (base += 128) {
        const block = x[base..][0..128];
        var step: usize = 1;
        while (step < 128) : (step *= 2) {
            for (0..128) |i| {
                if (i & step != 0) continue;
                const a = block[i];
                const b = block[i + step];
                block[i] = a + b;
                block[i + step] = a - b;
            }
        }
        for (block) |*v| v.* *= format.HAD_SCALE;
    }
    if (!input_side) for (x, signs) |*v, s| {
        v.* *= s;
    };
}

pub const CpuMatrix = struct {
    trellis_pm: []const u16,
    suh: []const f16,
    svh: []const f16,
    n: usize,

    fn project(self: CpuMatrix, x: []f32, y: []f32) void {
        transform(x, self.suh, true);
        @memset(y, 0);
        var perm: [256]usize = undefined;
        format.tensorCorePerm(&perm);
        for (0..y.len / 16) |o| {
            for (0..x.len / 16) |k| {
                const start = ((o / 2 * (x.len / 16) + k) * 2 + o % 2) * self.n;
                // Restore K order before accumulating the FP32 reference.
                var tile: [256]u16 = undefined;
                for (0..128) |j| {
                    const pair = decodePair(self.trellis_pm[start..][0..self.n], j);
                    for (pair, 0..) |w, i| tile[perm[2 * j + i]] = w;
                }
                for (tile, 0..) |w, p| y[o * 16 + p % 16] += x[k * 16 + p / 16] * format.f16BitsToF32(w);
            }
        }
        transform(y, self.svh, false);
    }
};

/// One expert, with mutable input and intermediate scratch.
pub fn expertRef(x: []f32, w1: CpuMatrix, w2: CpuMatrix, hidden: []f32, out: []f32) void {
    w1.project(x, hidden);
    for (hidden) |*h| h.* = activation(h.*);
    w2.project(hidden, out);
}

const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const A = api.Arr;

const wht =
    \\static inline float4 m5_h128(float4 v,uint lane) {
    \\    float a=v.x+v.y,b=v.x-v.y,c=v.z+v.w,d=v.z-v.w;
    \\    v=float4(a+c,b+d,a-c,b-d);
    \\    for(ushort bit=1;bit<=16;bit*=2) {
    \\        float4 p=simd_shuffle_xor(v,bit);
    \\        v=(lane&bit)?p-v:v+p;
    \\    }
    \\    return v*0.08838834764831845f;
    \\}
    \\
;

const route =
    \\uint lane=thread_position_in_threadgroup.x;
    \\uint row=threadgroup_position_in_grid.y;
    \\uint slot=SORTED?order[row]:row;
    \\uint e=ids[slot]-uint(BASE);
    \\if(e>=uint(COUNT)) return;
    \\uint col=threadgroup_position_in_grid.x*128+4*lane;
    \\size_t i=size_t(row)*uint(DIM)+col;
    \\size_t s=size_t(e)*uint(DIM)+col;
    \\
;

const prepare = route ++
    \\float4 v=float4(*(const device bfloat4*)(x+size_t(slot/uint(TOPK))*uint(DIM)+col));
    \\
;

const mid = route ++
    \\float4 v=m5_h128(*(const device float4*)(x+i),lane)*float4(*(const device half4*)(svh+s));
    \\float4 c=float4(bfloat4(16.f*precise::tanh(float4(bfloat4(v))/16.f)));
    \\c=max(c,0.f);
    \\v=float4(bfloat4(c*c));
    \\
;

const pre =
    \\v=m5_h128(v*float4(*(const device half4*)(suh+s)),lane);
    \\
;

// Negative scale tags the 2^64 lift used to preserve tiny finite blocks.
const quant =
    \\float4 av=abs(v);
    \\float peak=simd_max(max(max(av.x,av.y),max(av.z,av.w)));
    \\bool finite=simd_all(all(isfinite(v)));
    \\bool tiny=peak>0.f && peak<0x1p-110f;
    \\if(tiny) { peak=ldexp(peak,64); v=ldexp(v,int4(64)); }
    \\float scale=peak/127.f;
    \\if(lane==0) xs[i/128]=finite?(tiny?-scale:scale):NAN;
    \\*(device char4*)(y+i)=finite && peak>0.f?char4(clamp(rint(v*(127.f/peak)),-127.f,127.f)):char4(0);
;

const finish = route ++
    \\float4 v=m5_h128(*(const device float4*)(x+i),lane);
    \\*(device float4*)(y+size_t(slot)*uint(DIM)+col)=v*float4(*(const device half4*)(svh+s));
;

const mix =
    \\size_t t=threadgroup_position_in_grid.y;
    \\uint col=thread_position_in_grid.x*4;
    \\float4 sum=0;
    \\for(uint j=0;j<uint(TOPK);j++) {
    \\    size_t i=t*uint(TOPK)+j;
    \\    sum=fma(*(const device float4*)(x+i*uint(DIM)+col),float4(weights[i]),sum);
    \\}
    \\*(device float4*)(y+t*uint(DIM)+col)=sum;
;

// One 32-bit load per participating lane. All lanes execute the shuffles,
// including those above the rate's word count. Odd windows wrap at tile 0.
const decoder =
    \\struct M5Row {
    \\    uint n,mult,rot,m0,m1;
    \\    half2 pair(uint word,uint j) const thread {
    \\        uint end=((j+1)*n)>>3;
    \\        uint last=(end-1)>>5;
    \\        uint lo=simd_shuffle(word,ushort(last));
    \\        uint hi=simd_shuffle(word,ushort(last?last-1:n/2-1));
    \\        uint cw=uint(((ulong(hi)<<32)|lo) >> (32*(last+1)-end))&65535u;
    \\        uint p=cw*mult;
    \\        half4 h=as_type<half4>(uint2(p&m0,rotate(p,rot)&m1));
    \\        return (h.xz+h.yw)*4096.h;
    \\    }
    \\};
    \\
;

const gemm =
    \\uint lane=thread_position_in_threadgroup.x;
    \\uint col=threadgroup_position_in_grid.x*32;
    \\uint K=uint(IDIM),N=uint(ODIM);
    \\M5Row cb={uint(HW),uint(MULT),uint(ROT),uint(MASK0),uint(MASK1)};
    \\uint W=cb.n/2;
    \\uint first=threadgroup_position_in_grid.y*ROWS;
    \\uint end=min(first+ROWS,uint(x_shape[0]));
    \\while(first<end) {
    \\    uint e=ids[ROWS==1?first:order[first]]-uint(BASE);
    \\    uint stop=first+1;
    \\    while(stop<end && ids[order[stop]]-uint(BASE)==e) stop++;
    \\    if(e>=uint(COUNT)) { first=stop; continue; }
    \\    const device uint *tiles=(const device uint*)trellis+((size_t(e)*(N/32)+col/32)*(K/16))*2*W;
    \\
;
const tail =
    \\
    \\    first=stop;
    \\}
;

const simd = "constexpr uint ROWS=1;\n" ++ gemm ++
    \\    uint fm=lane/4,fn=2*(lane%4);
    \\    float4 acc=0;
    \\    for(uint k=0;k<K;k+=16) {
    \\        const device float *a=x+size_t(first)*K+k+fn;
    \\        float4 v=float4(a[0],a[1],a[8],a[9]);
    \\        for(uint t=0;t<2;t++) {
    \\            uint word=lane<W?tiles[lane]:0;
    \\            tiles+=W;
    \\            for(uint b=0;b<2;b++) {
    \\                uint j=4*lane+2*b;
    \\                acc[2*t+b]+=dot(v,float4(half4(cb.pair(word,j),cb.pair(word,j+1))));
    \\            }
    \\        }
    \\    }
    \\    acc+=simd_shuffle_xor(acc,1);
    \\    acc+=simd_shuffle_xor(acc,2);
    \\    if(fn==0) for(uint b=0;b<4;b++) y[size_t(first)*N+col+8*b+fm]=acc[b];
++ tail;

// Keep one 8x8 accumulator live and skip empty row halves in short expert runs.
const smat = "constexpr uint ROWS=16;\n" ++ gemm ++
    \\    uint fm=((lane>>2)&4)+((lane>>1)&3),fn=((lane>>2)&2)*2+(lane&1)*2;
    \\    uint g=fm*4+fn/2;
    \\    for(uint m=0;first+8*m<stop;m++) for(uint b=0;b<4;b++) {
    \\        simdgroup_matrix<float,8,8> acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
    \\        for(uint k=0;k<K;k+=16) {
    \\            uint word=lane<W?tiles[(k/8+b/2)*W+lane]:0;
    \\            for(uint d=0;d<2;d++) {
    \\                simdgroup_matrix<half,8,8> a,v;
    \\                half2 p=cb.pair(word,4*g+2*(b%2)+d);
    \\                a.thread_elements()[0]=p.x;
    \\                a.thread_elements()[1]=p.y;
    \\                for(uint i=0;i<2;i++) {
    \\                    uint r=min(first+8*m+fn+i,stop-1);
    \\                    v.thread_elements()[i]=x[size_t(r)*K+k+8*d+fm];
    \\                }
    \\                simdgroup_multiply_accumulate(acc,a,v,acc);
    \\            }
    \\        }
    \\        for(uint i=0;i<2;i++) {
    \\            uint r=first+8*m+fn+i;
    \\            if(r<stop) y[size_t(r)*N+col+8*b+fm]=acc.thread_elements()[i];
    \\        }
    \\    }
++ tail;

const nax = "using namespace mpp::tensor_ops;\nconstexpr uint ROWS=16;\n" ++ gemm ++
    \\    uint fm=((lane>>2)&4)+((lane>>1)&3),fn=(((lane>>2)&2)+(lane&1))*4;
    \\    uint j=fm*16+(fn%8)*2+fn/8;
    \\    half inv=as_type<half>(ushort(INV));
    \\    constexpr auto mul=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
    \\    constexpr auto mac=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<mul,execution_simdgroup> op;
    \\    matmul2d<mac,execution_simdgroup> add;
    \\    auto a=op.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    \\    auto b=op.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    \\    auto c=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,int32_t>();
    \\    thread uint *ap=(thread uint*)&a,*bp=(thread uint*)&b;
    \\    float4 acc[4]={};
    \\    for(uint k=0;k<K;k+=128) {
    \\        for(uint sub=0;sub<4;sub++) {
    \\            for(uint d=0;d<2;d++) {
    \\                for(uint m=0;m<2;m++) {
    \\                    uint r=min(first+fm+8*m,stop-1);
    \\                    ap[2*d+m]=*(const device uint*)(x+size_t(r)*K+k+32*sub+16*d+fn);
    \\                }
    \\                for(uint t=0;t<2;t++) {
    \\                    uint word=lane<W?tiles[lane]:0;
    \\                    tiles+=W;
    \\                    for(uint h=0;h<2;h++) {
    \\                        half4 p=half4(cb.pair(word,j+2*h),cb.pair(word,j+2*h+4));
    \\                        half4 q=fma(p,half4(inv),half4(1536.h));
    \\                        bp[4*d+2*t+h]=as_type<uint>(uchar4(as_type<ushort4>(q)&255u));
    \\                    }
    \\                }
    \\            }
    \\            if(sub==0) op.run(a,b,c); else add.run(a,b,c);
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for(uint h=0;h<4;h++) {
    \\            uint r=min(first+fm+8*(h%2),stop-1);
    \\            float scale=xs[size_t(r)*(K/128)+k/128];
    \\            for(uint i=0;i<4;i++) {
    \\                float v=float(c[4*h+i]);
    \\                acc[h][i]=scale<0.f?acc[h][i]+ldexp(v*(-scale),-64):fma(v,scale,acc[h][i]);
    \\            }
    \\        }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for(uint h=0;h<4;h++) {
    \\        uint r=first+fm+8*(h%2);
    \\        if(r<stop) *(device float4*)(y+size_t(r)*N+col+fn+16*(h/2))=acc[h]*(1.f/float(inv));
    \\    }
++ tail;

const input = mlp.input;
const output = mlp.output;
fn fc(name: []const u8) custom.ParamSpec {
    return .{ .name = name, .kind = .fc_int };
}

const indices = [_]custom.InputSlot{ input("ids", .uint32), input("order", .uint32) };
const route_params = [_]custom.ParamSpec{ fc("BASE"), fc("COUNT"), fc("DIM"), .{ .name = "SORTED", .kind = .fc_bool } };
const Path = enum { decode, matrix, int8 };

fn stageSpec(comptime hidden: bool, comptime path: Path) custom.KernelSpec {
    const dt: custom.Dtype = switch (path) {
        .decode => .float32,
        .matrix => .float16,
        .int8 => .int8,
    };
    const ins = if (hidden) [_]custom.InputSlot{ input("x", .float32), input("svh", .float16), input("suh", .float16) } else [_]custom.InputSlot{ input("x", .bfloat16), input("suh", .float16) };
    const store = switch (path) {
        .decode => "*(device float4*)(y+i)=v;",
        .matrix => "*(device half4*)(y+i)=half4(v);",
        .int8 => quant,
    };
    return .{
        .name = "sushi_m5_p1_" ++ (if (hidden) "mid_" else "prep_") ++ @tagName(path),
        .header = wht,
        .source = (if (hidden) mid else prepare) ++ pre ++ store,
        .inputs = &(ins ++ indices),
        .outputs = if (path == .int8) &.{ output("y", dt), output("xs", .float32) } else &.{output("y", dt)},
        .params = if (hidden) &route_params else &(route_params ++ [_]custom.ParamSpec{fc("TOPK")}),
    };
}

fn projectSpec(comptime path: Path) custom.KernelSpec {
    const ins = switch (path) {
        .decode => [_]custom.InputSlot{input("x", .float32)},
        .matrix => [_]custom.InputSlot{input("x", .float16)},
        .int8 => [_]custom.InputSlot{ input("x", .int8), input("xs", .float32) },
    };
    const params = [_]custom.ParamSpec{ fc("BASE"), fc("COUNT"), fc("IDIM"), fc("ODIM"), fc("HW"), fc("MULT"), fc("ROT"), fc("MASK0"), fc("MASK1") };
    return .{
        .name = "sushi_m5_p1_" ++ @tagName(path),
        .header = decoder,
        .source = switch (path) {
            .decode => simd,
            .matrix => smat,
            .int8 => nax,
        },
        .nax = path == .int8,
        .inputs = &(ins ++ [_]custom.InputSlot{input("trellis", .uint16)} ++ indices),
        .outputs = &.{output("y", .float32)},
        .params = if (path == .int8) &(params ++ [_]custom.ParamSpec{fc("INV")}) else &params,
    };
}

const finish_spec: custom.KernelSpec = .{
    .name = "sushi_m5_p1_finish",
    .header = wht,
    .source = finish,
    .inputs = &([_]custom.InputSlot{ input("x", .float32), input("svh", .float16) } ++ indices),
    .outputs = &.{output("y", .float32)},
    .params = &route_params,
};
const mix_spec: custom.KernelSpec = .{
    .name = "sushi_m5_p1_mix",
    .source = mix,
    .inputs = &.{ input("x", .float32), input("weights", .float32) },
    .outputs = &.{output("y", .float32)},
    .params = &.{ fc("DIM"), fc("TOPK") },
};

pub const specs: []const custom.KernelSpec = &.{
    stageSpec(false, .decode), stageSpec(true, .decode), projectSpec(.decode),
    stageSpec(false, .matrix), stageSpec(true, .matrix), projectSpec(.matrix),
    stageSpec(false, .int8),   stageSpec(true, .int8),   projectSpec(.int8),
    finish_spec,               mix_spec,
};

pub const Matrix = struct { trellis_pm: A, suh: A, svh: A };
pub const Group = struct {
    count: c_int,
    hidden: c_int,
    rate_n1: u32,
    rate_n2: u32,
    w1: Matrix,
    w2: Matrix,
};
pub const Pair1MoeBank = struct { groups: []const Group };

const mlp = @import("mistral5_mlp.zig");
const kernel = mlp.kernel;
const check = mlp.check;

fn checkMatrix(w: Matrix, g: Group, k: c_int, n: c_int, rate: u32) !void {
    if (std.mem.indexOfScalar(u32, &rates, rate) == null) return error.TensorShape;
    try check(w.trellis_pm, .uint16, &.{ g.count, @divExact(n, 32), @divExact(k, 16), 2, @intCast(rate) });
    try check(w.suh, .float16, &.{ g.count, k });
    try check(w.svh, .float16, &.{ g.count, n });
}

const Run = struct {
    ids: A,
    order: A,
    rows: c_int,
    base: c_int,
    group: Group,

    fn config(r: Run, width: c_int, comptime path: Path) !api.KernelConfig {
        var cfg: api.KernelConfig = .{ .grid = .{ @divExact(width, 4), r.rows, 1 }, .group = .{ 32, 1, 1 } };
        try cfg.addTemplate("BASE", .{ .int = r.base });
        try cfg.addTemplate("COUNT", .{ .int = r.group.count });
        try cfg.addTemplate("DIM", .{ .int = width });
        try cfg.addTemplate("SORTED", .{ .boolean = path != .decode });
        return cfg;
    }

    fn project(r: Run, x: A, k: c_int, n: c_int, comptime second: bool, comptime path: Path) !A {
        const w = if (second) r.group.w2 else r.group.w1;
        const args = if (second) [_]A{ x, r.group.w1.svh, w.suh, r.ids, r.order } else [_]A{ x, w.suh, r.ids, r.order };
        var prep = try r.config(k, path);
        if (!second) try prep.addTemplate("TOPK", .{ .int = api.getShape(r.ids)[1] });
        try prep.addOutput(&.{ r.rows, k }, switch (path) {
            .decode => .float32,
            .matrix => .float16,
            .int8 => .int8,
        });
        const stage = try kernel(stageSpec(second, path));
        var tmp: [2]A = undefined;
        if (path == .int8) {
            try prep.addOutput(&.{ r.rows, @divExact(k, 128) }, .float32);
            tmp = try api.launch2(stage, &args, &prep);
        } else tmp[0] = try api.launch1(stage, &args, &prep);
        defer api.free(tmp[0]);
        defer if (path == .int8) api.free(tmp[1]);

        const windows = if (path == .decode) r.rows else @divTrunc(r.rows + 15, 16);
        var cfg: api.KernelConfig = .{ .grid = .{ n, windows, 1 }, .group = .{ 32, 1, 1 } };
        const rate: format.Rate = .{ .n = if (second) r.group.rate_n2 else r.group.rate_n1 };
        const p = format.pair1Pair(rate).?;
        try cfg.addTemplate("BASE", .{ .int = r.base });
        try cfg.addTemplate("COUNT", .{ .int = r.group.count });
        try cfg.addTemplate("IDIM", .{ .int = k });
        try cfg.addTemplate("ODIM", .{ .int = n });
        try cfg.addTemplate("HW", .{ .int = @intCast(rate.n) });
        try cfg.addTemplate("MULT", .{ .int = @bitCast(p.mult) });
        try cfg.addTemplate("ROT", .{ .int = p.rot });
        try cfg.addTemplate("MASK0", .{ .int = @bitCast(p.mask0) });
        try cfg.addTemplate("MASK1", .{ .int = @bitCast(p.mask1) });
        try cfg.addOutput(&.{ r.rows, n }, .float32);
        const op = try kernel(projectSpec(path));
        if (path == .int8) {
            const scale = format.int8WeightScale(.{ .codebook = .pair1 }, rate) orelse return error.TensorShape;
            try cfg.addTemplate("INV", .{ .int = scale.inv_sw_h_bits });
            return api.launch1(op, &.{ tmp[0], tmp[1], w.trellis_pm, r.ids, r.order }, &cfg);
        }
        return api.launch1(op, &.{ tmp[0], w.trellis_pm, r.ids, r.order }, &cfg);
    }

    fn apply(r: Run, latent: A, width: c_int, dst: A, comptime path: Path) !void {
        const inner = blk: {
            const up = try r.project(latent, width, r.group.hidden, false, path);
            defer api.free(up);
            break :blk try r.project(up, r.group.hidden, width, true, path);
        };
        defer api.free(inner);
        var cfg = try r.config(width, path);
        try cfg.addOutput(&.{ r.rows, width }, .float32);
        try api.launchInPlace(try kernel(finish_spec), &.{ inner, r.group.w2.svh, r.ids, r.order }, &cfg, &.{dst});
    }
};

/// Calibration consumes each route before the weighted reduction.
pub fn forwardPairs(latent: A, ids: A, bank: Pair1MoeBank, top_k: c_int) !A {
    if (top_k <= 0 or top_k > 16) return error.TensorShape;
    const shape = api.getShape(latent);
    if (shape.len != 2 or api.dtype(latent) != .bfloat16 or shape[0] <= 0 or shape[0] > @divTrunc(std.math.maxInt(c_int) - 15, top_k)) return error.TensorShape;
    const m = shape[0];
    const width = shape[1];
    if (width <= 0 or width > 2048 or @rem(width, 128) != 0) return error.TensorShape;
    try check(ids, .uint32, &.{ m, top_k });
    var total: c_int = 0;
    for (bank.groups) |g| {
        if (g.count <= 0 or g.count > 512 - total or g.hidden <= 0 or g.hidden > 7168 or @rem(g.hidden, 128) != 0) return error.TensorShape;
        try checkMatrix(g.w1, g, width, g.hidden, g.rate_n1);
        try checkMatrix(g.w2, g, g.hidden, width, g.rate_n2);
        total += g.count;
    }
    if (total < top_k) return error.TensorShape;
    const rows = m * top_k;
    const order = if (m < 16) ids else blk: {
        const flat = try api.reshape(ids, &.{rows});
        defer api.free(flat);
        break :blk try api.argsortAxis(flat, 0);
    };
    defer if (m >= 16) api.free(order);
    const pairs = try api.zerosOnGpu(&.{ rows, width }, .float32);
    errdefer api.free(pairs);
    const path: Path = if (m < 16) .decode else if (@import("sushi_device").current().has(.matrix_g17)) .int8 else .matrix;
    var base: c_int = 0;
    for (bank.groups) |g| {
        const run: Run = .{ .ids = ids, .order = order, .rows = rows, .base = base, .group = g };
        switch (path) {
            inline else => |p| try run.apply(latent, width, pairs, p),
        }
        base += g.count;
    }
    return pairs;
}

/// BF16 latent [M,L], router ids/weights [M,top_k]. Returns FP32 [M,L]
/// before the caller's BF16 round and latent RMS norm (mix_norm TOPK=0).
pub fn forwardPair1Moe(latent: A, ids: A, weights: A, bank: Pair1MoeBank, top_k: c_int) !A {
    const pairs = try forwardPairs(latent, ids, bank, top_k);
    defer api.free(pairs);
    const shape = api.getShape(latent);
    const m = shape[0];
    const width = shape[1];
    try check(weights, .float32, &.{ m, top_k });
    var cfg: api.KernelConfig = .{ .grid = .{ @divExact(width, 4), m, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addTemplate("DIM", .{ .int = width });
    try cfg.addTemplate("TOPK", .{ .int = top_k });
    try cfg.addOutput(&.{ m, width }, .float32);
    return api.launch1(try kernel(mix_spec), &.{ pairs, weights }, &cfg);
}

test "M5 PAIR1 lane funnels match the canonical tile across all supported rates" {
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 19) * 0x9e37);
    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);
    for (rates) |n| {
        var tile: [256]u16 = undefined;
        format.decodeTile(words[0..n], .{ .n = n }, .{ .codebook = .pair1 }, &tile);
        for (0..128) |j| {
            const pair = decodePair(words[0..n], j);
            for (pair, 0..) |v, k| try std.testing.expectEqual(tile[perm[2 * j + k]], v);
        }
    }
}

test "M5 PAIR1 signed WHT and BF16 two-matrix routed activation" {
    var x: [128]f32 = @splat(0);
    x[1] = 2;
    var signs: [128]f16 = @splat(1);
    signs[1] = -1;
    transform(&x, &signs, true);
    for (x, 0..) |v, i| try std.testing.expectEqual(if (i % 2 == 0) -2 * format.HAD_SCALE else 2 * format.HAD_SCALE, v);
    try std.testing.expectEqual(0, activation(-1));
    try std.testing.expectEqual(256, activation(1000));
    try std.testing.expectEqual(1, activation(1.001));
    try std.testing.expectEqual(13.375, activation(3.71875));
}

test "M5 PAIR1 packed w1 and w2 agree exactly with independent dense inner matrices" {
    const n = 36;
    var packed_pm: [2][64 * n]u16 = undefined;
    var signs: [4][128]f16 = undefined;
    var x: [128]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) - 3;
    var expected = x;
    for (&packed_pm, 0..) |*pm, side| {
        var plain: [64 * n]u16 = undefined;
        for (&plain, 0..) |*w, i| {
            w.* = @truncate((i + 31) * (side + 9) * 0x17bd);
            const k = i / n / 8;
            const o = i / n % 8;
            pm[((o / 2 * 8 + k) * 2 + o % 2) * n + i % n] = w.*;
        }
        var dense: [128 * 128]u16 = undefined;
        format.reconstructInner(&plain, 128, 128, .{ .n = n }, .{ .codebook = .pair1 }, &dense);
        for (0..128) |i| {
            signs[side * 2][i] = if (i % 3 == side) -1 else 1;
            signs[side * 2 + 1][i] = if (i % 5 == side) -0.0625 else 0.0625;
        }
        transform(&expected, &signs[side * 2], true);
        var result: [128]f32 = @splat(0);
        for (&result, 0..) |*v, j| {
            for (expected, 0..) |z, i| v.* += z * format.f16BitsToF32(dense[128 * i + j]);
        }
        transform(&result, &signs[side * 2 + 1], false);
        if (side == 0) for (&result) |*v| {
            v.* = activation(v.*);
        };
        expected = result;
    }
    var hidden: [128]f32 = undefined;
    var got: [128]f32 = undefined;
    expertRef(&x, .{ .trellis_pm = &packed_pm[0], .suh = &signs[0], .svh = &signs[1], .n = n }, .{ .trellis_pm = &packed_pm[1], .suh = &signs[2], .svh = &signs[3], .n = n }, &hidden, &got);
    try std.testing.expect(@abs(got[0]) > 0);
    try std.testing.expectEqualSlices(f32, &expected, &got);
}

test "M5 PAIR1 NAX int8 fragments cover the canonical K by output tile" {
    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);
    var seen: [256]bool = @splat(false);
    for (0..32) |lane| {
        const fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const fn_off = (((lane >> 2) & 2) + (lane & 1)) * 4;
        const j = fm * 16 + (fn_off % 8) * 2 + fn_off / 8;
        for (0..2) |h| {
            for (0..4) |i| {
                const index = perm[2 * (j + 2 * h + 4 * (i / 2)) + i % 2];
                try std.testing.expectEqual((fn_off + i) * 16 + fm + 8 * h, index);
                try std.testing.expect(!seen[index]);
                seen[index] = true;
            }
        }
    }
}

test "M5 PAIR1 last route selects the correct token in decode and sorted prefill" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const l = 1536;
    const h = 128;
    const n = 44;
    const words = try std.testing.allocator.alloc(u16, 8 * l * h / 256 * n);
    defer std.testing.allocator.free(words);
    for (words, 0..) |*v, i| v.* = @truncate(i * 73 + 19);
    const up = try api.newData(words.ptr, &.{ 8, h / 32, l / 16, 2, n }, .uint16);
    defer api.free(up);
    const down = try api.newData(words.ptr, &.{ 8, l / 32, h / 16, 2, 24 }, .uint16);
    defer api.free(down);
    const signs: [8 * l]f16 = @splat(0.125);
    const sl = try api.newData(&signs, &.{ 8, l }, .float16);
    defer api.free(sl);
    const sh = try api.newData(&signs, &.{ 8, h }, .float16);
    defer api.free(sh);
    const group: Group = .{ .count = 8, .hidden = h, .rate_n1 = n, .rate_n2 = 24, .w1 = .{ .trellis_pm = up, .suh = sl, .svh = sh }, .w2 = .{ .trellis_pm = down, .suh = sh, .svh = sl } };
    const bank: Pair1MoeBank = .{ .groups = &.{ group, group } };
    for ([_]usize{ 10, 16 }, [_]usize{ 2, 17 }) |k, m| {
        var x: [17 * l]u16 = @splat(0);
        x[(m - 1) * l] = 0x3f80;
        var ids: [17 * 16]u32 = undefined;
        var weights: [17 * 16]f32 = @splat(0);
        for (0..m * k) |i| ids[i] = @intCast(i % k);
        for (0..m) |i| weights[i * k + k - 1] = 1;
        const shape = [_]c_int{ @intCast(m), @intCast(k) };
        const a = try api.newData(&x, &.{ shape[0], l }, .bfloat16);
        defer api.free(a);
        const b = try api.newData(&ids, &shape, .uint32);
        defer api.free(b);
        const w = try api.newData(&weights, &shape, .float32);
        defer api.free(w);
        const out = try forwardPair1Moe(a, b, w, bank, shape[1]);
        defer api.free(out);
        const got = try api.data(f32, out);
        for (got[0 .. (m - 1) * l]) |v| try std.testing.expectEqual(0, v);
        var peak: f32 = 0;
        for (got[(m - 1) * l ..]) |v| {
            try std.testing.expect(std.math.isFinite(v));
            peak = @max(peak, @abs(v));
        }
        try std.testing.expect(peak > 0);
    }
}
