//! Mistral 5 training primitives. Ops selects a synchronous Metal backend or a
//! pure host reference. F32 training is differentiable, inference storage modes
//! use straight-through gradients at casts. No model or pipeline is opened on CPU.
const std = @import("std");
const mc = @import("metal_ctx.zig");
const fmt = @import("sushi_exl3").format;

const F = []const f32;
const D = []f32;
const inf = std.math.inf(f32);

/// Stream-major residuals [T,S,D]. Weight [D] is the RMSNorm gain.
pub const Read = struct {
    x: F,
    logits: F,
    weight: F,
    eps: f32 = 1e-5,
    bf16: bool = true,
};

/// Update [T,D] can include both the routed and shared branches.
pub const Write = struct {
    x: F,
    y: F,
    dim: usize,
    write: F,
    retention: F,
    max_forget: f32 = 0.1,
};

/// Per-head RMS on [T,H,D], with either shared [D] or per-head [H,D] gains.
pub const NormGate = struct {
    x: F,
    gate: F,
    weight: F,
    dim: usize = 64,
    eps: f32 = 1e-5,
    norm_before_gate: bool = false,
};

/// Q [T,H,K], K/V [T,H,R,K/V], beta [T,H,R], decay [T,H]. Zero initial state.
pub const Gdp = struct {
    q: F,
    k: F,
    v: F,
    beta: F,
    decay: F,
    a_log: F,
    dt_bias: F,
    dk: usize = 64,
    dv: usize = 64,
    rank: usize = 2,
    lower_bound: f32 = -inf,
    pub fn tapeLen(g: Gdp) usize {
        return g.q.len * g.dv;
    }
};

pub const GdpGrad = struct {
    q: D,
    k: D,
    v: D,
    beta: D,
    decay: D,
    a_log: D,
    dt_bias: D,
};

/// Q [T,H,D], K [T,D], signed weights [T,H]. FP8 enables checkpoint scaling.
pub const Index = struct {
    q: F,
    k: F,
    weights: F,
    dim: usize = 128,
    top_k: usize = 2048,
    fp8: bool = false,
};

pub const Storage = enum { fp32, bf16, fp8_kv };
/// Interleaved rotary pairs on the final 2*R channels. Empty [T,R] tables select NoPE.
pub const Mqa = struct {
    storage: Storage = .fp32,
    q: F,
    k: F,
    v: F,
    dim: usize = 256,
    indices: []const u32,
    top_k: usize = 2048,
    cos: F = &.{},
    sin: F = &.{},
};

/// One pair-major projection per call. n is the halfword count per 16x16 tile.
pub const Pair1 = struct {
    trellis_pm: []const u16,
    suh: []const f16,
    svh: []const f16,
    n: u32,
    pub fn fromWords(words: []const u32, suh: []const f16, svh: []const f16, n: u32) Pair1 {
        return .{ .trellis_pm = @ptrCast(words), .suh = suh, .svh = svh, .n = n };
    }
};

/// G1 rows contain 24 words per H128 block followed by padded u16 metadata.
pub const Fast6 = struct {
    words: []align(1) const i32,
    scales: F,
    dim: usize,
    fn stride(w: Fast6) usize {
        return wordsForK(w.dim);
    }

    pub fn wordsForK(dim: usize) usize {
        const g = dim / 128;
        return 24 * g + 2 * ((g + 3) / 4);
    }

    fn validate(w: Fast6) !void {
        if (w.dim == 0 or w.dim % 128 != 0 or w.scales.len == 0 or w.words.len != w.stride() * w.scales.len) return error.InvalidShape;
    }

    fn chunk(w: Fast6, i: usize, n: usize) Fast6 {
        return .{ .words = w.words[i * w.stride() ..][0 .. n * w.stride()], .scales = w.scales[i..][0..n], .dim = w.dim };
    }
};

pub const Kl = struct { kl_sum: f64, tokens: usize, d_h_final: D };

fn dot(x: F, y: F) f32 {
    var z: f32 = 0;
    for (x, y) |a, b| z += a * b;
    return z;
}

fn fl(n: usize) f32 {
    return @floatFromInt(n);
}

fn bits(x: f32) u32 {
    return @bitCast(x);
}

fn bf(x: f32, on: bool) f32 {
    if (!std.math.isFinite(x)) return x;
    const b = bits(x);
    return if (on) @bitCast((b +% 0x7fff +% ((b >> 16) & 1)) & 0xffff0000) else x;
}

fn sig(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

fn silu(x: f32) f32 {
    return x * sig(x);
}

fn dsilu(x: f32) f32 {
    const s = sig(x);
    return s * (1 + x * (1 - s));
}

fn zero(xs: anytype) void {
    inline for (xs) |x| @memset(x, 0);
}

fn rows(len: usize, d: usize) !usize {
    if (len == 0 or d == 0 or len % d != 0) return error.InvalidShape;
    return len / d;
}

const prelude =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\inline float sig(float x){return 1.f/(1.f+precise::exp(-x));}
    \\inline float silu(float x){return x*sig(x);}
    \\inline float dsilu(float x){float s=sig(x);return s*(1.f+x*(1.f-s));}
    \\inline float bf(float x,uint on){
    \\    uint b=as_type<uint>(x);
    \\    return on&&isfinite(x)?as_type<float>((b+0x7fffu+((b>>16)&1u))&0xffff0000u):x;
    \\}
    \\inline void add(device float* ptr,float x){
    \\    atomic_fetch_add_explicit((device atomic_float*)ptr,x,memory_order_relaxed);
    \\}
;

const Arg = struct {
    src: ?[]const u8 = null,
    dst: ?[]u8 = null,
    scratch: usize = 0,
    clear: bool = true,
};
fn input(x: anytype) Arg {
    return .{ .src = std.mem.sliceAsBytes(x) };
}

fn overwrite(x: anytype) Arg {
    return .{ .dst = std.mem.sliceAsBytes(x), .clear = false };
}

fn output(x: anytype) Arg {
    return .{ .dst = std.mem.sliceAsBytes(x) };
}

/// The argument struct fixes binding order and buffer names. Leading u_, h_, b_
/// denote uint, half and uchar buffers. Other tensors accumulate in float.
fn shader(comptime name: []const u8, comptime A: type, comptime body: []const u8) [:0]const u8 {
    comptime var src: []const u8 = prelude ++ "\nkernel void " ++ name ++ "(constant uint* p [[buffer(0)]],\n";
    inline for (@typeInfo(A).@"struct".field_names, 1..) |f, i| {
        const ty = if (std.mem.startsWith(u8, f, "u_")) "uint" else if (std.mem.startsWith(u8, f, "h_")) "half" else if (std.mem.startsWith(u8, f, "b_")) "uchar" else "float";
        src = src ++ std.fmt.comptimePrint("device {s}* {s} [[buffer({d})]],\n", .{ ty, f, i });
    }
    return src ++ "uint id [[thread_position_in_grid]]){\n" ++ body ++ "\n}\n";
}

const batch_source = prelude ++ "\n" ++
    \\#include <metal_simdgroup_matrix>
    \\#define P constant uint* p [[buffer(0)]]
    \\#define IN(i,x) device const float* x [[buffer(i)]]
    \\#define OUT(i,x) device float* x [[buffer(i)]]
    \\#define ID uint id [[thread_position_in_grid]]
    \\kernel void m5_unpack(P,device const uint* words [[buffer(1)]], OUT(2,y),
    \\                      device const uchar* table [[buffer(3)]],device const ushort* masks [[buffer(4)]],
    \\                      device const uint* ids [[buffer(5)]],IN(6,scale), ID) {
    \\    uint D=p[0],j=id/D,k=id%D;
    \\    if(p[3]) {
    \\        j=ids[j];
    \\        if(j>=p[2]) { y[id]=0; return; }
    \\    }
    \\    words+=size_t(j)*p[1];
    \\    uint g=k/128,l=k%128;
    \\    uint meta=((device const ushort*)(words+24*(D/128)))[g],code=meta>>4;
    \\    uint parity=(popcount(code&l)^(code>>7))&1;
    \\    for(uint bit=0;bit<4;bit++) if(code&(256u<<bit))
    \\        parity^=(masks[8*bit+l/16]>>(l%16))&1;
    \\    device const uint* block=words+24*g;
    \\    uint hi=(block[l/8]>>(4*(l%8)))&15;
    \\    uint lo=(block[16+l/16]>>(2*(l%16)))&3;
    \\    uint idx=64*(meta&3)+2*(hi+16*(lo&1))+(parity^(lo>>1));
    \\    float w=float(table[idx]>>((meta>>2)&3))*(lo>=2?-1.f:1.f);
    \\    y[id]=p[3]?w*scale[j]:w;
    \\}
    \\kernel void m5_pair_unpack(P,device const uint* codes [[buffer(1)]], OUT(2,y), ID) {
    \\    uint K=p[0],rate=p[1],k=id%K,n=id/K;
    \\    uint tile=(n/32*(K/16)+k/16)*2+(n/16)%2;
    \\    uint j=((k/2)%4+4*(n%8))*4+(k/8)%2+2*((n/8)%2);
    \\    uint end=(j+1)*rate/8,last=(end-1)/32,prev=last?last-1:rate/2-1;
    \\    device const uint* words=codes+size_t(tile)*(rate/2);
    \\    ulong funnel=(ulong(words[prev])<<32)|words[last];
    \\    uint prod=uint(ushort(funnel>>(32*(last+1)-end)))*p[2];
    \\    uint masked=(k&1)?(rotate(prod,p[3])&p[5]):(prod&p[4]);
    \\    half2 halves=as_type<half2>(masked);
    \\    y[id]=float((halves.x+halves.y)*4096.h);
    \\}
    \\// Use explicit FP32 FMA for four-column aligned outputs. Each lane
    \\// accumulates eight rows of four columns in increasing K order.
    \\kernel void m5_fma(P, IN(1,x), IN(2,w), OUT(3,y), uint3 tile [[threadgroup_position_in_grid]],
    \\                   constant uint* starts [[buffer(7)]], uint tid [[thread_index_in_threadgroup]]) {
    \\    uint N=p[1],K=p[2],row=tile.y*64,col=tile.x*64;
    \\    uint start=starts[tile.z];
    \\    uint M=starts[tile.z+1]-start;
    \\    if(row>=M) return;
    \\    x+=start*K; y+=start*N; w+=tile.z*N*K;
    \\    threadgroup float A[16][68],B[16][68];
    \\    float4 acc[8]={};
    \\    uint r=tid/16,c=tid%16*4;
    \\    for(uint k=0;k<K;k+=16){
    \\        #pragma unroll
    \\        for(uint i=0;i<8;i++){
    \\            uint a=tid/16+8*i,b=tid%16;
    \\            A[b][a]=row+a<M && k+b<K?x[(row+a)*K+k+b]:0;
    \\            if(!p[3]) B[b][a]=col+a<N && k+b<K?w[(col+a)*K+k+b]:0;
    \\            else B[tid/64+2*i][tid%64]=k+tid/64+2*i<K && col+tid%64<N?w[(k+tid/64+2*i)*N+col+tid%64]:0;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma unroll
    \\        for(uint z=0;z<16;z++){
    \\            float4 b=*(threadgroup float4*)&B[z][c];
    \\            #pragma unroll
    \\            for(uint i=0;i<8;i++) acc[i]=fma(A[z][r+8*i],b,acc[i]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    for(uint i=0;i<8;i++) if(row+r+8*i<M && col+c<N){
    \\        device float4* dst=(device float4*)(y+(row+r+8*i)*N+col+c);
    \\        *dst=p[4]?*dst+acc[i]:acc[i];
    \\    }
    \\}
    \\// One SIMD group owns 32x32 outputs, including partial token and vocabulary tiles.
    \\using Tile = simdgroup_float8x8;
    \\kernel void m5_mm(P,IN(1,x),IN(2,w),OUT(3,y),uint2 tile [[threadgroup_position_in_grid]],
    \\                  uint lane [[thread_index_in_simdgroup]]) {
    \\    uint M=p[0],N=p[1],K=p[2],row=tile.y*32,col=tile.x*32;
    \\    uint r=((lane>>2)&4)+((lane>>1)&3),c=((lane>>1)&4)+(lane&1)*2;
    \\    Tile acc[4][4];
    \\    #pragma unroll
    \\    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0);
    \\    for(uint k=0;k<K;k+=8) {
    \\        Tile a[4],b[4];
    \\        #pragma unroll
    \\        for(uint i=0;i<4;i++){
    \\            uint u=row+i*8,v=col+i*8;
    \\            if(u+8<=M && k+8<=K) simdgroup_load(a[i],x+u*K+k,K);
    \\            else for(uint z=0;z<2;z++) a[i].thread_elements()[z]=(u+r<M && k+c+z<K)?x[(u+r)*K+k+c+z]:0.f;
    \\            if(v+8<=N && k+8<=K) {
    \\                if(p[3]) simdgroup_load(b[i],w+k*N+v,N);
    \\                else simdgroup_load(b[i],w+v*K+k,K,ulong2(0),true);
    \\            } else for(uint z=0;z<2;z++) {
    \\                uint h=v+c+z;
    \\                b[i].thread_elements()[z]=(h<N && k+r<K)?w[p[3]?(k+r)*N+h:h*K+k+r]:0.f;
    \\            }
    \\        }
    \\        #pragma unroll
    \\        for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
    \\    }
    \\    #pragma unroll
    \\    for(uint i=0;i<4;i++) for(uint j=0;j<4;j++) {
    \\        uint u=row+i*8+r,v=col+j*8+c;
    \\        for(uint z=0;z<2;z++) if(u<M && v+z<N){
    \\            uint idx=u*N+v+z;
    \\            float f=acc[i][j].thread_elements()[z];
    \\            y[idx]=p[4]?y[idx]+f:f;
    \\        }
    \\    }
    \\}
    \\kernel void m5_rotate_block(P,IN(1,x),OUT(2,y),device const half* signs [[buffer(3)]],
    \\                            OUT(4,unscaled),constant uint* starts [[buffer(7)]],uint2 pos [[thread_position_in_grid]]) {
    \\    uint start=starts[pos.y],count=starts[pos.y+1]-start;
    \\    if(pos.x*4>=count*p[0]) return;
    \\    uint id=pos.x+start*(p[0]/4),base=id*4;
    \\    signs+=pos.y*p[0];
    \\    float4 s;
    \\    for(uint i=0;i<4;i++){
    \\        uint k=(base+i)%p[0];
    \\        if(p[2]){
    \\            ulong z=ulong(k)+0x9E3779B97F4A7C15ul;
    \\            z=(z^(z>>30))*0xBF58476D1CE4E5B9ul;
    \\            z=(z^(z>>27))*0x94D049BB133111EBul;
    \\            s[i]=((z^(z>>31))&1ul)?-1.f:1.f;
    \\        }else s[i]=float(signs[k]);
    \\    }
    \\    float4 a=((device const float4*)x)[id];
    \\    if(p[1]) a*=s;
    \\    a=float4(a.x+a.y,a.x-a.y,a.z+a.w,a.z-a.w);
    \\    a=float4(a.xy+a.zw,a.xy-a.zw);
    \\    for(uint i=1;i<32;i*=2){
    \\        float4 b=simd_shuffle_xor(a,ushort(i));
    \\        a=(id&i)?b-a:a+b;
    \\    }
    \\    a*=0.08838834764831845f;
    \\    if(p[4]) ((device float4*)unscaled)[id]=a;
    \\    if(!p[1]) a*=s;
    \\    for(uint i=0;i<4;i++) y[base+i]=bf(a[i],p[3]);
    \\}
    \\kernel void m5_mul(P,IN(1,x),IN(2,s),OUT(3,y),ID){ y[id]=x[id]*s[id%p[0]]; }
    \\kernel void m5_reduce(P,IN(1,x),IN(2,z),OUT(3,y),constant uint* starts [[buffer(7)]],uint2 pos [[thread_position_in_grid]]){
    \\    float a=0;
    \\    for(uint i=starts[pos.y]*p[0]+pos.x;i<starts[pos.y+1]*p[0];i+=p[0]) a+=x[i]*z[i];
    \\    y[pos.y*p[0]+pos.x]=a;
    \\}
    \\kernel void m5_routed(P,IN(1,x),OUT(2,y),ID){
    \\    float t=precise::tanh(x[id]/16.f),a=max(0.f,bf(16.f*t,1));
    \\    y[id]=p[0]?y[id]*2.f*a*(1.f-t*t):bf(a*a,1);
    \\}
    \\kernel void m5_partition(P,OUT(1,x),IN(2,ref),IN(3,sc),device float4* stats [[buffer(4)]],
    \\                         OUT(5,loss),ID){
    \\    uint t=id/32,l=id%32,n=p[0];
    \\    x+=t*n; ref+=t*n;
    \\    float4 st=(p[1]||p[2])?stats[t]:float4(0);
    \\    if(!p[1]){
    \\        float2 peak=float2(-INFINITY);
    \\        for(uint j=l;j<n;j+=32) peak=max(peak,float2(x[j],ref[j])*sc[j]);
    \\        peak=simd_max(peak);
    \\        if(p[2]) peak=max(peak,st.xy);
    \\        float2 sum=0;
    \\        for(uint j=l;j<n;j+=32) sum+=precise::exp(float2(x[j],ref[j])*sc[j]-peak);
    \\        sum=simd_sum(sum);
    \\        if(p[2]) sum+=st.zw*precise::exp(st.xy-peak);
    \\        if(!l) stats[t]=float4(peak,sum);
    \\    }else{
    \\        float2 logs=precise::log(st.zw);
    \\        float kl=0;
    \\        for(uint j=l;j<n;j+=32){
    \\            float2 lp=(float2(x[j],ref[j])*sc[j]-st.xy)-logs;
    \\            float2 prob=precise::exp(lp);
    \\            kl+=prob.y*(lp.y-lp.x);
    \\            x[j]=(prob.x-prob.y)*sc[j];
    \\        }
    \\        kl=simd_sum(kl);
    \\        if(!l) loss[t]=p[2]?loss[t]+kl:kl;
    \\    }
    \\}
    \\kernel void m5_mask(P,device const uint* indices [[buffer(1)]],device uint* mask [[buffer(2)]],ID){
    \\    mask+=id*p[0];
    \\    for(uint i=0;i<p[0];i++) mask[i]=0;
    \\    for(uint i=0;i<min(id+1,p[1]);i++) mask[indices[id*p[1]+i]]++;
    \\}
    \\kernel void m5_probs(P,OUT(1,s),OUT(2,dp),device const uint* mask [[buffer(3)]],ID){
    \\    uint r=id/32,l=id%32,T=p[0];
    \\    float scale=as_type<float>(p[2]),peak=-INFINITY,sum=0,mean=0;
    \\    mask+=r/p[1]*T;
    \\    s+=r*T;
    \\    for(uint j=l;j<T;j+=32) if(mask[j]) peak=max(peak,s[j]*scale);
    \\    peak=simd_max(peak);
    \\    for(uint j=l;j<T;j+=32){
    \\        float w=mask[j]?float(mask[j])*precise::exp(s[j]*scale-peak):0.f;
    \\        s[j]=w;
    \\        sum+=w;
    \\        if(p[3]) mean+=w*dp[r*T+j];
    \\    }
    \\    sum=simd_sum(sum);
    \\    mean=simd_sum(mean)/sum;
    \\    for(uint j=l;j<T;j+=32){
    \\        float w=s[j]/sum;
    \\        s[j]=w;
    \\        if(p[3]) dp[r*T+j]=w*(dp[r*T+j]-mean)*scale;
    \\    }
    \\}
    \\kernel void m5_transpose(P,IN(1,x),OUT(2,y),ID){ y[id%p[0]*p[1]+id/p[0]]=x[id]; }
    \\kernel void m5_round(P,OUT(1,x),ID){ x[id]=bf(x[id],1); }
;

const B = mc.metal.Bound;
const Pass = mc.metal.Pass;
const entries = [_][:0]const u8{ "m5_unpack", "m5_pair_unpack", "m5_fma", "m5_mm", "m5_rotate_block", "m5_mul", "m5_reduce", "m5_routed", "m5_partition", "m5_mask", "m5_probs", "m5_transpose", "m5_round" };

fn offset(b: B, bytes: usize) B {
    return .{ .buffer = b.buffer, .offset = b.offset + bytes };
}

fn dispatch(c: *mc.Ctx, pass: Pass, comptime name: [:0]const u8, size: usize, params: anytype, bufs: []const B) void {
    launch(c, pass, name, size, params, bufs, &.{});
}

fn launch(c: *mc.Ctx, pass: Pass, comptime name: [:0]const u8, size: usize, params: anytype, bufs: []const B, starts: []const u32) void {
    const groups = if (starts.len == 0) 1 else starts.len - 1;
    if (starts.len != 0) pass.bytes(std.mem.sliceAsBytes(starts), 7);
    var values: [params.len]u32 = undefined;
    inline for (params, 0..) |v, i| values[i] = @intCast(v);
    pass.pipeline(c.getCached("m5_batch:" ++ name).?);
    pass.bytes(std.mem.asBytes(&values), 0);
    for (bufs, 1..) |b, i| pass.buffer(b.buffer, b.offset, i);
    if (comptime std.mem.eql(u8, name, "m5_mm")) {
        pass.dispatchGroups(.{ .x = (values[1] + 31) / 32, .y = (values[0] + 31) / 32 }, .{ .x = 32 });
    } else if (comptime std.mem.eql(u8, name, "m5_fma")) {
        pass.dispatchGroups(.{ .x = (values[1] + 63) / 64, .y = (values[0] + 63) / 64, .z = groups }, .{ .x = 128 });
    } else pass.dispatch(.{ .x = size, .y = groups }, .{ .x = 128 });
}

fn mm(c: *mc.Ctx, pass: Pass, x: B, w: B, y: B, m: usize, n: usize, k: usize, trans: bool, add: bool) void {
    const params = .{ m, n, k, @intFromBool(trans), @intFromBool(add) };
    if (n % 4 == 0) launch(c, pass, "m5_fma", 0, params, &.{ x, w, y }, &.{ 0, @intCast(m) }) else dispatch(c, pass, "m5_mm", 0, params, &.{ x, w, y });
}

fn rotateBlock(c: *mc.Ctx, pass: Pass, x: B, y: B, len: usize, d: usize, signs: ?B, before: bool, round: bool, raw: ?B) void {
    launch(c, pass, "m5_rotate_block", len / 4, .{ d, @intFromBool(before), @intFromBool(signs == null), @intFromBool(round), @intFromBool(raw != null) }, &.{ x, y, signs orelse x, raw orelse y }, &.{ 0, @intCast(len / d) });
}

// One serial pass owns its scratch until completion. The adapter rewinds these
// slabs between calls. Standalone primitives can use a temporary arena.
const Work = struct {
    c: *mc.Ctx,
    layer: ?*mc.UnifiedArena,
    shared: ?*mc.UnifiedArena,
    local: mc.UnifiedArena,

    fn init(op: Ops) !Work {
        const c = op.ctx orelse try mc.default();
        try c.compileEntriesVersion("m5_batch", batch_source, &entries, true, false);
        if (op.scratch) |a| a.reset();
        return .{ .c = c, .layer = op.layer, .shared = op.scratch, .local = mc.UnifiedArena.init(c, 1 << 20) };
    }
    fn arena(w: *Work) *mc.UnifiedArena {
        return w.shared orelse &w.local;
    }
    fn alloc(w: *Work, n: usize) !B {
        const a = w.arena();
        const raw = try a.allocBytes(@max(n, 16));
        return a.lookupBound(raw.ptr, raw.len).?;
    }
    fn floats(w: *Work, n: usize) !B {
        if (n > std.math.maxInt(u32)) return error.InvalidShape;
        return w.alloc(n * 4);
    }
    fn bind(w: *Work, x: anytype, copy: bool) !B {
        const raw = std.mem.sliceAsBytes(x);
        if (w.layer) |a| if (a.lookupBound(raw.ptr, raw.len)) |b| return b;
        if (w.arena().lookupBound(raw.ptr, raw.len)) |b| return b;
        const b = try w.alloc(raw.len);
        if (copy) @memcpy(b.buffer.bytes()[b.offset..][0..raw.len], raw);
        return b;
    }
    fn read(b: B, y: D) void {
        const dst = std.mem.sliceAsBytes(y);
        const src = b.buffer.bytes()[b.offset..][0..dst.len];
        if (src.ptr != dst.ptr) @memcpy(dst, src);
    }
};

const Book = struct {
    codes: B,
    scales: B,
    table: B,
    masks: B,
    d: usize,
    stride: usize,
    fn init(work: *Work, w: Fast6) !Book {
        return .{ .codes = try work.bind(w.words, true), .scales = try work.bind(w.scales, true), .table = try work.bind(&magnitudes, true), .masks = try work.bind(&basis, true), .d = w.dim, .stride = w.stride() };
    }
    fn unpack(b: Book, c: *mc.Ctx, pass: Pass, weights: B, start: usize, n: usize, ids: ?B, count: usize) void {
        dispatch(c, pass, "m5_unpack", count * b.d, .{ b.d, b.stride, n, @intFromBool(ids != null) }, &.{ offset(b.codes, start * b.stride * 4), weights, b.table, b.masks, ids orelse b.codes, b.scales });
    }
};

fn linearGpu(op: Ops, w: Fast6, x: F, y: D, dy: ?F, ds: ?D, ids: ?[]const u32, round: bool) !void {
    var work = try Work.init(op);
    defer work.local.deinit();
    const c = work.c;
    const d = w.dim;
    const n = w.scales.len;
    const m = if (ids) |i| i.len else x.len / d;
    const book = try Book.init(&work, w);
    const weights = try work.floats(if (ids != null) y.len else n * d);
    const dst = try work.bind(y, false);
    const src = if (ids) |i| try work.bind(i, true) else if (dy != null and ds == null) dst else try work.bind(x, true);
    const rot = if (ids == null) try work.floats(x.len) else dst;
    const grad = if (dy) |g| try work.bind(g, true) else dst;
    const tmp = if (dy != null) try work.floats(m * n) else dst;
    const sc = if (ds) |s| try work.bind(s, false) else dst;
    const pass = c.begin();
    book.unpack(c, pass, weights, 0, n, if (ids != null) src else null, if (ids != null) m else n);
    if (ids != null) {
        rotateBlock(c, pass, weights, dst, y.len, d, null, false, round, null);
    } else {
        if (dy == null or ds != null) {
            rotateBlock(c, pass, src, rot, x.len, d, null, true, false, null);
            mm(c, pass, rot, weights, tmp, m, n, d, false, false);
            if (ds != null) launch(c, pass, "m5_reduce", n, .{n}, &.{ tmp, grad, sc }, &.{ 0, @intCast(m) }) else dispatch(c, pass, "m5_mul", m * n, .{n}, &.{ tmp, book.scales, dst });
        }
        if (dy != null) {
            dispatch(c, pass, "m5_mul", m * n, .{n}, &.{ grad, book.scales, tmp });
            mm(c, pass, tmp, weights, rot, m, d, n, true, false);
            rotateBlock(c, pass, rot, dst, x.len, d, null, false, false, null);
        }
    }
    try pass.commit().wait();
    Work.read(dst, y);
    if (ds) |s| Work.read(sc, s);
}

fn headGpu(op: Ops, w: Fast6, student: F, teacher: F, cap: usize, dx: D) !Kl {
    var work = try Work.init(op);
    defer work.local.deinit();
    const c = work.c;
    const d = w.dim;
    const m = student.len / d;
    const book = try Book.init(&work, w);
    const weights = try work.floats(cap * d);
    const s = try work.bind(student, true);
    const t = try work.bind(teacher, true);
    const xs = try work.floats(student.len);
    const xt = try work.floats(teacher.len);
    const logits = try work.floats(m * cap);
    const ref = try work.floats(m * cap);
    const stats = try work.floats(m * 4);
    const losses = try work.arena().alloc(f32, m);
    const loss = try work.bind(losses, false);
    const dst = try work.bind(dx, false);
    const pass = c.begin();
    rotateBlock(c, pass, s, xs, student.len, d, null, true, false, null);
    rotateBlock(c, pass, t, xt, teacher.len, d, null, true, false, null);
    for (0..2) |phase| {
        var start: usize = 0;
        while (start < w.scales.len) : (start += cap) {
            const n = @min(cap, w.scales.len - start);
            book.unpack(c, pass, weights, start, n, null, n);
            mm(c, pass, xs, weights, logits, m, n, d, false, false);
            mm(c, pass, xt, weights, ref, m, n, d, false, false);
            dispatch(c, pass, "m5_partition", m * 32, .{ n, phase, start }, &.{ logits, ref, offset(book.scales, start * 4), stats, loss });
            if (phase == 1 and dx.len != 0) mm(c, pass, logits, weights, dst, m, d, n, true, start != 0);
        }
    }
    if (dx.len != 0) rotateBlock(c, pass, dst, dst, dx.len, d, null, false, false, null);
    try pass.commit().wait();
    Work.read(dst, dx);
    var sum: f64 = 0;
    for (losses) |v| sum += v;
    return .{ .kl_sum = sum, .tokens = m, .d_h_final = dx };
}

// For short windows a dense score tile with a causal shortlist mask avoids
// contended atomics for shared K/V. Keep the sparse path for longer windows.
fn attentionGpu(op: Ops, a: Mqa, q: F, k: F, v: F, y: D, dy: ?F, dq: D, dk: D, dv: D) !void {
    var work = try Work.init(op);
    defer work.local.deinit();
    const c = work.c;
    const d = a.dim;
    const m = q.len / d;
    const t = k.len / d;
    const qb = try work.bind(q, true);
    const kb = try work.bind(k, true);
    const vb = try work.bind(v, true);
    const ids = try work.bind(a.indices, true);
    const mask = try work.floats(t * t);
    const scores = try work.floats(m * t);
    const dp = if (dy != null) try work.floats(m * t) else scores;
    const trans = if (dy != null) try work.floats(m * t) else scores;
    const out = try work.bind(if (dy != null) dq else y, false);
    const grad = try work.bind(dy orelse &.{}, true);
    const kg = try work.bind(dk, false);
    const vg = try work.bind(dv, false);
    const pass = c.begin();
    dispatch(c, pass, "m5_mask", t, .{ t, a.top_k }, &.{ ids, mask });
    mm(c, pass, qb, kb, scores, m, t, d, false, false);
    if (dy != null) mm(c, pass, grad, vb, dp, m, t, d, false, false);
    dispatch(c, pass, "m5_probs", m * 32, .{ t, m / t, bits(1 / @sqrt(fl(d))), @intFromBool(dy != null) }, &.{ scores, dp, mask });
    if (dy != null) {
        mm(c, pass, dp, kb, out, m, d, t, true, false);
        dispatch(c, pass, "m5_transpose", m * t, .{ t, m }, &.{ dp, trans });
        mm(c, pass, trans, qb, kg, t, d, m, true, false);
        dispatch(c, pass, "m5_transpose", m * t, .{ t, m }, &.{ scores, trans });
        mm(c, pass, trans, grad, vg, t, d, m, true, false);
    } else {
        mm(c, pass, scores, vb, out, m, d, t, true, false);
        if (a.storage != .fp32) dispatch(c, pass, "m5_round", y.len, .{0}, &.{out});
    }
    try pass.commit().wait();
    Work.read(out, if (dy != null) dq else y);
    if (dy != null) {
        Work.read(kg, dk);
        Work.read(vg, dv);
    }
}

pub const Projection = struct {
    w: Pair1,
    du: D = &.{},
    dv: D = &.{},
};

pub const Routed = struct {
    up: Projection,
    down: Projection,
    count: usize,
};

const Packed = struct {
    u: B,
    v: B,
    codes: B,
    du: B,
    dv: B,
    k: usize,
    n: usize,
    rate: u32,
    fn init(work: *Work, jobs: []const Routed, comptime field: []const u8, back: bool) !Packed {
        const first = @field(jobs[0], field).w;
        const k = first.suh.len;
        const n = first.svh.len;
        if (fmt.pair1Pair(.{ .n = first.n }) == null) return error.InvalidRate;
        if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0) return error.InvalidShape;
        const stride = k / 16 * (n / 16) * first.n;
        const a = work.arena();
        const codes = try a.alloc(u16, jobs.len * stride);
        const u = try a.alloc(f16, jobs.len * k);
        const v = try a.alloc(f16, jobs.len * n);
        for (jobs, 0..) |job, i| {
            const p = @field(job, field);
            const w = p.w;
            if (w.trellis_pm.len != stride or w.n != first.n or w.suh.len != k or w.svh.len != n) return error.InvalidShape;
            if (back and (p.du.len != k or p.dv.len != n)) return error.InvalidShape;
            @memcpy(codes[i * stride ..][0..stride], w.trellis_pm);
            @memcpy(u[i * k ..][0..k], w.suh);
            @memcpy(v[i * n ..][0..n], w.svh);
        }
        return .{ .u = try work.bind(u, false), .v = try work.bind(v, false), .codes = try work.bind(codes, false), .du = try work.floats(if (back) jobs.len * k else 0), .dv = try work.floats(if (back) jobs.len * n else 0), .k = k, .n = n, .rate = first.n };
    }
    fn finish(p: Packed, i: usize, out: Projection) void {
        Work.read(offset(p.du, i * p.k * 4), out.du);
        Work.read(offset(p.dv, i * p.n * 4), out.dv);
    }
};

// One dispatch runs a strip of active experts with a common geometry and
// rate. Row boundaries are relative to the strip, with no activation padding.
const Strip = struct {
    const capacity = 16;
    starts: [capacity + 1]u32 = @splat(0),
    max_rows: usize = 0,
    count: usize = 0,
    fn add(g: *Strip, m: usize) !void {
        if (m == 0 or m > std.math.maxInt(u32) - g.starts[g.count]) return error.InvalidShape;
        g.starts[g.count + 1] = g.starts[g.count] + @as(u32, @intCast(m));
        g.count += 1;
        g.max_rows = @max(g.max_rows, m);
    }
    fn spans(g: *const Strip) []const u32 {
        return g.starts[0 .. g.count + 1];
    }
};

const PairScratch = struct {
    c: *mc.Ctx,
    weights: B,
    a: B,
    b: B,
    fn init(work: *Work, size: usize, len: usize) !PairScratch {
        return .{ .c = work.c, .weights = try work.floats(size), .a = try work.floats(len), .b = try work.floats(len) };
    }
    fn unpack(s: PairScratch, pass: Pass, p: Packed, g: *const Strip) void {
        const book = fmt.pair1Pair(.{ .n = p.rate }).?;
        dispatch(s.c, pass, "m5_pair_unpack", g.count * p.n * p.k, .{ p.k, p.rate, book.mult, book.rot, book.mask0, book.mask1 }, &.{ p.codes, s.weights });
    }
    fn project(s: PairScratch, pass: Pass, g: *const Strip, k: usize, n: usize, u: B, v: B, x: B, y: B, back: bool, round: bool, raw: ?B) void {
        launch(s.c, pass, "m5_rotate_block", g.max_rows * k / 4, .{ k, 1, 0, 0, 0 }, &.{ x, s.a, u, s.a }, g.spans());
        launch(s.c, pass, "m5_fma", 0, .{ g.max_rows, n, k, @intFromBool(back), 0 }, &.{ s.a, s.weights, s.b }, g.spans());
        launch(s.c, pass, "m5_rotate_block", g.max_rows * n / 4, .{ n, 0, 0, @intFromBool(round), @intFromBool(raw != null) }, &.{ s.b, y, v, raw orelse y }, g.spans());
    }
    fn forward(s: PairScratch, pass: Pass, p: Packed, g: *const Strip, x: B, y: B, round: bool, raw: ?B) void {
        s.unpack(pass, p, g);
        s.project(pass, g, p.k, p.n, p.u, p.v, x, y, false, round, raw);
    }
    fn backward(s: PairScratch, pass: Pass, p: Packed, g: *const Strip, x: B, dy: B, dx: B, raw: B) void {
        launch(s.c, pass, "m5_reduce", p.n, .{p.n}, &.{ dy, raw, p.dv }, g.spans());
        s.project(pass, g, p.n, p.k, p.v, p.u, dy, dx, true, false, s.a);
        launch(s.c, pass, "m5_reduce", p.k, .{p.k}, &.{ x, s.a, p.du }, g.spans());
    }
};

fn pairGpu(op: Ops, p: Projection, x: F, y: D, dy: ?F, dx: D) !void {
    var work = try Work.init(op);
    defer work.local.deinit();
    const m = x.len / p.w.suh.len;
    var g = Strip{};
    try g.add(m);
    const w = try Packed.init(&work, &.{.{ .up = p, .down = p, .count = m }}, "up", dy != null);
    const s = try PairScratch.init(&work, w.n * w.k, m * @max(w.n, w.k));
    const src = try work.bind(x, true);
    const out = if (dy != null) try work.floats(m * w.n) else try work.bind(y, false);
    const grad = try work.bind(dy orelse &.{}, true);
    const dst = try work.bind(dx, false);
    const raw = if (dy != null) try work.floats(m * w.n) else null;
    const pass = work.c.begin();
    s.forward(pass, w, &g, src, out, false, raw);
    if (dy != null) s.backward(pass, w, &g, src, grad, dst, raw.?);
    try pass.commit().wait();
    if (dy != null) {
        w.finish(0, p);
        Work.read(dst, dx);
    } else Work.read(out, y);
}

pub fn routedGpu(op: Ops, jobs: []const Routed, x: F, y: D, dy: F, dx: D) !void {
    if (jobs.len == 0) return;
    const back = dy.len != 0;
    if (x.len != y.len or (back and (dx.len != x.len or dy.len != x.len))) return error.InvalidShape;
    var work = try Work.init(op);
    defer work.local.deinit();
    const src = try work.bind(x, true);
    const out = try work.bind(y, false);
    const grad_out = try work.bind(dy, true);
    const dst = try work.bind(dx, false);
    const Item = struct { up: Packed, down: Packed, g: Strip, base: usize, jobs: []const Routed };
    const items = try work.arena().alloc(Item, jobs.len);
    var size: usize = 0;
    var len: usize = 0;
    var count: usize = 0;
    var first: usize = 0;
    var base: usize = 0;
    while (first < jobs.len) {
        const w = jobs[first];
        var g = Strip{};
        for (jobs[first..][0..@min(Strip.capacity, jobs.len - first)]) |job| {
            if (job.up.w.n != w.up.w.n or job.down.w.n != w.down.w.n or job.up.w.svh.len != w.up.w.svh.len) break;
            try g.add(job.count);
        }
        const chunk = jobs[first..][0..g.count];
        const up = try Packed.init(&work, chunk, "up", back);
        const down = try Packed.init(&work, chunk, "down", back);
        if (up.k != down.n or up.n != down.k) return error.InvalidShape;
        size = @max(size, g.count * up.k * up.n);
        len = @max(len, g.starts[g.count] * @max(up.k, up.n));
        items[count] = .{ .up = up, .down = down, .g = g, .base = base, .jobs = chunk };
        base += g.starts[g.count] * up.k;
        count += 1;
        first += g.count;
    }
    if (base != x.len) return error.InvalidShape;
    const s = try PairScratch.init(&work, size, len);
    const pre = try work.floats(len);
    const act = try work.floats(len);
    const raw_up = if (back) try work.floats(len) else null;
    const raw_down = if (back) try work.floats(len) else null;
    const grad = if (back) try work.floats(len) else pre;
    const pass = work.c.begin();
    for (items[0..count]) |*j| {
        const g = &j.g;
        const n = g.starts[g.count] * j.up.n;
        const input_buf = offset(src, j.base * 4);
        s.forward(pass, j.up, g, input_buf, pre, true, raw_up);
        dispatch(s.c, pass, "m5_routed", n, .{0}, &.{ pre, act });
        s.forward(pass, j.down, g, act, offset(out, j.base * 4), false, raw_down);
        if (back) {
            s.backward(pass, j.down, g, act, offset(grad_out, j.base * 4), grad, raw_down.?);
            dispatch(s.c, pass, "m5_routed", n, .{1}, &.{ pre, grad });
            s.unpack(pass, j.up, g);
            s.backward(pass, j.up, g, input_buf, grad, offset(dst, j.base * 4), raw_up.?);
        }
    }
    try pass.commit().wait();
    Work.read(out, y);
    if (back) {
        Work.read(dst, dx);
        for (items[0..count]) |*j| for (j.jobs, 0..) |job, i| {
            j.up.finish(i, job.up);
            j.down.finish(i, job.down);
        };
    }
}

/// Dense row-major tensors, disjoint outputs. All backward calls overwrite gradients.
/// BF16 storage boundaries use straight-through derivatives.
pub const Ops = struct {
    allocator: std.mem.Allocator,
    force_cpu: bool = false,
    ctx: ?*mc.Ctx = null,
    metal4: bool = false,
    layer: ?*mc.UnifiedArena = null,
    scratch: ?*mc.UnifiedArena = null,

    fn run(self: Ops, comptime name: [:0]const u8, n: usize, params: anytype, args: anytype, comptime body: []const u8) !void {
        const c = self.ctx orelse try mc.default();
        const source = comptime blk: {
            @setEvalBranchQuota(100000);
            break :blk shader(name, @TypeOf(args), body);
        };
        const prefix = if (self.metal4) "tune_m5_4" else "tune_m5_32";
        try c.compileEntriesVersion(prefix, source, &.{name}, true, self.metal4);
        const pipe = c.getCached(if (self.metal4) "tune_m5_4:" ++ name else "tune_m5_32:" ++ name).?;
        var values: [params.len]u32 = undefined;
        inline for (params, 0..) |v, i| values[i] = std.math.cast(u32, v) orelse return error.InvalidShape;
        const fields = @typeInfo(@TypeOf(args)).@"struct".field_names;
        if (n > std.math.maxInt(u32)) return error.InvalidShape;
        var pool: [fields.len]mc.PoolEntry = undefined;
        var bound: [fields.len]B = undefined;
        var count: usize = 0;
        defer for (pool[0..count]) |item| c.releasePooled(item);
        inline for (fields, 0..) |f, i| {
            const arg = @field(args, f);
            const raw: []const u8 = arg.src orelse arg.dst orelse &.{};
            const len = @max(raw.len, arg.scratch);
            if (if (self.layer) |a| a.lookupBound(raw.ptr, raw.len) else null) |binding| {
                bound[i] = binding;
                if (arg.dst) |dst| if (arg.clear) {
                    @memset(dst, 0);
                };
            } else {
                const item = try c.acquirePooled(@max(16, len));
                pool[count] = item;
                count += 1;
                bound[i] = .{ .buffer = item.buf, .offset = 0 };
                const buf = item.buf.bytes()[0..len];
                if (arg.src) |src| @memcpy(buf, src) else if (arg.clear) @memset(buf, 0);
            }
        }
        const pass = c.begin();
        pass.pipeline(pipe);
        pass.bytes(std.mem.asBytes(&values), 0);
        for (bound, 1..) |item, i| pass.buffer(item.buffer, item.offset, i);
        pass.dispatch(.{ .x = n }, .{ .x = @min(n, 64, pipe.max_threads) });
        try pass.commit().wait();
        inline for (fields, 0..) |f, i| if (@field(args, f).dst) |dst| {
            const src = bound[i].buffer.bytes()[bound[i].offset..][0..dst.len];
            if (src.ptr != dst.ptr) @memcpy(dst, src);
        };
    }

    pub fn wideReadFwd(self: Ops, a: Read, y: D) !void {
        try self.readMix(a, y, null, &.{}, &.{}, &.{});
    }

    pub fn wideReadBwd(self: Ops, a: Read, dy: F, dx: D, dl: D, dw: D) !void {
        try self.readMix(a, &.{}, dy, dx, dl, dw);
    }

    fn readMix(self: Ops, a: Read, y: D, dy: ?F, dx: D, dl: D, dw: D) !void {
        const d = a.weight.len;
        const s = a.logits.len;
        const t = try rows(a.x.len, d * s);
        if ((dy orelse y).len != t * d or !(a.eps > 0)) return error.InvalidShape;
        if (dy != null and (dx.len != a.x.len or dl.len != s or dw.len != d)) return error.InvalidShape;
        const m = try self.allocator.alloc(f32, if (self.force_cpu) d else 0);
        defer self.allocator.free(m);
        if (!self.force_cpu) return self.run("wide_read", t, .{ d, s, bits(a.eps), @intFromBool(a.bf16), @intFromBool(dy != null) }, .{
            .x = input(a.x),
            .l = input(a.logits),
            .w = input(a.weight),
            .mix = Arg{ .scratch = t * d * @sizeOf(f32), .clear = false },
            .y = overwrite(y),
            .dy = input(dy orelse &.{}),
            .dx = overwrite(dx),
            .dl = output(dl),
            .dw = output(dw),
        },
            \\uint D=p[0],S=p[1],B=p[3],o=id*D;
            \\float ss=0,dp=0;
            \\float3 sums=0;
            \\for(uint i=0;i<D;i++){
            \\    float v=0;
            \\    for(uint j=0;j<S;j++) v=fma(sig(l[j]),x[(id*S+j)*D+i],v);
            \\    v=bf(v,B); mix[o+i]=v; ss+=v*v;
            \\    if(p[4]) dp+=v*dy[o+i]*bf(w[i],B);
            \\}
            \\float r=1.f/precise::sqrt(ss/D+as_type<float>(p[2]));
            \\for(uint i=0;i<D;i++){
            \\    float v=mix[o+i];
            \\    if(!p[4]) {y[o+i]=bf(v*r*bf(w[i],B),B);continue;}
            \\    add(dw+i,dy[o+i]*v*r);
            \\    float g=r*(dy[o+i]*bf(w[i],B)-v*r*r*dp/D);
            \\    for(uint j=0;j<S;j++){
            \\        uint k=(id*S+j)*D+i;float a=sig(l[j]);
            \\        dx[k]=a*g;
            \\        float z=g*x[k]*a*(1.f-a);
            \\        if(S==3) sums[j]+=z; else add(dl+j,z);
            \\    }
            \\}
            \\if(p[4] && S==3) for(uint j=0;j<3;j++) add(dl+j,sums[j]);
        );
        zero(.{ dl, dw });
        for (0..t) |row| {
            @memset(m, 0);
            for (a.logits, 0..) |l, j| for (m, a.x[(row * s + j) * d ..][0..d]) |*v, x| {
                v.* = @mulAdd(f32, sig(l), x, v.*);
            };
            var dp: f32 = 0;
            for (m, a.weight, 0..) |*v, w, i| {
                v.* = bf(v.*, a.bf16);
                if (dy) |g| dp += v.* * g[row * d + i] * bf(w, a.bf16);
            }
            const r = 1 / @sqrt(dot(m, m) / fl(d) + a.eps);
            for (m, a.weight, 0..) |v, w, i| {
                const o = row * d + i;
                if (dy) |g| {
                    dw[i] += g[o] * v * r;
                    const grad = r * (g[o] * bf(w, a.bf16) - v * r * r * dp / fl(d));
                    for (a.logits, 0..) |l, j| {
                        const k = (row * s + j) * d + i;
                        const gate = sig(l);
                        dx[k] = gate * grad;
                        dl[j] += grad * a.x[k] * gate * (1 - gate);
                    }
                } else y[o] = bf(v * r * bf(w, a.bf16), a.bf16);
            }
        }
    }

    pub fn wideWriteFwd(self: Ops, a: Write, y: D) !void {
        try self.writeMix(a, y, null, &.{}, &.{}, &.{}, &.{});
    }

    pub fn wideWriteBwd(self: Ops, a: Write, dz: F, dx: D, dy: D, dw: D, dr: D) !void {
        try self.writeMix(a, &.{}, dz, dx, dy, dw, dr);
    }

    fn writeMix(self: Ops, a: Write, z: D, dz: ?F, dx: D, dy: D, dw: D, dr: D) !void {
        const s = a.write.len;
        if (s == 0 or a.retention.len != s or a.x.len != a.y.len * s or (dz orelse z).len != a.x.len) return error.InvalidShape;
        if (dz != null and (dx.len != a.x.len or dy.len != a.y.len or dw.len != s or dr.len != s)) return error.InvalidShape;
        const d = a.dim;
        _ = try rows(a.y.len, d);
        if (!self.force_cpu) return self.run("wide_write", a.y.len, .{ d, s, bits(a.max_forget), @intFromBool(dz != null) }, .{
            .x = input(a.x),
            .y = input(a.y),
            .w = input(a.write),
            .r = input(a.retention),
            .z = overwrite(z),
            .dz = input(dz orelse &.{}),
            .dx = overwrite(dx),
            .dy = overwrite(dy),
            .dw = output(dw),
            .dr = output(dr),
        },
            \\float mf=as_type<float>(p[2]),sum=0;
            \\for(uint j=0;j<p[1];j++){
            \\    uint k=(id/p[0]*p[1]+j)*p[0]+id%p[0];
            \\    float a=sig(w[j]),b=sig(-r[j]),keep=fma(-mf,b,1.f);
            \\    if(!p[3]) z[k]=fma(y[id],2.f*a,x[k]*keep);
            \\    else {
            \\        dx[k]=dz[k]*keep;sum+=dz[k]*2.f*a;
            \\        float gw=simd_sum(dz[k]*y[id]*2.f*a*(1.f-a));
            \\        float gr=simd_sum(dz[k]*x[k]*mf*b*(1.f-b));
            \\        if(id%32==0){add(dw+j,gw);add(dr+j,gr);}
            \\    }
            \\}
            \\if(p[3]) dy[id]=sum;
        );
        zero(.{ dy, dw, dr });
        for (a.y, 0..) |u, i| for (a.write, a.retention, 0..) |l, r, j| {
            const k = (i / d * s + j) * d + i % d;
            const w = sig(l);
            const b = sig(-r);
            const keep = @mulAdd(f32, -a.max_forget, b, 1);
            if (dz) |g| {
                dx[k] = g[k] * keep;
                dy[i] += g[k] * 2 * w;
                dw[j] += g[k] * u * 2 * w * (1 - w);
                dr[j] += g[k] * a.x[k] * a.max_forget * b * (1 - b);
            } else z[k] = @mulAdd(f32, u, 2 * w, a.x[k] * keep);
        };
    }

    /// Input [T,C], weights [C,4] in oldest-to-current order, zero left padding.
    pub fn gdpConvFwd(self: Ops, x: F, w: F, y: D) !void {
        try self.conv(x, w, y, null, &.{}, &.{});
    }

    pub fn gdpConvBwd(self: Ops, x: F, w: F, dy: F, dx: D, dw: D) !void {
        try self.conv(x, w, &.{}, dy, dx, dw);
    }

    fn conv(self: Ops, x: F, w: F, y: D, dy: ?F, dx: D, dw: D) !void {
        const c = try rows(w.len, 4);
        const t = try rows(x.len, c);
        if ((dy orelse y).len != x.len or (dy != null and (dx.len != x.len or dw.len != w.len))) return error.InvalidShape;
        if (!self.force_cpu) return self.run("gdp_conv", c, .{ c, t, @intFromBool(dy != null) }, .{
            .x = input(x),
            .w = input(w),
            .y = overwrite(y),
            .dy = input(dy orelse &.{}),
            .dx = output(dx),
            .dw = output(dw),
        },
            \\for(uint t=0;t<p[1];t++){
            \\    uint i=t*p[0]+id;
            \\    float v=0;
            \\    for(uint j=min(t,3u);;j--){
            \\        v=fma(x[i-j*p[0]],w[4*id+3-j],v);
            \\        if(!j) break;
            \\    }
            \\    if(!p[2]) y[i]=silu(v);
            \\    else for(uint j=0;j<=min(t,3u);j++){
            \\        float g=dy[i]*dsilu(v);
            \\        dx[i-j*p[0]]+=g*w[4*id+3-j];
            \\        dw[4*id+3-j]+=g*x[i-j*p[0]];
            \\    }
            \\}
        );
        zero(.{ dx, dw });
        for (0..t) |r| for (0..c) |ch| {
            const i = r * c + ch;
            var z: f32 = 0;
            for (3 -| r..4) |j| z = @mulAdd(f32, x[i - (3 - j) * c], w[4 * ch + j], z);
            if (dy) |g| {
                const grad = g[i] * dsilu(z);
                for (3 -| r..4) |j| {
                    dx[i - (3 - j) * c] += grad * w[4 * ch + j];
                    dw[4 * ch + j] += grad * x[i - (3 - j) * c];
                }
            } else y[i] = silu(z);
        };
    }

    pub fn gdpNormGateFwd(self: Ops, a: NormGate, y: D) !void {
        try self.normGate(a, y, null, &.{}, &.{}, &.{});
    }

    pub fn gdpNormGateBwd(self: Ops, a: NormGate, dy: F, dx: D, dg: D, dw: D) !void {
        try self.normGate(a, &.{}, dy, dx, dg, dw);
    }

    fn normGate(self: Ops, a: NormGate, y: D, dy: ?F, dx: D, dg: D, dw: D) !void {
        const d = a.dim;
        const n = try rows(a.x.len, d);
        const h = try rows(a.weight.len, d);
        if (n % h != 0 or a.gate.len != a.x.len or (dy orelse y).len != a.x.len or !(a.eps > 0)) return error.InvalidShape;
        if (dy != null and (dx.len != a.x.len or dg.len != a.x.len or dw.len != a.weight.len)) return error.InvalidShape;
        const before = a.norm_before_gate;
        if (!self.force_cpu) return self.run("gdp_gate", n, .{ d, h, bits(a.eps), @intFromBool(before), @intFromBool(dy != null) }, .{
            .x = input(a.x),
            .g = input(a.gate),
            .w = input(a.weight),
            .y = output(y),
            .dy = input(dy orelse &.{}),
            .dx = output(dx),
            .dg = output(dg),
            .dw = output(dw),
        },
            \\uint D=p[0];bool pre=p[3];
            \\float ss=0,dp=0;
            \\for(uint j=0;j<D;j++){
            \\    uint i=id*D+j,k=id%p[1]*D+j;
            \\    float a=silu(g[i]),v=pre?x[i]:x[i]*a;
            \\    ss+=v*v;
            \\    if(p[4]) dp+=v*dy[i]*w[k]*(pre?a:1.f);
            \\}
            \\float r=1.f/precise::sqrt(ss/D+as_type<float>(p[2]));
            \\for(uint j=0;j<D;j++){
            \\    uint i=id*D+j,k=id%p[1]*D+j;
            \\    float a=silu(g[i]),v=pre?x[i]:x[i]*a;
            \\    if(!p[4]) y[i]=v*r*w[k]*(pre?a:1.f);
            \\    else {
            \\        float b=dy[i]*w[k],z=r*(b*(pre?a:1.f)-v*r*r*dp/D);
            \\        dx[i]=pre?z:z*a;
            \\        dg[i]=(pre?b*r:z)*x[i]*dsilu(g[i]);
            \\        add(dw+k,dy[i]*v*r*(pre?a:1.f));
            \\    }
            \\}
        );
        @memset(dw, 0);
        for (0..n) |row| {
            var ss: f32 = 0;
            var dp: f32 = 0;
            for (0..d) |j| {
                const i = row * d + j;
                const v = if (before) a.x[i] else a.x[i] * silu(a.gate[i]);
                ss += v * v;
                if (dy) |g| dp += v * g[i] * a.weight[row % h * d + j] * (if (before) silu(a.gate[i]) else 1);
            }
            const r = 1 / @sqrt(ss / fl(d) + a.eps);
            for (0..d) |j| {
                const i = row * d + j;
                const k = row % h * d + j;
                const u = silu(a.gate[i]);
                const v = if (before) a.x[i] else a.x[i] * u;
                const post = if (before) u else 1;
                if (dy) |g| {
                    const b = g[i] * a.weight[k];
                    const z = r * (b * post - v * r * r * dp / fl(d));
                    dx[i] = if (before) z else z * u;
                    dg[i] = (if (before) b * r else z) * a.x[i] * dsilu(a.gate[i]);
                    dw[k] += g[i] * v * r * post;
                } else y[i] = v * r * a.weight[k] * post;
            }
        }
    }

    pub fn cappedSqReluFwd(self: Ops, x: F, y: D) !void {
        try self.activation(x, y, null, .hard);
    }

    pub fn cappedSqReluBwd(self: Ops, x: F, dy: F, dx: D) !void {
        try self.activation(x, dx, dy, .hard);
    }
    pub const Cap = enum(u32) { hard, dense, routed };
    /// Dense and routed use the checkpoint tanh cap. A cotangent selects backward.
    pub fn activation(self: Ops, x: F, y: D, dy: ?F, mode: Cap) !void {
        if (x.len == 0 or x.len != y.len or (dy orelse x).len != x.len) return error.InvalidShape;
        if (!self.force_cpu) return self.run("m5_activation", x.len, .{ @backingInt(mode), @intFromBool(dy != null) }, .{
            .x = input(x),
            .y = overwrite(y),
            .dy = input(dy orelse &.{}),
        },
            \\float v=x[id],t=precise::tanh(bf(v,1)/16.f);
            \\float a=p[0]?max(0.f,bf(16.f*t,p[0]==2)):clamp(v,0.f,16.f);
            \\float slope=p[0]?1.f-t*t:float(v>0 && v<16);
            \\y[id]=p[1]?dy[id]*2.f*a*slope:bf(a*a,p[0]);
        );
        for (x, y, 0..) |v, *o, i| {
            const t = if (mode == .hard) 0 else std.math.tanh(bf(v, true) / 16);
            const a = if (mode == .hard) std.math.clamp(v, 0, 16) else @max(0, bf(16 * t, mode == .routed));
            const slope: f32 = if (mode != .hard) 1 - t * t else if (v > 0 and v < 16) 1 else 0;
            o.* = if (dy) |g| g[i] * 2 * a * slope else bf(a * a, mode != .hard);
        }
    }

    /// tape [T,H,V,K] belongs to the caller and must survive through backward.
    pub fn gdpRecurrenceFwd(self: Ops, g: Gdp, y: D, tape: D) !void {
        try self.recurrence(g, y, tape, null, &.{}, null);
    }

    pub fn gdpRecurrenceBwd(self: Ops, g: Gdp, tape: F, dy: F, grad: GdpGrad) !void {
        try self.recurrence(g, &.{}, &.{}, dy, tape, grad);
    }

    // One independent state row per (head, value channel). Replay the short rank
    // sequence from the previous checkpoint instead of inverting a delta update.
    fn recurrence(self: Ops, g: Gdp, y: D, tape: D, dy: ?F, saved: F, grad: ?GdpGrad) !void {
        const h = g.a_log.len;
        const t = try rows(g.decay.len, h);
        const d = g.dk;
        const r = g.rank;
        const v = g.dv;
        if (d == 0 or d > 128 or r == 0 or r > 3 or v == 0 or g.dt_bias.len != h or g.q.len != t * h * d or g.k.len != g.q.len * r or
            g.v.len != t * h * r * v or g.beta.len != t * h * r or (dy orelse y).len != t * h * v or (if (grad != null) saved.len else tape.len) != g.tapeLen()) return error.InvalidShape;
        const b = grad orelse GdpGrad{ .q = &.{}, .k = &.{}, .v = &.{}, .beta = &.{}, .decay = &.{}, .a_log = &.{}, .dt_bias = &.{} };
        if (grad != null) inline for (@typeInfo(GdpGrad).@"struct".field_names) |field| {
            if (@field(b, field).len != @field(g, field).len) return error.InvalidShape;
        };
        const params = .{ t, h, d, v, r, bits(g.lower_bound), @intFromBool(grad != null) };
        const args = .{ .q = input(g.q), .k = input(g.k), .v = input(g.v), .beta = input(g.beta), .decay = input(g.decay), .a = input(g.a_log), .bias = input(g.dt_bias), .state = if (grad == null) overwrite(tape) else input(saved), .y = output(y), .dy = input(dy orelse &.{}), .dq = output(b.q), .dk = output(b.k), .dv = output(b.v), .db = output(b.beta), .dd = output(b.decay), .da = output(b.a_log), .di = output(b.dt_bias) };
        if (!self.force_cpu and d == 128) return self.run("gdp_simd", h * v * 32, params, args,
            \\if(p[2]==128){
            \\    uint T=p[0],H=p[1],V=p[3],R=p[4],h=id/32/V,l=id/32%V,lane=id%32;
            \\    float limit=as_type<float>(p[5]);
            \\    float4 ds=0,prev=0;
            \\    for(uint step=0;step<T;step++){
            \\        uint t=p[6]?T-1-step:step,j=t*H+h,o=j*V+l;
            \\        uint base=o*32+lane;
            \\        float u=decay[j]+bias[h],aexp=precise::exp(a[h]);
            \\        float logd=-aexp*(u>20.f?u:precise::log(1.f+precise::exp(u)));
            \\        float f=precise::exp(max(limit,logd));
            \\        float4 s[4],key[3];
            \\        float delta[3],res[3],kn[3];
            \\        if(p[6]) prev=t?((device float4*)state)[base-H*V*32]:float4(0);
            \\        s[0]=prev*f;
            \\        float4 qr=((device float4*)q)[j*32+lane];
            \\        float qn=0.08838834764831845f/precise::sqrt(simd_sum(dot(qr,qr))+1e-6f);
            \\        for(uint m=0;m<R;m++){
            \\            uint z=j*R+m;
            \\            float4 raw=((device float4*)k)[z*32+lane];
            \\            kn[m]=1.f/precise::sqrt(simd_sum(dot(raw,raw))+1e-6f);
            \\            key[m]=raw*kn[m];
            \\            res[m]=v[z*V+l]-simd_sum(dot(key[m],s[m]));
            \\            delta[m]=sig(beta[z])*res[m];
            \\            s[m+1]=s[m]+delta[m]*key[m];
            \\        }
            \\        prev=s[R];
            \\        float outv=simd_sum(dot(prev,qr*qn));
            \\        if(!p[6]){
            \\            ((device float4*)state)[base]=prev;
            \\            if(!lane) y[o]=outv;
            \\            continue;
            \\        }
            \\        ds+=dy[o]*(qr*qn);
            \\        float4 grad=dy[o]*qn*(prev-qr*qn*128.f*outv);
            \\        for(uint i=0;i<4;i++) add(dq+j*128+lane*4+i,grad[i]);
            \\        for(uint m=R;m-->0;){
            \\            uint z=j*R+m;
            \\            float b=sig(beta[z]),dv0=b*simd_sum(dot(ds,key[m]));
            \\            if(!lane){
            \\                dv[z*V+l]=dv0;
            \\                add(db+z,dv0*(1.f-b)*res[m]);
            \\            }
            \\            float4 g=delta[m]*ds-dv0*s[m];
            \\            g=kn[m]*(g-key[m]*simd_sum(dot(key[m],g)));
            \\            for(uint i=0;i<4;i++) add(dk+z*128+lane*4+i,g[i]);
            \\            ds-=dv0*key[m];
            \\        }
            \\        float df=simd_sum(dot(ds,s[0]));
            \\        ds*=f;
            \\        if(!lane && logd>limit){
            \\            float du=-df*aexp*(u>20.f?1.f:sig(u));
            \\            add(da+h,df*logd);add(dd+j,du);add(di+h,du);
            \\        }
            \\    }
            \\    return;
            \\}
        );
        if (!self.force_cpu) return self.run("gdp_step", h * v, params, args,
            \\uint T=p[0],H=p[1],D=p[2],V=p[3],R=p[4],h=id/V,l=id%V;
            \\float limit=as_type<float>(p[5]),ds[128]={},s[4][128],key[128],delta[3],res[3],kn[3];
            \\for(uint step=0;step<T;step++){
            \\    uint t=p[6]?T-1-step:step,j=t*H+h,o=j*V+l;
            \\    size_t base=size_t(o)*D;
            \\    float u=decay[j]+bias[h],aexp=precise::exp(a[h]);
            \\    float logd=-aexp*(u>20.f?u:precise::log(1.f+precise::exp(u)));
            \\    float f=precise::exp(max(limit,logd)),ss=0;
            \\    for(uint i=0;i<D;i++){
            \\        s[0][i]=t?state[base-H*V*D+i]*f:0.f;
            \\        ss+=q[j*D+i]*q[j*D+i];
            \\    }
            \\    float qn=(1.f/precise::sqrt(float(D)))/precise::sqrt(ss+1e-6f);
            \\    for(uint m=0;m<R;m++){
            \\        uint z=j*R+m;float kk=0,dp=0;
            \\        for(uint i=0;i<D;i++) kk+=k[z*D+i]*k[z*D+i];
            \\        kn[m]=1.f/precise::sqrt(kk+1e-6f);
            \\        for(uint i=0;i<D;i++){
            \\            key[i]=k[z*D+i]*kn[m];
            \\            dp+=key[i]*s[m][i];
            \\        }
            \\        res[m]=v[z*V+l]-dp;
            \\        delta[m]=sig(beta[z])*res[m];
            \\        for(uint i=0;i<D;i++) s[m+1][i]=s[m][i]+delta[m]*key[i];
            \\    }
            \\    float outv=0;
            \\    for(uint i=0;i<D;i++){
            \\        float qi=q[j*D+i]*qn;
            \\        outv+=s[R][i]*qi;
            \\        if(!p[6]) state[base+i]=s[R][i];
            \\        else ds[i]+=dy[o]*qi;
            \\    }
            \\    if(!p[6]){y[o]=outv;continue;}
            \\    for(uint i=0;i<D;i++) add(dq+j*D+i,dy[o]*qn*(s[R][i]-q[j*D+i]*qn*D*outv));
            \\    for(uint m=R;m-->0;){
            \\        uint z=j*R+m;float ddlt=0,proj=0;
            \\        for(uint i=0;i<D;i++){
            \\            key[i]=k[z*D+i]*kn[m];
            \\            ddlt+=ds[i]*key[i];
            \\        }
            \\        float b=sig(beta[z]),dv0=b*ddlt;
            \\        dv[z*V+l]=dv0;
            \\        add(db+z,dv0*(1.f-b)*res[m]);
            \\        for(uint i=0;i<D;i++) proj+=key[i]*(delta[m]*ds[i]-dv0*s[m][i]);
            \\        for(uint i=0;i<D;i++){
            \\            add(dk+z*D+i,kn[m]*(delta[m]*ds[i]-dv0*s[m][i]-key[i]*proj));
            \\            ds[i]-=dv0*key[i];
            \\        }
            \\    }
            \\    float df=0;
            \\    for(uint i=0;i<D;i++){df+=ds[i]*s[0][i];ds[i]*=f;}
            \\    if(logd>limit){
            \\        float du=-df*aexp*(u>20.f?1.f:sig(u));
            \\        add(da+h,df*logd);add(dd+j,du);add(di+h,du);
            \\    }
            \\}
        );
        zero(.{ b.q, b.k, b.v, b.beta, b.decay, b.a_log, b.dt_bias });
        const states: F = if (grad == null) tape else saved;
        for (0..h) |head| for (0..v) |lane| {
            var adj: [128]f32 = @splat(0);
            const ds = adj[0..d];
            for (0..t) |step| {
                const row = if (grad == null) step else t - 1 - step;
                const j = row * h + head;
                const o = j * v + lane;
                const u = g.decay[j] + g.dt_bias[head];
                const a = @exp(g.a_log[head]);
                const logd = -a * (if (u > 20) u else @log(1 + @exp(u)));
                const f = @exp(@max(g.lower_bound, logd));
                var s: [4][128]f32 = undefined;
                for (0..d) |i| s[0][i] = if (row == 0) 0 else states[(o - h * v) * d + i] * f;
                var keys: [3][128]f32 = undefined;
                var kn: [3]f32 = undefined;
                var res: [3]f32 = undefined;
                var delta: [3]f32 = undefined;
                for (0..r) |m| {
                    const z = j * r + m;
                    const raw = g.k[z * d ..][0..d];
                    kn[m] = 1 / @sqrt(dot(raw, raw) + 1e-6);
                    const key = keys[m][0..d];
                    for (key, raw) |*w, x| w.* = x * kn[m];
                    res[m] = g.v[z * v + lane] - dot(s[m][0..d], key);
                    delta[m] = sig(g.beta[z]) * res[m];
                    for (key, 0..) |w, i| s[m + 1][i] = s[m][i] + delta[m] * w;
                }
                const q = g.q[j * d ..][0..d];
                const qn = (1 / @sqrt(fl(d))) / @sqrt(dot(q, q) + 1e-6);
                var out: f32 = 0;
                for (q, 0..) |x, i| out += s[r][i] * (qn * x);
                if (dy == null) {
                    @memcpy(tape[o * d ..][0..d], s[r][0..d]);
                    y[o] = out;
                    continue;
                }
                for (q, 0..) |x, i| {
                    ds[i] += dy.?[o] * (qn * x);
                    b.q[j * d + i] += dy.?[o] * qn * (s[r][i] - x * qn * fl(d) * out);
                }
                var m = r;
                while (m > 0) {
                    m -= 1;
                    const z = j * r + m;
                    const key = keys[m][0..d];
                    const beta = sig(g.beta[z]);
                    const dv = beta * dot(ds, key);
                    b.v[z * v + lane] = dv;
                    b.beta[z] += dv * (1 - beta) * res[m];
                    var proj: f32 = 0;
                    for (key, 0..) |w, i| proj += w * (delta[m] * ds[i] - dv * s[m][i]);
                    for (key, 0..) |w, i| {
                        b.k[z * d + i] += kn[m] * (delta[m] * ds[i] - dv * s[m][i] - w * proj);
                        ds[i] -= dv * w;
                    }
                }
                if (logd > g.lower_bound) {
                    const df = dot(ds, s[0][0..d]);
                    const du = -df * a * (if (u > 20) @as(f32, 1) else sig(u));
                    b.a_log[head] += df * logd;
                    b.decay[j] += du;
                    b.dt_bias[head] += du;
                }
                for (ds) |*x| x.* *= f;
            }
        };
    }

    /// Detached selection. Keys are returned in causal order, with UINT_MAX padding.
    /// Metal scores bounded tiles. Host heap selection prefers lower key ids on ties.
    pub fn dsaIndexerTopKFwd(self: Ops, a: Index, ids: []u32) !void {
        const d = a.dim;
        const t = try rows(a.k.len, d);
        const h = try rows(a.q.len, a.k.len);
        const n = a.top_k;
        if (n == 0 or ids.len != t * n or a.weights.len != t * h or t > std.math.maxInt(u32)) return error.InvalidShape;
        @memset(ids, std.math.maxInt(u32));
        for (0..@min(n, t)) |i| for (0..i + 1) |j| {
            ids[i * n + j] = @intCast(j);
        };
        if (t <= n) return;
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const q = if (a.fp8) try fp8Blocks(alloc, a.q, d, 1e-10) else a.q;
        const k = if (a.fp8) try fp8Blocks(alloc, a.k, d, 1e-10) else a.k;
        const scale: f32 = if (a.fp8) 1 / @sqrt(fl(h * d)) else 1;
        const batch = @min(t - n, @max(1, (32 * 1024 * 1024) / t));
        const scores = try alloc.alloc(f32, batch * t);
        var start = n;
        while (start < t) : (start += batch) {
            const count = @min(batch, t - start);
            const s = scores[0 .. count * t];
            if (!self.force_cpu) {
                try self.run("m5_index", s.len, .{ t, h, d, start, bits(scale), @intFromBool(a.fp8) }, .{
                    .q = input(q[start * h * d ..][0 .. count * h * d]),
                    .k = input(k),
                    .w = input(a.weights[start * h ..][0 .. count * h]),
                    .scores = output(s),
                },
                    \\uint j=id%p[0],r=id/p[0],D=p[2];
                    \\if(j>p[3]+r) return;
                    \\float sum=0;
                    \\for(uint i=r*p[1];i<(r+1)*p[1];i++){
                    \\    float dp=0;
                    \\    for(uint l=0;l<D;l++) dp+=q[i*D+l]*k[j*D+l];
                    \\    sum+=bf(w[i],p[5])*as_type<float>(p[4])*max(0.f,dp);
                    \\}
                    \\scores[id]=sum;
                );
            }
            for (start..start + count, 0..) |i, r| {
                const line = s[r * t ..][0 .. i + 1];
                if (self.force_cpu) for (line, 0..) |*score, j| {
                    score.* = 0;
                    for (i * h..i * h + h) |l| {
                        const dp = dot(q[l * d ..][0..d], k[j * d ..][0..d]);
                        score.* += bf(a.weights[l], a.fp8) * scale * @max(0, dp);
                    }
                };
                const picks = ids[i * n ..][0..n];
                for (picks, 0..) |*id, j| id.* = @intCast(j);
                var root = n / 2;
                while (root > 0) {
                    root -= 1;
                    sift(line, picks, root);
                }
                for (n..i + 1) |j| if (line[j] > line[picks[0]]) {
                    picks[0] = @intCast(j);
                    sift(line, picks, 0);
                };
                std.mem.sort(u32, picks, {}, std.sort.asc(u32));
            }
        }
    }

    fn worse(s: F, i: u32, j: u32) bool {
        return s[i] < s[j] or (s[i] == s[j] and i > j);
    }

    fn sift(s: F, a: []u32, start: usize) void {
        var i = start;
        while (2 * i + 1 < a.len) {
            var j = 2 * i + 1;
            if (j + 1 < a.len and worse(s, a[j + 1], a[j])) j += 1;
            if (!worse(s, a[j], a[i])) break;
            std.mem.swap(u32, &a[i], &a[j]);
            i = j;
        }
    }

    fn fp8Blocks(alloc: std.mem.Allocator, x: F, d: usize, floor: f32) !F {
        const result = try alloc.alloc(f32, x.len);
        var i: usize = 0;
        while (i < x.len) : (i += d) {
            var peak: f32 = floor;
            for (x[i..][0..d]) |v| peak = @max(peak, @abs(bf(v, true)));
            const scale: f32 = @bitCast((bits(peak / 448) + 0x7fffff) & 0x7f800000);
            for (x[i..][0..d], result[i..][0..d]) |v, *o| {
                const a = if (scale == 0) 0 else bf(v, true) / scale;
                const b = bits(@abs(a));
                const m = if (b < 121 << 23) bits(@abs(a) + 16384) & 127 else @min(126, ((b + 0x7ffff + ((b >> 20) & 1)) >> 20) - 960);
                const val: f32 = if (m < 8) fl(m) / 512 else @bitCast((m + 960) << 20);
                o.* = if (a < 0) -val * scale else val * scale;
            }
        }
        return result;
    }

    fn stored(alloc: std.mem.Allocator, x: F, storage: Storage) !F {
        switch (storage) {
            .fp32 => return x,
            .fp8_kv => return fp8Blocks(alloc, x, 128, 0),
            .bf16 => {
                const out = try alloc.alloc(f32, x.len);
                for (out, x) |*p, z| p.* = bf(z, true);
                return out;
            },
        }
    }

    fn rotate(self: Ops, x: F, y: D, h: usize, d: usize, c: F, s: F, inverse: bool) !void {
        const rd = c.len / (x.len / d / h);
        if (!self.force_cpu) return self.run("m5_rope", x.len / d, .{ d, h, rd, @intFromBool(inverse) }, .{
            .x = input(x),
            .y = output(y),
            .c = input(c),
            .s = input(s),
        },
            \\uint i=id*p[0],start=i+p[0]-2*p[2];
            \\for(;i<start;i++) y[i]=x[i];
            \\for(uint j=0;j<p[2];j++,i+=2){
            \\    uint k=id/p[1]*p[2]+j;
            \\    float sn=p[3]?-s[k]:s[k];
            \\    y[i]=x[i]*c[k]-x[i+1]*sn;
            \\    y[i+1]=x[i]*sn+x[i+1]*c[k];
            \\}
        );
        for (0..x.len / d) |row| {
            const off = row * d + d - 2 * rd;
            if (x.ptr != y.ptr) @memcpy(y[row * d .. off], x[row * d .. off]);
            for (0..rd) |j| {
                const i = off + 2 * j;
                const k = row / h * rd + j;
                const sn = if (inverse) -s[k] else s[k];
                const a = x[i];
                y[i] = a * c[k] - x[i + 1] * sn;
                y[i + 1] = a * sn + x[i + 1] * c[k];
            }
        }
    }

    pub fn dsaSparseMqaFwd(self: Ops, a: Mqa, y: D) !void {
        try self.attend(a, y, null, &.{}, &.{}, &.{});
    }

    pub fn dsaSparseMqaBwd(self: Ops, a: Mqa, dy: F, dq: D, dk: D, dv: D) !void {
        try self.attend(a, &.{}, dy, dq, dk, dv);
    }

    fn attend(self: Ops, a: Mqa, y: D, dy: ?F, dq: D, dk: D, dv: D) !void {
        const d = a.dim;
        const t = try rows(a.k.len, d);
        const h = try rows(a.q.len, a.k.len);
        const n = a.top_k;
        if (a.v.len != a.k.len or n == 0 or a.indices.len != t * n or a.cos.len != a.sin.len or a.cos.len % t != 0 or
            a.cos.len / t > d / 2 or (dy orelse y).len != a.q.len) return error.InvalidShape;
        if (dy != null and (dq.len != a.q.len or dk.len != a.k.len or dv.len != a.v.len)) return error.InvalidShape;
        for (0..t) |i| for (a.indices[i * n ..][0..@min(n, i + 1)]) |j| {
            if (j > i) return error.InvalidSelection;
        };
        const rope = a.cos.len > 0;
        const qr = try self.allocator.alloc(f32, if (rope) a.q.len else 0);
        defer self.allocator.free(qr);
        const kr = try self.allocator.alloc(f32, if (rope) a.k.len else 0);
        defer self.allocator.free(kr);
        if (rope) {
            try self.rotate(a.q, qr, h, d, a.cos, a.sin, false);
            try self.rotate(a.k, kr, 1, d, a.cos, a.sin, false);
        }
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const storage = a.storage;
        if (storage == .fp8_kv and d % 128 != 0) return error.InvalidShape;
        const q = try stored(alloc, if (rope) qr else a.q, if (storage == .fp32) .fp32 else .bf16);
        const k = try stored(alloc, if (rope) kr else a.k, storage);
        const v = try stored(alloc, a.v, storage);
        const scale = 1 / @sqrt(fl(d));
        if (!self.force_cpu and !rope and t * h <= (128 << 20) / t and t <= 4 * n) {
            return attentionGpu(self, a, q, k, v, y, dy, dq, dk, dv);
        }
        if (!self.force_cpu) {
            try self.run("m5_attend", t * h, .{ h, d, n, bits(scale), @intFromBool(dy != null), @intFromBool(storage != .fp32) }, .{
                .q = input(q),
                .k = input(k),
                .v = input(v),
                .u_idx = input(a.indices),
                .y = output(y),
                .dy = input(dy orelse &.{}),
                .dq = output(dq),
                .dk = output(dk),
                .dv = output(dv),
            },
                \\uint t=id/p[0],D=p[1],n=p[2],o=id*D;
                \\float scale=as_type<float>(p[3]),peak=-INFINITY,sum=0,mean=0;
                \\for(uint j=0;j<min(n,t+1);j++){
                \\    uint b=u_idx[t*n+j]*D;
                \\    float z=0,dp=0;
                \\    for(uint l=0;l<D;l++){
                \\        z+=q[o+l]*k[b+l];
                \\        if(p[4]) dp+=dy[o+l]*v[b+l];
                \\    }
                \\    z*=scale;
                \\    float m=max(peak,z),old=precise::exp(peak-m),w=precise::exp(z-m);
                \\    sum=sum*old+w;
                \\    if(p[4]) mean=mean*old+w*dp;
                \\    else for(uint l=0;l<D;l++) y[o+l]=y[o+l]*old+w*v[b+l];
                \\    peak=m;
                \\}
                \\if(!p[4]){
                \\    for(uint l=0;l<D;l++) y[o+l]=bf(y[o+l]/sum,p[5]);
                \\    return;
                \\}
                \\for(uint j=0;j<min(n,t+1);j++){
                \\    uint b=u_idx[t*n+j]*D;
                \\    float z=0,dp=0;
                \\    for(uint l=0;l<D;l++){z+=q[o+l]*k[b+l];dp+=dy[o+l]*v[b+l];}
                \\    float w=precise::exp(z*scale-peak)/sum,g=w*(dp-mean/sum)*scale;
                \\    for(uint l=0;l<D;l++){
                \\        dq[o+l]+=g*k[b+l];
                \\        add(dk+b+l,g*q[o+l]);add(dv+b+l,w*dy[o+l]);
                \\    }
                \\}
            );
        } else {
            zero(.{ y, dq, dk, dv });
            const scores = try self.allocator.alloc(f32, @min(n, t));
            defer self.allocator.free(scores);
            for (0..t * h) |row| {
                const i = row / h;
                const o = row * d;
                const picks = a.indices[i * n ..][0..@min(n, i + 1)];
                const weights = scores[0..picks.len];
                var peak: f32 = -inf;
                var sum: f32 = 0;
                var mean: f32 = 0;
                for (picks, weights) |j, *w| {
                    w.* = dot(q[o..][0..d], k[j * d ..][0..d]) * scale;
                    const next = @max(peak, w.*);
                    const old = if (sum > 0) @exp(peak - next) else 0;
                    const prob = @exp(w.* - next);
                    sum = sum * old + prob;
                    peak = next;
                    if (dy) |g| {
                        mean = mean * old + prob * dot(g[o..][0..d], v[j * d ..][0..d]);
                    } else {
                        for (0..d) |l| y[o + l] = y[o + l] * old + prob * v[j * d + l];
                    }
                }
                if (dy) |g| {
                    for (picks, weights) |j, w| {
                        const b = j * d;
                        const prob = @exp(w - peak) / sum;
                        const grad = prob * (dot(g[o..][0..d], v[b..][0..d]) - mean / sum) * scale;
                        for (0..d) |l| {
                            dq[o + l] += grad * k[b + l];
                            dk[b + l] += grad * q[o + l];
                            dv[b + l] += prob * g[o + l];
                        }
                    }
                } else {
                    for (y[o..][0..d]) |*out| out.* = bf(out.* / sum, storage != .fp32);
                }
            }
        }
        if (rope and dy != null) {
            try self.rotate(dq, dq, h, d, a.cos, a.sin, true);
            try self.rotate(dk, dk, 1, d, a.cos, a.sin, true);
        }
    }

    // A null sign vector selects FAST6's fixed SplitMix64 signs. For PAIR1
    // the post-transform value is also the local derivative w.r.t. the sign.
    fn transform(self: Ops, x: F, y: D, d: usize, signs: ?[]const f16, before: bool, factor: F, ds: D, round_bf: bool) !void {
        _ = self;
        @memset(ds, 0);
        var base: usize = 0;
        while (base < x.len) : (base += 128) {
            const block = y[base..][0..128];
            var sign: [128]f32 = undefined;
            for (block, &sign, 0..) |*v, *s, j| {
                const k = (base + j) % d;
                s.* = if (signs) |a| a[k] else smSign(k);
                v.* = if (before) x[base + j] * s.* else x[base + j];
            }
            var step: usize = 1;
            while (step < 128) : (step *= 2) for (0..128) |i| {
                if (i & step != 0) continue;
                const u = block[i];
                const v = block[i + step];
                block[i] = u + v;
                block[i + step] = u - v;
            };
            for (block, sign, 0..) |*v, s, i| {
                const z = v.* * fmt.HAD_SCALE;
                if (ds.len != 0) ds[(base + i) % d] += factor[base + i] * z;
                v.* = bf(if (before) z else z * s, round_bf);
            }
        }
    }

    fn smSign(k: usize) f32 {
        var z: u64 = k +% 0x9E3779B97F4A7C15;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return if ((z ^ (z >> 31)) & 1 != 0) -1 else 1;
    }

    pub fn pair1LinearFwd(self: Ops, w: Pair1, x: F, y: D) !void {
        try self.pair(w, x, y, null, &.{}, &.{}, &.{});
    }

    pub fn pair1LinearBwd(self: Ops, w: Pair1, x: F, dy: F, dx: D, d_svh: D, d_suh: D) !void {
        try self.pair(w, x, &.{}, dy, dx, d_svh, d_suh);
    }

    fn pair(self: Ops, w: Pair1, x: F, y: D, dy: ?F, dx: D, dsv: D, dsu: D) !void {
        const k = w.suh.len;
        const n = w.svh.len;
        const t = try rows(x.len, k);
        if (k % 128 != 0 or n == 0 or n % 128 != 0 or (dy orelse y).len != t * n or w.trellis_pm.len != (k / 16) * (n / 16) * w.n) return error.InvalidShape;
        if (dy != null and (dx.len != x.len or dsu.len != k or dsv.len != n)) return error.InvalidShape;
        if (fmt.pair1Pair(.{ .n = w.n }) == null) return error.InvalidRate;
        if (!self.force_cpu) return pairGpu(self, .{ .w = w, .du = dsu, .dv = dsv }, x, y, dy, dx);
        const a = try self.allocator.alloc(f32, x.len);
        defer self.allocator.free(a);
        const b = try self.allocator.alloc(f32, t * n);
        defer self.allocator.free(b);
        try self.transform(x, a, k, w.suh, true, &.{}, &.{}, false);
        try self.pairDot(w, a, b, false);
        if (dy) |g| {
            try self.transform(b, b, n, w.svh, false, g, dsv, false);
            try self.transform(g, b, n, w.svh, true, &.{}, &.{}, false);
            try self.pairDot(w, b, a, true);
            try self.transform(a, dx, k, w.suh, false, x, dsu, false);
        } else try self.transform(b, y, n, w.svh, false, &.{}, &.{}, false);
    }

    fn pairDot(self: Ops, w: Pair1, x: F, y: D, transpose: bool) !void {
        const k = w.suh.len;
        const n = w.svh.len;
        const rate = fmt.Rate{ .n = w.n };
        _ = self;
        @memset(y, 0);
        const t = x.len / (if (transpose) n else k);
        for (0..n / 16) |o| for (0..k / 16) |i| {
            const start = ((o / 2 * (k / 16) + i) * 2 + o % 2) * w.n;
            var tile: [256]u16 = undefined;
            fmt.decodeTile(w.trellis_pm[start..][0..w.n], rate, .{ .codebook = .pair1 }, &tile);
            for (tile, 0..) |v, j| {
                const a = i * 16 + j / 16;
                const b = o * 16 + j % 16;
                const weight = fmt.f16BitsToF32(v);
                for (0..t) |row| {
                    if (transpose) y[row * k + a] += x[row * n + b] * weight else y[row * n + b] += x[row * k + a] * weight;
                }
            }
        };
    }

    pub fn fast6G1LinearFwd(self: Ops, w: Fast6, x: F, y: D) !void {
        try w.validate();
        const t = try rows(x.len, w.dim);
        if (y.len != t * w.scales.len) return error.InvalidShape;
        if (!self.force_cpu) return linearGpu(self, w, x, y, null, null, null, false);
        const rot = try self.allocator.alloc(f32, x.len);
        defer self.allocator.free(rot);
        try self.transform(x, rot, w.dim, null, true, &.{}, &.{}, false);
        try self.fastDot(w, rot, y, .project, &.{}, &.{});
    }

    pub fn fast6G1LinearBwd(self: Ops, w: Fast6, x: F, dy: F, dx: D, d_scales: ?D) !void {
        try w.validate();
        const t = try rows(x.len, w.dim);
        if (dy.len != t * w.scales.len or dx.len != x.len) return error.InvalidShape;
        if (d_scales) |ds| if (ds.len != w.scales.len) return error.InvalidShape;
        if (!self.force_cpu) return linearGpu(self, w, x, dx, dy, d_scales, null, false);
        if (d_scales) |ds| {
            try self.transform(x, dx, w.dim, null, true, &.{}, &.{}, false);
            try self.fastDot(w, dx, ds, .scales, &.{}, dy);
        }
        try self.fastDot(w, dy, dx, .transpose, &.{}, &.{});
        try self.transform(dx, dx, w.dim, null, false, &.{}, &.{}, false);
    }

    /// BF16 output is represented as rounded F32. Invalid tokens gather zeros.
    pub fn fast6G1EmbedFwd(self: Ops, w: Fast6, ids: []const u32, y: D, bf16: bool) !void {
        try w.validate();
        if (ids.len == 0 or y.len != ids.len * w.dim) return error.InvalidShape;
        if (!self.force_cpu) return linearGpu(self, w, &.{}, y, null, null, ids, bf16);
        try self.fastDot(w, &.{}, y, .embed, ids, &.{});
        try self.transform(y, y, w.dim, null, false, &.{}, &.{}, bf16);
    }

    const Mode = enum(u32) { project, transpose, scales, embed };
    fn fastDot(self: Ops, w: Fast6, x: F, y: D, mode: Mode, ids: []const u32, dy: F) !void {
        const d = w.dim;
        const n = w.scales.len;
        _ = self;
        @memset(y, 0);
        if (mode == .embed) {
            for (ids, 0..) |j, i| {
                if (j >= n) continue;
                for (0..d / 128) |g| {
                    const block = decodeBlock(w, j, g);
                    for (block, y[i * d + 128 * g ..][0..128]) |v, *o| o.* = v * w.scales[j];
                }
            }
            return;
        }
        const t = if (mode == .transpose) y.len / d else x.len / d;
        for (0..t) |row| for (w.scales, 0..) |scale, j| {
            var dp: f32 = 0;
            for (0..d / 128) |g| {
                const block = decodeBlock(w, j, g);
                const base = row * d + 128 * g;
                if (mode == .transpose) {
                    const grad = x[row * n + j] * scale;
                    for (block, y[base..][0..128]) |v, *o| o.* += v * grad;
                } else for (block, x[base..][0..128]) |v, a| {
                    dp += v * a;
                }
            }
            if (mode == .project) y[row * n + j] = dp * scale;
            if (mode == .scales) y[j] += dp * dy[row * n + j];
        };
    }

    fn decodeBlock(w: Fast6, row: usize, g: usize) [128]f32 {
        const words: []align(1) const u32 = @ptrCast(w.words[row * w.stride() ..][0..w.stride()]);
        const meta: []align(1) const u16 = @ptrCast(words[24 * (w.dim / 128) ..]);
        const m = meta[g];
        const code = m >> 4;
        const block = words[g * 24 ..][0..24];
        var result: [128]f32 = undefined;
        for (0..8) |sub| {
            var mask: u16 = if (((code >> 7) ^ @popCount((code >> 4) & @as(u16, @intCast(sub)))) & 1 != 0) 0xffff else 0;
            inline for ([_]u16{ 0xaaaa, 0xcccc, 0xf0f0, 0xff00 }, 0..) |pattern, bit| {
                if (code & (1 << bit) != 0) mask ^= pattern;
                if (code & (256 << bit) != 0) mask ^= basis[8 * bit + sub];
            }
            for (0..16) |i| {
                const l = sub * 16 + i;
                const hi = (block[l / 8] >> @intCast(4 * (i % 8))) & 15;
                const lo = (block[16 + sub] >> @intCast(2 * i)) & 3;
                const parity = (mask >> @intCast(i)) & 1;
                const idx = 64 * (m & 3) + 2 * (hi + 16 * (lo & 1)) + (parity ^ (lo >> 1));
                const v = fl(magnitudes[idx] >> @intCast((m >> 2) & 3));
                result[l] = if (lo >= 2) -v else v;
            }
        }
        return result;
    }

    const Partition = struct {
        peak: f64 = -std.math.inf(f64),
        sum: f64 = 0,
        fn add(p: *Partition, z: f64) void {
            if (z > p.peak) {
                p.sum *= @exp(p.peak - z);
                p.peak = z;
            }
            p.sum += @exp(z - p.peak);
        }
    };

    /// KL(teacher || student), summed over tokens. Two vocabulary passes keep only
    /// two [T,chunk] logits buffers. Metal keeps both partitions on device.
    /// An empty dx skips the transpose and gradient accumulation during evaluation.
    pub fn fast6G1ChunkedKlFwdBwd(self: Ops, w: Fast6, student: F, teacher: F, head_chunk: usize, dx: D) !Kl {
        try w.validate();
        const t = try rows(student.len, w.dim);
        if (teacher.len != student.len or (dx.len != 0 and dx.len != student.len) or head_chunk == 0) return error.InvalidShape;
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const cap = @min(w.scales.len, head_chunk);
        if (!self.force_cpu) return headGpu(self, w, student, teacher, cap, dx);
        const xs = try a.alloc(f32, student.len);
        const xt = try a.alloc(f32, student.len);
        const tmp = try a.alloc(f32, dx.len);
        const s = try a.alloc(f32, t * cap);
        const ref = try a.alloc(f32, t * cap);
        const zs = try a.alloc(Partition, t);
        const zt = try a.alloc(Partition, t);
        @memset(zs, .{});
        @memset(zt, .{});
        @memset(dx, 0);
        try self.transform(student, xs, w.dim, null, true, &.{}, &.{}, false);
        try self.transform(teacher, xt, w.dim, null, true, &.{}, &.{}, false);
        var loss: f64 = 0;
        for (0..2) |pass| {
            var start: usize = 0;
            while (start < w.scales.len) : (start += cap) {
                const n = @min(cap, w.scales.len - start);
                const chunk = w.chunk(start, n);
                const logits = s[0 .. t * n];
                const target = ref[0 .. t * n];
                try self.fastDot(chunk, xs, logits, .project, &.{}, &.{});
                try self.fastDot(chunk, xt, target, .project, &.{}, &.{});
                for (zs, zt, 0..) |*ps, *pt, i| {
                    const l = logits[i * n ..][0..n];
                    const r = target[i * n ..][0..n];
                    if (pass == 0) {
                        for (l, r) |u, v| {
                            ps.add(u);
                            pt.add(v);
                        }
                    } else {
                        const ls = @log(ps.sum);
                        const lt = @log(pt.sum);
                        for (l, r) |*u, v| {
                            const logp = (u.* - ps.peak) - ls;
                            const logq = (v - pt.peak) - lt;
                            const q = @exp(logq);
                            loss += q * (logq - logp);
                            if (dx.len != 0) u.* = @floatCast(@exp(logp) - q);
                        }
                    }
                }
                if (pass != 0 and dx.len != 0) {
                    try self.fastDot(chunk, logits, tmp, .transpose, &.{}, &.{});
                    for (dx, tmp) |*g, z| g.* += z;
                }
            }
        }
        if (dx.len != 0) try self.transform(dx, dx, w.dim, null, false, &.{}, &.{}, false);
        return .{ .kl_sum = loss, .tokens = t, .d_h_final = dx };
    }
};

// Compact form of fast6_g1_tables.BOOK_G1C_SIGNED_I8. The encoder module
// cannot import files above its own root. Four magnitude tables share E2 shifts.
const magnitudes = [_]u8{
    1,  1,  1,  2,  3,  3,  4,  5,  5,  6,  7,  8,  8,   9,   10,  11,
    12, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 21, 22,  23,  24,  24,
    25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,  38,  39,  40,
    41, 42, 43, 44, 46, 47, 48, 50, 51, 53, 55, 58, 60,  64,  68,  76,
    1,  1,  2,  2,  3,  4,  5,  5,  6,  7,  8,  9,  10,  11,  12,  13,
    14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,  27,  28,  29,
    30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 44,  45,  46,  47,
    49, 50, 51, 53, 54, 56, 57, 59, 61, 63, 66, 68, 72,  76,  81,  90,
    1,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,  13,  14,  15,
    16, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 31,  32,  33,  35,
    36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49, 50, 52,  53,  55,  56,
    58, 59, 61, 63, 65, 66, 68, 70, 73, 75, 78, 81, 85,  90,  96,  107,
    1,  1,  2,  3,  4,  5,  7,  8,  9,  10, 11, 13, 14,  15,  17,  18,
    19, 21, 22, 24, 25, 26, 28, 29, 31, 32, 34, 35, 37,  38,  40,  41,
    43, 44, 46, 47, 49, 50, 52, 54, 55, 57, 58, 60, 62,  63,  65,  67,
    69, 71, 73, 75, 77, 79, 81, 84, 87, 90, 93, 97, 101, 107, 115, 127,
};
const basis = [_]u16{
    0x96AA, 0x96AA, 0xA566, 0xA566, 0xAA96, 0x5569, 0x995A, 0x66A5,
    0x5AF0, 0x69C3, 0x5500, 0x99CC, 0x96C3, 0xA5F0, 0x9933, 0x55FF,
    0x0CC0, 0x0C3F, 0x6556, 0x65A9, 0x596A, 0x5995, 0xCF03, 0xCFFC,
    0x6060, 0x3A3A, 0xF906, 0xA35C, 0x6F6F, 0xCACA, 0x09F6, 0xAC53,
};

const cpu = Ops{ .force_cpu = true, .allocator = std.testing.allocator };

// Relative L2 per tensor. Use the representable perturbation span for F16 signs.
fn check(comptime fun: anytype, args: anytype, y: []const f32, dy: []const f32, x: anytype, dx: []const f32, step: f32) !void {
    var err: f64 = 0;
    var norm: f64 = 0;
    for (x, dx) |*p, g| {
        const old = p.*;
        defer p.* = old;
        var delta: f64 = 0;
        var span: f64 = 0;
        for ([_]f32{ -1, 1 }) |s| {
            p.* = @floatCast(@as(f32, old) + s * step);
            span += s * @as(f64, p.*);
            try @call(.auto, fun, args);
            for (y, dy) |v, d| delta += s * @as(f64, v) * d;
        }
        const fd = delta / span;
        err += (fd - g) * (fd - g);
        norm += fd * fd;
    }
    try std.testing.expect(norm > 0 and @sqrt(err / norm) < 1e-3);
}

test "tune_m5_cpu wide read and write gradients" {
    var x = [_]f32{ 1, 2, -1, 3, 0.5, 1, -2, 1, 2, 1, 3, 0, -1, 0, 1, 1 };
    var w = [_]f32{ 0.25, -0.5, 0.125, 1 };
    var r = [_]f32{ -0.5, 0.25, 1, -1 };
    var a = [_]f32{ 1, 0.75 };
    var h: [4]f32 = undefined;
    const dh = [_]f32{ 1, -2, 0.5, 1 };
    var dx: [16]f32 = undefined;
    var dw: [4]f32 = undefined;
    var dr: [4]f32 = undefined;
    var da: [2]f32 = undefined;
    const read = Read{ .x = &x, .logits = &w, .weight = &a, .bf16 = false };
    try cpu.wideReadBwd(read, &dh, &dx, &dw, &da);
    inline for (.{ &x, &w, &a }, .{ &dx, &dw, &da }) |p, g| try check(Ops.wideReadFwd, .{ cpu, read, &h }, &h, &dh, p, g, 0.008);
    var u = [_]f32{ 1, 0.25, -2, 1 };
    var du: [4]f32 = undefined;
    var z: [16]f32 = undefined;
    const dz = [_]f32{ 1, -2, 1, 0, 0.5, -1, 1, 3, -1, 2, 1, 1, 1, 2, -3, 1 };
    const wr = Write{ .dim = 2, .x = &x, .y = &u, .write = &w, .retention = &r, .max_forget = 0.3 };
    try cpu.wideWriteBwd(wr, &dz, &dx, &du, &dw, &dr);
    inline for (.{ &x, &u, &w, &r }, .{ &dx, &du, &dw, &dr }) |p, g| try check(Ops.wideWriteFwd, .{ cpu, wr, &z }, &z, &dz, p, g, 0.01);
}

test "tune_m5_cpu convolution, gated RMS and activation gradients" {
    var x = [_]f32{ 0.5, -1, 1, 2, -0.25, 0.125, 1, -2 };
    var w = [_]f32{ 1, -0.25, 0.5, 1, 0.25, -0.5, 1, 0.75 };
    var y: [8]f32 = undefined;
    const dy = [_]f32{ 1, 2, -1, 1, 0.5, -1, 1, 1 };
    var dx: [8]f32 = undefined;
    var dw: [8]f32 = undefined;
    try cpu.gdpConvBwd(&x, &w, &dy, &dx, &dw);
    inline for (.{ &x, &w }, .{ &dx, &dw }) |p, g| try check(Ops.gdpConvFwd, .{ cpu, &x, &w, &y }, &y, &dy, p, g, 0.004);
    var a = [_]f32{ 1, 0.7, -1, 0.5 };
    var da: [4]f32 = undefined;
    for ([_]bool{ false, true }) |before| {
        const ng = NormGate{ .x = &x, .gate = &w, .weight = &a, .dim = 2, .norm_before_gate = before };
        try cpu.gdpNormGateBwd(ng, &dy, &dx, &dw, &da);
        inline for (.{ &x, &w, &a }, .{ &dx, &dw, &da }) |p, g| try check(Ops.gdpNormGateFwd, .{ cpu, ng, &y }, &y, &dy, p, g, 0.001);
    }
    x[3] = 17;
    try cpu.cappedSqReluBwd(&x, &dy, &dx);
    try check(Ops.cappedSqReluFwd, .{ cpu, &x, &y }, &y, &dy, &x, &dx, 0.005);
    try std.testing.expectEqual(@as(f32, 256), y[3]);
}

test "tune_m5_cpu recurrent BPTT across tokens and both updates" {
    var q = [_]f32{ 0.5, 1, -1, 0.25, 1, 1 };
    var k = [_]f32{ 1, -1, 1, 2, -1, 0.5, 1, 0.5, 1, -2, 0.25, 1 };
    var v = [_]f32{ 1, 0.5, 0.25, -1, 1, 1, -1, 2, -2, 0.5, 1, 1 };
    var b = [_]f32{ -0.5, 1, 0.25, 0.5, -1, 0.25 };
    var d = [_]f32{ 0.5, -0.5, 1 };
    var a = [_]f32{-0.25};
    var bias = [_]f32{0.125};
    const rec = Gdp{ .q = &q, .k = &k, .v = &v, .beta = &b, .decay = &d, .a_log = &a, .dt_bias = &bias, .dk = 2, .dv = 2 };
    var tape: [12]f32 = undefined;
    var y: [6]f32 = undefined;
    const dy = [_]f32{ 0, 0, 0.5, -1, 2, 1 };
    var dq: [6]f32 = undefined;
    var dk: [12]f32 = undefined;
    var dv: [12]f32 = undefined;
    var db: [6]f32 = undefined;
    var dd: [3]f32 = undefined;
    var da: [1]f32 = undefined;
    var di: [1]f32 = undefined;
    try cpu.gdpRecurrenceFwd(rec, &y, &tape);
    try cpu.gdpRecurrenceBwd(rec, &tape, &dy, .{ .q = &dq, .k = &dk, .v = &dv, .beta = &db, .decay = &dd, .a_log = &da, .dt_bias = &di });
    inline for (.{ &q, &k, &v, &b, &d, &a, &bias }, .{ &dq, &dk, &dv, &db, &dd, &da, &di }) |p, g| try check(Ops.gdpRecurrenceFwd, .{ cpu, rec, &y, &tape }, &y, &dy, p, g, 0.006);
}

test "tune_m5_cpu signed causal selection and sparse shared KV gradients" {
    var q = [_]f32{ 1, 2, -1, 1, 0.5, -1, 1, 2, 1, 1, -1, 1 };
    var k = [_]f32{ 1, 1, -1, 1, 2, -1 };
    var v = [_]f32{ 1, 0.5, -1, 2, 1, -1 };
    var ids: [6]u32 = undefined;
    try cpu.dsaIndexerTopKFwd(.{ .q = &q, .k = &k, .weights = &.{ 1, 1, 1, 1, 1, -1 }, .dim = 2, .top_k = 2 }, &ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 0, 2 }, ids[2..]);
    const m = Mqa{ .q = &q, .k = &k, .v = &v, .dim = 2, .indices = &ids, .top_k = 2, .cos = &.{ 1, 0.8, 0 }, .sin = &.{ 0, 0.6, 1 } };
    var y: [12]f32 = undefined;
    var dq: [12]f32 = undefined;
    var dk: [6]f32 = undefined;
    var dv: [6]f32 = undefined;
    const dy = [_]f32{ 0, 1, 1, 2, 1, -1, -1, 1, 2, 1, 1, -1 };
    try cpu.dsaSparseMqaBwd(m, &dy, &dq, &dk, &dv);
    inline for (.{ &q, &k, &v }, .{ &dq, &dk, &dv }) |p, g| try check(Ops.dsaSparseMqaFwd, .{ cpu, m, &y }, &y, &dy, p, g, 0.004);
}
test "tune_m5_cpu PAIR1 signs and input gradients" {
    var rng = std.Random.DefaultPrng.init(72);
    var words: [64 * 28]u16 = undefined;
    for (&words) |*p| p.* = rng.random().int(u16);
    var x: [128]f32 = undefined;
    var dy: [128]f32 = undefined;
    for (&x, &dy) |*p, *g| {
        p.* = rng.random().float(f32) - 0.5;
        g.* = rng.random().float(f32) - 0.5;
    }
    var u: [128]f16 = @splat(0.75);
    var s: [128]f16 = @splat(-0.5);
    u[7] = -1;
    s[3] = 1;
    var y: [128]f32 = undefined;
    var dx: [128]f32 = undefined;
    var du: [128]f32 = undefined;
    var ds: [128]f32 = undefined;
    const w = Pair1{ .trellis_pm = &words, .n = 28, .suh = &u, .svh = &s };
    try cpu.pair1LinearBwd(w, &x, &dy, &dx, &ds, &du);
    inline for (.{ &x, &u, &s }, .{ &dx, &du, &ds }) |p, g| try check(Ops.pair1LinearFwd, .{ cpu, w, &x, &y }, &y, &dy, p, g, 0.125);
}

test "tune_m5_cpu FAST6-G1 projection, embedding and chunked KL gradients" {
    var rng = std.Random.DefaultPrng.init(77);
    var words: [26 * 5]i32 = undefined;
    for (&words) |*p| p.* = rng.random().int(i32);
    var x: [256]f32 = undefined;
    for (&x) |*p| p.* = rng.random().float(f32) - 0.5;
    var scales = [_]f32{ 0.002, 0.003, 0.004, 0.005, 0.006 };
    const w = Fast6{ .words = &words, .scales = &scales, .dim = 128 };
    var y: [10]f32 = undefined;
    var dx: [256]f32 = undefined;
    var ds: [5]f32 = undefined;
    const dy = [_]f32{ 1, -1, 0.25, 0.5, 1, -1, 1, -1, 2, 1 };
    try cpu.fast6G1LinearBwd(w, &x, &dy, &dx, &ds);
    try check(Ops.fast6G1LinearFwd, .{ cpu, w, &x, &y }, &y, &dy, &x, &dx, 0.0625);
    try check(Ops.fast6G1LinearFwd, .{ cpu, w, &x, &y }, &y, &dy, &scales, &ds, 0.001);
    var emb: [256]f32 = undefined;
    try cpu.fast6G1EmbedFwd(w, &.{ 2, 6 }, &emb, false);
    try cpu.fast6G1LinearFwd(w, &x, &y);
    try std.testing.expectApproxEqAbs(y[2], dot(x[0..128], emb[0..128]), 1e-5);
    try std.testing.expectEqual(@as(f32, 0), dot(emb[128..], emb[128..]));
    const kl = try cpu.fast6G1ChunkedKlFwdBwd(w, &x, &emb, 2, &dx);
    try std.testing.expectEqual(@as(usize, 2), kl.tokens);
    var scratch: [256]f32 = undefined;
    const full = try cpu.fast6G1ChunkedKlFwdBwd(w, &x, &emb, 5, &scratch);
    try std.testing.expectApproxEqAbs(full.kl_sum, kl.kl_sum, 1e-6);
    var err: f64 = 0;
    var norm: f64 = 0;
    for (&x, dx) |*p, g| {
        const old = p.*;
        defer p.* = old;
        p.* = old + 0.02;
        const hi = try cpu.fast6G1ChunkedKlFwdBwd(w, &x, &emb, 2, &.{});
        p.* = old - 0.02;
        const lo = try cpu.fast6G1ChunkedKlFwdBwd(w, &x, &emb, 2, &.{});
        const fd = (hi.kl_sum - lo.kl_sum) / 0.04;
        err += (g - fd) * (g - fd);
        norm += fd * fd;
    }
    try std.testing.expect(norm > 0 and @sqrt(err / norm) < 1e-3);
}

test "tune_m5_cpu checkpoint rounding, saturation and NoPE cache" {
    var y: [2]f32 = undefined;
    const x = [_]f32{ 2.003, 4, 1, -2, 1, 0 };
    try cpu.wideReadFwd(.{ .x = &x, .logits = &.{ 0, 0, 0 }, .weight = &.{ 1, 2 } }, &y);
    const inv = 1 / @sqrt(@as(f32, 2.5) + 1e-5);
    try std.testing.expectEqualSlices(f32, &.{ bf(2 * inv, true), bf(2 * inv, true) }, &y);
    try cpu.cappedSqReluBwd(&.{ 0, 16 }, &.{ 1, 1 }, &y);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0 }, &y);
    try cpu.activation(&.{ -2, 16 }, &y, null, .routed);
    const cap = bf(16 * std.math.tanh(@as(f32, 1)), true);
    try std.testing.expectEqualSlices(f32, &.{ 0, bf(cap * cap, true) }, &y);

    const q: [512]f32 = @splat(0);
    var v: [512]f32 = @splat(0);
    v[0] = 1;
    v[128] = 0.0625;
    v[256] = 2;
    v[384] = 0.25;
    var out: [512]f32 = undefined;
    for ([_]Storage{ .fp8_kv, .bf16 }) |mode| {
        try cpu.dsaSparseMqaFwd(.{ .storage = mode, .q = &q, .k = &q, .v = &v, .top_k = 2, .indices = &.{ 0, 0, 0, 1 } }, &out);
        try std.testing.expectEqual(@as(f32, 1), out[0]);
        try std.testing.expectEqual(@as(f32, 1.5), out[256]);
        try std.testing.expectEqual(@as(f32, 0.15625), out[384]);
    }
    var ids: [4]u32 = undefined;
    try cpu.dsaIndexerTopKFwd(.{ .fp8 = true, .dim = 128, .top_k = 1, .q = &q, .k = &v, .weights = &.{ 1, -1, 1, 1 } }, &ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, &ids);
}

test "tune_m5_cpu GDP third update and clipped log decay" {
    var q: [256]f32 = @splat(0);
    q[0] = 1;
    q[128] = 1;
    var k: [768]f32 = @splat(0);
    k[256] = 1;
    const g = Gdp{ .dk = 128, .rank = 3, .dv = 1, .lower_bound = -0.1, .q = &q, .k = &k, .v = &.{ 0, 0, 2, 0, 0, 0 }, .beta = &.{ 0, 0, 0, 0, 0, 0 }, .decay = &.{ 1, 1 }, .a_log = &.{0}, .dt_bias = &.{0} };
    var tape: [256]f32 = undefined;
    var y: [2]f32 = undefined;
    try cpu.gdpRecurrenceFwd(g, &y, &tape);
    try std.testing.expectApproxEqAbs(@as(f32, 1) / @sqrt(@as(f32, 128)) / (1 + 1e-6), y[0], 1e-7);
    try std.testing.expectApproxEqAbs(y[0] * @exp(@as(f32, -0.1)), y[1], 1e-7);
    var dq: [256]f32 = undefined;
    var dk: [768]f32 = undefined;
    var dv: [6]f32 = undefined;
    var db: [6]f32 = undefined;
    var dd: [2]f32 = undefined;
    var da: [1]f32 = undefined;
    var di: [1]f32 = undefined;
    try cpu.gdpRecurrenceBwd(g, &tape, &.{ 0, 1 }, .{ .q = &dq, .k = &dk, .v = &dv, .beta = &db, .decay = &dd, .a_log = &da, .dt_bias = &di });
    try std.testing.expectEqualSlices(f32, &.{ 0, 0 }, &dd);
    try std.testing.expectEqual(@as(f32, 0), da[0]);
    try std.testing.expectEqual(@as(f32, 0), di[0]);
    try std.testing.expectApproxEqAbs(y[1] / 2, dv[2], 1e-7);
}

test "tune_m5_cpu G1 padded metadata, H128 signs and identical teacher" {
    const words: [50]i32 = @splat(0);
    const w = Fast6{ .words = &words, .scales = &.{0.25}, .dim = 256 };
    var emb: [256]f32 = undefined;
    try cpu.fast6G1EmbedFwd(w, &.{0}, &emb, true);
    try std.testing.expectEqual(bf(-32 * fmt.HAD_SCALE, true), emb[0]);
    try std.testing.expectEqual(bf(32 * fmt.HAD_SCALE * Ops.smSign(128), true), emb[128]);
    var dx: [256]f32 = undefined;
    const result = try cpu.fast6G1ChunkedKlFwdBwd(w, &emb, &emb, 1, &dx);
    try std.testing.expectEqual(@as(f64, 0), result.kl_sum);
    try std.testing.expectEqual(@as(f32, 0), dot(dx[0..], dx[0..]));
}

test "tune_gpu: M5 partial head tiles use one submission" {
    try mc.requireGpu();
    var ctx = try mc.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    const gpu = Ops{ .allocator = std.testing.allocator, .ctx = &ctx };
    var rng = std.Random.DefaultPrng.init(96);
    var words: [37 * 26]i32 = undefined;
    rng.random().bytes(std.mem.asBytes(&words));
    const w = Fast6{ .words = &words, .dim = 128, .scales = &@as([37]f32, @splat(0.003)) };
    var x: [33 * 128]f32 = undefined;
    var y: [33 * 128]f32 = undefined;
    for (&x, &y) |*u, *v| {
        u.* = rng.random().float(f32) - 0.5;
        v.* = rng.random().float(f32) - 0.5;
    }
    var dx: [x.len]f32 = undefined;
    var ref: [x.len]f32 = undefined;
    const expected = try cpu.fast6G1ChunkedKlFwdBwd(w, &x, &y, 17, &ref);
    const actual = try gpu.fast6G1ChunkedKlFwdBwd(w, &x, &y, 17, &dx);
    try std.testing.expectApproxEqRel(expected.kl_sum, actual.kl_sum, 1e-4);
    for (ref, dx) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
    if (ctx.queue.m4) |q| try std.testing.expectEqual(1, q.ev_val);
}

test "tune_gpu: M5 ragged PAIR1 spans cross a strip in one submission" {
    try mc.requireGpu();
    var ctx = try mc.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    const gpu = Ops{ .allocator = std.testing.allocator, .ctx = &ctx };
    const count = Strip.capacity + 1;
    var rng = std.Random.DefaultPrng.init(73);
    var codes: [count][8 * 16 * 32]u16 = undefined;
    rng.random().bytes(std.mem.asBytes(&codes));
    const u: [128]f16 = @splat(0.25);
    const v: [256]f16 = @splat(0.125);
    var jobs: [count]Routed = undefined;
    var x: [(count + 1) * 128]f32 = undefined;
    for (&x) |*a| a.* = rng.random().float(f32) - 0.5;
    var y: [x.len]f32 = undefined;
    var ref: [x.len]f32 = undefined;
    var start: usize = 0;
    for (&jobs, &codes, 0..) |*job, *words, i| {
        job.* = .{
            .up = .{ .w = .{ .suh = &u, .svh = &v, .trellis_pm = words, .n = 32 } },
            .down = .{ .w = .{ .suh = &v, .svh = &u, .trellis_pm = words, .n = 32 } },
            .count = if (i == 1) 2 else 1,
        };
        var tmp: [512]f32 = undefined;
        const n = job.count * 128;
        const h = tmp[0 .. n * 2];
        try cpu.pair1LinearFwd(job.up.w, x[start..][0..n], h);
        for (h) |*a| a.* = bf(a.*, true);
        try cpu.activation(h, h, null, .routed);
        try cpu.pair1LinearFwd(job.down.w, h, ref[start..][0..n]);
        start += n;
    }
    try routedGpu(gpu, &jobs, &x, &y, &.{}, &.{});
    for (ref, y) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
    if (ctx.queue.m4) |q| try std.testing.expectEqual(1, q.ev_val);
}
