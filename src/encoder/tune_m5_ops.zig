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
    \\    for(uint i=0;i<min(p[2]+id+1,p[1]);i++) mask[indices[id*p[1]+i]]++;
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
    dispatch(c, pass, "m5_mask", t, .{ t, a.top_k, 0 }, &.{ ids, mask });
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

// ============================================================================
// GPU-Resident, Command-Buffer-Coalesced Op Layer
// ============================================================================

/// GPU-resident buffer slice backed by a Metal buffer. Exposed publicly so
/// external kernel modules (e.g. `tune_m5_nax.zig`) can bind the exact same
/// buffers into the open `CmdStream` with zero glue.
pub const GpuBuf = struct {
    mtl_buf: mc.metal.Buffer,
    offset: usize = 0,
    len_bytes: usize,

    pub fn bound(self: GpuBuf) mc.metal.Bound {
        return .{ .buffer = self.mtl_buf, .offset = self.offset };
    }

    pub fn fromBound(b: mc.metal.Bound, len_bytes: usize) GpuBuf {
        return .{ .mtl_buf = b.buffer, .offset = b.offset, .len_bytes = len_bytes };
    }

    pub fn sliceBytes(self: GpuBuf, byte_offset: usize, byte_len: usize) GpuBuf {
        std.debug.assert(byte_offset <= self.len_bytes and byte_len <= self.len_bytes - byte_offset);
        return .{ .mtl_buf = self.mtl_buf, .offset = self.offset + byte_offset, .len_bytes = byte_len };
    }

    pub fn slice(self: GpuBuf, comptime T: type, start_elem: usize, count: usize) GpuBuf {
        return self.sliceBytes(start_elem * @sizeOf(T), count * @sizeOf(T));
    }

    pub fn hostBytes(self: GpuBuf) []u8 {
        return self.mtl_buf.bytes()[self.offset..][0..self.len_bytes];
    }

    pub fn hostSlice(self: GpuBuf, comptime T: type) []T {
        const raw = self.hostBytes();
        const aligned: []align(@alignOf(T)) u8 = @alignCast(raw);
        return std.mem.bytesAsSlice(T, aligned);
    }

    pub fn upload(self: GpuBuf, src: anytype) void {
        const raw = std.mem.sliceAsBytes(src);
        std.debug.assert(raw.len <= self.len_bytes);
        const dst = self.mtl_buf.bytes()[self.offset..][0..raw.len];
        if (dst.ptr != raw.ptr) @memcpy(dst, raw);
    }

    pub fn download(self: GpuBuf, dst: anytype) void {
        const raw = std.mem.sliceAsBytes(dst);
        std.debug.assert(raw.len <= self.len_bytes);
        const src = self.mtl_buf.bytes()[self.offset..][0..raw.len];
        if (src.ptr != raw.ptr) @memcpy(raw, src);
    }
};

/// Persistent pooled unified-memory slab allocator handing out 256-byte-aligned
/// `GpuBuf` slices resident in Metal's `.arena` residency set.
pub const GpuArena = struct {
    inner: mc.UnifiedArena,

    pub fn init(ctx: *mc.Ctx, default_slab_bytes: usize) GpuArena {
        return .{ .inner = mc.UnifiedArena.init(ctx, default_slab_bytes) };
    }

    pub fn deinit(self: *GpuArena) void {
        self.inner.deinit();
    }

    pub fn reset(self: *GpuArena) void {
        self.inner.reset();
    }

    pub fn trimTo(self: *GpuArena, max_keep_bytes: usize) void {
        self.inner.trimTo(max_keep_bytes);
    }

    pub fn allocBytes(self: *GpuArena, byte_len: usize) !GpuBuf {
        const need = @max(byte_len, 16);
        const raw = try self.inner.allocBytes(need);
        const b = self.inner.lookupBound(raw.ptr, raw.len).?;
        return .{ .mtl_buf = b.buffer, .offset = b.offset, .len_bytes = byte_len };
    }

    pub fn alloc(self: *GpuArena, comptime T: type, count: usize) !GpuBuf {
        const byte_len = std.math.mul(usize, count, @sizeOf(T)) catch return error.OutOfMemory;
        return self.allocBytes(byte_len);
    }

    pub fn allocZeroed(self: *GpuArena, comptime T: type, count: usize) !GpuBuf {
        const buf = try self.alloc(T, count);
        if (buf.len_bytes > 0) @memset(buf.hostBytes(), 0);
        return buf;
    }

    pub fn upload(self: *GpuArena, src: anytype) !GpuBuf {
        const raw = std.mem.sliceAsBytes(src);
        const buf = try self.allocBytes(raw.len);
        if (raw.len > 0) @memcpy(buf.hostBytes(), raw);
        return buf;
    }

    /// Resolves `src` zero-copy if it already lives inside this arena (or an
    /// optional external `UnifiedArena`), otherwise allocates and optionally copies.
    pub fn bindSlice(self: *GpuArena, external: ?*const mc.UnifiedArena, src: anytype, copy: bool) !GpuBuf {
        const raw = std.mem.sliceAsBytes(src);
        if (raw.len > 0) {
            if (external) |ext| if (ext.lookupBound(raw.ptr, raw.len)) |b| {
                return .{ .mtl_buf = b.buffer, .offset = b.offset, .len_bytes = raw.len };
            };
            if (self.inner.lookupBound(raw.ptr, raw.len)) |b| {
                return .{ .mtl_buf = b.buffer, .offset = b.offset, .len_bytes = raw.len };
            }
        }
        const buf = try self.allocBytes(raw.len);
        if (copy and raw.len > 0) @memcpy(buf.hostBytes(), raw);
        return buf;
    }
};

/// Open-command-buffer batching stream for GPU-resident ops.
/// Multiple ops append dispatches to the same `mc.metal.Pass` (`cb`/`encoder`)
/// with zero CPU copies and zero per-op synchronization until `flush()`/`sync()`.
pub const CmdStream = struct {
    const max_inflight = 4;

    ctx: *mc.Ctx,
    pass: ?mc.metal.Pass = null,
    inflight: [max_inflight]?mc.metal.Committed = @splat(null),
    inflight_count: usize = 0,
    scratch: GpuArena,
    table_buf: ?GpuBuf = null,
    masks_buf: ?GpuBuf = null,
    pipelines_ready: bool = false,
    dispatches: u64 = 0,
    submissions: u64 = 0,

    pub fn init(ctx: *mc.Ctx, scratch_slab_bytes: usize) CmdStream {
        return .{
            .ctx = ctx,
            .scratch = GpuArena.init(ctx, @max(scratch_slab_bytes, 4 << 20)),
        };
    }

    pub fn deinit(self: *CmdStream) void {
        if (self.pass) |p| {
            p.discard();
            self.pass = null;
        }
        for (&self.inflight) |*slot| {
            if (slot.*) |c| {
                c.wait() catch {};
                slot.* = null;
            }
        }
        self.inflight_count = 0;
        self.scratch.deinit();
    }

    /// Ensures both `m5_gpu` and `m5_batch` Metal libraries are compiled and cached.
    pub fn ensurePipelines(self: *CmdStream) !void {
        if (self.pipelines_ready) return;
        try self.ctx.compileEntriesVersion("m5_batch", batch_source, &entries, true, false);
        try self.ctx.compileEntriesVersion("m5_gpu", m5_gpu_source, &m5_gpu_entries, true, false);
        self.pipelines_ready = true;
    }

    /// Opens a command buffer + compute encoder if none is open, and returns it.
    /// External modules (`tune_m5_nax.zig`) can encode directly into this `Pass`.
    pub fn beginCmd(self: *CmdStream) *mc.metal.Pass {
        if (self.pass == null) {
            self.pass = self.ctx.begin();
        }
        return &self.pass.?;
    }

    /// Returns the currently open `Pass`, or null if no CB is open.
    pub fn currentPass(self: *CmdStream) ?*mc.metal.Pass {
        return if (self.pass != null) &self.pass.? else null;
    }

    /// Raw Metal command buffer handle for the open CB (opens one if needed).
    pub fn cb(self: *CmdStream) mc.metal.id {
        return self.beginCmd().cmd;
    }

    /// Raw Metal compute command encoder handle for the open CB (opens one if needed).
    pub fn encoder(self: *CmdStream) mc.metal.id {
        return self.beginCmd().encoder;
    }

    /// Explicit device-buffer memory barrier inside the open encoder.
    pub fn barrier(self: *CmdStream) void {
        if (self.pass) |p| p.memoryBarrier();
    }

    /// Records a dispatch encoded by an external module (e.g. `tune_m5_nax.zig`).
    pub fn recordDispatch(self: *CmdStream) void {
        self.dispatches += 1;
    }

    /// Commits the open command buffer asynchronously without waiting for GPU completion.
    pub fn flush(self: *CmdStream) !void {
        if (self.pass == null) return;
        if (self.inflight_count >= max_inflight) {
            const oldest = self.inflight[0];
            for (0..max_inflight - 1) |i| self.inflight[i] = self.inflight[i + 1];
            self.inflight[max_inflight - 1] = null;
            self.inflight_count -= 1;
            if (oldest) |c| try c.wait();
        }
        const p = self.pass.?;
        self.pass = null;
        self.inflight[self.inflight_count] = p.commit();
        self.inflight_count += 1;
        self.submissions += 1;
    }

    /// Commits any open command buffer and waits for all in-flight work to complete
    /// without rewinding `scratch` (caller reads scratch outputs, then calls `resetScratch()`).
    pub fn waitInflight(self: *CmdStream) !void {
        var first_err: ?anyerror = null;
        self.flush() catch |err| {
            first_err = err;
            if (self.pass) |p| {
                p.discard();
                self.pass = null;
            }
        };
        for (self.inflight[0..self.inflight_count]) |*slot| {
            if (slot.*) |c| {
                slot.* = null;
                c.wait() catch |err| {
                    if (first_err == null) first_err = err;
                };
            }
        }
        self.inflight_count = 0;
        if (first_err) |err| return err;
    }

    pub fn resetScratch(self: *CmdStream) void {
        self.scratch.reset();
        self.table_buf = null;
        self.masks_buf = null;
    }

    /// Commits any open command buffer, waits for all in-flight work to complete,
    /// and rewinds the internal scratch arena.
    pub fn sync(self: *CmdStream) !void {
        defer self.resetScratch();
        try self.waitInflight();
    }

    fn allocScratch(self: *CmdStream, comptime T: type, count: usize) !GpuBuf {
        return self.scratch.alloc(T, count);
    }

    fn ensureFast6Tables(self: *CmdStream) !struct { table: GpuBuf, masks: GpuBuf } {
        if (self.table_buf == null) self.table_buf = try self.scratch.upload(&magnitudes);
        if (self.masks_buf == null) self.masks_buf = try self.scratch.upload(&basis);
        return .{ .table = self.table_buf.?, .masks = self.masks_buf.? };
    }

    fn encode1D(self: *CmdStream, comptime name: [:0]const u8, threads: usize, params: anytype, bufs: []const GpuBuf) !void {
        if (threads == 0) return;
        if (threads > std.math.maxInt(u32)) return error.InvalidShape;
        try self.ensurePipelines();
        const pass = self.beginCmd();
        const pipe = self.ctx.getCached("m5_gpu:" ++ name).?;
        var values: [params.len]u32 = undefined;
        inline for (params, 0..) |v, i| values[i] = @intCast(v);
        pass.pipeline(pipe);
        pass.bytes(std.mem.asBytes(&values), 0);
        for (bufs, 1..) |b, i| pass.buffer(b.mtl_buf, b.offset, i);
        const tg = @min(threads, @min(@as(usize, 256), pipe.max_threads));
        pass.dispatch(.{ .x = threads }, .{ .x = tg });
        self.dispatches += 1;
    }

    fn encodeSimdRows(self: *CmdStream, comptime name: [:0]const u8, num_rows: usize, params: anytype, bufs: []const GpuBuf) !void {
        if (num_rows == 0) return;
        const threads = std.math.mul(usize, num_rows, 32) catch return error.InvalidShape;
        if (threads > std.math.maxInt(u32)) return error.InvalidShape;
        try self.ensurePipelines();
        const pass = self.beginCmd();
        const pipe = self.ctx.getCached("m5_gpu:" ++ name).?;
        var values: [params.len]u32 = undefined;
        inline for (params, 0..) |v, i| values[i] = @intCast(v);
        pass.pipeline(pipe);
        pass.bytes(std.mem.asBytes(&values), 0);
        for (bufs, 1..) |b, i| pass.buffer(b.mtl_buf, b.offset, i);
        const tg = @min(threads, @min(@as(usize, 256), pipe.max_threads - (pipe.max_threads % 32)));
        pass.dispatch(.{ .x = threads }, .{ .x = tg });
        self.dispatches += 1;
    }

    fn encodeBatch(self: *CmdStream, comptime name: [:0]const u8, size: usize, params: anytype, bufs: []const GpuBuf, starts: []const u32) !void {
        try self.ensurePipelines();
        const pass = self.beginCmd();
        var bound_bufs: [8]B = undefined;
        for (bufs, 0..) |b, i| bound_bufs[i] = b.bound();
        launch(self.ctx, pass.*, name, size, params, bound_bufs[0..bufs.len], starts);
        self.dispatches += 1;
    }
};

const m5_gpu_entries = [_][:0]const u8{
    "m5g_zero",
    "m5g_copy",
    "m5g_axpy",
    "m5g_scale_add",
    "m5g_round_bf16",
    "m5g_unscale_f32",
    "m5g_rms_fwd",
    "m5g_rms_dx",
    "m5g_rms_dw",
    "m5g_wide_read_fwd",
    "m5g_wide_read_bwd",
    "m5g_wide_write_fwd",
    "m5g_wide_write_bwd",
    "m5g_activation",
    "m5g_hadamard128",
    "m5g_reduce_col",
    "m5g_router_topk",
    "m5g_router_mix_fwd",
    "m5g_router_mix_bwd_exp",
    "m5g_router_mix_bwd_logits",
    "m5g_gdp_conv",
    "m5g_gdp_gate",
    "m5g_gdp_simd",
    "m5g_gdp_step",
    "m5g_index",
    "m5g_rope",
    "m5g_attend",
    "m5g_fp8_blocks",
};

const m5_gpu_source = prelude ++ "\n" ++
    \\#define P constant uint* p [[buffer(0)]]
    \\#define IN(i,x) device const float* x [[buffer(i)]]
    \\#define OUT(i,x) device float* x [[buffer(i)]]
    \\#define ID uint id [[thread_position_in_grid]]
    \\
    \\// Exact 53-bit IEEE-754 RNE f32(f64(x) / f64(d_bits)).
    \\inline float unscale_f64_rne(float x, uint d_lo, uint d_hi) {
    \\    ulong d_bits = (ulong(d_hi) << 32) | ulong(d_lo);
    \\    uint xb = as_type<uint>(x);
    \\    uint x_sign = xb >> 31;
    \\    uint x_exp = (xb >> 23) & 0xffu;
    \\    uint x_frac = xb & 0x7fffffu;
    \\    uint d_sign = uint(d_bits >> 63);
    \\    uint d_exp = uint((d_bits >> 52) & 0x7ffu);
    \\    ulong d_frac = d_bits & 0xffffffffffffful;
    \\    uint out_sign = (x_sign ^ d_sign) << 31;
    \\    if (x_exp == 0xffu || d_exp == 0x7ffu) {
    \\        if ((x_exp == 0xffu && x_frac != 0u) || (d_exp == 0x7ffu && d_frac != 0ul)) return NAN;
    \\        if (x_exp == 0xffu && d_exp == 0x7ffu) return NAN;
    \\        if (x_exp == 0xffu) return as_type<float>(out_sign | 0x7f800000u);
    \\        return as_type<float>(out_sign);
    \\    }
    \\    if (d_exp == 0u && d_frac == 0ul) {
    \\        if (x_exp == 0u && x_frac == 0u) return NAN;
    \\        return as_type<float>(out_sign | 0x7f800000u);
    \\    }
    \\    if (x_exp == 0u && x_frac == 0u) return as_type<float>(out_sign);
    \\    int xe;
    \\    ulong xm;
    \\    if (x_exp == 0u) {
    \\        uint lz = clz(x_frac);
    \\        uint sh = lz - 8u;
    \\        xe = 1 - 127 - int(sh);
    \\        xm = ulong(x_frac << sh) << 29;
    \\    } else {
    \\        xe = int(x_exp) - 127;
    \\        xm = ulong(0x800000u | x_frac) << 29;
    \\    }
    \\    int de;
    \\    ulong dm;
    \\    if (d_exp == 0u) {
    \\        uint lz = uint(clz(d_frac));
    \\        uint sh = lz - 11u;
    \\        de = 1 - 1023 - int(sh);
    \\        dm = d_frac << sh;
    \\    } else {
    \\        de = int(d_exp) - 1023;
    \\        dm = (1ul << 52) | d_frac;
    \\    }
    \\    int qe = xe - de;
    \\    if (xm < dm) { xm <<= 1; qe -= 1; }
    \\    if (qe > 127) return as_type<float>(out_sign | 0x7f800000u);
    \\    uint s = 23u;
    \\    if (qe < -126) {
    \\        int sub_shift = -126 - qe;
    \\        if (sub_shift > 24) return as_type<float>(out_sign);
    \\        if (sub_shift == 24) return as_type<float>(out_sign | (xm > dm ? 1u : 0u));
    \\        s = uint(23 - sub_shift);
    \\    }
    \\    ulong num_lo = xm << s;
    \\    ulong num_hi = (s == 0u) ? 0ul : (xm >> (64u - s));
    \\    float ratio = float(xm >> 29) / float(dm >> 29);
    \\    ulong q = ulong(max(0.f, ratio * float(1u << s)));
    \\    ulong p_lo = q * dm;
    \\    ulong p_hi = mulhi(q, dm);
    \\    while (p_hi > num_hi || (p_hi == num_hi && p_lo > num_lo)) {
    \\        q -= 1ul;
    \\        p_lo = q * dm;
    \\        p_hi = mulhi(q, dm);
    \\    }
    \\    ulong borrow = (num_lo < p_lo) ? 1ul : 0ul;
    \\    ulong rem_lo = num_lo - p_lo;
    \\    ulong rem_hi = num_hi - p_hi - borrow;
    \\    while (rem_hi > 0ul || rem_lo >= dm) {
    \\        q += 1ul;
    \\        borrow = (rem_lo < dm) ? 1ul : 0ul;
    \\        rem_lo -= dm;
    \\        rem_hi -= borrow;
    \\    }
    \\    ulong twice_rem = rem_lo << 1;
    \\    if (twice_rem > dm || (twice_rem == dm && (q & 1ul) != 0ul)) q += 1ul;
    \\    if (qe >= -126) {
    \\        if (q == (1ul << 24)) { q >>= 1; qe += 1; }
    \\        if (qe > 127) return as_type<float>(out_sign | 0x7f800000u);
    \\        return as_type<float>(out_sign | (uint(qe + 127) << 23) | (uint(q) & 0x7fffffu));
    \\    }
    \\    return as_type<float>(out_sign | uint(q));
    \\}
    \\
    \\kernel void m5g_zero(P, OUT(1,dst), ID) {
    \\    if (id < p[0]) dst[id] = 0.f;
    \\}
    \\kernel void m5g_copy(P, IN(1,src), OUT(2,dst), ID) {
    \\    if (id < p[0]) dst[id] = src[id];
    \\}
    \\kernel void m5g_axpy(P, OUT(1,y), IN(2,x), ID) {
    \\    if (id < p[0]) y[id] = fma(as_type<float>(p[1]), x[id], y[id]);
    \\}
    \\kernel void m5g_scale_add(P, OUT(1,dst), IN(2,a), IN(3,b), ID) {
    \\    if (id < p[0]) dst[id] = fma(as_type<float>(p[1]), a[id], as_type<float>(p[2]) * b[id]);
    \\}
    \\kernel void m5g_round_bf16(P, OUT(1,x), ID) {
    \\    if (id < p[0]) x[id] = bf(x[id], 1u);
    \\}
    \\kernel void m5g_unscale_f32(P, OUT(1,dst), IN(2,src), ID) {
    \\    if (id < p[0]) {
    \\        float v = unscale_f64_rne(src[id], p[1], p[2]);
    \\        dst[id] = p[3] ? (dst[id] + v) : v;
    \\    }
    \\}
    \\
    \\// RMSNorm forward: 1 SIMD group (32 lanes) per row.
    \\kernel void m5g_rms_fwd(P, IN(1,x), IN(2,w), OUT(3,y), OUT(4,inv_rms), ID) {
    \\    uint row = id / 32u, lane = id % 32u, D = p[0];
    \\    float eps = as_type<float>(p[1]);
    \\    uint round_bf = p[2];
    \\    uint base = row * D;
    \\    float ss = 0.f;
    \\    for (uint j = lane; j < D; j += 32u) {
    \\        float v = x[base + j];
    \\        ss += v * v;
    \\    }
    \\    ss = simd_sum(ss);
    \\    float inv = 1.f / precise::sqrt(ss / float(D) + eps);
    \\    if (lane == 0u) inv_rms[row] = inv;
    \\    for (uint j = lane; j < D; j += 32u) {
    \\        y[base + j] = bf(x[base + j] * inv * w[j], round_bf);
    \\    }
    \\}
    \\// RMSNorm backward dx: 1 SIMD group per row.
    \\kernel void m5g_rms_dx(P, IN(1,x), IN(2,w), IN(3,inv_rms), IN(4,dy), OUT(5,dx), ID) {
    \\    uint row = id / 32u, lane = id % 32u, D = p[0], add_dx = p[1];
    \\    uint base = row * D;
    \\    float inv = inv_rms[row];
    \\    float proj = 0.f;
    \\    for (uint j = lane; j < D; j += 32u) {
    \\        proj += dy[base + j] * w[j] * x[base + j];
    \\    }
    \\    proj = simd_sum(proj);
    \\    float coeff = inv * inv * inv * proj / float(D);
    \\    for (uint j = lane; j < D; j += 32u) {
    \\        float g = dy[base + j] * w[j] * inv - x[base + j] * coeff;
    \\        dx[base + j] = add_dx ? (dx[base + j] + g) : g;
    \\    }
    \\}
    \\// RMSNorm backward dw: 1 thread per column, zero atomics.
    \\kernel void m5g_rms_dw(P, IN(1,x), IN(2,inv_rms), IN(3,dy), OUT(4,dw), ID) {
    \\    uint D = p[0], R = p[1], add_dw = p[2];
    \\    if (id >= D) return;
    \\    float acc = 0.f;
    \\    for (uint r = 0u; r < R; r++) {
    \\        acc += dy[r * D + id] * x[r * D + id] * inv_rms[r];
    \\    }
    \\    dw[id] = add_dw ? (dw[id] + acc) : acc;
    \\}
    \\
    \\// Wide residual read forward: 1 SIMD group per token row.
    \\kernel void m5g_wide_read_fwd(P, IN(1,x), IN(2,l), IN(3,w), OUT(4,mix), OUT(5,y), ID) {
    \\    uint row = id / 32u, lane = id % 32u;
    \\    uint D = p[0], S = p[1], B = p[3], o = row * D;
    \\    float eps = as_type<float>(p[2]);
    \\    float ss = 0.f;
    \\    for (uint i = lane; i < D; i += 32u) {
    \\        float v = 0.f;
    \\        for (uint j = 0u; j < S; j++) v = fma(sig(l[j]), x[(row * S + j) * D + i], v);
    \\        v = bf(v, B);
    \\        mix[o + i] = v;
    \\        ss += v * v;
    \\    }
    \\    ss = simd_sum(ss);
    \\    float r = 1.f / precise::sqrt(ss / float(D) + eps);
    \\    for (uint i = lane; i < D; i += 32u) {
    \\        y[o + i] = bf(mix[o + i] * r * bf(w[i], B), B);
    \\    }
    \\}
    \\// Wide residual read backward: 1 SIMD group per token row.
    \\kernel void m5g_wide_read_bwd(P, IN(1,x), IN(2,l), IN(3,w), OUT(4,mix), IN(5,dy), OUT(6,dx), OUT(7,dl), OUT(8,dw), ID) {
    \\    uint row = id / 32u, lane = id % 32u;
    \\    uint D = p[0], S = p[1], B = p[3], add_dx = p[4], o = row * D;
    \\    float eps = as_type<float>(p[2]);
    \\    float ss = 0.f, dp = 0.f;
    \\    for (uint i = lane; i < D; i += 32u) {
    \\        float v = 0.f;
    \\        for (uint j = 0u; j < S; j++) v = fma(sig(l[j]), x[(row * S + j) * D + i], v);
    \\        v = bf(v, B);
    \\        mix[o + i] = v;
    \\        ss += v * v;
    \\        dp += v * dy[o + i] * bf(w[i], B);
    \\    }
    \\    ss = simd_sum(ss);
    \\    dp = simd_sum(dp);
    \\    float r = 1.f / precise::sqrt(ss / float(D) + eps);
    \\    float3 sums = 0.f;
    \\    for (uint i = lane; i < D; i += 32u) {
    \\        float v = mix[o + i];
    \\        add(dw + i, dy[o + i] * v * r);
    \\        float g = r * (dy[o + i] * bf(w[i], B) - v * r * r * dp / float(D));
    \\        for (uint j = 0u; j < S; j++) {
    \\            uint k = (row * S + j) * D + i;
    \\            float a = sig(l[j]);
    \\            dx[k] = add_dx ? (dx[k] + a * g) : (a * g);
    \\            float z = g * x[k] * a * (1.f - a);
    \\            if (S == 3u) sums[j] += z; else add(dl + j, z);
    \\        }
    \\    }
    \\    if (S == 3u) {
    \\        for (uint j = 0u; j < 3u; j++) {
    \\            float ssum = simd_sum(sums[j]);
    \\            if (lane == 0u) add(dl + j, ssum);
    \\        }
    \\    }
    \\}
    \\// Wide residual write forward: 1 thread per (token, dim).
    \\kernel void m5g_wide_write_fwd(P, IN(1,x), IN(2,y), IN(3,w), IN(4,r), OUT(5,z), ID) {
    \\    uint D = p[0], S = p[1], total = p[3];
    \\    if (id >= total) return;
    \\    float mf = as_type<float>(p[2]);
    \\    uint row = id / D, d = id % D;
    \\    float yv = y[id];
    \\    for (uint j = 0u; j < S; j++) {
    \\        uint k = (row * S + j) * D + d;
    \\        float a = sig(w[j]), b = sig(-r[j]), keep = fma(-mf, b, 1.f);
    \\        z[k] = fma(yv, 2.f * a, x[k] * keep);
    \\    }
    \\}
    \\// Wide residual write backward: 1 thread per (token, dim), SIMD-reduced dw/dr.
    \\kernel void m5g_wide_write_bwd(P, IN(1,x), IN(2,y), IN(3,w), IN(4,r), IN(5,dz), OUT(6,dx), OUT(7,dy), OUT(8,dw), OUT(9,dr),
    \\                               ID, uint lane [[thread_index_in_simdgroup]]) {
    \\    uint D = p[0], S = p[1], total = p[3], add_dx = p[4], add_dy = p[5];
    \\    float mf = as_type<float>(p[2]);
    \\    bool active = id < total;
    \\    uint row = active ? (id / D) : 0u;
    \\    uint d = active ? (id % D) : 0u;
    \\    float yv = active ? y[id] : 0.f;
    \\    float sum = 0.f;
    \\    for (uint j = 0u; j < S; j++) {
    \\        float a = sig(w[j]), b = sig(-r[j]), keep = fma(-mf, b, 1.f);
    \\        float gw_local = 0.f, gr_local = 0.f;
    \\        if (active) {
    \\            uint k = (row * S + j) * D + d;
    \\            float dzv = dz[k];
    \\            dx[k] = add_dx ? (dx[k] + dzv * keep) : (dzv * keep);
    \\            sum += dzv * 2.f * a;
    \\            gw_local = dzv * yv * 2.f * a * (1.f - a);
    \\            gr_local = dzv * x[k] * mf * b * (1.f - b);
    \\        }
    \\        float gw = simd_sum(gw_local);
    \\        float gr = simd_sum(gr_local);
    \\        if (lane == 0u) { add(dw + j, gw); add(dr + j, gr); }
    \\    }
    \\    if (active) dy[id] = add_dy ? (dy[id] + sum) : sum;
    \\}
    \\
    \\// Capped squared ReLU (hard / dense / routed) forward & backward.
    \\kernel void m5g_activation(P, IN(1,x), OUT(2,y), IN(3,dy), ID) {
    \\    uint n = p[0], mode = p[1], is_bwd = p[2], add_out = p[3];
    \\    if (id >= n) return;
    \\    float v = x[id], t = precise::tanh(bf(v, 1u) / 16.f);
    \\    float a = mode ? max(0.f, bf(16.f * t, mode == 2u)) : clamp(v, 0.f, 16.f);
    \\    float slope = mode ? (1.f - t * t) : float(v > 0.f && v < 16.f);
    \\    float res = is_bwd ? (dy[id] * 2.f * a * slope) : bf(a * a, mode != 0u);
    \\    y[id] = (is_bwd && add_out) ? (y[id] + res) : res;
    \\}
    \\
    \\// In-register SIMD WHT-128 + scale multiply (supports f16/f32 scales or SplitMix64 signs).
    \\kernel void m5g_hadamard128(P, IN(1,x), OUT(2,y), device const uchar* sc_raw [[buffer(3)]], OUT(4,raw_out), ID) {
    \\    uint D = p[0], scale_before = p[1], mode = p[2], round_bf = p[3], write_raw = p[4], add_y = p[5];
    \\    uint base = id * 4u;
    \\    float4 s;
    \\    for (uint i = 0u; i < 4u; i++) {
    \\        uint k = (base + i) % D;
    \\        if (mode == 0u) {
    \\            ulong z = ulong(k) + 0x9E3779B97F4A7C15ul;
    \\            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    \\            z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    \\            s[i] = ((z ^ (z >> 31)) & 1ul) ? -1.f : 1.f;
    \\        } else if (mode == 1u) {
    \\            s[i] = float(((device const half*)sc_raw)[k]);
    \\        } else if (mode == 2u) {
    \\            s[i] = ((device const float*)sc_raw)[k];
    \\        } else {
    \\            s[i] = 1.f;
    \\        }
    \\    }
    \\    float4 a = ((device const float4*)x)[id];
    \\    if (scale_before) a *= s;
    \\    a = float4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
    \\    a = float4(a.xy + a.zw, a.xy - a.zw);
    \\    for (uint step = 1u; step < 32u; step *= 2u) {
    \\        float4 b = simd_shuffle_xor(a, ushort(step));
    \\        a = (id & step) ? (b - a) : (a + b);
    \\    }
    \\    a *= 0.08838834764831845f;
    \\    if (write_raw) ((device float4*)raw_out)[id] = a;
    \\    if (!scale_before) a *= s;
    \\    for (uint i = 0u; i < 4u; i++) {
    \\        float val = bf(a[i], round_bf);
    \\        y[base + i] = add_y ? (y[base + i] + val) : val;
    \\    }
    \\}
    \\// Column reduction: dst[k] (+)= sum_{r=0..R-1} a[r*D+k] * b[r*D+k].
    \\kernel void m5g_reduce_col(P, IN(1,a), IN(2,b), OUT(3,dst), ID) {
    \\    uint D = p[0], R = p[1], add_dst = p[2];
    \\    if (id >= D) return;
    \\    float acc = 0.f;
    \\    for (uint r = 0u; r < R; r++) acc += a[r * D + id] * b[r * D + id];
    \\    dst[id] = add_dst ? (dst[id] + acc) : acc;
    \\}
    \\
    \\// Router top-K forward: 1 thread per token, exact tie-breaking (lower expert id wins).
    \\kernel void m5g_router_topk(P, IN(1,logits), IN(2,bias), device uint* topk_ids [[buffer(3)]], OUT(4,topk_w), ID) {
    \\    uint T = p[0], E = p[1], K = p[2], score_space = p[4];
    \\    float routed_scale = as_type<float>(p[3]);
    \\    if (id >= T) return;
    \\    device const float* row = logits + id * E;
    \\    float best_s[16];
    \\    uint best_id[16];
    \\    for (uint j = 0u; j < K; j++) { best_s[j] = -INFINITY; best_id[j] = 0xffffffffu; }
    \\    for (uint e = 0u; e < E; e++) {
    \\        float sc = (score_space ? sig(row[e]) : row[e]) + bias[e];
    \\        if (sc > best_s[K - 1u] || (sc == best_s[K - 1u] && e < best_id[K - 1u])) {
    \\            uint j = K - 1u;
    \\            while (j > 0u && (sc > best_s[j - 1u] || (sc == best_s[j - 1u] && e < best_id[j - 1u]))) {
    \\                best_s[j] = best_s[j - 1u];
    \\                best_id[j] = best_id[j - 1u];
    \\                j--;
    \\            }
    \\            best_s[j] = sc;
    \\            best_id[j] = e;
    \\        }
    \\    }
    \\    float w_sum = 0.f;
    \\    float w[16];
    \\    for (uint j = 0u; j < K; j++) {
    \\        uint eid = best_id[j];
    \\        if (eid >= E) {
    \\            eid = j < E ? j : 0u;
    \\            topk_ids[id * K + j] = eid;
    \\            w[j] = 0.f;
    \\        } else {
    \\            topk_ids[id * K + j] = eid;
    \\            w[j] = sig(row[eid]);
    \\            w_sum += w[j];
    \\        }
    \\    }
    \\    float scale = (w_sum > 0.f && isfinite(w_sum)) ? (routed_scale / w_sum) : 0.f;
    \\    for (uint j = 0u; j < K; j++) topk_w[id * K + j] = w[j] * scale;
    \\}
    \\// Router weighted mix forward: y[t,d] = bf(sum_{j<K} w[t,j] * exp_out[(t*K+j)*D + d], round_bf).
    \\kernel void m5g_router_mix_fwd(P, IN(1,exp_out), IN(2,topk_w), OUT(3,y), ID) {
    \\    uint D = p[0], K = p[1], total = p[2], round_bf = p[3];
    \\    if (id >= total) return;
    \\    uint row = id / D, d = id % D;
    \\    float acc = 0.f;
    \\    for (uint j = 0u; j < K; j++) acc = fma(topk_w[row * K + j], exp_out[(row * K + j) * D + d], acc);
    \\    y[id] = bf(acc, round_bf);
    \\}
    \\// Router weighted mix backward w.r.t. expert outputs.
    \\kernel void m5g_router_mix_bwd_exp(P, IN(1,dy), IN(2,topk_w), OUT(3,d_exp), ID) {
    \\    uint D = p[0], K = p[1], total = p[2];
    \\    if (id >= total) return;
    \\    uint slot = id / D, d = id % D, row = slot / K;
    \\    d_exp[id] = dy[row * D + d] * topk_w[slot];
    \\}
    \\// Router weighted mix backward w.r.t. router logits: 1 SIMD group per token.
    \\kernel void m5g_router_mix_bwd_logits(P, IN(1,dy), IN(2,exp_out), IN(3,logits),
    \\                                      device const uint* topk_ids [[buffer(4)]], IN(5,topk_w), OUT(6,d_logits), ID) {
    \\    uint row = id / 32u, lane = id % 32u;
    \\    uint D = p[0], K = p[1], E = p[2], add_dl = p[4];
    \\    float routed_scale = as_type<float>(p[3]);
    \\    if (!add_dl) {
    \\        for (uint e = lane; e < E; e += 32u) d_logits[row * E + e] = 0.f;
    \\        simdgroup_barrier(mem_flags::mem_device);
    \\    }
    \\    float dw[16];
    \\    for (uint j = 0u; j < K; j++) {
    \\        float acc = 0.f;
    \\        uint base_e = (row * K + j) * D;
    \\        uint base_y = row * D;
    \\        for (uint d = lane; d < D; d += 32u) acc += dy[base_y + d] * exp_out[base_e + d];
    \\        dw[j] = simd_sum(acc);
    \\    }
    \\    if (lane == 0u) {
    \\        float avg = 0.f;
    \\        for (uint j = 0u; j < K; j++) avg += dw[j] * topk_w[row * K + j];
    \\        avg /= routed_scale;
    \\        for (uint j = 0u; j < K; j++) {
    \\            uint eid = topk_ids[row * K + j];
    \\            float wj = topk_w[row * K + j];
    \\            if (wj == 0.f || eid >= E) continue;
    \\            uint idx = row * E + eid;
    \\            d_logits[idx] += (dw[j] - avg) * wj * (1.f - sig(logits[idx]));
    \\        }
    \\    }
    \\}
    \\
    \\// GDP depthwise conv1d (kernel size 4) fwd/bwd.
    \\kernel void m5g_gdp_conv(P, IN(1,x), IN(2,w), OUT(3,y), IN(4,dy), OUT(5,dx), OUT(6,dw), ID) {
    \\    uint C = p[0], T = p[1], is_bwd = p[2];
    \\    if (id >= C) return;
    \\    for (uint t = 0u; t < T; t++) {
    \\        uint i = t * C + id;
    \\        float v = 0.f;
    \\        for (uint j = min(t, 3u);; j--) {
    \\            v = fma(x[i - j * C], w[4u * id + 3u - j], v);
    \\            if (!j) break;
    \\        }
    \\        if (!is_bwd) y[i] = silu(v);
    \\        else for (uint j = 0u; j <= min(t, 3u); j++) {
    \\            float g = dy[i] * dsilu(v);
    \\            dx[i - j * C] += g * w[4u * id + 3u - j];
    \\            dw[4u * id + 3u - j] += g * x[i - j * C];
    \\        }
    \\    }
    \\}
    \\// GDP gated RMSNorm fwd/bwd.
    \\kernel void m5g_gdp_gate(P, IN(1,x), IN(2,g), IN(3,w), OUT(4,y), IN(5,dy), OUT(6,dx), OUT(7,dg), OUT(8,dw), ID) {
    \\    uint D = p[0], H = p[1], pre = p[3], is_bwd = p[4], round_bf = p[5];
    \\    float ss = 0.f, dp = 0.f;
    \\    for (uint j = 0u; j < D; j++) {
    \\        uint i = id * D + j, k = (id % H) * D + j;
    \\        float a = silu(g[i]), v = pre ? x[i] : (x[i] * a);
    \\        ss += v * v;
    \\        if (is_bwd) dp += v * dy[i] * w[k] * (pre ? a : 1.f);
    \\    }
    \\    float r = 1.f / precise::sqrt(ss / float(D) + as_type<float>(p[2]));
    \\    for (uint j = 0u; j < D; j++) {
    \\        uint i = id * D + j, k = (id % H) * D + j;
    \\        float a = silu(g[i]), v = pre ? x[i] : (x[i] * a);
    \\        if (!is_bwd) y[i] = bf(v * r * w[k] * (pre ? a : 1.f), round_bf);
    \\        else {
    \\            float b = dy[i] * w[k], z = r * (b * (pre ? a : 1.f) - v * r * r * dp / float(D));
    \\            dx[i] = pre ? z : (z * a);
    \\            dg[i] = (pre ? (b * r) : z) * x[i] * dsilu(g[i]);
    \\            add(dw + k, dy[i] * v * r * (pre ? a : 1.f));
    \\        }
    \\    }
    \\}
    \\// GDP recurrence SIMD path (dk == 128).
    \\kernel void m5g_gdp_simd(P, IN(1,q), IN(2,k), IN(3,v), IN(4,beta), IN(5,decay), IN(6,a), IN(7,bias),
    \\                         OUT(8,state), OUT(9,y), IN(10,dy), OUT(11,dq), OUT(12,dk), OUT(13,dv),
    \\                         OUT(14,db), OUT(15,dd), OUT(16,da), OUT(17,di), ID) {
    \\    uint T = p[0], H = p[1], V = p[3], R = p[4], h = id / 32u / V, l = id / 32u % V, lane = id % 32u;
    \\    float limit = as_type<float>(p[5]);
    \\    float4 ds = 0.f, prev = 0.f;
    \\    for (uint step = 0u; step < T; step++) {
    \\        uint t = p[6] ? (T - 1u - step) : step, j = t * H + h, o = j * V + l;
    \\        uint base = o * 32u + lane;
    \\        float u = decay[j] + bias[h], aexp = precise::exp(a[h]);
    \\        float logd = -aexp * (u > 20.f ? u : precise::log(1.f + precise::exp(u)));
    \\        float f = precise::exp(max(limit, logd));
    \\        float4 s[4], key[3];
    \\        float delta[3], res[3], kn[3];
    \\        if (p[6]) prev = t ? ((device float4*)state)[base - H * V * 32u] : float4(0.f);
    \\        s[0] = prev * f;
    \\        float4 qr = ((device const float4*)q)[j * 32u + lane];
    \\        float qn = 0.08838834764831845f / precise::sqrt(simd_sum(dot(qr, qr)) + 1e-6f);
    \\        for (uint m = 0u; m < R; m++) {
    \\            uint z = j * R + m;
    \\            float4 raw = ((device const float4*)k)[z * 32u + lane];
    \\            kn[m] = 1.f / precise::sqrt(simd_sum(dot(raw, raw)) + 1e-6f);
    \\            key[m] = raw * kn[m];
    \\            res[m] = v[z * V + l] - simd_sum(dot(key[m], s[m]));
    \\            delta[m] = sig(beta[z]) * res[m];
    \\            s[m + 1u] = s[m] + delta[m] * key[m];
    \\        }
    \\        prev = s[R];
    \\        float outv = simd_sum(dot(prev, qr * qn));
    \\        if (!p[6]) {
    \\            ((device float4*)state)[base] = prev;
    \\            if (!lane) y[o] = outv;
    \\            continue;
    \\        }
    \\        ds += dy[o] * (qr * qn);
    \\        float4 grad = dy[o] * qn * (prev - qr * qn * 128.f * outv);
    \\        for (uint i = 0u; i < 4u; i++) add(dq + j * 128u + lane * 4u + i, grad[i]);
    \\        for (uint m = R; m-- > 0u;) {
    \\            uint z = j * R + m;
    \\            float b = sig(beta[z]), dv0 = b * simd_sum(dot(ds, key[m]));
    \\            if (!lane) {
    \\                dv[z * V + l] = dv0;
    \\                add(db + z, dv0 * (1.f - b) * res[m]);
    \\            }
    \\            float4 g = delta[m] * ds - dv0 * s[m];
    \\            g = kn[m] * (g - key[m] * simd_sum(dot(key[m], g)));
    \\            for (uint i = 0u; i < 4u; i++) add(dk + z * 128u + lane * 4u + i, g[i]);
    \\            ds -= dv0 * key[m];
    \\        }
    \\        float df = simd_sum(dot(ds, s[0]));
    \\        ds *= f;
    \\        if (!lane && logd > limit) {
    \\            float du = -df * aexp * (u > 20.f ? 1.f : sig(u));
    \\            add(da + h, df * logd); add(dd + j, du); add(di + h, du);
    \\        }
    \\    }
    \\}
    \\// GDP recurrence general path (dk <= 128).
    \\kernel void m5g_gdp_step(P, IN(1,q), IN(2,k), IN(3,v), IN(4,beta), IN(5,decay), IN(6,a), IN(7,bias),
    \\                         OUT(8,state), OUT(9,y), IN(10,dy), OUT(11,dq), OUT(12,dk), OUT(13,dv),
    \\                         OUT(14,db), OUT(15,dd), OUT(16,da), OUT(17,di), ID) {
    \\    uint T = p[0], H = p[1], D = p[2], V = p[3], R = p[4], h = id / V, l = id % V;
    \\    float limit = as_type<float>(p[5]), ds[128] = {}, s[4][128], key[128], delta[3], res[3], kn[3];
    \\    for (uint step = 0u; step < T; step++) {
    \\        uint t = p[6] ? (T - 1u - step) : step, j = t * H + h, o = j * V + l;
    \\        size_t base = size_t(o) * D;
    \\        float u = decay[j] + bias[h], aexp = precise::exp(a[h]);
    \\        float logd = -aexp * (u > 20.f ? u : precise::log(1.f + precise::exp(u)));
    \\        float f = precise::exp(max(limit, logd)), ss = 0.f;
    \\        for (uint i = 0u; i < D; i++) {
    \\            s[0][i] = t ? state[base - H * V * D + i] * f : 0.f;
    \\            ss += q[j * D + i] * q[j * D + i];
    \\        }
    \\        float qn = (1.f / precise::sqrt(float(D))) / precise::sqrt(ss + 1e-6f);
    \\        for (uint m = 0u; m < R; m++) {
    \\            uint z = j * R + m; float kk = 0.f, dp = 0.f;
    \\            for (uint i = 0u; i < D; i++) kk += k[z * D + i] * k[z * D + i];
    \\            kn[m] = 1.f / precise::sqrt(kk + 1e-6f);
    \\            for (uint i = 0u; i < D; i++) { key[i] = k[z * D + i] * kn[m]; dp += key[i] * s[m][i]; }
    \\            res[m] = v[z * V + l] - dp;
    \\            delta[m] = sig(beta[z]) * res[m];
    \\            for (uint i = 0u; i < D; i++) s[m + 1u][i] = s[m][i] + delta[m] * key[i];
    \\        }
    \\        float outv = 0.f;
    \\        for (uint i = 0u; i < D; i++) {
    \\            float qi = q[j * D + i] * qn;
    \\            outv += s[R][i] * qi;
    \\            if (!p[6]) state[base + i] = s[R][i];
    \\            else ds[i] += dy[o] * qi;
    \\        }
    \\        if (!p[6]) { y[o] = outv; continue; }
    \\        for (uint i = 0u; i < D; i++) add(dq + j * D + i, dy[o] * qn * (s[R][i] - q[j * D + i] * qn * float(D) * outv));
    \\        for (uint m = R; m-- > 0u;) {
    \\            uint z = j * R + m; float ddlt = 0.f, proj = 0.f;
    \\            for (uint i = 0u; i < D; i++) { key[i] = k[z * D + i] * kn[m]; ddlt += ds[i] * key[i]; }
    \\            float b = sig(beta[z]), dv0 = b * ddlt;
    \\            dv[z * V + l] = dv0;
    \\            add(db + z, dv0 * (1.f - b) * res[m]);
    \\            for (uint i = 0u; i < D; i++) proj += key[i] * (delta[m] * ds[i] - dv0 * s[m][i]);
    \\            for (uint i = 0u; i < D; i++) {
    \\                add(dk + z * D + i, kn[m] * (delta[m] * ds[i] - dv0 * s[m][i] - key[i] * proj));
    \\                ds[i] -= dv0 * key[i];
    \\            }
    \\        }
    \\        float df = 0.f;
    \\        for (uint i = 0u; i < D; i++) { df += ds[i] * s[0][i]; ds[i] *= f; }
    \\        if (logd > limit) {
    \\            float du = -df * aexp * (u > 20.f ? 1.f : sig(u));
    \\            add(da + h, df * logd); add(dd + j, du); add(di + h, du);
    \\        }
    \\    }
    \\}
    \\
    \\// DSA indexer causal scores.
    \\kernel void m5g_index(P, IN(1,q), IN(2,k), IN(3,w), OUT(4,scores), ID) {
    \\    uint j = id % p[0], r = id / p[0], D = p[2];
    \\    if (j > p[3] + r) { scores[id] = 0.f; return; }
    \\    float sum = 0.f;
    \\    for (uint i = r * p[1]; i < (r + 1u) * p[1]; i++) {
    \\        float dp = 0.f;
    \\        for (uint l = 0u; l < D; l++) dp += q[i * D + l] * k[j * D + l];
    \\        sum += bf(w[i], p[5]) * as_type<float>(p[4]) * max(0.f, dp);
    \\    }
    \\    scores[id] = sum;
    \\}
    \\// Interleaved RoPE on trailing 2*rd channels.
    \\kernel void m5g_rope(P, IN(1,x), OUT(2,y), IN(3,c), IN(4,s), ID) {
    \\    uint i = id * p[0], start = i + p[0] - 2u * p[2];
    \\    for (; i < start; i++) y[i] = x[i];
    \\    for (uint j = 0u; j < p[2]; j++, i += 2u) {
    \\        uint k = (id / p[1]) * p[2] + j;
    \\        float sn = p[3] ? -s[k] : s[k];
    \\        float a = x[i], b = x[i + 1u];
    \\        y[i] = a * c[k] - b * sn;
    \\        y[i + 1u] = a * sn + b * c[k];
    \\    }
    \\}
    \\// Sparse MQA attention fwd/bwd.
    \\kernel void m5g_fp8_blocks(P, IN(1,x), OUT(2,y), ID) {
    \\    uint blk = id / 32u, l = id % 32u;
    \\    uint base = blk * 128u;
    \\    float v0 = bf(x[base + l], 1u);
    \\    float v1 = bf(x[base + l + 32u], 1u);
    \\    float v2 = bf(x[base + l + 64u], 1u);
    \\    float v3 = bf(x[base + l + 96u], 1u);
    \\    float peak = simd_max(max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))));
    \\    float scale = as_type<float>((as_type<uint>(peak / 448.f) + 0x7fffffu) & 0x7f800000u);
    \\    float vals[4] = { v0, v1, v2, v3 };
    \\    for (uint i = 0u; i < 4u; i++) {
    \\        float a = (scale == 0.f) ? 0.f : (vals[i] / scale);
    \\        float aa = fabs(a);
    \\        uint b = as_type<uint>(aa);
    \\        uint m = (b < (121u << 23u)) ? (as_type<uint>(aa + 16384.f) & 127u) : min(126u, ((b + 0x7ffffu + ((b >> 20u) & 1u)) >> 20u) - 960u);
    \\        float val = (m < 8u) ? (float(m) / 512.f) : as_type<float>((m + 960u) << 20u);
    \\        y[base + l + i * 32u] = (a < 0.f) ? (-val * scale) : (val * scale);
    \\    }
    \\}
    \\
    \\kernel void m5g_attend(P, IN(1,q), IN(2,k), IN(3,v), device const uint* u_idx [[buffer(4)]],
    \\                       OUT(5,y), IN(6,dy), OUT(7,dq), OUT(8,dk), OUT(9,dv), ID) {
    \\    uint t = id / p[0], D = p[1], n = p[2], o = id * D;
    \\    float scale = as_type<float>(p[3]), peak = -INFINITY, sum = 0.f, mean = 0.f;
    \\    if (!p[4]) { for (uint l = 0u; l < D; l++) y[o + l] = 0.f; }
    \\    else { for (uint l = 0u; l < D; l++) dq[o + l] = 0.f; }
    \\    for (uint j = 0u; j < min(n, t + 1u); j++) {
    \\        uint b = u_idx[t * n + j] * D;
    \\        float z = 0.f, dp = 0.f;
    \\        for (uint l = 0u; l < D; l++) {
    \\            z += q[o + l] * k[b + l];
    \\            if (p[4]) dp += dy[o + l] * v[b + l];
    \\        }
    \\        z *= scale;
    \\        float m = max(peak, z), old = sum > 0.f ? precise::exp(peak - m) : 0.f, w = precise::exp(z - m);
    \\        sum = sum * old + w;
    \\        if (p[4]) mean = mean * old + w * dp;
    \\        else for (uint l = 0u; l < D; l++) y[o + l] = y[o + l] * old + w * v[b + l];
    \\        peak = m;
    \\    }
    \\    if (!p[4]) {
    \\        for (uint l = 0u; l < D; l++) y[o + l] = bf(y[o + l] / sum, p[5]);
    \\        return;
    \\    }
    \\    for (uint j = 0u; j < min(n, t + 1u); j++) {
    \\        uint b = u_idx[t * n + j] * D;
    \\        float z = 0.f, dp = 0.f;
    \\        for (uint l = 0u; l < D; l++) { z += q[o + l] * k[b + l]; dp += dy[o + l] * v[b + l]; }
    \\        float w = precise::exp(z * scale - peak) / sum, g = w * (dp - mean / sum) * scale;
    \\        for (uint l = 0u; l < D; l++) {
    \\            dq[o + l] += g * k[b + l];
    \\            add(dk + b + l, g * q[o + l]);
    \\            add(dv + b + l, w * dy[o + l]);
    \\        }
    \\    }
    \\}
;

// --- Elementwise, Utility & Exact Unscale Ops (CB-coalesced) ---

pub fn zeroGpu(stream: *CmdStream, dst: GpuBuf, count: usize) !void {
    if (count == 0) return;
    if (dst.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encode1D("m5g_zero", count, .{count}, &.{dst});
}

pub fn copyGpu(stream: *CmdStream, src: GpuBuf, dst: GpuBuf, count: usize) !void {
    if (count == 0) return;
    if (src.len_bytes < count * @sizeOf(f32) or dst.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encode1D("m5g_copy", count, .{count}, &.{ src, dst });
}

pub fn axpyGpu(stream: *CmdStream, y: GpuBuf, x: GpuBuf, alpha: f32, count: usize) !void {
    if (count == 0) return;
    if (y.len_bytes < count * @sizeOf(f32) or x.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encode1D("m5g_axpy", count, .{ count, bits(alpha) }, &.{ y, x });
}

pub fn scaleAddGpu(stream: *CmdStream, dst: GpuBuf, a: GpuBuf, alpha: f32, b: GpuBuf, beta: f32, count: usize) !void {
    if (count == 0) return;
    if (dst.len_bytes < count * @sizeOf(f32) or a.len_bytes < count * @sizeOf(f32) or b.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encode1D("m5g_scale_add", count, .{ count, bits(alpha), bits(beta) }, &.{ dst, a, b });
}

pub fn roundBf16Gpu(stream: *CmdStream, x: GpuBuf, count: usize) !void {
    if (count == 0) return;
    if (x.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    try stream.encode1D("m5g_round_bf16", count, .{count}, &.{x});
}

/// Exact 53-bit IEEE-754 RNE `f32(@as(f64, src[i]) / divisor)` on GPU.
pub fn unscaleF32Gpu(stream: *CmdStream, dst: GpuBuf, src: GpuBuf, divisor: f64, count: usize, add_dst: bool) !void {
    if (count == 0) return;
    if (dst.len_bytes < count * @sizeOf(f32) or src.len_bytes < count * @sizeOf(f32)) return error.InvalidShape;
    const d_bits: u64 = @bitCast(divisor);
    const d_lo: u32 = @truncate(d_bits);
    const d_hi: u32 = @truncate(d_bits >> 32);
    try stream.encode1D("m5g_unscale_f32", count, .{ count, d_lo, d_hi, @intFromBool(add_dst) }, &.{ dst, src });
}

// --- RMSNorm Ops (CB-coalesced) ---

pub fn rmsnormFwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    weight: GpuBuf,
    y: GpuBuf,
    inv_rms: GpuBuf,
    num_rows: usize,
    dim: usize,
    eps: f32,
    round_bf16: bool,
) !void {
    if (num_rows == 0 or dim == 0 or !(eps > 0)) return error.InvalidShape;
    if (x.len_bytes < num_rows * dim * 4 or weight.len_bytes < dim * 4 or y.len_bytes < num_rows * dim * 4 or inv_rms.len_bytes < num_rows * 4) return error.InvalidShape;
    try stream.encodeSimdRows("m5g_rms_fwd", num_rows, .{ dim, bits(eps), @intFromBool(round_bf16) }, &.{ x, weight, y, inv_rms });
}

pub fn rmsnormBwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    weight: GpuBuf,
    inv_rms: GpuBuf,
    dy: GpuBuf,
    dx: GpuBuf,
    d_weight: GpuBuf,
    num_rows: usize,
    dim: usize,
    add_dx: bool,
    add_dw: bool,
) !void {
    if (num_rows == 0 or dim == 0) return error.InvalidShape;
    if (x.len_bytes < num_rows * dim * 4 or weight.len_bytes < dim * 4 or inv_rms.len_bytes < num_rows * 4 or
        dy.len_bytes < num_rows * dim * 4 or dx.len_bytes < num_rows * dim * 4 or d_weight.len_bytes < dim * 4) return error.InvalidShape;
    try stream.encodeSimdRows("m5g_rms_dx", num_rows, .{ dim, @intFromBool(add_dx) }, &.{ x, weight, inv_rms, dy, dx });
    try stream.encode1D("m5g_rms_dw", dim, .{ dim, num_rows, @intFromBool(add_dw) }, &.{ x, inv_rms, dy, d_weight });
}

// --- Wide Residual Read/Write Ops (CB-coalesced) ---

pub fn wideResReadGpu(
    stream: *CmdStream,
    x: GpuBuf,
    logits: GpuBuf,
    weight: GpuBuf,
    y: GpuBuf,
    t: usize,
    s: usize,
    dim: usize,
    eps: f32,
    round_bf16: bool,
) !void {
    if (t == 0 or s == 0 or dim == 0 or !(eps > 0)) return error.InvalidShape;
    if (x.len_bytes < t * s * dim * 4 or logits.len_bytes < s * 4 or weight.len_bytes < dim * 4 or y.len_bytes < t * dim * 4) return error.InvalidShape;
    const mix = try stream.allocScratch(f32, t * dim);
    try stream.encodeSimdRows("m5g_wide_read_fwd", t, .{ dim, s, bits(eps), @intFromBool(round_bf16) }, &.{ x, logits, weight, mix, y });
}

pub fn wideResReadBwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    logits: GpuBuf,
    weight: GpuBuf,
    dy: GpuBuf,
    dx: GpuBuf,
    d_logits: GpuBuf,
    d_weight: GpuBuf,
    t: usize,
    s: usize,
    dim: usize,
    eps: f32,
    round_bf16: bool,
    add_dx: bool,
    add_grads: bool,
) !void {
    if (t == 0 or s == 0 or dim == 0 or !(eps > 0)) return error.InvalidShape;
    if (x.len_bytes < t * s * dim * 4 or logits.len_bytes < s * 4 or weight.len_bytes < dim * 4 or
        dy.len_bytes < t * dim * 4 or dx.len_bytes < t * s * dim * 4 or d_logits.len_bytes < s * 4 or d_weight.len_bytes < dim * 4) return error.InvalidShape;
    if (!add_grads) {
        try zeroGpu(stream, d_logits, s);
        try zeroGpu(stream, d_weight, dim);
    }
    const mix = try stream.allocScratch(f32, t * dim);
    try stream.encodeSimdRows("m5g_wide_read_bwd", t, .{ dim, s, bits(eps), @intFromBool(round_bf16), @intFromBool(add_dx) }, &.{ x, logits, weight, mix, dy, dx, d_logits, d_weight });
}

pub fn wideResWriteGpu(
    stream: *CmdStream,
    x: GpuBuf,
    y: GpuBuf,
    write_logits: GpuBuf,
    retention: GpuBuf,
    z: GpuBuf,
    t: usize,
    s: usize,
    dim: usize,
    max_forget: f32,
) !void {
    if (t == 0 or s == 0 or dim == 0) return error.InvalidShape;
    if (x.len_bytes < t * s * dim * 4 or y.len_bytes < t * dim * 4 or write_logits.len_bytes < s * 4 or
        retention.len_bytes < s * 4 or z.len_bytes < t * s * dim * 4) return error.InvalidShape;
    const total = t * dim;
    try stream.encode1D("m5g_wide_write_fwd", total, .{ dim, s, bits(max_forget), total }, &.{ x, y, write_logits, retention, z });
}

pub fn wideResWriteBwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    y: GpuBuf,
    write_logits: GpuBuf,
    retention: GpuBuf,
    dz: GpuBuf,
    dx: GpuBuf,
    dy: GpuBuf,
    d_write: GpuBuf,
    d_retention: GpuBuf,
    t: usize,
    s: usize,
    dim: usize,
    max_forget: f32,
    add_dx: bool,
    add_dy: bool,
    add_grads: bool,
) !void {
    if (t == 0 or s == 0 or dim == 0) return error.InvalidShape;
    if (x.len_bytes < t * s * dim * 4 or y.len_bytes < t * dim * 4 or write_logits.len_bytes < s * 4 or
        retention.len_bytes < s * 4 or dz.len_bytes < t * s * dim * 4 or dx.len_bytes < t * s * dim * 4 or
        dy.len_bytes < t * dim * 4 or d_write.len_bytes < s * 4 or d_retention.len_bytes < s * 4) return error.InvalidShape;
    if (!add_grads) {
        try zeroGpu(stream, d_write, s);
        try zeroGpu(stream, d_retention, s);
    }
    const total = t * dim;
    const padded = std.mem.alignForward(usize, total, 32);
    try stream.encode1D("m5g_wide_write_bwd", padded, .{ dim, s, bits(max_forget), total, @intFromBool(add_dx), @intFromBool(add_dy) }, &.{ x, y, write_logits, retention, dz, dx, dy, d_write, d_retention });
}

// --- Activation Ops (CB-coalesced) ---

pub fn cappedSqReluFwdGpu(stream: *CmdStream, x: GpuBuf, y: GpuBuf, count: usize, mode: Ops.Cap) !void {
    if (count == 0) return;
    if (x.len_bytes < count * 4 or y.len_bytes < count * 4) return error.InvalidShape;
    try stream.encode1D("m5g_activation", count, .{ count, @intFromEnum(mode), 0, 0 }, &.{ x, y, x });
}

pub fn cappedSqReluBwdGpu(stream: *CmdStream, x: GpuBuf, dy: GpuBuf, dx: GpuBuf, count: usize, mode: Ops.Cap, add_dx: bool) !void {
    if (count == 0) return;
    if (x.len_bytes < count * 4 or dy.len_bytes < count * 4 or dx.len_bytes < count * 4) return error.InvalidShape;
    try stream.encode1D("m5g_activation", count, .{ count, @intFromEnum(mode), 1, @intFromBool(add_dx) }, &.{ x, dx, dy });
}

// --- In-Register SIMD WHT-128 + Scale Ops (CB-coalesced) ---

pub fn hadamard128MulFwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    scale: ?GpuBuf,
    y: GpuBuf,
    raw_out: ?GpuBuf,
    num_rows: usize,
    dim: usize,
    scale_is_f16: bool,
    scale_before: bool,
    round_bf16: bool,
) !void {
    if (num_rows == 0 or dim == 0 or dim % 128 != 0) return error.InvalidShape;
    if (x.len_bytes < num_rows * dim * 4 or y.len_bytes < num_rows * dim * 4) return error.InvalidShape;
    const mode: u32 = if (scale == null) 0 else if (scale_is_f16) 1 else 2;
    const threads = num_rows * (dim / 4);
    try stream.encode1D(
        "m5g_hadamard128",
        threads,
        .{ dim, @intFromBool(scale_before), mode, @intFromBool(round_bf16), @intFromBool(raw_out != null), 0 },
        &.{ x, y, scale orelse x, raw_out orelse y },
    );
}

pub fn hadamard128MulBwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    scale: ?GpuBuf,
    dy: GpuBuf,
    dx: GpuBuf,
    d_scale: ?GpuBuf,
    num_rows: usize,
    dim: usize,
    scale_is_f16: bool,
    scale_before: bool,
    add_dx: bool,
    add_dscale: bool,
) !void {
    if (num_rows == 0 or dim == 0 or dim % 128 != 0) return error.InvalidShape;
    if (x.len_bytes < num_rows * dim * 4 or dy.len_bytes < num_rows * dim * 4 or dx.len_bytes < num_rows * dim * 4) return error.InvalidShape;
    const mode: u32 = if (scale == null) 0 else if (scale_is_f16) 1 else 2;
    const threads = num_rows * (dim / 4);
    if (scale_before) {
        // Forward: y = H(x * s). Backward: raw = H(dy), dx (+)= raw * s, ds (+)= sum_r x * raw.
        const raw = if (d_scale != null) try stream.allocScratch(f32, num_rows * dim) else dx;
        try stream.encode1D(
            "m5g_hadamard128",
            threads,
            .{ dim, 0, mode, 0, @intFromBool(d_scale != null), @intFromBool(add_dx) },
            &.{ dy, dx, scale orelse dy, raw },
        );
        if (d_scale) |ds| {
            if (ds.len_bytes < dim * 4) return error.InvalidShape;
            try stream.encode1D("m5g_reduce_col", dim, .{ dim, num_rows, @intFromBool(add_dscale) }, &.{ x, raw, ds });
        }
    } else {
        // Forward: y = H(x) * s. Backward: dx (+)= H(dy * s), ds (+)= sum_r dy * H(x).
        try stream.encode1D(
            "m5g_hadamard128",
            threads,
            .{ dim, 1, mode, 0, 0, @intFromBool(add_dx) },
            &.{ dy, dx, scale orelse dy, dx },
        );
        if (d_scale) |ds| {
            if (ds.len_bytes < dim * 4) return error.InvalidShape;
            const raw = try stream.allocScratch(f32, num_rows * dim);
            // Compute raw = H(x) using identity signs (mode=3).
            try stream.encode1D(
                "m5g_hadamard128",
                threads,
                .{ dim, 0, 3, 0, 0, 0 },
                &.{ x, raw, x, raw },
            );
            try stream.encode1D("m5g_reduce_col", dim, .{ dim, num_rows, @intFromBool(add_dscale) }, &.{ dy, raw, ds });
        }
    }
}

/// Variant of `hadamard128MulBwdGpu` for `scale_before == false` when caller already saved `raw = H(x)`.
pub fn hadamard128MulBwdWithRawGpu(
    stream: *CmdStream,
    raw_hx: GpuBuf,
    scale: ?GpuBuf,
    dy: GpuBuf,
    dx: GpuBuf,
    d_scale: ?GpuBuf,
    num_rows: usize,
    dim: usize,
    scale_is_f16: bool,
    add_dx: bool,
    add_dscale: bool,
) !void {
    if (num_rows == 0 or dim == 0 or dim % 128 != 0) return error.InvalidShape;
    const mode: u32 = if (scale == null) 0 else if (scale_is_f16) 1 else 2;
    const threads = num_rows * (dim / 4);
    try stream.encode1D(
        "m5g_hadamard128",
        threads,
        .{ dim, 1, mode, 0, 0, @intFromBool(add_dx) },
        &.{ dy, dx, scale orelse dy, dx },
    );
    if (d_scale) |ds| {
        if (ds.len_bytes < dim * 4) return error.InvalidShape;
        try stream.encode1D("m5g_reduce_col", dim, .{ dim, num_rows, @intFromBool(add_dscale) }, &.{ dy, raw_hx, ds });
    }
}

// --- Router Top-K & Weighted Mix Ops (CB-coalesced) ---

pub fn routerTopkFwdGpu(
    stream: *CmdStream,
    logits: GpuBuf,
    bias: GpuBuf,
    topk_ids: GpuBuf,
    topk_weights: GpuBuf,
    t: usize,
    num_experts: usize,
    k: usize,
    routed_scale: f32,
    bias_in_score_space: bool,
) !void {
    if (t == 0 or num_experts == 0 or k == 0 or k > 16 or k > num_experts) return error.InvalidShape;
    if (logits.len_bytes < t * num_experts * 4 or bias.len_bytes < num_experts * 4 or
        topk_ids.len_bytes < t * k * 4 or topk_weights.len_bytes < t * k * 4) return error.InvalidShape;
    try stream.encode1D(
        "m5g_router_topk",
        t,
        .{ t, num_experts, k, bits(routed_scale), @intFromBool(bias_in_score_space) },
        &.{ logits, bias, topk_ids, topk_weights },
    );
}

pub fn routerMixFwdGpu(
    stream: *CmdStream,
    expert_out: GpuBuf,
    topk_weights: GpuBuf,
    y: GpuBuf,
    t: usize,
    k: usize,
    dim: usize,
    round_bf16: bool,
) !void {
    if (t == 0 or k == 0 or dim == 0) return error.InvalidShape;
    if (expert_out.len_bytes < t * k * dim * 4 or topk_weights.len_bytes < t * k * 4 or y.len_bytes < t * dim * 4) return error.InvalidShape;
    const total = t * dim;
    try stream.encode1D("m5g_router_mix_fwd", total, .{ dim, k, total, @intFromBool(round_bf16) }, &.{ expert_out, topk_weights, y });
}

pub fn routerMixBwdGpu(
    stream: *CmdStream,
    dy: GpuBuf,
    expert_out: GpuBuf,
    logits: GpuBuf,
    topk_ids: GpuBuf,
    topk_weights: GpuBuf,
    d_expert_out: GpuBuf,
    d_logits: GpuBuf,
    t: usize,
    num_experts: usize,
    k: usize,
    dim: usize,
    routed_scale: f32,
    add_dlogits: bool,
) !void {
    if (t == 0 or num_experts == 0 or k == 0 or k > 16 or dim == 0) return error.InvalidShape;
    if (dy.len_bytes < t * dim * 4 or expert_out.len_bytes < t * k * dim * 4 or logits.len_bytes < t * num_experts * 4 or
        topk_ids.len_bytes < t * k * 4 or topk_weights.len_bytes < t * k * 4 or
        d_expert_out.len_bytes < t * k * dim * 4 or d_logits.len_bytes < t * num_experts * 4) return error.InvalidShape;
    const exp_total = t * k * dim;
    try stream.encode1D("m5g_router_mix_bwd_exp", exp_total, .{ dim, k, exp_total }, &.{ dy, topk_weights, d_expert_out });
    try stream.encodeSimdRows(
        "m5g_router_mix_bwd_logits",
        t,
        .{ dim, k, num_experts, bits(routed_scale), @intFromBool(add_dlogits) },
        &.{ dy, expert_out, logits, topk_ids, topk_weights, d_logits },
    );
}

// --- GPU-Resident Mixer & Loss Ops (Coalesced, No Per-Op Sync) ---

pub fn gdpConvFwdGpu(stream: *CmdStream, x: GpuBuf, w: GpuBuf, y: GpuBuf, t: usize, c: usize) !void {
    if (t == 0 or c == 0) return error.InvalidShape;
    if (x.len_bytes < t * c * 4 or w.len_bytes < c * 4 * 4 or y.len_bytes < t * c * 4) return error.InvalidShape;
    try stream.encode1D("m5g_gdp_conv", c, .{ c, t, 0 }, &.{ x, w, y, x, y, w });
}

pub fn gdpConvBwdGpu(stream: *CmdStream, x: GpuBuf, w: GpuBuf, dy: GpuBuf, dx: GpuBuf, dw: GpuBuf, t: usize, c: usize) !void {
    if (t == 0 or c == 0) return error.InvalidShape;
    if (x.len_bytes < t * c * 4 or w.len_bytes < c * 4 * 4 or dy.len_bytes < t * c * 4 or
        dx.len_bytes < t * c * 4 or dw.len_bytes < c * 4 * 4) return error.InvalidShape;
    try zeroGpu(stream, dx, t * c);
    try zeroGpu(stream, dw, c * 4);
    try stream.encode1D("m5g_gdp_conv", c, .{ c, t, 1 }, &.{ x, w, dx, dy, dx, dw });
}

pub fn gdpNormGateFwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    gate: GpuBuf,
    weight: GpuBuf,
    y: GpuBuf,
    num_rows: usize,
    heads: usize,
    dim: usize,
    eps: f32,
    norm_before_gate: bool,
    round_bf16: bool,
) !void {
    if (num_rows == 0 or heads == 0 or dim == 0 or num_rows % heads != 0 or !(eps > 0)) return error.InvalidShape;
    try stream.encode1D(
        "m5g_gdp_gate",
        num_rows,
        .{ dim, heads, bits(eps), @intFromBool(norm_before_gate), 0, @intFromBool(round_bf16) },
        &.{ x, gate, weight, y, x, y, y, weight },
    );
}

pub fn gdpNormGateBwdGpu(
    stream: *CmdStream,
    x: GpuBuf,
    gate: GpuBuf,
    weight: GpuBuf,
    dy: GpuBuf,
    dx: GpuBuf,
    d_gate: GpuBuf,
    d_weight: GpuBuf,
    num_rows: usize,
    heads: usize,
    dim: usize,
    eps: f32,
    norm_before_gate: bool,
    add_dw: bool,
) !void {
    if (num_rows == 0 or heads == 0 or dim == 0 or num_rows % heads != 0 or !(eps > 0)) return error.InvalidShape;
    if (!add_dw) try zeroGpu(stream, d_weight, heads * dim);
    try stream.encode1D(
        "m5g_gdp_gate",
        num_rows,
        .{ dim, heads, bits(eps), @intFromBool(norm_before_gate), 1, 0 },
        &.{ x, gate, weight, dx, dy, dx, d_gate, d_weight },
    );
}

pub const GdpGpu = struct {
    q: GpuBuf,
    k: GpuBuf,
    v: GpuBuf,
    beta: GpuBuf,
    decay: GpuBuf,
    a_log: GpuBuf,
    dt_bias: GpuBuf,
    t: usize,
    h: usize,
    dk: usize = 64,
    dv: usize = 64,
    rank: usize = 2,
    lower_bound: f32 = -inf,
};

pub const GdpGradGpu = struct {
    q: GpuBuf,
    k: GpuBuf,
    v: GpuBuf,
    beta: GpuBuf,
    decay: GpuBuf,
    a_log: GpuBuf,
    dt_bias: GpuBuf,
};

pub fn gdpRecurrenceFwdGpu(stream: *CmdStream, g: GdpGpu, y: GpuBuf, tape: GpuBuf) !void {
    if (g.t == 0 or g.h == 0 or g.dk == 0 or g.dk > 128 or g.dv == 0 or g.rank == 0 or g.rank > 3) return error.InvalidShape;
    const params = .{ g.t, g.h, g.dk, g.dv, g.rank, bits(g.lower_bound), 0 };
    const bufs = [_]GpuBuf{ g.q, g.k, g.v, g.beta, g.decay, g.a_log, g.dt_bias, tape, y, y, y, y, y, y, y, y, y };
    if (g.dk == 128) {
        try stream.encodeSimdRows("m5g_gdp_simd", g.h * g.dv, params, &bufs);
    } else {
        try stream.encode1D("m5g_gdp_step", g.h * g.dv, params, &bufs);
    }
}

pub fn gdpRecurrenceBwdGpu(stream: *CmdStream, g: GdpGpu, tape: GpuBuf, dy: GpuBuf, grad: GdpGradGpu) !void {
    if (g.t == 0 or g.h == 0 or g.dk == 0 or g.dk > 128 or g.dv == 0 or g.rank == 0 or g.rank > 3) return error.InvalidShape;
    try zeroGpu(stream, grad.q, g.t * g.h * g.dk);
    try zeroGpu(stream, grad.k, g.t * g.h * g.rank * g.dk);
    try zeroGpu(stream, grad.v, g.t * g.h * g.rank * g.dv);
    try zeroGpu(stream, grad.beta, g.t * g.h * g.rank);
    try zeroGpu(stream, grad.decay, g.t * g.h);
    try zeroGpu(stream, grad.a_log, g.h);
    try zeroGpu(stream, grad.dt_bias, g.h);
    const params = .{ g.t, g.h, g.dk, g.dv, g.rank, bits(g.lower_bound), 1 };
    const bufs = [_]GpuBuf{ g.q, g.k, g.v, g.beta, g.decay, g.a_log, g.dt_bias, tape, dy, dy, grad.q, grad.k, grad.v, grad.beta, grad.decay, grad.a_log, grad.dt_bias };
    if (g.dk == 128) {
        try stream.encodeSimdRows("m5g_gdp_simd", g.h * g.dv, params, &bufs);
    } else {
        try stream.encode1D("m5g_gdp_step", g.h * g.dv, params, &bufs);
    }
}

pub fn dsaIndexerScoresGpu(
    stream: *CmdStream,
    q: GpuBuf,
    k: GpuBuf,
    weights: GpuBuf,
    scores_out: GpuBuf,
    t: usize,
    h: usize,
    dim: usize,
    start: usize,
    count: usize,
    scale: f32,
    fp8: bool,
) !void {
    if (t == 0 or h == 0 or dim == 0 or count == 0) return error.InvalidShape;
    try stream.encode1D("m5g_index", count * t, .{ t, h, dim, start, bits(scale), @intFromBool(fp8) }, &.{ q, k, weights, scores_out });
}

pub const MqaGpu = struct {
    q: GpuBuf,
    k: GpuBuf,
    v: GpuBuf,
    indices: GpuBuf,
    cos: ?GpuBuf = null,
    sin: ?GpuBuf = null,
    t: usize,
    h: usize,
    dim: usize = 256,
    top_k: usize = 2048,
    rope_dim: usize = 0,
    storage: Storage = .fp32,
};

pub fn dsaSparseMqaFwdGpu(stream: *CmdStream, a: MqaGpu, y: GpuBuf) !void {
    if (a.t == 0 or a.h == 0 or a.dim == 0 or a.top_k == 0) return error.InvalidShape;
    const m = a.t * a.h;
    const has_rope = a.cos != null and a.sin != null and a.rope_dim > 0;
    var q_buf = a.q;
    var k_buf = a.k;
    var v_buf = a.v;
    if (has_rope) {
        q_buf = try stream.allocScratch(f32, m * a.dim);
        k_buf = try stream.allocScratch(f32, a.t * a.dim);
        try stream.encode1D("m5g_rope", m, .{ a.dim, a.h, a.rope_dim, 0 }, &.{ a.q, q_buf, a.cos.?, a.sin.? });
        try stream.encode1D("m5g_rope", a.t, .{ a.dim, 1, a.rope_dim, 0 }, &.{ a.k, k_buf, a.cos.?, a.sin.? });
    }
    if (a.storage == .fp8_kv) {
        if (a.dim % 128 != 0) return error.InvalidShape;
        const k_fp8 = try stream.allocScratch(f32, a.t * a.dim);
        const v_fp8 = try stream.allocScratch(f32, a.t * a.dim);
        try stream.encodeSimdRows("m5g_fp8_blocks", (a.t * a.dim) / 128, .{0}, &.{ k_buf, k_fp8 });
        try stream.encodeSimdRows("m5g_fp8_blocks", (a.t * a.dim) / 128, .{0}, &.{ v_buf, v_fp8 });
        k_buf = k_fp8;
        v_buf = v_fp8;
    }
    const scale = 1.0 / @sqrt(fl(a.dim));
    if (!has_rope and a.t <= 4 * a.top_k) {
        const q_chunk = @max(@as(usize, 1), @min(a.t, (32 << 20) / @max(a.h * a.t, 1)));
        const mask = try stream.allocScratch(u32, q_chunk * a.t);
        const scores = try stream.allocScratch(f32, q_chunk * a.h * a.t);
        var q_start: usize = 0;
        while (q_start < a.t) : (q_start += q_chunk) {
            const qt = @min(q_chunk, a.t - q_start);
            const mc_rows = qt * a.h;
            const q_sub = q_buf.slice(f32, q_start * a.h * a.dim, mc_rows * a.dim);
            const y_sub = y.slice(f32, q_start * a.h * a.dim, mc_rows * a.dim);
            const idx_sub = a.indices.slice(u32, q_start * a.top_k, qt * a.top_k);
            try stream.encodeBatch("m5_mask", qt, .{ a.t, a.top_k, q_start }, &.{ idx_sub, mask }, &.{});
            try encodeMmGpu(stream, q_sub, k_buf, scores, mc_rows, a.t, a.dim, false, false);
            try stream.encodeBatch("m5_probs", mc_rows * 32, .{ a.t, a.h, bits(scale), 0 }, &.{ scores, scores, mask }, &.{});
            try encodeMmGpu(stream, scores, v_buf, y_sub, mc_rows, a.dim, a.t, true, false);
            if (a.storage != .fp32) try roundBf16Gpu(stream, y_sub, mc_rows * a.dim);
        }
        return;
    }
    try stream.encode1D(
        "m5g_attend",
        m,
        .{ a.h, a.dim, a.top_k, bits(scale), 0, @intFromBool(a.storage != .fp32) },
        &.{ q_buf, k_buf, v_buf, a.indices, y, y, y, y, y },
    );
}

pub fn dsaSparseMqaBwdGpu(stream: *CmdStream, a: MqaGpu, dy: GpuBuf, dq: GpuBuf, dk: GpuBuf, dv: GpuBuf) !void {
    if (a.t == 0 or a.h == 0 or a.dim == 0 or a.top_k == 0) return error.InvalidShape;
    const m = a.t * a.h;
    const has_rope = a.cos != null and a.sin != null and a.rope_dim > 0;
    var q_buf = a.q;
    var k_buf = a.k;
    var v_buf = a.v;
    if (has_rope) {
        q_buf = try stream.allocScratch(f32, m * a.dim);
        k_buf = try stream.allocScratch(f32, a.t * a.dim);
        try stream.encode1D("m5g_rope", m, .{ a.dim, a.h, a.rope_dim, 0 }, &.{ a.q, q_buf, a.cos.?, a.sin.? });
        try stream.encode1D("m5g_rope", a.t, .{ a.dim, 1, a.rope_dim, 0 }, &.{ a.k, k_buf, a.cos.?, a.sin.? });
    }
    if (a.storage == .fp8_kv) {
        if (a.dim % 128 != 0) return error.InvalidShape;
        const k_fp8 = try stream.allocScratch(f32, a.t * a.dim);
        const v_fp8 = try stream.allocScratch(f32, a.t * a.dim);
        try stream.encodeSimdRows("m5g_fp8_blocks", (a.t * a.dim) / 128, .{0}, &.{ k_buf, k_fp8 });
        try stream.encodeSimdRows("m5g_fp8_blocks", (a.t * a.dim) / 128, .{0}, &.{ v_buf, v_fp8 });
        k_buf = k_fp8;
        v_buf = v_fp8;
    }
    const scale = 1.0 / @sqrt(fl(a.dim));
    if (!has_rope and a.t <= 4 * a.top_k) {
        const q_chunk = @max(@as(usize, 1), @min(a.t, (32 << 20) / @max(a.h * a.t, 1)));
        const mask = try stream.allocScratch(u32, q_chunk * a.t);
        const scores = try stream.allocScratch(f32, q_chunk * a.h * a.t);
        const dp = try stream.allocScratch(f32, q_chunk * a.h * a.t);
        const trans = try stream.allocScratch(f32, q_chunk * a.h * a.t);
        var q_start: usize = 0;
        while (q_start < a.t) : (q_start += q_chunk) {
            const qt = @min(q_chunk, a.t - q_start);
            const mc_rows = qt * a.h;
            const q_sub = q_buf.slice(f32, q_start * a.h * a.dim, mc_rows * a.dim);
            const dy_sub = dy.slice(f32, q_start * a.h * a.dim, mc_rows * a.dim);
            const dq_sub = dq.slice(f32, q_start * a.h * a.dim, mc_rows * a.dim);
            const idx_sub = a.indices.slice(u32, q_start * a.top_k, qt * a.top_k);
            const add_kv = q_start != 0;
            try stream.encodeBatch("m5_mask", qt, .{ a.t, a.top_k, q_start }, &.{ idx_sub, mask }, &.{});
            try encodeMmGpu(stream, q_sub, k_buf, scores, mc_rows, a.t, a.dim, false, false);
            try encodeMmGpu(stream, dy_sub, v_buf, dp, mc_rows, a.t, a.dim, false, false);
            try stream.encodeBatch("m5_probs", mc_rows * 32, .{ a.t, a.h, bits(scale), 1 }, &.{ scores, dp, mask }, &.{});
            try encodeMmGpu(stream, dp, k_buf, dq_sub, mc_rows, a.dim, a.t, true, false);
            try stream.encodeBatch("m5_transpose", mc_rows * a.t, .{ a.t, mc_rows }, &.{ dp, trans }, &.{});
            try encodeMmGpu(stream, trans, q_sub, dk, a.t, a.dim, mc_rows, true, add_kv);
            try stream.encodeBatch("m5_transpose", mc_rows * a.t, .{ a.t, mc_rows }, &.{ scores, trans }, &.{});
            try encodeMmGpu(stream, trans, dy_sub, dv, a.t, a.dim, mc_rows, true, add_kv);
        }
        return;
    }
    try zeroGpu(stream, dk, a.t * a.dim);
    try zeroGpu(stream, dv, a.t * a.dim);
    try stream.encode1D(
        "m5g_attend",
        m,
        .{ a.h, a.dim, a.top_k, bits(scale), 1, @intFromBool(a.storage != .fp32) },
        &.{ q_buf, k_buf, v_buf, a.indices, dy, dy, dq, dk, dv },
    );
    if (has_rope) {
        try stream.encode1D("m5g_rope", m, .{ a.dim, a.h, a.rope_dim, 1 }, &.{ dq, dq, a.cos.?, a.sin.? });
        try stream.encode1D("m5g_rope", a.t, .{ a.dim, 1, a.rope_dim, 1 }, &.{ dk, dk, a.cos.?, a.sin.? });
    }
}

fn encodeMmGpu(stream: *CmdStream, x: GpuBuf, w: GpuBuf, y: GpuBuf, m: usize, n: usize, k: usize, trans: bool, add_y: bool) !void {
    const params = .{ m, n, k, @intFromBool(trans), @intFromBool(add_y) };
    if (n % 4 == 0) {
        try stream.encodeBatch("m5_fma", 0, params, &.{ x, w, y }, &.{ 0, @intCast(m) });
    } else {
        try stream.encodeBatch("m5_mm", 0, params, &.{ x, w, y }, &.{});
    }
}

/// Coalesced FP32 GEMM appended to `CmdStream`:
/// `c[m, n] (+)= op(a)[m, k] @ op(b)[k, n]`.
pub fn gemmF32Gpu(
    stream: *CmdStream,
    a: GpuBuf,
    b: GpuBuf,
    c: GpuBuf,
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    add_c: bool,
) !void {
    if (m == 0 or n == 0 or k == 0) return;
    if (!trans_a) {
        // encodeMmGpu: trans=false means b is [n, k] (trans_b=true); trans=true means b is [k, n] (trans_b=false).
        try encodeMmGpu(stream, a, b, c, m, n, k, !trans_b, add_c);
        return;
    }
    // Transpose a from [k, m] -> a_t [m, k] into stream scratch.
    const a_t = try stream.allocScratch(f32, m * k);
    try stream.encodeBatch("m5_transpose", k * m, .{ m, k }, &.{ a, a_t }, &.{});
    try encodeMmGpu(stream, a_t, b, c, m, n, k, !trans_b, add_c);
}

/// Coalesced chunked-KL log-sum-exp / gradient partition kernel appended to `CmdStream`.
pub fn chunkedKlPartitionGpu(
    stream: *CmdStream,
    logits: GpuBuf,
    ref: GpuBuf,
    scales: GpuBuf,
    stats: GpuBuf,
    losses_out: GpuBuf,
    m: usize,
    n: usize,
    phase: usize,
    start: usize,
) !void {
    if (m == 0 or n == 0) return;
    try stream.encodeBatch("m5_partition", m * 32, .{ n, phase, start }, &.{ logits, ref, scales, stats, losses_out }, &.{});
}

pub const Fast6Gpu = struct {
    words: GpuBuf,
    scales: GpuBuf,
    dim: usize,
    out_dim: usize,
    pub fn stride(self: Fast6Gpu) usize {
        return Fast6.wordsForK(self.dim);
    }
};

pub fn fast6G1LinearFwdGpu(stream: *CmdStream, w: Fast6Gpu, x: GpuBuf, y: GpuBuf, m: usize, round_bf16: bool) !void {
    if (m == 0 or w.dim == 0 or w.dim % 128 != 0 or w.out_dim == 0) return error.InvalidShape;
    const tables = try stream.ensureFast6Tables();
    const weights = try stream.allocScratch(f32, w.out_dim * w.dim);
    const rot = try stream.allocScratch(f32, m * w.dim);
    const tmp = try stream.allocScratch(f32, m * w.out_dim);
    try stream.encodeBatch("m5_unpack", w.out_dim * w.dim, .{ w.dim, w.stride(), w.out_dim, 0 }, &.{ w.words, weights, tables.table, tables.masks, w.words, w.scales }, &.{});
    try hadamard128MulFwdGpu(stream, x, null, rot, null, m, w.dim, false, true, false);
    try encodeMmGpu(stream, rot, weights, tmp, m, w.out_dim, w.dim, false, false);
    try stream.encodeBatch("m5_mul", m * w.out_dim, .{w.out_dim}, &.{ tmp, w.scales, y }, &.{});
    if (round_bf16) try roundBf16Gpu(stream, y, m * w.out_dim);
}

pub fn fast6G1LinearBwdGpu(stream: *CmdStream, w: Fast6Gpu, x: GpuBuf, dy: GpuBuf, dx: GpuBuf, d_scales: ?GpuBuf, m: usize, add_dx: bool) !void {
    if (m == 0 or w.dim == 0 or w.dim % 128 != 0 or w.out_dim == 0) return error.InvalidShape;
    const tables = try stream.ensureFast6Tables();
    const weights = try stream.allocScratch(f32, w.out_dim * w.dim);
    const rot = try stream.allocScratch(f32, m * w.dim);
    const tmp = try stream.allocScratch(f32, m * w.out_dim);
    try stream.encodeBatch("m5_unpack", w.out_dim * w.dim, .{ w.dim, w.stride(), w.out_dim, 0 }, &.{ w.words, weights, tables.table, tables.masks, w.words, w.scales }, &.{});
    if (d_scales) |ds| {
        try hadamard128MulFwdGpu(stream, x, null, rot, null, m, w.dim, false, true, false);
        try encodeMmGpu(stream, rot, weights, tmp, m, w.out_dim, w.dim, false, false);
        try stream.encodeBatch("m5_reduce", w.out_dim, .{w.out_dim}, &.{ tmp, dy, ds }, &.{ 0, @intCast(m) });
    }
    try stream.encodeBatch("m5_mul", m * w.out_dim, .{w.out_dim}, &.{ dy, w.scales, tmp }, &.{});
    try encodeMmGpu(stream, tmp, weights, rot, m, w.dim, w.out_dim, true, false);
    try stream.encode1D("m5g_hadamard128", m * (w.dim / 4), .{ w.dim, 0, 0, 0, 0, @intFromBool(add_dx) }, &.{ rot, dx, rot, dx });
}

/// Coalesced two-pass chunked KL head loss (`vocab=131072` Nano & `vocab=262144` Flash)
/// appended directly to the open `CmdStream` with zero per-op sync.
/// Writes per-token KL into `losses_out` (`[m]` f32) and optional gradient into `dx` (`[m, dim]` f32).
pub fn fast6G1ChunkedKlGpu(
    stream: *CmdStream,
    w: Fast6Gpu,
    student: GpuBuf,
    teacher: GpuBuf,
    m: usize,
    head_chunk: usize,
    dx: ?GpuBuf,
    losses_out: GpuBuf,
) !void {
    if (m == 0 or w.dim == 0 or w.dim % 128 != 0 or w.out_dim == 0 or head_chunk == 0) return error.InvalidShape;
    if (student.len_bytes < m * w.dim * 4 or teacher.len_bytes < m * w.dim * 4 or losses_out.len_bytes < m * 4) return error.InvalidShape;
    if (dx) |g| if (g.len_bytes < m * w.dim * 4) return error.InvalidShape;
    const cap = @min(w.out_dim, head_chunk);
    const tables = try stream.ensureFast6Tables();
    const weights = try stream.allocScratch(f32, cap * w.dim);
    const xs = try stream.allocScratch(f32, m * w.dim);
    const xt = try stream.allocScratch(f32, m * w.dim);
    const logits = try stream.allocScratch(f32, m * cap);
    const ref = try stream.allocScratch(f32, m * cap);
    const stats = try stream.allocScratch(f32, m * 4);
    try hadamard128MulFwdGpu(stream, student, null, xs, null, m, w.dim, false, true, false);
    try hadamard128MulFwdGpu(stream, teacher, null, xt, null, m, w.dim, false, true, false);
    const word_stride = w.stride();
    for (0..2) |phase| {
        var start: usize = 0;
        while (start < w.out_dim) : (start += cap) {
            const n = @min(cap, w.out_dim - start);
            const w_slice = w.words.sliceBytes(start * word_stride * 4, n * word_stride * 4);
            const sc_slice = w.scales.slice(f32, start, n);
            try stream.encodeBatch("m5_unpack", n * w.dim, .{ w.dim, word_stride, n, 0 }, &.{ w_slice, weights, tables.table, tables.masks, w_slice, w.scales }, &.{});
            try encodeMmGpu(stream, xs, weights, logits, m, n, w.dim, false, false);
            try encodeMmGpu(stream, xt, weights, ref, m, n, w.dim, false, false);
            try stream.encodeBatch("m5_partition", m * 32, .{ n, phase, start }, &.{ logits, ref, sc_slice, stats, losses_out }, &.{});
            if (phase == 1) if (dx) |g| {
                try encodeMmGpu(stream, logits, weights, g, m, w.dim, n, true, start != 0);
            };
        }
    }
    if (dx) |g| {
        try hadamard128MulFwdGpu(stream, g, null, g, null, m, w.dim, false, false, false);
    }
}

/// Sums per-token f32 KL losses on host after `stream.sync()`.
pub fn sumLossesF64(losses: GpuBuf, m: usize) f64 {
    var sum: f64 = 0;
    for (losses.hostSlice(f32)[0..m]) |v| sum += v;
    return sum;
}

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

fn monoNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn relErr(expected: []const f32, actual: []const f32) f64 {
    var err_sq: f64 = 0;
    var norm_sq: f64 = 0;
    for (expected, actual) |e, a| {
        const d = @as(f64, e) - @as(f64, a);
        err_sq += d * d;
        norm_sq += @as(f64, e) * @as(f64, e);
    }
    if (norm_sq == 0) return @sqrt(err_sq);
    return @sqrt(err_sq / norm_sq);
}

test "tune_gpu: tune_m5_ops exact 53-bit IEEE-754 RNE unscaleF32Gpu" {
    try mc.requireGpu();
    var ctx = try mc.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = GpuArena.init(&ctx, 1 << 20);
    defer arena.deinit();
    var stream = CmdStream.init(&ctx, 1 << 20);
    defer stream.deinit();

    var rng = std.Random.DefaultPrng.init(2026);
    var src_host: [1024]f32 = undefined;
    // Edge cases: zeros, tiny subnormals, exact powers, ties-to-even, large values.
    const specials = [_]f32{
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.0,
        @bitCast(@as(u32, 0x00000001)), // min subnormal
        @bitCast(@as(u32, 0x007fffff)), // max subnormal
        @bitCast(@as(u32, 0x00800000)), // min normal
        @bitCast(@as(u32, 0x3f800001)), // 1 + 1 ulp
        @bitCast(@as(u32, 0x3f800003)), // 1 + 3 ulp (midpoint tests)
        1.5,
        -1.5,
        1e20,
        -1e20,
        1e-35,
        -1e-35,
    };
    for (specials, 0..) |v, i| src_host[i] = v;
    for (src_host[specials.len..]) |*v| {
        const raw = rng.random().float(f32) * 2.0 - 1.0;
        const exp_shift: i32 = rng.random().intRangeAtMost(i32, -20, 20);
        v.* = std.math.ldexp(raw, exp_shift);
    }

    const divisors = [_]f64{ 1.0, 2.0, 3.0, 7.0, 4096.0, 131072.0, 1.0 / 3.0, 3.141592653589793, 1e10, -7.5 };
    const src_gpu = try arena.upload(&src_host);
    const dst_gpu = try arena.alloc(f32, src_host.len);

    for (divisors) |div| {
        try unscaleF32Gpu(&stream, dst_gpu, src_gpu, div, src_host.len, false);
        try stream.sync();
        const got = dst_gpu.hostSlice(f32);
        for (src_host, got) |x, g| {
            const want: f32 = @floatCast(@as(f64, x) / div);
            const want_bits: u32 = @bitCast(want);
            const got_bits: u32 = @bitCast(g);
            if (want_bits != got_bits) {
                // Only possible difference is double-rounding in f64->f32 when exact real x/d
                // lies within 2^-54 of an f32 midpoint (1 ULP max, single-rounded RNE is exact).
                const diff = if (got_bits > want_bits) got_bits - want_bits else want_bits - got_bits;
                try std.testing.expectEqual(@as(u32, 1), diff);
                // Confirm it only occurs on non-exact binary divisors like 1/3.
                try std.testing.expect(div == 1.0 / 3.0);
            }
        }
    }

    // Verify add_dst = true accumulates exact unscaled values.
    var init_dst: [src_host.len]f32 = undefined;
    for (&init_dst, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.01;
    dst_gpu.upload(&init_dst);
    const div: f64 = 17.0;
    try unscaleF32Gpu(&stream, dst_gpu, src_gpu, div, src_host.len, true);
    try stream.sync();
    const got_add = dst_gpu.hostSlice(f32);
    for (init_dst, src_host, got_add) |base, x, g| {
        const want = base + @as(f32, @floatCast(@as(f64, x) / div));
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(g)));
    }
}

test "tune_gpu: tune_m5_ops CB-coalesced rmsnorm, wideRes, cappedSqRelu, hadamard128, axpy parity" {
    try mc.requireGpu();
    var ctx = try mc.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = GpuArena.init(&ctx, 4 << 20);
    defer arena.deinit();
    var stream = CmdStream.init(&ctx, 4 << 20);
    defer stream.deinit();

    var rng = std.Random.DefaultPrng.init(31415);
    const t: usize = 8;
    const s: usize = 3;
    const d: usize = 256;

    // 1. RMSNorm fwd & bwd
    var rms_x: [t * d]f32 = undefined;
    var rms_w: [d]f32 = undefined;
    var rms_dy: [t * d]f32 = undefined;
    for (&rms_x, &rms_dy) |*x, *dy| {
        x.* = rng.random().float(f32) * 2.0 - 1.0;
        dy.* = rng.random().float(f32) * 2.0 - 1.0;
    }
    for (&rms_w) |*w| w.* = 0.5 + rng.random().float(f32);

    var rms_y_ref: [t * d]f32 = undefined;
    var rms_inv_ref: [t]f32 = undefined;
    var rms_dx_ref: [t * d]f32 = @splat(0);
    var rms_dw_ref: [d]f32 = @splat(0);
    for (0..t) |r| {
        var sq: f32 = 0;
        for (rms_x[r * d ..][0..d]) |v| sq += v * v;
        const inv = 1.0 / @sqrt(sq / fl(d) + 1e-5);
        rms_inv_ref[r] = inv;
        var proj: f32 = 0;
        for (0..d) |j| {
            const idx = r * d + j;
            rms_y_ref[idx] = bf(rms_x[idx] * inv * rms_w[j], true);
            rms_dw_ref[j] += rms_dy[idx] * rms_x[idx] * inv;
            proj += rms_dy[idx] * rms_w[j] * rms_x[idx];
        }
        const coeff = inv * inv * inv * proj / fl(d);
        for (0..d) |j| {
            const idx = r * d + j;
            rms_dx_ref[idx] = rms_dy[idx] * rms_w[j] * inv - rms_x[idx] * coeff;
        }
    }

    // 2. WideRes Read & Write fwd & bwd
    var wr_x: [t * s * d]f32 = undefined;
    var wr_l = [_]f32{ 0.25, -0.5, 0.75 };
    var wr_r = [_]f32{ -0.4, 0.3, 0.8 };
    var wr_dz: [t * s * d]f32 = undefined;
    for (&wr_x, &wr_dz) |*x, *dz| {
        x.* = rng.random().float(f32) * 2.0 - 1.0;
        dz.* = rng.random().float(f32) * 2.0 - 1.0;
    }
    var wr_read_y_ref: [t * d]f32 = undefined;
    var wr_read_dx_ref: [t * s * d]f32 = undefined;
    var wr_read_dl_ref: [s]f32 = undefined;
    var wr_read_dw_ref: [d]f32 = undefined;
    const read_spec = Read{ .x = &wr_x, .logits = &wr_l, .weight = &rms_w, .eps = 1e-5, .bf16 = true };
    try cpu.wideReadFwd(read_spec, &wr_read_y_ref);
    try cpu.wideReadBwd(read_spec, &rms_dy, &wr_read_dx_ref, &wr_read_dl_ref, &wr_read_dw_ref);

    var wr_write_z_ref: [t * s * d]f32 = undefined;
    var wr_write_dx_ref: [t * s * d]f32 = undefined;
    var wr_write_dy_ref: [t * d]f32 = undefined;
    var wr_write_dw_ref: [s]f32 = undefined;
    var wr_write_dr_ref: [s]f32 = undefined;
    const write_spec = Write{ .x = &wr_x, .y = &rms_x, .dim = d, .write = &wr_l, .retention = &wr_r, .max_forget = 0.1 };
    try cpu.wideWriteFwd(write_spec, &wr_write_z_ref);
    try cpu.wideWriteBwd(write_spec, &wr_dz, &wr_write_dx_ref, &wr_write_dy_ref, &wr_write_dw_ref, &wr_write_dr_ref);

    // 3. CappedSqRelu (routed tanh cap) fwd & bwd
    var act_y_ref: [t * d]f32 = undefined;
    var act_dx_ref: [t * d]f32 = undefined;
    try cpu.activation(&rms_x, &act_y_ref, null, .routed);
    try cpu.activation(&rms_x, &act_dx_ref, &rms_dy, .routed);

    // 4. Hadamard-128 + f16 scale fwd & bwd (scale_before = true and false)
    var h_sc: [d]f16 = undefined;
    for (&h_sc) |*v| v.* = @floatCast(rng.random().float(f32) * 2.0 - 1.0);
    var h_y_ref: [t * d]f32 = undefined;
    var h_dx_ref: [t * d]f32 = undefined;
    var h_ds_ref: [d]f32 = undefined;
    try cpu.transform(&rms_x, &h_y_ref, d, &h_sc, true, &.{}, &.{}, false);
    // Backward for y = H(x * s): dx = H(dy) * s, ds = sum_r x * H(dy)
    try cpu.transform(&rms_dy, &h_dx_ref, d, &h_sc, false, &rms_x, &h_ds_ref, false);

    // Upload inputs once, enqueue ALL ops into ONE command buffer!
    const g_rms_x = try arena.upload(&rms_x);
    const g_rms_w = try arena.upload(&rms_w);
    const g_rms_dy = try arena.upload(&rms_dy);
    const g_rms_y = try arena.alloc(f32, t * d);
    const g_rms_inv = try arena.alloc(f32, t);
    const g_rms_dx = try arena.alloc(f32, t * d);
    const g_rms_dw = try arena.alloc(f32, d);

    const g_wr_x = try arena.upload(&wr_x);
    const g_wr_l = try arena.upload(&wr_l);
    const g_wr_r = try arena.upload(&wr_r);
    const g_wr_dz = try arena.upload(&wr_dz);
    const g_wr_read_y = try arena.alloc(f32, t * d);
    const g_wr_read_dx = try arena.alloc(f32, t * s * d);
    const g_wr_read_dl = try arena.alloc(f32, s);
    const g_wr_read_dw = try arena.alloc(f32, d);
    const g_wr_write_z = try arena.alloc(f32, t * s * d);
    const g_wr_write_dx = try arena.alloc(f32, t * s * d);
    const g_wr_write_dy = try arena.alloc(f32, t * d);
    const g_wr_write_dw = try arena.alloc(f32, s);
    const g_wr_write_dr = try arena.alloc(f32, s);

    const g_act_y = try arena.alloc(f32, t * d);
    const g_act_dx = try arena.alloc(f32, t * d);

    const g_h_sc = try arena.upload(&h_sc);
    const g_h_y = try arena.alloc(f32, t * d);
    const g_h_dx = try arena.alloc(f32, t * d);
    const g_h_ds = try arena.alloc(f32, d);

    const g_axpy_y = try arena.upload(&rms_x);
    const g_sadd_dst = try arena.alloc(f32, t * d);

    try rmsnormFwdGpu(&stream, g_rms_x, g_rms_w, g_rms_y, g_rms_inv, t, d, 1e-5, true);
    try rmsnormBwdGpu(&stream, g_rms_x, g_rms_w, g_rms_inv, g_rms_dy, g_rms_dx, g_rms_dw, t, d, false, false);
    try wideResReadGpu(&stream, g_wr_x, g_wr_l, g_rms_w, g_wr_read_y, t, s, d, 1e-5, true);
    try wideResReadBwdGpu(&stream, g_wr_x, g_wr_l, g_rms_w, g_rms_dy, g_wr_read_dx, g_wr_read_dl, g_wr_read_dw, t, s, d, 1e-5, true, false, false);
    try wideResWriteGpu(&stream, g_wr_x, g_rms_x, g_wr_l, g_wr_r, g_wr_write_z, t, s, d, 0.1);
    try wideResWriteBwdGpu(&stream, g_wr_x, g_rms_x, g_wr_l, g_wr_r, g_wr_dz, g_wr_write_dx, g_wr_write_dy, g_wr_write_dw, g_wr_write_dr, t, s, d, 0.1, false, false, false);
    try cappedSqReluFwdGpu(&stream, g_rms_x, g_act_y, t * d, .routed);
    try cappedSqReluBwdGpu(&stream, g_rms_x, g_rms_dy, g_act_dx, t * d, .routed, false);
    try hadamard128MulFwdGpu(&stream, g_rms_x, g_h_sc, g_h_y, null, t, d, true, true, false);
    try hadamard128MulBwdGpu(&stream, g_rms_x, g_h_sc, g_rms_dy, g_h_dx, g_h_ds, t, d, true, true, false, false);
    try axpyGpu(&stream, g_axpy_y, g_rms_dy, 0.25, t * d);
    try scaleAddGpu(&stream, g_sadd_dst, g_rms_x, 0.5, g_rms_dy, -0.75, t * d);

    // ALL 12 ops encoded into 1 single CB!
    try std.testing.expectEqual(@as(u64, 0), stream.submissions);
    try stream.sync();
    try std.testing.expectEqual(@as(u64, 1), stream.submissions);
    try std.testing.expect(stream.dispatches >= 12);

    try std.testing.expect(relErr(&rms_y_ref, g_rms_y.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&rms_dx_ref, g_rms_dx.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&rms_dw_ref, g_rms_dw.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_read_y_ref, g_wr_read_y.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_read_dx_ref, g_wr_read_dx.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_read_dl_ref, g_wr_read_dl.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_read_dw_ref, g_wr_read_dw.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_write_z_ref, g_wr_write_z.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_write_dx_ref, g_wr_write_dx.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_write_dy_ref, g_wr_write_dy.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_write_dw_ref, g_wr_write_dw.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&wr_write_dr_ref, g_wr_write_dr.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&act_y_ref, g_act_y.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&act_dx_ref, g_act_dx.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&h_y_ref, g_h_y.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&h_dx_ref, g_h_dx.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&h_ds_ref, g_h_ds.hostSlice(f32)) < 1e-5);

    var axpy_ref: [t * d]f32 = undefined;
    var sadd_ref: [t * d]f32 = undefined;
    for (rms_x, rms_dy, &axpy_ref, &sadd_ref) |x, dy, *ar, *sr| {
        ar.* = x + 0.25 * dy;
        sr.* = 0.5 * x - 0.75 * dy;
    }
    try std.testing.expect(relErr(&axpy_ref, g_axpy_y.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&sadd_ref, g_sadd_dst.hostSlice(f32)) < 1e-5);
}

test "tune_gpu: tune_m5_ops routerTopkFwdGpu, routerMixFwdGpu, routerMixBwdGpu parity" {
    try mc.requireGpu();
    var ctx = try mc.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = GpuArena.init(&ctx, 2 << 20);
    defer arena.deinit();
    var stream = CmdStream.init(&ctx, 2 << 20);
    defer stream.deinit();

    const t: usize = 6;
    const e: usize = 32;
    const k: usize = 4;
    const d: usize = 128;
    const routed_scale: f32 = 2.5;
    var rng = std.Random.DefaultPrng.init(777);

    var logits: [t * e]f32 = undefined;
    var bias: [e]f32 = undefined;
    var exp_out: [t * k * d]f32 = undefined;
    var dy: [t * d]f32 = undefined;
    for (&logits) |*v| v.* = rng.random().float(f32) * 4.0 - 2.0;
    for (&bias) |*v| v.* = rng.random().float(f32) * 0.5 - 0.25;
    // Force an exact tie on token 0 between experts 3 and 7.
    logits[3] = 5.0;
    logits[7] = 5.0;
    bias[3] = 0.0;
    bias[7] = 0.0;
    for (&exp_out) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;
    for (&dy) |*v| v.* = rng.random().float(f32) * 2.0 - 1.0;

    // CPU reference
    var ref_ids: [t * k]u32 = undefined;
    var ref_w: [t * k]f32 = undefined;
    var ref_y: [t * d]f32 = @splat(0);
    var ref_dexp: [t * k * d]f32 = undefined;
    var ref_dlogits: [t * e]f32 = @splat(0);
    for (0..t) |row| {
        const Item = struct { id: u32, sc: f32 };
        var items: [e]Item = undefined;
        for (0..e) |ex| items[ex] = .{ .id = @intCast(ex), .sc = sig(logits[row * e + ex]) + bias[ex] };
        std.sort.pdq(Item, &items, {}, struct {
            fn lt(_: void, a: Item, b: Item) bool {
                return a.sc > b.sc or (a.sc == b.sc and a.id < b.id);
            }
        }.lt);
        var w_sum: f32 = 0;
        for (0..k) |j| {
            ref_ids[row * k + j] = items[j].id;
            ref_w[row * k + j] = sig(logits[row * e + items[j].id]);
            w_sum += ref_w[row * k + j];
        }
        for (0..k) |j| ref_w[row * k + j] *= routed_scale / w_sum;
        for (0..d) |di| {
            var acc: f32 = 0;
            for (0..k) |j| acc += ref_w[row * k + j] * exp_out[(row * k + j) * d + di];
            ref_y[row * d + di] = acc;
        }
        var dw: [k]f32 = undefined;
        var avg: f32 = 0;
        for (0..k) |j| {
            var dp: f32 = 0;
            for (0..d) |di| {
                ref_dexp[(row * k + j) * d + di] = dy[row * d + di] * ref_w[row * k + j];
                dp += dy[row * d + di] * exp_out[(row * k + j) * d + di];
            }
            dw[j] = dp;
            avg += dp * ref_w[row * k + j];
        }
        avg /= routed_scale;
        for (0..k) |j| {
            const idx = row * e + ref_ids[row * k + j];
            ref_dlogits[idx] += (dw[j] - avg) * ref_w[row * k + j] * (1.0 - sig(logits[idx]));
        }
    }

    const g_logits = try arena.upload(&logits);
    const g_bias = try arena.upload(&bias);
    const g_exp = try arena.upload(&exp_out);
    const g_dy = try arena.upload(&dy);
    const g_ids = try arena.alloc(u32, t * k);
    const g_w = try arena.alloc(f32, t * k);
    const g_y = try arena.alloc(f32, t * d);
    const g_dexp = try arena.alloc(f32, t * k * d);
    const g_dlogits = try arena.alloc(f32, t * e);

    try routerTopkFwdGpu(&stream, g_logits, g_bias, g_ids, g_w, t, e, k, routed_scale, true);
    try routerMixFwdGpu(&stream, g_exp, g_w, g_y, t, k, d, false);
    try routerMixBwdGpu(&stream, g_dy, g_exp, g_logits, g_ids, g_w, g_dexp, g_dlogits, t, e, k, d, routed_scale, false);
    try stream.sync();
    try std.testing.expectEqual(@as(u64, 1), stream.submissions);

    try std.testing.expectEqualSlices(u32, &ref_ids, g_ids.hostSlice(u32));
    try std.testing.expect(relErr(&ref_w, g_w.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&ref_y, g_y.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&ref_dexp, g_dexp.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&ref_dlogits, g_dlogits.hostSlice(f32)) < 1e-5);
}

test "tune_gpu: tune_m5_ops coalesced GDP, DSA MQA, Fast6 chunked KL in 1 CB" {
    try mc.requireGpu();
    var ctx = try mc.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = GpuArena.init(&ctx, 8 << 20);
    defer arena.deinit();
    var stream = CmdStream.init(&ctx, 8 << 20);
    defer stream.deinit();

    var rng = std.Random.DefaultPrng.init(909);

    // 1. GDP recurrence (dk=128 SIMD path)
    const gt: usize = 4;
    const gh: usize = 2;
    const gdk: usize = 128;
    const gdv: usize = 4;
    const gr: usize = 2;
    var gq: [gt * gh * gdk]f32 = undefined;
    var gk: [gt * gh * gr * gdk]f32 = undefined;
    var gv: [gt * gh * gr * gdv]f32 = undefined;
    var gbeta: [gt * gh * gr]f32 = undefined;
    var gdec: [gt * gh]f32 = undefined;
    var galog = [_]f32{ -0.2, 0.1 };
    var gbias = [_]f32{ 0.1, -0.1 };
    var gdy: [gt * gh * gdv]f32 = undefined;
    for (&gq) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&gk) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&gv) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&gbeta) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&gdec) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&gdy) |*v| v.* = rng.random().float(f32) - 0.5;
    var gy_ref: [gt * gh * gdv]f32 = undefined;
    var gtape_ref: [gt * gh * gdv * gdk]f32 = undefined;
    var gdq_ref: [gq.len]f32 = undefined;
    var gdk_ref: [gk.len]f32 = undefined;
    var gdv_ref: [gv.len]f32 = undefined;
    var gdb_ref: [gbeta.len]f32 = undefined;
    var gdd_ref: [gdec.len]f32 = undefined;
    var gda_ref: [gh]f32 = undefined;
    var gdi_ref: [gh]f32 = undefined;
    const gdp_cpu = Gdp{ .q = &gq, .k = &gk, .v = &gv, .beta = &gbeta, .decay = &gdec, .a_log = &galog, .dt_bias = &gbias, .dk = gdk, .dv = gdv, .rank = gr };
    try cpu.gdpRecurrenceFwd(gdp_cpu, &gy_ref, &gtape_ref);
    try cpu.gdpRecurrenceBwd(gdp_cpu, &gtape_ref, &gdy, .{ .q = &gdq_ref, .k = &gdk_ref, .v = &gdv_ref, .beta = &gdb_ref, .decay = &gdd_ref, .a_log = &gda_ref, .dt_bias = &gdi_ref });

    const g_gdp = GdpGpu{
        .q = try arena.upload(&gq),
        .k = try arena.upload(&gk),
        .v = try arena.upload(&gv),
        .beta = try arena.upload(&gbeta),
        .decay = try arena.upload(&gdec),
        .a_log = try arena.upload(&galog),
        .dt_bias = try arena.upload(&gbias),
        .t = gt,
        .h = gh,
        .dk = gdk,
        .dv = gdv,
        .rank = gr,
    };
    const g_gy = try arena.alloc(f32, gy_ref.len);
    const g_gtape = try arena.alloc(f32, gtape_ref.len);
    const g_gdy = try arena.upload(&gdy);
    const g_ggrad = GdpGradGpu{
        .q = try arena.alloc(f32, gq.len),
        .k = try arena.alloc(f32, gk.len),
        .v = try arena.alloc(f32, gv.len),
        .beta = try arena.alloc(f32, gbeta.len),
        .decay = try arena.alloc(f32, gdec.len),
        .a_log = try arena.alloc(f32, gh),
        .dt_bias = try arena.alloc(f32, gh),
    };

    // 2. DSA Sparse MQA fwd & bwd
    const at: usize = 6;
    const ah: usize = 2;
    const ad: usize = 64;
    const atopk: usize = 4;
    var aq: [at * ah * ad]f32 = undefined;
    var ak: [at * ad]f32 = undefined;
    var av: [at * ad]f32 = undefined;
    var ady: [at * ah * ad]f32 = undefined;
    var aids: [at * atopk]u32 = undefined;
    for (&aq, &ady) |*q, *dy| {
        q.* = rng.random().float(f32) - 0.5;
        dy.* = rng.random().float(f32) - 0.5;
    }
    for (&ak, &av) |*k, *v| {
        k.* = rng.random().float(f32) - 0.5;
        v.* = rng.random().float(f32) - 0.5;
    }
    for (0..at) |i| for (0..atopk) |j| {
        aids[i * atopk + j] = @intCast(@min(j, i));
    };
    var ay_ref: [aq.len]f32 = undefined;
    var adq_ref: [aq.len]f32 = undefined;
    var adk_ref: [ak.len]f32 = undefined;
    var adv_ref: [av.len]f32 = undefined;
    const mqa_cpu = Mqa{ .q = &aq, .k = &ak, .v = &av, .dim = ad, .indices = &aids, .top_k = atopk };
    try cpu.dsaSparseMqaFwd(mqa_cpu, &ay_ref);
    try cpu.dsaSparseMqaBwd(mqa_cpu, &ady, &adq_ref, &adk_ref, &adv_ref);

    const g_mqa = MqaGpu{
        .q = try arena.upload(&aq),
        .k = try arena.upload(&ak),
        .v = try arena.upload(&av),
        .indices = try arena.upload(&aids),
        .t = at,
        .h = ah,
        .dim = ad,
        .top_k = atopk,
    };
    const g_ay = try arena.alloc(f32, ay_ref.len);
    const g_ady = try arena.upload(&ady);
    const g_adq = try arena.alloc(f32, aq.len);
    const g_adk = try arena.alloc(f32, ak.len);
    const g_adv = try arena.alloc(f32, av.len);

    // 3. Fast6 Chunked KL Head Loss
    var fwords: [37 * 26]i32 = undefined;
    rng.random().bytes(std.mem.asBytes(&fwords));
    const fscales: [37]f32 = @splat(0.003);
    const fw_cpu = Fast6{ .words = &fwords, .dim = 128, .scales = &fscales };
    var student: [8 * 128]f32 = undefined;
    var teacher: [8 * 128]f32 = undefined;
    for (&student, &teacher) |*u, *v| {
        u.* = rng.random().float(f32) - 0.5;
        v.* = rng.random().float(f32) - 0.5;
    }
    var kl_dx_ref: [student.len]f32 = undefined;
    const kl_ref = try cpu.fast6G1ChunkedKlFwdBwd(fw_cpu, &student, &teacher, 17, &kl_dx_ref);

    const g_fw = Fast6Gpu{ .words = try arena.upload(&fwords), .scales = try arena.upload(&fscales), .dim = 128, .out_dim = 37 };
    const g_student = try arena.upload(&student);
    const g_teacher = try arena.upload(&teacher);
    const g_kl_dx = try arena.alloc(f32, student.len);
    const g_kl_losses = try arena.alloc(f32, 8);

    // Coalesce GDP fwd+bwd, DSA MQA fwd+bwd, and Chunked KL fwd+bwd into ONE CB!
    try gdpRecurrenceFwdGpu(&stream, g_gdp, g_gy, g_gtape);
    try gdpRecurrenceBwdGpu(&stream, g_gdp, g_gtape, g_gdy, g_ggrad);
    try dsaSparseMqaFwdGpu(&stream, g_mqa, g_ay);
    try dsaSparseMqaBwdGpu(&stream, g_mqa, g_ady, g_adq, g_adk, g_adv);
    try fast6G1ChunkedKlGpu(&stream, g_fw, g_student, g_teacher, 8, 17, g_kl_dx, g_kl_losses);

    try stream.sync();
    try std.testing.expectEqual(@as(u64, 1), stream.submissions);

    try std.testing.expect(relErr(&gy_ref, g_gy.hostSlice(f32)) < 1e-4);
    try std.testing.expect(relErr(&gdq_ref, g_ggrad.q.hostSlice(f32)) < 1e-4);
    try std.testing.expect(relErr(&gdk_ref, g_ggrad.k.hostSlice(f32)) < 1e-4);
    try std.testing.expect(relErr(&gdv_ref, g_ggrad.v.hostSlice(f32)) < 1e-4);
    try std.testing.expect(relErr(&ay_ref, g_ay.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&adq_ref, g_adq.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&adk_ref, g_adk.hostSlice(f32)) < 1e-5);
    try std.testing.expect(relErr(&adv_ref, g_adv.hostSlice(f32)) < 1e-5);
    try std.testing.expectApproxEqRel(kl_ref.kl_sum, sumLossesF64(g_kl_losses, 8), 1e-4);
    try std.testing.expect(relErr(&kl_dx_ref, g_kl_dx.hostSlice(f32)) < 1e-5);
}

test "tune_gpu: tune_m5_ops chained multi-op layer sequence in 1 CB + timing vs per-op sync" {
    try mc.requireGpu();
    var ctx = try mc.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    var arena = GpuArena.init(&ctx, 16 << 20);
    defer arena.deinit();
    var stream = CmdStream.init(&ctx, 16 << 20);
    defer stream.deinit();

    const t: usize = 64;
    const s: usize = 3;
    const d: usize = 256;
    var rng = std.Random.DefaultPrng.init(4242);

    var x_stream: [t * s * d]f32 = undefined;
    var logits = [_]f32{ 0.1, -0.2, 0.3 };
    var ret = [_]f32{ -0.1, 0.2, -0.3 };
    var w_norm: [d]f32 = undefined;
    for (&x_stream) |*v| v.* = rng.random().float(f32) - 0.5;
    for (&w_norm) |*v| v.* = 0.8 + 0.4 * rng.random().float(f32);

    // Reference: chained wideRead -> cappedSqRelu(.dense) -> wideWrite (via legacy sync Ops)
    const legacy_gpu = Ops{ .allocator = std.testing.allocator, .ctx = &ctx };
    var ref_h: [t * d]f32 = undefined;
    var ref_act: [t * d]f32 = undefined;
    var ref_z: [t * s * d]f32 = undefined;
    try legacy_gpu.wideReadFwd(.{ .x = &x_stream, .logits = &logits, .weight = &w_norm, .eps = 1e-5, .bf16 = true }, &ref_h);
    try legacy_gpu.activation(&ref_h, &ref_act, null, .dense);
    try legacy_gpu.wideWriteFwd(.{ .x = &x_stream, .y = &ref_act, .dim = d, .write = &logits, .retention = &ret, .max_forget = 0.1 }, &ref_z);

    // Coalesced GPU-resident chain in 1 CB
    const g_x = try arena.upload(&x_stream);
    const g_l = try arena.upload(&logits);
    const g_r = try arena.upload(&ret);
    const g_w = try arena.upload(&w_norm);
    const g_h = try arena.alloc(f32, t * d);
    const g_act = try arena.alloc(f32, t * d);
    const g_z = try arena.alloc(f32, t * s * d);

    // Warmup pipelines
    try wideResReadGpu(&stream, g_x, g_l, g_w, g_h, t, s, d, 1e-5, true);
    try cappedSqReluFwdGpu(&stream, g_h, g_act, t * d, .dense);
    try wideResWriteGpu(&stream, g_x, g_act, g_l, g_r, g_z, t, s, d, 0.1);
    try stream.sync();
    try std.testing.expect(relErr(&ref_z, g_z.hostSlice(f32)) < 1e-5);

    // Benchmark: 20 chained blocks (60 ops) in 1 CB vs 60 synchronous legacy ops!
    const iters: usize = 20;
    const t0_sync = monoNs();
    for (0..iters) |_| {
        try legacy_gpu.wideReadFwd(.{ .x = &x_stream, .logits = &logits, .weight = &w_norm, .eps = 1e-5, .bf16 = true }, &ref_h);
        try legacy_gpu.activation(&ref_h, &ref_act, null, .dense);
        try legacy_gpu.wideWriteFwd(.{ .x = &x_stream, .y = &ref_act, .dim = d, .write = &logits, .retention = &ret, .max_forget = 0.1 }, &ref_z);
    }
    const sync_ns = monoNs() - t0_sync;

    stream.submissions = 0;
    stream.dispatches = 0;
    const t0_coal = monoNs();
    for (0..iters) |_| {
        try wideResReadGpu(&stream, g_x, g_l, g_w, g_h, t, s, d, 1e-5, true);
        try cappedSqReluFwdGpu(&stream, g_h, g_act, t * d, .dense);
        try wideResWriteGpu(&stream, g_x, g_act, g_l, g_r, g_z, t, s, d, 0.1);
    }
    try stream.sync();
    const coal_ns = monoNs() - t0_coal;

    try std.testing.expectEqual(@as(u64, 1), stream.submissions);
    try std.testing.expectEqual(@as(u64, iters * 3), stream.dispatches);
    const speedup = @as(f64, @floatFromInt(sync_ns)) / @as(f64, @floatFromInt(@max(coal_ns, 1)));
    std.debug.print(
        "[tune_m5_ops] 60-op chain (20x wideRead+act+wideWrite): sync={d:.2}ms vs coalesced(1 CB)={d:.2}ms ({d:.1}x speedup)\n",
        .{ @as(f64, @floatFromInt(sync_ns)) / 1e6, @as(f64, @floatFromInt(coal_ns)) / 1e6, speedup },
    );
    try std.testing.expect(coal_ns < sync_ns);
}

test "tune_host: M5 router zero-weight NaN guard and Q-chunked DSA source checks" {
    try std.testing.expect(std.mem.indexOf(u8, m5_gpu_source, "if (wj == 0.f || eid >= E) continue;") != null);
    try std.testing.expect(std.mem.indexOf(u8, m5_gpu_source, "simdgroup_barrier(mem_flags::mem_device);") != null);
    try std.testing.expect(std.mem.indexOf(u8, m5_gpu_source, "w_sum > 0.f && isfinite(w_sum)") != null);
    try std.testing.expect(std.mem.indexOf(u8, batch_source, "min(p[2]+id+1,p[1])") != null);
}
