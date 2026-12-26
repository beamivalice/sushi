//! Pure MSL kernel sources and `KernelSpec` descriptors for Mistral 5 resident W16 PAIR1 MoE
//! (`gen-metallib` leaf — ZERO `../tensor/api.zig`, ZERO `../tensor/core.zig`, ZERO `mistral5_mlp.zig`).
const std = @import("std");
const format = @import("sushi_trellis_sources").format;
const custom = @import("../tensor/metallib_custom.zig");
const msl = @import("msl.zig");

pub const rates = [_]u32{ 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64 };

pub const Path = enum { decode, matrix, int8 };

const input = msl.input;
const output = msl.output;

fn fc(name: []const u8) custom.ParamSpec {
    return .{ .name = name, .kind = .fc_int };
}

fn flag(name: []const u8) custom.ParamSpec {
    return .{ .name = name, .kind = .fc_bool };
}

pub fn dtype(comptime path: Path) @TypeOf(.float32) {
    return switch (path) {
        .decode => .float32,
        .matrix => .float16,
        .int8 => .int8,
    };
}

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

// Expand one group prefix per routed row, alongside the input transform.
const prepare =
    \\uint lane=thread_index_in_simdgroup,row=threadgroup_position_in_grid.y;
    \\uint count=uint(ids_shape[0])*uint(ids_shape[1]);
    \\uint slot=ids_shape[0]>1?order[row]:row, L=x_shape[1];
    \\uint raw_e=slot<count?ids[slot]:~0u;
    \\if(raw_e>=uint(suh_shape[0])/L) {
    \\    if(threadgroup_position_in_grid.x==0 && lane==0) desc[4*row]=0;
    \\    return;
    \\}
    \\uint e=raw_e;
    \\uint col=threadgroup_position_in_grid.x*128+4*lane;
    \\if(threadgroup_position_in_grid.x==0) {
    \\    uint g=0;
    \\    for(uint j=lane;j<uint(meta_shape[0]);j+=32)
    \\        if((meta[j*meta_shape[1]]&511u)<=e) g=j;
    \\    uint i=simd_max(g)*meta_shape[1];
    \\    if(lane==0) {
    \\        uint tag=meta[i], h=((tag>>9)&63u)*128, local=e-(tag&511u);
    \\        uint up=meta[i+1], down=meta[i+2], tiles=local*(L/16)*(h/16);
    \\        desc[4*row]=h;
    \\        desc[4*row+1]=(tag>>15)*128+local*h;
    \\        desc[4*row+2]=up+tiles*((up&31u)+1);
    \\        desc[4*row+3]=down+tiles*((down&31u)+1);
    \\    }
    \\}
    \\size_t i=size_t(row)*L+col,s=size_t(e)*L+col;
    \\float4 v=float4(*(const device bfloat4*)(x+size_t(slot/uint(ids_shape[1]))*L+col));
    \\
;

const mid =
    \\uint lane=thread_index_in_simdgroup,row=threadgroup_position_in_grid.y;
    \\uint col=thread_position_in_grid.x*4;
    \\uint2 d=*(const device uint2*)(desc+4*row);
    \\if(col>=d.x) return;
    \\size_t i=size_t(row)*up_stride+col,s=d.y+col;
    \\float4 v=m5_h128(*(const device float4*)(up+i),lane)*float4(*(const device half4*)(svh+s));
    \\float4 vb=float4(bfloat4(v));
    \\float4 c=0.f;
    \\if(vb.x>0.f) c.x=float(bfloat(16.f*precise::tanh(vb.x*0.0625f)));
    \\if(vb.y>0.f) c.y=float(bfloat(16.f*precise::tanh(vb.y*0.0625f)));
    \\if(vb.z>0.f) c.z=float(bfloat(16.f*precise::tanh(vb.z*0.0625f)));
    \\if(vb.w>0.f) c.w=float(bfloat(16.f*precise::tanh(vb.w*0.0625f)));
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
    \\scale=finite?(tiny?-scale:scale):NAN;
    \\char4 q=finite && peak>0.f?char4(clamp(rint(v*(127.f/peak)),-127.f,127.f)):char4(0);
    \\
;

const finish =
    \\uint lane=thread_index_in_simdgroup,t=threadgroup_position_in_grid.y;
    \\uint sg=simdgroup_index_in_threadgroup,nsg=simdgroups_per_threadgroup;
    \\uint col=threadgroup_position_in_grid.x*128+4*lane,L=x_shape[1];
    \\uint max_e=uint(svh_shape[0])/L;
    \\uint count=MIX?uint(ids_shape[1]):1u;
    \\uint base_slot=t*count;
    \\uint total_rows=SPLIT?uint(ids_shape[0])*uint(ids_shape[1]):0u;
    \\uint split_k=SPLIT?uint(x_shape[0])/total_rows:1u;
    \\size_t split_stride=SPLIT?size_t(total_rows)*L:0u;
    \\if(!MIX) {
    \\    uint e=ids[base_slot];
    \\    float4 sum=0;
    \\    if(e<max_e) {
    \\        const device float* xp=x+size_t(base_slot)*L+col;
    \\        float4 sv=float4(*(const device half4*)(svh+size_t(e)*L+col));
    \\        float4 v;
    \\        if(SPLIT) {
    \\            if(split_k==4u) {
    \\                float4 v0=*(const device float4*)(xp);
    \\                float4 v1=*(const device float4*)(xp+split_stride);
    \\                float4 v2=*(const device float4*)(xp+2u*split_stride);
    \\                float4 v3=*(const device float4*)(xp+3u*split_stride);
    \\                v=(v0+v1)+(v2+v3);
    \\            } else if(split_k==2u) {
    \\                v=*(const device float4*)(xp)+*(const device float4*)(xp+split_stride);
    \\            } else {
    \\                v=*(const device float4*)xp;
    \\                for(uint s=1;s<split_k;s++) { xp+=split_stride; v+=*(const device float4*)xp; }
    \\            }
    \\        } else {
    \\            v=*(const device float4*)xp;
    \\        }
    \\        sum=m5_h128(v,lane)*sv;
    \\    }
    \\    *(device float4*)(y+size_t(t)*L+col)=sum;
    \\    return;
    \\}
    \\threadgroup float4 partials[8*32];
    \\uint e_lane=lane<count?ids[base_slot+lane]:max_e;
    \\float w_lane=lane<count?weights[base_slot+lane]:0.f;
    \\float4 sum=0;
    \\for(uint j=sg;j<count;j+=nsg) {
    \\    uint e=simd_shuffle(e_lane,j);
    \\    float w=simd_shuffle(w_lane,j);
    \\    if(e>=max_e) continue;
    \\    const device float* xp=x+size_t(base_slot+j)*L+col;
    \\    float4 sv=float4(*(const device half4*)(svh+size_t(e)*L+col));
    \\    float4 v;
    \\    if(SPLIT) {
    \\        if(split_k==4u) {
    \\            float4 v0=*(const device float4*)(xp);
    \\            float4 v1=*(const device float4*)(xp+split_stride);
    \\            float4 v2=*(const device float4*)(xp+2u*split_stride);
    \\            float4 v3=*(const device float4*)(xp+3u*split_stride);
    \\            v=(v0+v1)+(v2+v3);
    \\        } else if(split_k==2u) {
    \\            v=*(const device float4*)(xp)+*(const device float4*)(xp+split_stride);
    \\        } else {
    \\            v=*(const device float4*)xp;
    \\            for(uint s=1;s<split_k;s++) { xp+=split_stride; v+=*(const device float4*)xp; }
    \\        }
    \\    } else {
    \\        v=*(const device float4*)xp;
    \\    }
    \\    sum=fma(m5_h128(v,lane)*sv,float4(w),sum);
    \\}
    \\if(nsg>1u) {
    \\    partials[sg*32u+lane]=sum;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(sg==0u) {
    \\        for(uint s=1u;s<nsg;s++) sum+=partials[s*32u+lane];
    \\        *(device float4*)(y+size_t(t)*L+col)=sum;
    \\    }
    \\    return;
    \\}
    \\*(device float4*)(y+size_t(t)*L+col)=sum;
;

fn codebooks() []const u8 {
    @setEvalBranchQuota(200000);
    var rows: []const u8 = "constant uint m5_books[][5]={";
    for (rates) |n| {
        const rate: format.Rate = .{ .n = n };
        const p = format.pair1Pair(rate).?;
        const scale = format.int8WeightScale(.{ .codebook = .pair1 }, rate).?;
        rows = rows ++ std.fmt.comptimePrint("{{{d}u,{d}u,{d}u,{d}u,{d}u}},", .{ p.mult, p.rot, p.mask0, p.mask1, scale.inv_sw_h_bits });
    }
    return rows ++ "};\n";
}

// Compact per-rate metadata for the 4-Group PAIR1 decode kernel:
// {mult, mask0, mask1, packed(sh1 | sh3<<5 | sh5<<10 | (W-sh1)<<15 | rot<<20)}.
fn pair1MetaTable() []const u8 {
    @setEvalBranchQuota(200000);
    const p32 = format.pair1Pair(.{ .n = 32 }).?;
    const p64 = format.pair1Pair(.{ .n = 64 }).?;
    for (rates) |n| {
        const p = format.pair1Pair(.{ .n = n }).?;
        if (n >= 46 and n <= 62 and p.rot != 19) @compileError("M5 PAIR1 G3 rot invariant mismatch");
    }
    var rows: []const u8 = std.fmt.comptimePrint(
        \\constant uint M5_P1_32_MULT={d}u,M5_P1_32_ROT={d}u,M5_P1_32_M0={d}u,M5_P1_32_M1={d}u;
        \\constant uint M5_P1_64_MULT={d}u,M5_P1_64_ROT={d}u,M5_P1_64_M0={d}u,M5_P1_64_M1={d}u;
        \\constant uint4 m5_p1_meta[21]={{
    , .{
        p32.mult, p32.rot, p32.mask0, p32.mask1,
        p64.mult, p64.rot, p64.mask0, p64.mask1,
    });
    for (rates) |n| {
        const p = format.pair1Pair(.{ .n = n }).?;
        const w = n / 2;
        const sh1 = w - ((2 * n) >> 4);
        const sh3 = w - ((4 * n) >> 4);
        const sh5 = w - ((6 * n) >> 4);
        const rem = w - sh1;
        const packed_sh = sh1 | (sh3 << 5) | (sh5 << 10) | (rem << 15) | (@as(u32, p.rot) << 20);
        rows = rows ++ std.fmt.comptimePrint("{{{d}u,{d}u,{d}u,{d}u}},", .{ p.mult, p.mask0, p.mask1, packed_sh });
    }
    return rows ++ "};\n";
}

const gemm =
    \\uint lane=thread_index_in_simdgroup;
    \\uint col=(thread_position_in_grid.x-lane)/DIV;
    \\uint win=threadgroup_position_in_grid.y,first=win,stop=win+1;
    \\if(sorted) {
    \\    uint count=windows[3*win+2];
    \\    if(!count) return;
    \\    first=windows[3*win+1];
    \\    stop=first+count;
    \\}
    \\uint H=desc[4*first], pitch=x_shape[1], outPitch=threads_per_grid.x/DIV;
    \\uint K=DOWN?H:pitch, N=DOWN?outPitch:H;
    \\if(col>=N) return;
    \\uint packed=desc[4*first+(DOWN?3:2)], W=(packed&31u)+1;
    \\const device uint *tiles=(const device uint*)trellis+(packed&~31u)+(col/32)*(K/16)*2*W;
    \\
;

// Each lane reads two or three words within the tile; used by non-NAX FP16 SMAT.
const window_header = codebooks() ++
    \\template<uint N> struct M5PairWindow {
    \\    uint last,prev,prev2,shift,g0,g1,g2;
    \\    inline __attribute__((always_inline)) M5PairWindow(uint n,uint j1) thread {
    \\        uint e3=((j1+1)*n)>>3;
    \\        uint e2=(j1*n)>>3;
    \\        uint e1=((j1-1)*n)>>3;
    \\        uint e0=((j1-2)*n)>>3;
    \\        last=(e3-1)>>5;
    \\        prev=last?last-1:n/2-1;
    \\        prev2=prev?prev-1:n/2-1;
    \\        shift=(-e3)&31u;
    \\        g2=e3-e2;
    \\        g1=e3-e1;
    \\        g0=e3-e0;
    \\    }
    \\    inline __attribute__((always_inline)) void read2(const device uint* tile,constant uint* book,thread half4& w0,thread half4& w1) const thread {
    \\        uint bits=(tile[last]>>shift)|((tile[prev]<<(31-shift))<<1);
    \\        uint s0,s1,s2;
    \\        if constexpr(N!=0 && (N%8)==0) { s0=3*N/8; s1=N/4; s2=N/8; }
    \\        else if constexpr(N!=0 && (N%4)==0) { s2=g2; s1=N/4; s0=g2+N/4; }
    \\        else { s0=g0; s1=g1; s2=g2; }
    \\        uint2 p0=(uint2(bits>>s0,bits>>s1)&65535u)*book[0];
    \\        uint2 p1=(uint2(bits>>s2,bits)&65535u)*book[0];
    \\        half4 a0=as_type<half4>(p0&book[2]);
    \\        half4 b0=as_type<half4>(rotate(p0,uint2(book[1]))&book[3]);
    \\        half4 a1=as_type<half4>(p1&book[2]);
    \\        half4 b1=as_type<half4>(rotate(p1,uint2(book[1]))&book[3]);
    \\        w0=half4(a0.x+a0.y,b0.x+b0.y,a0.z+a0.w,b0.z+b0.w)*4096.h;
    \\        w1=half4(a1.x+a1.y,b1.x+b1.y,a1.z+a1.w,b1.z+b1.w)*4096.h;
    \\    }
    \\    template<bool TWO_LOADS>
    \\    inline __attribute__((always_inline)) void read2_wide(const device uint* tile,constant uint* book,thread half4& w0,thread half4& w1) const thread {
    \\        ulong bits=(ulong(tile[last])>>shift)|(ulong(tile[prev])<<(32u-shift));
    \\        if constexpr(!TWO_LOADS) {
    \\            if(g0+shift>48u) bits|=ulong(tile[prev2])<<(64u-shift);
    \\        }
    \\        uint s0,s1,s2;
    \\        if constexpr(N!=0 && (N%8)==0) { s0=3*N/8; s1=N/4; s2=N/8; }
    \\        else if constexpr(N!=0 && (N%4)==0) { s2=g2; s1=N/4; s0=g2+N/4; }
    \\        else { s0=g0; s1=g1; s2=g2; }
    \\        uint2 p0=(uint2(uint(bits>>s0),uint(bits>>s1))&65535u)*book[0];
    \\        uint2 p1=(uint2(uint(bits>>s2),uint(bits))&65535u)*book[0];
    \\        half4 a0=as_type<half4>(p0&book[2]);
    \\        half4 b0=as_type<half4>(rotate(p0,uint2(book[1]))&book[3]);
    \\        half4 a1=as_type<half4>(p1&book[2]);
    \\        half4 b1=as_type<half4>(rotate(p1,uint2(book[1]))&book[3]);
    \\        w0=half4(a0.x+a0.y,b0.x+b0.y,a0.z+a0.w,b0.z+b0.w)*4096.h;
    \\        w1=half4(a1.x+a1.y,b1.x+b1.y,a1.z+a1.w,b1.z+b1.w)*4096.h;
    \\    }
    \\};
    \\
;

// Dispatch once per expert window across every supported rate so no fallback
// path forces dynamic constant-pointer reloads into the register footprint.
fn byRate(comptime call: []const u8) []const u8 {
    @setEvalBranchQuota(10000);
    var body: []const u8 = "switch(2*W) {\n";
    for (rates) |n| {
        body = body ++ std.fmt.comptimePrint("case {d}: project<{d}>", .{ n, n }) ++ call ++ "; break;\n";
    }
    return body ++ "default: break;\n}\n";
}

// M5 Ultra PAIR1 Grand Champion multi-SG OT2 (32 cols/TG) 4-Group decode engine:
//   G1: N == 32           -> u16 (lane ^ 1) 4-load-first + rotate_up + extract_bits + low-reg PI MAC
//   G2: N = 24..44, N!=32 -> packed_uint2 + simd_broadcast + stream MAC
//   G3: N = 46..62        -> 2-scalar s2 + rotate_up + exact branchless c0 + 2-tier constant-folded MAC
//   G4: N == 64           -> 2-scalar u64 4-load-first, zero shuffles + stream MAC
// Deferring the exact power-of-2 *4096.0f scale to the 32-lane coalesced bank-free epilogue
// eliminates per-tile half4 multiplies while preserving 0-ULP parity across M=1 and M>1.
const simd_header = pair1MetaTable() ++
    \\__attribute__((always_inline)) static inline float2 m5_dec_pair(uint cw16,uint mult,uint rot,uint m0,uint m1) {
    \\    const uint p=cw16*mult;
    \\    const uint q=rotate(p,rot);
    \\    const half4 h=as_type<half4>(uint2(p&m0,q&m1));
    \\    return float2(h.xz+h.yw);
    \\}
    \\__attribute__((always_inline)) static inline void m5_smac2(uint cw16,uint mult,uint rot,uint m0,uint m1,float2 xv,thread float& acc) {
    \\    const float2 v=m5_dec_pair(cw16,mult,rot,m0,m1);
    \\    acc=fma(xv.y,v.y,fma(xv.x,v.x,acc));
    \\}
    \\__attribute__((always_inline)) static inline void m5_smac2_2(uint cw16,uint mult,uint rot,uint m0,uint m1,float2 x0,float2 x1,thread float& a0,thread float& a1) {
    \\    const float2 v=m5_dec_pair(cw16,mult,rot,m0,m1);
    \\    a0=fma(x0.y,v.y,fma(x0.x,v.x,a0));
    \\    a1=fma(x1.y,v.y,fma(x1.x,v.x,a1));
    \\}
    \\__attribute__((always_inline)) static inline void m5_pi_mac8_32(uint a,float2 xlo,float2 xhi,thread float2& lo,thread float2& hi) {
    \\    const uint v=(simd_shuffle_rotate_up(a,1u)<<16u)|a;
    \\    lo=fma(xlo,m5_dec_pair(extract_bits(v,12u,16u),M5_P1_32_MULT,M5_P1_32_ROT,M5_P1_32_M0,M5_P1_32_M1),lo);
    \\    hi=fma(xlo,m5_dec_pair(extract_bits(v,4u,16u),M5_P1_32_MULT,M5_P1_32_ROT,M5_P1_32_M0,M5_P1_32_M1),hi);
    \\    lo=fma(xhi,m5_dec_pair(extract_bits(v,8u,16u),M5_P1_32_MULT,M5_P1_32_ROT,M5_P1_32_M0,M5_P1_32_M1),lo);
    \\    hi=fma(xhi,m5_dec_pair(a,M5_P1_32_MULT,M5_P1_32_ROT,M5_P1_32_M0,M5_P1_32_M1),hi);
    \\}
    \\__attribute__((always_inline)) static inline void m5_pi_mac8_32_2(uint a,float2 x0l,float2 x0h,float2 x1l,float2 x1h,thread float2& lo0,thread float2& hi0,thread float2& lo1,thread float2& hi1) {
    \\    const uint v=(simd_shuffle_rotate_up(a,1u)<<16u)|a;
    \\    const float2 w0=m5_dec_pair(extract_bits(v,12u,16u),M5_P1_32_MULT,M5_P1_32_ROT,M5_P1_32_M0,M5_P1_32_M1);
    \\    lo0=fma(x0l,w0,lo0); lo1=fma(x1l,w0,lo1);
    \\    const float2 w1=m5_dec_pair(extract_bits(v,4u,16u),M5_P1_32_MULT,M5_P1_32_ROT,M5_P1_32_M0,M5_P1_32_M1);
    \\    hi0=fma(x0l,w1,hi0); hi1=fma(x1l,w1,hi1);
    \\    const float2 w2=m5_dec_pair(extract_bits(v,8u,16u),M5_P1_32_MULT,M5_P1_32_ROT,M5_P1_32_M0,M5_P1_32_M1);
    \\    lo0=fma(x0h,w2,lo0); lo1=fma(x1h,w2,lo1);
    \\    const float2 w3=m5_dec_pair(a,M5_P1_32_MULT,M5_P1_32_ROT,M5_P1_32_M0,M5_P1_32_M1);
    \\    hi0=fma(x0h,w3,hi0); hi1=fma(x1h,w3,hi1);
    \\}
    \\__attribute__((always_inline)) static inline void m5_mac_g2(uint2 raw,bool is0,uint s,constant uint4* mp,uint m44,float2 xlo,float2 xhi,thread float& lo,thread float& hi) {
    \\    const uint4 m=*mp;
    \\    const uint wrap=simd_broadcast(raw.y,31u);
    \\    const uint a=is0?raw.x:raw.y;
    \\    const uint b=is0?wrap:raw.x;
    \\    const uint w0=uint(((ulong(b)<<32u)|ulong(a))>>s);
    \\    const uint c0=((w0>>(m.w&31u))&0xFFFFu)|(((b>>s)<<15u)&m44);
    \\    const uint rot=m.w>>20u;
    \\    m5_smac2(c0,m.x,rot,m.y,m.z,xlo,lo);
    \\    m5_smac2((w0>>((m.w>>10u)&31u))&0xFFFFu,m.x,rot,m.y,m.z,xlo,hi);
    \\    m5_smac2((w0>>((m.w>>5u)&31u))&0xFFFFu,m.x,rot,m.y,m.z,xhi,lo);
    \\    m5_smac2(w0&0xFFFFu,m.x,rot,m.y,m.z,xhi,hi);
    \\}
    \\__attribute__((always_inline)) static inline void m5_mac_g2_2(uint2 raw,bool is0,uint s,constant uint4* mp,uint m44,float2 x0l,float2 x0h,float2 x1l,float2 x1h,thread float& lo0,thread float& hi0,thread float& lo1,thread float& hi1) {
    \\    const uint4 m=*mp;
    \\    const uint wrap=simd_broadcast(raw.y,31u);
    \\    const uint a=is0?raw.x:raw.y;
    \\    const uint b=is0?wrap:raw.x;
    \\    const uint w0=uint(((ulong(b)<<32u)|ulong(a))>>s);
    \\    const uint c0=((w0>>(m.w&31u))&0xFFFFu)|(((b>>s)<<15u)&m44);
    \\    const uint rot=m.w>>20u;
    \\    m5_smac2_2(c0,m.x,rot,m.y,m.z,x0l,x1l,lo0,lo1);
    \\    m5_smac2_2((w0>>((m.w>>10u)&31u))&0xFFFFu,m.x,rot,m.y,m.z,x0l,x1l,hi0,hi1);
    \\    m5_smac2_2((w0>>((m.w>>5u)&31u))&0xFFFFu,m.x,rot,m.y,m.z,x0h,x1h,lo0,lo1);
    \\    m5_smac2_2(w0&0xFFFFu,m.x,rot,m.y,m.z,x0h,x1h,hi0,hi1);
    \\}
    \\__attribute__((always_inline)) static inline void m5_mac_g3(uint2 raw,uint s,constant uint4* mp,float2 xlo,float2 xhi,thread float& lo,thread float& hi) {
    \\    const uint4 m=*mp;
    \\    const uint w0=uint(((ulong(raw.y)<<32u)|ulong(raw.x))>>s);
    \\    const uint prior=simd_shuffle_rotate_up(w0,1u);
    \\    const uint c0=((w0>>(m.w&31u))|(prior<<((m.w>>15u)&31u)))&0xFFFFu;
    \\    m5_smac2(c0,m.x,19u,m.y,m.z,xlo,lo);
    \\    m5_smac2((w0>>((m.w>>10u)&31u))&0xFFFFu,m.x,19u,m.y,m.z,xlo,hi);
    \\    m5_smac2((w0>>((m.w>>5u)&31u))&0xFFFFu,m.x,19u,m.y,m.z,xhi,lo);
    \\    m5_smac2(w0&0xFFFFu,m.x,19u,m.y,m.z,xhi,hi);
    \\}
    \\__attribute__((always_inline)) static inline void m5_mac_g3_2(uint2 raw,uint s,constant uint4* mp,float2 x0l,float2 x0h,float2 x1l,float2 x1h,thread float& lo0,thread float& hi0,thread float& lo1,thread float& hi1) {
    \\    const uint4 m=*mp;
    \\    const uint w0=uint(((ulong(raw.y)<<32u)|ulong(raw.x))>>s);
    \\    const uint prior=simd_shuffle_rotate_up(w0,1u);
    \\    const uint c0=((w0>>(m.w&31u))|(prior<<((m.w>>15u)&31u)))&0xFFFFu;
    \\    m5_smac2_2(c0,m.x,19u,m.y,m.z,x0l,x1l,lo0,lo1);
    \\    m5_smac2_2((w0>>((m.w>>10u)&31u))&0xFFFFu,m.x,19u,m.y,m.z,x0l,x1l,hi0,hi1);
    \\    m5_smac2_2((w0>>((m.w>>5u)&31u))&0xFFFFu,m.x,19u,m.y,m.z,x0h,x1h,lo0,lo1);
    \\    m5_smac2_2(w0&0xFFFFu,m.x,19u,m.y,m.z,x0h,x1h,hi0,hi1);
    \\}
    \\__attribute__((always_inline)) static inline void m5_mac_g4(uint2 raw,float2 xlo,float2 xhi,thread float& lo,thread float& hi) {
    \\    const uint curr=raw.x,prev=raw.y;
    \\    m5_smac2(((prev<<8u)|(curr>>24u))&0xFFFFu,M5_P1_64_MULT,M5_P1_64_ROT,M5_P1_64_M0,M5_P1_64_M1,xlo,lo);
    \\    m5_smac2(extract_bits(curr,8u,16u),M5_P1_64_MULT,M5_P1_64_ROT,M5_P1_64_M0,M5_P1_64_M1,xlo,hi);
    \\    m5_smac2(curr>>16u,M5_P1_64_MULT,M5_P1_64_ROT,M5_P1_64_M0,M5_P1_64_M1,xhi,lo);
    \\    m5_smac2(curr&0xFFFFu,M5_P1_64_MULT,M5_P1_64_ROT,M5_P1_64_M0,M5_P1_64_M1,xhi,hi);
    \\}
    \\__attribute__((always_inline)) static inline void m5_mac_g4_2(uint2 raw,float2 x0l,float2 x0h,float2 x1l,float2 x1h,thread float& lo0,thread float& hi0,thread float& lo1,thread float& hi1) {
    \\    const uint curr=raw.x,prev=raw.y;
    \\    m5_smac2_2(((prev<<8u)|(curr>>24u))&0xFFFFu,M5_P1_64_MULT,M5_P1_64_ROT,M5_P1_64_M0,M5_P1_64_M1,x0l,x1l,lo0,lo1);
    \\    m5_smac2_2(extract_bits(curr,8u,16u),M5_P1_64_MULT,M5_P1_64_ROT,M5_P1_64_M0,M5_P1_64_M1,x0l,x1l,hi0,hi1);
    \\    m5_smac2_2(curr>>16u,M5_P1_64_MULT,M5_P1_64_ROT,M5_P1_64_M0,M5_P1_64_M1,x0h,x1h,lo0,lo1);
    \\    m5_smac2_2(curr&0xFFFFu,M5_P1_64_MULT,M5_P1_64_ROT,M5_P1_64_M0,M5_P1_64_M1,x0h,x1h,hi0,hi1);
    \\}
    \\__attribute__((always_inline)) static inline void m5_reduce_store(threadgroup float* part,float2 a,float2 b,device float* y_row,uint S,uint sg,uint lane) {
    \\    a+=simd_shuffle_xor(a,1); a+=simd_shuffle_xor(a,2);
    \\    b+=simd_shuffle_xor(b,1); b+=simd_shuffle_xor(b,2);
    \\    if((lane&3u)==0u) {
    \\        threadgroup float* pt=part+sg*32u+(lane>>2u);
    \\        pt[0]=a.x; pt[8]=a.y; pt[16]=b.x; pt[24]=b.y;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(sg==0u) {
    \\        const threadgroup float* pt=part+lane;
    \\        float sum=(pt[0]+pt[32])+(pt[64]+pt[96]);
    \\        if(S>=8u)  sum+=(pt[128]+pt[160])+(pt[192]+pt[224]);
    \\        if(S==16u) sum+=((pt[256]+pt[288])+(pt[320]+pt[352]))+((pt[384]+pt[416])+(pt[448]+pt[480]));
    \\        y_row[lane]=sum*4096.0f;
    \\    }
    \\}
    \\
;

// OT2 (32 cols/TG) multi-SG PAIR1 decode body:
// SINGLE=true compiles strictly the M=1 4-group block2 kernel (EstRegs ~54 LOW, 0 B alloca, 1w TG).
// SINGLE=false runs the identical 4-group block2 schedule over each sorted window for 0-ULP M=1..16 parity.
const simd =
    \\const uint S=uint(NSG);
    \\const uint sg=simdgroup_index_in_threadgroup;
    \\const uint lane=thread_index_in_simdgroup;
    \\const uint col=threadgroup_position_in_grid.x*32u;
    \\uint first=threadgroup_position_in_grid.y,stop=first+1u;
    \\if(!SINGLE) {
    \\    const uint count=windows[3u*first+2u];
    \\    if(!count) return;
    \\    first=windows[3u*first+1u];
    \\    stop=first+count;
    \\}
    \\const uint H=desc[4u*first];
    \\if(H==0u) return;
    \\const uint pitch=uint(x_shape[1]);
    \\const uint outPitch=threadgroups_per_grid.x*32u;
    \\const uint K=DOWN?H:pitch;
    \\const uint Ndim=DOWN?outPitch:H;
    \\if(col>=Ndim) return;
    \\const uint IT=K>>4u;
    \\const uint packed=desc[4u*first+(DOWN?3u:2u)];
    \\const uint W=(packed&31u)+1u;
    \\uint tk_begin=0u,tk_end=IT;
    \\const uint split_k=threadgroups_per_grid.z;
    \\const uint z=threadgroup_position_in_grid.z;
    \\if(split_k>1u) {
    \\    y+=size_t(z)*size_t(x_shape[0])*outPitch;
    \\    if(K>=256u) {
    \\        const uint chunk=(IT+split_k-1u)/split_k;
    \\        tk_begin=z*chunk;
    \\        tk_end=min(tk_begin+chunk,IT);
    \\    } else if(z>0u) {
    \\        tk_begin=IT;
    \\        tk_end=IT;
    \\    }
    \\}
    \\const uint step=2u*S;
    \\const uint tk0=tk_begin+2u*sg;
    \\const int rem_t0=int(tk_end)-int(tk0);
    \\const device uint* base=(const device uint*)trellis+size_t(packed&~31u)+(size_t(col>>5u)*IT+tk0)*(2u*W);
    \\threadgroup float part[16*32];
    \\if(SINGLE) {
    \\    const device float2* xp=(const device float2*)(x+size_t(first)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\    device float* y_out=y+size_t(first)*outPitch+col;
    \\    float2 a=0.f,b=0.f;
    \\    int rem_t=rem_t0;
    \\    if(W==16u) {
    \\        float2 lo0p=0.f,hi0p=0.f,lo1p=0.f,hi1p=0.f;
    \\        const device ushort* ph=(const device ushort*)base+(lane^1u);
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint u=ph[0],v=ph[32u],t=ph[64u],zw=ph[96u];
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_pi_mac8_32(u,x0l,x0h,lo0p,hi0p);
    \\            m5_pi_mac8_32(v,x0l,x0h,lo1p,hi1p);
    \\            const float2 x1l=xp[8],x1h=xp[12];
    \\            m5_pi_mac8_32(t,x1l,x1h,lo0p,hi0p);
    \\            m5_pi_mac8_32(zw,x1l,x1h,lo1p,hi1p);
    \\            ph+=step*64u; xp+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint u=ph[0],v=ph[32u];
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_pi_mac8_32(u,x0l,x0h,lo0p,hi0p);
    \\            m5_pi_mac8_32(v,x0l,x0h,lo1p,hi1p);
    \\        }
    \\        a=float2(lo0p.x+lo0p.y,hi0p.x+hi0p.y);
    \\        b=float2(lo1p.x+lo1p.y,hi1p.x+hi1p.y);
    \\    } else if(W<=22u) {
    \\        constant uint4* mp=&m5_p1_meta[W-12u];
    \\        const uint m44=(W==22u)?0x8000u:0u;
    \\        const uint end=W*lane+W;
    \\        const uint last=(end-1u)>>5u;
    \\        const bool is0=(last==0u);
    \\        const uint s=(0u-end)&31u;
    \\        const device uint* p=base+(is0?0u:(last-1u));
    \\        float l=0.f,h=0.f,mn=0.f,nn=0.f;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(*(const device packed_uint2*)(p));
    \\            const uint2 v=uint2(*(const device packed_uint2*)(p+W));
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g2(u,is0,s,mp,m44,x0l,x0h,l,h);
    \\            m5_mac_g2(v,is0,s,mp,m44,x0l,x0h,mn,nn);
    \\            const uint2 t=uint2(*(const device packed_uint2*)(p+2u*W));
    \\            const uint2 zw=uint2(*(const device packed_uint2*)(p+3u*W));
    \\            const float2 x1l=xp[8],x1h=xp[12];
    \\            m5_mac_g2(t,is0,s,mp,m44,x1l,x1h,l,h);
    \\            m5_mac_g2(zw,is0,s,mp,m44,x1l,x1h,mn,nn);
    \\            p+=step*(2u*W); xp+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(*(const device packed_uint2*)(p));
    \\            const uint2 v=uint2(*(const device packed_uint2*)(p+W));
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g2(u,is0,s,mp,m44,x0l,x0h,l,h);
    \\            m5_mac_g2(v,is0,s,mp,m44,x0l,x0h,mn,nn);
    \\        }
    \\        a=float2(l,h); b=float2(mn,nn);
    \\    } else if(W<32u) {
    \\        constant uint4* mp=&m5_p1_meta[W-12u];
    \\        const uint end=W*lane+W;
    \\        const uint last=(end-1u)>>5u;
    \\        const uint prev=(last==0u)?(W-1u):(last-1u);
    \\        const uint s=(0u-end)&31u;
    \\        const device uint* pl=base+last;
    \\        const device uint* pp=base+prev;
    \\        float l=0.f,h=0.f,mn=0.f,nn=0.f;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[W],pp[W]);
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g3(u,s,mp,x0l,x0h,l,h);
    \\            m5_mac_g3(v,s,mp,x0l,x0h,mn,nn);
    \\            const uint2 t=uint2(pl[2u*W],pp[2u*W]);
    \\            const uint2 zw=uint2(pl[3u*W],pp[3u*W]);
    \\            const float2 x1l=xp[8],x1h=xp[12];
    \\            m5_mac_g3(t,s,mp,x1l,x1h,l,h);
    \\            m5_mac_g3(zw,s,mp,x1l,x1h,mn,nn);
    \\            pl+=step*(2u*W); pp+=step*(2u*W); xp+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[W],pp[W]);
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g3(u,s,mp,x0l,x0h,l,h);
    \\            m5_mac_g3(v,s,mp,x0l,x0h,mn,nn);
    \\        }
    \\        a=float2(l,h); b=float2(mn,nn);
    \\    } else {
    \\        const device uint* pl=base+lane;
    \\        const device uint* pp=base+((lane+31u)&31u);
    \\        float l=0.f,h=0.f,mn=0.f,nn=0.f;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[32u],pp[32u]);
    \\            const uint2 t=uint2(pl[64u],pp[64u]);
    \\            const uint2 zw=uint2(pl[96u],pp[96u]);
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g4(u,x0l,x0h,l,h);
    \\            m5_mac_g4(v,x0l,x0h,mn,nn);
    \\            const float2 x1l=xp[8],x1h=xp[12];
    \\            m5_mac_g4(t,x1l,x1h,l,h);
    \\            m5_mac_g4(zw,x1l,x1h,mn,nn);
    \\            pl+=step*64u; pp+=step*64u; xp+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[32u],pp[32u]);
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g4(u,x0l,x0h,l,h);
    \\            m5_mac_g4(v,x0l,x0h,mn,nn);
    \\        }
    \\        a=float2(l,h); b=float2(mn,nn);
    \\    }
    \\    m5_reduce_store(part,a,b,y_out,S,sg,lane);
    \\    return;
    \\}
    \\if(W==16u) {
    \\    const device ushort* ph0=(const device ushort*)base+(lane^1u);
    \\    uint row=first;
    \\    for(;row+1u<stop;row+=2u) {
    \\        const device ushort* ph=ph0;
    \\        const device float2* xp0=(const device float2*)(x+size_t(row)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        const device float2* xp1=(const device float2*)(x+size_t(row+1u)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        float2 lo0a=0.f,hi0a=0.f,lo1a=0.f,hi1a=0.f;
    \\        float2 lo0b=0.f,hi0b=0.f,lo1b=0.f,hi1b=0.f;
    \\        int rem_t=rem_t0;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint u=ph[0],v=ph[32u],t=ph[64u],zw=ph[96u];
    \\            const float2 a0l=xp0[0],a0h=xp0[4],b0l=xp1[0],b0h=xp1[4];
    \\            m5_pi_mac8_32_2(u,a0l,a0h,b0l,b0h,lo0a,hi0a,lo0b,hi0b);
    \\            m5_pi_mac8_32_2(v,a0l,a0h,b0l,b0h,lo1a,hi1a,lo1b,hi1b);
    \\            const float2 a1l=xp0[8],a1h=xp0[12],b1l=xp1[8],b1h=xp1[12];
    \\            m5_pi_mac8_32_2(t,a1l,a1h,b1l,b1h,lo0a,hi0a,lo0b,hi0b);
    \\            m5_pi_mac8_32_2(zw,a1l,a1h,b1l,b1h,lo1a,hi1a,lo1b,hi1b);
    \\            ph+=step*64u; xp0+=step*8u; xp1+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint u=ph[0],v=ph[32u];
    \\            const float2 a0l=xp0[0],a0h=xp0[4],b0l=xp1[0],b0h=xp1[4];
    \\            m5_pi_mac8_32_2(u,a0l,a0h,b0l,b0h,lo0a,hi0a,lo0b,hi0b);
    \\            m5_pi_mac8_32_2(v,a0l,a0h,b0l,b0h,lo1a,hi1a,lo1b,hi1b);
    \\        }
    \\        const uint dst0=DOWN?order[row]:row;
    \\        m5_reduce_store(part,float2(lo0a.x+lo0a.y,hi0a.x+hi0a.y),float2(lo1a.x+lo1a.y,hi1a.x+hi1a.y),y+size_t(dst0)*outPitch+col,S,sg,lane);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const uint dst1=DOWN?order[row+1u]:(row+1u);
    \\        m5_reduce_store(part,float2(lo0b.x+lo0b.y,hi0b.x+hi0b.y),float2(lo1b.x+lo1b.y,hi1b.x+hi1b.y),y+size_t(dst1)*outPitch+col,S,sg,lane);
    \\        if(row+2u<stop) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if(row<stop) {
    \\        const device ushort* ph=ph0;
    \\        const device float2* xp=(const device float2*)(x+size_t(row)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        float2 lo0p=0.f,hi0p=0.f,lo1p=0.f,hi1p=0.f;
    \\        int rem_t=rem_t0;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint u=ph[0],v=ph[32u],t=ph[64u],zw=ph[96u];
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_pi_mac8_32(u,x0l,x0h,lo0p,hi0p);
    \\            m5_pi_mac8_32(v,x0l,x0h,lo1p,hi1p);
    \\            const float2 x1l=xp[8],x1h=xp[12];
    \\            m5_pi_mac8_32(t,x1l,x1h,lo0p,hi0p);
    \\            m5_pi_mac8_32(zw,x1l,x1h,lo1p,hi1p);
    \\            ph+=step*64u; xp+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint u=ph[0],v=ph[32u];
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_pi_mac8_32(u,x0l,x0h,lo0p,hi0p);
    \\            m5_pi_mac8_32(v,x0l,x0h,lo1p,hi1p);
    \\        }
    \\        const uint dst=DOWN?order[row]:row;
    \\        m5_reduce_store(part,float2(lo0p.x+lo0p.y,hi0p.x+hi0p.y),float2(lo1p.x+lo1p.y,hi1p.x+hi1p.y),y+size_t(dst)*outPitch+col,S,sg,lane);
    \\    }
    \\} else if(W<=22u) {
    \\    constant uint4* mp=&m5_p1_meta[W-12u];
    \\    const uint m44=(W==22u)?0x8000u:0u;
    \\    const uint end=W*lane+W;
    \\    const uint last=(end-1u)>>5u;
    \\    const bool is0=(last==0u);
    \\    const uint s=(0u-end)&31u;
    \\    const device uint* p0=base+(is0?0u:(last-1u));
    \\    uint row=first;
    \\    for(;row+1u<stop;row+=2u) {
    \\        const device uint* p=p0;
    \\        const device float2* xp0=(const device float2*)(x+size_t(row)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        const device float2* xp1=(const device float2*)(x+size_t(row+1u)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        float la=0.f,ha=0.f,mna=0.f,nna=0.f;
    \\        float lb=0.f,hb=0.f,mnb=0.f,nnb=0.f;
    \\        int rem_t=rem_t0;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(*(const device packed_uint2*)(p));
    \\            const uint2 v=uint2(*(const device packed_uint2*)(p+W));
    \\            const float2 a0l=xp0[0],a0h=xp0[4],b0l=xp1[0],b0h=xp1[4];
    \\            m5_mac_g2_2(u,is0,s,mp,m44,a0l,a0h,b0l,b0h,la,ha,lb,hb);
    \\            m5_mac_g2_2(v,is0,s,mp,m44,a0l,a0h,b0l,b0h,mna,nna,mnb,nnb);
    \\            const uint2 t=uint2(*(const device packed_uint2*)(p+2u*W));
    \\            const uint2 zw=uint2(*(const device packed_uint2*)(p+3u*W));
    \\            const float2 a1l=xp0[8],a1h=xp0[12],b1l=xp1[8],b1h=xp1[12];
    \\            m5_mac_g2_2(t,is0,s,mp,m44,a1l,a1h,b1l,b1h,la,ha,lb,hb);
    \\            m5_mac_g2_2(zw,is0,s,mp,m44,a1l,a1h,b1l,b1h,mna,nna,mnb,nnb);
    \\            p+=step*(2u*W); xp0+=step*8u; xp1+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(*(const device packed_uint2*)(p));
    \\            const uint2 v=uint2(*(const device packed_uint2*)(p+W));
    \\            const float2 a0l=xp0[0],a0h=xp0[4],b0l=xp1[0],b0h=xp1[4];
    \\            m5_mac_g2_2(u,is0,s,mp,m44,a0l,a0h,b0l,b0h,la,ha,lb,hb);
    \\            m5_mac_g2_2(v,is0,s,mp,m44,a0l,a0h,b0l,b0h,mna,nna,mnb,nnb);
    \\        }
    \\        const uint dst0=DOWN?order[row]:row;
    \\        m5_reduce_store(part,float2(la,ha),float2(mna,nna),y+size_t(dst0)*outPitch+col,S,sg,lane);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const uint dst1=DOWN?order[row+1u]:(row+1u);
    \\        m5_reduce_store(part,float2(lb,hb),float2(mnb,nnb),y+size_t(dst1)*outPitch+col,S,sg,lane);
    \\        if(row+2u<stop) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if(row<stop) {
    \\        const device uint* p=p0;
    \\        const device float2* xp=(const device float2*)(x+size_t(row)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        float l=0.f,h=0.f,mn=0.f,nn=0.f;
    \\        int rem_t=rem_t0;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(*(const device packed_uint2*)(p));
    \\            const uint2 v=uint2(*(const device packed_uint2*)(p+W));
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g2(u,is0,s,mp,m44,x0l,x0h,l,h);
    \\            m5_mac_g2(v,is0,s,mp,m44,x0l,x0h,mn,nn);
    \\            const uint2 t=uint2(*(const device packed_uint2*)(p+2u*W));
    \\            const uint2 zw=uint2(*(const device packed_uint2*)(p+3u*W));
    \\            const float2 x1l=xp[8],x1h=xp[12];
    \\            m5_mac_g2(t,is0,s,mp,m44,x1l,x1h,l,h);
    \\            m5_mac_g2(zw,is0,s,mp,m44,x1l,x1h,mn,nn);
    \\            p+=step*(2u*W); xp+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(*(const device packed_uint2*)(p));
    \\            const uint2 v=uint2(*(const device packed_uint2*)(p+W));
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g2(u,is0,s,mp,m44,x0l,x0h,l,h);
    \\            m5_mac_g2(v,is0,s,mp,m44,x0l,x0h,mn,nn);
    \\        }
    \\        const uint dst=DOWN?order[row]:row;
    \\        m5_reduce_store(part,float2(l,h),float2(mn,nn),y+size_t(dst)*outPitch+col,S,sg,lane);
    \\    }
    \\} else if(W<32u) {
    \\    constant uint4* mp=&m5_p1_meta[W-12u];
    \\    const uint end=W*lane+W;
    \\    const uint last=(end-1u)>>5u;
    \\    const uint prev=(last==0u)?(W-1u):(last-1u);
    \\    const uint s=(0u-end)&31u;
    \\    const device uint* pl0=base+last;
    \\    const device uint* pp0=base+prev;
    \\    uint row=first;
    \\    for(;row+1u<stop;row+=2u) {
    \\        const device uint* pl=pl0;
    \\        const device uint* pp=pp0;
    \\        const device float2* xp0=(const device float2*)(x+size_t(row)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        const device float2* xp1=(const device float2*)(x+size_t(row+1u)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        float la=0.f,ha=0.f,mna=0.f,nna=0.f;
    \\        float lb=0.f,hb=0.f,mnb=0.f,nnb=0.f;
    \\        int rem_t=rem_t0;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[W],pp[W]);
    \\            const float2 a0l=xp0[0],a0h=xp0[4],b0l=xp1[0],b0h=xp1[4];
    \\            m5_mac_g3_2(u,s,mp,a0l,a0h,b0l,b0h,la,ha,lb,hb);
    \\            m5_mac_g3_2(v,s,mp,a0l,a0h,b0l,b0h,mna,nna,mnb,nnb);
    \\            const uint2 t=uint2(pl[2u*W],pp[2u*W]);
    \\            const uint2 zw=uint2(pl[3u*W],pp[3u*W]);
    \\            const float2 a1l=xp0[8],a1h=xp0[12],b1l=xp1[8],b1h=xp1[12];
    \\            m5_mac_g3_2(t,s,mp,a1l,a1h,b1l,b1h,la,ha,lb,hb);
    \\            m5_mac_g3_2(zw,s,mp,a1l,a1h,b1l,b1h,mna,nna,mnb,nnb);
    \\            pl+=step*(2u*W); pp+=step*(2u*W); xp0+=step*8u; xp1+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[W],pp[W]);
    \\            const float2 a0l=xp0[0],a0h=xp0[4],b0l=xp1[0],b0h=xp1[4];
    \\            m5_mac_g3_2(u,s,mp,a0l,a0h,b0l,b0h,la,ha,lb,hb);
    \\            m5_mac_g3_2(v,s,mp,a0l,a0h,b0l,b0h,mna,nna,mnb,nnb);
    \\        }
    \\        const uint dst0=DOWN?order[row]:row;
    \\        m5_reduce_store(part,float2(la,ha),float2(mna,nna),y+size_t(dst0)*outPitch+col,S,sg,lane);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const uint dst1=DOWN?order[row+1u]:(row+1u);
    \\        m5_reduce_store(part,float2(lb,hb),float2(mnb,nnb),y+size_t(dst1)*outPitch+col,S,sg,lane);
    \\        if(row+2u<stop) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if(row<stop) {
    \\        const device uint* pl=pl0;
    \\        const device uint* pp=pp0;
    \\        const device float2* xp=(const device float2*)(x+size_t(row)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        float l=0.f,h=0.f,mn=0.f,nn=0.f;
    \\        int rem_t=rem_t0;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[W],pp[W]);
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g3(u,s,mp,x0l,x0h,l,h);
    \\            m5_mac_g3(v,s,mp,x0l,x0h,mn,nn);
    \\            const uint2 t=uint2(pl[2u*W],pp[2u*W]);
    \\            const uint2 zw=uint2(pl[3u*W],pp[3u*W]);
    \\            const float2 x1l=xp[8],x1h=xp[12];
    \\            m5_mac_g3(t,s,mp,x1l,x1h,l,h);
    \\            m5_mac_g3(zw,s,mp,x1l,x1h,mn,nn);
    \\            pl+=step*(2u*W); pp+=step*(2u*W); xp+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[W],pp[W]);
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g3(u,s,mp,x0l,x0h,l,h);
    \\            m5_mac_g3(v,s,mp,x0l,x0h,mn,nn);
    \\        }
    \\        const uint dst=DOWN?order[row]:row;
    \\        m5_reduce_store(part,float2(l,h),float2(mn,nn),y+size_t(dst)*outPitch+col,S,sg,lane);
    \\    }
    \\} else {
    \\    const device uint* pl0=base+lane;
    \\    const device uint* pp0=base+((lane+31u)&31u);
    \\    uint row=first;
    \\    for(;row+1u<stop;row+=2u) {
    \\        const device uint* pl=pl0;
    \\        const device uint* pp=pp0;
    \\        const device float2* xp0=(const device float2*)(x+size_t(row)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        const device float2* xp1=(const device float2*)(x+size_t(row+1u)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        float la=0.f,ha=0.f,mna=0.f,nna=0.f;
    \\        float lb=0.f,hb=0.f,mnb=0.f,nnb=0.f;
    \\        int rem_t=rem_t0;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[32u],pp[32u]);
    \\            const uint2 t=uint2(pl[64u],pp[64u]);
    \\            const uint2 zw=uint2(pl[96u],pp[96u]);
    \\            const float2 a0l=xp0[0],a0h=xp0[4],b0l=xp1[0],b0h=xp1[4];
    \\            m5_mac_g4_2(u,a0l,a0h,b0l,b0h,la,ha,lb,hb);
    \\            m5_mac_g4_2(v,a0l,a0h,b0l,b0h,mna,nna,mnb,nnb);
    \\            const float2 a1l=xp0[8],a1h=xp0[12],b1l=xp1[8],b1h=xp1[12];
    \\            m5_mac_g4_2(t,a1l,a1h,b1l,b1h,la,ha,lb,hb);
    \\            m5_mac_g4_2(zw,a1l,a1h,b1l,b1h,mna,nna,mnb,nnb);
    \\            pl+=step*64u; pp+=step*64u; xp0+=step*8u; xp1+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[32u],pp[32u]);
    \\            const float2 a0l=xp0[0],a0h=xp0[4],b0l=xp1[0],b0h=xp1[4];
    \\            m5_mac_g4_2(u,a0l,a0h,b0l,b0h,la,ha,lb,hb);
    \\            m5_mac_g4_2(v,a0l,a0h,b0l,b0h,mna,nna,mnb,nnb);
    \\        }
    \\        const uint dst0=DOWN?order[row]:row;
    \\        m5_reduce_store(part,float2(la,ha),float2(mna,nna),y+size_t(dst0)*outPitch+col,S,sg,lane);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        const uint dst1=DOWN?order[row+1u]:(row+1u);
    \\        m5_reduce_store(part,float2(lb,hb),float2(mnb,nnb),y+size_t(dst1)*outPitch+col,S,sg,lane);
    \\        if(row+2u<stop) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if(row<stop) {
    \\        const device uint* pl=pl0;
    \\        const device uint* pp=pp0;
    \\        const device float2* xp=(const device float2*)(x+size_t(row)*pitch)+(lane&3u)+size_t(tk0)*8u;
    \\        float l=0.f,h=0.f,mn=0.f,nn=0.f;
    \\        int rem_t=rem_t0;
    \\        #pragma clang loop unroll(disable)
    \\        for(;rem_t>1;rem_t-=int(step)) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[32u],pp[32u]);
    \\            const uint2 t=uint2(pl[64u],pp[64u]);
    \\            const uint2 zw=uint2(pl[96u],pp[96u]);
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g4(u,x0l,x0h,l,h);
    \\            m5_mac_g4(v,x0l,x0h,mn,nn);
    \\            const float2 x1l=xp[8],x1h=xp[12];
    \\            m5_mac_g4(t,x1l,x1h,l,h);
    \\            m5_mac_g4(zw,x1l,x1h,mn,nn);
    \\            pl+=step*64u; pp+=step*64u; xp+=step*8u;
    \\        }
    \\        if(rem_t>0) {
    \\            const uint2 u=uint2(pl[0],pp[0]);
    \\            const uint2 v=uint2(pl[32u],pp[32u]);
    \\            const float2 x0l=xp[0],x0h=xp[4];
    \\            m5_mac_g4(u,x0l,x0h,l,h);
    \\            m5_mac_g4(v,x0l,x0h,mn,nn);
    \\        }
    \\        const uint dst=DOWN?order[row]:row;
    \\        m5_reduce_store(part,float2(l,h),float2(mn,nn),y+size_t(dst)*outPitch+col,S,sg,lane);
    \\    }
    \\}
    \\
;

// Four SIMD groups each own one 32-col super-tile over a 32-row window (BM=32, BN=128, BK=64).
// Shared activation buffer is padded to stride 72 halves (4,608 B, 16-byte aligned).
// Rates N<=42 use 32-bit read2; N=44/48 use 2-load 64-bit read2_wide; wider rates add prev2 only when needed.
const matrix_header = window_header ++
    \\template<uint N> inline void project(const device half* x,const device uint* tiles,const device uint* order,device float* y,
    \\    threadgroup uint4* x_tg4,uint first,uint stop,uint pitch,uint outPitch,uint K,uint words,uint col,uint lane,uint sg,bool down) {
    \\    uint W=N?N/2:words;
    \\    constant uint* book=m5_books[W-12];
    \\    threadgroup half* x_tg=(threadgroup half*)x_tg4;
    \\    uint fm=((lane>>2)&4)+((lane>>1)&3),fn=((lane>>2)&2)*2+(lane&1)*2;
    \\    uint j1=4*(fm*4+fn/2)+3;
    \\    M5PairWindow<N> pwin(N?N:(2*W),j1);
    \\    uint tid=sg*32+lane,sr=tid>>3,sc=(tid&7u)<<3;
    \\    bool has_m1=first+8<stop;
    \\    bool has_m2=first+16<stop;
    \\    bool has_m3=first+24<stop;
    \\    bool load_lo=sr<8 || has_m1;
    \\    bool load_hi=(sr<8 && has_m2) || (sr>=8 && has_m3);
    \\    size_t row_stride=size_t(pitch)*(down?2:1);
    \\    const device half* x_row_lo=x+size_t(min(first+sr,stop-1))*row_stride+sc;
    \\    const device half* x_row_hi=x+size_t(min(first+sr+16,stop-1))*row_stride+sc;
    \\    simdgroup_matrix<float,8,8> acc[4][4];
    \\    #pragma clang loop unroll(full)
    \\    for(uint m=0;m<4;m++) {
    \\        #pragma clang loop unroll(full)
    \\        for(uint n=0;n<4;n++) {
    \\            acc[m][n]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    \\        }
    \\    }
    \\    for(uint k=0;k<K;k+=64) {
    \\        if(k>0) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        uint k_off=down?(k+(k&~127u)):k;
    \\        if(load_lo) {
    \\            x_tg4[sr*9+(tid&7u)]=*(const device uint4*)(x_row_lo+k_off);
    \\        }
    \\        if(load_hi) {
    \\            x_tg4[(sr+16)*9+(tid&7u)]=*(const device uint4*)(x_row_hi+k_off);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma clang loop unroll(full)
    \\        for(uint sub=0;sub<4;sub++) {
    \\            half4 w0,w1,w2,w3;
    \\            if(N!=0 && N<=42) {
    \\                pwin.read2(tiles,book,w0,w1);
    \\                pwin.read2(tiles+W,book,w2,w3);
    \\            } else if(N==44 || N==48) {
    \\                pwin.template read2_wide<true>(tiles,book,w0,w1);
    \\                pwin.template read2_wide<true>(tiles+W,book,w2,w3);
    \\            } else {
    \\                pwin.template read2_wide<false>(tiles,book,w0,w1);
    \\                pwin.template read2_wide<false>(tiles+W,book,w2,w3);
    \\            }
    \\            tiles+=2*W;
    \\            #pragma clang loop unroll(full)
    \\            for(uint d=0;d<2;d++) {
    \\                simdgroup_matrix<half,8,8> a0,a1,a2,a3,v;
    \\                half2 p0=d?w0.zw:w0.xy; a0.thread_elements()[0]=p0.x; a0.thread_elements()[1]=p0.y;
    \\                half2 p1=d?w1.zw:w1.xy; a1.thread_elements()[0]=p1.x; a1.thread_elements()[1]=p1.y;
    \\                half2 p2=d?w2.zw:w2.xy; a2.thread_elements()[0]=p2.x; a2.thread_elements()[1]=p2.y;
    \\                half2 p3=d?w3.zw:w3.xy; a3.thread_elements()[0]=p3.x; a3.thread_elements()[1]=p3.y;
    \\                threadgroup half* x_sub=x_tg+sub*16+8*d;
    \\                simdgroup_load(v,x_sub,72,ulong2(0),true);
    \\                simdgroup_multiply_accumulate(acc[0][0],a0,v,acc[0][0]);
    \\                simdgroup_multiply_accumulate(acc[0][1],a1,v,acc[0][1]);
    \\                simdgroup_multiply_accumulate(acc[0][2],a2,v,acc[0][2]);
    \\                simdgroup_multiply_accumulate(acc[0][3],a3,v,acc[0][3]);
    \\                if(has_m1) {
    \\                    simdgroup_load(v,x_sub+8*72,72,ulong2(0),true);
    \\                    simdgroup_multiply_accumulate(acc[1][0],a0,v,acc[1][0]);
    \\                    simdgroup_multiply_accumulate(acc[1][1],a1,v,acc[1][1]);
    \\                    simdgroup_multiply_accumulate(acc[1][2],a2,v,acc[1][2]);
    \\                    simdgroup_multiply_accumulate(acc[1][3],a3,v,acc[1][3]);
    \\                }
    \\                if(has_m2) {
    \\                    simdgroup_load(v,x_sub+16*72,72,ulong2(0),true);
    \\                    simdgroup_multiply_accumulate(acc[2][0],a0,v,acc[2][0]);
    \\                    simdgroup_multiply_accumulate(acc[2][1],a1,v,acc[2][1]);
    \\                    simdgroup_multiply_accumulate(acc[2][2],a2,v,acc[2][2]);
    \\                    simdgroup_multiply_accumulate(acc[2][3],a3,v,acc[2][3]);
    \\                }
    \\                if(has_m3) {
    \\                    simdgroup_load(v,x_sub+24*72,72,ulong2(0),true);
    \\                    simdgroup_multiply_accumulate(acc[3][0],a0,v,acc[3][0]);
    \\                    simdgroup_multiply_accumulate(acc[3][1],a1,v,acc[3][1]);
    \\                    simdgroup_multiply_accumulate(acc[3][2],a2,v,acc[3][2]);
    \\                    simdgroup_multiply_accumulate(acc[3][3],a3,v,acc[3][3]);
    \\                }
    \\            }
    \\        }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<2;i++) {
    \\        uint r=first+fn+i;
    \\        if(r<stop) {
    \\            device float* dst=y+size_t(down?order[r]:r)*outPitch+col+fm;
    \\            dst[0]=acc[0][0].thread_elements()[i];
    \\            dst[8]=acc[0][1].thread_elements()[i];
    \\            dst[16]=acc[0][2].thread_elements()[i];
    \\            dst[24]=acc[0][3].thread_elements()[i];
    \\        }
    \\    }
    \\    if(has_m1) {
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<2;i++) {
    \\            uint r=first+8+fn+i;
    \\            if(r<stop) {
    \\                device float* dst=y+size_t(down?order[r]:r)*outPitch+col+fm;
    \\                dst[0]=acc[1][0].thread_elements()[i];
    \\                dst[8]=acc[1][1].thread_elements()[i];
    \\                dst[16]=acc[1][2].thread_elements()[i];
    \\                dst[24]=acc[1][3].thread_elements()[i];
    \\            }
    \\        }
    \\    }
    \\    if(has_m2) {
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<2;i++) {
    \\            uint r=first+16+fn+i;
    \\            if(r<stop) {
    \\                device float* dst=y+size_t(down?order[r]:r)*outPitch+col+fm;
    \\                dst[0]=acc[2][0].thread_elements()[i];
    \\                dst[8]=acc[2][1].thread_elements()[i];
    \\                dst[16]=acc[2][2].thread_elements()[i];
    \\                dst[24]=acc[2][3].thread_elements()[i];
    \\            }
    \\        }
    \\    }
    \\    if(has_m3) {
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<2;i++) {
    \\            uint r=first+24+fn+i;
    \\            if(r<stop) {
    \\                device float* dst=y+size_t(down?order[r]:r)*outPitch+col+fm;
    \\                dst[0]=acc[3][0].thread_elements()[i];
    \\                dst[8]=acc[3][1].thread_elements()[i];
    \\                dst[16]=acc[3][2].thread_elements()[i];
    \\                dst[24]=acc[3][3].thread_elements()[i];
    \\            }
    \\        }
    \\    }
    \\}
    \\
;

const sorted_gemm = "constexpr uint DIV=1; constexpr bool sorted=true;\n" ++ gemm;
const smat = sorted_gemm ++
    \\threadgroup uint4 x_tg4[32*9];
    \\
++ byRate("((const device half*)x,tiles,order,y,x_tg4,first,stop,pitch,outPitch,K,W,col,lane,simdgroup_index_in_threadgroup,DOWN)");

// Zero-shuffle 21-rate PAIR1 INT8 NAX engine (0 user outlined calls, 0 B alloca, EstRegs < 64 LOW):
//   - Prefill (`rows > single_int8_rows`, WIN=128): 8-SG BM=128 BN=32 cooperative 8 KiB uint4 TG
//     weight cache (`bT_tg[2][4][2][32]`, 1 barrier/K=128, `col_tile` fast / `win` slow, EstRegs ~51 LOW).
//   - Small-batch (`rows <= single_int8_rows`, WIN=16): K-parallel register-direct BM=16 BN=32
//     (`KPAR=4` up / `KPAR=8` down, <= 8 KiB TG reduction, single-pass `parts=1`, EstRegs ~61 LOW).
// Simdgroup-uniform codebook + branchless 32-bit funnel shifts + per-sub op_mul keep live GPRs
// below Apple10's 64-GPR occupancy cliff. Folded-4096 bias (`0.375h = 1536.h / 4096.h`) avoids
// per-tile `*4096.h` with 0-ULP weight-quantization parity.
const nax_header = codebooks() ++
    \\struct M5NaxBook { uint mult,rot,m0,m1; half2 inv2; };
    \\inline __attribute__((always_inline)) static M5NaxBook m5_nax_load_book(uint W) {
    \\    constant uint* book=m5_books[W-12u];
    \\    return { book[0],book[1],book[2],book[3],half2(as_type<half>(ushort(book[4]))) };
    \\}
    \\inline __attribute__((always_inline)) static uint2 m5_nax_pack_meta(uint W,uint lane) {
    \\    const uint N=2u*W;
    \\    const uint b=(lane>>3u)&1u;
    \\    const uint group=((lane&16u)>>1u)+(lane&7u);
    \\    const uint j=group*8u+b;
    \\    const uint end=((j+7u)*N)>>3u;
    \\    const uint e2=((j+5u)*N)>>3u;
    \\    const uint off_last=(end-1u)>>5u;
    \\    const uint off_prev=off_last?(off_last-1u):(W-1u);
    \\    const uint off_prev2=off_prev?(off_prev-1u):(W-1u);
    \\    const uint s=(0u-end)&31u;
    \\    const uint s2=(s+W)&31u;
    \\    const uint small=((s+W)<32u)?1u:0u;
    \\    const uint d=end-e2;
    \\    return uint2(
    \\        off_last|(off_prev<<5u)|(off_prev2<<10u),
    \\        s|(s2<<5u)|(d<<10u)|(small<<15u));
    \\}
    \\inline __attribute__((always_inline)) static half2 m5_nax_dec(uint cw16,M5NaxBook bk) {
    \\    const uint p=(cw16&0xFFFFu)*bk.mult;
    \\    const half4 h=as_type<half4>(uint2(p&bk.m0,rotate(p,bk.rot)&bk.m1));
    \\    return h.xz+h.yw;
    \\}
    \\inline __attribute__((always_inline)) static uint2 m5_nax_read_i8(const device uint* w,uint2 meta,M5NaxBook bk) {
    \\    const uint o=meta.x,sh=meta.y;
    \\    const uint wl=w[o&31u];
    \\    const uint wp=w[(o>>5u)&31u];
    \\    const uint w2=w[(o>>10u)&31u];
    \\    const uint s=sh&31u;
    \\    const uint lo=(wl>>s)|((wp<<(31u-s))<<1u);
    \\    const bool small=(sh&0x8000u)!=0u;
    \\    const uint h0=small?wl:wp;
    \\    const uint h1=small?wp:w2;
    \\    const uint s2=(sh>>5u)&31u;
    \\    const uint hi=(h0>>s2)|((h1<<(31u-s2))<<1u);
    \\    const uint d=(sh>>10u)&31u;
    \\    const half2 bias=half2(0.375h);
    \\    const uchar4 c0=as_type<uchar4>(fma(m5_nax_dec(hi>>d,bk),bk.inv2,bias));
    \\    const uchar4 c2=as_type<uchar4>(fma(m5_nax_dec(lo>>d,bk),bk.inv2,bias));
    \\    const uint rx=as_type<uint>(uchar4(c0.x,c0.z,c2.x,c2.z));
    \\    const uchar4 c1=as_type<uchar4>(fma(m5_nax_dec(hi,bk),bk.inv2,bias));
    \\    const uchar4 c3=as_type<uchar4>(fma(m5_nax_dec(lo,bk),bk.inv2,bias));
    \\    const uint ry=as_type<uint>(uchar4(c1.x,c1.z,c3.x,c3.z));
    \\    return uint2(rx,ry);
    \\}
    \\
;

const nax_tg_source =
    \\using namespace mpp::tensor_ops;
    \\threadgroup uint4 bT_tg[2][4][2][32];
    \\const uint sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
    \\const uint col_tile=threadgroup_position_in_grid.x,win=threadgroup_position_in_grid.y;
    \\const uint count=windows[size_t(win)*3u+2u];
    \\if(!count) return;
    \\const uint first=windows[size_t(win)*3u+1u];
    \\const uint H=desc[size_t(first)*4u];
    \\if(H==0u) return;
    \\const uint x_pitch=uint(x_shape[1]),outPitch=threadgroups_per_grid.x*32u;
    \\const uint K=DOWN?H:x_pitch,Ndim=DOWN?outPitch:H;
    \\if(col_tile*32u>=Ndim) return;
    \\const uint packed=desc[size_t(first)*4u+(DOWN?3u:2u)],W=(packed&31u)+1u;
    \\const uint KB=K>>7u,xs_stride=x_pitch>>7u;
    \\const device uint* tiles=(const device uint*)trellis+size_t(packed&~31u)+size_t(col_tile)*(K>>4u)*(2u*W);
    \\const M5NaxBook bk=m5_nax_load_book(W);
    \\const uint2 meta=m5_nax_pack_meta(W,lane);
    \\const uint fm0=((lane>>2u)&4u)+((lane>>1u)&3u);
    \\const uint k_lane=(((lane>>2u)&2u)+(lane&1u))*4u;
    \\const uint stop0=first+count;
    \\const bool act0=(sg*16u)<count;
    \\const uint r0=min(first+sg*16u+fm0,stop0-1u);
    \\const uint r1=min(first+sg*16u+fm0+8u,stop0-1u);
    \\const device int8_t* xr0=x+size_t(r0)*x_pitch+k_lane;
    \\const device int8_t* xr1=x+size_t(r1)*x_pitch+k_lane;
    \\const device float* xsr0=xs+size_t(r0)*xs_stride;
    \\const device float* xsr1=xs+size_t(r1)*xs_stride;
    \\const uint tg_sub=sg>>1u,tg_hl=sg&1u;
    \\const size_t sg_w_off=size_t(2u*sg)*W;
    \\constexpr auto mul=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
    \\constexpr auto mac=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<mul,execution_simdgroup> op_mul;
    \\matmul2d<mac,execution_simdgroup> op_acc;
    \\float4 a0=0.f,a1=0.f,a2=0.f,a3=0.f;
    \\#pragma clang loop unroll(disable)
    \\for(uint kb=0u;kb<KB;++kb) {
    \\    const uint buf=kb&1u;
    \\    const device uint* blk=tiles+size_t(kb)*16u*W+sg_w_off;
    \\    const uint2 v0=m5_nax_read_i8(blk,meta,bk);
    \\    const uint2 v1=m5_nax_read_i8(blk+W,meta,bk);
    \\    bT_tg[buf][tg_sub][tg_hl][lane]=uint4(v0,v1);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(act0) {
    \\        const size_t kb_off=size_t(kb)<<7u;
    \\        const device int8_t* x0=xr0+kb_off;
    \\        const device int8_t* x1=xr1+kb_off;
    \\        auto a=op_mul.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    \\        auto b=op_mul.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
    \\        auto c=op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,int32_t>();
    \\        thread uint* ap=(thread uint*)&a;
    \\        thread uint* bp=(thread uint*)&b;
    \\        #pragma clang loop unroll(full)
    \\        for(uint sub=0u;sub<4u;++sub) {
    \\            const uint off=sub<<5u;
    \\            ap[0]=*(const device uint*)(x0+off);
    \\            ap[1]=*(const device uint*)(x1+off);
    \\            ap[2]=*(const device uint*)(x0+off+16u);
    \\            ap[3]=*(const device uint*)(x1+off+16u);
    \\            const uint4 lo=bT_tg[buf][sub][0][lane];
    \\            const uint4 hi=bT_tg[buf][sub][1][lane];
    \\            bp[0]=lo.x; bp[1]=lo.y; bp[2]=lo.z; bp[3]=lo.w;
    \\            bp[4]=hi.x; bp[5]=hi.y; bp[6]=hi.z; bp[7]=hi.w;
    \\            if(sub==0u) op_mul.run(a,b,c); else op_acc.run(a,b,c);
    \\        }
    \\        const float s0=xsr0[kb];
    \\        const float k0=s0<0.f?-s0:s0,p0=s0<0.f?0x1p-64f:1.f;
    \\        a0=fma(float4(c[0],c[1],c[2],c[3])*k0,float4(p0),a0);
    \\        a2=fma(float4(c[8],c[9],c[10],c[11])*k0,float4(p0),a2);
    \\        const float s1=xsr1[kb];
    \\        const float k1=s1<0.f?-s1:s1,p1=s1<0.f?0x1p-64f:1.f;
    \\        a1=fma(float4(c[4],c[5],c[6],c[7])*k1,float4(p1),a1);
    \\        a3=fma(float4(c[12],c[13],c[14],c[15])*k1,float4(p1),a3);
    \\    }
    \\}
    \\if(act0) {
    \\    const uint e_first=windows[size_t(win)*3u+1u];
    \\    const uint e_stop=e_first+windows[size_t(win)*3u+2u];
    \\    const uint e_col=col_tile*32u+(((lane>>2u)&2u)+(lane&1u))*4u;
    \\    const uint e_fm=((lane>>2u)&4u)+((lane>>1u)&3u);
    \\    const float sw=1.f/float(as_type<half>(ushort(m5_books[W-12u][4])));
    \\    const uint rr0=e_first+sg*16u+e_fm;
    \\    if(rr0<e_stop) {
    \\        device float* dst0=y+size_t(DOWN?order[rr0]:rr0)*outPitch+e_col;
    \\        *(device float4*)(dst0)=a0*sw;
    \\        *(device float4*)(dst0+16u)=a2*sw;
    \\    }
    \\    const uint rr1=rr0+8u;
    \\    if(rr1<e_stop) {
    \\        device float* dst1=y+size_t(DOWN?order[rr1]:rr1)*outPitch+e_col;
    \\        *(device float4*)(dst1)=a1*sw;
    \\        *(device float4*)(dst1+16u)=a3*sw;
    \\    }
    \\}
    \\
;

fn naxKpar(comptime kpar: u32) []const u8 {
    return std.fmt.comptimePrint("constexpr uint KPAR={d}u,HALF={d}u;\n", .{ kpar, kpar / 2 }) ++
        \\using namespace mpp::tensor_ops;
        \\threadgroup float4 red[HALF][4][32];
        \\const uint sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
        \\const uint col_tile=threadgroup_position_in_grid.x,win=threadgroup_position_in_grid.y;
        \\const uint count=windows[3u*win+2u];
        \\if(!count) return;
        \\const uint first=windows[3u*win+1u];
        \\const uint H=desc[4u*first];
        \\if(H==0u) return;
        \\const uint x_pitch=uint(x_shape[1]),outPitch=threadgroups_per_grid.x*32u;
        \\const uint K=DOWN?H:x_pitch,Ndim=DOWN?outPitch:H;
        \\if(col_tile*32u>=Ndim) return;
        \\const uint packed=desc[4u*first+(DOWN?3u:2u)],W=(packed&31u)+1u;
        \\const uint KB=K>>7u,xs_stride=x_pitch>>7u;
        \\const device uint* tiles=(const device uint*)trellis+size_t(packed&~31u)+size_t(col_tile)*(K>>4u)*(2u*W);
        \\const M5NaxBook bk=m5_nax_load_book(W);
        \\const uint2 meta=m5_nax_pack_meta(W,lane);
        \\const uint fm0=((lane>>2u)&4u)+((lane>>1u)&3u);
        \\const uint k_lane=(((lane>>2u)&2u)+(lane&1u))*4u;
        \\const uint stop0=first+count;
        \\const uint r0=min(first+fm0,stop0-1u);
        \\const uint r1=min(first+fm0+8u,stop0-1u);
        \\constexpr auto mul=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
        \\matmul2d<mul,execution_simdgroup> op_mul;
        \\float4 a0=0.f,a1=0.f,a2=0.f,a3=0.f;
        \\#pragma clang loop unroll(disable)
        \\for(uint kb=sg;kb<KB;kb+=KPAR) {
        \\    const device uint* wt=tiles+size_t(kb)*16u*W;
        \\    const uint kb_off=kb<<7u;
        \\    const float s0=xs[size_t(r0)*xs_stride+kb];
        \\    const float k0=s0<0.f?-s0:s0,p0=s0<0.f?0x1p-64f:1.f;
        \\    const float s1=xs[size_t(r1)*xs_stride+kb];
        \\    const float k1=s1<0.f?-s1:s1,p1=s1<0.f?0x1p-64f:1.f;
        \\    #pragma clang loop unroll(disable)
        \\    for(uint sub=0u;sub<4u;++sub,wt+=4u*W) {
        \\        auto b=op_mul.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        thread uint* bp=(thread uint*)&b;
        \\        #pragma clang loop unroll(full)
        \\        for(uint t=0u;t<4u;++t) {
        \\            const uint2 v=m5_nax_read_i8(wt+t*W,meta,bk);
        \\            bp[2u*t]=v.x; bp[2u*t+1u]=v.y;
        \\        }
        \\        auto a=op_mul.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        thread uint* ap=(thread uint*)&a;
        \\        const uint kbase=kb_off+(sub<<5u)+k_lane;
        \\        const device int8_t* x0=x+size_t(r0)*x_pitch+kbase;
        \\        const device int8_t* x1=x+size_t(r1)*x_pitch+kbase;
        \\        ap[0]=*(const device uint*)(x0);
        \\        ap[1]=*(const device uint*)(x1);
        \\        ap[2]=*(const device uint*)(x0+16u);
        \\        ap[3]=*(const device uint*)(x1+16u);
        \\        auto c=op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,int32_t>();
        \\        op_mul.run(a,b,c);
        \\        a0.x=fma(float(c[0])*k0,p0,a0.x); a0.y=fma(float(c[1])*k0,p0,a0.y);
        \\        a0.z=fma(float(c[2])*k0,p0,a0.z); a0.w=fma(float(c[3])*k0,p0,a0.w);
        \\        a2.x=fma(float(c[8])*k0,p0,a2.x); a2.y=fma(float(c[9])*k0,p0,a2.y);
        \\        a2.z=fma(float(c[10])*k0,p0,a2.z); a2.w=fma(float(c[11])*k0,p0,a2.w);
        \\        a1.x=fma(float(c[4])*k1,p1,a1.x); a1.y=fma(float(c[5])*k1,p1,a1.y);
        \\        a1.z=fma(float(c[6])*k1,p1,a1.z); a1.w=fma(float(c[7])*k1,p1,a1.w);
        \\        a3.x=fma(float(c[12])*k1,p1,a3.x); a3.y=fma(float(c[13])*k1,p1,a3.y);
        \\        a3.z=fma(float(c[14])*k1,p1,a3.z); a3.w=fma(float(c[15])*k1,p1,a3.w);
        \\    }
        \\}
        \\if(sg>=HALF) {
        \\    const uint idx=sg-HALF;
        \\    red[idx][0][lane]=a0; red[idx][1][lane]=a1; red[idx][2][lane]=a2; red[idx][3][lane]=a3;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(sg<HALF) {
        \\    a0+=red[sg][0][lane]; a1+=red[sg][1][lane]; a2+=red[sg][2][lane]; a3+=red[sg][3][lane];
        \\    if(sg>0u) { red[sg][0][lane]=a0; red[sg][1][lane]=a1; red[sg][2][lane]=a2; red[sg][3][lane]=a3; }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(sg==0u) {
        \\    #pragma clang loop unroll(full)
        \\    for(uint s=1u;s<HALF;++s) {
        \\        a0+=red[s][0][lane]; a1+=red[s][1][lane]; a2+=red[s][2][lane]; a3+=red[s][3][lane];
        \\    }
        \\    const uint e_first=windows[3u*win+1u];
        \\    const uint e_stop=e_first+windows[3u*win+2u];
        \\    const uint e_col=col_tile*32u+(((lane>>2u)&2u)+(lane&1u))*4u;
        \\    const uint e_fm=((lane>>2u)&4u)+((lane>>1u)&3u);
        \\    const float sw=1.f/float(as_type<half>(ushort(m5_books[W-12u][4])));
        \\    const uint rr0=e_first+e_fm;
        \\    if(rr0<e_stop) {
        \\        device float* dst0=y+size_t(DOWN?order[rr0]:rr0)*outPitch+e_col;
        \\        *(device float4*)(dst0)=a0*sw;
        \\        *(device float4*)(dst0+16u)=a2*sw;
        \\    }
        \\    const uint rr1=rr0+8u;
        \\    if(rr1<e_stop) {
        \\        device float* dst1=y+size_t(DOWN?order[rr1]:rr1)*outPitch+e_col;
        \\        *(device float4*)(dst1)=a1*sw;
        \\        *(device float4*)(dst1+16u)=a3*sw;
        \\    }
        \\}
        \\
    ;
}

const buckets =
    \\threadgroup atomic_uint cursor[512];
    \\threadgroup uint2 totals[17];
    \\uint e=thread_index_in_threadgroup, lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    \\uint count=uint(ids_shape[0])*uint(ids_shape[1]);
    \\uint win_sz=uint(WIN);
    \\uint capacity=min(count,(count+win_sz-1)/win_sz+uint(EXPERTS)-1);
    \\atomic_store_explicit(cursor+e,0u,memory_order_relaxed);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=e;i<count;i+=512){
    \\    uint id=ids[i];
    \\    if(id<uint(EXPERTS)) atomic_fetch_add_explicit(cursor+id,1u,memory_order_relaxed);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\uint n=atomic_load_explicit(cursor+e,memory_order_relaxed);
    \\uint2 size=uint2(n,(n+win_sz-1)/win_sz);
    \\uint2 base=simd_prefix_exclusive_sum(size);
    \\if(lane==31) totals[sg]=base+size;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=0;i<sg;i++) base+=totals[i];
    \\atomic_store_explicit(cursor+e,base.x,memory_order_relaxed);
    \\for(uint j=0;j<size.y;j++){
    \\    uint i=3*(base.y+j);
    \\    windows[i]=e;
    \\    windows[i+1]=base.x+win_sz*j;
    \\    windows[i+2]=min(win_sz,n-win_sz*j);
    \\}
    \\if(e==511) totals[16]=base+size;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint w=totals[16].y+e;w<capacity;w+=512) windows[3*w+2]=0;
    \\for(uint i=totals[16].x+e;i<count;i+=512) slots[i]=count;
    \\for(uint i=e;i<count;i+=512){
    \\    uint id=ids[i];
    \\    if(id<uint(EXPERTS)){
    \\        uint pos=atomic_fetch_add_explicit(cursor+id,1u,memory_order_relaxed);
    \\        slots[pos]=i;
    \\    }
    \\}
;

// Compact int8 blocks need separate storage so stores cannot race another group reading up.
pub fn stageSpec(comptime hidden: bool, comptime path: Path) custom.KernelSpec {
    const store = switch (path) {
        .decode => "*(device float4*)(y+i)=v;",
        .matrix => if (hidden)
            "simdgroup_barrier(mem_flags::mem_device); *(device half4*)((device half*)(y+i/128*128)+4*lane)=half4(clamp(v,float4(-65504.0f),float4(65504.0f)));"
        else
            "*(device half4*)(y+i)=half4(clamp(v,float4(-65504.0f),float4(65504.0f)));",
        .int8 => quant ++
            \\if(lane==0) xs[i/128]=scale;
            \\*(device char4*)(y+i)=q;
        ,
    };
    const mid_inputs = [_]custom.InputSlot{ input("svh", .float16), input("suh", .float16), input("desc", .uint32) };
    const outs = [_]custom.OutputSlot{output("y", dtype(path))} ++ (if (path == .int8) [_]custom.OutputSlot{output("xs", .float32)} else .{});
    return .{
        .name = "sushi_m5_p1_" ++ (if (hidden) "mid_" else "prep_") ++ @tagName(path),
        .header = wht,
        .source = (if (!hidden) prepare else if (path == .int8) "const uint up_stride=uint(up_shape[1]);\n" ++ mid else "const device float* up=y;\nconst uint up_stride=threads_per_grid.x*4;\n" ++ mid) ++ pre ++ store,
        .inputs = if (hidden) (if (path == .int8) &([_]custom.InputSlot{input("up", .float32)} ++ mid_inputs) else &mid_inputs) else &.{ input("x", .bfloat16), input("suh", .float16), input("ids", .uint32), input("order", .uint32), input("meta", .uint32) },
        .outputs = if (hidden) (if (path == .int8) &outs else &.{output("y", .float32)}) else &(outs ++ [_]custom.OutputSlot{output("desc", .uint32)}),
        .params = &.{},
    };
}

pub fn projectSpec(comptime path: Path, comptime down: bool) custom.KernelSpec {
    const ins = [_]custom.InputSlot{input("x", if (down and path == .matrix) .float32 else dtype(path))} ++ (if (path == .int8) [_]custom.InputSlot{input("xs", .float32)} else .{});
    return .{
        .name = "sushi_m5_p1_" ++ @tagName(path) ++ (if (down and path != .decode) "_down" else ""),
        .header = switch (path) {
            .matrix => matrix_header,
            .decode => simd_header,
            .int8 => nax_header,
        },
        .source = switch (path) {
            .decode => simd,
            .matrix => smat,
            .int8 => nax_tg_source,
        },
        .nax = path == .int8,
        .inputs = &(ins ++ [_]custom.InputSlot{ input("trellis", .uint16), input("desc", .uint32), input("order", .uint32), input("windows", .uint32) }),
        .outputs = &.{output("y", .float32)},
        .params = if (path == .decode)
            &.{ flag("DOWN"), flag("SINGLE"), .{ .name = "NSG", .kind = .fc_int, .ints = &.{ 4, 8, 16 } } }
        else
            &.{flag("DOWN")},
    };
}

fn singleInt8Spec(comptime down: bool) custom.KernelSpec {
    var spec = projectSpec(.int8, down);
    spec.name = spec.name ++ "_single";
    spec.header = nax_header;
    spec.source = if (down) naxKpar(8) else naxKpar(4);
    return spec;
}

pub const single_up = singleInt8Spec(false);
pub const single_down = singleInt8Spec(true);

pub const finish_spec: custom.KernelSpec = .{
    .name = "sushi_m5_p1_finish",
    .header = wht,
    .source = finish,
    .inputs = &.{ input("x", .float32), input("svh", .float16), input("ids", .uint32), input("weights", .float32) },
    .outputs = &.{output("y", .float32)},
    .params = &.{ flag("MIX"), flag("SPLIT") },
};

pub const sort_spec: custom.KernelSpec = .{
    .name = "sushi_m5_p1_buckets",
    .source = buckets,
    .inputs = &.{input("ids", .uint32)},
    .outputs = &.{ output("slots", .uint32), output("windows", .uint32) },
    .params = &.{ fc("EXPERTS"), fc("WIN") },
};

pub const specs: []const custom.KernelSpec = &.{
    stageSpec(false, .decode),  stageSpec(true, .decode), projectSpec(.decode, false),
    stageSpec(false, .matrix),  stageSpec(true, .matrix), projectSpec(.matrix, false),
    projectSpec(.matrix, true), stageSpec(false, .int8),  stageSpec(true, .int8),
    projectSpec(.int8, false),  projectSpec(.int8, true), finish_spec,
    sort_spec,                  single_up,                single_down,
};
