//! Resident W16 PAIR1. Six flat buffers retain packed expert order.
//! One prefix per disk group expands to per-route offsets during input WHT.
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;
const format = @import("sushi_exl3").format;
pub const rates = [_]u32{ 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64 };

fn isSupportedRate(n: u32) bool {
    return format.pair1Pair(.{ .n = n }) != null;
}

pub fn decodePair(tile: []const u16, j: usize) [2]u16 {
    return format.decodePair(pairWindow(tile, j) & 0xffff, format.pair1Pair(.{ .n = @intCast(tile.len) }).?);
}

// The low 16 bits end at pair j. The previous two pairs end at most 16 bits earlier.
fn pairWindow(tile: []const u16, j: usize) u32 {
    const end = (j + 1) * tile.len / 8;
    const last = (end - 1) / 32;
    const prev = if (last == 0) tile.len / 2 - 1 else last - 1;
    const lo = std.mem.readInt(u32, std.mem.sliceAsBytes(tile)[last * 4 ..][0..4], .little);
    const hi = std.mem.readInt(u32, std.mem.sliceAsBytes(tile)[prev * 4 ..][0..4], .little);
    const shift: u5 = @intCast(32 * (last + 1) - end);
    return (lo >> shift) | ((hi << ~shift) << 1);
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

// Expand one group prefix per routed row, alongside the input transform.
const prepare =
    \\uint lane=thread_index_in_simdgroup,row=threadgroup_position_in_grid.y;
    \\uint slot=ids_shape[0]>1?order[row]:row, L=x_shape[1], e=min(ids[slot],uint(suh_shape[0])/L-1);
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
    \\size_t i=size_t(row)*threads_per_grid.x*4+col,s=d.y+col;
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

// Zero-shuffle 21-rate PAIR1 INT8 NAX engine (0 user outlined calls, 0 B alloca):
//   - Prefill (`rows > single_int8_rows`, WIN=64): 4-SG BM=64 BN=32 cooperative 8 KiB uint4 TG
//     weight cache (`bT_tg[2][4][2][32]`, 1 barrier/K=128, `grid_yx=1`).
//   - Small-batch (`rows <= single_int8_rows`, WIN=16): K-parallel register-direct BM=16 BN=32
//     (`KPAR=4` up / `KPAR=8` down, <= 8 KiB TG reduction, single-pass `parts=1`).
// Folded-4096 bias (`0.375h = 1536.h / 4096.h`) avoids per-tile `*4096.h` with 0-ULP parity.
const nax_header = codebooks() ++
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
    \\        off_last|(off_prev<<5u)|(off_prev2<<10u)|((W-12u)<<15u),
    \\        s|(s2<<5u)|(d<<10u)|(small<<15u));
    \\}
    \\inline __attribute__((always_inline)) static half2 m5_nax_dec(uint cw16,constant uint* book) {
    \\    const uint p=(cw16&0xFFFFu)*book[0];
    \\    const half4 h=as_type<half4>(uint2(p&book[2],rotate(p,book[1])&book[3]));
    \\    return h.xz+h.yw;
    \\}
    \\inline __attribute__((always_inline)) static uint2 m5_nax_read_i8(const device uint* w,uint2 meta) {
    \\    const uint o=meta.x,sh=meta.y;
    \\    const uint wl=w[o&31u];
    \\    const uint wp=w[(o>>5u)&31u];
    \\    const uint lo=uint(((ulong(wp)<<32u)|ulong(wl))>>(sh&31u));
    \\    const bool small=(sh&0x8000u)!=0u;
    \\    const uint w2=small?0u:w[(o>>10u)&31u];
    \\    const uint hi=uint(((ulong(small?wp:w2)<<32u)|ulong(small?wl:wp))>>((sh>>5u)&31u));
    \\    const uint d=(sh>>10u)&31u;
    \\    constant uint* book=m5_books[o>>15u];
    \\    const half2 inv2=half2(as_type<half>(ushort(book[4])));
    \\    const half2 bias=half2(0.375h);
    \\    const uchar4 c0=as_type<uchar4>(fma(m5_nax_dec(hi>>d,book),inv2,bias));
    \\    const uchar4 c2=as_type<uchar4>(fma(m5_nax_dec(lo>>d,book),inv2,bias));
    \\    const uint rx=as_type<uint>(uchar4(c0.x,c0.z,c2.x,c2.z));
    \\    const uchar4 c1=as_type<uchar4>(fma(m5_nax_dec(hi,book),inv2,bias));
    \\    const uchar4 c3=as_type<uchar4>(fma(m5_nax_dec(lo,book),inv2,bias));
    \\    const uint ry=as_type<uint>(uchar4(c1.x,c1.z,c3.x,c3.z));
    \\    return uint2(rx,ry);
    \\}
    \\
;

const nax_tg_source =
    \\using namespace mpp::tensor_ops;
    \\threadgroup uint4 bT_tg[2][4][2][32];
    \\const uint sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
    \\const uint win=threadgroup_position_in_grid.x,col_tile=threadgroup_position_in_grid.y;
    \\const uint count=windows[3u*win+2u];
    \\if(!count) return;
    \\const uint first=windows[3u*win+1u];
    \\const uint H=desc[4u*first],x_pitch=uint(x_shape[1]),outPitch=threadgroups_per_grid.y*32u;
    \\const uint K=DOWN?H:x_pitch,Ndim=DOWN?outPitch:H;
    \\if(col_tile*32u>=Ndim) return;
    \\const uint packed=desc[4u*first+(DOWN?3u:2u)],W=(packed&31u)+1u;
    \\const uint KB=K>>7u,xs_stride=x_pitch>>7u;
    \\const device uint* tiles=(const device uint*)trellis+size_t(packed&~31u)+size_t(col_tile)*(K>>4u)*(2u*W);
    \\const uint2 meta=m5_nax_pack_meta(W,lane);
    \\const uint fm0=((lane>>2u)&4u)+((lane>>1u)&3u);
    \\const uint stop0=first+count;
    \\const bool act0=(sg*16u)<count;
    \\const uint r0=min(first+sg*16u+fm0,stop0-1u);
    \\const uint r1=min(first+sg*16u+fm0+8u,stop0-1u);
    \\constexpr auto mul=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
    \\constexpr auto mac=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<mul,execution_simdgroup> op_mul;
    \\matmul2d<mac,execution_simdgroup> op_acc;
    \\float4 a0=0.f,a1=0.f,a2=0.f,a3=0.f;
    \\#pragma clang loop unroll(disable)
    \\for(uint kb=0u;kb<KB;++kb) {
    \\    const uint buf=kb&1u;
    \\    const uint w_u=(meta.x>>15u)+12u;
    \\    const device uint* blk=tiles+size_t(kb)*16u*w_u;
    \\    threadgroup uint2* dst_tg=(threadgroup uint2*)&bT_tg[buf][0][0][0];
    \\    #pragma clang loop unroll(disable)
    \\    for(uint i=0u;i<4u;++i) {
    \\        const uint t=sg+4u*(i>>1u);
    \\        const uint half_t=i&1u;
    \\        dst_tg[(t*32u+lane)*2u+half_t]=m5_nax_read_i8(blk+(2u*t+half_t)*w_u,meta);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(act0) {
    \\        const uint kbase=(kb<<7u)+(((lane>>2u)&2u)+(lane&1u))*4u;
    \\        const device int8_t* x0=x+size_t(r0)*x_pitch+kbase;
    \\        const device int8_t* x1=x+size_t(r1)*x_pitch+kbase;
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
    \\        const float s0=xs[size_t(r0)*xs_stride+kb];
    \\        const float k0=s0<0.f?-s0:s0,p0=s0<0.f?0x1p-64f:1.f;
    \\        a0=fma(float4(c[0],c[1],c[2],c[3])*k0,float4(p0),a0);
    \\        a2=fma(float4(c[8],c[9],c[10],c[11])*k0,float4(p0),a2);
    \\        const float s1=xs[size_t(r1)*xs_stride+kb];
    \\        const float k1=s1<0.f?-s1:s1,p1=s1<0.f?0x1p-64f:1.f;
    \\        a1=fma(float4(c[4],c[5],c[6],c[7])*k1,float4(p1),a1);
    \\        a3=fma(float4(c[12],c[13],c[14],c[15])*k1,float4(p1),a3);
    \\    }
    \\}
    \\if(act0) {
    \\    const uint e_first=windows[3u*win+1u];
    \\    const uint e_stop=e_first+windows[3u*win+2u];
    \\    const uint e_col=col_tile*32u+(((lane>>2u)&2u)+(lane&1u))*4u;
    \\    const uint e_fm=((lane>>2u)&4u)+((lane>>1u)&3u);
    \\    const float sw=1.f/float(as_type<half>(ushort(m5_books[meta.x>>15u][4])));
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
        \\const uint H=desc[4u*first],x_pitch=uint(x_shape[1]),outPitch=threadgroups_per_grid.x*32u;
        \\const uint K=DOWN?H:x_pitch,Ndim=DOWN?outPitch:H;
        \\if(col_tile*32u>=Ndim) return;
        \\const uint packed=desc[4u*first+(DOWN?3u:2u)],W=(packed&31u)+1u;
        \\const uint KB=K>>7u,xs_stride=x_pitch>>7u;
        \\const device uint* tiles=(const device uint*)trellis+size_t(packed&~31u)+size_t(col_tile)*(K>>4u)*(2u*W);
        \\const uint2 meta=m5_nax_pack_meta(W,lane);
        \\const uint fm0=((lane>>2u)&4u)+((lane>>1u)&3u);
        \\const uint stop0=first+count;
        \\const uint r0=min(first+fm0,stop0-1u);
        \\const uint r1=min(first+fm0+8u,stop0-1u);
        \\constexpr auto mul=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
        \\constexpr auto mac=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
        \\matmul2d<mul,execution_simdgroup> op_mul;
        \\matmul2d<mac,execution_simdgroup> op_acc;
        \\float4 a0=0.f,a1=0.f,a2=0.f,a3=0.f;
        \\#pragma clang loop unroll(disable)
        \\for(uint kb=sg;kb<KB;kb+=KPAR) {
        \\    const uint w_u=(meta.x>>15u)+12u;
        \\    auto a=op_mul.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\    auto b=op_mul.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\    auto c=op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a)>,metal::remove_addrspace_t<decltype(b)>,int32_t>();
        \\    thread uint* ap=(thread uint*)&a;
        \\    thread uint* bp=(thread uint*)&b;
        \\    const device uint* blk=tiles+size_t(kb)*16u*w_u;
        \\    #pragma clang loop unroll(disable)
        \\    for(uint sub=0u;sub<4u;++sub) {
        \\        const device uint* wt=blk+sub*(4u*w_u);
        \\        #pragma clang loop unroll(full)
        \\        for(uint t=0u;t<4u;++t) {
        \\            const uint2 v=m5_nax_read_i8(wt+t*w_u,meta);
        \\            bp[2u*t]=v.x; bp[2u*t+1u]=v.y;
        \\        }
        \\        const uint kbase=(kb<<7u)+(sub<<5u)+(((lane>>2u)&2u)+(lane&1u))*4u;
        \\        const device int8_t* x0=x+size_t(r0)*x_pitch+kbase;
        \\        const device int8_t* x1=x+size_t(r1)*x_pitch+kbase;
        \\        ap[0]=*(const device uint*)(x0);
        \\        ap[1]=*(const device uint*)(x1);
        \\        ap[2]=*(const device uint*)(x0+16u);
        \\        ap[3]=*(const device uint*)(x1+16u);
        \\        if(sub==0u) op_mul.run(a,b,c); else op_acc.run(a,b,c);
        \\    }
        \\    const float s0=xs[size_t(r0)*xs_stride+kb];
        \\    const float k0=s0<0.f?-s0:s0,p0=s0<0.f?0x1p-64f:1.f;
        \\    a0=fma(float4(c[0],c[1],c[2],c[3])*k0,float4(p0),a0);
        \\    a2=fma(float4(c[8],c[9],c[10],c[11])*k0,float4(p0),a2);
        \\    const float s1=xs[size_t(r1)*xs_stride+kb];
        \\    const float k1=s1<0.f?-s1:s1,p1=s1<0.f?0x1p-64f:1.f;
        \\    a1=fma(float4(c[4],c[5],c[6],c[7])*k1,float4(p1),a1);
        \\    a3=fma(float4(c[12],c[13],c[14],c[15])*k1,float4(p1),a3);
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
        \\    const float sw=1.f/float(as_type<half>(ushort(m5_books[meta.x>>15u][4])));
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

const input = mlp.input;
const output = mlp.output;
fn fc(name: []const u8) custom.ParamSpec {
    return .{ .name = name, .kind = .fc_int };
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
    \\for(uint i=e;i<count;i+=512)
    \\    atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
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
    \\if(e+totals[16].y<capacity) windows[3*(e+totals[16].y)+2]=0;
    \\for(uint i=e;i<count;i+=512){
    \\    uint pos=atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
    \\    slots[pos]=i;
    \\}
;

const Path = enum { decode, matrix, int8 };
const mlp = @import("mistral5_mlp.zig");
const kernel = mlp.kernel;
const check = mlp.check;
fn flag(name: []const u8) custom.ParamSpec {
    return .{ .name = name, .kind = .fc_bool };
}

fn dtype(comptime path: Path) @TypeOf(.float32) {
    return switch (path) {
        .decode => .float32,
        .matrix => .float16,
        .int8 => .int8,
    };
}

// Compact int8 blocks need separate storage so stores cannot race another group reading up.
fn stageSpec(comptime hidden: bool, comptime path: Path) custom.KernelSpec {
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
        .source = (if (!hidden) prepare else if (path == .int8) mid else "const device float* up=y;\n" ++ mid) ++ pre ++ store,
        .inputs = if (hidden) (if (path == .int8) &([_]custom.InputSlot{input("up", .float32)} ++ mid_inputs) else &mid_inputs) else &.{ input("x", .bfloat16), input("suh", .float16), input("ids", .uint32), input("order", .uint32), input("meta", .uint32) },
        .outputs = if (hidden) (if (path == .int8) &outs else &.{output("y", .float32)}) else &(outs ++ [_]custom.OutputSlot{output("desc", .uint32)}),
        .params = &.{},
    };
}

fn projectSpec(comptime path: Path, comptime down: bool) custom.KernelSpec {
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

const single_up = singleInt8Spec(false);
const single_down = singleInt8Spec(true);

pub const single_int8_rows = 512;

fn projectThreads(path: Path, rows: c_int, second: bool) c_int {
    if (path == .int8 and rows <= single_int8_rows) return if (second) 256 else 128;
    return 128;
}

fn bucketWin(path: Path, rows: c_int) c_int {
    return switch (path) {
        .matrix => 32,
        .int8 => if (rows > single_int8_rows) 64 else 16,
        .decode => 16,
    };
}

fn cachedDecodeEnv(comptime env_name: [:0]const u8) i32 {
    const Cache = struct {
        var loaded: std.atomic.Value(bool) = .init(false);
        var val: std.atomic.Value(i32) = .init(0);
    };
    if (!Cache.loaded.load(.acquire)) {
        const parsed: i32 = if (std.c.getenv(env_name)) |raw|
            std.fmt.parseInt(i32, std.mem.span(raw), 10) catch 0
        else
            0;
        Cache.val.store(parsed, .release);
        Cache.loaded.store(true, .release);
    }
    return Cache.val.load(.acquire);
}

/// Multi-SG schedule for OT2 PAIR1 decode (`NSG in {4, 8, 16}`):
/// - `w2` (down, long-K narrow-N): `NSG=16` (`512t / 32 cols`) for `K >= 1024` (Flash `7168`, Nano `4096`),
///   eliminating 4-way DRAM split-K partial round-trips; `8` for `512..1023`, `4` for `< 512`.
/// - `w1` (up, wide-N short-K): `NSG=4` (`128t / 32 cols`) by default.
/// Env overrides `SUSHI_M5_P1_UP_NSG` / `SUSHI_M5_P1_DOWN_NSG` allow zero-rebuild A/B sweeps.
fn decodeSgsFor(second: bool, k: c_int, up_override: i32, down_override: i32) c_int {
    const ov = if (second) down_override else up_override;
    if (ov == 4 or ov == 8 or ov == 16) return @intCast(ov);
    if (second) {
        if (k >= 1024) return 16;
        if (k >= 512) return 8;
        return 4;
    }
    return 4;
}

fn decodeSgs(second: bool, k: c_int) c_int {
    return decodeSgsFor(second, k, cachedDecodeEnv("SUSHI_M5_P1_UP_NSG"), cachedDecodeEnv("SUSHI_M5_P1_DOWN_NSG"));
}

pub const decode_tokens = 24;
/// Expert-size-aware NAX decode cutover: smaller experts (`max_h <= 4096`, e.g. Nano STQ
/// `dim=3072, expert_hidden_dim=4096`) stay in L2 through `m=16` on FP32 decode; larger
/// experts (`max_h > 4096`, e.g. Flash STQ `dim=5632, expert_hidden_dim=7168`) switch to
/// INT8 NAX after `m=4`.
pub fn decodeTokensG17(expert_hidden: usize) c_int {
    return if (expert_hidden <= 4096) 16 else 4;
}
/// Legacy split-K table retained for conservative scratch billing (`mistral5_bill.zig`)
/// and optional `SUSHI_M5_P1_SPLITK=1` A/B overrides; OT2 + `NSG=16` runs single-pass (`parts=1`).
pub const decode_splits = [_]struct { min_k: comptime_int, max_rows: comptime_int, parts: comptime_int }{
    .{ .min_k = 4096, .max_rows = 80, .parts = 4 },
    .{ .min_k = 256, .max_rows = 160, .parts = 2 },
};

fn decodeSplitKWith(path: Path, second: bool, k: c_int, rows: c_int, enable_splitk: bool) c_int {
    if (!enable_splitk or path != .decode or !second or @rem(k, 128) != 0) return 1;
    inline for (decode_splits) |split| {
        if (k >= split.min_k and rows <= split.max_rows) return split.parts;
    }
    return 1;
}

fn decodeSplitK(path: Path, second: bool, k: c_int, rows: c_int) c_int {
    return decodeSplitKWith(path, second, k, rows, cachedDecodeEnv("SUSHI_M5_P1_SPLITK") == 1);
}

fn splitK(path: Path, rows: c_int, max_h: c_int) bool {
    _ = .{ path, rows, max_h };
    return false;
}

const finish_spec: custom.KernelSpec = .{
    .name = "sushi_m5_p1_finish",
    .header = wht,
    .source = finish,
    .inputs = &.{ input("x", .float32), input("svh", .float16), input("ids", .uint32), input("weights", .float32) },
    .outputs = &.{output("y", .float32)},
    .params = &.{ flag("MIX"), flag("SPLIT") },
};
const sort_spec: custom.KernelSpec = .{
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

pub const Matrix = struct { trellis_pm: A, suh: A, svh: A };
pub const Pair1MoeBank = struct {
    experts: c_int,
    width: c_int,
    max_h: c_int,
    meta: A = api.none,
    w1: Matrix = undefined,
    w2: Matrix = undefined,
};

// Offsets in uint words are multiples of 32 even at the smallest tile count.
// The five spare bits hold words per tile minus one. Both metadata strides fit.
pub const Layout = struct {
    width: u32,
    experts: u32 = 0,
    max_h: u32 = 0,
    up_words: u32 = 0,
    down_words: u32 = 0,
    signs: u32 = 0,
    entries: [512]Entry = undefined,

    pub const Entry = struct {
        up: u32,
        down: u32,
        sign: u32,
        h: u32,
        n1: u32,
        n2: u32,
        pub fn prefix(self: Entry, base: u32) [3]u32 {
            return .{ base | (self.h / 128) << 9 | (self.sign / 128) << 15, self.up | (self.n1 / 2 - 1), self.down | (self.n2 / 2 - 1) };
        }
    };

    pub fn append(self: *Layout, count: u32, h: u32, n1: u32, n2: u32) !void {
        if (count == 0 or count > 512 - self.experts or h == 0 or h > 7168 or h % 128 != 0 or self.width == 0 or self.width > 2048 or self.width % 128 != 0 or
            !isSupportedRate(n1) or !isSupportedRate(n2)) return error.InvalidWeightShape;
        const tiles = self.width * h / 256;
        self.max_h = @max(self.max_h, h);
        for (0..count) |_| {
            self.entries[self.experts] = .{ .up = self.up_words, .down = self.down_words, .sign = self.signs, .h = h, .n1 = n1, .n2 = n2 };
            self.up_words += tiles * (n1 / 2);
            self.down_words += tiles * (n2 / 2);
            self.signs += h;
            self.experts += 1;
        }
    }
};

fn selectPath(m: c_int, has_g17: bool, max_h: c_int) Path {
    if (m == 1) return .decode;
    if (has_g17) return if (m <= decodeTokensG17(@intCast(@max(0, max_h)))) .decode else .int8;
    return if (m > decode_tokens) .matrix else .decode;
}
fn bucketCapacity(rows: c_int, experts: c_int, win: c_int) c_int {
    return @min(rows, @divTrunc(rows + win - 1, win) + experts - 1);
}

const Run = struct {
    bank: Pair1MoeBank,
    ids: A,
    order: A,
    windows: A,
    rows: c_int,
    capacity: c_int,
    single: bool = false,
    desc: A = api.none,

    fn project(r: *Run, x: A, comptime second: bool, comptime path: Path) !A {
        const w = if (second) r.bank.w2 else r.bank.w1;
        const k = if (second) r.bank.max_h else r.bank.width;
        const n = if (second) r.bank.width else r.bank.max_h;
        const gx: c_int = @divExact(k, 4);
        const prep_group: c_int = if (second)
            (if (@rem(gx, 256) == 0) 256 else if (@rem(gx, 128) == 0) 128 else if (@rem(gx, 64) == 0) 64 else 32)
        else
            32;
        var prep: api.KernelConfig = .{ .grid = .{ gx, r.rows, 1 }, .group = .{ prep_group, 1, 1 } };
        const in_place = second and path != .int8;
        defer if (in_place) api.free(x);
        var tmp: [3]A = undefined;
        if (in_place) {
            const stage = try kernel(stageSpec(second, path));
            try prep.addOutput(&.{ r.rows, k }, .float32);
            try api.launchInPlace(stage, &.{ r.bank.w1.svh, w.suh, r.desc }, &prep, &.{x});
            tmp[0] = x;
        } else {
            defer if (second) api.free(x);
            const stage = try kernel(stageSpec(second, path));
            try prep.addOutput(&.{ r.rows, k }, dtype(path));
            if (path == .int8) try prep.addOutput(&.{ r.rows, @divExact(k, 128) }, .float32);
            if (second) {
                try api.launch(stage, &.{ x, r.bank.w1.svh, w.suh, r.desc }, &prep, tmp[0..2]);
            } else {
                try prep.addOutput(&.{ r.rows, 4 }, .uint32);
                try api.launch(stage, &.{ x, w.suh, r.ids, r.order, r.bank.meta }, &prep, tmp[0..prep.n_out]);
                r.desc = tmp[prep.n_out - 1];
            }
        }
        defer if (!in_place) api.free(tmp[0]);
        defer if (path == .int8) api.free(tmp[1]);

        const parts: c_int = if (second)
            (if (splitK(path, r.rows, k)) 2 else decodeSplitK(path, true, k, r.rows))
        else
            1;

        const nsg: c_int = if (path == .decode) decodeSgs(second, k) else 1;
        const small_int8 = path == .int8 and r.rows <= single_int8_rows;
        const group_x: c_int = if (path == .decode) 32 * nsg else projectThreads(path, r.rows, second);
        const col_tiles: c_int = @divTrunc(n + 31, 32);
        const grid: [3]c_int = switch (path) {
            .decode => .{ col_tiles * group_x, r.capacity, parts },
            .matrix => .{ n, r.capacity, parts },
            .int8 => if (small_int8)
                .{ col_tiles * group_x, r.capacity, 1 }
            else
                .{ r.capacity * group_x, col_tiles, 1 },
        };
        var cfg: api.KernelConfig = .{
            .grid = grid,
            .group = .{ group_x, 1, 1 },
        };
        try cfg.addTemplate("DOWN", .{ .boolean = second });
        if (path == .decode) {
            try cfg.addTemplate("SINGLE", .{ .boolean = r.single });
            try cfg.addTemplate("NSG", .{ .int = nsg });
        }
        try cfg.addOutput(&.{ parts * r.rows, n }, .float32);
        const tail = [_]A{ w.trellis_pm, r.desc, r.order, r.windows };
        const inputs = if (path == .int8) tmp[0..2].* ++ tail else tmp[0..1].* ++ tail;
        const op = if (small_int8)
            try kernel(if (second) single_down else single_up)
        else
            try kernel(projectSpec(path, second));
        return api.launch1(op, &inputs, &cfg);
    }

    fn apply(r: *Run, latent: A, weights: ?A, comptime path: Path) !A {
        defer if (r.desc.ctx != null) api.free(r.desc);
        const inner = blk: {
            const up = try r.project(latent, false, path);
            // The down projection consumes up and releases it as soon as staging permits.
            break :blk try r.project(up, true, path);
        };
        defer api.free(inner);
        const rows = if (weights != null) api.getShape(latent)[0] else r.rows;
        const finish_sg: c_int = if (weights != null and rows <= 16) blk: {
            const top_k = api.getShape(r.ids)[1];
            break :blk if (top_k >= 8) 8 else if (top_k >= 4) 4 else if (top_k >= 2) 2 else 1;
        } else 1;
        var cfg: api.KernelConfig = .{
            .grid = .{ @divExact(r.bank.width, 4) * finish_sg, rows, 1 },
            .group = .{ 32 * finish_sg, 1, 1 },
        };
        try cfg.addTemplate("MIX", .{ .boolean = weights != null });
        try cfg.addTemplate("SPLIT", .{ .boolean = splitK(path, r.rows, r.bank.max_h) or decodeSplitK(path, true, r.bank.max_h, r.rows) > 1 });
        try cfg.addOutput(&.{ rows, r.bank.width }, .float32);
        return api.launch1(try kernel(finish_spec), &.{ inner, r.bank.w2.svh, r.ids, weights orelse inner }, &cfg);
    }
};

fn forward(latent: A, ids: A, weights: ?A, bank: Pair1MoeBank, top_k: c_int) !A {
    // A streamed wave can have fewer slots than ranks. Inactive ranks use the finish sentinel.
    if (top_k <= 0 or top_k > 16 or bank.experts <= 0 or bank.experts > 512) return error.TensorShape;
    const shape = api.getShape(latent);
    if (shape.len != 2 or api.dtype(latent) != .bfloat16 or shape[0] <= 0 or shape[0] > @divTrunc(std.math.maxInt(c_int), 4 * top_k) or shape[1] != bank.width) return error.TensorShape;
    const m = shape[0];
    try check(ids, .uint32, &.{ m, top_k });
    if (weights) |w| try check(w, .float32, &.{ m, top_k });
    const rows = m * top_k;
    var r = Run{ .bank = bank, .ids = ids, .order = ids, .windows = ids, .rows = rows, .capacity = rows, .single = (m == 1) };
    if (m == 1) return r.apply(latent, weights, .decode);
    const path = selectPath(m, @import("sushi_device").current().has(.matrix_g17), bank.max_h);
    const win: c_int = bucketWin(path, rows);
    r.capacity = bucketCapacity(rows, bank.experts, win);
    var cfg: api.KernelConfig = .{ .grid = .{ 512, 1, 1 }, .group = .{ 512, 1, 1 } };
    try cfg.addTemplate("EXPERTS", .{ .int = bank.experts });
    try cfg.addTemplate("WIN", .{ .int = win });
    try cfg.addOutput(&.{rows}, .uint32);
    try cfg.addOutput(&.{ r.capacity, 3 }, .uint32);
    const sorted = try api.launch2(try kernel(sort_spec), &.{ids}, &cfg);
    defer for (sorted) |v| api.free(v);
    r.order = sorted[0];
    r.windows = sorted[1];
    return switch (path) {
        .decode => r.apply(latent, weights, .decode),
        .int8 => r.apply(latent, weights, .int8),
        .matrix => r.apply(latent, weights, .matrix),
    };
}

/// Calibration consumes each route before the weighted reduction.
pub fn forwardPairs(latent: A, ids: A, bank: Pair1MoeBank, top_k: c_int) !A {
    return forward(latent, ids, null, bank, top_k);
}

/// FP32 weighted sum in original top-k order before latent RMS normalization.
pub fn forwardPair1Moe(latent: A, ids: A, weights: A, bank: Pair1MoeBank, top_k: c_int) !A {
    return forward(latent, ids, weights, bank, top_k);
}

pub fn testPairWindows() !void {
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 7) * 0x7f4a);
    for (rates) |n| {
        for ([_]usize{ 1, 2 }) |stride| {
            for (stride..128) |j| {
                const bits = pairWindow(words[0..n], j);
                const shift = (j + 1) * n / 8 - (j + 1 - stride) * n / 8;
                const cw: u16 = @truncate(bits >> @intCast(shift));
                const want: u16 = @truncate(pairWindow(words[0..n], j - stride));
                try std.testing.expectEqual(want, cw);
            }
        }
    }
}

pub fn testPairDecode() !void {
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

test "M5 PAIR1 four decode groups cover one output stripe without changing K order" {
    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);
    for (0..4) |sg| {
        for (0..32) |lane| {
            const j = 4 * lane + 2 * (sg % 2);
            for (0..4) |i| {
                const k = 2 * (lane % 4) + i % 2 + 8 * (i / 2);
                const col = 8 * sg + lane / 4;
                try std.testing.expectEqual(k * 16 + col % 16, perm[2 * j + i]);
            }
        }
    }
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
                const end_pair = j + 2 + 4 * (i / 2);
                const index = perm[2 * (end_pair - 2 * (1 - h)) + i % 2];
                try std.testing.expectEqual((fn_off + i) * 16 + fm + 8 * h, index);
                try std.testing.expect(!seen[index]);
                seen[index] = true;
            }
        }
    }
    // Verify M5NaxWindow<N>::read4 shift specialization across all 21 rates (including N%4==2 such as 62) and all 32 lanes.
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 13) * 0x9e37 + 0x1357);
    const bytes = std.mem.sliceAsBytes(&words);
    for (rates) |n| {
        const w = n / 2;
        for (0..32) |lane| {
            const fm = ((lane >> 2) & 4) + ((lane >> 1) & 3);
            const fn_off = (((lane >> 2) & 2) + (lane & 1)) * 4;
            const j = fm * 16 + (fn_off % 8) * 2 + fn_off / 8;
            const e3 = ((j + 7) * n) >> 3;
            const e2 = ((j + 5) * n) >> 3;
            const e1 = ((j + 3) * n) >> 3;
            const e0 = ((j + 1) * n) >> 3;
            const last = (e3 - 1) >> 5;
            const prev = if (last != 0) last - 1 else w - 1;
            const prev2 = if (prev != 0) prev - 1 else w - 1;
            const shift: u5 = @intCast((0 -% e3) & 31);
            const g2 = e3 - e2;
            const s0: u6 = @intCast(if (n % 4 == 0) 3 * n / 4 else g2 + n / 2);
            const s1: u6 = @intCast(n / 2);
            const s2: u6 = @intCast(if (n % 4 == 0) n / 4 else g2);
            try std.testing.expectEqual(e3 - e0, @as(usize, s0));
            try std.testing.expectEqual(e3 - e1, @as(usize, s1));
            try std.testing.expectEqual(e3 - e2, @as(usize, s2));
            const hi_word = std.mem.readInt(u32, bytes[last * 4 ..][0..4], .little);
            const mid_word = std.mem.readInt(u32, bytes[prev * 4 ..][0..4], .little);
            const b1 = (hi_word >> shift) | ((mid_word << ~shift) << 1);
            const b0 = if (n == 24 or n == 32)
                mid_word >> shift
            else blk: {
                const lo_word = std.mem.readInt(u32, bytes[prev2 * 4 ..][0..4], .little);
                break :blk (mid_word >> shift) | ((lo_word << ~shift) << 1);
            };
            const bits = (@as(u64, b0) << 32) | @as(u64, b1);
            try std.testing.expectEqual(@as(u16, @truncate(pairWindow(words[0..n], j + 0))), @as(u16, @truncate(bits >> s0)));
            try std.testing.expectEqual(@as(u16, @truncate(pairWindow(words[0..n], j + 2))), @as(u16, @truncate(bits >> s1)));
            try std.testing.expectEqual(@as(u16, @truncate(pairWindow(words[0..n], j + 4))), @as(u16, @truncate(bits >> s2)));
            try std.testing.expectEqual(@as(u16, @truncate(pairWindow(words[0..n], j + 6))), @as(u16, @truncate(b1)));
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
    const h0 = 128;
    const h1 = 256;
    var layout = Layout{ .width = l };
    try layout.append(8, h0, 44, 24);
    try layout.append(8, h1, 32, 40);
    const up_words = try std.testing.allocator.alloc(u16, layout.up_words * 2);
    defer std.testing.allocator.free(up_words);
    const down_words = try std.testing.allocator.alloc(u16, layout.down_words * 2);
    defer std.testing.allocator.free(down_words);
    for (up_words, 0..) |*v, i| v.* = @truncate(i * 73 + 19);
    for (down_words, 0..) |*v, i| v.* = @truncate(i * 97 + 11);
    const up = try api.newData(up_words.ptr, &.{@intCast(up_words.len)}, .uint16);
    defer api.free(up);
    const down = try api.newData(down_words.ptr, &.{@intCast(down_words.len)}, .uint16);
    defer api.free(down);
    const sl_data: [16 * l]f16 = @splat(1.0);
    const sl = try api.newData(&sl_data, &.{16 * l}, .float16);
    defer api.free(sl);
    const sh_data = try std.testing.allocator.alloc(f16, layout.signs);
    defer std.testing.allocator.free(sh_data);
    @memset(sh_data, 1.0);
    const sh = try api.newData(sh_data.ptr, &.{@intCast(layout.signs)}, .float16);
    defer api.free(sh);
    const meta = try api.newData(&[_][3]u32{ layout.entries[0].prefix(0), layout.entries[8].prefix(8) }, &.{ 2, 3 }, .uint32);
    defer api.free(meta);
    const bank: Pair1MoeBank = .{ .experts = 16, .width = l, .max_h = h1, .meta = meta, .w1 = .{ .trellis_pm = up, .suh = sl, .svh = sh }, .w2 = .{ .trellis_pm = down, .suh = sh, .svh = sl } };
    var single: [l]f32 = undefined;
    for ([_]usize{ 10, 10, 10, 16 }, [_]usize{ 1, 2, 5, 25 }) |k, m| {
        var x: [25 * l]u16 = @splat(0);
        x[(m - 1) * l] = 0x3f80;
        var ids: [25 * 16]u32 = undefined;
        var weights: [25 * 16]f32 = @splat(0);
        for (0..m * k) |i| ids[i] = @intCast(i % k);
        // Pin the weighted last route to expert 9 (group 1: h=256, n1=32, n2=40) across every case.
        for (0..m) |i| {
            ids[i * k + k - 1] = 9;
            weights[i * k + k - 1] = 1;
        }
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
        try std.testing.expect(peak > 0.1);
        const last = got[(m - 1) * l ..][0..l];
        if (m == 1) {
            single = last.*;
        } else if (selectPath(shape[0], @import("sushi_device").current().has(.matrix_g17), bank.max_h) == .decode) {
            try std.testing.expectEqualSlices(f32, &single, last);
        } else {
            for (single, last) |want, actual| try std.testing.expectApproxEqAbs(want, actual, 0.03 * peak);
        }
    }
}

test "M5 PAIR1 ragged offsets span independent rates and maximum bank" {
    var layout = Layout{ .width = 128 };
    try layout.append(2, 128, 24, 40);
    try layout.append(3, 256, 44, 28);
    try std.testing.expectEqual(256, layout.max_h);
    try std.testing.expectEqual(2 * 64 * 12 + 2 * 128 * 22, layout.entries[4].up);
    try std.testing.expectEqual(2 * 64 * 20 + 2 * 128 * 14, layout.entries[4].down);
    try std.testing.expectEqual(768, layout.entries[4].sign);
    var large = Layout{ .width = 2048 };
    try large.append(512, 7168, 64, 64);
    try std.testing.expectEqual(939524096, large.up_words);
    try expectError(error.InvalidWeightShape, large.append(1, 128, 24, 24));
}

test "M5 PAIR1 ragged bucket bounds and decode cutover" {
    // Nano (expert_hidden_dim=4096): FP32 decode through m=16, INT8 NAX from m=17.
    try std.testing.expectEqual(@as(c_int, 16), decodeTokensG17(4096));
    try std.testing.expectEqual(Path.decode, selectPath(1, true, 4096));
    try std.testing.expectEqual(Path.decode, selectPath(4, true, 4096));
    try std.testing.expectEqual(Path.decode, selectPath(5, true, 4096));
    try std.testing.expectEqual(Path.decode, selectPath(16, true, 4096));
    try std.testing.expectEqual(Path.int8, selectPath(17, true, 4096));
    try std.testing.expectEqual(Path.int8, selectPath(25, true, 4096));
    // Flash (expert_hidden_dim=7168): FP32 decode through m=4, INT8 NAX from m=5.
    try std.testing.expectEqual(@as(c_int, 4), decodeTokensG17(7168));
    try std.testing.expectEqual(Path.decode, selectPath(1, true, 7168));
    try std.testing.expectEqual(Path.decode, selectPath(4, true, 7168));
    try std.testing.expectEqual(Path.int8, selectPath(5, true, 7168));
    try std.testing.expectEqual(Path.int8, selectPath(16, true, 7168));
    try std.testing.expectEqual(Path.int8, selectPath(17, true, 7168));
    // Non-NAX devices keep the 24-token cutover for both shapes.
    try std.testing.expectEqual(Path.decode, selectPath(24, false, 4096));
    try std.testing.expectEqual(Path.matrix, selectPath(25, false, 4096));
    try std.testing.expectEqual(Path.decode, selectPath(24, false, 7168));
    try std.testing.expectEqual(Path.matrix, selectPath(25, false, 7168));
    for ([_][4]c_int{ .{ 0, 1, 15, 17 }, .{ 16, 32, 0, 0 }, .{ 1, 1, 1, 33 } }) |counts| {
        var rows: c_int = 0;
        var tiles: c_int = 0;
        for (counts) |n| {
            rows += n;
            tiles += @divTrunc(n + 15, 16);
        }
        const cap = bucketCapacity(rows, counts.len, 16);
        try std.testing.expect(cap >= tiles and cap - tiles < counts.len);
    }
    for ([_][4]c_int{ .{ 0, 1, 31, 33 }, .{ 32, 64, 0, 0 }, .{ 1, 1, 1, 40 } }) |counts| {
        var rows: c_int = 0;
        var tiles: c_int = 0;
        for (counts) |n| {
            rows += n;
            tiles += @divTrunc(n + 31, 32);
        }
        const cap = bucketCapacity(rows, counts.len, 32);
        try std.testing.expect(cap >= tiles and cap - tiles < counts.len);
    }
}

test "M5 PAIR1 ragged group prefix selects the same expert as separate matrices" {
    var layout = Layout{ .width = 128 };
    try layout.append(1, 128, 24, 64);
    try layout.append(2, 256, 44, 28);
    const tag = layout.entries[1].prefix(1);
    const local = 2 - (tag[0] & 511);
    const h = ((tag[0] >> 9) & 63) * 128;
    const sign = (tag[0] >> 15) * 128 + local * h;
    const n1 = ((tag[1] & 31) + 1) * 2;
    const n2 = ((tag[2] & 31) + 1) * 2;
    const up = (tag[1] & ~@as(u32, 31)) * 2 + local * (h / 2) * n1;
    const down = (tag[2] & ~@as(u32, 31)) * 2 + local * (h / 2) * n2;
    var a: [64 * 24 + 256 * 44]u16 = undefined;
    var b: [64 * 64 + 256 * 28]u16 = undefined;
    var signs: [128 + 512]f16 = undefined;
    for (&a, 0..) |*v, i| v.* = @truncate(i * 73 + 19);
    for (&b, 0..) |*v, i| v.* = @truncate(i * 97 + 11);
    for (&signs, 0..) |*v, i| v.* = if (i % 5 == 0) -0.125 else 0.125;
    var x: [128]f32 = @splat(0);
    x[7] = 1;
    var original = x;
    var scratch: [256]f32 = undefined;
    var expected: [128]f32 = undefined;
    var got: [128]f32 = undefined;
    const latent = signs[256..384];
    expertRef(&original, .{ .trellis_pm = a[64 * 24 + 128 * 44 ..], .suh = latent, .svh = signs[384..], .n = 44 }, .{ .trellis_pm = b[64 * 64 + 128 * 28 ..], .suh = signs[384..], .svh = latent, .n = 28 }, &scratch, &expected);
    expertRef(&x, .{ .trellis_pm = a[up..], .suh = latent, .svh = signs[sign..], .n = n1 }, .{ .trellis_pm = b[down..], .suh = signs[sign..], .svh = latent, .n = n2 }, scratch[0..h], &got);
    try std.testing.expect(std.mem.max(f32, &expected) > 0);
    try std.testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.asBytes(&expected)), std.mem.bytesAsSlice(u32, std.mem.asBytes(&got)));
}

pub fn testFlashNonNaxPair1() !void {
    try testPairWindows();
    try testPairDecode();
    const flash_rates = [_]u32{ 34, 38, 42, 46, 52 };
    for (flash_rates) |n| {
        try std.testing.expect(isSupportedRate(n));
        const w = n / 2;
        try std.testing.expect(w >= 12 and w - 12 < rates.len);
        try std.testing.expectEqual(n, rates[w - 12]);
        var layout = Layout{ .width = 1536 };
        try layout.append(512, 7168, n, 44);
        const tag = layout.entries[511].prefix(511);
        try std.testing.expectEqual(511, tag[0] & 511);
        try std.testing.expectEqual(7168, ((tag[0] >> 9) & 63) * 128);
        try std.testing.expectEqual(n, ((tag[1] & 31) + 1) * 2);
        try std.testing.expectEqual(@as(u32, 44), ((tag[2] & 31) + 1) * 2);
    }
    // Decode, matrix, and int8 all dispatch through all 21 rates in byRate without a project<0> fallback.
    try std.testing.expectEqual(Path.decode, selectPath(1, false, 7168));
    try std.testing.expectEqual(Path.decode, selectPath(24, false, 7168));
    try std.testing.expectEqual(Path.matrix, selectPath(25, false, 7168));
}

test "M5 PAIR1 Flash STQ rates (34/38/42/46/52) decode windows and map into m5_books" {
    try testFlashNonNaxPair1();
}

test "M5 PAIR1 group width uses multi-SG OT2 for decode, KPAR for small-batch int8, and BM=64 for prefill int8" {
    try std.testing.expectEqual(@as(c_int, 4), decodeSgsFor(false, 1536, 0, 0));
    try std.testing.expectEqual(@as(c_int, 4), decodeSgsFor(false, 768, 0, 0));
    try std.testing.expectEqual(@as(c_int, 16), decodeSgsFor(true, 7168, 0, 0));
    try std.testing.expectEqual(@as(c_int, 16), decodeSgsFor(true, 4096, 0, 0));
    try std.testing.expectEqual(@as(c_int, 8), decodeSgsFor(true, 512, 0, 0));
    try std.testing.expectEqual(@as(c_int, 4), decodeSgsFor(true, 256, 0, 0));
    try std.testing.expectEqual(@as(c_int, 8), decodeSgsFor(false, 1536, 8, 0));
    try std.testing.expectEqual(@as(c_int, 8), decodeSgsFor(true, 7168, 0, 8));
    try std.testing.expectEqual(@as(c_int, 128), projectThreads(.int8, 30, false));
    try std.testing.expectEqual(@as(c_int, 256), projectThreads(.int8, 30, true));
    try std.testing.expectEqual(@as(c_int, 128), projectThreads(.int8, 512, false));
    try std.testing.expectEqual(@as(c_int, 256), projectThreads(.int8, 512, true));
    try std.testing.expectEqual(@as(c_int, 128), projectThreads(.int8, 513, false));
    try std.testing.expectEqual(@as(c_int, 128), projectThreads(.int8, 513, true));
    try std.testing.expectEqual(@as(c_int, 128), projectThreads(.matrix, 30, false));
    try std.testing.expectEqual(@as(c_int, 16), bucketWin(.int8, 512));
    try std.testing.expectEqual(@as(c_int, 64), bucketWin(.int8, 513));
    try std.testing.expectEqual(@as(c_int, 32), bucketWin(.matrix, 513));
    try std.testing.expectEqual(@as(c_int, 16), bucketWin(.decode, 160));
    try std.testing.expectEqualStrings("sushi_m5_p1_int8_single", single_up.name);
    try std.testing.expectEqualStrings("sushi_m5_p1_int8_down_single", single_down.name);
}

test "M5 PAIR1 decodeSplitK defaults to single-pass 1 with OT2 NSG=16 and honors explicit split-K override" {
    // Default: OT2 + NSG=16 eliminates 4-way DRAM partial round-trips on w2.
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, true, 7168, 10, false));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, true, 4096, 80, false));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, false, 7168, 10, false));
    // Explicit override preserves legacy split-K table for A/B sweeps.
    try std.testing.expectEqual(@as(c_int, 4), decodeSplitKWith(.decode, true, 7168, 10, true));
    try std.testing.expectEqual(@as(c_int, 4), decodeSplitKWith(.decode, true, 4096, 80, true));
    try std.testing.expectEqual(@as(c_int, 2), decodeSplitKWith(.decode, true, 7168, 81, true));
    try std.testing.expectEqual(@as(c_int, 2), decodeSplitKWith(.decode, true, 256, 10, true));
    try std.testing.expectEqual(@as(c_int, 2), decodeSplitKWith(.decode, true, 256, 160, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, true, 7168, 161, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, true, 128, 10, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.decode, false, 7168, 10, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.matrix, true, 7168, 10, true));
    try std.testing.expectEqual(@as(c_int, 1), decodeSplitKWith(.int8, true, 7168, 10, true));
}

test "M5 PAIR1 4-group decode loader matches pairWindow bit-exact across all 21 rates and 32 lanes" {
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 29) * 0x9e37 +% 0x2468);
    for (rates) |n| {
        const w: u32 = n / 2;
        const sh1: u5 = @intCast(w - ((2 * n) >> 4));
        const sh3: u5 = @intCast(w - ((4 * n) >> 4));
        const sh5: u5 = @intCast(w - ((6 * n) >> 4));
        const rem: u5 = @intCast(w - sh1);
        const raw = std.mem.sliceAsBytes(words[0..n]);
        var w0_lanes: [32]u32 = undefined;
        var a_lanes: [32]u32 = undefined;
        var b_lanes: [32]u32 = undefined;
        var s_lanes: [32]u5 = undefined;

        for (0..32) |lane| {
            const l: u32 = @intCast(lane);
            if (w == 16) {
                a_lanes[lane] = words[l ^ 1];
            } else if (w <= 22) {
                const end = w * l + w;
                const last = (end - 1) >> 5;
                const base_idx: usize = if (last == 0) 0 else last - 1;
                const r0 = std.mem.readInt(u32, raw[base_idx * 4 ..][0..4], .little);
                const r1 = std.mem.readInt(u32, raw[(base_idx + 1) * 4 ..][0..4], .little);
                a_lanes[lane] = r0;
                b_lanes[lane] = r1;
                s_lanes[lane] = @intCast((0 -% end) & 31);
            } else if (w < 32) {
                const end = w * l + w;
                const last = (end - 1) >> 5;
                const prev = if (last == 0) w - 1 else last - 1;
                const a = std.mem.readInt(u32, raw[last * 4 ..][0..4], .little);
                const b = std.mem.readInt(u32, raw[prev * 4 ..][0..4], .little);
                const s: u6 = @intCast((0 -% end) & 31);
                w0_lanes[lane] = @truncate(((@as(u64, b) << 32) | @as(u64, a)) >> s);
            } else {
                a_lanes[lane] = std.mem.readInt(u32, raw[l * 4 ..][0..4], .little);
                b_lanes[lane] = std.mem.readInt(u32, raw[((l + 31) & 31) * 4 ..][0..4], .little);
            }
        }
        const wrap = b_lanes[31];

        for (0..32) |lane| {
            const l: u32 = @intCast(lane);
            const got: [4]u16 = if (w == 16) blk: {
                const a = a_lanes[lane];
                const prior = a_lanes[(lane + 31) & 31];
                const v = (prior << 16) | a;
                break :blk .{
                    @truncate(v >> 12),
                    @truncate(v >> 8),
                    @truncate(v >> 4),
                    @truncate(a),
                };
            } else if (w <= 22) blk: {
                const end = w * l + w;
                const is0 = ((end - 1) >> 5) == 0;
                const a = if (is0) a_lanes[lane] else b_lanes[lane];
                const b = if (is0) wrap else a_lanes[lane];
                const s = s_lanes[lane];
                const w0: u32 = @truncate(((@as(u64, b) << 32) | @as(u64, a)) >> @as(u6, s));
                var c0: u32 = (w0 >> sh1) & 0xFFFF;
                if (w == 22) c0 |= ((b >> s) & 1) << 15;
                break :blk .{
                    @truncate(c0),
                    @truncate(w0 >> sh3),
                    @truncate(w0 >> sh5),
                    @truncate(w0),
                };
            } else if (w < 32) blk: {
                const w0 = w0_lanes[lane];
                const prior = w0_lanes[(lane + 31) & 31];
                const c0 = ((w0 >> sh1) | (prior << rem)) & 0xFFFF;
                break :blk .{
                    @truncate(c0),
                    @truncate(w0 >> sh3),
                    @truncate(w0 >> sh5),
                    @truncate(w0),
                };
            } else blk: {
                const curr = a_lanes[lane];
                const prev = b_lanes[lane];
                break :blk .{
                    @truncate((prev << 8) | (curr >> 24)),
                    @truncate(curr >> 16),
                    @truncate(curr >> 8),
                    @truncate(curr),
                };
            };

            const j1 = 4 * lane + 3;
            const want = [4]u16{
                @truncate(pairWindow(words[0..n], j1 - 3)),
                @truncate(pairWindow(words[0..n], j1 - 2)),
                @truncate(pairWindow(words[0..n], j1 - 1)),
                @truncate(pairWindow(words[0..n], j1)),
            };
            try std.testing.expectEqualSlices(u16, &want, &got);
        }
    }
}

test "M5 PAIR1 read2_wide is bit-exact across all rates 24..64 including 44, 46, 48, 52" {
    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 19) * 0x9e37 +% 0x1234);
    for (rates) |n| {
        const w = n / 2;
        const raw = std.mem.sliceAsBytes(words[0..n]);
        var lane: u32 = 0;
        while (lane < 32) : (lane += 1) {
            const j1: u32 = 4 * lane + 3;
            const e3: u32 = ((j1 + 1) * n) >> 3;
            const e2: u32 = (j1 * n) >> 3;
            const e1: u32 = ((j1 - 1) * n) >> 3;
            const e0: u32 = ((j1 - 2) * n) >> 3;
            const last: u32 = (e3 - 1) >> 5;
            const prev: u32 = if (last != 0) last - 1 else w - 1;
            const prev2: u32 = if (prev != 0) prev - 1 else w - 1;
            const shift: u6 = @intCast((0 -% e3) & 31);
            const g2: u6 = @intCast(e3 - e2);
            const g1: u6 = @intCast(e3 - e1);
            const g0: u6 = @intCast(e3 - e0);
            const t_last: u64 = std.mem.readInt(u32, raw[last * 4 ..][0..4], .little);
            const t_prev: u64 = std.mem.readInt(u32, raw[prev * 4 ..][0..4], .little);
            var bits: u64 = (t_last >> shift) | (t_prev << @intCast(32 - @as(u32, shift)));
            const need_prev2 = @as(u32, g0) + @as(u32, shift) > 48;
            if (n == 44 or n == 48 or n == 64 or n <= 42) {
                try std.testing.expect(!need_prev2);
            }
            if (need_prev2) {
                const t_prev2: u64 = std.mem.readInt(u32, raw[prev2 * 4 ..][0..4], .little);
                bits |= t_prev2 << @intCast(64 - @as(u32, shift));
            }
            const got = [4]u16{
                @truncate(bits >> g0),
                @truncate(bits >> g1),
                @truncate(bits >> g2),
                @truncate(bits),
            };
            const want = [4]u16{
                @truncate(pairWindow(words[0..n], j1 - 3)),
                @truncate(pairWindow(words[0..n], j1 - 2)),
                @truncate(pairWindow(words[0..n], j1 - 1)),
                @truncate(pairWindow(words[0..n], j1)),
            };
            try std.testing.expectEqualSlices(u16, &want, &got);
        }
    }
}

test "M5 PAIR1 matrix stageSpec clamps activations to f16 finite range before half4" {
    inline for (.{ false, true }) |hidden| {
        const spec = stageSpec(hidden, .matrix);
        try std.testing.expect(std.mem.indexOf(u8, spec.source, "half4(clamp(v,float4(-65504.0f),float4(65504.0f)))") != null);
    }
}

test "M5 PAIR1 BM=32 4SG matrix kernel GPU parity across window counts 1..40 and rates 24..64" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const k_dim: usize = 128;
    const n_dim: usize = 128;
    const max_rows: usize = 40;
    const counts = [_]usize{ 1, 8, 9, 16, 17, 24, 25, 32, 33, 40 };
    const test_rates = rates;

    // Build deterministic FP16 activations for both DOWN=false (pitch=128) and DOWN=true (stride 256 halves per 128-half block).
    const x_up_h = try alloc.alloc(f16, max_rows * k_dim);
    defer alloc.free(x_up_h);
    const x_down_f = try alloc.alloc(f32, max_rows * k_dim);
    defer alloc.free(x_down_f);
    for (0..max_rows) |r| {
        for (0..k_dim) |c| {
            const val_i: i32 = @as(i32, @intCast((r * 37 + c * 13) % 19)) - 9;
            const h: f16 = @as(f16, @floatFromInt(val_i)) * @as(f16, 0.125);
            x_up_h[r * k_dim + c] = h;
            const dst = @as([*]f16, @ptrCast(@alignCast(x_down_f.ptr)));
            dst[r * k_dim * 2 + c] = h;
        }
    }
    const x_up_arr = try api.newData(x_up_h.ptr, &.{ max_rows, k_dim }, .float16);
    defer api.free(x_up_arr);
    const x_down_arr = try api.newData(x_down_f.ptr, &.{ max_rows, k_dim }, .float32);
    defer api.free(x_down_arr);

    // Build identity-reversed order for DOWN=true scatter check.
    var order_data: [max_rows]u32 = undefined;
    for (0..max_rows) |r| order_data[r] = @intCast(max_rows - 1 - r);
    const order_arr = try api.newData(&order_data, &.{max_rows}, .uint32);
    defer api.free(order_arr);

    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);

    const k_up = try kernel(projectSpec(.matrix, false));
    const k_down = try kernel(projectSpec(.matrix, true));

    const dense = try alloc.alloc(f32, k_dim * n_dim);
    defer alloc.free(dense);
    const want_all = try alloc.alloc(f32, max_rows * n_dim);
    defer alloc.free(want_all);
    const desc_data = try alloc.alloc(u32, max_rows * 4);
    defer alloc.free(desc_data);

    for (test_rates) |rate| {
        const w_words = rate / 2;
        const tiles_total = (n_dim / 16) * (k_dim / 16);
        const trellis_data = try alloc.alloc(u16, tiles_total * rate);
        defer alloc.free(trellis_data);
        for (trellis_data, 0..) |*v, i| v.* = @truncate((i + rate * 7) * 0x17bd + 0x55aa);
        const trellis_arr = try api.newData(trellis_data.ptr, &.{@intCast(trellis_data.len)}, .uint16);
        defer api.free(trellis_arr);

        // Decode reference weights W[k, n].
        for (0..n_dim / 16) |o| {
            for (0..k_dim / 16) |ki| {
                const start = ((o / 2 * (k_dim / 16) + ki) * 2 + o % 2) * rate;
                var tile: [256]u16 = undefined;
                for (0..128) |j| {
                    const pair = decodePair(trellis_data[start..][0..rate], j);
                    for (pair, 0..) |w, i| tile[perm[2 * j + i]] = w;
                }
                for (tile, 0..) |w, p| {
                    dense[(ki * 16 + p / 16) * n_dim + (o * 16 + p % 16)] = format.f16BitsToF32(w);
                }
            }
        }

        // Precompute reference matmul want_all[r, c] once per rate instead of repeating for every count & DOWN arm.
        for (0..max_rows) |r| {
            const x_row = x_up_h[r * k_dim ..][0..k_dim];
            const out_row = want_all[r * n_dim ..][0..n_dim];
            @memset(out_row, 0);
            for (0..k_dim) |ki| {
                const xv: f32 = @floatCast(x_row[ki]);
                const d_row = dense[ki * n_dim ..][0..n_dim];
                for (out_row, d_row) |*dst, dv| dst.* += xv * dv;
            }
        }

        const packed_desc: u32 = w_words - 1;
        for (0..max_rows) |r| {
            desc_data[r * 4 + 0] = @intCast(n_dim);
            desc_data[r * 4 + 1] = 0;
            desc_data[r * 4 + 2] = packed_desc;
            desc_data[r * 4 + 3] = packed_desc;
        }
        const desc_arr = try api.newData(desc_data.ptr, &.{ max_rows, 4 }, .uint32);
        defer api.free(desc_arr);

        for (counts) |cnt| {
            // Split cnt into WIN=32 windows matching buckets kernel (max 2 windows for cnt<=40).
            const nwin: usize = (cnt + 31) / 32;
            var win_data: [6]u32 = @splat(0);
            for (0..nwin) |wi| {
                win_data[wi * 3 + 0] = 0;
                win_data[wi * 3 + 1] = @intCast(wi * 32);
                win_data[wi * 3 + 2] = @intCast(@min(@as(usize, 32), cnt - wi * 32));
            }
            const win_arr = try api.newData(&win_data, &.{ @intCast(nwin), 3 }, .uint32);
            defer api.free(win_arr);

            inline for (.{ false, true }) |down| {
                var cfg: api.KernelConfig = .{
                    .grid = .{ @intCast(n_dim), @intCast(nwin), 1 },
                    .group = .{ 128, 1, 1 },
                };
                try cfg.addTemplate("DOWN", .{ .boolean = down });
                try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
                const x_arr = if (down) x_down_arr else x_up_arr;
                const k_fn = if (down) k_down else k_up;
                const out = try api.launch1(k_fn, &.{ x_arr, trellis_arr, desc_arr, order_arr, win_arr }, &cfg);
                defer api.free(out);
                const got = try api.data(f32, out);

                for (0..cnt) |r| {
                    const out_r = if (down) order_data[r] else r;
                    const want_row = want_all[r * n_dim ..][0..n_dim];
                    const got_row = got[out_r * n_dim ..][0..n_dim];
                    for (want_row, got_row) |want, actual| {
                        try std.testing.expect(std.math.isFinite(actual));
                        try std.testing.expectApproxEqAbs(want, actual, 1e-2 * @max(@as(f32, 1.0), @abs(want)));
                    }
                }
            }
        }
    }
}

test "M5 PAIR1 decode OT2 4-group GPU parity across counts 1..12, NSG 4/8/16, and rates 24..64" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const k_dim: usize = 128;
    const n_dim: usize = 128;
    const max_rows: usize = 12;
    const counts = [_]usize{ 1, 2, 3, 4, 5, 6, 7, 8, 12 };
    const test_rates = rates;

    const x_f = try alloc.alloc(f32, max_rows * k_dim);
    defer alloc.free(x_f);
    for (0..max_rows) |r| {
        for (0..k_dim) |c| {
            const val_i: i32 = @as(i32, @intCast((r * 37 + c * 13) % 19)) - 9;
            x_f[r * k_dim + c] = @as(f32, @floatFromInt(val_i)) * 0.125;
        }
    }
    const x_arr = try api.newData(x_f.ptr, &.{ max_rows, k_dim }, .float32);
    defer api.free(x_arr);

    var order_data: [max_rows]u32 = undefined;
    for (0..max_rows) |r| order_data[r] = @intCast(max_rows - 1 - r);
    const order_arr = try api.newData(&order_data, &.{max_rows}, .uint32);
    defer api.free(order_arr);

    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);

    const k_dec = try kernel(projectSpec(.decode, false));
    const dense = try alloc.alloc(f32, k_dim * n_dim);
    defer alloc.free(dense);
    const want_all = try alloc.alloc(f32, max_rows * n_dim);
    defer alloc.free(want_all);
    const desc_data = try alloc.alloc(u32, max_rows * 4);
    defer alloc.free(desc_data);

    for (test_rates) |rate| {
        const w_words = rate / 2;
        const tiles_total = (n_dim / 16) * (k_dim / 16);
        const trellis_data = try alloc.alloc(u16, tiles_total * rate);
        defer alloc.free(trellis_data);
        for (trellis_data, 0..) |*v, i| v.* = @truncate((i + rate * 7) * 0x17bd + 0x55aa);
        const trellis_arr = try api.newData(trellis_data.ptr, &.{@intCast(trellis_data.len)}, .uint16);
        defer api.free(trellis_arr);

        for (0..n_dim / 16) |o| {
            for (0..k_dim / 16) |ki| {
                const start = ((o / 2 * (k_dim / 16) + ki) * 2 + o % 2) * rate;
                var tile: [256]u16 = undefined;
                for (0..128) |j| {
                    const pair = decodePair(trellis_data[start..][0..rate], j);
                    for (pair, 0..) |w, i| tile[perm[2 * j + i]] = w;
                }
                for (tile, 0..) |w, p| {
                    dense[(ki * 16 + p / 16) * n_dim + (o * 16 + p % 16)] = format.f16BitsToF32(w);
                }
            }
        }

        // Precompute reference matmul want_all[r, c] once per rate instead of repeating for every count & DOWN arm.
        for (0..max_rows) |r| {
            const x_row = x_f[r * k_dim ..][0..k_dim];
            const out_row = want_all[r * n_dim ..][0..n_dim];
            @memset(out_row, 0);
            for (0..k_dim) |ki| {
                const xv = x_row[ki];
                const d_row = dense[ki * n_dim ..][0..n_dim];
                for (out_row, d_row) |*dst, dv| dst.* += xv * dv;
            }
        }

        const packed_desc: u32 = w_words - 1;
        for (0..max_rows) |r| {
            desc_data[r * 4 + 0] = @intCast(n_dim);
            desc_data[r * 4 + 1] = 0;
            desc_data[r * 4 + 2] = packed_desc;
            desc_data[r * 4 + 3] = packed_desc;
        }
        const desc_arr = try api.newData(desc_data.ptr, &.{ max_rows, 4 }, .uint32);
        defer api.free(desc_arr);

        for ([_]c_int{ 4, 8, 16 }) |nsg| {
            const grid_x: c_int = @as(c_int, @intCast(@divTrunc(n_dim + 31, 32))) * (32 * nsg);
            // Verify SINGLE=true (M=1 fast path) matches FP32 reference and is 0-ULP identical to SINGLE=false.
            var single_row: [n_dim]f32 = undefined;
            inline for (.{ false, true }) |down| {
                const win_one = [_]u32{ 0, 0, 1 };
                const win_one_arr = try api.newData(&win_one, &.{ 1, 3 }, .uint32);
                defer api.free(win_one_arr);
                var cfg_s: api.KernelConfig = .{
                    .grid = .{ grid_x, 1, 1 },
                    .group = .{ 32 * nsg, 1, 1 },
                };
                try cfg_s.addTemplate("DOWN", .{ .boolean = down });
                try cfg_s.addTemplate("SINGLE", .{ .boolean = true });
                try cfg_s.addTemplate("NSG", .{ .int = nsg });
                try cfg_s.addOutput(&.{ max_rows, n_dim }, .float32);
                const out_s = try api.launch1(k_dec, &.{ x_arr, trellis_arr, desc_arr, order_arr, win_one_arr }, &cfg_s);
                defer api.free(out_s);
                const got_s = try api.data(f32, out_s);
                for (want_all[0..n_dim], got_s[0..n_dim]) |want, actual| {
                    try std.testing.expect(std.math.isFinite(actual));
                    try std.testing.expectApproxEqAbs(want, actual, 1e-4 * @max(@as(f32, 1.0), @abs(want)));
                }
                if (!down) @memcpy(&single_row, got_s[0..n_dim]);
            }

            for (counts) |cnt| {
                const win_data = [_]u32{ 0, 0, @intCast(cnt) };
                const win_arr = try api.newData(&win_data, &.{ 1, 3 }, .uint32);
                defer api.free(win_arr);

                inline for (.{ false, true }) |down| {
                    var cfg: api.KernelConfig = .{
                        .grid = .{ grid_x, 1, 1 },
                        .group = .{ 32 * nsg, 1, 1 },
                    };
                    try cfg.addTemplate("DOWN", .{ .boolean = down });
                    try cfg.addTemplate("SINGLE", .{ .boolean = false });
                    try cfg.addTemplate("NSG", .{ .int = nsg });
                    try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
                    const out = try api.launch1(k_dec, &.{ x_arr, trellis_arr, desc_arr, order_arr, win_arr }, &cfg);
                    defer api.free(out);
                    const got = try api.data(f32, out);

                    for (0..cnt) |r| {
                        const out_r = if (down) order_data[r] else r;
                        const want_row = want_all[r * n_dim ..][0..n_dim];
                        const got_row = got[out_r * n_dim ..][0..n_dim];
                        for (want_row, got_row) |want, actual| {
                            try std.testing.expect(std.math.isFinite(actual));
                            try std.testing.expectApproxEqAbs(want, actual, 1e-4 * @max(@as(f32, 1.0), @abs(want)));
                        }
                        if (r == 0) try std.testing.expectEqualSlices(f32, &single_row, got_row);
                    }
                }
            }
        }
    }
}

test "M5 PAIR1 compact staging and split finish registration" {
    for (comptime [_]custom.KernelSpec{ single_up, single_down, projectSpec(.int8, true), stageSpec(true, .int8), finish_spec }) |wanted| {
        var count: usize = 0;
        for (specs) |spec| {
            if (!std.mem.eql(u8, spec.name, wanted.name)) continue;
            count += 1;
            if (std.mem.eql(u8, spec.name, finish_spec.name)) {
                try std.testing.expectEqual(2, spec.params.len);
                try std.testing.expectEqualStrings("SPLIT", spec.params[1].name);
                try std.testing.expectEqual(.fc_bool, spec.params[1].kind);
            } else if (std.mem.eql(u8, spec.name, "sushi_m5_p1_mid_int8")) {
                try std.testing.expectEqual(.float32, spec.inputs[0].ty.fixed);
                try std.testing.expectEqual(2, spec.outputs.len);
                try std.testing.expectEqual(.int8, spec.outputs[0].ty.fixed);
                try std.testing.expectEqual(.float32, spec.outputs[1].ty.fixed);
            } else {
                try std.testing.expectEqual(.int8, spec.inputs[0].ty.fixed);
                try std.testing.expectEqual(.float32, spec.inputs[1].ty.fixed);
            }
        }
        try std.testing.expectEqual(1, count);
    }
}

test "M5 PAIR1 zero-shuffle NAX INT8 loader matches decodePair and int8WeightScale bit-exact across all 21 rates and 32 lanes" {
    try std.testing.expect(!splitK(.int8, 512, 256));
    try std.testing.expect(!splitK(.int8, 513, 7168));
    try std.testing.expect(!splitK(.matrix, 30, 7168));
    try std.testing.expect(!splitK(.decode, 1, 7168));

    var words: [64]u16 = undefined;
    for (&words, 0..) |*v, i| v.* = @truncate((i + 37) * 0x9e37 +% 0x1357);
    for (rates) |n| {
        const w: u32 = n / 2;
        const raw = std.mem.sliceAsBytes(words[0..n]);
        const rate: format.Rate = .{ .n = n };
        const p = format.pair1Pair(rate).?;
        const scale = format.int8WeightScale(.{ .codebook = .pair1 }, rate).?;
        const inv_h: f16 = @bitCast(scale.inv_sw_h_bits);
        const bias_folded: f16 = 0.375;
        const bias_scaled: f16 = 1536.0;

        for (0..32) |lane| {
            const l: u32 = @intCast(lane);
            const b: u32 = (l >> 3) & 1;
            const group: u32 = ((l & 16) >> 1) + (l & 7);
            const j: u32 = group * 8 + b;
            const end: u32 = ((j + 7) * n) >> 3;
            const e2: u32 = ((j + 5) * n) >> 3;
            const off_last: u32 = (end - 1) >> 5;
            const off_prev: u32 = if (off_last != 0) off_last - 1 else w - 1;
            const off_prev2: u32 = if (off_prev != 0) off_prev - 1 else w - 1;
            const s: u6 = @intCast((0 -% end) & 31);
            const s2: u6 = @intCast((@as(u32, s) + w) & 31);
            const small: bool = (@as(u32, s) + w) < 32;
            const d: u5 = @intCast(end - e2);

            // Verify packed metadata fits bitfields without truncation.
            try std.testing.expect(off_last < 32 and off_prev < 32 and off_prev2 < 32 and w - 12 < 21);
            try std.testing.expect(d <= 16);

            const wl: u64 = std.mem.readInt(u32, raw[off_last * 4 ..][0..4], .little);
            const wp: u64 = std.mem.readInt(u32, raw[off_prev * 4 ..][0..4], .little);
            const lo: u32 = @truncate(((wp << 32) | wl) >> s);
            const w2: u64 = if (small) 0 else std.mem.readInt(u32, raw[off_prev2 * 4 ..][0..4], .little);
            const hi: u32 = @truncate((((if (small) wp else w2) << 32) | (if (small) wl else wp)) >> s2);

            const got_cws = [4]u16{
                @truncate(hi >> d),
                @truncate(hi),
                @truncate(lo >> d),
                @truncate(lo),
            };
            const want_cws = [4]u16{
                @truncate(pairWindow(words[0..n], j)),
                @truncate(pairWindow(words[0..n], j + 2)),
                @truncate(pairWindow(words[0..n], j + 4)),
                @truncate(pairWindow(words[0..n], j + 6)),
            };
            try std.testing.expectEqualSlices(u16, &want_cws, &got_cws);

            // Verify folded-4096 bias (0.375h) produces bit-identical int8 bytes vs *4096.h + 1536.h.
            for (got_cws) |cw| {
                const pair_bits = format.decodePair(cw, p);
                const prod = @as(u32, cw) *% p.mult;
                const rot_p = std.math.rotl(u32, prod, p.rot);
                const m0_v = prod & p.mask0;
                const m1_v = rot_p & p.mask1;
                const raw0: f16 = @as(f16, @bitCast(@as(u16, @truncate(m0_v)))) + @as(f16, @bitCast(@as(u16, @truncate(m0_v >> 16))));
                const raw1: f16 = @as(f16, @bitCast(@as(u16, @truncate(m1_v)))) + @as(f16, @bitCast(@as(u16, @truncate(m1_v >> 16))));
                for ([2]f16{ raw0, raw1 }, pair_bits) |raw_h, scaled_bits| {
                    const scaled_h: f16 = @bitCast(scaled_bits);
                    const q_folded: u16 = @bitCast(@mulAdd(f16, raw_h, inv_h, bias_folded));
                    const q_scaled: u16 = @bitCast(@mulAdd(f16, scaled_h, inv_h, bias_scaled));
                    try std.testing.expectEqual(@as(u8, @truncate(q_scaled)), @as(u8, @truncate(q_folded)));
                }
            }
        }
    }
}

test "M5 PAIR1 BM=64 TG and KPAR=4/8 INT8 NAX GPU parity across ragged counts 1..80 and rates 24..64" {
    try api.requireGpu();
    if (!@import("sushi_device").current().has(.matrix_g17)) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const k_dim: usize = 256;
    const n_dim: usize = 128;
    const max_rows: usize = 80;
    const tg_counts = [_]usize{ 1, 8, 9, 16, 17, 32, 48, 49, 64, 65, 80 };
    const kpar_counts = [_]usize{ 1, 7, 8, 9, 16 };

    const x_i8 = try alloc.alloc(i8, max_rows * k_dim);
    defer alloc.free(x_i8);
    const xs = try alloc.alloc(f32, max_rows * (k_dim / 128));
    defer alloc.free(xs);
    for (0..max_rows) |r| {
        for (0..k_dim) |c| {
            const val: i32 = @as(i32, @intCast((r * 29 + c * 17) % 121)) - 60;
            x_i8[r * k_dim + c] = @intCast(val);
        }
        // Include a negative (2^64-lifted tiny-block) scale on row 0 block 1 to verify tiny-block accuracy.
        xs[r * 2 + 0] = 0.0125 + @as(f32, @floatFromInt(r % 7)) * 0.002;
        xs[r * 2 + 1] = if (r == 0) -0.005 else (0.01 + @as(f32, @floatFromInt(r % 5)) * 0.003);
    }
    const x_arr = try api.newData(x_i8.ptr, &.{ max_rows, k_dim }, .int8);
    defer api.free(x_arr);
    const xs_arr = try api.newData(xs.ptr, &.{ max_rows, k_dim / 128 }, .float32);
    defer api.free(xs_arr);

    var order_data: [max_rows]u32 = undefined;
    for (0..max_rows) |r| order_data[r] = @intCast(max_rows - 1 - r);
    const order_arr = try api.newData(&order_data, &.{max_rows}, .uint32);
    defer api.free(order_arr);

    var perm: [256]usize = undefined;
    format.tensorCorePerm(&perm);

    const k_tg_up = try kernel(projectSpec(.int8, false));
    const k_tg_dn = try kernel(projectSpec(.int8, true));
    const k_kp_up = try kernel(single_up);
    const k_kp_dn = try kernel(single_down);

    const dense_q = try alloc.alloc(f32, k_dim * n_dim);
    defer alloc.free(dense_q);
    const want_all = try alloc.alloc(f32, max_rows * n_dim);
    defer alloc.free(want_all);
    const desc_data = try alloc.alloc(u32, max_rows * 4);
    defer alloc.free(desc_data);

    for (rates) |rate| {
        const w_words = rate / 2;
        const scale = format.int8WeightScale(.{ .codebook = .pair1 }, .{ .n = rate }).?;
        const inv_h: f16 = @bitCast(scale.inv_sw_h_bits);
        const sw: f32 = 1.0 / @as(f32, @floatCast(inv_h));
        const tiles_total = (n_dim / 16) * (k_dim / 16);
        const trellis_data = try alloc.alloc(u16, tiles_total * rate);
        defer alloc.free(trellis_data);
        for (trellis_data, 0..) |*v, i| v.* = @truncate((i + rate * 11) * 0x17bd +% 0x3c5a);
        const trellis_arr = try api.newData(trellis_data.ptr, &.{@intCast(trellis_data.len)}, .uint16);
        defer api.free(trellis_arr);

        // Reference quantized weights matching NAX int8 quantization.
        for (0..n_dim / 16) |o| {
            for (0..k_dim / 16) |ki| {
                const start = ((o / 2 * (k_dim / 16) + ki) * 2 + o % 2) * rate;
                var tile: [256]u16 = undefined;
                for (0..128) |j| {
                    const pair = decodePair(trellis_data[start..][0..rate], j);
                    for (pair, 0..) |w_bits, i| tile[perm[2 * j + i]] = w_bits;
                }
                for (tile, 0..) |w_bits, p_idx| {
                    const w_h: f16 = @bitCast(w_bits);
                    const q_bits: u16 = @bitCast(@mulAdd(f16, w_h, inv_h, @as(f16, 1536.0)));
                    const q_i8: i8 = @bitCast(@as(u8, @truncate(q_bits)));
                    dense_q[(ki * 16 + p_idx / 16) * n_dim + (o * 16 + p_idx % 16)] = @as(f32, @floatFromInt(q_i8));
                }
            }
        }

        for (0..max_rows) |r| {
            const out_row = want_all[r * n_dim ..][0..n_dim];
            @memset(out_row, 0);
            for (0..k_dim / 128) |kb| {
                const s_raw = xs[r * 2 + kb];
                const eff_s = if (s_raw < 0) (-s_raw) * @as(f32, 0x1p-64) else s_raw;
                for (0..128) |dk| {
                    const ki = kb * 128 + dk;
                    const xv: f32 = @floatFromInt(x_i8[r * k_dim + ki]);
                    const d_row = dense_q[ki * n_dim ..][0..n_dim];
                    for (out_row, d_row) |*dst, dv| dst.* += xv * dv * eff_s;
                }
            }
            for (out_row) |*dst| dst.* *= sw;
        }

        const packed_desc: u32 = w_words - 1;
        for (0..max_rows) |r| {
            desc_data[r * 4 + 0] = @intCast(n_dim);
            desc_data[r * 4 + 1] = 0;
            desc_data[r * 4 + 2] = packed_desc;
            desc_data[r * 4 + 3] = packed_desc;
        }
        const desc_arr = try api.newData(desc_data.ptr, &.{ max_rows, 4 }, .uint32);
        defer api.free(desc_arr);

        // Verify BM=64 TG kernel (up + down, grid_yx=1) across ragged window counts 1..80.
        for (tg_counts) |cnt| {
            const nwin: usize = (cnt + 63) / 64;
            var win_data: [6]u32 = @splat(0);
            for (0..nwin) |wi| {
                win_data[wi * 3 + 0] = 0;
                win_data[wi * 3 + 1] = @intCast(wi * 64);
                win_data[wi * 3 + 2] = @intCast(@min(@as(usize, 64), cnt - wi * 64));
            }
            const win_arr = try api.newData(&win_data, &.{ @intCast(nwin), 3 }, .uint32);
            defer api.free(win_arr);

            inline for (.{ false, true }) |down| {
                if (down and n_dim != k_dim) continue;
                var cfg: api.KernelConfig = .{
                    .grid = .{ @intCast(nwin * 128), @intCast(n_dim / 32), 1 },
                    .group = .{ 128, 1, 1 },
                };
                try cfg.addTemplate("DOWN", .{ .boolean = down });
                try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
                const out = try api.launch1(if (down) k_tg_dn else k_tg_up, &.{ x_arr, xs_arr, trellis_arr, desc_arr, order_arr, win_arr }, &cfg);
                defer api.free(out);
                const got = try api.data(f32, out);
                for (0..cnt) |r| {
                    const out_r = if (down) order_data[r] else r;
                    for (want_all[r * n_dim ..][0..n_dim], got[out_r * n_dim ..][0..n_dim]) |want, actual| {
                        try std.testing.expect(std.math.isFinite(actual));
                        try std.testing.expectApproxEqAbs(want, actual, 1e-3 * @max(@as(f32, 1.0), @abs(want)));
                    }
                }
            }
        }

        // Verify KPAR=4 (single_up) and KPAR=8 (single_down, H=k_dim) across counts 1..16.
        for (0..max_rows) |r| desc_data[r * 4 + 0] = @intCast(k_dim);
        const desc_dn_arr = try api.newData(desc_data.ptr, &.{ max_rows, 4 }, .uint32);
        defer api.free(desc_dn_arr);
        for (kpar_counts) |cnt| {
            const win_data = [_]u32{ 0, 0, @intCast(cnt) };
            const win_arr = try api.newData(&win_data, &.{ 1, 3 }, .uint32);
            defer api.free(win_arr);
            inline for (.{ false, true }) |down| {
                const grp: c_int = if (down) 256 else 128;
                var cfg: api.KernelConfig = .{
                    .grid = .{ @as(c_int, @intCast(n_dim / 32)) * grp, 1, 1 },
                    .group = .{ grp, 1, 1 },
                };
                try cfg.addTemplate("DOWN", .{ .boolean = down });
                try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
                const out = try api.launch1(
                    if (down) k_kp_dn else k_kp_up,
                    &.{ x_arr, xs_arr, trellis_arr, if (down) desc_dn_arr else desc_arr, order_arr, win_arr },
                    &cfg,
                );
                defer api.free(out);
                const got = try api.data(f32, out);
                for (0..cnt) |r| {
                    const out_r = if (down) order_data[r] else r;
                    for (want_all[r * n_dim ..][0..n_dim], got[out_r * n_dim ..][0..n_dim]) |want, actual| {
                        try std.testing.expect(std.math.isFinite(actual));
                        try std.testing.expectApproxEqAbs(want, actual, 1e-3 * @max(@as(f32, 1.0), @abs(want)));
                    }
                }
            }
        }
        // Also verify BM=64 TG DOWN=true (H=k_dim) on cnt=80 (two windows: 64 + 16).
        {
            const win_data = [_]u32{ 0, 0, 64, 0, 64, 16 };
            const win_arr = try api.newData(&win_data, &.{ 2, 3 }, .uint32);
            defer api.free(win_arr);
            var cfg: api.KernelConfig = .{
                .grid = .{ 2 * 128, @intCast(n_dim / 32), 1 },
                .group = .{ 128, 1, 1 },
            };
            try cfg.addTemplate("DOWN", .{ .boolean = true });
            try cfg.addOutput(&.{ max_rows, n_dim }, .float32);
            const out = try api.launch1(k_tg_dn, &.{ x_arr, xs_arr, trellis_arr, desc_dn_arr, order_arr, win_arr }, &cfg);
            defer api.free(out);
            const got = try api.data(f32, out);
            for (0..max_rows) |r| {
                const out_r = order_data[r];
                for (want_all[r * n_dim ..][0..n_dim], got[out_r * n_dim ..][0..n_dim]) |want, actual| {
                    try std.testing.expect(std.math.isFinite(actual));
                    try std.testing.expectApproxEqAbs(want, actual, 1e-3 * @max(@as(f32, 1.0), @abs(want)));
                }
            }
        }
    }
}
