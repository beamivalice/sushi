//! Shortcut router and two-matrix expert bank. Projection weights use [out,in],
//! packed weights [expert,out,in/2], scales [expert,out,in/32].
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const mxfp4_nax = @import("mistral5_mxfp4_nax.zig");
const input = mlp.input;
const output = mlp.output;

pub const max_experts: c_int = 512;
pub const max_top_k: u32 = 16;
pub const max_latent_dim: c_int = 2048;

pub const RouteOpts = struct {
    /// true for Nano (`keys = sigmoid(logits) + bias`), false for Flash (`keys = logits + bias`).
    bias_on_score: bool = true,
    routed_scale: f32 = 3.16,
    top_k: u32 = 10,
    clamp_scale: f32 = 16.0,
};

const lossless = @import("mistral5_lossless_kernels.zig");

const gate_header =
    \\inline float m5g_dot8_w(uint4 x,float4 lo,float4 hi){
    \\    return dot(float4(as_type<bfloat4>(x.xy)),lo)+dot(float4(as_type<bfloat4>(x.zw)),hi);
    \\}
    \\inline float m5g_dot8(uint4 x,uint4 w){
    \\    return m5g_dot8_w(x,float4(as_type<bfloat4>(w.xy)),float4(as_type<bfloat4>(w.zw)));
    \\}
    \\inline float m5g_dot8_bf(const device bfloat16_t* x,const device bfloat16_t* w){
    \\    return dot(float4(x[0],x[1],x[2],x[3]),float4(w[0],w[1],w[2],w[3]))
    \\         + dot(float4(x[4],x[5],x[6],x[7]),float4(w[4],w[5],w[6],w[7]));
    \\}
    \\inline float m5g_dot4_bf(const device bfloat16_t* x,const device bfloat16_t* w){
    \\    return dot(float4(x[0],x[1],x[2],x[3]),float4(w[0],w[1],w[2],w[3]));
    \\}
    \\inline half4 m5g_clamp_bf4(bfloat4 v){
    \\    return half4(clamp(float4(v),float4(-65504.0f),float4(65504.0f)));
    \\}
    \\inline void m5g_store8(threadgroup half* dst,uint4 v){
    \\    *reinterpret_cast<threadgroup half4*>(dst)=m5g_clamp_bf4(as_type<bfloat4>(v.xy));
    \\    *reinterpret_cast<threadgroup half4*>(dst+4)=m5g_clamp_bf4(as_type<bfloat4>(v.zw));
    \\}
    \\inline void m5g_zero8(threadgroup half* dst){
    \\    *reinterpret_cast<threadgroup half4*>(dst)=half4(0);
    \\    *reinterpret_cast<threadgroup half4*>(dst+4)=half4(0);
    \\}
    \\inline __attribute__((always_inline)) float m5g_dot_row_expert(const device bfloat16_t* x_base,const device bfloat16_t* g_row,uint K,uint lane,bool n_eq_1){
    \\    float a0=0.f;
    \\    if(!(K&7u)) {
    \\        const bool aligned16=(((reinterpret_cast<size_t>(x_base)|reinterpret_cast<size_t>(g_row))&15u)==0u);
    \\        if(aligned16) {
    \\            if(n_eq_1) {
    \\                float acc0=0.f, acc1=0.f;
    \\                uint k=lane*8u;
    \\                for(;k+256u<K;k+=512u) {
    \\                    uint4 w0=*reinterpret_cast<const device uint4*>(g_row+k), x0=*reinterpret_cast<const device uint4*>(x_base+k);
    \\                    uint4 w1=*reinterpret_cast<const device uint4*>(g_row+k+256u), x1=*reinterpret_cast<const device uint4*>(x_base+k+256u);
    \\                    acc0+=m5g_dot8(x0,w0);
    \\                    acc1+=m5g_dot8(x1,w1);
    \\                }
    \\                for(;k<K;k+=256u)
    \\                    acc0+=m5g_dot8(*reinterpret_cast<const device uint4*>(x_base+k),*reinterpret_cast<const device uint4*>(g_row+k));
    \\                return simd_sum(acc0+acc1);
    \\            }
    \\            for(uint k=lane*8u;k<K;k+=256u)
    \\                a0+=m5g_dot8(*reinterpret_cast<const device uint4*>(x_base+k),*reinterpret_cast<const device uint4*>(g_row+k));
    \\        } else {
    \\            if(n_eq_1) {
    \\                float acc0=0.f, acc1=0.f;
    \\                uint k=lane*8u;
    \\                for(;k+256u<K;k+=512u) {
    \\                    acc0+=m5g_dot8_bf(x_base+k,g_row+k);
    \\                    acc1+=m5g_dot8_bf(x_base+k+256u,g_row+k+256u);
    \\                }
    \\                for(;k<K;k+=256u)
    \\                    acc0+=m5g_dot8_bf(x_base+k,g_row+k);
    \\                return simd_sum(acc0+acc1);
    \\            }
    \\            for(uint k=lane*8u;k<K;k+=256u)
    \\                a0+=m5g_dot8_bf(x_base+k,g_row+k);
    \\        }
    \\    } else {
    \\        const bool aligned8=(((reinterpret_cast<size_t>(x_base)|reinterpret_cast<size_t>(g_row))&7u)==0u);
    \\        if(aligned8) {
    \\            for(uint k=lane*4u;k<K;k+=128u)
    \\                a0+=dot(float4(*reinterpret_cast<const device bfloat4*>(x_base+k)),float4(*reinterpret_cast<const device bfloat4*>(g_row+k)));
    \\        } else {
    \\            for(uint k=lane*4u;k<K;k+=128u)
    \\                a0+=m5g_dot4_bf(x_base+k,g_row+k);
    \\        }
    \\    }
    \\    return simd_sum(a0);
    \\}
;

const router_header =
    \\#if __METAL_VERSION__ >= 320
    \\inline __attribute__((always_inline)) float m5_coh_read_f32(const device float* p,size_t i){
    \\    return as_type<float>(((const device coherent(device) uint*)p)[i]);
    \\}
    \\inline __attribute__((always_inline)) void m5_coh_write_f32(device float* p,size_t i,float v){
    \\    ((device coherent(device) uint*)p)[i]=as_type<uint>(v);
    \\}
    \\#else
    \\inline __attribute__((always_inline)) float m5_coh_read_f32(const device float* p,size_t i){
    \\    return as_type<float>(metal::atomic_load_explicit((device metal::atomic_uint*)((const device uint*)p+i),metal::memory_order_relaxed));
    \\}
    \\inline __attribute__((always_inline)) void m5_coh_write_f32(device float* p,size_t i,float v){
    \\    metal::atomic_store_explicit((device metal::atomic_uint*)((device uint*)p+i),as_type<uint>(v),metal::memory_order_relaxed);
    \\}
    \\#endif
    \\template<uint NKEYS,bool VEC128,bool COHERENT>
    \\inline __attribute__((always_inline)) void m5_route_row_impl(const device float* row_l,const device float* bias,
    \\    device uint* ids_out,device float* weights_out,uint n,uint topk,
    \\    float routed_scale,bool bias_on_logits,uint lane){
    \\    float keys[NKEYS];
    \\    if(VEC128) {
    \\        // Coalesced float4 loads (1x..4x 16B per lane) + hardware fast::exp for 128/256/512 experts.
    \\        #pragma unroll
    \\        for(uint g=0;g<NKEYS/4u;g++) {
    \\            uint e=g*128u+lane*4u;
    \\            float4 v=COHERENT
    \\                ? float4(m5_coh_read_f32(row_l,e),m5_coh_read_f32(row_l,e+1u),m5_coh_read_f32(row_l,e+2u),m5_coh_read_f32(row_l,e+3u))
    \\                : *reinterpret_cast<const device float4*>(row_l+e);
    \\            float4 b=*reinterpret_cast<const device float4*>(bias+e);
    \\            float4 k=bias_on_logits ? (v+b) : (1.f/(1.f+exp(-v))+b);
    \\            #pragma unroll
    \\            for(uint c=0;c<4u;c++) keys[g*4u+c]=isnan(k[c])?INFINITY:k[c];
    \\        }
    \\    } else {
    \\        #pragma unroll
    \\        for(uint i=0;i<NKEYS;i++) {
    \\            uint e=i*32u+lane;
    \\            float v=e<n?(COHERENT?m5_coh_read_f32(row_l,e):row_l[e]):0.f;
    \\            float key=e<n?(bias_on_logits?v:1.f/(1.f+exp(-v)))+bias[e]:-INFINITY;
    \\            keys[i]=isnan(key)?INFINITY:key;
    \\        }
    \\    }
    \\    uint selected=0u, used=0u;
    \\    for(uint k=0;k<topk;k++) {
    \\        float best=-INFINITY;
    \\        uint best_i=NKEYS;
    \\        #pragma unroll
    \\        for(uint i=0;i<NKEYS;i++) {
    \\            float v=keys[i];
    \\            bool avail=!(used&(1u<<i));
    \\            if(avail && (best_i==NKEYS || v>best)) {
    \\                best=v;
    \\                best_i=i;
    \\            }
    \\        }
    \\        float peak=simd_max(best);
    \\        uint my_e=best_i<NKEYS ? (VEC128 ? ((best_i>>2)*128u+lane*4u+(best_i&3u)) : (best_i*32u+lane)) : n;
    \\        uint winner=simd_min((best_i<NKEYS && best==peak) ? my_e : n);
    \\        if(my_e==winner) used|=1u<<best_i;
    \\        if(lane==k) selected=winner;
    \\    }
    \\    // One lane per rank. Preserve the serial normalization order with precise::exp on topk only.
    \\    float lv=lane<topk ? (COHERENT?m5_coh_read_f32(row_l,selected):row_l[selected]) : 0.f;
    \\    float score=lane<topk ? 1.f/(1.f+precise::exp(-lv)) : 0.f;
    \\    float sum=0.f;
    \\    for(uint k=0;k<topk;k++) sum+=simd_shuffle(score,ushort(k));
    \\    if(lane<topk) {
    \\        ids_out[lane]=selected;
    \\        weights_out[lane]=sum>0.f ? (score/sum*routed_scale) : 0.f;
    \\    }
    \\}
    \\template<bool COHERENT=false>
    \\inline __attribute__((always_inline)) void m5_route_row(const device float* row_l,const device float* bias,
    \\    device uint* ids_out,device float* weights_out,uint n,uint topk,
    \\    float routed_scale,bool bias_on_logits,uint lane){
    \\    if(n==512u) m5_route_row_impl<16u,true,COHERENT>(row_l,bias,ids_out,weights_out,512u,topk,routed_scale,bias_on_logits,lane);
    \\    else if(n==256u) m5_route_row_impl<8u,true,COHERENT>(row_l,bias,ids_out,weights_out,256u,topk,routed_scale,bias_on_logits,lane);
    \\    else if(n==128u) m5_route_row_impl<4u,true,COHERENT>(row_l,bias,ids_out,weights_out,128u,topk,routed_scale,bias_on_logits,lane);
    \\    else m5_route_row_impl<16u,false,COHERENT>(row_l,bias,ids_out,weights_out,n,topk,routed_scale,bias_on_logits,lane);
    \\}
;

// One expert per TG. Split rows across SIMD groups so each lane keeps its
// K accumulation order and needs at most two scalar accumulators.
pub const gate_source =
    \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    \\uint e=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y*8u;
    \\uint n=min(8u,uint(shortcut_shape[0])-t), E=gate_shape[0], K=gate_shape[1];
    \\if(sg>=n) return;
    \\const device bfloat16_t* g_row=gate+size_t(e)*K;
    \\const device bfloat16_t* x_base=shortcut+size_t(t+sg)*K;
    \\float a0=0.f, a1=0.f;
    \\bool second=sg+4u<n;
    \\if(!(K&7u)) {
    \\    const bool aligned16=(((reinterpret_cast<size_t>(x_base)|reinterpret_cast<size_t>(g_row))&15u)==0u);
    \\    if(aligned16) {
    \\        if(n==1u) {
    \\            float acc0=0.f, acc1=0.f;
    \\            uint k=lane*8u;
    \\            for(;k+256u<K;k+=512u) {
    \\                uint4 w0=*reinterpret_cast<const device uint4*>(g_row+k), x0=*reinterpret_cast<const device uint4*>(x_base+k);
    \\                uint4 w1=*reinterpret_cast<const device uint4*>(g_row+k+256u), x1=*reinterpret_cast<const device uint4*>(x_base+k+256u);
    \\                acc0+=m5g_dot8(x0,w0);
    \\                acc1+=m5g_dot8(x1,w1);
    \\            }
    \\            for(;k<K;k+=256u)
    \\                acc0+=m5g_dot8(*reinterpret_cast<const device uint4*>(x_base+k),*reinterpret_cast<const device uint4*>(g_row+k));
    \\            float y=simd_sum(acc0+acc1);
    \\            if(!lane) logits[size_t(t)*E+e]=y;
    \\            return;
    \\        }
    \\        for(uint k=lane*8u;k<K;k+=256u) {
    \\            uint4 w=*reinterpret_cast<const device uint4*>(g_row+k);
    \\            float4 lo=float4(as_type<bfloat4>(w.xy)), hi=float4(as_type<bfloat4>(w.zw));
    \\            a0+=m5g_dot8_w(*reinterpret_cast<const device uint4*>(x_base+k),lo,hi);
    \\            if(second) a1+=m5g_dot8_w(*reinterpret_cast<const device uint4*>(x_base+size_t(4u)*K+k),lo,hi);
    \\        }
    \\    } else {
    \\        if(n==1u) {
    \\            float acc0=0.f, acc1=0.f;
    \\            uint k=lane*8u;
    \\            for(;k+256u<K;k+=512u) {
    \\                acc0+=m5g_dot8_bf(x_base+k,g_row+k);
    \\                acc1+=m5g_dot8_bf(x_base+k+256u,g_row+k+256u);
    \\            }
    \\            for(;k<K;k+=256u)
    \\                acc0+=m5g_dot8_bf(x_base+k,g_row+k);
    \\            float y=simd_sum(acc0+acc1);
    \\            if(!lane) logits[size_t(t)*E+e]=y;
    \\            return;
    \\        }
    \\        for(uint k=lane*8u;k<K;k+=256u) {
    \\            const device bfloat16_t* gp=g_row+k;
    \\            a0+=m5g_dot8_bf(x_base+k,gp);
    \\            if(second) a1+=m5g_dot8_bf(x_base+size_t(4u)*K+k,gp);
    \\        }
    \\    }
    \\} else {
    \\    const bool aligned8=(((reinterpret_cast<size_t>(x_base)|reinterpret_cast<size_t>(g_row))&7u)==0u);
    \\    if(aligned8) {
    \\        for(uint k=lane*4u;k<K;k+=128u) {
    \\            float4 w=float4(*reinterpret_cast<const device bfloat4*>(g_row+k));
    \\            a0+=dot(float4(*reinterpret_cast<const device bfloat4*>(x_base+k)),w);
    \\            if(second) a1+=dot(float4(*reinterpret_cast<const device bfloat4*>(x_base+size_t(4u)*K+k)),w);
    \\        }
    \\    } else {
    \\        for(uint k=lane*4u;k<K;k+=128u) {
    \\            const device bfloat16_t* gp=g_row+k;
    \\            a0+=m5g_dot4_bf(x_base+k,gp);
    \\            if(second) a1+=m5g_dot4_bf(x_base+size_t(4u)*K+k,gp);
    \\        }
    \\    }
    \\}
    \\float y=simd_sum(a0);
    \\if(!lane) logits[size_t(t+sg)*E+e]=y;
    \\if(second) {
    \\    y=simd_sum(a1);
    \\    if(!lane) logits[size_t(t+sg+4u)*E+e]=y;
    \\}
;

pub const gate_mma_source =
    \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    \\uint T=shortcut_shape[0], E=gate_shape[0], K=gate_shape[1];
    \\uint t=threadgroup_position_in_grid.y*64, e=threadgroup_position_in_grid.x*64;
    \\uint tid=sg*32+lane, row=tid/4, col=(tid%4)*8;
    \\uint arow=min(t+row,T-1), brow=min(e+row,E-1);
    \\alignas(16) threadgroup half A_s[64][40], B_s[64][40];
    \\uint r0=(sg/2)*16, c0=(sg%2)*32;
    \\simdgroup_float8x8 acc[2][4];
    \\#pragma unroll
    \\for(uint i=0;i<2;i++)
    \\    #pragma unroll
    \\    for(uint j=0;j<4;j++) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    \\const bool vec8=!(K&7);
    \\for(uint k=0;k<K;k+=32) {
    \\    if(k) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(vec8) {
    \\        if(k+col<K) {
    \\            uint4 a=*reinterpret_cast<const device uint4*>(shortcut+size_t(arow)*K+k+col);
    \\            uint4 b=*reinterpret_cast<const device uint4*>(gate+size_t(brow)*K+k+col);
    \\            m5g_store8(&A_s[row][col],a);
    \\            m5g_store8(&B_s[row][col],b);
    \\        } else {
    \\            m5g_zero8(&A_s[row][col]);
    \\            m5g_zero8(&B_s[row][col]);
    \\        }
    \\    } else {
    \\        #pragma unroll
    \\        for(uint s=0;s<8;s+=4) {
    \\            uint kc=k+col+s;
    \\            *reinterpret_cast<threadgroup half4*>(&A_s[row][col+s])=kc<K ?
    \\                m5g_clamp_bf4(*reinterpret_cast<const device bfloat4*>(shortcut+size_t(arow)*K+kc)):half4(0);
    \\            *reinterpret_cast<threadgroup half4*>(&B_s[row][col+s])=kc<K ?
    \\                m5g_clamp_bf4(*reinterpret_cast<const device bfloat4*>(gate+size_t(brow)*K+kc)):half4(0);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma unroll
    \\    for(uint d=0;d<32;d+=8) {
    \\        simdgroup_matrix<half,8,8> a[2], b[4];
    \\        #pragma unroll
    \\        for(uint i=0;i<2;i++) simdgroup_load(a[i],&A_s[r0+i*8][d],40);
    \\        #pragma unroll
    \\        for(uint j=0;j<4;j++) simdgroup_load(b[j],&B_s[c0+j*8][d],40,ulong2(0),true);
    \\        #pragma unroll
    \\        for(uint i=0;i<2;i++)
    \\            #pragma unroll
    \\            for(uint j=0;j<4;j++) simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
    \\    }
    \\}
    \\// Write directly from SIMD matrix lanes (no C_s TG buffer or epilogue barrier).
    \\uint fr=((lane>>2)&4)+((lane>>1)&3), fc=((lane>>1)&4)+2*(lane&1);
    \\#pragma unroll
    \\for(uint i=0;i<2;i++) {
    \\    uint rr=t+r0+i*8+fr;
    \\    if(rr>=T) continue;
    \\    device float* o=logits+size_t(rr)*E;
    \\    #pragma unroll
    \\    for(uint j=0;j<4;j++) {
    \\        uint cc=e+c0+j*8+fc;
    \\        auto te=acc[i][j].thread_elements();
    \\        if(cc<E) o[cc]=te[0];
    \\        if(cc+1u<E) o[cc+1u]=te[1];
    \\    }
    \\}
;

pub const router_source =
    \\uint lane=thread_index_in_simdgroup, t=threadgroup_position_in_grid.y;
    \\uint n=uint(NUM_EXPERTS), topk=uint(TOPK);
    \\m5_route_row(logits+size_t(t)*n,bias,ids+size_t(t)*topk,weights+size_t(t)*topk,
    \\    n,topk,as_type<float>(ROUTED_SCALE),BIAS_ON_LOGITS,lane);
;

// Bit-exact fused gate_logits + router for T*E <= (counter_page_words - counter_words).
// Uses the engine's self-resetting counter page: all expert-chunk TGs compute logits in the
// exact same lane/K reduction order as `sushi_m5_gate_logits`, write to ctr+CTR scratch,
// count into ctr[ty], and the last TG runs `m5_route_row` for every row in tile `ty`.
pub const gate_router_source =
    \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    \\uint ty=threadgroup_position_in_grid.y;
    \\uint t=ty*8u, T=uint(shortcut_shape[0]), E=uint(NUM_EXPERTS), K=uint(gate_shape[1]);
    \\uint n=min(8u,T-t), topk=uint(TOPK);
    \\uint e_per_tg=uint(EXPERTS_PER_TG);
    \\uint e_base=threadgroup_position_in_grid.x*e_per_tg;
    \\uint num_tgs=(E+e_per_tg-1u)/e_per_tg;
    \\device float* scratch=reinterpret_cast<device float*>(ctr+uint(CTR));
    \\threadgroup uint is_last_s;
    \\bool second=(sg+4u<n);
    \\if(sg<n) {
    \\    const device bfloat16_t* x_base=shortcut+size_t(t+sg)*K;
    \\    const device bfloat16_t* g0=gate+size_t(e_base)*K;
    \\    const bool fast2=(e_per_tg==2u) && (e_base+1u<E) && !(K&7u) &&
    \\        (((reinterpret_cast<size_t>(x_base)|reinterpret_cast<size_t>(g0))&15u)==0u);
    \\    if(fast2) {
    \\        const device bfloat16_t* g1=g0+K;
    \\        if(n==1u) {
    \\            float acc0_0=0.f, acc1_0=0.f, acc0_1=0.f, acc1_1=0.f;
    \\            uint k=lane*8u;
    \\            for(;k+256u<K;k+=512u) {
    \\                uint4 x0=*reinterpret_cast<const device uint4*>(x_base+k);
    \\                uint4 x1=*reinterpret_cast<const device uint4*>(x_base+k+256u);
    \\                uint4 w00=*reinterpret_cast<const device uint4*>(g0+k);
    \\                uint4 w10=*reinterpret_cast<const device uint4*>(g1+k);
    \\                uint4 w01=*reinterpret_cast<const device uint4*>(g0+k+256u);
    \\                uint4 w11=*reinterpret_cast<const device uint4*>(g1+k+256u);
    \\                acc0_0+=m5g_dot8(x0,w00);
    \\                acc0_1+=m5g_dot8(x0,w10);
    \\                acc1_0+=m5g_dot8(x1,w01);
    \\                acc1_1+=m5g_dot8(x1,w11);
    \\            }
    \\            for(;k<K;k+=256u) {
    \\                uint4 x0=*reinterpret_cast<const device uint4*>(x_base+k);
    \\                acc0_0+=m5g_dot8(x0,*reinterpret_cast<const device uint4*>(g0+k));
    \\                acc0_1+=m5g_dot8(x0,*reinterpret_cast<const device uint4*>(g1+k));
    \\            }
    \\            float y0=simd_sum(acc0_0+acc1_0);
    \\            float y1=simd_sum(acc0_1+acc1_1);
    \\            if(!lane) {
    \\                m5_coh_write_f32(scratch,size_t(t)*E+e_base,y0);
    \\                m5_coh_write_f32(scratch,size_t(t)*E+e_base+1u,y1);
    \\            }
    \\        } else {
    \\            float a0_0=0.f, a1_0=0.f, a0_1=0.f, a1_1=0.f;
    \\            for(uint k=lane*8u;k<K;k+=256u) {
    \\                uint4 x0=*reinterpret_cast<const device uint4*>(x_base+k);
    \\                uint4 w0=*reinterpret_cast<const device uint4*>(g0+k);
    \\                uint4 w1=*reinterpret_cast<const device uint4*>(g1+k);
    \\                a0_0+=m5g_dot8(x0,w0);
    \\                a0_1+=m5g_dot8(x0,w1);
    \\                if(second) {
    \\                    uint4 x1=*reinterpret_cast<const device uint4*>(x_base+size_t(4u)*K+k);
    \\                    a1_0+=m5g_dot8(x1,w0);
    \\                    a1_1+=m5g_dot8(x1,w1);
    \\                }
    \\            }
    \\            float y0=simd_sum(a0_0), y1=simd_sum(a0_1);
    \\            if(!lane) {
    \\                m5_coh_write_f32(scratch,size_t(t+sg)*E+e_base,y0);
    \\                m5_coh_write_f32(scratch,size_t(t+sg)*E+e_base+1u,y1);
    \\            }
    \\            if(second) {
    \\                y0=simd_sum(a1_0);
    \\                y1=simd_sum(a1_1);
    \\                if(!lane) {
    \\                    m5_coh_write_f32(scratch,size_t(t+sg+4u)*E+e_base,y0);
    \\                    m5_coh_write_f32(scratch,size_t(t+sg+4u)*E+e_base+1u,y1);
    \\                }
    \\            }
    \\        }
    \\    } else {
    \\        for(uint eo=0u;eo<e_per_tg;eo++) {
    \\            uint e=e_base+eo;
    \\            if(e>=E) break;
    \\            const device bfloat16_t* g_row=gate+size_t(e)*K;
    \\            float y=m5g_dot_row_expert(x_base,g_row,K,lane,n==1u);
    \\            if(!lane) m5_coh_write_f32(scratch,size_t(t+sg)*E+e,y);
    \\            if(second) {
    \\                float y1=m5g_dot_row_expert(x_base+size_t(4u)*K,g_row,K,lane,false);
    \\                if(!lane) m5_coh_write_f32(scratch,size_t(t+sg+4u)*E+e,y1);
    \\            }
    \\        }
    \\    }
    \\}
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device,metal::memory_order_seq_cst,metal::thread_scope_device);
    \\threadgroup_barrier(mem_flags::mem_device|mem_flags::mem_threadgroup);
    \\if(sg==0u && lane==0u) {
    \\    uint prev=metal::atomic_fetch_add_explicit((device metal::atomic_uint*)ctr+ty,1u,metal::memory_order_relaxed);
    \\    uint last=(prev+1u==num_tgs)?1u:0u;
    \\    is_last_s=last;
    \\    if(last!=0u) metal::atomic_store_explicit((device metal::atomic_uint*)ctr+ty,0u,metal::memory_order_relaxed);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(!is_last_s || sg>=n) return;
    \\metal::atomic_thread_fence(metal::mem_flags::mem_device,metal::memory_order_seq_cst,metal::thread_scope_device);
    \\m5_route_row<true>(scratch+size_t(t+sg)*E,bias,ids+size_t(t+sg)*topk,weights+size_t(t+sg)*topk,
    \\    E,topk,as_type<float>(ROUTED_SCALE),BIAS_ON_LOGITS,lane);
    \\if(second) {
    \\    m5_route_row<true>(scratch+size_t(t+sg+4u)*E,bias,ids+size_t(t+sg+4u)*topk,weights+size_t(t+sg+4u)*topk,
    \\        E,topk,as_type<float>(ROUTED_SCALE),BIAS_ON_LOGITS,lane);
    \\}
;

pub const expert_source =
    \\uint lane=thread_index_in_simdgroup,col=2*threadgroup_position_in_grid.x;
    \\uint slot=threadgroup_position_in_grid.y;
    \\uint K=x_shape[1],N=w_shape[1],blocks=K/32;
    \\bool fuse=UP;
    \\size_t base=size_t(ids[slot])*N;
    \\size_t bank=base*(K/2);
    \\size_t a=size_t(fuse?slot/uint(TOPK):slot)*K;
    \\size_t dst=size_t(slot)*N;
++ "\n" ++ lossless.decodeBody("exponent[c]=scales[(base+row)*blocks+b+lane];");

// GPUs without NAX. Each lane reads eight codes of a row per 256-column step and keeps one FP32
// sum per pair, so a pair's bits depend on neither the batch nor the rows a SIMD group takes:
// the short up rows run eight to a group and four groups a threadgroup one pair at a time, the
// down rows four to a group and two groups a threadgroup, as the sorted variant walks each
// expert window in runs of 8, 4, 2 or 1 pairs over the same rows.
const qmv_header = lossless.fp4_header ++ "\n" ++
    \\inline float4 m5q_fp4(uint w){
    \\    ushort4 c=ushort4(w,w>>4,w>>8,w>>12)&ushort4(15);
    \\    return float4(as_type<half4>(((c&ushort4(7))<<9)|((c&ushort4(8))<<12)))*16384.f;
    \\}
    \\inline float m5q_dot(uint w,float4 a,float4 b){
    \\    return dot(m5q_fp4(w),a)+dot(m5q_fp4(w>>16),b);
    \\}
    \\inline float m5q_scale(uchar e){
    \\    return (e==255u)?NAN:as_type<float>(e?uint(e)<<23:0x00400000u);
    \\}
    \\template<uint SB,uint R>
    \\inline void m5q_rows(const device float* x,const device uchar* w,const device uchar* scales,device float* out,
    \\    thread const uint* slot,size_t e,uint row,uint K,uint N,uint lane,uint topk,bool up,float limit){
    \\    static_assert(SB*R<=32,"one lane stores each sum");
    \\    uint kb=K/2,kg=K/32;
    \\    const device uint* wr=reinterpret_cast<const device uint*>(w+(e*N+row)*kb)+lane;
    \\    const device uchar* sr=scales+(e*N+row)*kg+lane/4;
    \\    float acc[SB][R]={};
    \\    for(uint k=0;k<K;k+=256){
    \\        float4 a[SB],b[SB];
    \\        #pragma unroll
    \\        for(uint s=0;s<SB;s++){
    \\            const device float4* xr=reinterpret_cast<const device float4*>(x+size_t(up?slot[s]/topk:slot[s])*K+k)+2*lane;
    \\            a[s]=xr[0];
    \\            b[s]=xr[1];
    \\        }
    \\        #pragma unroll
    \\        for(uint r=0;r<R;r++){
    \\            uint wv=wr[r*kb/4+k/8];
    \\            float sc=m5q_scale(sr[r*kg+k/32]);
    \\            #pragma unroll
    \\            for(uint s=0;s<SB;s++) acc[s][r]=fma(m5q_dot(wv,a[s],b[s]),sc,acc[s][r]);
    \\        }
    \\    }
    \\    // Lane s*R+r stores pair s, row r: the activations run side by side, not in one lane.
    \\    float mine=0.f;
    \\    #pragma unroll
    \\    for(uint s=0;s<SB;s++)
    \\        #pragma unroll
    \\        for(uint r=0;r<R;r++){
    \\            float y=simd_sum(acc[s][r]);
    \\            if(lane==s*R+r) mine=y;
    \\        }
    \\    if(lane<SB*R) out[size_t(slot[lane/R])*N+row+lane%R]=up?m5_act(mine,limit):mine;
    \\}
;

/// Rows a SIMD group sums and SIMD groups a threadgroup: up projections one pair at a time, else.
const up_rows: c_int = 8;
const up_groups: c_int = 4;
const qmv_rows: c_int = 4;
const qmv_groups: c_int = 2;

const qmv_prologue = std.fmt.comptimePrint(
    \\uint lane=thread_index_in_simdgroup;
    \\uint K=x_shape[1],N=w_shape[1];
    \\constexpr uint UP_ROWS={d},UP_GROUPS={d},ROWS={d},GROUPS={d};
    \\float limit=as_type<float>(CLAMP);
    \\
, .{ up_rows, up_groups, qmv_rows, qmv_groups });

const qmv_win_prologue = qmv_prologue ++
    \\uint win=3*threadgroup_position_in_grid.y,live=windows[win+2];
    \\if(!live) return;
    \\const device uint* run=slots+windows[win+1];
    \\const size_t e=windows[win];
    \\
;

pub const expert_mv_source = qmv_prologue ++
    \\uint slot[1]={threadgroup_position_in_grid.y};
    \\uint x0=threadgroup_position_in_grid.x,sg=simdgroup_index_in_threadgroup;
    \\if(UP) m5q_rows<1,UP_ROWS>(x,w,scales,out,slot,ids[slot[0]],(x0*UP_GROUPS+sg)*UP_ROWS,K,N,lane,uint(TOPK),true,limit);
    \\else m5q_rows<1,ROWS>(x,w,scales,out,slot,ids[slot[0]],(x0*GROUPS+sg)*ROWS,K,N,lane,uint(TOPK),false,limit);
;

pub const expert_mm_source = qmv_win_prologue ++
    \\uint row=(threadgroup_position_in_grid.x*GROUPS+simdgroup_index_in_threadgroup)*ROWS;
    \\uint slot[8];
    \\for(uint base=0;base<live;){
    \\    uint n=live-base;
    \\    uint sb=n>=8?8:n>=4?4:n>=2?2:1;
    \\    for(uint s=0;s<sb;s++) slot[s]=run[base+s];
    \\    if(sb==8) m5q_rows<8,ROWS>(x,w,scales,out,slot,e,row,K,N,lane,uint(TOPK),UP,limit);
    \\    else if(sb==4) m5q_rows<4,ROWS>(x,w,scales,out,slot,e,row,K,N,lane,uint(TOPK),UP,limit);
    \\    else if(sb==2) m5q_rows<2,ROWS>(x,w,scales,out,slot,e,row,K,N,lane,uint(TOPK),UP,limit);
    \\    else m5q_rows<1,ROWS>(x,w,scales,out,slot,e,row,K,N,lane,uint(TOPK),UP,limit);
    \\    base+=sb;
    \\}
;

/// Sorted windows of at least `mma_min_rows` tokens (or `mma_min_rows * 10` pairs when `topk == 1`): 64 pairs by 64 outputs a threadgroup, FP32 SIMD matrices over the
/// exactly decoded codes. The sums run in another order than the SIMD kernels, so no verify width reaches it.
pub const mma_min_rows: c_int = 512;
pub const expert_mma_source = qmv_win_prologue ++
    \\const uint n0=threadgroup_position_in_grid.x*64;
    \\const uint tid=thread_index_in_threadgroup,sg=simdgroup_index_in_threadgroup;
    \\threadgroup float As[64*36],Bs[64*36];
    \\// Thread t stages row t/4 at columns 8*(t%4) of each 32-column step: a pair's activations and a weight row's codes.
    \\const uint r=tid/4,c=8*(tid%4);
    \\const bool used=r<live;
    \\const device float* xr=x+size_t(used?(UP?run[r]/uint(TOPK):run[r]):0)*K+c;
    \\const device uint* wr=reinterpret_cast<const device uint*>(w+(e*N+n0+r)*(K/2)+c/2);
    \\const device uchar* sr=scales+(e*N+n0+r)*(K/32);
    \\const uint sm=(sg/4)*32,sn=(sg%4)*16;
    \\simdgroup_float8x8 acc[4][2];
    \\#pragma unroll
    \\for(uint i=0;i<4;i++)
    \\    #pragma unroll
    \\    for(uint j=0;j<2;j++) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    \\for(uint k=0;k<K;k+=32){
    \\    const float4 a0=used?reinterpret_cast<const device float4*>(xr+k)[0]:float4(0);
    \\    const float4 a1=used?reinterpret_cast<const device float4*>(xr+k)[1]:float4(0);
    \\    const uint q=wr[k/8];
    \\    const float sc=m5q_scale(sr[k/32]);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    *reinterpret_cast<threadgroup float4*>(As+r*36+c)=a0;
    \\    *reinterpret_cast<threadgroup float4*>(As+r*36+c+4)=a1;
    \\    *reinterpret_cast<threadgroup float4*>(Bs+r*36+c)=m5q_fp4(q)*sc;
    \\    *reinterpret_cast<threadgroup float4*>(Bs+r*36+c+4)=m5q_fp4(q>>16)*sc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma unroll
    \\    for(uint kk=0;kk<32;kk+=8){
    \\        simdgroup_float8x8 a[4],b[2];
    \\        #pragma unroll
    \\        for(uint i=0;i<4;i++) simdgroup_load(a[i],As+(sm+8*i)*36+kk,36);
    \\        #pragma unroll
    \\        for(uint j=0;j<2;j++) simdgroup_load(b[j],Bs+(sn+8*j)*36+kk,36,ulong2(0),true);
    \\        #pragma unroll
    \\        for(uint i=0;i<4;i++)
    \\            #pragma unroll
    \\            for(uint j=0;j<2;j++) simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
    \\    }
    \\}
    \\// A SIMD matrix lane holds two neighboring columns of one row of each 8x8 fragment.
    \\const uint fr=((lane>>2)&4)+((lane>>1)&3),fc=((lane>>1)&4)+2*(lane&1);
    \\#pragma unroll
    \\for(uint i=0;i<4;i++){
    \\    const uint row=sm+8*i+fr;
    \\    if(row>=live) continue;
    \\    device float* o=out+size_t(run[row])*N+n0+sn+fc;
    \\    #pragma unroll
    \\    for(uint j=0;j<2;j++){
    \\        const float y0=acc[i][j].thread_elements()[0],y1=acc[i][j].thread_elements()[1];
    \\        o[8*j]=UP?m5_act(y0,limit):y0;
    \\        o[8*j+1]=UP?m5_act(y1,limit):y1;
    \\    }
    \\}
;

// 256 threads per token, up to 8 columns/thread (D <= 2048, covering Nano 768 and Flash 1536).
// When TOPK == 0, `values` is already weighted/mixed [tokens, D] (e.g. from MXFP4 NAX prefill).
pub const mix_source =
    \\uint lane=thread_index_in_simdgroup,sg=simdgroup_index_in_threadgroup;
    \\size_t t=threadgroup_position_in_grid.y, d=D/4, topk=TOPK;
    \\const device float4* src=reinterpret_cast<const device float4*>(values);
    \\const device bfloat4* scale=reinterpret_cast<const device bfloat4*>(norm);
    \\device bfloat4* dst=reinterpret_cast<device bfloat4*>(out);
    \\threadgroup float partial[8];
    \\bfloat4 v[2];
    \\uint base=sg*32+lane;
    \\float ss=0;
    \\#pragma unroll
    \\for(uint i=0;i<2;i++) {
    \\    uint c=base+i*256;
    \\    float4 sum=0;
    \\    if(c<d) {
    \\        if(TOPK==0) sum=src[t*d+c];
    \\        else {
    \\            #pragma clang loop unroll_count(10)
    \\            for(uint k=0;k<uint(TOPK);k++) sum=fma(weights[t*topk+k],src[(t*topk+k)*d+c],sum);
    \\        }
    \\    }
    \\    v[i]=bfloat4(sum);
    \\    float4 x=float4(v[i]);
    \\    ss+=dot(x,x);
    \\}
    \\float subtotal=simd_sum(ss);
    \\if(!lane) partial[sg]=subtotal;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float total=simd_sum(lane<8 ? partial[lane] : 0.f);
    \\float inv=precise::rsqrt(total/float(D)+eps[0]);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<2;i++) {
    \\    uint c=base+i*256;
    \\    if(c<d) {
    \\        bfloat4 raw=bfloat4(float4(bfloat4(float4(v[i])*inv))*float4(scale[c]));
    \\        dst[t*d+c]=ROTATE ? rotate_bf16(raw,c*4,lane) : raw;
    \\    }
    \\}
;
const gate_inputs = [_]mlp.custom.InputSlot{ input("shortcut", .bfloat16), input("gate", .bfloat16) };
const expert_inputs = [_]mlp.custom.InputSlot{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("ids", .uint32) };
const sorted_expert_inputs = [_]mlp.custom.InputSlot{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("slots", .uint32), input("windows", .uint32) };
const qmv_params = [_]mlp.custom.ParamSpec{
    .{ .name = "TOPK", .kind = .fc_int },
    .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) },
    .{ .name = "UP", .kind = .fc_bool },
};

pub const specs: []const mlp.custom.KernelSpec = &.{
    .{ .name = "sushi_m5_router", .header = router_header, .source = router_source, .inputs = &.{ input("logits", .float32), input("bias", .float32) }, .outputs = &.{ output("ids", .uint32), output("weights", .float32) }, .params = &.{
        .{ .name = "NUM_EXPERTS", .kind = .fc_int },
        .{ .name = "TOPK", .kind = .fc_int },
        .{ .name = "ROUTED_SCALE", .kind = .fc_int },
        .{ .name = "BIAS_ON_LOGITS", .kind = .fc_bool },
    } },
    .{ .name = "sushi_m5_expert", .source = expert_source, .header = lossless.fp4_header, .inputs = &expert_inputs, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
    .{ .header = mlp.rotation_header, .name = "sushi_m5_mix_norm", .source = mix_source, .inputs = &.{ input("values", .float32), input("weights", .float32), input("norm", .bfloat16), input("eps", .float32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{
        .{ .name = "ROTATE", .kind = .fc_bool },
        .{ .name = "D", .kind = .fc_int },
        .{ .name = "TOPK", .kind = .fc_int },
    } },
    .{ .name = "sushi_m5_gate_logits", .header = gate_header, .source = gate_source, .inputs = &gate_inputs, .outputs = &.{output("logits", .float32)}, .params = &.{} },
    .{ .name = "sushi_m5_gate_logits_mma", .header = gate_header, .source = gate_mma_source, .inputs = &gate_inputs, .outputs = &.{output("logits", .float32)}, .params = &.{} },
    .{ .name = "sushi_m5_expert_mv", .source = expert_mv_source, .header = qmv_header, .inputs = &expert_inputs, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
    .{ .name = "sushi_m5_expert_mm", .source = expert_mm_source, .header = qmv_header, .inputs = &sorted_expert_inputs, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
    .{ .name = "sushi_m5_expert_mma", .source = expert_mma_source, .header = qmv_header, .inputs = &sorted_expert_inputs, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
    .{ .name = "sushi_m5_gate_logits_router", .header = gate_header ++ "\n" ++ router_header, .source = gate_router_source, .inputs = &.{ input("shortcut", .bfloat16), input("gate", .bfloat16), input("bias", .float32) }, .outputs = &.{ output("ids", .uint32), output("weights", .float32), output("ctr", .uint32) }, .params = &.{
        .{ .name = "NUM_EXPERTS", .kind = .fc_int },
        .{ .name = "TOPK", .kind = .fc_int },
        .{ .name = "ROUTED_SCALE", .kind = .fc_int },
        .{ .name = "BIAS_ON_LOGITS", .kind = .fc_bool },
        .{ .name = "CTR", .kind = .fc_int },
        .{ .name = "EXPERTS_PER_TG", .kind = .fc_int },
    } },
};

pub const Bank = @import("mistral5_weights.zig").Bank;
pub const Weights = struct {
    gate: A,
    router_biases: A,
    down: A,
    bank: Bank,
    norm: A,
    up: A,
    shared: mlp.Weights,
};
pub const Result = struct { routed: A, shared: A };

pub fn router(logits: A, bias: A, opts: RouteOpts) ![2]A {
    const dims = api.getShape(logits);
    if (dims.len != 2 or dims[0] <= 0 or dims[1] <= 0 or dims[1] > max_experts or api.dtype(logits) != .float32) return error.TensorShape;
    const n_exp = dims[1];
    if (opts.top_k == 0 or opts.top_k > max_top_k or opts.top_k > @as(u32, @intCast(n_exp)) or !(opts.routed_scale > 0) or !std.math.isFinite(opts.routed_scale))
        return error.TensorShape;
    try mlp.check(bias, .float32, &.{n_exp});
    const topk: c_int = @intCast(opts.top_k);
    var cfg: api.KernelConfig = .{ .grid = .{ 32, dims[0], 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ dims[0], topk }, .uint32);
    try cfg.addOutput(&.{ dims[0], topk }, .float32);
    try cfg.addTemplate("NUM_EXPERTS", .{ .int = n_exp });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("ROUTED_SCALE", .{ .int = @bitCast(opts.routed_scale) });
    try cfg.addTemplate("BIAS_ON_LOGITS", .{ .boolean = !opts.bias_on_score });
    return api.launch2(try mlp.kernel(specs[0]), &.{ logits, bias }, &cfg);
}

fn expertConfig(grid_x: c_int, tiles: c_int, group_x: c_int, pairs: c_int, n: c_int, topk: c_int, clamp_scale: f32, up: bool) !api.KernelConfig {
    var cfg: api.KernelConfig = .{ .grid = .{ grid_x, tiles, 1 }, .group = .{ group_x, 1, 1 } };
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("CLAMP", .{ .int = @bitCast(clamp_scale) });
    try cfg.addTemplate("UP", .{ .boolean = up });
    try cfg.addOutput(&.{ pairs, n }, .float32);
    return cfg;
}

pub fn project(x: A, w: A, scales: A, ids: A, n_exp: c_int, topk: c_int, clamp_scale: f32, up: bool) !A {
    const t = api.getShape(ids)[0];
    const x_dims = api.getShape(x);
    const w_dims = api.getShape(w);
    if (x_dims.len != 2 or w_dims.len != 3 or w_dims[0] != n_exp) return error.TensorShape;
    const k = x_dims[1];
    const n = w_dims[1];
    if (k <= 0 or n <= 0 or @rem(k, 32) != 0) return error.TensorShape;
    try mlp.check(w, .uint8, &.{ n_exp, n, @divExact(k, 2) });
    try mlp.check(scales, .uint8, &.{ n_exp, n, @divExact(k, 32) });
    const tiles = t * topk;
    var cfg = try expertConfig(@divTrunc(n + 1, 2) * 32, tiles, 32, tiles, n, topk, clamp_scale, up);
    return api.launch1(try mlp.kernel(specs[1]), &.{ x, w, scales, ids }, &cfg);
}

/// Whether `expertPairs` takes the eight-row SIMD kernels for this bank.
pub fn qmvFits(latent_dim: c_int, hidden_dim: c_int, n_exp: c_int) bool {
    return !@import("sushi_device").current().has(.matrix_g17) and n_exp <= max_experts and
        @rem(latent_dim, 256) == 0 and @rem(hidden_dim, 256) == 0;
}

/// `w2(act(w1 x))` per routed pair, FP32 `[T*top_k, latent]` in route order, as two `project` calls give it.
/// `ids` is `[T, top_k]` into the bank's `n_exp` experts; `x` is `[T, latent]` FP32.
pub fn expertPairs(x: A, w1: A, s1: A, w2: A, s2: A, ids: A, n_exp: c_int, topk: c_int, clamp_scale: f32) !A {
    const t = api.getShape(ids)[0];
    const allow_mma = if (topk == 1) t >= mma_min_rows * 10 else t >= mma_min_rows;
    return expertPairsEx(x, w1, s1, w2, s2, ids, n_exp, topk, clamp_scale, allow_mma);
}

pub fn usesMma(allow_mma: bool, t: c_int, latent_dim: c_int, hidden_dim: c_int) bool {
    return allow_mma and t > 0 and @rem(latent_dim, 64) == 0 and @rem(hidden_dim, 64) == 0;
}

/// Like `expertPairs`, with explicit `allow_mma` so streamed single-pair waves (`topk == 1`) gate `expert_mma`
/// on the caller's token count rather than wave pair count.
pub fn expertPairsEx(x: A, w1: A, s1: A, w2: A, s2: A, ids: A, n_exp: c_int, topk: c_int, clamp_scale: f32, allow_mma: bool) !A {
    const latent_dim = api.getShape(x)[1];
    const hidden_dim = api.getShape(w1)[1];
    if (!qmvFits(latent_dim, hidden_dim, n_exp)) {
        const hidden = try project(x, w1, s1, ids, n_exp, topk, clamp_scale, true);
        defer api.free(hidden);
        return project(hidden, w2, s2, ids, n_exp, topk, clamp_scale, false);
    }
    const t = api.getShape(ids)[0];
    try mlp.check(w1, .uint8, &.{ n_exp, hidden_dim, @divExact(latent_dim, 2) });
    try mlp.check(s1, .uint8, &.{ n_exp, hidden_dim, @divExact(latent_dim, 32) });
    try mlp.check(w2, .uint8, &.{ n_exp, latent_dim, @divExact(hidden_dim, 2) });
    try mlp.check(s2, .uint8, &.{ n_exp, latent_dim, @divExact(hidden_dim, 32) });
    const pairs = t * topk;
    if (t == 1) {
        const hidden = try qmv(.mv, x, w1, s1, &.{ids}, pairs, topk, clamp_scale, true);
        defer api.free(hidden);
        return qmv(.mv, hidden, w2, s2, &.{ids}, pairs, topk, clamp_scale, false);
    }
    // One sort serves both projections; each window holds up to 64 pairs of one expert.
    const routes = try mxfp4_nax.sortRoutes(mxfp4_nax.specs[1], ids, n_exp);
    defer for (routes) |a| api.free(a);
    // Below the tiles the up projection's short rows run fastest one pair a threadgroup, unsorted.
    const tiled = usesMma(allow_mma, t, latent_dim, hidden_dim);
    const hidden = try qmv(if (tiled) .mma else .mv, x, w1, s1, if (tiled) &routes else &.{ids}, pairs, topk, clamp_scale, true);
    defer api.free(hidden);
    return qmv(if (tiled) .mma else .mm, hidden, w2, s2, &routes, pairs, topk, clamp_scale, false);
}

const ExpertKind = enum { mv, mm, mma };

/// `route` is the `[T, top_k]` ids for `mv`, else the sorted `slots` and `windows`.
fn qmv(kind: ExpertKind, x: A, w: A, scales: A, route: []const A, pairs: c_int, topk: c_int, clamp_scale: f32, up: bool) !A {
    const n = api.getShape(w)[1];
    const tiles = if (kind == .mv) pairs else api.getShape(route[1])[0];
    // A tile's 64 outputs share its eight SIMD groups.
    const rows: c_int, const groups: c_int = if (kind == .mma) .{ 8, 8 } else if (kind == .mv and up) .{ up_rows, up_groups } else .{ qmv_rows, qmv_groups };
    var cfg = try expertConfig(@divExact(n, rows * groups) * 32 * groups, tiles, 32 * groups, pairs, n, topk, clamp_scale, up);
    return switch (kind) {
        .mv => api.launch1(try mlp.kernel(specs[5]), &.{ x, w, scales, route[0] }, &cfg),
        .mm => api.launch1(try mlp.kernel(specs[6]), &.{ x, w, scales, route[0], route[1] }, &cfg),
        .mma => api.launch1(try mlp.kernel(specs[7]), &.{ x, w, scales, route[0], route[1] }, &cfg),
    };
}

pub fn mixNorm(values: A, weights: A, norm: A, eps: f32, latent_dim: c_int, topk: c_int) !A {
    return mixNormRotated(values, weights, norm, eps, latent_dim, topk, false);
}

pub fn mixNormRotated(values: A, weights: A, norm: A, eps: f32, latent_dim: c_int, topk: c_int, rotate: bool) !A {
    if (rotate and (latent_dim <= 0 or latent_dim > max_latent_dim or @rem(latent_dim, 128) != 0)) return error.TensorShape;
    if (api.getShape(values)[1] != latent_dim) return error.TensorShape;
    const t = api.getShape(weights)[0];
    const epsilon = try api.newData(&eps, &.{1}, .float32);
    defer api.free(epsilon);
    var cfg: api.KernelConfig = .{ .grid = .{ 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, latent_dim }, .bfloat16);
    try cfg.addTemplate("ROTATE", .{ .boolean = rotate });
    try cfg.addTemplate("D", .{ .int = latent_dim });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    return api.launch1(try mlp.kernel(specs[2]), &.{ values, weights, norm, epsilon }, &cfg);
}

pub fn routedLatent(latent: A, logits: A, bias: A, bank: Bank, norm: A, eps: f32, opts: RouteOpts) !A {
    return routedLatentRotated(latent, logits, bias, bank, norm, eps, opts, false);
}

pub fn routedLatentFromRoutes(latent: A, routes: [2]A, n_exp: c_int, bank: Bank, norm: A, eps: f32, opts: RouteOpts, rotate: bool) !A {
    const l_dims = api.getShape(latent);
    if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] <= 0 or l_dims[1] > max_latent_dim or @rem(l_dims[1], 32) != 0 or api.dtype(latent) != .bfloat16)
        return error.TensorShape;
    if (!(eps > 0) or !(opts.clamp_scale > 0) or !std.math.isFinite(opts.clamp_scale)) return error.TensorShape;
    const t = l_dims[0];
    const latent_dim = l_dims[1];
    try mlp.check(norm, .bfloat16, &.{latent_dim});
    const ids = routes[0];
    const topk: c_int = @intCast(opts.top_k);
    if (bank == .ragged and api.size(bank.ragged.expert_h) != n_exp) return error.TensorShape;
    if (bank == .pair1 and bank.pair1.experts != n_exp) return error.TensorShape;
    const w1_dims = if (bank == .dense) api.getShape(bank.dense.w1) else &[_]c_int{};

    const use_nax = bank == .dense and mxfp4_nax.isAvailable(@intCast(t)) and
        @rem(latent_dim, 64) == 0 and
        w1_dims.len == 3 and w1_dims[1] > 0 and @rem(w1_dims[1], 64) == 0;
    const values = if (bank == .pair1)
        try @import("mistral5_pair1_moe.zig").forwardPair1Moe(latent, ids, routes[1], bank.pair1, topk)
    else if (bank == .ragged)
        try lossless.forwardRaggedPairs(latent, ids, routes[1], bank.ragged, opts.clamp_scale)
    else if (use_nax)
        try mxfp4_nax.forwardRoutedNax(latent, ids, routes[1], bank.dense.w1, bank.dense.w1_scale, bank.dense.w2, bank.dense.w2_scale, opts.clamp_scale)
    else blk: {
        const x = try api.astype(latent, .float32);
        defer api.free(x);
        break :blk try expertPairs(x, bank.dense.w1, bank.dense.w1_scale, bank.dense.w2, bank.dense.w2_scale, ids, n_exp, topk, opts.clamp_scale);
    };
    defer api.free(values);
    return mixNormRotated(values, routes[1], norm, eps, latent_dim, if (use_nax or bank == .pair1) 0 else topk, rotate);
}

pub fn routedLatentRotated(latent: A, logits: A, bias: A, bank: Bank, norm: A, eps: f32, opts: RouteOpts, rotate: bool) !A {
    const l_dims = api.getShape(latent);
    if (l_dims.len != 2 or l_dims[0] <= 0 or l_dims[1] <= 0 or l_dims[1] > max_latent_dim or @rem(l_dims[1], 32) != 0 or api.dtype(latent) != .bfloat16)
        return error.TensorShape;
    if (!(eps > 0) or !(opts.clamp_scale > 0) or !std.math.isFinite(opts.clamp_scale)) return error.TensorShape;
    const t = l_dims[0];
    const log_dims = api.getShape(logits);
    if (log_dims.len != 2 or log_dims[0] != t or log_dims[1] <= 0 or log_dims[1] > max_experts or api.dtype(logits) != .float32) return error.TensorShape;
    const n_exp = log_dims[1];
    try mlp.check(norm, .bfloat16, &.{l_dims[1]});
    const routes = try router(logits, bias, opts);
    defer api.free(routes[0]);
    defer api.free(routes[1]);
    return routedLatentFromRoutes(latent, routes, n_exp, bank, norm, eps, opts, rotate);
}

const gate_mma_min_rows: c_int = 64;
const gate_router_scratch_words: usize = @intCast(api.engine.counter_page_words - api.engine.counter_words);

pub fn gateRouterFits(t: c_int, n_exp: c_int) bool {
    if (t <= 0 or n_exp <= 0 or n_exp > max_experts) return false;
    const ty_count = @divTrunc(t - 1, 8) + 1;
    if (ty_count > api.engine.counter_words) return false;
    return @as(usize, @intCast(t)) * @as(usize, @intCast(n_exp)) <= gate_router_scratch_words;
}

/// Fused bit-exact `gateLogits` + `router` for `t * n_exp <= counter_page_words - counter_words`
/// (Flash E=512: T<=15; Nano E=128: T<=62), eliminating the intermediate `[T, E]` DRAM roundtrip
/// and the separate `sushi_m5_router` dispatch. Cleanly falls back for larger `T`.
pub fn gateLogitsRouter(shortcut: A, gate: A, bias: A, opts: RouteOpts) ![2]A {
    const dims = api.getShape(gate);
    if (dims.len != 2 or dims[0] <= 0 or dims[0] > max_experts or dims[1] <= 0 or @rem(dims[1], 4) != 0 or api.dtype(gate) != .bfloat16)
        return error.TensorShape;
    const n_exp = dims[0];
    if (opts.top_k == 0 or opts.top_k > max_top_k or opts.top_k > @as(u32, @intCast(n_exp)) or !(opts.routed_scale > 0) or !std.math.isFinite(opts.routed_scale))
        return error.TensorShape;
    try mlp.check(bias, .float32, &.{n_exp});
    const t = try mlp.rows(shortcut, dims[1]);
    if (!gateRouterFits(t, n_exp)) {
        const logits = try gateLogits(shortcut, gate);
        defer api.free(logits);
        return router(logits, bias, opts);
    }
    const topk: c_int = @intCast(opts.top_k);
    const e_per_tg: c_int = if (n_exp >= 256) 2 else 1;
    const group: c_int = @as(c_int, @min(t, 4)) * 32;
    const grid_x = (@divTrunc(n_exp - 1, e_per_tg) + 1) * group;
    const grid_y = @divTrunc(t - 1, 8) + 1;
    var cfg: api.KernelConfig = .{ .grid = .{ grid_x, grid_y, 1 }, .group = .{ group, 1, 1 } };
    try cfg.addOutput(&.{ t, topk }, .uint32);
    try cfg.addOutput(&.{ t, topk }, .float32);
    try cfg.addOutput(&.{api.engine.counter_page_words}, .uint32);
    try cfg.addTemplate("NUM_EXPERTS", .{ .int = n_exp });
    try cfg.addTemplate("TOPK", .{ .int = topk });
    try cfg.addTemplate("ROUTED_SCALE", .{ .int = @bitCast(opts.routed_scale) });
    try cfg.addTemplate("BIAS_ON_LOGITS", .{ .boolean = !opts.bias_on_score });
    try cfg.addTemplate("CTR", .{ .int = api.engine.counter_words });
    try cfg.addTemplate("EXPERTS_PER_TG", .{ .int = e_per_tg });
    var outs: [3]A = undefined;
    try api.launchCounted(try mlp.kernel(specs[8]), &.{ shortcut, gate, bias }, &cfg, &outs);
    api.free(outs[2]);
    return .{ outs[0], outs[1] };
}

fn gateConfig(e: c_int, t: c_int) api.KernelConfig {
    const cols: c_int = if (t >= gate_mma_min_rows) 64 else 1;
    const rows: c_int = if (t >= gate_mma_min_rows) 64 else 8;
    const group: c_int = if (t >= gate_mma_min_rows) 256 else @as(c_int, @min(t, 4)) * 32;
    return .{ .grid = .{ (@divTrunc(e - 1, cols) + 1) * group, @divTrunc(t - 1, rows) + 1, 1 }, .group = .{ group, 1, 1 } };
}

pub fn gateLogits(shortcut: A, gate: A) !A {
    const dims = api.getShape(gate);
    if (dims.len != 2 or dims[0] <= 0 or dims[0] > max_experts or dims[1] <= 0 or @rem(dims[1], 4) != 0 or api.dtype(gate) != .bfloat16) return error.TensorShape;
    const t = try mlp.rows(shortcut, dims[1]);
    var cfg = gateConfig(dims[0], t);
    try cfg.addOutput(&.{ t, dims[0] }, .float32);
    const kernel = if (t < gate_mma_min_rows) try mlp.kernel(specs[3]) else try mlp.kernel(specs[4]);
    return api.launch1(kernel, &.{ shortcut, gate }, &cfg);
}

pub fn forward(shortcut: A, ffn: A, w: Weights, eps: f32, opts: RouteOpts) !Result {
    const s_dims = api.getShape(shortcut);
    if (s_dims.len != 2 or s_dims[0] <= 0 or s_dims[1] <= 0 or api.dtype(shortcut) != .bfloat16) return error.TensorShape;
    try mlp.check(ffn, .bfloat16, s_dims);
    const routes = try gateLogitsRouter(shortcut, w.gate, w.router_biases, opts);
    defer api.free(routes[0]);
    defer api.free(routes[1]);
    const latent = try mlp.linear(shortcut, w.down);
    defer api.free(latent);
    const y = try routedLatentFromRoutes(latent, routes, api.getShape(w.gate)[0], w.bank, w.norm, eps, opts, false);
    defer api.free(y);
    const routed = try mlp.linear(y, w.up);
    errdefer api.free(routed);
    return .{ .routed = routed, .shared = try mlp.forward(ffn, w.shared) };
}

pub const Routes = struct { ids: [10]u32, weights: [10]f32 };
pub fn routeRef(logits: *const [512]f32, bias: *const [512]f32) Routes {
    return routeRefOpts(logits, bias, .{});
}

pub fn routeRefOpts(logits: *const [512]f32, bias: *const [512]f32, opts: RouteOpts) Routes {
    var scores: [512]f32 = undefined;
    var keys: [512]f32 = undefined;
    for (logits, bias, 0..) |x, b, i| {
        scores[i] = 1 / (1 + @exp(-x));
        const key = (if (opts.bias_on_score) scores[i] else x) + b;
        keys[i] = if (std.math.isNan(key)) std.math.inf(f32) else key;
    }
    var used: [512]bool = @splat(false);
    var r: Routes = undefined;
    var sum: f32 = 0;
    for (&r.ids, &r.weights) |*id, *w| {
        var best: usize = 512;
        for (0..512) |i| if (!used[i] and (best == 512 or keys[i] > keys[best])) {
            best = i;
        };
        id.* = @intCast(best);
        used[best] = true;
        w.* = scores[best];
        sum += w.*;
    }
    for (&r.weights) |*v| v.* = if (sum > 0) v.* / sum * opts.routed_scale else 0;
    return r;
}

pub fn dotRef(x: []const f32, w: []const u8, scales: []const u8) f32 {
    const lut = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    std.debug.assert(x.len == w.len * 2 and x.len == scales.len * 32);
    var acc: f32 = 0;
    for (x, 0..) |v, i| {
        const nibble = w[i / 2] >> @as(u3, @intCast((i % 2) * 4));
        const code = scales[i / 32];
        const scale: f32 = if (code == 0) 0x1p-127 else @bitCast(@as(u32, code) << 23);
        acc += mlp.bf(v) * lut[nibble & 7] * (if (nibble & 8 != 0) -scale else scale);
    }
    return acc;
}

pub const RefBank = struct { w1: []const u8, s1: []const u8, w2: []const u8, s2: []const u8 };
fn rowRef(x: []const f32, w: []const u8, s: []const u8, row: usize) f32 {
    const bytes = x.len / 2;
    const blocks = x.len / 32;
    return dotRef(x, w[row * bytes ..][0..bytes], s[row * blocks ..][0..blocks]);
}

/// One token, with caller-provided scratch so small synthetic banks can be tested.
pub fn routedRef(x: []const f32, bank: RefBank, r: Routes, norm: []const f32, eps: f32, hidden: []f32, out: []f32) void {
    @memset(out, 0);
    for (r.ids, r.weights) |id, weight| {
        for (hidden, 0..) |*h, j| h.* = mlp.activationRef(rowRef(x, bank.w1, bank.s1, id * hidden.len + j), true);
        for (out, 0..) |*y, j| y.* += weight * rowRef(hidden, bank.w2, bank.s2, id * out.len + j);
    }
    var ss: f32 = 0;
    for (out) |*y| {
        y.* = mlp.bf(y.*);
        ss += y.* * y.*;
    }
    const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(out.len)) + eps);
    for (out, norm) |*y, g| y.* = mlp.bf(mlp.bf(y.* * inv) * mlp.bf(g));
}

pub const RefWeights = struct {
    expert_width: usize = 4096,
    route_opts: RouteOpts = .{},
    gate: []const f32,
    bias: *const [512]f32,
    down: []const f32,
    up: []const f32,
    norm: []const f32,
    bank: RefBank,
    shared_w1: []const f32,
    shared_w2: []const f32,
};

/// Single-token reference for the shortcut, with independent shared input.
pub fn forwardRef(shortcut: []const f32, ffn: []const f32, w: RefWeights, eps: f32, routed: []f32, shared: []f32) void {
    var logits: [512]f32 = @splat(0);
    for (&logits, 0..) |*logit, e| {
        const row = w.gate[e * shortcut.len ..][0..shortcut.len];
        for (shortcut, row) |x, g| logit.* += mlp.bf(x) * g;
    }
    var latent: [max_latent_dim]f32 = undefined;
    var mixed: [max_latent_dim]f32 = undefined;
    var hidden: [8192]f32 = undefined;
    const d = w.norm.len;
    const n = w.expert_width;
    mlp.linearRef(shortcut, w.down, latent[0..d]);
    routedRef(latent[0..d], w.bank, routeRefOpts(&logits, w.bias, w.route_opts), w.norm, eps, hidden[0..n], mixed[0..d]);
    mlp.linearRef(mixed[0..d], w.up, routed);
    mlp.denseRef(ffn, w.shared_w1, w.shared_w2, hidden[0..@divExact(w.shared_w1.len, ffn.len)], shared);
}

test "mistral5 score bias and logit bias select cleanly while weighting by raw sigmoid" {
    var logits: [512]f32 = @splat(0);
    var bias: [512]f32 = @splat(0);
    logits[511] = -@log(@as(f32, 3));
    bias[511] = 0.3;
    const r = routeRef(&logits, &bias);
    try std.testing.expectEqual(511, r.ids[0]);
    try std.testing.expectEqual(8, r.ids[9]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16 / 19.0), r.weights[0], 1e-6);

    // Flash logit-space routing: logits[511] = -ln(3) ≈ -1.0986, so +0.3 bias does NOT beat 0.0,
    // while +1.5 bias DOES beat 0.0; weight still uses raw sigmoid(logits[511]) = 0.25!
    const r_logit_miss = routeRefOpts(&logits, &bias, .{ .bias_on_score = false });
    try std.testing.expectEqual(0, r_logit_miss.ids[0]);
    try std.testing.expectEqual(9, r_logit_miss.ids[9]);
    bias[511] = 1.5;
    const r_logit_hit = routeRefOpts(&logits, &bias, .{ .bias_on_score = false });
    try std.testing.expectEqual(511, r_logit_hit.ids[0]);
    try std.testing.expectEqual(8, r_logit_hit.ids[9]);
    try std.testing.expectApproxEqAbs(@as(f32, 3.16 / 19.0), r_logit_hit.weights[0], 1e-6);
}
test "mistral5 routed BF16 barrier and MXFP4 pair order across blocks" {
    try std.testing.expectEqual(@as(f32, 1), mlp.activationRef(1, true));
    var w: [32]u8 = @splat(0);
    w[0] = 0xf1;
    w[16] = 0x42;
    var x: [64]f32 = @splat(1);
    x[0] = 2;
    try std.testing.expectEqual(@as(f32, 1), dotRef(&x, &w, &.{ 127, 128 }));
}
test "mistral5 two matrix routing normalizes after weighted sum" {
    const x: [32]f32 = @splat(1);
    const w1: [32 * 16]u8 = @splat(0x11);
    var w2: [32 * 16]u8 = @splat(0);
    w2[0] = 0x02;
    const scales: [32]u8 = @splat(127);
    const bank = RefBank{ .w1 = &w1, .s1 = &scales, .w2 = &w2, .s2 = &scales };
    var tmp: [32]f32 = undefined;
    var out: [32]f32 = undefined;
    const routes = Routes{ .ids = @splat(0), .weights = @splat(0.316) };
    routedRef(&x, bank, routes, &x, 1e-5, &tmp, &out);
    try std.testing.expectEqual(@as(f32, 5.65625), out[0]);
    try std.testing.expectEqual(@as(f32, 0), out[1]);
}

test "mistral5 router excludes already picked lanes even with negative infinite keys" {
    const logits: [512]f32 = @splat(0);
    const biases: [512]f32 = @splat(-std.math.inf(f32));
    const r = routeRef(&logits, &biases);
    try std.testing.expectEqual(9, r.ids[9]);
}

test "mistral5 shortcut and shared paths consume distinct inputs" {
    const down: [32]f32 = @splat(1);
    const up: [32]f32 = @splat(1);
    const gate: [512]f32 = @splat(0);
    const w1: [10 * 32 * 16]u8 = @splat(0x11);
    var w2: [10 * 32 * 16]u8 = @splat(0);
    for (0..10) |i| w2[i * 32 * 16] = 0x02;
    const scales: [10 * 32]u8 = @splat(127);
    var routed: [1]f32 = undefined;
    var shared: [1]f32 = undefined;
    forwardRef(&.{1}, &.{-1}, .{
        .expert_width = 32,
        .down = &down,
        .up = &up,
        .gate = &gate,
        .bias = &gate,
        .norm = &down,
        .bank = .{ .w1 = &w1, .s1 = &scales, .w2 = &w2, .s2 = &scales },
        .shared_w1 = &.{-1},
        .shared_w2 = &.{2},
    }, 1e-5, &routed, &shared);
    try std.testing.expectEqual(@as(f32, 5.65625), routed[0]);
    try std.testing.expectEqual(@as(f32, 1.9921875), shared[0]);
}

test "mistral5 router emits finite zero weights when all 512 logits underflow sigmoid" {
    const logits: [512]f32 = @splat(-100.0);
    const bias: [512]f32 = @splat(0);
    const want = routeRefOpts(&logits, &bias, .{});
    for (want.ids, want.weights, 0..) |id, weight, rank| {
        try std.testing.expectEqual(@as(u32, @intCast(rank)), id);
        try std.testing.expectEqual(@as(f32, 0), weight);
    }

    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const x = try api.newData(&logits, &.{ 1, 512 }, .float32);
    defer api.free(x);
    const b = try api.newData(&bias, &.{512}, .float32);
    defer api.free(b);
    const direct = try router(x, b, .{});
    defer for (direct) |a| api.free(a);

    // Eight BF16 products of 1 and -12.5 give exactly -100 per expert.
    const shortcut: [8]u16 = @splat(0x3f80);
    const gate: [512 * 8]u16 = @splat(0xc148);
    const s = try api.newData(&shortcut, &.{ 1, 8 }, .bfloat16);
    defer api.free(s);
    const g = try api.newData(&gate, &.{ 512, 8 }, .bfloat16);
    defer api.free(g);
    try std.testing.expect(gateRouterFits(1, 512));
    const fused = try gateLogitsRouter(s, g, b, .{});
    defer for (fused) |a| api.free(a);
    for ([_][2]A{ direct, fused }) |got| {
        try std.testing.expectEqualSlices(u32, &want.ids, try api.data(u32, got[0]));
        try std.testing.expectEqualSlices(f32, &want.weights, try api.data(f32, got[1]));
    }
}

test "mistral5 SIMD router ties across lanes and repeated winners in one lane" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const logits: [512]f32 = @splat(0);
    var bias: [512]f32 = @splat(-std.math.inf(f32));
    for ([_]usize{ 511, 479, 63, 31, 32, 128 }) |i| bias[i] = 1;
    const x = try api.newData(&logits, &.{ 1, 512 }, .float32);
    defer api.free(x);
    const b = try api.newData(&bias, &.{512}, .float32);
    defer api.free(b);
    const got = try router(x, b, .{});
    defer for (got) |a| api.free(a);
    const want = routeRef(&logits, &bias);
    try std.testing.expectEqualSlices(u32, &want.ids, try api.data(u32, got[0]));
    for (want.weights, try api.data(f32, got[1])) |v, actual| try std.testing.expectApproxEqAbs(v, actual, 1e-7);
}

test "mistral5 SIMD MXFP4 verify preserves nibble order block scales and tail" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const k = 288;
    var x: [3 * k]f32 = undefined;
    var w: [2 * 3 * k / 2]u8 = undefined;
    var s: [2 * 3 * k / 32]u8 = undefined;
    for (&x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) - 6;
    for (&w, 0..) |*v, i| v.* = @truncate(i * 73 + 19);
    for (&s, 0..) |*v, i| v.* = @intCast(124 + i % 7);
    const ids = [_]u32{ 1, 0, 1 };
    const a = try api.newData(&x, &.{ 3, k }, .float32);
    defer api.free(a);
    const b = try api.newData(&w, &.{ 2, 3, k / 2 }, .uint8);
    defer api.free(b);
    const scales = try api.newData(&s, &.{ 2, 3, k / 32 }, .uint8);
    defer api.free(scales);
    const routes = try api.newData(&ids, &.{ 3, 1 }, .uint32);
    defer api.free(routes);
    const y = try project(a, b, scales, routes, 2, 1, 16, false);
    defer api.free(y);
    for (try api.data(f32, y), 0..) |v, i| {
        const t = i / 3;
        try std.testing.expectEqual(rowRef(x[t * k ..][0..k], &w, &s, ids[t] * 3 + i % 3), v);
    }
}

fn expectExpertPairsMatchRef(seed: u64, x: []const f32, ids: []const u32, t_n: usize, k: usize, check_singleton: bool) !void {
    const l = 256;
    const h = 512;
    const e_n = 6;
    var rng = std.Random.DefaultPrng.init(seed);
    const r = rng.random();
    var w1: [e_n * h * l / 2]u8 = undefined;
    var w2: [e_n * l * h / 2]u8 = undefined;
    var s1: [e_n * h * l / 32]u8 = undefined;
    var s2: [e_n * l * h / 32]u8 = undefined;
    r.bytes(&w1);
    r.bytes(&w2);
    for (&s1) |*v| v.* = 120 + r.uintLessThan(u8, 4);
    for (&s2) |*v| v.* = 120 + r.uintLessThan(u8, 4);
    const b1 = try api.newData(&w1, &.{ e_n, h, l / 2 }, .uint8);
    defer api.free(b1);
    const c1 = try api.newData(&s1, &.{ e_n, h, l / 32 }, .uint8);
    defer api.free(c1);
    const b2 = try api.newData(&w2, &.{ e_n, l, h / 2 }, .uint8);
    defer api.free(b2);
    const c2 = try api.newData(&s2, &.{ e_n, l, h / 32 }, .uint8);
    defer api.free(c2);
    const xa = try api.newData(x.ptr, &.{ @intCast(t_n), l }, .float32);
    defer api.free(xa);
    const route = try api.newData(ids.ptr, &.{ @intCast(t_n), @intCast(k) }, .uint32);
    defer api.free(route);
    const all = try expertPairs(xa, b1, c1, b2, c2, route, e_n, @intCast(k), 16);
    defer api.free(all);
    const got = try api.data(f32, all);
    const refs = try std.testing.allocator.alloc(f32, t_n * k * l);
    defer std.testing.allocator.free(refs);
    var hidden: [h]f32 = undefined;
    var peak: f32 = 0;
    for (0..t_n * k) |p| {
        const row = x[p / k * l ..][0..l];
        for (&hidden, 0..) |*v, j| v.* = mlp.activationRef(rowRef(row, &w1, &s1, ids[p] * h + j), true);
        for (refs[p * l ..][0..l], 0..) |*v, j| {
            v.* = rowRef(&hidden, &w2, &s2, ids[p] * l + j);
            peak = @max(peak, @abs(v.*));
        }
    }
    for (refs, got) |want, actual| try std.testing.expect(@abs(want - actual) <= 2e-3 * peak);
    if (!check_singleton) return;
    for (0..t_n) |t| {
        const xt = try api.newData(x[t * l ..].ptr, &.{ 1, l }, .float32);
        defer api.free(xt);
        const it = try api.newData(ids[t * k ..].ptr, &.{ 1, @intCast(k) }, .uint32);
        defer api.free(it);
        const one = try expertPairs(xt, b1, c1, b2, c2, it, e_n, @intCast(k), 16);
        defer api.free(one);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got[t * k * l ..][0 .. k * l]), std.mem.sliceAsBytes(try api.data(f32, one)));
    }
}

test "mistral5 expert pairs give each pair the same bits alone and in a sorted batch" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var rng = std.Random.DefaultPrng.init(91);
    var x: [5 * 256]f32 = undefined;
    for (&x) |*v| v.* = @as(f32, @floatFromInt(rng.random().int(i8))) / 64;
    // Expert 2 in every token runs a sorted window of five pairs (one run of 4, one of 1).
    const ids = [5 * 3]u32{ 0, 2, 5, 2, 1, 0, 2, 3, 4, 5, 2, 1, 2, 0, 3 };
    try expectExpertPairsMatchRef(92, &x, &ids, 5, 3, true);
}

test "mistral5 prefill expert tiles match the reference pairs across split windows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    if (!qmvFits(256, 512, 6)) return;
    const t_n: usize = @intCast(mma_min_rows);
    const a = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(17);
    const r = rng.random();
    const x = try a.alloc(f32, t_n * 256);
    defer a.free(x);
    for (x) |*v| v.* = @as(f32, @floatFromInt(r.int(i8))) / 64;
    // About 170 pairs an expert: every expert spans several 64-pair windows, the last one partial.
    const ids = try a.alloc(u32, t_n * 2);
    defer a.free(ids);
    for (0..t_n) |t| {
        ids[t * 2] = r.uintLessThan(u32, 6);
        ids[t * 2 + 1] = (ids[t * 2] + 1 + r.uintLessThan(u32, 5)) % 6;
    }
    try expectExpertPairsMatchRef(18, x, ids, t_n, 2, false);
}

test "mistral5 gate tiles cover partial expert and token groups" {
    for (1..9) |t| try std.testing.expectEqual(1, gateConfig(512, @intCast(t)).grid[1]);
    const decode = gateConfig(511, 63);
    try std.testing.expectEqual(128, decode.group[0]);
    try std.testing.expectEqual(511 * 128, decode.grid[0]);
    try std.testing.expectEqual(8, decode.grid[1]);
    try std.testing.expectEqual(256, gateConfig(33, 64).grid[0]);
    const prefill = gateConfig(33, 65);
    try std.testing.expectEqual(256, prefill.group[0]);
    try std.testing.expectEqual(256, prefill.grid[0]);
    try std.testing.expectEqual(2, prefill.grid[1]);
}

test "mistral5 gate logits preserve lane accumulation across full and singleton tiles" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    // Lane zero sees 2^26, 1, -2^26, 1. Sequential accumulation gives 1,
    // alternating accumulators give 2, and four pairwise-reduced groups give 0.
    for ([_]usize{ 256, 128 }) |stride| {
        const k = 3 * stride + stride / 32;
        var weights: [776]u16 = @splat(0);
        for ([_]u16{ 0x4c80, 0x3f80, 0xcc80, 0x3f80 }, 0..) |v, i|
            weights[i * stride] = v;
        const rows: [9 * 776]u16 = @splat(0x3f80);
        const w = try api.newData(&weights, &.{ 1, @intCast(k) }, .bfloat16);
        defer api.free(w);
        for ([_]usize{ 5, 9 }) |t_n| {
            const x = try api.newData(rows[0 .. t_n * k].ptr, &.{ @intCast(t_n), @intCast(k) }, .bfloat16);
            defer api.free(x);
            const y = try gateLogits(x, w);
            defer api.free(y);
            var want: [9]f32 = @splat(1);
            if (stride == 256 and t_n == 9) want[8] = 2;
            try std.testing.expectEqualSlices(f32, want[0..t_n], (try api.data(f32, y))[0..t_n]);
        }
    }
}

test "mistral5 gate logits handle unaligned views and partial second rows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    for ([_]usize{ 256, 128 }) |stride| {
        const k = 3 * stride + stride / 32;
        var w_buf: [776 + 4]u16 = @splat(0);
        var x_buf: [9 * 776 + 4]u16 = @splat(0);
        for (0..k) |j| {
            const v: f32 = if (j % stride == 0) 1.0 else 0.0;
            w_buf[j + 1] = @truncate(@as(u32, @bitCast(v)) >> 16);
        }
        for (0..9) |r| {
            const rv: f32 = @floatFromInt(r + 1);
            const bits: u16 = @truncate(@as(u32, @bitCast(rv)) >> 16);
            for (0..k) |j| x_buf[1 + r * k + j] = bits;
        }
        const w_flat = try api.newData(&w_buf, &.{@intCast(w_buf.len)}, .bfloat16);
        defer api.free(w_flat);
        const x_flat = try api.newData(&x_buf, &.{@intCast(x_buf.len)}, .bfloat16);
        defer api.free(x_flat);
        for ([_]c_int{ 0, 1 }) |off| {
            const w_view = try api.slice(w_flat, &.{off}, &.{off + @as(c_int, @intCast(k))}, &.{1});
            defer api.free(w_view);
            const w = try api.reshape(w_view, &.{ 1, @intCast(k) });
            defer api.free(w);
            for ([_]usize{ 1, 5, 9 }) |t_n| {
                const len: c_int = @intCast(t_n * k);
                const x_view = try api.slice(x_flat, &.{off}, &.{off + len}, &.{1});
                defer api.free(x_view);
                const x = try api.reshape(x_view, &.{ @intCast(t_n), @intCast(k) });
                defer api.free(x);
                const y = try gateLogits(x, w);
                defer api.free(y);
                const got = (try api.data(f32, y))[0..t_n];
                for (0..t_n) |r| {
                    var ref: f32 = 0;
                    for (0..k) |j| {
                        const xv = @as(f32, @bitCast(@as(u32, x_buf[@intCast(off + @as(c_int, @intCast(r * k + j)))]) << 16));
                        const wv = @as(f32, @bitCast(@as(u32, w_buf[@intCast(off + @as(c_int, @intCast(j)))]) << 16));
                        ref += xv * wv;
                    }
                    try std.testing.expectEqual(ref, got[r]);
                }
            }
        }
    }
}

test "mistral5 gate logits match FP32 and ordered Flash top ten" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const k = 5632;
    const data = try std.testing.allocator.alloc(u16, (512 + 128) * k);
    defer std.testing.allocator.free(data);
    var rng = std.Random.DefaultPrng.init(54);
    for (data) |*v| {
        const x: f32 = @as(f32, @floatFromInt(rng.random().int(i8))) / 1024;
        v.* = @truncate(@as(u32, @bitCast(x)) >> 16);
    }
    const w = try api.newData(data.ptr, &.{ 512, k }, .bfloat16);
    defer api.free(w);
    const bias: [512]f32 = @splat(0);
    for ([_]usize{ 1, 3, 16, 128 }) |t| {
        const rows = data[512 * k ..][0 .. t * k];
        const x = try api.newData(rows.ptr, &.{ @intCast(t), k }, .bfloat16);
        defer api.free(x);
        const y = try gateLogits(x, w);
        defer api.free(y);
        const got = try api.data(f32, y);
        for (0..t) |r| {
            var ref: [512]f32 = undefined;
            for (&ref, 0..) |*v, e| {
                var sum: f32 = 0;
                for (rows[r * k ..][0..k], data[e * k ..][0..k]) |a, b|
                    sum += @as(f32, @bitCast(@as(u32, a) << 16)) * @as(f32, @bitCast(@as(u32, b) << 16));
                v.* = sum;
                try std.testing.expect(@abs(sum - got[r * 512 + e]) < 1e-4);
            }
            const want = routeRefOpts(&ref, &bias, .{ .bias_on_score = false });
            const actual = routeRefOpts(got[r * 512 ..][0..512], &bias, .{ .bias_on_score = false });
            try std.testing.expectEqualSlices(u32, &want.ids, &actual.ids);
        }
    }
}

test "mistral5 Flash mix norm includes the partial second vector pass in RMS" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const d = 1536;
    var rows: [2 * d]f32 = @splat(1);
    @memset(rows[d + 1024 ..], 5);
    const values = try api.newData(&rows, &.{ 2, d }, .float32);
    defer api.free(values);
    const weights = try api.newData(&[_]f32{ 0.75, 0.25 }, &.{ 1, 2 }, .float32);
    defer api.free(weights);
    const norm = try api.newData(&@as([d]u16, @splat(0x3f80)), &.{d}, .bfloat16);
    defer api.free(norm);
    // Mixed values are 1 and 2. Mean square 2 plus epsilon 2 gives inverse RMS 0.5.
    const out = try mixNorm(values, weights, norm, 2, d, 2);
    defer api.free(out);
    for (try api.data(u16, out), 0..) |bits, i|
        try std.testing.expectEqual(@as(u16, if (i < 1024) 0x3f00 else 0x3f80), bits);
}

test "mistral5 mix H128 matches standalone Fast8 on Nano and Flash" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 3, 7 }) |t| {
        inline for (.{ 768, 1536 }) |d| {
            var data: [t * 10 * d]f32 = undefined;
            for (&data, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
            const f = try api.newData(&data, &.{ t * 10, d }, .float32);
            defer api.free(f);
            const weights = try api.newData(&@as([t * 10]f32, @splat(0.1)), &.{ t, 10 }, .float32);
            defer api.free(weights);
            const norm = try api.newData(&@as([d]u16, @splat(0x3fa0)), &.{d}, .bfloat16);
            defer api.free(norm);
            for ([_]c_int{ 0, 10 }) |k| {
                const mix_values = if (k == 0) try api.newData(data[0 .. t * d], &.{ t, d }, .float32) else f;
                defer if (k == 0) api.free(mix_values);
                const plain = try mixNorm(mix_values, weights, norm, 1e-5, d, k);
                defer api.free(plain);
                const fused = try mixNormRotated(mix_values, weights, norm, 1e-5, d, k, true);
                defer api.free(fused);
                try mlp.expectRotation(plain, fused);
            }
        }
    }
}

pub fn testFlashNonNaxMoeShapes() !void {
    const dev = @import("sushi_device");
    {
        const no_nax = dev.forceMatrix(false);
        defer no_nax.end();
        try std.testing.expect(qmvFits(1536, 7168, 512));
        try std.testing.expect(qmvFits(768, 4096, 512));
        try std.testing.expect(!qmvFits(1536, 7168, 513));
    }
    {
        const nax = dev.forceMatrix(true);
        defer nax.end();
        try std.testing.expect(!qmvFits(1536, 7168, 512));
    }
    try std.testing.expectEqual(@as(c_int, 512 * 32), gateConfig(512, 1).grid[0]);
    try std.testing.expectEqual(@as(c_int, 1), gateConfig(512, 8).grid[1]);
    try std.testing.expectEqual(@as(c_int, 8 * 256), gateConfig(512, 64).grid[0]);
    try std.testing.expectEqual(@as(c_int, 1), gateConfig(512, 64).grid[1]);
}

test "mistral5 Flash non-NAX qmvFits and gateConfig accept 5632/1536/7168/512" {
    try testFlashNonNaxMoeShapes();
}

test "mistral5 MoE usesMma honors allow_mma for small streamed waves and m5q_scale guards E8M0 NaN" {
    try std.testing.expect(usesMma(true, 2, 1536, 7168));
    try std.testing.expect(usesMma(true, mma_min_rows, 768, 4096));
    try std.testing.expect(!usesMma(false, 2, 1536, 7168));
    try std.testing.expect(!usesMma(true, 0, 1536, 7168));
    try std.testing.expect(!usesMma(true, 2, 1500, 7168));
    try std.testing.expect(!usesMma(true, 2, 1536, 7100));
    try std.testing.expect(std.mem.indexOf(u8, qmv_header, "(e==255u)?NAN:") != null);
}

test "mistral5 gateRouterFits matches counter scratch capacity for Nano and Flash" {
    try std.testing.expect(gateRouterFits(1, 512));
    try std.testing.expect(gateRouterFits(8, 512));
    try std.testing.expect(gateRouterFits(15, 512));
    try std.testing.expect(!gateRouterFits(16, 512));
    try std.testing.expect(gateRouterFits(1, 128));
    try std.testing.expect(gateRouterFits(8, 128));
    try std.testing.expect(gateRouterFits(62, 128));
    try std.testing.expect(!gateRouterFits(63, 128));
    try std.testing.expect(!gateRouterFits(0, 128));
    try std.testing.expect(!gateRouterFits(1, 513));
}

test "mistral5 fused gate_logits_router matches unfused bit-for-bit across M=1,4,8,9 and E=128,512" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const a = std.testing.allocator;
    const cases = [_]struct { e: c_int, k: c_int, top_k: u32, bias_on_score: bool, scale: f32 }{
        .{ .e = 128, .k = 512, .top_k = 6, .bias_on_score = true, .scale = 2.5 },
        .{ .e = 512, .k = 512, .top_k = 10, .bias_on_score = false, .scale = 3.16 },
        .{ .e = 512, .k = 516, .top_k = 10, .bias_on_score = false, .scale = 3.16 },
    };
    var rng = std.Random.DefaultPrng.init(0x5eed_2026);
    const r = rng.random();

    for (cases) |c| {
        const eu: usize = @intCast(c.e);
        const ku: usize = @intCast(c.k);
        const max_m: usize = 9;
        const w_buf = try a.alloc(u16, eu * ku);
        defer a.free(w_buf);
        const x_buf = try a.alloc(u16, max_m * ku);
        defer a.free(x_buf);
        const b_buf = try a.alloc(f32, eu);
        defer a.free(b_buf);
        for (w_buf) |*v| {
            const f: f32 = @as(f32, @floatFromInt(r.int(i8))) / 128.0;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (x_buf) |*v| {
            const f: f32 = @as(f32, @floatFromInt(r.int(i8))) / 128.0;
            v.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (b_buf) |*v| v.* = @as(f32, @floatFromInt(r.int(i8))) / 256.0;
        const w = try api.newData(w_buf.ptr, &.{ c.e, c.k }, .bfloat16);
        defer api.free(w);
        const b = try api.newData(b_buf.ptr, &.{c.e}, .float32);
        defer api.free(b);
        const opts: RouteOpts = .{
            .bias_on_score = c.bias_on_score,
            .routed_scale = c.scale,
            .top_k = c.top_k,
        };
        for ([_]c_int{ 1, 4, 8, 9 }) |m| {
            const mu: usize = @intCast(m);
            const x = try api.newData(x_buf[0 .. mu * ku].ptr, &.{ m, c.k }, .bfloat16);
            defer api.free(x);
            const logits = try gateLogits(x, w);
            defer api.free(logits);
            const ref = try router(logits, b, opts);
            defer for (ref) |t| api.free(t);
            const got = try gateLogitsRouter(x, w, b, opts);
            defer for (got) |t| api.free(t);
            try std.testing.expectEqualSlices(u32, try api.data(u32, ref[0]), try api.data(u32, got[0]));
            try std.testing.expectEqualSlices(
                u8,
                std.mem.sliceAsBytes(try api.data(f32, ref[1])),
                std.mem.sliceAsBytes(try api.data(f32, got[1])),
            );
        }
    }
}
