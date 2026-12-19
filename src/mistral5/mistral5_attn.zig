//! NoPE MQA on a contiguous byte cache: [capacity,528] FP8+scales (trunk) or
//! [capacity,1024] BF16 (MTP when fp8_kv_cache=false). Long decode merges FP32 split numerators
//! before the single BF16 output rounding.
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const input = mlp.input;
const output = mlp.output;

const idx = @import("mistral5_index.zig");
pub const fp8_row_bytes: c_int = 528;
pub const bf16_row_bytes: c_int = 1024;

pub const store_source =
    \\uint g=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint lane=thread_position_in_threadgroup.x;
    \\const device bfloat16_t* src=(g<2?k:v)+size_t(t)*256+(g%2)*128;
    \\if (FP8) {
    \\    device uchar* row=cache+size_t(start[0]+t)*528;
    \\    float a[4], peak=0;
    \\    for(uint i=0;i<4;i++) {
    \\        a[i]=float(src[lane+32*i]);
    \\        peak=max(peak,abs(a[i]));
    \\    }
    \\    float scale=m5_scale(simd_max(peak));
    \\    if(lane==0) reinterpret_cast<device float*>(row+512)[g]=scale;
    \\    for(uint i=0;i<4;i++) row[g*128+lane+32*i]=scale==0 ? 0 : m5_encode(a[i]/scale);
    \\} else {
    \\    device bfloat16_t* row=reinterpret_cast<device bfloat16_t*>(cache+size_t(start[0]+t)*1024);
    \\    for(uint i=0;i<4;i++) row[g*128+lane+32*i]=src[lane+32*i];
    \\}
;

const online_source =
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
    \\uint chunk=(stride==8u) ? n : (n+15u)/16u, lo=sp*chunk, hi=stride==8 ? n : min(n,lo+chunk);
    \\size_t base=size_t(t)*size_t(N_HEADS)*256u+size_t(h)*256u;
    \\float query[8], acc[8]={};
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<8;i++) query[i]=float(q[base+lane+32*i]);
    \\float m=-INFINITY,z=0;
    \\for(uint p=lo+sg;p<hi;p+=stride) {
    \\    uint j=visible<=2048 ? p : uint(ids[size_t(t)*2048u+p]);
    \\    if(j>=visible) continue;
    \\    float dotp=0;
    \\    if (FP8) {
    \\        const device uchar* row=cache+size_t(j)*528+lane;
    \\        const device float* scales=reinterpret_cast<const device float*>(cache+size_t(j)*528+512);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dotp+=query[i]*(m5_decode(row[32*i])*scales[i/4]);
    \\        float s=simd_sum(dotp)*0.0625f;
    \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*(m5_decode(row[256+32*i])*scales[2+i/4]);
    \\        z=z*a+b;
    \\        m=next;
    \\    } else {
    \\        const device bfloat16_t* row=reinterpret_cast<const device bfloat16_t*>(cache+size_t(j)*1024)+lane;
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dotp+=query[i]*float(row[32*i]);
    \\        float s=simd_sum(dotp)*0.0625f;
    \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*float(row[256+32*i]);
    \\        z=z*a+b;
    \\        m=next;
    \\    }
    \\}
;

const attention_single =
    \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\const uint stride=8, sp=0;
++ "\n" ++ online_source ++ "\n" ++
    \\if(lane==0) { part[0][sg]=m; part[0][8+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY;
    \\for(uint i=0;i<8;i++) peak=max(peak,part[0][i]);
    \\float total=0, w[8];
    \\for(uint i=0;i<8;i++) {
    \\    float s=part[0][8+i];
    \\    float factor=s>0 ? precise::exp(part[0][i]-peak) : 0;
    \\    w[i]=factor;
    \\    total+=factor*s;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=0;i<4;i++) part[sg][lane+32*i]=acc[i];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(tid<128) {
    \\    float value=0;
    \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid];
    \\    out[base+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=0;i<4;i++) part[sg][lane+32*i]=acc[4+i];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(tid>=128) {
    \\    float value=0;
    \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid-128];
    \\    out[base+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\}
;

// Share each FP8 KV row load and decode across 2 query heads.
const attention_group2 =
    \\uint h0=threadgroup_position_in_grid.x*2u, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
    \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
    \\bfloat16_t query[2][8];
    \\float values[2][8]={}, peaks[2], masses[2]={};
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<2;r++) {
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<8;i++) query[r][i]=q[base+r*256u+lane+32*i];
    \\    peaks[r]=-INFINITY;
    \\}
    \\// Each lane fetches one sparse ID for the next 32 iterations.
    \\uint pick=0;
    \\for(uint p=sg;p<n;p+=8) {
    \\    uint offset=(p/8)%32;
    \\    if(!offset && visible>2048 && p+lane*8<n) pick=uint(ids[size_t(t)*2048u+p+lane*8]);
    \\    uint j=visible<=2048 ? p : simd_broadcast(pick,offset);
    \\    if(j>=visible) continue;
    \\    const device uchar* row=cache+size_t(j)*528+lane;
    \\    const device float* scales=reinterpret_cast<const device float*>(cache+size_t(j)*528+512);
    \\    float k0=scales[0], k1=scales[1];
    \\    float kv[8];
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<8;i++) kv[i]=m5_decode(row[32*i])*(i<4 ? k0 : k1);
    \\    float a[2], b[2];
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<2;r++) {
    \\        float dotp=0;
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dotp+=float(query[r][i])*kv[i];
    \\        float s=simd_sum(dotp)*0.0625f, next=max(s,peaks[r]);
    \\        a[r]=masses[r]>0 ? precise::exp(peaks[r]-next) : 0.f;
    \\        b[r]=precise::exp(s-next);
    \\        masses[r]=masses[r]*a[r]+b[r];
    \\        peaks[r]=next;
    \\    }
    \\    float v0=scales[2], v1=scales[3];
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<8;i++) kv[i]=m5_decode(row[256+32*i])*(i<4 ? v0 : v1);
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<2;r++) {
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) values[r][i]=a[r]*values[r][i]+b[r]*kv[i];
    \\    }
    \\}
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<2;r++) {
    \\    if(r) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(lane==0) { part[0][sg]=peaks[r]; part[0][8+sg]=masses[r]; }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float peak=-INFINITY;
    \\    for(uint i=0;i<8;i++) peak=max(peak,part[0][i]);
    \\    float total=0, w[8];
    \\    for(uint i=0;i<8;i++) {
    \\        float s=part[0][8+i];
    \\        float factor=s>0 ? precise::exp(part[0][i]-peak) : 0;
    \\        w[i]=factor;
    \\        total+=factor*s;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for(uint i=0;i<4;i++) part[sg][lane+32*i]=values[r][i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(tid<128) {
    \\        float value=0;
    \\        for(uint i=0;i<8;i++) value+=w[i]*part[i][tid];
    \\        out[base+r*256u+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for(uint i=0;i<4;i++) part[sg][lane+32*i]=values[r][4+i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(tid>=128) {
    \\        float value=0;
    \\        for(uint i=0;i<8;i++) value+=w[i]*part[i][tid-128];
    \\        out[base+r*256u+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\    }
    \\}
;

// 16-head FP8 MQA via simdgroup_half8x8 -> float (BK=16, 2 H x 4 D SGs, 13,504 B TG).
// Raw E4M3->half4 decode for K (scale folded in FP32 after QK), 2-row MLP prefetch,
// full 256-thread parallel softmax (1 thread per (head, key)), double-buffered idx_tg.
const attention_smat16 =
    \\uint h0=threadgroup_position_in_grid.x*16u, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid&31u, sg=tid>>5u;
    \\uint sg_h=sg&1u, sg_d=sg>>1u;
    \\uint visible=uint(start[0])+t+1u, n=min(visible,2048u);
    \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
    \\constexpr uint KV_STRIDE=264u, S_STRIDE=16u, S_D=8u*S_STRIDE, S_H=4u*S_D;
    \\constexpr uint P_STRIDE=16u, P_H=8u*P_STRIDE;
    \\threadgroup uchar* tg_raw=reinterpret_cast<threadgroup uchar*>(tg_mem);
    \\threadgroup half (*kv_tg)[KV_STRIDE]=reinterpret_cast<threadgroup half (*)[KV_STRIDE]>(tg_raw);
    \\threadgroup float* s_tg=reinterpret_cast<threadgroup float*>(tg_raw+8448u);
    \\threadgroup half* p_tg=reinterpret_cast<threadgroup half*>(tg_raw+12544u);
    \\threadgroup float (*kscale_tg)[16]=reinterpret_cast<threadgroup float (*)[16]>(tg_raw+13056u);
    \\threadgroup float* alpha_tg=reinterpret_cast<threadgroup float*>(tg_raw+13184u);
    \\threadgroup float* m_tg=reinterpret_cast<threadgroup float*>(tg_raw+13248u);
    \\threadgroup float* z_tg=reinterpret_cast<threadgroup float*>(tg_raw+13312u);
    \\threadgroup uint (*idx_tg)[16]=reinterpret_cast<threadgroup uint (*)[16]>(tg_raw+13376u);
    \\uint ki=tid>>5u, kl=tid&31u;
    \\simdgroup_matrix<half,8,8> q_mat[8];
    \\#pragma clang loop unroll(full)
    \\for(uint hh=0;hh<2u;hh++) {
    \\    const device bfloat16_t* qp=q+base+(hh*8u+ki)*256u+kl*8u;
    \\    bfloat4 q0=*reinterpret_cast<const device bfloat4*>(qp);
    \\    bfloat4 q1=*reinterpret_cast<const device bfloat4*>(qp+4u);
    \\    *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u])=half4(clamp(float4(q0),float4(-65504.0f),float4(65504.0f)));
    \\    *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u+4u])=half4(clamp(float4(q1),float4(-65504.0f),float4(65504.0f)));
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(sg_h==hh) {
    \\        #pragma clang loop unroll(full)
    \\        for(uint k=0;k<8u;k++) simdgroup_load(q_mat[k],&kv_tg[0][sg_d*64u+k*8u],KV_STRIDE);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\simdgroup_matrix<float,8,8> o_mat[8];
    \\#pragma clang loop unroll(full)
    \\for(uint k=0;k<8u;k++) o_mat[k]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\if(tid<16u) {
    \\    m_tg[tid]=-INFINITY;
    \\    z_tg[tid]=0.0f;
    \\    uint j=(tid<n) ? (visible<=2048u ? tid : uint(ids[size_t(t)*2048u+tid])) : 0xffffffffu;
    \\    idx_tg[0][tid]=(j<visible) ? j : 0xffffffffu;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\uint row_i=((lane>>2u)&4u)|((lane>>1u)&3u);
    \\uint col_j=((lane>>1u)&4u)|((lane&1u)<<1u);
    \\uint sm_h=tid>>4u, sm_hh=sm_h>>3u, sm_hr=sm_h&7u, sm_c=tid&15u;
    \\uint cur=0u;
    \\for(uint p0=0;p0<n;p0+=16u) {
    \\    uint pr0=idx_tg[cur][ki], pr1=idx_tg[cur][ki+8u];
    \\    {
    \\        uint2 raw0=uint2(0u), raw1=uint2(0u);
    \\        float sc0=0.0f, sc1=0.0f;
    \\        if(pr0!=0xffffffffu) {
    \\            const device uchar* row=cache+size_t(pr0)*528u;
    \\            sc0=reinterpret_cast<const device float*>(row+512u)[kl>>4u];
    \\            raw0=*reinterpret_cast<const device uint2*>(row+kl*8u);
    \\        }
    \\        if(pr1!=0xffffffffu) {
    \\            const device uchar* row=cache+size_t(pr1)*528u;
    \\            sc1=reinterpret_cast<const device float*>(row+512u)[kl>>4u];
    \\            raw1=*reinterpret_cast<const device uint2*>(row+kl*8u);
    \\        }
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u])=m5_decode_raw_h4(as_type<uchar4>(raw0.x));
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u+4u])=m5_decode_raw_h4(as_type<uchar4>(raw0.y));
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki+8u][kl*8u])=m5_decode_raw_h4(as_type<uchar4>(raw1.x));
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki+8u][kl*8u+4u])=m5_decode_raw_h4(as_type<uchar4>(raw1.y));
    \\        if((kl&15u)==0u) {
    \\            kscale_tg[kl>>4u][ki]=sc0*16.0f;
    \\            kscale_tg[kl>>4u][ki+8u]=sc1*16.0f;
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    simdgroup_float8x8 s_acc0=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\    simdgroup_float8x8 s_acc1=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\    #pragma clang loop unroll(full)
    \\    for(uint k=0;k<8u;k++) {
    \\        simdgroup_matrix<half,8,8> k0, k1;
    \\        simdgroup_load(k0,&kv_tg[0][sg_d*64u+k*8u],KV_STRIDE,ulong2(0,0),true);
    \\        simdgroup_load(k1,&kv_tg[8][sg_d*64u+k*8u],KV_STRIDE,ulong2(0,0),true);
    \\        simdgroup_multiply_accumulate(s_acc0,q_mat[k],k0,s_acc0);
    \\        simdgroup_multiply_accumulate(s_acc1,q_mat[k],k1,s_acc1);
    \\    }
    \\    simdgroup_store(s_acc0,&s_tg[sg_h*S_H+sg_d*S_D],S_STRIDE);
    \\    simdgroup_store(s_acc1,&s_tg[sg_h*S_H+sg_d*S_D+8u],S_STRIDE);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    {
    \\        uint off=sm_hh*S_H+sm_hr*S_STRIDE+sm_c;
    \\        float s01=s_tg[off]+s_tg[off+S_D];
    \\        float s23=s_tg[off+2u*S_D]+s_tg[off+3u*S_D];
    \\        bool valid=(idx_tg[cur][sm_c]!=0xffffffffu);
    \\        float sc=valid ? (s01*kscale_tg[0][sm_c]+s23*kscale_tg[1][sm_c]) : -INFINITY;
    \\        float block_max=sc;
    \\        block_max=max(block_max,simd_shuffle_xor(block_max,8));
    \\        block_max=max(block_max,simd_shuffle_xor(block_max,4));
    \\        block_max=max(block_max,simd_shuffle_xor(block_max,2));
    \\        block_max=max(block_max,simd_shuffle_xor(block_max,1));
    \\        float prev_m=m_tg[sm_h], prev_z=z_tg[sm_h];
    \\        float next_m=max(prev_m,block_max);
    \\        float w=(block_max>-INFINITY && valid) ? precise::exp(sc-next_m) : 0.0f;
    \\        p_tg[sm_h*P_STRIDE+sm_c]=half(w);
    \\        float block_z=w;
    \\        block_z+=simd_shuffle_xor(block_z,8);
    \\        block_z+=simd_shuffle_xor(block_z,4);
    \\        block_z+=simd_shuffle_xor(block_z,2);
    \\        block_z+=simd_shuffle_xor(block_z,1);
    \\        if(sm_c==0u) {
    \\            float alpha=1.0f;
    \\            if(block_max>-INFINITY) {
    \\                alpha=(prev_z>0.0f) ? precise::exp(prev_m-next_m) : 0.0f;
    \\                m_tg[sm_h]=next_m;
    \\                z_tg[sm_h]=prev_z*alpha+block_z;
    \\            }
    \\            alpha_tg[sm_h]=alpha;
    \\        }
    \\    }
    \\    uint nxt=cur^1u;
    \\    if(tid<16u) {
    \\        uint p=p0+16u+tid;
    \\        uint j=(p<n) ? (visible<=2048u ? p : uint(ids[size_t(t)*2048u+p])) : 0xffffffffu;
    \\        idx_tg[nxt][tid]=(j<visible) ? j : 0xffffffffu;
    \\    }
    \\    {
    \\        uint2 vraw0=uint2(0u), vraw1=uint2(0u);
    \\        float vsc0=0.0f, vsc1=0.0f;
    \\        if(pr0!=0xffffffffu) {
    \\            const device uchar* row=cache+size_t(pr0)*528u;
    \\            vsc0=reinterpret_cast<const device float*>(row+512u)[2u+(kl>>4u)]*256.0f;
    \\            vraw0=*reinterpret_cast<const device uint2*>(row+256u+kl*8u);
    \\        }
    \\        if(pr1!=0xffffffffu) {
    \\            const device uchar* row=cache+size_t(pr1)*528u;
    \\            vsc1=reinterpret_cast<const device float*>(row+512u)[2u+(kl>>4u)]*256.0f;
    \\            vraw1=*reinterpret_cast<const device uint2*>(row+256u+kl*8u);
    \\        }
    \\        half4 vh00=(pr0!=0xffffffffu) ? half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(vraw0.x)))*vsc0,float4(-65504.0f),float4(65504.0f))) : half4(0.0h);
    \\        half4 vh01=(pr0!=0xffffffffu) ? half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(vraw0.y)))*vsc0,float4(-65504.0f),float4(65504.0f))) : half4(0.0h);
    \\        half4 vh10=(pr1!=0xffffffffu) ? half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(vraw1.x)))*vsc1,float4(-65504.0f),float4(65504.0f))) : half4(0.0h);
    \\        half4 vh11=(pr1!=0xffffffffu) ? half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(vraw1.y)))*vsc1,float4(-65504.0f),float4(65504.0f))) : half4(0.0h);
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u])=vh00;
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u+4u])=vh01;
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki+8u][kl*8u])=vh10;
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki+8u][kl*8u+4u])=vh11;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float a=alpha_tg[sg_h*8u+row_i];
    \\    simdgroup_matrix<half,8,8> p_mat0, p_mat1;
    \\    simdgroup_load(p_mat0,&p_tg[sg_h*P_H],P_STRIDE);
    \\    simdgroup_load(p_mat1,&p_tg[sg_h*P_H+8u],P_STRIDE);
    \\    #pragma clang loop unroll(full)
    \\    for(uint k=0;k<8u;k++) {
    \\        o_mat[k].thread_elements()[0]*=a;
    \\        o_mat[k].thread_elements()[1]*=a;
    \\        simdgroup_matrix<half,8,8> v0, v1;
    \\        simdgroup_load(v0,&kv_tg[0][sg_d*64u+k*8u],KV_STRIDE);
    \\        simdgroup_load(v1,&kv_tg[8][sg_d*64u+k*8u],KV_STRIDE);
    \\        simdgroup_multiply_accumulate(o_mat[k],p_mat0,v0,o_mat[k]);
    \\        simdgroup_multiply_accumulate(o_mat[k],p_mat1,v1,o_mat[k]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    cur=nxt;
    \\}
    \\float denom=z_tg[sg_h*8u+row_i];
    \\float inv_z=denom>0.0f ? (1.0f/denom) : 0.0f;
    \\size_t out_row=base+(sg_h*8u+row_i)*256u+sg_d*64u+col_j;
    \\#pragma clang loop unroll(full)
    \\for(uint k=0;k<8u;k++) {
    \\    auto el=o_mat[k].thread_elements();
    \\    out[out_row+k*8u+0u]=bfloat16_t(el[0]*inv_z);
    \\    out[out_row+k*8u+1u]=bfloat16_t(el[1]*inv_z);
    \\}
;

pub const attention_source =
    \\alignas(16) threadgroup uint4 tg_mem[844];
    \\if(FP8 && threadgroups_per_grid.x*16u==uint(N_HEADS)) {
++ "\n" ++ attention_smat16 ++ "\n" ++
    \\} else if(FP8 && threadgroups_per_grid.x*2u==uint(N_HEADS)) {
    \\threadgroup float (*part)[128]=reinterpret_cast<threadgroup float (*)[128]>(tg_mem);
++ "\n" ++ attention_group2 ++ "\n" ++
    \\} else {
    \\threadgroup float (*part)[128]=reinterpret_cast<threadgroup float (*)[128]>(tg_mem);
++ "\n" ++ attention_single ++ "\n" ++
    \\}
;

const split_merge =
    \\size_t slot=(size_t(t)*N_HEADS+h)*16+sp;
    \\if(lane==0) { tmp[0][sg]=m; tmp[0][4+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY, total=0, w[4];
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) peak=max(peak,tmp[0][i]);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) {
    \\    float mass=tmp[0][4+i];
    \\    w[i]=mass>0 ? precise::exp(tmp[0][i]-peak) : 0.f;
    \\    total+=w[i]*mass;
    \\}
    \\if(tid==0) { part_ml[slot*2]=peak; part_ml[slot*2+1]=total; }
    \\#pragma clang loop unroll(full)
    \\for(uint block=0;block<2;block++) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) tmp[sg][lane+32*i]=acc[4*block+i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float value=0;
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) value+=w[i]*tmp[i][tid];
    \\    part_out[slot*256+block*128+tid]=value;
    \\}
;

const split_merge_c8 =
    \\size_t slot=(size_t(t)*N_HEADS+h)*16u+sp;
    \\if(lane==0) { tmp[0][sg]=m; tmp[0][4+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY, total=0, w[4];
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) peak=max(peak,tmp[0][i]);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) {
    \\    float mass=tmp[0][4+i];
    \\    w[i]=mass>0 ? precise::exp(tmp[0][i]-peak) : 0.f;
    \\    total+=w[i]*mass;
    \\}
    \\if(tid==0) { part_ml[slot*2]=peak; part_ml[slot*2+1]=total; }
    \\#pragma clang loop unroll(full)
    \\for(uint block=0;block<2;block++) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if((lane>>4u)==block) {
    \\        uint off=(lane&15u)*8u;
    \\        *reinterpret_cast<threadgroup float4*>(&tmp[sg][off])=acc0;
    \\        *reinterpret_cast<threadgroup float4*>(&tmp[sg][off+4u])=acc1;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float value=w[0]*tmp[0][tid]+w[1]*tmp[1][tid]+w[2]*tmp[2][tid]+w[3]*tmp[3][tid];
    \\    part_out[slot*256u+block*128u+tid]=value;
    \\}
;

const split_single =
    \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint h=tg/16, sp=tg%16;
    \\const uint stride=4;
++ "\n" ++ online_source ++ "\n" ++ split_merge;

// Four SIMD groups keep the same strided softmax partitions for each head.
// Each lane owns 8 contiguous channels (lane*8..lane*8+7) for coalesced uint2 KV loads,
// branchless m5_decode_raw_h4, and hoisted per-half K/V scales.
const split_body =
    \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint h0=(tg/16u)*heads, sp=tg%16u;
    \\uint visible=uint(start[0])+t+1u, n=min(visible,2048u);
    \\uint chunk=(n+15u)/16u, lo=sp*chunk, hi=min(n,lo+chunk);
    \\uint half_idx=lane>>4u, qoff=lane*8u;
    \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
    \\ushort4 q0[heads], q1[heads];
    \\float4 val0[heads], val1[heads];
    \\float peaks[heads], masses[heads];
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<heads;r++) {
    \\    const device ushort4* qp=reinterpret_cast<const device ushort4*>(q+base+r*256u+qoff);
    \\    q0[r]=qp[0]; q1[r]=qp[1];
    \\    val0[r]=float4(0.f); val1[r]=float4(0.f);
    \\    peaks[r]=-INFINITY; masses[r]=0.f;
    \\}
    \\// Each lane fetches one sparse ID for the next 32 iterations.
    \\uint pick=0;
    \\for(uint p=lo+sg;p<hi;p+=4u) {
    \\    uint offset=((p-lo)/4u)%32u;
    \\    if(!offset && visible>2048u && p+lane*4u<hi) pick=uint(ids[size_t(t)*2048u+p+lane*4u]);
    \\    uint j=visible<=2048u ? p : simd_broadcast(pick,offset);
    \\    if(j>=visible) continue;
    \\    const device uchar* row=cache+size_t(j)*528u;
    \\    uint2 k_raw=*reinterpret_cast<const device uint2*>(row+qoff);
    \\    uint2 v_raw=*reinterpret_cast<const device uint2*>(row+256u+qoff);
    \\    const device float* scales=reinterpret_cast<const device float*>(row+512u);
    \\    float k_sc=scales[half_idx]*16.0f;
    \\    float v_sc=scales[2u+half_idx]*256.0f;
    \\    float4 k0=float4(m5_decode_raw_h4(as_type<uchar4>(k_raw.x)));
    \\    float4 k1=float4(m5_decode_raw_h4(as_type<uchar4>(k_raw.y)));
    \\    float a_arr[heads], bv_arr[heads];
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<heads;r++) {
    \\        float4 qr0=as_type<float4>(uint4(q0[r])<<16u);
    \\        float4 qr1=as_type<float4>(uint4(q1[r])<<16u);
    \\        float dotp=(dot(qr0,k0)+dot(qr1,k1))*k_sc;
    \\        float s=simd_sum(dotp), next=max(s,peaks[r]);
    \\        float a=masses[r]>0.f ? precise::exp(peaks[r]-next) : 0.f;
    \\        float b=precise::exp(s-next);
    \\        a_arr[r]=a;
    \\        bv_arr[r]=b*v_sc;
    \\        masses[r]=masses[r]*a+b;
    \\        peaks[r]=next;
    \\    }
    \\    float4 v0=float4(m5_decode_raw_h4(as_type<uchar4>(v_raw.x)));
    \\    float4 v1=float4(m5_decode_raw_h4(as_type<uchar4>(v_raw.y)));
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<heads;r++) {
    \\        val0[r]=a_arr[r]*val0[r]+bv_arr[r]*v0;
    \\        val1[r]=a_arr[r]*val1[r]+bv_arr[r]*v1;
    \\    }
    \\}
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<heads;r++) {
    \\    if(r) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    uint h=h0+r;
    \\    float m=peaks[r], z=masses[r];
    \\    float4 acc0=val0[r], acc1=val1[r];
++ "\n" ++ split_merge_c8 ++ "\n" ++
    \\}
;

const split_source =
    \\threadgroup float tmp[4][128];
    \\if(!FP8) {
++ "\n" ++ split_single ++ "\n" ++
    \\} else if(threadgroups_per_grid.x==N_HEADS*16u) {
    \\constexpr uint heads=1;
++ "\n" ++ split_body ++ "\n" ++
    \\} else {
    \\constexpr uint heads=2;
++ "\n" ++ split_body ++ "\n" ++
    \\}
;

const reduce_source =
    \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint d=thread_position_in_threadgroup.x;
    \\size_t row=size_t(t)*N_HEADS+h;
    \\float peak=-INFINITY, total=0, val=0;
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<16;i++) peak=max(peak,part_ml[row*32+i*2]);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<16;i++) {
    \\    size_t slot=row*16+i;
    \\    float z=part_ml[slot*2+1];
    \\    float w=z>0 ? precise::exp(part_ml[slot*2]-peak) : 0.f;
    \\    total+=w*z;
    \\    val+=w*part_out[slot*256+d];
    \\}
    \\out[row*256+d]=bfloat16_t(total>0 ? val/total : 0.f);
;

const mma_header = idx.fp8_header ++ "\n" ++
    \\inline float4 m5_kv4(const device uchar* cache,uint row,uint d,bool fp8) {
    \\    if(fp8) {
    \\        const device uchar* p=cache+size_t(row)*528;
    \\        const device float* scales=reinterpret_cast<const device float*>(p+512);
    \\        return m5_decode(*reinterpret_cast<const device uchar4*>(p+d))*scales[d/128];
    \\    }
    \\    return float4(reinterpret_cast<const device bfloat4*>(cache+size_t(row)*1024)[d/4]);
    \\}
;

pub const mma_source =
    \\uint h0=threadgroup_position_in_grid.x*16, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, sg=tid/32, lane=tid%32;
    \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
    \\size_t base=(size_t(t)*N_HEADS+h0)*256;
    \\uint r=((lane>>2)&4)|((lane>>1)&3), c=(((lane>>2)&2)|(lane&1))*4, d=sg*32;
    \\uint h=tid/16, sub=tid%16;
    \\alignas(16) threadgroup float scratch[2048];
    \\auto row = [&](uint p) -> uint {
    \\    if(p>=n) return visible;
    \\    return visible<=2048u ? p : uint(ids[size_t(t)*2048+p]);
    \\};
    \\
    \\// Each group owns 32 channels of Q, K and O across all sixteen heads.
    \\constexpr auto desc=mpp::tensor_ops::matmul2d_descriptor(16,32,32,false,true,true,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc,metal::execution_simdgroup> op;
    \\auto qa=op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    \\auto kb=op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) {
    \\    bfloat4 x=*reinterpret_cast<const device bfloat4*>(q+base+(r+8*(i&1))*256+d+c*2+4*(i/2));
    \\    for(uint j=0;j<4;j++) qa[i*4+j]=x[j];
    \\}
    \\constexpr auto pv_desc=mpp::tensor_ops::matmul2d_descriptor(16,32,32,false,false,true,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<pv_desc,metal::execution_simdgroup> pv;
    \\auto pa=pv.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    \\auto residual=pv.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    \\auto vb=pv.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    \\auto acc=pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>,metal::remove_addrspace_t<decltype(vb)>,float>();
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<16;i++) acc[i]=0;
    \\float peak=-INFINITY, z=0;
    \\for(uint b=0;b<n;b+=32) {
    \\    auto s=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>,metal::remove_addrspace_t<decltype(kb)>,float>();
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<16;i++) s[i]=0;
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) {
    \\        uint k=row(b+r+8*i);
    \\        for(uint a=0;a<2;a++) {
    \\            bfloat4 x=k<visible ? bfloat4(m5_kv4(cache,k,d+c*2+a*4,FP8)) : bfloat4(0);
    \\            for(uint j=0;j<4;j++) kb[a*16+i*4+j]=x[j];
    \\        }
    \\    }
    \\    op.run(qa,kb,s);
    \\
    \\    // Reduce eight partial dots in two 16-key passes through the same 8 KiB.
    \\    float score[2];
    \\    #pragma clang loop unroll(full)
    \\    for(uint a=0;a<2;a++) {
    \\        for(uint i=0;i<2;i++) {
    \\            uint u=a*8+i*4;
    \\            *reinterpret_cast<threadgroup float4*>(scratch+sg*256+(r+i*8)*16+c)=float4(s[u],s[u+1],s[u+2],s[u+3]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        float dot=0;
    \\        for(uint i=0;i<8;i++) dot+=scratch[i*256+tid];
    \\        score[a]=row(b+a*16+sub)<visible ? dot*0.0625f : -INFINITY;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float next=max(peak,max(score[0],score[1]));
    \\    for(ushort step=8;step;step>>=1) next=max(next,simd_shuffle_xor(next,step));
    \\    float alpha=z>0 ? precise::exp(peak-next) : 0;
    \\    float sum=0;
    \\    for(uint a=0;a<2;a++) {
    \\        float p=score[a]>-INFINITY ? precise::exp(score[a]-next) : 0;
    \\        scratch[a*256+tid]=p;
    \\        sum+=p;
    \\    }
    \\    for(ushort step=8;step;step>>=1) sum+=simd_shuffle_xor(sum,step);
    \\    z=z*alpha+sum;
    \\    peak=next;
    \\    if(sub==0) scratch[512+h]=alpha;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<16;i++) acc[i]*=scratch[512+r+8*((i/4)&1)];
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) {
    \\        float4 p=*reinterpret_cast<threadgroup float4*>(scratch+(i/2)*256+(r+8*(i&1))*16+c);
    \\        for(uint j=0;j<4;j++) {
    \\            pa[i*4+j]=bfloat(p[j]);
    \\            residual[i*4+j]=bfloat(p[j]-float(bfloat(p[j])));
    \\        }
    \\    }
    \\
    \\    // Stage sixteen V rows once, swizzling the channel bands across banks.
    \\    threadgroup bfloat4* vs=reinterpret_cast<threadgroup bfloat4*>(scratch);
    \\    #pragma clang loop unroll(full)
    \\    for(uint a=0;a<2;a++) {
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        uint v=row(b+a*16+h);
    \\        for(uint i=0;i<4;i++) {
    \\            uint col=i*16+sub;
    \\            vs[h*64+(col^((h&7)*8))]=v<visible ? bfloat4(m5_kv4(cache,v,256+col*4,FP8)) : bfloat4(0);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<4;i++) {
    \\            bfloat4 x=vs[(r+8*(i&1))*64+(((d+c)/4+4*(i/2))^(r*8))];
    \\            for(uint j=0;j<4;j++) vb[a*16+i*4+j]=x[j];
    \\        }
    \\    }
    \\    pv.run(residual,vb,acc);
    \\    pv.run(pa,vb,acc);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\if(sub==0) scratch[h]=z;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<16;i++) {
    \\    uint head=r+8*((i/4)&1);
    \\    float denom=scratch[head];
    \\    out[base+head*256+d+c+16*(i/8)+i%4]=bfloat(denom>0 ? acc[i]/denom : 0);
    \\}
;

const raw_decode_header =
    \\inline half4 m5_decode_raw_h4(uchar4 x) {
    \\    ushort4 m=ushort4(x)&ushort(127);
    \\    ushort4 bits=(m<<7)|((ushort4(x)&ushort(128))<<8);
    \\    return select(as_type<half4>(bits),half4(NAN),m==ushort(127));
    \\}
;

const split_header = idx.fp8_header ++ "\n" ++ raw_decode_header;
const attn_header = "#include <metal_simdgroup_matrix>\n" ++ split_header;

const slab_helpers =
    \\inline uint m5_slab_resolve_id(
    \\    const device int* page_lut,
    \\    int raw_id,
    \\    uint visible,
    \\    uint mode,
    \\    uint lut_off,
    \\    uint max_pages,
    \\    uint n_slabs,
    \\    bool fp8)
    \\{
    \\    if (raw_id < 0) return 0xffffffffu;
    \\    uint u = uint(raw_id);
    \\    if (mode == 0u) {
    \\        if (u >= visible) return 0xffffffffu;
    \\        uint pg = fp8 ? (mulhi(u, 0x84210843u) >> 4u) : (u >> 4u);
    \\        uint sub = fp8 ? (u - pg * 31u) : (u & 15u);
    \\        if (pg >= max_pages) return 0xffffffffu;
    \\        int s = page_lut[size_t(lut_off) + pg];
    \\        if (s < 0 || uint(s) >= n_slabs) return 0xffffffffu;
    \\        return (uint(s) << 5u) | sub;
    \\    }
    \\    if ((u >> 5u) >= n_slabs) return 0xffffffffu;
    \\    return u;
    \\}
    \\inline uint m5_slab_resolve(
    \\    const device int* page_lut,
    \\    const device int* ids,
    \\    uint t,
    \\    uint p,
    \\    uint visible,
    \\    uint mode,
    \\    uint lut_off,
    \\    uint max_pages,
    \\    uint n_slabs,
    \\    bool fp8)
    \\{
    \\    int raw_id = (mode == 0u && visible <= 2048u) ? int(p) : ids[size_t(t) * 2048u + p];
    \\    return m5_slab_resolve_id(page_lut, raw_id, visible, mode, lut_off, max_pages, n_slabs, fp8);
    \\}
    \\inline const device uchar* m5_slab_ptr(const device uchar* cache, uint packed_row, bool fp8) {
    \\    return cache + size_t(packed_row >> 5u) * 16384u + size_t(packed_row & 31u) * (fp8 ? 528u : 1024u);
    \\}
    \\inline float4 m5_slab_kv4(const device uchar* cache, uint packed_row, uint d, bool fp8) {
    \\    const device uchar* p = m5_slab_ptr(cache, packed_row, fp8);
    \\    if (fp8) {
    \\        const device float* scales = reinterpret_cast<const device float*>(p + 512u);
    \\        return m5_decode(*reinterpret_cast<const device uchar4*>(p + d)) * scales[d / 128u];
    \\    }
    \\    return float4(reinterpret_cast<const device bfloat4*>(p)[d / 4u]);
    \\}
;

const slab_attn_header = attn_header ++ "\n" ++ slab_helpers;
const slab_split_header = split_header ++ "\n" ++ slab_helpers;
const slab_mma_header = mma_header ++ "\n" ++ slab_helpers;

pub const store_slab_source =
    \\uint g=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint lane=thread_position_in_threadgroup.x;
    \\uint start_row=uint(meta[0]), n_slabs=uint(meta[2]);
    \\uint abs_row=start_row+t;
    \\uint start_page=FP8 ? (mulhi(start_row,0x84210843u)>>4u) : (start_row>>4u);
    \\uint page_id=FP8 ? (mulhi(abs_row,0x84210843u)>>4u) : (abs_row>>4u);
    \\uint sub_row=FP8 ? (abs_row-page_id*31u) : (abs_row&15u);
    \\int slab_i=phys_pages[page_id-start_page];
    \\if (slab_i<0 || uint(slab_i)>=n_slabs) return;
    \\const device bfloat16_t* src=(g<2?k:v)+size_t(t)*256u+(g%2)*128u;
    \\if (FP8) {
    \\    device uchar* row=slab_pool+size_t(uint(slab_i))*16384u+size_t(sub_row)*528u;
    \\    float4 a=float4(float(src[lane]),float(src[lane+32u]),float(src[lane+64u]),float(src[lane+96u]));
    \\    float peak=max(max(abs(a.x),abs(a.y)),max(abs(a.z),abs(a.w)));
    \\    float scale=m5_scale(simd_max(peak));
    \\    if(lane==0) reinterpret_cast<device float*>(row+512)[g]=scale;
    \\    row[g*128u+lane+0u]=scale==0 ? 0 : m5_encode(a.x/scale);
    \\    row[g*128u+lane+32u]=scale==0 ? 0 : m5_encode(a.y/scale);
    \\    row[g*128u+lane+64u]=scale==0 ? 0 : m5_encode(a.z/scale);
    \\    row[g*128u+lane+96u]=scale==0 ? 0 : m5_encode(a.w/scale);
    \\} else {
    \\    device bfloat16_t* row=reinterpret_cast<device bfloat16_t*>(slab_pool+size_t(uint(slab_i))*16384u+size_t(sub_row)*1024u);
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) row[g*128+lane+32*i]=src[lane+32*i];
    \\}
;

const online_slab_source =
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint visible=uint(meta[0])+t+1, n=min(visible,2048u);
    \\uint mode=uint(meta[1]), lut_off=uint(meta[2]), max_pages=uint(meta[3]), n_slabs=uint(meta[4]);
    \\uint chunk=(stride==8u) ? n : (n+15u)/16u, lo=sp*chunk, hi=stride==8 ? n : min(n,lo+chunk);
    \\size_t base=size_t(t)*size_t(N_HEADS)*256u+size_t(h)*256u;
    \\float query[8], acc[8]={};
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<8;i++) query[i]=float(q[base+lane+32*i]);
    \\float m=-INFINITY,z=0;
    \\uint pick_pr=0xffffffffu;
    \\for(uint p=lo+sg;p<hi;p+=stride) {
    \\    uint offset=((p-lo)/stride)%32u;
    \\    if(!offset && p+lane*stride<hi) {
    \\        int raw_id=(mode==0u && visible<=2048u) ? int(p+lane*stride) : ids[size_t(t)*2048u+p+lane*stride];
    \\        pick_pr=m5_slab_resolve_id(page_lut,raw_id,visible,mode,lut_off,max_pages,n_slabs,FP8);
    \\    }
    \\    uint pr=simd_broadcast(pick_pr,offset);
    \\    if(pr==0xffffffffu) continue;
    \\    float dotp=0;
    \\    if (FP8) {
    \\        const device uchar* row_base=m5_slab_ptr(cache,pr,true);
    \\        const device uchar* row=row_base+lane;
    \\        const device float* scales=reinterpret_cast<const device float*>(row_base+512u);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dotp+=query[i]*(m5_decode(row[32*i])*scales[i/4]);
    \\        float s=simd_sum(dotp)*0.0625f;
    \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*(m5_decode(row[256+32*i])*scales[2+i/4]);
    \\        z=z*a+b;
    \\        m=next;
    \\    } else {
    \\        const device bfloat16_t* row=reinterpret_cast<const device bfloat16_t*>(m5_slab_ptr(cache,pr,false))+lane;
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dotp+=query[i]*float(row[32*i]);
    \\        float s=simd_sum(dotp)*0.0625f;
    \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*float(row[256+32*i]);
    \\        z=z*a+b;
    \\        m=next;
    \\    }
    \\}
;

const attention_single_slab =
    \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\const uint stride=8, sp=0;
++ "\n" ++ online_slab_source ++ "\n" ++
    \\if(lane==0) { part[0][sg]=m; part[0][8+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY;
    \\for(uint i=0;i<8;i++) peak=max(peak,part[0][i]);
    \\float total=0, w[8];
    \\for(uint i=0;i<8;i++) {
    \\    float s=part[0][8+i];
    \\    float factor=s>0 ? precise::exp(part[0][i]-peak) : 0;
    \\    w[i]=factor;
    \\    total+=factor*s;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=0;i<4;i++) part[sg][lane+32*i]=acc[i];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(tid<128) {
    \\    float value=0;
    \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid];
    \\    out[base+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for(uint i=0;i<4;i++) part[sg][lane+32*i]=acc[4+i];
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(tid>=128) {
    \\    float value=0;
    \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid-128];
    \\    out[base+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\}
;

const attention_group2_slab =
    \\uint h0=threadgroup_position_in_grid.x*2u, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint visible=uint(meta[0])+t+1, n=min(visible,2048u);
    \\uint mode=uint(meta[1]), lut_off=uint(meta[2]), max_pages=uint(meta[3]), n_slabs=uint(meta[4]);
    \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
    \\bfloat16_t query[2][8];
    \\float values[2][8]={}, peaks[2], masses[2]={};
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<2;r++) {
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<8;i++) query[r][i]=q[base+r*256u+lane+32*i];
    \\    peaks[r]=-INFINITY;
    \\}
    \\uint pick_pr=0xffffffffu;
    \\for(uint p=sg;p<n;p+=8) {
    \\    uint offset=(p/8)%32;
    \\    if(!offset && p+lane*8<n) {
    \\        int raw_id=(mode==0u && visible<=2048u) ? int(p+lane*8) : ids[size_t(t)*2048u+p+lane*8];
    \\        pick_pr=m5_slab_resolve_id(page_lut,raw_id,visible,mode,lut_off,max_pages,n_slabs,true);
    \\    }
    \\    uint pr=simd_broadcast(pick_pr,offset);
    \\    if(pr==0xffffffffu) continue;
    \\    const device uchar* row_base=m5_slab_ptr(cache,pr,true);
    \\    const device uchar* row=row_base+lane;
    \\    const device float* scales=reinterpret_cast<const device float*>(row_base+512u);
    \\    float k0=scales[0], k1=scales[1];
    \\    float kv[8];
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<8;i++) kv[i]=m5_decode(row[32*i])*(i<4 ? k0 : k1);
    \\    float a[2], b[2];
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<2;r++) {
    \\        float dotp=0;
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dotp+=float(query[r][i])*kv[i];
    \\        float s=simd_sum(dotp)*0.0625f, next=max(s,peaks[r]);
    \\        a[r]=masses[r]>0 ? precise::exp(peaks[r]-next) : 0.f;
    \\        b[r]=precise::exp(s-next);
    \\        masses[r]=masses[r]*a[r]+b[r];
    \\        peaks[r]=next;
    \\    }
    \\    float v0=scales[2], v1=scales[3];
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<8;i++) kv[i]=m5_decode(row[256+32*i])*(i<4 ? v0 : v1);
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<2;r++) {
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) values[r][i]=a[r]*values[r][i]+b[r]*kv[i];
    \\    }
    \\}
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<2;r++) {
    \\    if(r) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(lane==0) { part[0][sg]=peaks[r]; part[0][8+sg]=masses[r]; }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float peak=-INFINITY;
    \\    for(uint i=0;i<8;i++) peak=max(peak,part[0][i]);
    \\    float total=0, w[8];
    \\    for(uint i=0;i<8;i++) {
    \\        float s=part[0][8+i];
    \\        float factor=s>0 ? precise::exp(part[0][i]-peak) : 0;
    \\        w[i]=factor;
    \\        total+=factor*s;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for(uint i=0;i<4;i++) part[sg][lane+32*i]=values[r][i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(tid<128) {
    \\        float value=0;
    \\        for(uint i=0;i<8;i++) value+=w[i]*part[i][tid];
    \\        out[base+r*256u+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for(uint i=0;i<4;i++) part[sg][lane+32*i]=values[r][4+i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(tid>=128) {
    \\        float value=0;
    \\        for(uint i=0;i<8;i++) value+=w[i]*part[i][tid-128];
    \\        out[base+r*256u+tid]=bfloat16_t(total>0 ? value/total : 0);
    \\    }
    \\}
;

// 16-head FP8 paged MQA via simdgroup_half8x8 -> float (BK=16, 256 thr, 13,504 B TG).
// Raw E4M3->half4 decode for K (scale folded in FP32 after QK), 2-row MLP prefetch,
// full 256-thread parallel softmax (1 thread per (head, key)), double-buffered idx_tg.
const attention_smat16_slab =
    \\uint h0=threadgroup_position_in_grid.x*16u, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid&31u, sg=tid>>5u;
    \\uint sg_h=sg&1u, sg_d=sg>>1u;
    \\uint visible=uint(meta[0])+t+1u, n=min(visible,2048u);
    \\uint mode=uint(meta[1]), lut_off=uint(meta[2]), max_pages=uint(meta[3]), n_slabs=uint(meta[4]);
    \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
    \\constexpr uint KV_STRIDE=264u, S_STRIDE=16u, S_D=8u*S_STRIDE, S_H=4u*S_D;
    \\constexpr uint P_STRIDE=16u, P_H=8u*P_STRIDE;
    \\threadgroup uchar* tg_raw=reinterpret_cast<threadgroup uchar*>(tg_mem);
    \\threadgroup half (*kv_tg)[KV_STRIDE]=reinterpret_cast<threadgroup half (*)[KV_STRIDE]>(tg_raw);
    \\threadgroup float* s_tg=reinterpret_cast<threadgroup float*>(tg_raw+8448u);
    \\threadgroup half* p_tg=reinterpret_cast<threadgroup half*>(tg_raw+12544u);
    \\threadgroup float (*kscale_tg)[16]=reinterpret_cast<threadgroup float (*)[16]>(tg_raw+13056u);
    \\threadgroup float* alpha_tg=reinterpret_cast<threadgroup float*>(tg_raw+13184u);
    \\threadgroup float* m_tg=reinterpret_cast<threadgroup float*>(tg_raw+13248u);
    \\threadgroup float* z_tg=reinterpret_cast<threadgroup float*>(tg_raw+13312u);
    \\threadgroup uint (*idx_tg)[16]=reinterpret_cast<threadgroup uint (*)[16]>(tg_raw+13376u);
    \\uint ki=tid>>5u, kl=tid&31u;
    \\simdgroup_matrix<half,8,8> q_mat[8];
    \\#pragma clang loop unroll(full)
    \\for(uint hh=0;hh<2u;hh++) {
    \\    const device bfloat16_t* qp=q+base+(hh*8u+ki)*256u+kl*8u;
    \\    bfloat4 q0=*reinterpret_cast<const device bfloat4*>(qp);
    \\    bfloat4 q1=*reinterpret_cast<const device bfloat4*>(qp+4u);
    \\    *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u])=half4(clamp(float4(q0),float4(-65504.0f),float4(65504.0f)));
    \\    *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u+4u])=half4(clamp(float4(q1),float4(-65504.0f),float4(65504.0f)));
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(sg_h==hh) {
    \\        #pragma clang loop unroll(full)
    \\        for(uint k=0;k<8u;k++) simdgroup_load(q_mat[k],&kv_tg[0][sg_d*64u+k*8u],KV_STRIDE);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\simdgroup_matrix<float,8,8> o_mat[8];
    \\#pragma clang loop unroll(full)
    \\for(uint k=0;k<8u;k++) o_mat[k]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\if(tid<16u) {
    \\    m_tg[tid]=-INFINITY;
    \\    z_tg[tid]=0.0f;
    \\    idx_tg[0][tid]=(tid<n) ? m5_slab_resolve(page_lut,ids,t,tid,visible,mode,lut_off,max_pages,n_slabs,true) : 0xffffffffu;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\uint row_i=((lane>>2u)&4u)|((lane>>1u)&3u);
    \\uint col_j=((lane>>1u)&4u)|((lane&1u)<<1u);
    \\uint sm_h=tid>>4u, sm_hh=sm_h>>3u, sm_hr=sm_h&7u, sm_c=tid&15u;
    \\uint cur=0u;
    \\for(uint p0=0;p0<n;p0+=16u) {
    \\    uint pr0=idx_tg[cur][ki], pr1=idx_tg[cur][ki+8u];
    \\    {
    \\        uint2 raw0=uint2(0u), raw1=uint2(0u);
    \\        float sc0=0.0f, sc1=0.0f;
    \\        if(pr0!=0xffffffffu) {
    \\            const device uchar* row=m5_slab_ptr(cache,pr0,true);
    \\            sc0=reinterpret_cast<const device float*>(row+512u)[kl>>4u];
    \\            raw0=*reinterpret_cast<const device uint2*>(row+kl*8u);
    \\        }
    \\        if(pr1!=0xffffffffu) {
    \\            const device uchar* row=m5_slab_ptr(cache,pr1,true);
    \\            sc1=reinterpret_cast<const device float*>(row+512u)[kl>>4u];
    \\            raw1=*reinterpret_cast<const device uint2*>(row+kl*8u);
    \\        }
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u])=m5_decode_raw_h4(as_type<uchar4>(raw0.x));
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u+4u])=m5_decode_raw_h4(as_type<uchar4>(raw0.y));
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki+8u][kl*8u])=m5_decode_raw_h4(as_type<uchar4>(raw1.x));
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki+8u][kl*8u+4u])=m5_decode_raw_h4(as_type<uchar4>(raw1.y));
    \\        if((kl&15u)==0u) {
    \\            kscale_tg[kl>>4u][ki]=sc0*16.0f;
    \\            kscale_tg[kl>>4u][ki+8u]=sc1*16.0f;
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    simdgroup_float8x8 s_acc0=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\    simdgroup_float8x8 s_acc1=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\    #pragma clang loop unroll(full)
    \\    for(uint k=0;k<8u;k++) {
    \\        simdgroup_matrix<half,8,8> k0, k1;
    \\        simdgroup_load(k0,&kv_tg[0][sg_d*64u+k*8u],KV_STRIDE,ulong2(0,0),true);
    \\        simdgroup_load(k1,&kv_tg[8][sg_d*64u+k*8u],KV_STRIDE,ulong2(0,0),true);
    \\        simdgroup_multiply_accumulate(s_acc0,q_mat[k],k0,s_acc0);
    \\        simdgroup_multiply_accumulate(s_acc1,q_mat[k],k1,s_acc1);
    \\    }
    \\    simdgroup_store(s_acc0,&s_tg[sg_h*S_H+sg_d*S_D],S_STRIDE);
    \\    simdgroup_store(s_acc1,&s_tg[sg_h*S_H+sg_d*S_D+8u],S_STRIDE);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    {
    \\        uint off=sm_hh*S_H+sm_hr*S_STRIDE+sm_c;
    \\        float s01=s_tg[off]+s_tg[off+S_D];
    \\        float s23=s_tg[off+2u*S_D]+s_tg[off+3u*S_D];
    \\        bool valid=(idx_tg[cur][sm_c]!=0xffffffffu);
    \\        float sc=valid ? (s01*kscale_tg[0][sm_c]+s23*kscale_tg[1][sm_c]) : -INFINITY;
    \\        float block_max=sc;
    \\        block_max=max(block_max,simd_shuffle_xor(block_max,8));
    \\        block_max=max(block_max,simd_shuffle_xor(block_max,4));
    \\        block_max=max(block_max,simd_shuffle_xor(block_max,2));
    \\        block_max=max(block_max,simd_shuffle_xor(block_max,1));
    \\        float prev_m=m_tg[sm_h], prev_z=z_tg[sm_h];
    \\        float next_m=max(prev_m,block_max);
    \\        float w=(block_max>-INFINITY && valid) ? precise::exp(sc-next_m) : 0.0f;
    \\        p_tg[sm_h*P_STRIDE+sm_c]=half(w);
    \\        float block_z=w;
    \\        block_z+=simd_shuffle_xor(block_z,8);
    \\        block_z+=simd_shuffle_xor(block_z,4);
    \\        block_z+=simd_shuffle_xor(block_z,2);
    \\        block_z+=simd_shuffle_xor(block_z,1);
    \\        if(sm_c==0u) {
    \\            float alpha=1.0f;
    \\            if(block_max>-INFINITY) {
    \\                alpha=(prev_z>0.0f) ? precise::exp(prev_m-next_m) : 0.0f;
    \\                m_tg[sm_h]=next_m;
    \\                z_tg[sm_h]=prev_z*alpha+block_z;
    \\            }
    \\            alpha_tg[sm_h]=alpha;
    \\        }
    \\    }
    \\    uint nxt=cur^1u;
    \\    if(tid<16u) {
    \\        uint p=p0+16u+tid;
    \\        idx_tg[nxt][tid]=(p<n) ? m5_slab_resolve(page_lut,ids,t,p,visible,mode,lut_off,max_pages,n_slabs,true) : 0xffffffffu;
    \\    }
    \\    {
    \\        uint2 vraw0=uint2(0u), vraw1=uint2(0u);
    \\        float vsc0=0.0f, vsc1=0.0f;
    \\        if(pr0!=0xffffffffu) {
    \\            const device uchar* row=m5_slab_ptr(cache,pr0,true);
    \\            vsc0=reinterpret_cast<const device float*>(row+512u)[2u+(kl>>4u)]*256.0f;
    \\            vraw0=*reinterpret_cast<const device uint2*>(row+256u+kl*8u);
    \\        }
    \\        if(pr1!=0xffffffffu) {
    \\            const device uchar* row=m5_slab_ptr(cache,pr1,true);
    \\            vsc1=reinterpret_cast<const device float*>(row+512u)[2u+(kl>>4u)]*256.0f;
    \\            vraw1=*reinterpret_cast<const device uint2*>(row+256u+kl*8u);
    \\        }
    \\        half4 vh00=(pr0!=0xffffffffu) ? half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(vraw0.x)))*vsc0,float4(-65504.0f),float4(65504.0f))) : half4(0.0h);
    \\        half4 vh01=(pr0!=0xffffffffu) ? half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(vraw0.y)))*vsc0,float4(-65504.0f),float4(65504.0f))) : half4(0.0h);
    \\        half4 vh10=(pr1!=0xffffffffu) ? half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(vraw1.x)))*vsc1,float4(-65504.0f),float4(65504.0f))) : half4(0.0h);
    \\        half4 vh11=(pr1!=0xffffffffu) ? half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(vraw1.y)))*vsc1,float4(-65504.0f),float4(65504.0f))) : half4(0.0h);
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u])=vh00;
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*8u+4u])=vh01;
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki+8u][kl*8u])=vh10;
    \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki+8u][kl*8u+4u])=vh11;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float a=alpha_tg[sg_h*8u+row_i];
    \\    simdgroup_matrix<half,8,8> p_mat0, p_mat1;
    \\    simdgroup_load(p_mat0,&p_tg[sg_h*P_H],P_STRIDE);
    \\    simdgroup_load(p_mat1,&p_tg[sg_h*P_H+8u],P_STRIDE);
    \\    #pragma clang loop unroll(full)
    \\    for(uint k=0;k<8u;k++) {
    \\        o_mat[k].thread_elements()[0]*=a;
    \\        o_mat[k].thread_elements()[1]*=a;
    \\        simdgroup_matrix<half,8,8> v0, v1;
    \\        simdgroup_load(v0,&kv_tg[0][sg_d*64u+k*8u],KV_STRIDE);
    \\        simdgroup_load(v1,&kv_tg[8][sg_d*64u+k*8u],KV_STRIDE);
    \\        simdgroup_multiply_accumulate(o_mat[k],p_mat0,v0,o_mat[k]);
    \\        simdgroup_multiply_accumulate(o_mat[k],p_mat1,v1,o_mat[k]);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    cur=nxt;
    \\}
    \\float denom=z_tg[sg_h*8u+row_i];
    \\float inv_z=denom>0.0f ? (1.0f/denom) : 0.0f;
    \\size_t out_row=base+(sg_h*8u+row_i)*256u+sg_d*64u+col_j;
    \\#pragma clang loop unroll(full)
    \\for(uint k=0;k<8u;k++) {
    \\    auto el=o_mat[k].thread_elements();
    \\    out[out_row+k*8u+0u]=bfloat16_t(el[0]*inv_z);
    \\    out[out_row+k*8u+1u]=bfloat16_t(el[1]*inv_z);
    \\}
;

pub const attention_slab_source =
    \\alignas(16) threadgroup uint4 tg_mem[844];
    \\if(FP8 && threadgroups_per_grid.x*16u==uint(N_HEADS)) {
++ "\n" ++ attention_smat16_slab ++ "\n" ++
    \\} else if(FP8 && threadgroups_per_grid.x*2u==uint(N_HEADS)) {
    \\threadgroup float (*part)[128]=reinterpret_cast<threadgroup float (*)[128]>(tg_mem);
++ "\n" ++ attention_group2_slab ++ "\n" ++
    \\} else {
    \\threadgroup float (*part)[128]=reinterpret_cast<threadgroup float (*)[128]>(tg_mem);
++ "\n" ++ attention_single_slab ++ "\n" ++
    \\}
;

const split_merge_slab =
    \\size_t slot=(size_t(t)*N_HEADS+h)*16+sp;
    \\if(lane==0) { tmp[0][sg]=m; tmp[0][4+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY, total=0, w[4];
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) peak=max(peak,tmp[0][i]);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) {
    \\    float mass=tmp[0][4+i];
    \\    w[i]=mass>0 ? precise::exp(tmp[0][i]-peak) : 0.f;
    \\    total+=w[i]*mass;
    \\}
    \\if(tid==0) { part_ml[slot*2]=peak; part_ml[slot*2+1]=total; }
    \\#pragma clang loop unroll(full)
    \\for(uint block=0;block<2;block++) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) tmp[sg][lane+32*i]=acc[4*block+i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float value=0;
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) value+=w[i]*tmp[i][tid];
    \\    part_out[slot*256+block*128+tid]=value;
    \\}
;

const split_single_slab =
    \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint h=tg/16, sp=tg%16;
    \\const uint stride=4;
++ "\n" ++ online_slab_source ++ "\n" ++ split_merge_slab;

const split_body_slab =
    \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint h0=(tg/16u)*heads, sp=tg%16u;
    \\uint visible=uint(meta[0])+t+1u, n=min(visible,2048u);
    \\uint mode=uint(meta[1]), lut_off=uint(meta[2]), max_pages=uint(meta[3]), n_slabs=uint(meta[4]);
    \\uint chunk=(n+15u)/16u, lo=sp*chunk, hi=min(n,lo+chunk);
    \\uint half_idx=lane>>4u, qoff=lane*8u;
    \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
    \\ushort4 q0[heads], q1[heads];
    \\float4 val0[heads], val1[heads];
    \\float peaks[heads], masses[heads];
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<heads;r++) {
    \\    const device ushort4* qp=reinterpret_cast<const device ushort4*>(q+base+r*256u+qoff);
    \\    q0[r]=qp[0]; q1[r]=qp[1];
    \\    val0[r]=float4(0.f); val1[r]=float4(0.f);
    \\    peaks[r]=-INFINITY; masses[r]=0.f;
    \\}
    \\uint pick_pr=0xffffffffu;
    \\for(uint p=lo+sg;p<hi;p+=4u) {
    \\    uint offset=((p-lo)/4u)%32u;
    \\    if(!offset && p+lane*4u<hi) {
    \\        int raw_id=(mode==0u && visible<=2048u) ? int(p+lane*4u) : ids[size_t(t)*2048u+p+lane*4u];
    \\        pick_pr=m5_slab_resolve_id(page_lut,raw_id,visible,mode,lut_off,max_pages,n_slabs,true);
    \\    }
    \\    uint pr=simd_broadcast(pick_pr,offset);
    \\    if(pr==0xffffffffu) continue;
    \\    const device uchar* row=m5_slab_ptr(cache,pr,true);
    \\    uint2 k_raw=*reinterpret_cast<const device uint2*>(row+qoff);
    \\    uint2 v_raw=*reinterpret_cast<const device uint2*>(row+256u+qoff);
    \\    const device float* scales=reinterpret_cast<const device float*>(row+512u);
    \\    float k_sc=scales[half_idx]*16.0f;
    \\    float v_sc=scales[2u+half_idx]*256.0f;
    \\    float4 k0=float4(m5_decode_raw_h4(as_type<uchar4>(k_raw.x)));
    \\    float4 k1=float4(m5_decode_raw_h4(as_type<uchar4>(k_raw.y)));
    \\    float a_arr[heads], bv_arr[heads];
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<heads;r++) {
    \\        float4 qr0=as_type<float4>(uint4(q0[r])<<16u);
    \\        float4 qr1=as_type<float4>(uint4(q1[r])<<16u);
    \\        float dotp=(dot(qr0,k0)+dot(qr1,k1))*k_sc;
    \\        float s=simd_sum(dotp), next=max(s,peaks[r]);
    \\        float a=masses[r]>0.f ? precise::exp(peaks[r]-next) : 0.f;
    \\        float b=precise::exp(s-next);
    \\        a_arr[r]=a;
    \\        bv_arr[r]=b*v_sc;
    \\        masses[r]=masses[r]*a+b;
    \\        peaks[r]=next;
    \\    }
    \\    float4 v0=float4(m5_decode_raw_h4(as_type<uchar4>(v_raw.x)));
    \\    float4 v1=float4(m5_decode_raw_h4(as_type<uchar4>(v_raw.y)));
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<heads;r++) {
    \\        val0[r]=a_arr[r]*val0[r]+bv_arr[r]*v0;
    \\        val1[r]=a_arr[r]*val1[r]+bv_arr[r]*v1;
    \\    }
    \\}
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<heads;r++) {
    \\    if(r) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    uint h=h0+r;
    \\    float m=peaks[r], z=masses[r];
    \\    float4 acc0=val0[r], acc1=val1[r];
++ "\n" ++ split_merge_c8 ++ "\n" ++
    \\}
;

const split_slab_source =
    \\threadgroup float tmp[4][128];
    \\if(!FP8) {
++ "\n" ++ split_single_slab ++ "\n" ++
    \\} else if(threadgroups_per_grid.x==N_HEADS*16u) {
    \\constexpr uint heads=1;
++ "\n" ++ split_body_slab ++ "\n" ++
    \\} else {
    \\constexpr uint heads=2;
++ "\n" ++ split_body_slab ++ "\n" ++
    \\}
;

pub const mma_slab_source =
    \\uint h0=threadgroup_position_in_grid.x*16, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, sg=tid/32, lane=tid%32;
    \\uint visible=uint(meta[0])+t+1, n=min(visible,2048u);
    \\uint mode=uint(meta[1]), lut_off=uint(meta[2]), max_pages=uint(meta[3]), n_slabs=uint(meta[4]);
    \\size_t base=(size_t(t)*N_HEADS+h0)*256;
    \\uint r=((lane>>2)&4)|((lane>>1)&3), c=(((lane>>2)&2)|(lane&1))*4, d=sg*32;
    \\uint h=tid/16, sub=tid%16;
    \\alignas(16) threadgroup float scratch[2048];
    \\auto row = [&](uint p) -> uint {
    \\    if(p>=n) return 0xffffffffu;
    \\    return m5_slab_resolve(page_lut,ids,t,p,visible,mode,lut_off,max_pages,n_slabs,FP8);
    \\};
    \\
    \\constexpr auto desc=mpp::tensor_ops::matmul2d_descriptor(16,32,32,false,true,true,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc,metal::execution_simdgroup> op;
    \\auto qa=op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    \\auto kb=op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) {
    \\    bfloat4 x=*reinterpret_cast<const device bfloat4*>(q+base+(r+8*(i&1))*256+d+c*2+4*(i/2));
    \\    for(uint j=0;j<4;j++) qa[i*4+j]=x[j];
    \\}
    \\constexpr auto pv_desc=mpp::tensor_ops::matmul2d_descriptor(16,32,32,false,false,true,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<pv_desc,metal::execution_simdgroup> pv;
    \\auto pa=pv.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    \\auto residual=pv.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    \\auto vb=pv.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    \\auto acc=pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>,metal::remove_addrspace_t<decltype(vb)>,float>();
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<16;i++) acc[i]=0;
    \\float peak=-INFINITY, z=0;
    \\for(uint b=0;b<n;b+=32) {
    \\    uint my_pr=row(b+lane);
    \\    auto s=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>,metal::remove_addrspace_t<decltype(kb)>,float>();
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<16;i++) s[i]=0;
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) {
    \\        uint k=simd_shuffle(my_pr,r+8*i);
    \\        for(uint a=0;a<2;a++) {
    \\            bfloat4 x=k!=0xffffffffu ? bfloat4(m5_slab_kv4(cache,k,d+c*2+a*4,FP8)) : bfloat4(0);
    \\            for(uint j=0;j<4;j++) kb[a*16+i*4+j]=x[j];
    \\        }
    \\    }
    \\    op.run(qa,kb,s);
    \\
    \\    float score[2];
    \\    #pragma clang loop unroll(full)
    \\    for(uint a=0;a<2;a++) {
    \\        for(uint i=0;i<2;i++) {
    \\            uint u=a*8+i*4;
    \\            *reinterpret_cast<threadgroup float4*>(scratch+sg*256+(r+i*8)*16+c)=float4(s[u],s[u+1],s[u+2],s[u+3]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        float dot=0;
    \\        for(uint i=0;i<8;i++) dot+=scratch[i*256+tid];
    \\        score[a]=simd_shuffle(my_pr,a*16+sub)!=0xffffffffu ? dot*0.0625f : -INFINITY;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float next=max(peak,max(score[0],score[1]));
    \\    for(ushort step=8;step;step>>=1) next=max(next,simd_shuffle_xor(next,step));
    \\    float alpha=z>0 ? precise::exp(peak-next) : 0;
    \\    float sum=0;
    \\    for(uint a=0;a<2;a++) {
    \\        float p=score[a]>-INFINITY ? precise::exp(score[a]-next) : 0;
    \\        scratch[a*256+tid]=p;
    \\        sum+=p;
    \\    }
    \\    for(ushort step=8;step;step>>=1) sum+=simd_shuffle_xor(sum,step);
    \\    z=z*alpha+sum;
    \\    peak=next;
    \\    if(sub==0) scratch[512+h]=alpha;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<16;i++) acc[i]*=scratch[512+r+8*((i/4)&1)];
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<4;i++) {
    \\        float4 p=*reinterpret_cast<threadgroup float4*>(scratch+(i/2)*256+(r+8*(i&1))*16+c);
    \\        for(uint j=0;j<4;j++) {
    \\            pa[i*4+j]=bfloat(p[j]);
    \\            residual[i*4+j]=bfloat(p[j]-float(bfloat(p[j])));
    \\        }
    \\    }
    \\
    \\    threadgroup bfloat4* vs=reinterpret_cast<threadgroup bfloat4*>(scratch);
    \\    #pragma clang loop unroll(full)
    \\    for(uint a=0;a<2;a++) {
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        uint v=simd_shuffle(my_pr,a*16+h);
    \\        for(uint i=0;i<4;i++) {
    \\            uint col=i*16+sub;
    \\            vs[h*64+(col^((h&7)*8))]=v!=0xffffffffu ? bfloat4(m5_slab_kv4(cache,v,256+col*4,FP8)) : bfloat4(0);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<4;i++) {
    \\            bfloat4 x=vs[(r+8*(i&1))*64+(((d+c)/4+4*(i/2))^(r*8))];
    \\            for(uint j=0;j<4;j++) vb[a*16+i*4+j]=x[j];
    \\        }
    \\    }
    \\    pv.run(residual,vb,acc);
    \\    pv.run(pa,vb,acc);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\if(sub==0) scratch[h]=z;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<16;i++) {
    \\    uint head=r+8*((i/4)&1);
    \\    float denom=scratch[head];
    \\    out[base+head*256+d+c+16*(i/8)+i%4]=bfloat(denom>0 ? acc[i]/denom : 0);
    \\}
;

pub const specs: []const mlp.custom.KernelSpec = &.{
    .{ .name = "sushi_m5_kv_write", .source = store_source, .header = idx.fp8_header, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("start", .int32) }, .outputs = &.{output("cache", .uint8)}, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
    .{ .name = "sushi_m5_sparse_mqa", .source = attention_source, .header = attn_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_mma", .source = mma_source, .nax = true, .header = mma_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_split", .source = split_source, .header = split_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{ output("part_out", .float32), output("part_ml", .float32) }, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_reduce", .source = reduce_source, .inputs = &.{ input("part_out", .float32), input("part_ml", .float32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{.{ .name = "N_HEADS", .kind = .fc_int }} },
    .{ .name = "sushi_m5_kv_write_slab", .source = store_slab_source, .header = idx.fp8_header, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("phys_pages", .int32), input("meta", .int32) }, .outputs = &.{output("slab_pool", .uint8)}, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
    .{ .name = "sushi_m5_sparse_mqa_slab", .source = attention_slab_source, .header = slab_attn_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("page_lut", .int32), input("ids", .int32), input("meta", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_mma_slab", .source = mma_slab_source, .nax = true, .header = slab_mma_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("page_lut", .int32), input("ids", .int32), input("meta", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_split_slab", .source = split_slab_source, .header = slab_split_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("page_lut", .int32), input("ids", .int32), input("meta", .int32) }, .outputs = &.{ output("part_out", .float32), output("part_ml", .float32) }, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
};

/// Auto-detects head count (16 Nano / 32 Flash) from `q` and FP8 (528 B) vs BF16 (1024 B) from `cache`.
pub fn attention(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A) !A {
    return attentionImpl(q, k, v, cache, p0, picks, api.none);
}

/// Each slot owns disjoint rows of a fresh, row-contiguous joined output.
pub fn attentionInto(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A, out: A, row_off: c_int) !void {
    const dims = api.getShape(out);
    const shape = api.getShape(q);
    if (dims.len != 2 or shape.len != 2 or shape[0] <= 0 or dims[1] != shape[1] or
        api.dtype(out) != .bfloat16 or row_off < 0 or row_off > dims[0] - shape[0]) return error.TensorShape;
    const dst = try @import("mistral5_model.zig").rows(out, @intCast(row_off), @intCast(row_off + shape[0]));
    defer api.free(dst);
    api.free(try attentionImpl(q, k, v, cache, p0, picks, dst));
}

pub fn writeKv(k: A, v: A, cache: A, p0: c_int) !void {
    const dims = api.getShape(k);
    if (dims.len != 2) return error.TensorShape;
    api.free(try writeKvStart(k, v, cache, p0, dims[0]));
}

fn writeKvStart(k: A, v: A, cache: A, p0: c_int, t: c_int) !A {
    try mlp.check(k, .bfloat16, &.{ t, 256 });
    try mlp.check(v, .bfloat16, &.{ t, 256 });
    const c_dims = api.getShape(cache);
    if (c_dims.len != 2 or (c_dims[1] != fp8_row_bytes and c_dims[1] != bf16_row_bytes)) return error.TensorShape;
    const fp8 = c_dims[1] == fp8_row_bytes;
    try idx.capacity(cache, c_dims[1], p0, t);
    const start = try api.newData(&p0, &.{1}, .int32);
    errdefer api.free(start);
    var cfg: api.KernelConfig = .{ .grid = .{ 128, t, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(c_dims, .uint8);
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    try api.launchInPlace(try mlp.kernel(specs[0]), &.{ k, v, start }, &cfg, &.{cache});
    return start;
}

fn attentionImpl(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A, dst: A) !A {
    const q_dims = api.getShape(q);
    if (q_dims.len != 2 or q_dims[0] <= 0 or q_dims[1] <= 0 or @rem(q_dims[1], 256) != 0 or api.dtype(q) != .bfloat16) return error.TensorShape;
    const t = q_dims[0];
    const q_width = q_dims[1];
    const n_heads = @divExact(q_width, 256);
    if (n_heads > 128) return error.TensorShape;
    if (picks) |ids| try mlp.check(ids, .int32, &.{ t, idx.topk }) else if (p0 > idx.topk - t) return error.MissingIndices;
    const start = try writeKvStart(k, v, cache, p0, t);
    defer api.free(start);
    const fp8 = api.getShape(cache)[1] == fp8_row_bytes;
    var cfg: api.KernelConfig = .{};
    const inputs = [_]A{ q, cache, picks orelse start, start };
    switch (try attentionConfig(&cfg, t, n_heads, fp8, p0, @import("sushi_device").current().has(.matrix_g17))) {
        inline 1, 2 => |i| return api.launchInto(try mlp.kernel(specs[i]), &inputs, &cfg, dst),
        3 => {
            const parts = try api.launch2(try mlp.kernel(specs[3]), &inputs, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, t, n_heads);
            return api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, dst);
        },
        else => unreachable,
    }
}

fn reduceConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int) !void {
    cfg.* = .{ .grid = .{ n_heads * 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, n_heads * 256 }, .bfloat16);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
}

fn attentionConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int, fp8: bool, p0: c_int, nax: bool) !usize {
    const mma = nax and @rem(n_heads, 16) == 0 and t >= 16;
    const split = @rem(n_heads, 16) == 0 and t < 16 and p0 + t >= 256;
    if (split) {
        const splits: c_int = 16;
        // Keep max 2 heads per threadgroup so register pressure stays low for high occupancy.
        const group_heads: c_int = if (!fp8) 1 else 2;
        cfg.* = .{ .grid = .{ @divExact(n_heads, group_heads) * splits * 128, t, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(&.{ t, n_heads, splits, 256 }, .float32);
        try cfg.addOutput(&.{ t, n_heads, splits, 2 }, .float32);
        try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
    } else {
        try reduceConfig(cfg, t, n_heads);
        if (mma) {
            cfg.grid[0] = @divExact(n_heads, 16) * 256;
        } else if (fp8 and @rem(n_heads, 16) == 0) {
            cfg.grid[0] = @divExact(n_heads, 16) * 256;
        } else if (fp8 and @rem(n_heads, 2) == 0) {
            cfg.grid[0] = @divExact(n_heads, 2) * 256;
        }
    }
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    return if (mma) 2 else if (split) 3 else 1;
}

pub fn writeKvSlab(k: A, v: A, slab_pool: A, phys_pages: []const i32, start_row: c_int, rps: c_int, n_slabs: c_int, fp8: bool) !void {
    const k_dims = api.getShape(k);
    if (k_dims.len != 2 or k_dims[0] <= 0) return error.TensorShape;
    const t = k_dims[0];
    try mlp.check(k, .bfloat16, &.{ t, 256 });
    try mlp.check(v, .bfloat16, &.{ t, 256 });
    const pool_dims = api.getShape(slab_pool);
    if (pool_dims.len != 2 or pool_dims[1] != 16384) return error.TensorShape;
    const phys_arr = try api.newData(phys_pages.ptr, &.{@intCast(phys_pages.len)}, .int32);
    defer api.free(phys_arr);
    const meta_v = [_]i32{ start_row, rps, n_slabs };
    const meta_arr = try api.newData(&meta_v, &.{meta_v.len}, .int32);
    defer api.free(meta_arr);
    var cfg: api.KernelConfig = .{ .grid = .{ 128, t, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(pool_dims, .uint8);
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    try api.launchInPlace(try mlp.kernel(specs[5]), &.{ k, v, phys_arr, meta_arr }, &cfg, &.{slab_pool});
}

/// Paged sparse MQA attention over a 16 KiB `slab_pool` (Direct-LUT `mode == 0` or Split-CB packed-phys `mode == 1`).
/// `k`/`v` must already have been written via `writeKvSlab`.
pub fn attentionSlab(q: A, slab_pool: A, page_lut: A, ids: ?A, p0: c_int, mode: i32, lut_off: i32, max_pages: i32, n_slabs: i32, fp8: bool, dst: A) !A {
    const q_dims = api.getShape(q);
    if (q_dims.len != 2 or q_dims[0] <= 0 or q_dims[1] <= 0 or @rem(q_dims[1], 256) != 0 or api.dtype(q) != .bfloat16) return error.TensorShape;
    const t = q_dims[0];
    const n_heads = @divExact(q_dims[1], 256);
    if (n_heads > 128) return error.TensorShape;
    if (ids) |id_arr| try mlp.check(id_arr, .int32, &.{ t, idx.topk }) else if (mode != 0 or p0 > idx.topk - t) return error.MissingIndices;
    const meta_v = [_]i32{ p0, mode, lut_off, max_pages, n_slabs };
    const meta_arr = try api.newData(&meta_v, &.{meta_v.len}, .int32);
    defer api.free(meta_arr);
    var cfg: api.KernelConfig = .{};
    const inputs = [_]A{ q, slab_pool, page_lut, ids orelse meta_arr, meta_arr };
    switch (try attentionConfig(&cfg, t, n_heads, fp8, p0, @import("sushi_device").current().has(.matrix_g17))) {
        1 => return api.launchInto(try mlp.kernel(specs[6]), &inputs, &cfg, dst),
        2 => return api.launchInto(try mlp.kernel(specs[7]), &inputs, &cfg, dst),
        3 => {
            const parts = try api.launch2(try mlp.kernel(specs[8]), &inputs, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, t, n_heads);
            return api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, dst);
        },
        else => unreachable,
    }
}

/// Pre-compiles and warms every paged KV-offload Metal pipeline for `n_heads` and active KV precisions
/// so first decode, verify, and prefill chunks incur `LATE_COMPILES = 0` on both NAX and non-NAX.
pub fn warmSlabPipelines(s: api.Stream, n_heads: u32, has_fp8: bool, has_bf16: bool) !void {
    if (n_heads == 0 or n_heads > 128) return;
    const scope = api.enter(s);
    defer scope.end();
    const h: c_int = @intCast(n_heads);
    const slab_pool = try api.zeros(&.{ 1, 16384 }, .uint8);
    defer api.free(slab_pool);
    const page_lut = try api.zeros(&.{1}, .int32);
    defer api.free(page_lut);
    const k1 = try api.zeros(&.{ 1, 256 }, .bfloat16);
    defer api.free(k1);
    const q1 = try api.zeros(&.{ 1, h * 256 }, .bfloat16);
    defer api.free(q1);
    const phys0 = [_]i32{0};

    for ([_]bool{ true, false }) |fp8| {
        if ((fp8 and !has_fp8) or (!fp8 and !has_bf16)) continue;
        // 1. Write kernel.
        try writeKvSlab(k1, k1, slab_pool, &phys0, 0, if (fp8) 31 else 16, 1, fp8);
        // 2. Single-pass MQA (`t=1, p0=0`).
        const y_single = try attentionSlab(q1, slab_pool, page_lut, null, 0, 0, 0, 1, 1, fp8, api.none);
        defer api.free(y_single);
        try api.evalAll(&.{y_single});
        // 3. Split MQA + reduce (`t=1, p0=256`, plus `t=3` and `t=6` head-grouping variants for FP8).
        if (@rem(h, 16) == 0) {
            const y_split = try attentionSlab(q1, slab_pool, page_lut, null, 256, 0, 0, 1, 1, fp8, api.none);
            defer api.free(y_split);
            try api.evalAll(&.{y_split});
            const q16 = try api.zeros(&.{ 16, h * 256 }, .bfloat16);
            defer api.free(q16);
            const y_mma = try attentionSlab(q16, slab_pool, page_lut, null, 0, 0, 0, 1, 1, fp8, api.none);
            defer api.free(y_mma);
            try api.evalAll(&.{y_mma});
        }
    }
}

pub const Weights = struct { wq: A, wk: A, wv: A, wo: A };

pub fn forward(x: A, w: Weights, cache: A, p0: c_int, picks: ?A) !A {
    const q = try mlp.linear(x, w.wq);
    defer api.free(q);
    const k = try mlp.linear(x, w.wk);
    defer api.free(k);
    const v = try mlp.linear(x, w.wv);
    defer api.free(v);
    const y = try attention(q, k, v, cache, p0, picks);
    defer api.free(y);
    return mlp.linear(y, w.wo);
}

pub const Row = extern struct { data: [512]u8, scales: [4]f32 };
pub const Bf16Row = struct { k: [256]f32, v: [256]f32 };

pub fn packRef(k: *const [256]f32, v: *const [256]f32) Row {
    var row: Row = undefined;
    for (0..4) |g| {
        const x = if (g < 2) k else v;
        const block = idx.quantRef(x[(g % 2) * 128 ..][0..128], 0);
        @memcpy(row.data[g * 128 ..][0..128], &block.data);
        row.scales[g] = block.scale;
    }
    return row;
}

pub fn packBf16Ref(k: *const [256]f32, v: *const [256]f32) Bf16Row {
    var row: Bf16Row = undefined;
    for (&row.k, k) |*d, s| d.* = mlp.bf(s);
    for (&row.v, v) |*d, s| d.* = mlp.bf(s);
    return row;
}

/// Single head FP8 KV, explicit subset when picks are supplied.
pub fn attendRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32) [256]f32 {
    return partialRef(q, cache, visible, picks, 0, 1).finish();
}

const Partial = struct {
    y: [256]f32 = @splat(0),
    m: f32 = -std.math.inf(f32),
    z: f32 = 0,

    fn finish(self: *const Partial) [256]f32 {
        var y = self.y;
        if (self.z > 0) for (&y) |*r| {
            r.* = mlp.bf(r.* / self.z);
        };
        return y;
    }
};

fn mergeRef(parts: []const Partial) Partial {
    var result: Partial = .{};
    for (parts) |*part| result.m = @max(result.m, part.m);
    for (parts) |*part| {
        if (part.z == 0) continue;
        const w = @exp(part.m - result.m);
        result.z += w * part.z;
        for (&result.y, part.y) |*r, x| r.* += w * x;
    }
    return result;
}

fn partialRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32, first: usize, stride: usize) Partial {
    var y: [256]f32 = @splat(0);
    var m = -std.math.inf(f32);
    var z: f32 = 0;
    const n = if (picks) |ids| ids.len else visible;
    var p = first;
    while (p < n) : (p += stride) {
        const j = if (picks) |ids| std.math.cast(usize, ids[p]) orelse continue else p;
        if (j >= visible) continue;
        const row = &cache[j];
        var s: f32 = 0;
        for (q, 0..) |a, i| s += mlp.bf(a) * idx.decode(row.data[i]) * row.scales[i / 128];
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| r.* = r.* * a + b * idx.decode(row.data[256 + i]) * row.scales[2 + i / 128];
        z = z * a + b;
        m = next;
    }
    return .{ .y = y, .m = m, .z = z };
}

/// Single head BF16 KV (MTP when fp8_kv_cache=false), explicit subset when picks are supplied.
pub fn attendBf16Ref(q: *const [256]f32, cache: []const Bf16Row, visible: usize, picks: ?[]const i32) [256]f32 {
    var y: [256]f32 = @splat(0);
    var m = -std.math.inf(f32);
    var z: f32 = 0;
    for (0..if (picks) |ids| ids.len else visible) |p| {
        const j = if (picks) |ids| std.math.cast(usize, ids[p]) orelse continue else p;
        if (j >= visible) continue;
        const row = &cache[j];
        var s: f32 = 0;
        for (q, 0..) |a, i| s += mlp.bf(a) * row.k[i];
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| r.* = r.* * a + b * row.v[i];
        z = z * a + b;
        m = next;
    }
    if (z > 0) for (&y) |*r| {
        r.* = mlp.bf(r.* / z);
    };
    return y;
}

test "mistral5 NoPE FP8 and BF16 row scales, causal mask and sparse gather" {
    var k: [256]f32 = @splat(0);
    var v: [256]f32 = @splat(0);
    k[128] = 448;
    v[0] = 2;
    const a = packRef(&k, &v);
    const a_bf = packBf16Ref(&k, &v);
    try std.testing.expectEqual(528, @sizeOf(Row));
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 1.0 / 128.0, 0 }, &a.scales);
    k[0] = 16;
    v[0] = 6;
    const rows = [_]Row{ a, packRef(&k, &v) };
    const bf_rows = [_]Bf16Row{ a_bf, packBf16Ref(&k, &v) };
    var q: [256]f32 = @splat(0);
    q[0] = 1;
    try std.testing.expectEqual(@as(f32, 2), attendRef(&q, &rows, 1, null)[0]);
    try std.testing.expectEqual(@as(f32, 4.9375), attendRef(&q, &rows, 2, null)[0]);
    try std.testing.expectEqual(@as(f32, 6), attendRef(&q, &rows, 2, &.{ 1, -1 })[0]);
    try std.testing.expectEqual(@as(f32, 2), attendBf16Ref(&q, &bf_rows, 1, null)[0]);
    try std.testing.expectEqual(@as(f32, 4.9375), attendBf16Ref(&q, &bf_rows, 2, null)[0]);
    try std.testing.expectEqual(@as(f32, 6), attendBf16Ref(&q, &bf_rows, 2, &.{ 1, -1 })[0]);
}

test "mistral5 sparse MQA Nano and Flash launch geometry and cache modes" {
    try std.testing.expect(specs[2].nax);
    var scalar: api.KernelConfig = .{};
    try std.testing.expectEqual(1, try attentionConfig(&scalar, 16, 32, true, 4096, false));
    try std.testing.expectEqual([3]c_int{ 2 * 256, 16, 1 }, scalar.grid);
    for ([_]c_int{ 1, 2, 4, 8, 16, 32, 17 }) |heads| {
        for ([_]bool{ true, false }) |fp8| {
            for ([_]c_int{ 1, 2, 3, 5, 6, 7, 15, 16, 19 }) |t| {
                var cfg: api.KernelConfig = .{};
                const spec = specs[try attentionConfig(&cfg, t, heads, fp8, 255 - t, true)];
                const fallback = heads < 16 or heads == 17 or t < 16;
                const expected_tgs = if (!fallback) @divExact(heads, 16) else if (fp8 and @rem(heads, 16) == 0) @divExact(heads, 16) else if (fp8 and @rem(heads, 2) == 0) @divExact(heads, 2) else heads;
                try std.testing.expectEqualStrings(if (fallback) "sushi_m5_sparse_mqa" else "sushi_m5_sparse_mqa_mma", spec.name);
                try std.testing.expectEqual([3]c_int{ expected_tgs * 256, t, 1 }, cfg.grid);
                try std.testing.expectEqual([3]c_int{ 256, 1, 1 }, cfg.group);
                try std.testing.expectEqual(1, cfg.n_out);
                try std.testing.expectEqual(2, cfg.out_ndims[0]);
                try std.testing.expectEqualSlices(c_int, &.{ t, heads * 256 }, cfg.out_shapes[0][0..2]);
                try std.testing.expectEqual(.bfloat16, cfg.out_dtypes[0]);
                try std.testing.expectEqual(heads, cfg.targs[0].value.int);
                try std.testing.expectEqual(fp8, cfg.targs[1].value.boolean);
                for ([_]c_int{ 256, 9216 }) |end| {
                    var long: api.KernelConfig = .{};
                    const selected = specs[try attentionConfig(&long, t, heads, fp8, end - t, true)];
                    if (@rem(heads, 16) != 0 or t >= 16) {
                        try std.testing.expectEqualStrings(spec.name, selected.name);
                        continue;
                    }
                    try std.testing.expectEqualStrings("sushi_m5_sparse_mqa_split", selected.name);
                    const groups = if (!fp8) heads else @divExact(heads, 2);
                    try std.testing.expectEqual([3]c_int{ groups * 16 * 128, t, 1 }, long.grid);
                    try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, long.group);
                    try std.testing.expectEqual(fp8, long.targs[1].value.boolean);
                    try std.testing.expectEqual(2, long.n_out);
                    for ([_]c_int{ 256, 2 }, 0..) |width, i| {
                        try std.testing.expectEqualSlices(c_int, &.{ t, heads, 16, width }, long.out_shapes[i][0..long.out_ndims[i]]);
                        try std.testing.expectEqual(.float32, long.out_dtypes[i]);
                    }
                    try reduceConfig(&long, t, heads);
                    try std.testing.expectEqual([3]c_int{ heads * 256, t, 1 }, long.grid);
                    try std.testing.expectEqual(cfg.group, long.group);
                    try std.testing.expectEqualSlices(c_int, &.{ t, heads * 256 }, long.out_shapes[0][0..2]);
                    try std.testing.expectEqual(.bfloat16, long.out_dtypes[0]);
                }
            }
        }
    }
}

test "mistral5 split MQA matches attendRef after BF16 rounding" {
    var q: [256]f32 = @splat(0);
    q[0] = 1;
    var rows: [9]Row = undefined;
    for (&rows, 0..) |*row, i| {
        var k: [256]f32 = @splat(0);
        k[0] = @floatFromInt(i * 8);
        var v: [256]f32 = undefined;
        for (&v, 0..) |*x, d| x.* = @floatFromInt(1 + i + d % 4);
        row.* = packRef(&k, &v);
    }
    var ids: [257]i32 = undefined;
    for (&ids, 0..) |*id, i| id.* = if (i < 33) -1 else @intCast(i / 33 + i % 2);
    for (0..2) |_| {
        const expected = attendRef(&q, &rows, rows.len, &ids);
        var parts: [16]Partial = undefined;
        const chunk = (ids.len + 15) / 16;
        for (&parts, 0..) |*part, sp| {
            const range = ids[sp * chunk .. @min(ids.len, (sp + 1) * chunk)];
            var groups: [4]Partial = undefined;
            for (&groups, 0..) |*group, sg| group.* = partialRef(&q, &rows, rows.len, range, sg, 4);
            part.* = mergeRef(&groups);
        }
        try std.testing.expectEqualSlices(f32, &expected, &mergeRef(&parts).finish());
        @memset(&ids, -1);
    }
}

test "mistral5_attn direct row writes match concatenated FP8 and BF16 attention" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const width = 16 * 256;
    const shape = &[_]c_int{ 19, width };
    const q = try api.zeros(shape, .bfloat16);
    defer api.free(q);
    var values: [19 * 256]u16 = undefined;
    for (&values, 0..) |*v, i| v.* = @intCast(0x3e00 + i % 521);
    const kv = try api.newData(&values, &.{ 19, 256 }, .bfloat16);
    defer api.free(kv);
    const rows = @import("mistral5_model.zig").rows;
    for ([_]c_int{ fp8_row_bytes, bf16_row_bytes }) |bytes| {
        const out = try api.zeros(shape, .bfloat16);
        defer api.free(out);
        var parts: [3]A = undefined;
        var count: usize = 0;
        defer for (parts[0..count]) |part| api.free(part);
        var off: usize = 0;
        for ([_]usize{ 2, 1, 16 }, [_]c_int{ 0, 255, 0 }) |t, pos| {
            const cache = try api.zeros(&.{ 256, bytes }, .uint8);
            defer api.free(cache);
            const query = try rows(q, off, off + t);
            defer api.free(query);
            const pair = try rows(kv, off, off + t);
            defer api.free(pair);
            parts[count] = try attention(query, pair, pair, cache, pos, null);
            count += 1;
            try attentionInto(query, pair, pair, cache, pos, null, out, @intCast(off));
            off += t;
        }
        const expected = try api.concat(&parts, 0);
        defer api.free(expected);
        try std.testing.expectEqualSlices(u16, try api.data(u16, expected), try api.data(u16, out));
    }
}

test "mistral5_attn smat16 matches attendRef for 16/32 heads dense and sparse" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    for ([_]c_int{ 16, 32 }) |n_heads| {
        for ([_]struct { visible: usize, sparse: bool }{
            .{ .visible = 37, .sparse = false },
            .{ .visible = 2100, .sparse = true },
        }) |case| {
            const t: usize = 2;
            const visible = case.visible;
            const p0: c_int = @intCast(visible - t);
            var prng = std.Random.DefaultPrng.init(0x51a716 ^ @as(u64, @intCast(n_heads)) ^ visible);
            const rng = prng.random();

            const q_len = t * @as(usize, @intCast(n_heads)) * 256;
            const q_f32 = try std.testing.allocator.alloc(f32, q_len);
            defer std.testing.allocator.free(q_f32);
            const q_bf16 = try std.testing.allocator.alloc(u16, q_len);
            defer std.testing.allocator.free(q_bf16);
            for (q_f32, q_bf16) |*qf, *qb| {
                const v = (rng.float(f32) - 0.5) * 1.5;
                qf.* = mlp.bf(v);
                qb.* = @truncate(@as(u32, @bitCast(qf.*)) >> 16);
            }

            const cache_rows = try std.testing.allocator.alloc(Row, visible);
            defer std.testing.allocator.free(cache_rows);
            for (cache_rows) |*r| {
                var k: [256]f32 = undefined;
                var v: [256]f32 = undefined;
                for (&k, &v) |*ke, *ve| {
                    ke.* = (rng.float(f32) - 0.5) * 1.5;
                    ve.* = (rng.float(f32) - 0.5) * 1.5;
                }
                r.* = packRef(&k, &v);
            }

            const ids_len = t * idx.topk;
            const ids_buf = try std.testing.allocator.alloc(i32, ids_len);
            defer std.testing.allocator.free(ids_buf);
            for (0..t) |ti| {
                const row_ids = ids_buf[ti * idx.topk ..][0..idx.topk];
                for (row_ids, 0..) |*id, i| {
                    // Include an all-masked block (i in 8..16) and sparse picks across visible rows.
                    if (case.sparse and i >= 8 and i < 16) {
                        id.* = -1;
                    } else if (i < 64) {
                        id.* = @intCast(rng.uintLessThan(usize, visible - (t - 1 - ti)));
                    } else {
                        id.* = -1;
                    }
                }
            }

            const q_t = try api.newData(q_bf16.ptr, &.{ @intCast(t), n_heads * 256 }, .bfloat16);
            defer api.free(q_t);
            const cache_bytes = std.mem.sliceAsBytes(cache_rows);
            const cache_t = try api.newData(cache_bytes.ptr, &.{ @intCast(visible), fp8_row_bytes }, .uint8);
            defer api.free(cache_t);
            const ids_t = try api.newData(ids_buf.ptr, &.{ @intCast(t), idx.topk }, .int32);
            defer api.free(ids_t);
            const start_t = try api.newData(&p0, &.{1}, .int32);
            defer api.free(start_t);

            var cfg: api.KernelConfig = .{
                .grid = .{ @divExact(n_heads, 16) * 256, @intCast(t), 1 },
                .group = .{ 256, 1, 1 },
            };
            try cfg.addOutput(&.{ @intCast(t), n_heads * 256 }, .bfloat16);
            try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
            try cfg.addTemplate("FP8", .{ .boolean = true });
            const out_t = try api.launchInto(try mlp.kernel(specs[1]), &.{ q_t, cache_t, ids_t, start_t }, &cfg, api.none);
            defer api.free(out_t);
            const got_bf16 = try api.data(u16, out_t);

            var max_diff: f32 = 0;
            for (0..t) |ti| {
                const vis_ti = @as(usize, @intCast(p0)) + ti + 1;
                const picks: ?[]const i32 = if (case.sparse) ids_buf[ti * idx.topk ..][0..idx.topk] else null;
                for (0..@intCast(n_heads)) |hi| {
                    const q_slice = q_f32[(ti * @as(usize, @intCast(n_heads)) + hi) * 256 ..][0..256];
                    const exp = attendRef(q_slice, cache_rows, vis_ti, picks);
                    const got_slice = got_bf16[(ti * @as(usize, @intCast(n_heads)) + hi) * 256 ..][0..256];
                    for (exp, got_slice) |e, gb| {
                        const g: f32 = @bitCast(@as(u32, gb) << 16);
                        const d = @abs(e - g);
                        if (d > max_diff) max_diff = d;
                    }
                }
            }
            try std.testing.expect(max_diff <= 0.025);
        }
    }
}

test "mistral5_attn split and split_slab match attendRef for R=1,2,4,6,8 dense and sparse" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const n_heads: c_int = 16;
    const alloc = std.testing.allocator;
    const rps: usize = 31;

    for ([_]struct { visible: usize, sparse: bool }{
        .{ .visible = 300, .sparse = false },
        .{ .visible = 2100, .sparse = true },
    }) |case| {
        const visible = case.visible;
        const n_slabs: usize = (visible + rps - 1) / rps;
        const cache_rows = try alloc.alloc(Row, visible);
        defer alloc.free(cache_rows);
        const slab_bytes = try alloc.alloc(u8, n_slabs * 16384);
        defer alloc.free(slab_bytes);
        @memset(slab_bytes, 0);
        const page_lut = try alloc.alloc(i32, n_slabs);
        defer alloc.free(page_lut);

        var prng = std.Random.DefaultPrng.init(0x59117 ^ visible);
        const rng = prng.random();
        for (cache_rows, 0..) |*r, row_i| {
            var k: [256]f32 = undefined;
            var v: [256]f32 = undefined;
            for (&k, &v) |*ke, *ve| {
                ke.* = (rng.float(f32) - 0.5) * 1.5;
                ve.* = (rng.float(f32) - 0.5) * 1.5;
            }
            r.* = packRef(&k, &v);
            const pg = row_i / rps;
            const sub = row_i % rps;
            const slab_id = n_slabs - 1 - pg; // reverse-order slabs to verify page LUT resolution
            page_lut[pg] = @intCast(slab_id);
            const dst_off = slab_id * 16384 + sub * 528;
            @memcpy(slab_bytes[dst_off .. dst_off + 528], std.mem.asBytes(r));
        }

        const cache_t = try api.newData(std.mem.sliceAsBytes(cache_rows).ptr, &.{ @intCast(visible), fp8_row_bytes }, .uint8);
        defer api.free(cache_t);
        const slab_t = try api.newData(slab_bytes.ptr, &.{ @intCast(n_slabs), 16384 }, .uint8);
        defer api.free(slab_t);
        const lut_t = try api.newData(page_lut.ptr, &.{@intCast(n_slabs)}, .int32);
        defer api.free(lut_t);

        for ([_]usize{ 1, 2, 4, 6, 8 }) |t| {
            const p0: c_int = @intCast(visible - t);
            const q_len = t * @as(usize, @intCast(n_heads)) * 256;
            const q_f32 = try alloc.alloc(f32, q_len);
            defer alloc.free(q_f32);
            const q_bf16 = try alloc.alloc(u16, q_len);
            defer alloc.free(q_bf16);
            for (q_f32, q_bf16) |*qf, *qb| {
                qf.* = mlp.bf((rng.float(f32) - 0.5) * 1.5);
                qb.* = @truncate(@as(u32, @bitCast(qf.*)) >> 16);
            }
            const ids_buf = try alloc.alloc(i32, t * idx.topk);
            defer alloc.free(ids_buf);
            for (0..t) |ti| {
                const row_ids = ids_buf[ti * idx.topk ..][0..idx.topk];
                const vis_ti = visible - (t - 1 - ti);
                for (row_ids, 0..) |*id, i| {
                    if (case.sparse) {
                        if (i >= 128 and i < 192) {
                            id.* = -1;
                        } else {
                            id.* = @intCast(rng.uintLessThan(usize, vis_ti));
                        }
                    } else {
                        id.* = if (i < vis_ti) @intCast(i) else -1;
                    }
                }
            }

            const q_t = try api.newData(q_bf16.ptr, &.{ @intCast(t), n_heads * 256 }, .bfloat16);
            defer api.free(q_t);
            const ids_t = try api.newData(ids_buf.ptr, &.{ @intCast(t), idx.topk }, .int32);
            defer api.free(ids_t);
            const start_t = try api.newData(&p0, &.{1}, .int32);
            defer api.free(start_t);
            const meta_v = [_]i32{ p0, 0, 0, @intCast(n_slabs), @intCast(n_slabs) };
            const meta_t = try api.newData(&meta_v, &.{meta_v.len}, .int32);
            defer api.free(meta_t);

            // Regular split + reduce
            var cfg: api.KernelConfig = .{};
            const kind = try attentionConfig(&cfg, @intCast(t), n_heads, true, p0, false);
            try std.testing.expectEqual(@as(usize, 3), kind);
            const parts = try api.launch2(try mlp.kernel(specs[3]), &.{ q_t, cache_t, ids_t, start_t }, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, @intCast(t), n_heads);
            const out_reg = try api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, api.none);
            defer api.free(out_reg);

            // Slab split + reduce
            const kind_slab = try attentionConfig(&cfg, @intCast(t), n_heads, true, p0, false);
            try std.testing.expectEqual(@as(usize, 3), kind_slab);
            const parts_slab = try api.launch2(try mlp.kernel(specs[8]), &.{ q_t, slab_t, lut_t, ids_t, meta_t }, &cfg);
            defer for (parts_slab) |part| api.free(part);
            try reduceConfig(&cfg, @intCast(t), n_heads);
            const out_slab = try api.launchInto(try mlp.kernel(specs[4]), &parts_slab, &cfg, api.none);
            defer api.free(out_slab);

            const got_reg = try api.data(u16, out_reg);
            const got_slab = try api.data(u16, out_slab);
            try std.testing.expectEqualSlices(u16, got_reg, got_slab);

            var max_diff: f32 = 0;
            for (0..t) |ti| {
                const vis_ti = @as(usize, @intCast(p0)) + ti + 1;
                const picks: ?[]const i32 = if (case.sparse) ids_buf[ti * idx.topk ..][0..idx.topk] else null;
                for (0..@intCast(n_heads)) |hi| {
                    const q_slice = q_f32[(ti * @as(usize, @intCast(n_heads)) + hi) * 256 ..][0..256];
                    const exp = attendRef(q_slice, cache_rows, vis_ti, picks);
                    const got_slice = got_reg[(ti * @as(usize, @intCast(n_heads)) + hi) * 256 ..][0..256];
                    for (exp, got_slice) |e, gb| {
                        const g: f32 = @bitCast(@as(u32, gb) << 16);
                        const d = @abs(e - g);
                        if (d > max_diff) max_diff = d;
                    }
                }
            }
            try std.testing.expect(max_diff <= 0.02);
        }
    }
}
