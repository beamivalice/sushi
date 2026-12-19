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
    \\uint chunk=(n+7u)/8u, lo=sp*chunk, hi=stride==8 ? n : min(n,lo+chunk);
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

pub const attention_source =
    \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\const uint stride=8, sp=0;
++ "\n" ++ online_source ++ "\n" ++
    \\threadgroup float part[8][128];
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

const split_merge =
    \\size_t slot=(size_t(t)*N_HEADS+h)*8+sp;
    \\if(lane==0) { tmp[0][sg]=m; tmp[0][4+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY, total=0, w[4];
    \\for(uint i=0;i<4;i++) peak=max(peak,tmp[0][i]);
    \\for(uint i=0;i<4;i++) {
    \\    float mass=tmp[0][4+i];
    \\    w[i]=mass>0 ? precise::exp(tmp[0][i]-peak) : 0.f;
    \\    total+=w[i]*mass;
    \\}
    \\if(tid==0) { part_ml[slot*2]=peak; part_ml[slot*2+1]=total; }
    \\#pragma clang loop unroll(full)
    \\for(uint block=0;block<2;block++) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for(uint i=0;i<4;i++) tmp[sg][lane+32*i]=acc[4*block+i];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    float value=0;
    \\    for(uint i=0;i<4;i++) value+=w[i]*tmp[i][tid];
    \\    part_out[slot*256+block*128+tid]=value;
    \\}
;

const split_single =
    \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint h=tg/8, sp=tg%8;
    \\const uint stride=4;
++ "\n" ++ online_source ++ "\n" ++ split_merge;

// Four SIMD groups keep the same strided softmax partitions for each head.
const split_body =
    \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint h0=tg/8*heads, sp=tg%8;
    \\uint visible=uint(start[0])+t+1, n=min(visible,2048u);
    \\uint chunk=(n+7u)/8u, lo=sp*chunk, hi=min(n,lo+chunk);
    \\size_t base=(size_t(t)*N_HEADS+h0)*256;
    \\float query[heads][8], values[heads][8]={}, peaks[heads], masses[heads]={};
    \\for(uint r=0;r<heads;r++) {
    \\    for(uint i=0;i<8;i++) query[r][i]=float(q[base+r*256+lane+32*i]);
    \\    peaks[r]=-INFINITY;
    \\}
    \\// Each lane fetches one sparse ID for the next 32 iterations.
    \\uint pick=0;
    \\for(uint p=lo+sg;p<hi;p+=4) {
    \\    uint offset=((p-lo)/4)%32;
    \\    if(!offset && visible>2048 && p+lane*4<hi) pick=uint(ids[size_t(t)*2048u+p+lane*4]);
    \\    uint j=visible<=2048 ? p : simd_broadcast(pick,offset);
    \\    if(j>=visible) continue;
    \\    float kv[16];
    \\    const device uchar* row=cache+size_t(j)*528;
    \\    const device float* scales=reinterpret_cast<const device float*>(row+512);
    \\    #pragma clang loop unroll(full)
    \\    for(uint i=0;i<16;i++) kv[i]=m5_decode(row[32*i+lane])*scales[i/4];
    \\    #pragma clang loop unroll(full)
    \\    for(uint r=0;r<heads;r++) {
    \\        float dotp=0;
    \\        for(uint i=0;i<8;i++) dotp+=query[r][i]*kv[i];
    \\        float s=simd_sum(dotp)*0.0625f, next=max(s,peaks[r]);
    \\        float a=masses[r]>0 ? precise::exp(peaks[r]-next) : 0.f, b=precise::exp(s-next);
    \\        for(uint i=0;i<8;i++) values[r][i]=a*values[r][i]+b*kv[8+i];
    \\        masses[r]=masses[r]*a+b;
    \\        peaks[r]=next;
    \\    }
    \\}
    \\#pragma clang loop unroll(full)
    \\for(uint r=0;r<heads;r++) {
    \\    if(r) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    uint h=h0+r;
    \\    float m=peaks[r], z=masses[r];
    \\    const thread float* acc=values[r];
++ "\n" ++ split_merge ++ "\n" ++
    \\}
;

const split_source =
    \\threadgroup float tmp[4][128];
    \\if(!FP8) {
++ "\n" ++ split_single ++ "\n" ++
    \\} else if(threadgroups_per_grid.x==N_HEADS*8u) {
    \\constexpr uint heads=1;
++ "\n" ++ split_body ++ "\n" ++
    \\} else if(threadgroups_per_grid.x==N_HEADS*4u) {
    \\constexpr uint heads=2;
++ "\n" ++ split_body ++ "\n" ++
    \\} else {
    \\constexpr uint heads=4;
++ "\n" ++ split_body ++ "\n" ++
    \\}
;

const reduce_source =
    \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint d=thread_position_in_threadgroup.x;
    \\size_t row=size_t(t)*N_HEADS+h;
    \\float peak=-INFINITY, total=0, val=0;
    \\for(uint i=0;i<8;i++) peak=max(peak,part_ml[row*16+i*2]);
    \\for(uint i=0;i<8;i++) {
    \\    size_t slot=row*8+i;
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

/// GPUs without NAX, sixteen heads of one token a threadgroup over 32-key blocks: FP32 SIMD matrices on the exactly decoded
/// rows (`QK^T` eight keys a group, `PV` 64 channels a group) between one shared online softmax.
pub const simd_source =
    \\const uint h0=threadgroup_position_in_grid.x*16, t=threadgroup_position_in_grid.y;
    \\const uint tid=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
    \\const uint visible=uint(start[0])+t+1, n=min(visible,2048u);
    \\const size_t base=(size_t(t)*N_HEADS+h0)*256;
    \\const uint fr=((lane>>2)&4)+((lane>>1)&3), fc=((lane>>1)&4)+2*(lane&1);
    \\threadgroup bfloat Qs[16*256];
    \\threadgroup uchar Ks[32*256], Vs[32*256];
    \\threadgroup float Sc[32*4], Ps[16*33], Al[16];
    \\threadgroup uint Ok[32];
    \\for(uint i=tid;i<16*64;i+=128) reinterpret_cast<threadgroup bfloat4*>(Qs)[i]=reinterpret_cast<const device bfloat4*>(q+base)[i];
    \\float m=-INFINITY, l=0;
    \\simdgroup_float8x8 acc[2][8];
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<2;i++)
    \\    #pragma clang loop unroll(full)
    \\    for(uint j=0;j<8;j++) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    \\for(uint b=0;b<n;b+=32){
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    {
    \\        const uint r=tid/4, q4=tid%4, p=b+r;
    \\        const uint j=p<n ? (visible<=2048u ? p : uint(ids[size_t(t)*2048u+p])) : visible;
    \\        const bool ok=j<visible;
    \\        const device uint4* src=reinterpret_cast<const device uint4*>(cache+size_t(ok?j:0)*528+q4*128);
    \\        threadgroup uint4* dst=reinterpret_cast<threadgroup uint4*>((q4<2?Ks:Vs)+r*256+(q4&1)*128);
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<8;i++) dst[i]=ok?src[i]:uint4(0);
    \\        Sc[r*4+q4]=ok?reinterpret_cast<const device float*>(cache+size_t(j)*528+512)[q4]:0.f;
    \\        if(q4==0) Ok[r]=ok;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    {
    \\        // Four interleaved channel chains a score: one 256-term chain rounds visibly more often than a SIMD sum.
    \\        simdgroup_float8x8 s0[4],s1[4];
    \\        #pragma clang loop unroll(full)
    \\        for(uint i=0;i<4;i++) s0[i]=s1[i]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    \\        const uint k0=8*sg+fc;
    \\        for(uint ch0=0;ch0<256;ch0+=32){
    \\            #pragma clang loop unroll(full)
    \\            for(uint i=0;i<4;i++){
    \\                const uint ch=ch0+8*i, g=ch/128;
    \\                simdgroup_float8x8 a0,a1,bk;
    \\                a0.thread_elements()[0]=float(Qs[fr*256+ch+fc]);
    \\                a0.thread_elements()[1]=float(Qs[fr*256+ch+fc+1]);
    \\                a1.thread_elements()[0]=float(Qs[(fr+8)*256+ch+fc]);
    \\                a1.thread_elements()[1]=float(Qs[(fr+8)*256+ch+fc+1]);
    \\                bk.thread_elements()[0]=m5_decode(Ks[k0*256+ch+fr])*Sc[k0*4+g];
    \\                bk.thread_elements()[1]=m5_decode(Ks[(k0+1)*256+ch+fr])*Sc[(k0+1)*4+g];
    \\                simdgroup_multiply_accumulate(s0[i],a0,bk,s0[i]);
    \\                simdgroup_multiply_accumulate(s1[i],a1,bk,s1[i]);
    \\            }
    \\        }
    \\        const float2 t0=float2(s0[0].thread_elements()[0],s0[0].thread_elements()[1])+float2(s0[1].thread_elements()[0],s0[1].thread_elements()[1])+(float2(s0[2].thread_elements()[0],s0[2].thread_elements()[1])+float2(s0[3].thread_elements()[0],s0[3].thread_elements()[1]));
    \\        const float2 t1=float2(s1[0].thread_elements()[0],s1[0].thread_elements()[1])+float2(s1[1].thread_elements()[0],s1[1].thread_elements()[1])+(float2(s1[2].thread_elements()[0],s1[2].thread_elements()[1])+float2(s1[3].thread_elements()[0],s1[3].thread_elements()[1]));
    \\        const bool o0=Ok[k0], o1=Ok[k0+1];
    \\        Ps[fr*33+k0]=o0?t0.x*0.0625f:-INFINITY;
    \\        Ps[fr*33+k0+1]=o1?t0.y*0.0625f:-INFINITY;
    \\        Ps[(fr+8)*33+k0]=o0?t1.x*0.0625f:-INFINITY;
    \\        Ps[(fr+8)*33+k0+1]=o1?t1.y*0.0625f:-INFINITY;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    {
    \\        const uint h=tid/8, k4=(tid%8)*4;
    \\        threadgroup float* row=Ps+h*33+k4;
    \\        float4 sv=float4(row[0],row[1],row[2],row[3]);
    \\        float peak=max(max(sv.x,sv.y),max(sv.z,sv.w));
    \\        peak=max(peak,simd_shuffle_xor(peak,ushort(1)));
    \\        peak=max(peak,simd_shuffle_xor(peak,ushort(2)));
    \\        peak=max(peak,simd_shuffle_xor(peak,ushort(4)));
    \\        const float next=max(m,peak);
    \\        const float alpha=l>0 ? precise::exp(m-next) : 0.f;
    \\        const float4 p=select(precise::exp(sv-next),float4(0),sv==-INFINITY);
    \\        float sum=(p.x+p.y)+(p.z+p.w);
    \\        sum+=simd_shuffle_xor(sum,ushort(1));
    \\        sum+=simd_shuffle_xor(sum,ushort(2));
    \\        sum+=simd_shuffle_xor(sum,ushort(4));
    \\        l=l*alpha+sum;
    \\        m=next;
    \\        row[0]=p.x; row[1]=p.y; row[2]=p.z; row[3]=p.w;
    \\        if(tid%8==0) Al[h]=alpha;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    {
    \\        const float al0=Al[fr], al1=Al[fr+8];
    \\        #pragma clang loop unroll(full)
    \\        for(uint cf=0;cf<8;cf++){
    \\            acc[0][cf].thread_elements()[0]*=al0;
    \\            acc[0][cf].thread_elements()[1]*=al0;
    \\            acc[1][cf].thread_elements()[0]*=al1;
    \\            acc[1][cf].thread_elements()[1]*=al1;
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for(uint kk=0;kk<4;kk++){
    \\            simdgroup_float8x8 p0,p1;
    \\            simdgroup_load(p0,Ps+8*kk,33);
    \\            simdgroup_load(p1,Ps+8*33+8*kk,33);
    \\            const uint vk=8*kk+fr;
    \\            #pragma clang loop unroll(full)
    \\            for(uint cf=0;cf<8;cf++){
    \\                const uint ch=64*sg+8*cf+fc;
    \\                const float sc=Sc[vk*4+2+ch/128];
    \\                simdgroup_float8x8 bv;
    \\                bv.thread_elements()[0]=m5_decode(Vs[vk*256+ch])*sc;
    \\                bv.thread_elements()[1]=m5_decode(Vs[vk*256+ch+1])*sc;
    \\                simdgroup_multiply_accumulate(acc[0][cf],p0,bv,acc[0][cf]);
    \\                simdgroup_multiply_accumulate(acc[1][cf],p1,bv,acc[1][cf]);
    \\            }
    \\        }
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(tid%8==0) Al[tid/8]=l;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const float l0=Al[fr], l1=Al[fr+8];
    \\#pragma clang loop unroll(full)
    \\for(uint cf=0;cf<8;cf++){
    \\    const uint ch=64*sg+8*cf+fc;
    \\    const float2 v0=float2(acc[0][cf].thread_elements()[0],acc[0][cf].thread_elements()[1]), v1=float2(acc[1][cf].thread_elements()[0],acc[1][cf].thread_elements()[1]);
    \\    *reinterpret_cast<device bfloat2*>(out+base+fr*256+ch)=bfloat2(l0>0?v0/l0:float2(0));
    \\    *reinterpret_cast<device bfloat2*>(out+base+(fr+8)*256+ch)=bfloat2(l1>0?v1/l1:float2(0));
    \\}
;

pub const specs: []const mlp.custom.KernelSpec = &.{
    .{ .name = "sushi_m5_kv_write", .source = store_source, .header = idx.fp8_header, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("start", .int32) }, .outputs = &.{output("cache", .uint8)}, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
    .{ .name = "sushi_m5_sparse_mqa", .source = attention_source, .header = idx.fp8_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_mma", .source = mma_source, .nax = true, .header = mma_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_split", .source = split_source, .header = idx.fp8_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{ output("part_out", .float32), output("part_ml", .float32) }, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_reduce", .source = reduce_source, .inputs = &.{ input("part_out", .float32), input("part_ml", .float32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{.{ .name = "N_HEADS", .kind = .fc_int }} },
    .{ .name = "sushi_m5_sparse_mqa_simd", .source = simd_source, .header = idx.fp8_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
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
        inline 1, 2, 5 => |i| return api.launchInto(try mlp.kernel(specs[i]), &inputs, &cfg, dst),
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
    if (!nax and fp8 and @rem(n_heads, 16) == 0 and t >= 16) {
        cfg.* = .{ .grid = .{ @divExact(n_heads, 16) * 128, t, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(&.{ t, n_heads * 256 }, .bfloat16);
        try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
        try cfg.addTemplate("FP8", .{ .boolean = fp8 });
        return 5;
    }
    if (split) {
        const splits: c_int = 8;
        // Keep enough independent groups for narrow decode. Wider batches share each decoded row.
        const group_heads: c_int = if (!fp8 or t < 3) 1 else if (n_heads * t < 96) 2 else 4;
        cfg.* = .{ .grid = .{ @divExact(n_heads, group_heads) * splits * 128, t, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(&.{ t, n_heads, splits, 256 }, .float32);
        try cfg.addOutput(&.{ t, n_heads, splits, 2 }, .float32);
        try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
    } else {
        try reduceConfig(cfg, t, n_heads);
        if (mma) {
            cfg.grid[0] = @divExact(n_heads, 16) * 256;
        }
    }
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    return if (mma) 2 else if (split) 3 else 1;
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
    try std.testing.expectEqual(1, try attentionConfig(&scalar, 16, 32, false, 4096, false));
    try std.testing.expectEqual([3]c_int{ 32 * 256, 16, 1 }, scalar.grid);
    var simd: api.KernelConfig = .{};
    try std.testing.expectEqualStrings("sushi_m5_sparse_mqa_simd", specs[try attentionConfig(&simd, 16, 32, true, 4096, false)].name);
    try std.testing.expectEqual([3]c_int{ 2 * 128, 16, 1 }, simd.grid);
    try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, simd.group);
    try std.testing.expectEqual(1, try attentionConfig(&simd, 16, 17, true, 4096, false));
    for ([_]c_int{ 1, 2, 4, 8, 16, 32, 17 }) |heads| {
        for ([_]bool{ true, false }) |fp8| {
            for ([_]c_int{ 1, 2, 3, 5, 6, 7, 15, 16, 19 }) |t| {
                var cfg: api.KernelConfig = .{};
                const spec = specs[try attentionConfig(&cfg, t, heads, fp8, 255 - t, true)];
                const fallback = heads < 16 or heads == 17 or t < 16;
                try std.testing.expectEqualStrings(if (fallback) "sushi_m5_sparse_mqa" else "sushi_m5_sparse_mqa_mma", spec.name);
                try std.testing.expectEqual([3]c_int{ if (fallback) heads * 256 else @divExact(heads, 16) * 256, t, 1 }, cfg.grid);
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
                    const groups = if (!fp8 or t < 3) heads else if (heads == 16 and t < 6) @as(c_int, 8) else @divExact(heads, 4);
                    try std.testing.expectEqual([3]c_int{ groups * 8 * 128, t, 1 }, long.grid);
                    try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, long.group);
                    try std.testing.expectEqual(fp8, long.targs[1].value.boolean);
                    try std.testing.expectEqual(2, long.n_out);
                    for ([_]c_int{ 256, 2 }, 0..) |width, i| {
                        try std.testing.expectEqualSlices(c_int, &.{ t, heads, 8, width }, long.out_shapes[i][0..long.out_ndims[i]]);
                        try std.testing.expectEqual(.float32, long.out_dtypes[i]);
                    }
                    try reduceConfig(&long, t, heads);
                    try std.testing.expectEqual(cfg.grid, long.grid);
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
        var parts: [8]Partial = undefined;
        const chunk = (ids.len + 7) / 8;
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

test "mistral5 SIMD prefill MQA matches attendRef across the dense and sparse ranges" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const heads = 16;
    const t = 20;
    const p0 = 2040;
    const cap = p0 + t;
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(23);
    const r = prng.random();
    const cache_rows = try a.alloc(Row, cap);
    defer a.free(cache_rows);
    for (cache_rows) |*row| {
        var k: [256]f32 = undefined;
        var v: [256]f32 = undefined;
        for (&k) |*x| x.* = r.floatNorm(f32) * 2;
        for (&v) |*x| x.* = r.floatNorm(f32);
        row.* = packRef(&k, &v);
    }
    const q_host = try a.alloc(u16, t * heads * 256);
    defer a.free(q_host);
    for (q_host) |*x| x.* = @intCast(@as(u32, @bitCast(mlp.bf(r.floatNorm(f32)))) >> 16);
    const kv_host = try a.alloc(u16, t * 256);
    defer a.free(kv_host);
    for (kv_host) |*x| x.* = @intCast(@as(u32, @bitCast(mlp.bf(r.floatNorm(f32)))) >> 16);
    // Rows past the 2048-key budget attend a shuffled pick list with a few holes.
    const ids = try a.alloc(i32, t * idx.topk);
    defer a.free(ids);
    for (0..t) |row| {
        const picks = ids[row * idx.topk ..][0..idx.topk];
        for (picks, 0..) |*id, i| id.* = @intCast(i);
        r.shuffle(i32, picks);
        picks[3] = -1;
        picks[700] = @intCast(p0 + row);
    }
    const cache = try api.newData(std.mem.sliceAsBytes(cache_rows).ptr, &.{ cap, fp8_row_bytes }, .uint8);
    defer api.free(cache);
    const q = try api.newData(q_host.ptr, &.{ t, heads * 256 }, .bfloat16);
    defer api.free(q);
    const kv = try api.newData(kv_host.ptr, &.{ t, 256 }, .bfloat16);
    defer api.free(kv);
    const picks = try api.newData(ids.ptr, &.{ t, idx.topk }, .int32);
    defer api.free(picks);
    const out = try attention(q, kv, kv, cache, p0, picks);
    defer api.free(out);
    const got = try api.data(u16, out);
    @memcpy(std.mem.sliceAsBytes(cache_rows), try api.data(u8, cache));
    for (0..t) |row| {
        const visible = p0 + row + 1;
        for (0..heads) |h| {
            var query: [256]f32 = undefined;
            for (&query, q_host[(row * heads + h) * 256 ..][0..256]) |*dst, bits| dst.* = @bitCast(@as(u32, bits) << 16);
            const want = attendRef(&query, cache_rows, visible, if (visible > idx.topk) ids[row * idx.topk ..][0..idx.topk] else null);
            for (want, got[(row * heads + h) * 256 ..][0..256]) |w, bits| {
                const v: f32 = @bitCast(@as(u32, bits) << 16);
                try std.testing.expect(@abs(v - w) <= 1.0 / 64.0 * @max(1, @abs(w)));
            }
        }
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
