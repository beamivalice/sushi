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

fn metaDecl(comptime slab: bool, comptime batch: bool) []const u8 {
    if (slab) return
    \\uint visible=uint(meta[0])+t+1u, n=min(visible,2048u);
    \\uint mode=uint(meta[1]), lut_off=uint(meta[2]), max_pages=uint(meta[3]), n_slabs=uint(meta[4]);
    ;
    if (batch) return
    \\int4 _bm=reinterpret_cast<const device int4*>(meta)[t];
    \\uint _slot=uint(_bm.x), visible=uint(_bm.y), n=min(visible,2048u), _ids_t=uint(_bm.z);
    \\const device uchar* cache=_slot==0u?cache0:_slot==1u?cache1:_slot==2u?cache2:_slot==3u?cache3:_slot==4u?cache4:_slot==5u?cache5:_slot==6u?cache6:cache7;
    \\const device int* ids=_slot==0u?ids0:_slot==1u?ids1:_slot==2u?ids2:_slot==3u?ids3:_slot==4u?ids4:_slot==5u?ids5:_slot==6u?ids6:ids7;
    ;
    return
    \\uint visible=uint(start[0])+t+1u, n=min(visible,2048u);
    ;
}

fn idsRowExpr(comptime batch: bool) []const u8 {
    return if (batch) "_ids_t" else "t";
}

fn rowPtrExpr(comptime slab: bool, comptime row_var: []const u8, comptime fp8_expr: []const u8) []const u8 {
    if (slab) return "m5_slab_ptr(cache," ++ row_var ++ "," ++ fp8_expr ++ ")";
    if (std.mem.eql(u8, fp8_expr, "true")) return "cache+size_t(" ++ row_var ++ ")*528u";
    return "cache+size_t(" ++ row_var ++ ")*(" ++ fp8_expr ++ " ? 528u : 1024u)";
}

fn batchedRowLoopHead(
    comptime slab: bool,
    comptime batch: bool,
    comptime lo_expr: ?[]const u8,
    comptime hi_expr: []const u8,
    comptime step_expr: []const u8,
    comptime fp8_expr: []const u8,
) []const u8 {
    const init_p = if (lo_expr) |lo| lo ++ "+sg" else "sg";
    const delta_p = if (lo_expr) |lo| "(p-" ++ lo ++ ")" else "p";
    const ir = idsRowExpr(batch);
    if (slab) {
        return "uint pick_pr=0xffffffffu;\n" ++
            "for(uint p=" ++ init_p ++ ";p<" ++ hi_expr ++ ";p+=" ++ step_expr ++ ") {\n" ++
            "    uint offset=(" ++ delta_p ++ "/" ++ step_expr ++ ")%32u;\n" ++
            "    if(!offset && p+lane*" ++ step_expr ++ "<" ++ hi_expr ++ ") {\n" ++
            "        int raw_id=(mode==0u && visible<=2048u) ? int(p+lane*" ++ step_expr ++ ") : ids[size_t(" ++ ir ++ ")*2048u+p+lane*" ++ step_expr ++ "];\n" ++
            "        pick_pr=m5_slab_resolve_id(page_lut,raw_id,visible,mode,lut_off,max_pages,n_slabs," ++ fp8_expr ++ ");\n" ++
            "    }\n" ++
            "    uint pr=simd_broadcast(pick_pr,offset);\n" ++
            "    if(pr==0xffffffffu) continue;\n" ++
            "    const device uchar* row_base=" ++ rowPtrExpr(true, "pr", fp8_expr) ++ ";";
    }
    return "// Each lane fetches one sparse ID for the next 32 iterations.\n" ++
        "uint pick=0;\n" ++
        "for(uint p=" ++ init_p ++ ";p<" ++ hi_expr ++ ";p+=" ++ step_expr ++ ") {\n" ++
        "    uint offset=(" ++ delta_p ++ "/" ++ step_expr ++ ")%32u;\n" ++
        "    if(!offset && visible>2048u && p+lane*" ++ step_expr ++ "<" ++ hi_expr ++ ") pick=uint(ids[size_t(" ++ ir ++ ")*2048u+p+lane*" ++ step_expr ++ "]);\n" ++
        "    uint j=visible<=2048u ? p : simd_broadcast(pick,offset);\n" ++
        "    if(j>=visible) continue;\n" ++
        "    const device uchar* row_base=" ++ rowPtrExpr(false, "j", fp8_expr) ++ ";";
}

fn storeSource(comptime slab: bool, comptime batch: bool) []const u8 {
    const row_setup = if (slab)
        \\uint start_row=uint(meta[0]), n_slabs=uint(meta[2]);
        \\uint abs_row=start_row+t;
        \\uint start_page=FP8 ? (mulhi(start_row,0x84210843u)>>4u) : (start_row>>4u);
        \\uint page_id=FP8 ? (mulhi(abs_row,0x84210843u)>>4u) : (abs_row>>4u);
        \\uint sub_row=FP8 ? (abs_row-page_id*31u) : (abs_row&15u);
        \\int slab_i=phys_pages[page_id-start_page];
        \\if (slab_i<0 || uint(slab_i)>=n_slabs) return;
        \\device uchar* row_base=slab_pool+size_t(uint(slab_i))*16384u+size_t(sub_row)*(FP8 ? 528u : 1024u);
    else if (batch)
        \\uint _slot=uint(meta[t*2u]), _dst_row=uint(meta[t*2u+1u]);
        \\device uchar* cache=_slot==0u?slot0:_slot==1u?slot1:_slot==2u?slot2:_slot==3u?slot3:_slot==4u?slot4:_slot==5u?slot5:_slot==6u?slot6:slot7;
        \\device uchar* row_base=cache+size_t(_dst_row)*(FP8 ? 528u : 1024u);
    else
        \\device uchar* row_base=cache+size_t(start[0]+t)*(FP8 ? 528u : 1024u);
    ;
    return
    \\uint g=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint lane=thread_position_in_threadgroup.x;
    ++ "\n" ++ row_setup ++ "\n" ++
        \\const device bfloat16_t* src=(g<2?k:v)+size_t(t)*256u+(g%2)*128u;
        \\bfloat4 qv=((reinterpret_cast<size_t>(src)&7u)==0u)
        \\    ? *reinterpret_cast<const device bfloat4*>(src+lane*4u)
        \\    : bfloat4(src[lane*4u],src[lane*4u+1u],src[lane*4u+2u],src[lane*4u+3u]);
        \\if (FP8) {
        \\    float4 a=float4(qv);
        \\    float peak=max(max(abs(a.x),abs(a.y)),max(abs(a.z),abs(a.w)));
        \\    float scale=m5_scale(simd_max(peak));
        \\    if(lane==0) reinterpret_cast<device float*>(row_base+512u)[g]=scale;
        \\    uchar4 out_b=scale==0 ? uchar4(0) : uchar4(m5_encode(a.x/scale),m5_encode(a.y/scale),m5_encode(a.z/scale),m5_encode(a.w/scale));
        \\    *reinterpret_cast<device uchar4*>(row_base+g*128u+lane*4u)=out_b;
        \\} else {
        \\    device bfloat16_t* dst=reinterpret_cast<device bfloat16_t*>(row_base+g*256u+lane*8u);
        \\    if ((reinterpret_cast<size_t>(dst)&7u)==0u) {
        \\        *reinterpret_cast<device bfloat4*>(dst)=qv;
        \\    } else {
        \\        dst[0]=qv.x; dst[1]=qv.y; dst[2]=qv.z; dst[3]=qv.w;
        \\    }
        \\}
    ;
}

fn onlineSource(comptime slab: bool, comptime batch: bool) []const u8 {
    const ir = idsRowExpr(batch);
    const loop_head = if (slab)
        batchedRowLoopHead(true, batch, "lo", "hi", "stride", "FP8")
    else
        "for(uint p=lo+sg;p<hi;p+=stride) {\n" ++
            "    uint j=visible<=2048u ? p : uint(ids[size_t(" ++ ir ++ ")*2048u+p]);\n" ++
            "    if(j>=visible) continue;\n" ++
            "    const device uchar* row_base=cache+size_t(j)*(FP8 ? 528u : 1024u);";
    return
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    ++ "\n" ++ metaDecl(slab, batch) ++ "\n" ++
        \\uint chunk=(stride==8u) ? n : (n+15u)/16u, lo=sp*chunk, hi=stride==8 ? n : min(n,lo+chunk);
        \\size_t base=size_t(t)*size_t(N_HEADS)*256u+size_t(h)*256u;
        \\float query[8], acc[8]={};
        \\#pragma clang loop unroll(full)
        \\for(uint i=0;i<8;i++) query[i]=float(q[base+lane+32*i]);
        \\float m=-INFINITY,z=0;
    ++ "\n" ++ loop_head ++ "\n" ++
        \\    float dotp=0;
        \\    if (FP8) {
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
        \\        const device bfloat16_t* row=reinterpret_cast<const device bfloat16_t*>(row_base)+lane;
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
}

fn attentionMerge(
    comptime m_expr: []const u8,
    comptime z_expr: []const u8,
    comptime val_expr: []const u8,
    comptime out_base: []const u8,
) []const u8 {
    return "if(lane==0) { part[0][sg]=" ++ m_expr ++ "; part[0][8+sg]=" ++ z_expr ++ "; }\n" ++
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
    ++ "\nfor(uint i=0;i<4;i++) part[sg][lane+32*i]=" ++ val_expr ++ "[i];\n" ++
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(tid<128) {
        \\    float value=0;
        \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid];
    ++ "\n    out[" ++ out_base ++ "+tid]=bfloat16_t(total>0 ? value/total : 0);\n" ++
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
    ++ "\nfor(uint i=0;i<4;i++) part[sg][lane+32*i]=" ++ val_expr ++ "[4+i];\n" ++
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(tid>=128) {
        \\    float value=0;
        \\    for(uint i=0;i<8;i++) value+=w[i]*part[i][tid-128];
    ++ "\n    out[" ++ out_base ++ "+tid]=bfloat16_t(total>0 ? value/total : 0);\n" ++
        \\}
    ;
}

fn attentionSingle(comptime slab: bool, comptime batch: bool) []const u8 {
    return
    \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\const uint stride=8, sp=0;
    ++ "\n" ++ onlineSource(slab, batch) ++ "\n" ++ attentionMerge("m", "z", "acc", "base");
}

// Share each FP8 KV row load and decode across 2 query heads.
fn attentionGroup2(comptime slab: bool, comptime batch: bool) []const u8 {
    return
    \\uint h0=threadgroup_position_in_grid.x*2u, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    ++ "\n" ++ metaDecl(slab, batch) ++ "\n" ++
        \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
        \\bfloat16_t query[2][8];
        \\float values[2][8]={}, peaks[2], masses[2]={};
        \\#pragma clang loop unroll(full)
        \\for(uint r=0;r<2;r++) {
        \\    #pragma clang loop unroll(full)
        \\    for(uint i=0;i<8;i++) query[r][i]=q[base+r*256u+lane+32*i];
        \\    peaks[r]=-INFINITY;
        \\}
    ++ "\n" ++ batchedRowLoopHead(slab, batch, null, "n", "8u", "true") ++ "\n" ++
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
    ++ "\n" ++ attentionMerge("peaks[r]", "masses[r]", "values[r]", "base+r*256u") ++ "\n" ++
        \\}
    ;
}

fn smat16Resolve(comptime slab: bool, comptime batch: bool, comptime p_expr: []const u8, comptime slot_expr: []const u8) []const u8 {
    const ir = idsRowExpr(batch);
    if (slab) {
        return "    idx_tg[" ++ slot_expr ++ "][tid]=(" ++ p_expr ++ "<n) ? m5_slab_resolve(page_lut,ids," ++ ir ++ "," ++ p_expr ++ ",visible,mode,lut_off,max_pages,n_slabs,true) : 0xffffffffu;";
    }
    return "    uint j=(" ++ p_expr ++ "<n) ? (visible<=2048u ? " ++ p_expr ++ " : uint(ids[size_t(" ++ ir ++ ")*2048u+" ++ p_expr ++ "])) : 0xffffffffu;\n" ++
        "    idx_tg[" ++ slot_expr ++ "][tid]=(j<visible) ? j : 0xffffffffu;";
}

// 16-head FP8 MQA via simdgroup_half8x8 -> float (BK=8, 2 H x 4 D SGs, 6,848 B TG <= 8 KiB).
// Warps 0..3 load K and warps 4..7 load V concurrently as 16B uint4 (1 row/thread, overlapping
// V DRAM latency with K-MMA + softmax), raw E4M3->half4 decode for K (scale folded in FP32
// after QK), 128-thread parallel softmax (1 thread per (head, key)), double-buffered idx_tg.
fn attentionSmat16(comptime slab: bool, comptime batch: bool) []const u8 {
    return
    \\uint h0=threadgroup_position_in_grid.x*16u, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid&31u, sg=tid>>5u;
    \\uint sg_h=sg&1u, sg_d=sg>>1u;
    ++ "\n" ++ metaDecl(slab, batch) ++ "\n" ++
        \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
        \\constexpr uint KV_STRIDE=264u, S_STRIDE=8u, S_D=8u*S_STRIDE, S_H=4u*S_D;
        \\constexpr uint P_STRIDE=8u, P_H=8u*P_STRIDE;
        \\threadgroup uchar* tg_raw=reinterpret_cast<threadgroup uchar*>(tg_mem);
        \\threadgroup half (*kv_tg)[KV_STRIDE]=reinterpret_cast<threadgroup half (*)[KV_STRIDE]>(tg_raw);
        \\threadgroup float* s_tg=reinterpret_cast<threadgroup float*>(tg_raw+4224u);
        \\threadgroup half* p_tg=reinterpret_cast<threadgroup half*>(tg_raw+6272u);
        \\threadgroup float (*kscale_tg)[8]=reinterpret_cast<threadgroup float (*)[8]>(tg_raw+6528u);
        \\threadgroup float* alpha_tg=reinterpret_cast<threadgroup float*>(tg_raw+6592u);
        \\threadgroup float* m_tg=reinterpret_cast<threadgroup float*>(tg_raw+6656u);
        \\threadgroup float* z_tg=reinterpret_cast<threadgroup float*>(tg_raw+6720u);
        \\threadgroup uint (*idx_tg)[8]=reinterpret_cast<threadgroup uint (*)[8]>(tg_raw+6784u);
        \\uint is_v=tid>>7u;
        \\uint ki=(tid&127u)>>4u, kl=tid&15u;
        \\simdgroup_matrix<half,8,8> q_mat[8];
        \\#pragma clang loop unroll(full)
        \\for(uint hh=0;hh<2u;hh++) {
        \\    if(!is_v) {
        \\        const device bfloat4* qp=reinterpret_cast<const device bfloat4*>(q+base+(hh*8u+ki)*256u+kl*16u);
        \\        #pragma clang loop unroll(full)
        \\        for(uint i=0;i<4u;i++) {
        \\            *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+i*4u])=half4(clamp(float4(qp[i]),float4(-65504.0f),float4(65504.0f)));
        \\        }
        \\    }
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
        \\}
        \\if(tid<8u) {
    ++ "\n" ++ smat16Resolve(slab, batch, "tid", "0") ++ "\n" ++
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\uint row_i=((lane>>2u)&4u)|((lane>>1u)&3u);
        \\uint col_j=((lane>>1u)&4u)|((lane&1u)<<1u);
        \\uint sm_h=tid>>3u, sm_hh=sm_h>>3u, sm_hr=sm_h&7u, sm_c=tid&7u;
        \\uint cur=0u;
        \\for(uint p0=0;p0<n;p0+=8u) {
        \\    uint pr=idx_tg[cur][ki];
        \\    uint4 raw=uint4(0u);
        \\    float sc=0.0f;
        \\    if(pr!=0xffffffffu) {
    ++ "\n        const device uchar* row=" ++ rowPtrExpr(slab, "pr", "true") ++ ";\n" ++
        \\        sc=reinterpret_cast<const device float*>(row+512u)[is_v*2u+(kl>>3u)];
        \\        raw=*reinterpret_cast<const device uint4*>(row+is_v*256u+kl*16u);
        \\    }
        \\    if(!is_v) {
        \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+0u])=m5_decode_raw_h4(as_type<uchar4>(raw.x));
        \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+4u])=m5_decode_raw_h4(as_type<uchar4>(raw.y));
        \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+8u])=m5_decode_raw_h4(as_type<uchar4>(raw.z));
        \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+12u])=m5_decode_raw_h4(as_type<uchar4>(raw.w));
        \\        if((kl&7u)==0u) kscale_tg[kl>>3u][ki]=sc*16.0f;
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    simdgroup_float8x8 s_acc=make_filled_simdgroup_matrix<float,8,8>(0.0f);
        \\    #pragma clang loop unroll(full)
        \\    for(uint k=0;k<8u;k++) {
        \\        simdgroup_matrix<half,8,8> k0;
        \\        simdgroup_load(k0,&kv_tg[0][sg_d*64u+k*8u],KV_STRIDE,ulong2(0,0),true);
        \\        simdgroup_multiply_accumulate(s_acc,q_mat[k],k0,s_acc);
        \\    }
        \\    simdgroup_store(s_acc,&s_tg[sg_h*S_H+sg_d*S_D],S_STRIDE);
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if(tid<128u) {
        \\        uint off=sm_hh*S_H+sm_hr*S_STRIDE+sm_c;
        \\        float s01=s_tg[off]+s_tg[off+S_D];
        \\        float s23=s_tg[off+2u*S_D]+s_tg[off+3u*S_D];
        \\        bool valid=(idx_tg[cur][sm_c]!=0xffffffffu);
        \\        float sv=valid ? (s01*kscale_tg[0][sm_c]+s23*kscale_tg[1][sm_c]) : -INFINITY;
        \\        float block_max=sv;
        \\        block_max=max(block_max,simd_shuffle_xor(block_max,4));
        \\        block_max=max(block_max,simd_shuffle_xor(block_max,2));
        \\        block_max=max(block_max,simd_shuffle_xor(block_max,1));
        \\        float prev_m=m_tg[sm_h], prev_z=z_tg[sm_h];
        \\        float next_m=max(prev_m,block_max);
        \\        float w=(block_max>-INFINITY && valid) ? precise::exp(sv-next_m) : 0.0f;
        \\        p_tg[sm_h*P_STRIDE+sm_c]=half(w);
        \\        float block_z=w;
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
        \\    if(tid<8u) {
        \\        uint p=p0+8u+tid;
    ++ "\n    " ++ smat16Resolve(slab, batch, "p", "nxt") ++ "\n" ++
        \\    }
        \\    if(is_v) {
        \\        float vsc=sc*256.0f;
        \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+0u])=half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(raw.x)))*vsc,float4(-65504.0f),float4(65504.0f)));
        \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+4u])=half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(raw.y)))*vsc,float4(-65504.0f),float4(65504.0f)));
        \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+8u])=half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(raw.z)))*vsc,float4(-65504.0f),float4(65504.0f)));
        \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+12u])=half4(clamp(float4(m5_decode_raw_h4(as_type<uchar4>(raw.w)))*vsc,float4(-65504.0f),float4(65504.0f)));
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    float a=alpha_tg[sg_h*8u+row_i];
        \\    simdgroup_matrix<half,8,8> p_mat;
        \\    simdgroup_load(p_mat,&p_tg[sg_h*P_H],P_STRIDE);
        \\    #pragma clang loop unroll(full)
        \\    for(uint k=0;k<8u;k++) {
        \\        o_mat[k].thread_elements()[0]*=a;
        \\        o_mat[k].thread_elements()[1]*=a;
        \\        simdgroup_matrix<half,8,8> v0;
        \\        simdgroup_load(v0,&kv_tg[0][sg_d*64u+k*8u],KV_STRIDE);
        \\        simdgroup_multiply_accumulate(o_mat[k],p_mat,v0,o_mat[k]);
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
}

fn attentionSource(comptime slab: bool, comptime batch: bool) []const u8 {
    return
    \\alignas(16) threadgroup uint4 tg_mem[428];
    \\if(FP8 && threadgroups_per_grid.x*16u==uint(N_HEADS)) {
    ++ "\n" ++ attentionSmat16(slab, batch) ++ "\n" ++
        \\} else if(FP8 && threadgroups_per_grid.x*2u==uint(N_HEADS)) {
        \\threadgroup float (*part)[128]=reinterpret_cast<threadgroup float (*)[128]>(tg_mem);
    ++ "\n" ++ attentionGroup2(slab, batch) ++ "\n" ++
        \\} else {
        \\threadgroup float (*part)[128]=reinterpret_cast<threadgroup float (*)[128]>(tg_mem);
    ++ "\n" ++ attentionSingle(slab, batch) ++ "\n" ++
        \\}
    ;
}

const split_merge_head =
    \\size_t slot=(size_t(t)*N_HEADS+h)*16u+sp;
    \\if(lane==0) { tmp_mz[0][sg]=m; tmp_mz[0][4+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY, total=0, w[4];
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) peak=max(peak,tmp_mz[0][i]);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) {
    \\    float mass=tmp_mz[0][4+i];
    \\    w[i]=mass>0 ? precise::exp(tmp_mz[0][i]-peak) : 0.f;
    \\    total+=w[i]*mass;
    \\}
    \\if(tid==0) { part_ml[slot*2]=peak; part_ml[slot*2+1]=total; }
;

const split_merge =
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<8;i++) {
    \\    uint c=lane+32u*i;
    \\    tmp[sg][c+(c>>5u)]=acc[i];
    \\}
    \\size_t slot=(size_t(t)*N_HEADS+h)*16u+sp;
    \\if(lane==0) { tmp_mz[0][sg]=m; tmp_mz[0][4+sg]=z; }
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY, total=0, w[4];
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) peak=max(peak,tmp_mz[0][i]);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) {
    \\    float mass=tmp_mz[0][4+i];
    \\    w[i]=mass>0 ? precise::exp(tmp_mz[0][i]-peak) : 0.f;
    \\    total+=w[i]*mass;
    \\}
    \\if(tid==0) { part_ml[slot*2]=peak; part_ml[slot*2+1]=total; }
    \\#pragma clang loop unroll(full)
    \\for(uint block=0;block<2;block++) {
    \\    uint c=block*128u+tid;
    \\    uint cp=c+(c>>5u);
    \\    float value=w[0]*tmp[0][cp]+w[1]*tmp[1][cp]+w[2]*tmp[2][cp]+w[3]*tmp[3][cp];
    \\    part_out[slot*256u+c]=value;
    \\}
;

const split_merge_c8 =
    \\if(r) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\{
    \\    uint base0=qoff+(lane>>2u);
    \\    #pragma clang loop unroll(full)
    \\    for(uint j=0;j<4;j++) {
    \\        tmp[sg][base0+j]=val0[r][j];
    \\        tmp[sg][base0+4u+j]=val1[r][j];
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float peak=-INFINITY, total=0, w[4];
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) peak=max(peak,tmp_mz[r][i]);
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<4;i++) {
    \\    float mass=tmp_mz[r][4+i];
    \\    w[i]=mass>0 ? precise::exp(tmp_mz[r][i]-peak) : 0.f;
    \\    total+=w[i]*mass;
    \\}
    \\size_t slot=(size_t(t)*N_HEADS+h)*16u+sp;
    \\if(tid==0) { part_ml[slot*2]=peak; part_ml[slot*2+1]=total; }
    \\#pragma clang loop unroll(full)
    \\for(uint block=0;block<2;block++) {
    \\    uint c=block*128u+tid;
    \\    uint cp=c+(c>>5u);
    \\    float value=w[0]*tmp[0][cp]+w[1]*tmp[1][cp]+w[2]*tmp[2][cp]+w[3]*tmp[3][cp];
    \\    part_out[slot*256u+c]=value;
    \\}
;

fn splitSingle(comptime slab: bool, comptime batch: bool) []const u8 {
    return
    \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint h=tg/16, sp=tg%16;
    \\const uint stride=4;
    ++ "\n" ++ onlineSource(slab, batch) ++ "\n" ++ split_merge;
}

// Four SIMD groups keep the same strided softmax partitions for each head.
// Each lane owns 8 contiguous channels (lane*8..lane*8+7) for coalesced uint2 KV loads,
// branchless m5_decode_raw_h4, and hoisted per-half K/V scales.
fn splitBody(comptime slab: bool, comptime batch: bool) []const u8 {
    return
    \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
    \\uint h0=(tg/16u)*heads, sp=tg%16u;
    ++ "\n" ++ metaDecl(slab, batch) ++ "\n" ++
        \\uint chunk=(n+15u)/16u, lo=sp*chunk, hi=min(n,lo+chunk);
        \\uint half_idx=lane>>4u, qoff=lane*8u;
        \\size_t base=(size_t(t)*size_t(N_HEADS)+h0)*256u;
        \\ushort4 q0[heads], q1[heads];
        \\float val0[heads][4], val1[heads][4];
        \\float peaks[heads], masses[heads];
        \\#pragma clang loop unroll(full)
        \\for(uint r=0;r<heads;r++) {
        \\    const device ushort4* qp=reinterpret_cast<const device ushort4*>(q+base+r*256u+qoff);
        \\    q0[r]=qp[0]; q1[r]=qp[1];
        \\    #pragma clang loop unroll(full)
        \\    for(uint j=0;j<4;j++) { val0[r][j]=0.f; val1[r][j]=0.f; }
        \\    peaks[r]=-INFINITY; masses[r]=0.f;
        \\}
    ++ "\n" ++ batchedRowLoopHead(slab, batch, "lo", "hi", "4u", "true") ++ "\n" ++
        \\    uint2 k_raw=*reinterpret_cast<const device uint2*>(row_base+qoff);
        \\    const device float* scales=reinterpret_cast<const device float*>(row_base+512u);
        \\    float k_sc=scales[half_idx]*16.0f;
        \\    float dots[heads];
        \\    {
        \\        half4 hk0=m5_decode_raw_h4(as_type<uchar4>(k_raw.x));
        \\        #pragma clang loop unroll(full)
        \\        for(uint r=0;r<heads;r++) {
        \\            ushort4 qv=q0[r];
        \\            dots[r]=as_type<float>(uint(qv.x)<<16u)*float(hk0.x)
        \\                   +as_type<float>(uint(qv.y)<<16u)*float(hk0.y)
        \\                   +as_type<float>(uint(qv.z)<<16u)*float(hk0.z)
        \\                   +as_type<float>(uint(qv.w)<<16u)*float(hk0.w);
        \\        }
        \\    }
        \\    {
        \\        half4 hk1=m5_decode_raw_h4(as_type<uchar4>(k_raw.y));
        \\        #pragma clang loop unroll(full)
        \\        for(uint r=0;r<heads;r++) {
        \\            ushort4 qv=q1[r];
        \\            dots[r]+=as_type<float>(uint(qv.x)<<16u)*float(hk1.x)
        \\                    +as_type<float>(uint(qv.y)<<16u)*float(hk1.y)
        \\                    +as_type<float>(uint(qv.z)<<16u)*float(hk1.z)
        \\                    +as_type<float>(uint(qv.w)<<16u)*float(hk1.w);
        \\        }
        \\    }
        \\    float a_arr[heads], bv_arr[heads];
        \\    #pragma clang loop unroll(full)
        \\    for(uint r=0;r<heads;r++) {
        \\        float s=simd_sum(dots[r]*k_sc), next=max(s,peaks[r]);
        \\        float a=masses[r]>0.f ? precise::exp(peaks[r]-next) : 0.f;
        \\        float b=precise::exp(s-next);
        \\        a_arr[r]=a;
        \\        bv_arr[r]=b;
        \\        masses[r]=masses[r]*a+b;
        \\        peaks[r]=next;
        \\    }
        \\    uint2 v_raw=*reinterpret_cast<const device uint2*>(row_base+256u+qoff);
        \\    float v_sc=scales[2u+half_idx]*256.0f;
        \\    {
        \\        half4 hv0=m5_decode_raw_h4(as_type<uchar4>(v_raw.x));
        \\        #pragma clang loop unroll(full)
        \\        for(uint r=0;r<heads;r++) {
        \\            float a=a_arr[r], bs=bv_arr[r]*v_sc;
        \\            val0[r][0]=a*val0[r][0]+bs*float(hv0.x);
        \\            val0[r][1]=a*val0[r][1]+bs*float(hv0.y);
        \\            val0[r][2]=a*val0[r][2]+bs*float(hv0.z);
        \\            val0[r][3]=a*val0[r][3]+bs*float(hv0.w);
        \\        }
        \\    }
        \\    {
        \\        half4 hv1=m5_decode_raw_h4(as_type<uchar4>(v_raw.y));
        \\        #pragma clang loop unroll(full)
        \\        for(uint r=0;r<heads;r++) {
        \\            float a=a_arr[r], bs=bv_arr[r]*v_sc;
        \\            val1[r][0]=a*val1[r][0]+bs*float(hv1.x);
        \\            val1[r][1]=a*val1[r][1]+bs*float(hv1.y);
        \\            val1[r][2]=a*val1[r][2]+bs*float(hv1.z);
        \\            val1[r][3]=a*val1[r][3]+bs*float(hv1.w);
        \\        }
        \\    }
        \\}
        \\if(lane==0) {
        \\    #pragma clang loop unroll(full)
        \\    for(uint r=0;r<heads;r++) { tmp_mz[r][sg]=peaks[r]; tmp_mz[r][4+sg]=masses[r]; }
        \\}
        \\#pragma clang loop unroll(full)
        \\for(uint r=0;r<heads;r++) {
        \\    uint h=h0+r;
    ++ "\n" ++ split_merge_c8 ++ "\n" ++
        \\}
    ;
}

fn splitSource(comptime slab: bool, comptime batch: bool) []const u8 {
    return
    \\threadgroup float tmp[4][264];
    \\threadgroup float tmp_mz[2][8];
    \\if(!FP8) {
    ++ "\n" ++ splitSingle(slab, batch) ++ "\n" ++
        \\} else if(threadgroups_per_grid.x==N_HEADS*16u) {
        \\constexpr uint heads=1;
    ++ "\n" ++ splitBody(slab, batch) ++ "\n" ++
        \\} else {
        \\constexpr uint heads=2;
    ++ "\n" ++ splitBody(slab, batch) ++ "\n" ++
        \\}
    ;
}

const reduce_source =
    \\uint h=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
    \\uint d=thread_position_in_threadgroup.x;
    \\uint lane=d&31u;
    \\size_t row=size_t(t)*N_HEADS+h;
    \\float2 ml=(lane<16u) ? reinterpret_cast<const device float2*>(part_ml)[row*16u+lane] : float2(-INFINITY,0.f);
    \\float peak=simd_max(ml.x);
    \\float w=(lane<16u && ml.y>0.f) ? precise::exp(ml.x-peak) : 0.f;
    \\float total=simd_sum(w*ml.y);
    \\float val=0.f;
    \\const device float* po=part_out+(row*16u)*256u+d;
    \\#pragma clang loop unroll(full)
    \\for(uint i=0;i<16;i++) {
    \\    val+=simd_broadcast(w,i)*po[i*256u];
    \\}
    \\out[row*256u+d]=bfloat16_t(total>0.f ? val/total : 0.f);
;

const raw_decode_header =
    \\inline half4 m5_decode_raw_h4(uchar4 x) {
    \\    ushort4 m=ushort4(x)&ushort(127);
    \\    ushort4 bits=(m<<7)|((ushort4(x)&ushort(128))<<8);
    \\    return select(as_type<half4>(bits),half4(NAN),m==ushort(127));
    \\}
;

const mma_header = idx.fp8_header ++ "\n" ++ raw_decode_header ++ "\n" ++
    \\inline float4 m5_kv4(const device uchar* p,uint d,bool fp8) {
    \\    if(fp8) {
    \\        const device float* scales=reinterpret_cast<const device float*>(p+512u);
    \\        return m5_decode(*reinterpret_cast<const device uchar4*>(p+d))*scales[d/128u];
    \\    }
    \\    return float4(reinterpret_cast<const device bfloat4*>(p)[d/4u]);
    \\}
;

fn mmaSource(comptime slab: bool) []const u8 {
    const row_fn = if (slab)
        \\auto row = [&](uint p) -> uint {
        \\    if(p>=n) return 0xffffffffu;
        \\    return m5_slab_resolve(page_lut,ids,t,p,visible,mode,lut_off,max_pages,n_slabs,FP8);
        \\};
    else
        \\auto row = [&](uint p) -> uint {
        \\    if(p>=n) return 0xffffffffu;
        \\    uint j=visible<=2048u ? p : uint(ids[size_t(t)*2048+p]);
        \\    return j<visible ? j : 0xffffffffu;
        \\};
    ;
    return
    \\uint h0=threadgroup_position_in_grid.x*16, t=threadgroup_position_in_grid.y;
    \\uint tid=thread_position_in_threadgroup.x, sg=tid/32, lane=tid%32;
    ++ "\n" ++ metaDecl(slab, false) ++ "\n" ++
        \\size_t base=(size_t(t)*N_HEADS+h0)*256;
        \\uint r=((lane>>2)&4)|((lane>>1)&3), c=(((lane>>2)&2)|(lane&1))*4, d=sg*32;
        \\uint h=tid/16, sub=tid%16;
        \\alignas(16) threadgroup float scratch[2048];
    ++ "\n" ++ row_fn ++ "\n" ++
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
        \\    uint my_pr=row(b+lane);
        \\    auto s=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>,metal::remove_addrspace_t<decltype(kb)>,float>();
        \\    #pragma clang loop unroll(full)
        \\    for(uint i=0;i<16;i++) s[i]=0;
        \\    uint pr4[4];
        \\    #pragma clang loop unroll(full)
        \\    for(uint i=0;i<4;i++) {
        \\        uint k=simd_shuffle(my_pr,r+8*i);
        \\        pr4[i]=k;
        \\        if(FP8) {
        \\            bfloat4 x0(0), x1(0);
        \\            if(k!=0xffffffffu) {
    ++ "\n                const device uchar* kp=" ++ rowPtrExpr(slab, "k", "true") ++ ";\n" ++
        \\                float ksc=reinterpret_cast<const device float*>(kp+512u)[sg>>2u]*256.0f;
        \\                uint2 raw=*reinterpret_cast<const device uint2*>(kp+d+c*2);
        \\                x0=bfloat4(float4(m5_decode_raw_h4(as_type<uchar4>(raw.x)))*ksc);
        \\                x1=bfloat4(float4(m5_decode_raw_h4(as_type<uchar4>(raw.y)))*ksc);
        \\            }
        \\            #pragma clang loop unroll(full)
        \\            for(uint j=0;j<4;j++) { kb[i*4+j]=x0[j]; kb[16+i*4+j]=x1[j]; }
        \\        } else {
        \\            for(uint a=0;a<2;a++) {
    ++ "\n                bfloat4 x=(k!=0xffffffffu) ? bfloat4(m5_kv4(" ++ rowPtrExpr(slab, "k", "false") ++ ",d+c*2+a*4,false)) : bfloat4(0);\n" ++
        \\                for(uint j=0;j<4;j++) kb[a*16+i*4+j]=x[j];
        \\            }
        \\        }
        \\    }
        \\    op.run(qa,kb,s);
        \\
        \\    // Reduce eight partial dots in two 16-key passes through the same 8 KiB.
        \\    uint valid_mask=uint(static_cast<uint64_t>(simd_ballot(my_pr!=0xffffffffu)));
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
        \\        score[a]=((valid_mask>>(a*16u+sub))&1u) ? dot*0.0625f : -INFINITY;
        \\        if(a==0) threadgroup_barrier(mem_flags::mem_threadgroup);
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
        \\    // sub==h means tid==h*17: mod-256 equals tid (zero cross-thread WAR) and gcd(17,32)==1 (1w bank-free).
        \\    if(sub==h) scratch[512+tid]=alpha;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    float a0=scratch[512+r*17u];
        \\    float a1=scratch[512+(r+8u)*17u];
        \\    #pragma clang loop unroll(full)
        \\    for(uint i=0;i<16;i++) acc[i]*=((i/4)&1) ? a1 : a0;
        \\    #pragma clang loop unroll(full)
        \\    for(uint i=0;i<4;i++) {
        \\        float4 p=*reinterpret_cast<threadgroup float4*>(scratch+(i/2)*256+(r+8*(i&1))*16+c);
        \\        for(uint j=0;j<4;j++) {
        \\            pa[i*4+j]=bfloat(p[j]);
        \\            residual[i*4+j]=bfloat(p[j]-float(bfloat(p[j])));
        \\        }
        \\    }
        \\
        \\    // Load V directly from L1 via the 4 shuffled K row IDs (9->5 barriers, 14->12 shuffles, 0 vs TG traffic).
        \\    #pragma clang loop unroll(full)
        \\    for(uint rk=0;rk<4u;rk++) {
        \\        uint kv=pr4[rk];
        \\        bfloat4 v0(0), v1(0);
        \\        if(kv!=0xffffffffu) {
    ++ "\n            const device uchar* vp=" ++ rowPtrExpr(slab, "kv", "FP8") ++ ";\n" ++
        \\            if(FP8) {
        \\                float vsc=reinterpret_cast<const device float*>(vp+512u)[2u+(sg>>2u)]*256.0f;
        \\                uint raw0=*reinterpret_cast<const device uint*>(vp+256u+d+c);
        \\                uint raw1=*reinterpret_cast<const device uint*>(vp+256u+d+c+16u);
        \\                v0=bfloat4(float4(m5_decode_raw_h4(as_type<uchar4>(raw0)))*vsc);
        \\                v1=bfloat4(float4(m5_decode_raw_h4(as_type<uchar4>(raw1)))*vsc);
        \\            } else {
        \\                v0=bfloat4(m5_kv4(vp,256u+d+c,false));
        \\                v1=bfloat4(m5_kv4(vp,256u+d+c+16u,false));
        \\            }
        \\        }
        \\        uint base_v=(rk>>1u)*16u+(rk&1u)*4u;
        \\        #pragma clang loop unroll(full)
        \\        for(uint j=0;j<4u;j++) {
        \\            vb[base_v+j]=v0[j];
        \\            vb[base_v+8u+j]=v1[j];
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
}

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
;

const slab_attn_header = attn_header ++ "\n" ++ slab_helpers;
const slab_split_header = split_header ++ "\n" ++ slab_helpers;
const slab_mma_header = mma_header ++ "\n" ++ slab_helpers;

pub const batch_wave = 8;

pub const store_source = storeSource(false, false);
pub const attention_source = attentionSource(false, false);
pub const mma_source = mmaSource(false);
const split_source = splitSource(false, false);
pub const store_slab_source = storeSource(true, false);
pub const attention_slab_source = attentionSource(true, false);
pub const mma_slab_source = mmaSource(true);
const split_slab_source = splitSource(true, false);
pub const store_batch_source = storeSource(false, true);
pub const attention_batch_source = attentionSource(false, true);
const split_batch_source = splitSource(false, true);

const batch_attn_inputs: []const mlp.custom.InputSlot = &.{
    input("q", .bfloat16),
    input("cache0", .uint8),
    input("cache1", .uint8),
    input("cache2", .uint8),
    input("cache3", .uint8),
    input("cache4", .uint8),
    input("cache5", .uint8),
    input("cache6", .uint8),
    input("cache7", .uint8),
    input("ids0", .int32),
    input("ids1", .int32),
    input("ids2", .int32),
    input("ids3", .int32),
    input("ids4", .int32),
    input("ids5", .int32),
    input("ids6", .int32),
    input("ids7", .int32),
    input("meta", .int32),
};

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
    .{ .name = "sushi_m5_kv_write_batch", .source = store_batch_source, .header = idx.fp8_header, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("meta", .int32) }, .outputs = &.{ output("slot0", .uint8), output("slot1", .uint8), output("slot2", .uint8), output("slot3", .uint8), output("slot4", .uint8), output("slot5", .uint8), output("slot6", .uint8), output("slot7", .uint8) }, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
    .{ .name = "sushi_m5_sparse_mqa_batch", .source = attention_batch_source, .header = attn_header, .inputs = batch_attn_inputs, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    .{ .name = "sushi_m5_sparse_mqa_split_batch", .source = split_batch_source, .header = split_header, .inputs = batch_attn_inputs, .outputs = &.{ output("part_out", .float32), output("part_ml", .float32) }, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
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

pub fn writeKvBatch(k: A, v: A, caches: []const A, kv_meta: A, fp8: bool) !void {
    if (caches.len < 2 or caches.len > batch_wave) return error.TensorShape;
    const k_dims = api.getShape(k);
    if (k_dims.len != 2 or k_dims[0] <= 0) return error.TensorShape;
    const t = k_dims[0];
    try mlp.check(k, .bfloat16, &.{ t, 256 });
    try mlp.check(v, .bfloat16, &.{ t, 256 });
    var dsts: [batch_wave]A = undefined;
    var cfg: api.KernelConfig = .{ .grid = .{ 128, t, 1 }, .group = .{ 32, 1, 1 } };
    for (0..batch_wave) |i| {
        const c = caches[@min(i, caches.len - 1)];
        dsts[i] = c;
        try cfg.addOutput(api.getShape(c), .uint8);
    }
    try cfg.addTemplate("FP8", .{ .boolean = fp8 });
    try api.launchInPlace(try mlp.kernel(specs[9]), &.{ k, v, kv_meta }, &cfg, &dsts);
}

/// Write K/V for a wave of 1..8 resident requests in one dispatch, then batch contiguous
/// attention runs (`split_batch` + shared `reduce`, or `single_batch`) directly into `out`.
pub fn attentionWave(
    q: A,
    k: A,
    v: A,
    caches: []const A,
    positions: []const c_int,
    row_counts: []const c_int,
    picks: []const ?A,
    kv_meta: A,
    out: A,
    row_off: c_int,
) !void {
    if (caches.len == 0 or caches.len > batch_wave or positions.len != caches.len or row_counts.len != caches.len or picks.len != caches.len) return error.TensorShape;
    const qv = try validateQuery(q);
    const out_dims = api.getShape(out);
    if (out_dims.len != 2 or out_dims[1] != qv.n_heads * 256 or api.dtype(out) != .bfloat16 or row_off < 0 or row_off > out_dims[0] - qv.t) return error.TensorShape;
    const c0_dims = api.getShape(caches[0]);
    if (c0_dims.len != 2) return error.TensorShape;
    const row_bytes = c0_dims[1];
    if (row_bytes != fp8_row_bytes and row_bytes != bf16_row_bytes) return error.TensorShape;
    const fp8 = row_bytes == fp8_row_bytes;
    var req_offs: [batch_wave]c_int = undefined;
    var total_rows: c_int = 0;
    for (0..caches.len) |i| {
        const c_dims = api.getShape(caches[i]);
        if (c_dims.len != 2 or c_dims[1] != row_bytes) return error.TensorShape;
        try idx.capacity(caches[i], row_bytes, positions[i], row_counts[i]);
        if (picks[i]) |ids| try mlp.check(ids, .int32, &.{ row_counts[i], idx.topk }) else if (positions[i] > idx.topk - row_counts[i]) return error.MissingIndices;
        req_offs[i] = total_rows;
        total_rows += row_counts[i];
    }
    if (total_rows != qv.t) return error.TensorShape;
    try mlp.check(k, .bfloat16, &.{ qv.t, 256 });
    try mlp.check(v, .bfloat16, &.{ qv.t, 256 });
    try mlp.check(kv_meta, .int32, &.{qv.t * 2});
    if (caches.len == 1) return attentionInto(q, k, v, caches[0], positions[0], picks[0], out, row_off);
    try writeKvBatch(k, v, caches, kv_meta, fp8);

    const view = @import("mistral5_model.zig").rows;
    const nax = @import("sushi_device").current().has(.matrix_g17);
    const Mode = enum { single, isolated, split };
    var modes: [batch_wave]Mode = undefined;
    for (0..caches.len) |i| {
        const t_i = row_counts[i];
        const p0 = positions[i];
        modes[i] = if (nax and @rem(qv.n_heads, 16) == 0 and t_i >= 16)
            .isolated
        else if (usesSplit(t_i, qv.n_heads, p0))
            (if (p0 < 255) .isolated else .split)
        else
            .single;
    }

    var i: usize = 0;
    while (i < caches.len) {
        const mode = modes[i];
        var j = i + 1;
        if (mode != .isolated) {
            while (j < caches.len and modes[j] == mode) : (j += 1) {}
        }
        const run_len = j - i;
        const r_start: usize = @intCast(req_offs[i]);
        const r_end: usize = if (j < caches.len) @intCast(req_offs[j]) else @intCast(qv.t);
        const run_rows: c_int = @intCast(r_end - r_start);
        const q_run = try view(q, r_start, r_end);
        defer api.free(q_run);
        const dst_run = try view(out, @intCast(@as(usize, @intCast(row_off)) + r_start), @intCast(@as(usize, @intCast(row_off)) + r_end));
        defer api.free(dst_run);

        if (run_len == 1) {
            const p0 = positions[i];
            const start = try api.newData(&p0, &.{1}, .int32);
            defer api.free(start);
            api.free(try dispatchCausal(false, q_run, caches[i], api.none, picks[i], start, .{p0}, run_rows, qv.n_heads, fp8, dst_run));
        } else {
            const meta_len = @as(usize, @intCast(run_rows)) * 4;
            const meta_buf = try std.heap.c_allocator.alloc(i32, meta_len);
            defer std.heap.c_allocator.free(meta_buf);
            var mr: usize = 0;
            for (0..run_len) |s| {
                const p0 = positions[i + s];
                const t_s: usize = @intCast(row_counts[i + s]);
                for (0..t_s) |lt| {
                    meta_buf[mr * 4 + 0] = @intCast(s);
                    meta_buf[mr * 4 + 1] = p0 + @as(c_int, @intCast(lt)) + 1;
                    meta_buf[mr * 4 + 2] = @intCast(lt);
                    meta_buf[mr * 4 + 3] = 0;
                    mr += 1;
                }
            }
            const meta_arr = try api.newData(meta_buf.ptr, &.{@intCast(meta_len)}, .int32);
            defer api.free(meta_arr);
            var inputs: [18]A = undefined;
            inputs[0] = q_run;
            for (0..batch_wave) |s| {
                const idx_s = i + @min(s, run_len - 1);
                inputs[1 + s] = caches[idx_s];
                inputs[9 + s] = picks[idx_s] orelse meta_arr;
            }
            inputs[17] = meta_arr;
            var cfg: api.KernelConfig = .{};
            if (mode == .split) {
                const splits: c_int = 16;
                const group_heads: c_int = if (!fp8) 1 else 2;
                cfg = .{ .grid = .{ @divExact(qv.n_heads, group_heads) * splits * 128, run_rows, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{ run_rows, qv.n_heads, splits, 256 }, .float32);
                try cfg.addOutput(&.{ run_rows, qv.n_heads, splits, 2 }, .float32);
                try cfg.addTemplate("N_HEADS", .{ .int = qv.n_heads });
                try cfg.addTemplate("FP8", .{ .boolean = fp8 });
                const parts = try api.launch2(try mlp.kernel(specs[11]), &inputs, &cfg);
                defer for (parts) |part| api.free(part);
                try reduceConfig(&cfg, run_rows, qv.n_heads);
                api.free(try api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, dst_run));
            } else {
                try reduceConfig(&cfg, run_rows, qv.n_heads);
                if (fp8 and @rem(qv.n_heads, 16) == 0) {
                    cfg.grid[0] = @divExact(qv.n_heads, 16) * 256;
                } else if (fp8 and @rem(qv.n_heads, 2) == 0) {
                    cfg.grid[0] = @divExact(qv.n_heads, 2) * 256;
                }
                try cfg.addTemplate("FP8", .{ .boolean = fp8 });
                api.free(try api.launchInto(try mlp.kernel(specs[10]), &inputs, &cfg, dst_run));
            }
        }
        i = j;
    }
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

fn validateQuery(q: A) !struct { t: c_int, n_heads: c_int } {
    const q_dims = api.getShape(q);
    if (q_dims.len != 2 or q_dims[0] <= 0 or q_dims[1] <= 0 or @rem(q_dims[1], 256) != 0 or api.dtype(q) != .bfloat16) return error.TensorShape;
    const n_heads = @divExact(q_dims[1], 256);
    if (n_heads > 128) return error.TensorShape;
    return .{ .t = q_dims[0], .n_heads = n_heads };
}

fn dispatchAttention(comptime spec_base: usize, inputs: []const A, t: c_int, n_heads: c_int, fp8: bool, p0: c_int, dst: A) !A {
    var cfg: api.KernelConfig = .{};
    switch (try attentionConfig(&cfg, t, n_heads, fp8, p0, @import("sushi_device").current().has(.matrix_g17))) {
        inline 1, 2 => |i| return api.launchInto(try mlp.kernel(specs[spec_base + i - 1]), inputs, &cfg, dst),
        3 => {
            const parts = try api.launch2(try mlp.kernel(specs[spec_base + 2]), inputs, &cfg);
            defer for (parts) |part| api.free(part);
            try reduceConfig(&cfg, t, n_heads);
            return api.launchInto(try mlp.kernel(specs[4]), &parts, &cfg, dst);
        },
        else => unreachable,
    }
}

// Match single-token precision on each side of the first split row. KV and the
// page LUT stay absolute, while queries, explicit IDs and destinations are row-local.
fn dispatchCausal(
    comptime slab: bool,
    q: A,
    cache: A,
    page_lut: A,
    ids: ?A,
    meta: A,
    meta_v: [if (slab) 5 else 1]i32,
    t: c_int,
    n_heads: c_int,
    fp8: bool,
    dst: A,
) !A {
    const p0 = meta_v[0];
    const spec_base = if (slab) 6 else 1;
    if (p0 >= 255 or !usesSplit(t, n_heads, p0)) {
        const inputs = if (slab) [_]A{ q, cache, page_lut, ids orelse meta, meta } else [_]A{ q, cache, ids orelse meta, meta };
        return dispatchAttention(spec_base, &inputs, t, n_heads, fp8, p0, dst);
    }

    if (dst.ctx != null) try mlp.check(dst, .bfloat16, &.{ t, n_heads * 256 });
    const t_lo: c_int = 255 - p0;
    const t_hi: c_int = t - t_lo;
    var hi = meta_v;
    hi[0] = 255;
    const meta_hi = try api.newData(&hi, &.{hi.len}, .int32);
    defer api.free(meta_hi);

    const rows = @import("mistral5_model.zig").rows;
    var parts = [_]A{ api.none, api.none };
    defer for (parts) |part| api.free(part);
    for ([_]c_int{ t_lo, t_hi }, [_]A{ meta, meta_hi }, 0..) |count, start, i| {
        const off: usize = if (i == 0) 0 else @intCast(t_lo);
        const end = off + @as(usize, @intCast(count));
        const query = try rows(q, off, end);
        defer api.free(query);
        const picks = if (ids) |a| try rows(a, off, end) else api.none;
        defer api.free(picks);
        const out = if (dst.ctx != null) try rows(dst, off, end) else api.none;
        defer api.free(out);
        const indices = if (ids != null) picks else start;
        const inputs = if (slab) [_]A{ query, cache, page_lut, indices, start } else [_]A{ query, cache, indices, start };
        parts[i] = try dispatchAttention(spec_base, &inputs, count, n_heads, fp8, if (i == 0) p0 else hi[0], out);
    }
    return if (dst.ctx != null) api.retain(dst) else api.concat(&parts, 0);
}

fn attentionImpl(q: A, k: A, v: A, cache: A, p0: c_int, picks: ?A, dst: A) !A {
    const qv = try validateQuery(q);
    if (picks) |ids| try mlp.check(ids, .int32, &.{ qv.t, idx.topk }) else if (p0 > idx.topk - qv.t) return error.MissingIndices;
    const start = try writeKvStart(k, v, cache, p0, qv.t);
    defer api.free(start);
    const fp8 = api.getShape(cache)[1] == fp8_row_bytes;
    return dispatchCausal(false, q, cache, api.none, picks, start, .{p0}, qv.t, qv.n_heads, fp8, dst);
}

fn reduceConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int) !void {
    cfg.* = .{ .grid = .{ n_heads * 256, t, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{ t, n_heads * 256 }, .bfloat16);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
}

fn usesSplit(t: c_int, n_heads: c_int, p0: c_int) bool {
    return @rem(n_heads, 16) == 0 and t < 16 and p0 + t >= 256;
}

fn attentionConfig(cfg: *api.KernelConfig, t: c_int, n_heads: c_int, fp8: bool, p0: c_int, nax: bool) !usize {
    const mma = nax and @rem(n_heads, 16) == 0 and t >= 16;
    const split = usesSplit(t, n_heads, p0);
    if (split) {
        const splits: c_int = 16;
        // Keep max 2 heads per threadgroup so register pressure stays low for high occupancy.
        const group_heads: c_int = if (!fp8 or (!nax and t == 1 and n_heads <= 16)) 1 else 2;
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
    const qv = try validateQuery(q);
    if (ids) |id_arr| try mlp.check(id_arr, .int32, &.{ qv.t, idx.topk }) else if (mode != 0 or p0 > idx.topk - qv.t) return error.MissingIndices;
    const meta_v = [_]i32{ p0, mode, lut_off, max_pages, n_slabs };
    const meta_arr = try api.newData(&meta_v, &.{meta_v.len}, .int32);
    defer api.free(meta_arr);
    return dispatchCausal(true, q, slab_pool, page_lut, ids, meta_arr, meta_v, qv.t, qv.n_heads, fp8, dst);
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

fn partialRefImpl(comptime RowT: type, q: *const [256]f32, cache: []const RowT, visible: usize, picks: ?[]const i32, first: usize, stride: usize) Partial {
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
        for (q, 0..) |a, i| {
            const kv = if (RowT == Row) idx.decode(row.data[i]) * row.scales[i / 128] else row.k[i];
            s += mlp.bf(a) * kv;
        }
        s /= 16;
        const next = @max(m, s);
        const a = if (z > 0) @exp(m - next) else 0;
        const b = @exp(s - next);
        for (&y, 0..) |*r, i| {
            const vv = if (RowT == Row) idx.decode(row.data[256 + i]) * row.scales[2 + i / 128] else row.v[i];
            r.* = r.* * a + b * vv;
        }
        z = z * a + b;
        m = next;
    }
    return .{ .y = y, .m = m, .z = z };
}

fn partialRef(q: *const [256]f32, cache: []const Row, visible: usize, picks: ?[]const i32, first: usize, stride: usize) Partial {
    return partialRefImpl(Row, q, cache, visible, picks, first, stride);
}

/// Single head BF16 KV (MTP when fp8_kv_cache=false), explicit subset when picks are supplied.
pub fn attendBf16Ref(q: *const [256]f32, cache: []const Bf16Row, visible: usize, picks: ?[]const i32) [256]f32 {
    return partialRefImpl(Bf16Row, q, cache, visible, picks, 0, 1).finish();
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
    // Non-NAX split-MQA launch geometry: n_heads=16, t=1, fp8=true uses group_heads=1 (16*16*128),
    // while n_heads=32, t=1 and n_heads=16, t=2 keep group_heads=2.
    const non_nax_cases = [_]struct { t: c_int, heads: c_int, p0: c_int, expected_grid_x: c_int }{
        .{ .t = 1, .heads = 16, .p0 = 255, .expected_grid_x = 16 * 16 * 128 },
        .{ .t = 1, .heads = 32, .p0 = 255, .expected_grid_x = 16 * 16 * 128 },
        .{ .t = 2, .heads = 16, .p0 = 254, .expected_grid_x = 8 * 16 * 128 },
    };
    for (non_nax_cases) |c| {
        var cfg: api.KernelConfig = .{};
        const selected = specs[try attentionConfig(&cfg, c.t, c.heads, true, c.p0, false)];
        try std.testing.expectEqualStrings("sushi_m5_sparse_mqa_split", selected.name);
        try std.testing.expectEqual([3]c_int{ c.expected_grid_x, c.t, 1 }, cfg.grid);
        try std.testing.expectEqual([3]c_int{ 128, 1, 1 }, cfg.group);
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
        const decoded_rows = try alloc.alloc(Bf16Row, visible);
        defer alloc.free(decoded_rows);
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
            var dr = &decoded_rows[row_i];
            for (0..256) |i| {
                dr.k[i] = idx.decode(r.data[i]) * r.scales[i / 128];
                dr.v[i] = idx.decode(r.data[256 + i]) * r.scales[2 + i / 128];
            }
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
                    const exp = attendBf16Ref(q_slice, decoded_rows, vis_ti, picks);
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

test "mistral5_attn attentionWave matches serial attention across mixed single, split, and sparse slots" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const alloc = std.testing.allocator;
    const n_heads: c_int = 16;
    // Partial wave (4 < 8): slot 0 single dense (p0=12), slot 1..2 contiguous split (p0=260, p0=310), slot 3 sparse split (p0=2060).
    const positions = [_]c_int{ 12, 260, 310, 2060 };
    const row_counts = [_]c_int{ 2, 1, 3, 2 };
    const total_rows: usize = 8;
    const max_cap: usize = 2070;

    var rng_s = std.Random.DefaultPrng.init(0x57a1_2026);
    const rng = rng_s.random();

    var caches_ser: [4]A = undefined;
    var caches_wave: [4]A = undefined;
    var n_init: usize = 0;
    defer for (0..n_init) |i| {
        api.free(caches_ser[i]);
        api.free(caches_wave[i]);
    };
    const cache_bytes = try alloc.alloc(u8, max_cap * fp8_row_bytes);
    defer alloc.free(cache_bytes);
    for (0..4) |s_idx| {
        @memset(cache_bytes, 0);
        const cap_rows: usize = @intCast(positions[s_idx] + row_counts[s_idx] + 2);
        const k_init = try alloc.alloc(u16, @as(usize, @intCast(positions[s_idx])) * 256);
        defer alloc.free(k_init);
        const v_init = try alloc.alloc(u16, @as(usize, @intCast(positions[s_idx])) * 256);
        defer alloc.free(v_init);
        for (k_init, v_init) |*kb, *vb| {
            kb.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.2))) >> 16);
            vb.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.2))) >> 16);
        }
        caches_ser[s_idx] = try api.zeros(&.{ @intCast(cap_rows), fp8_row_bytes }, .uint8);
        caches_wave[s_idx] = try api.zeros(&.{ @intCast(cap_rows), fp8_row_bytes }, .uint8);
        n_init += 1;
        const kt = try api.newData(k_init.ptr, &.{ positions[s_idx], 256 }, .bfloat16);
        defer api.free(kt);
        const vt = try api.newData(v_init.ptr, &.{ positions[s_idx], 256 }, .bfloat16);
        defer api.free(vt);
        try writeKv(kt, vt, caches_ser[s_idx], 0);
        try writeKv(kt, vt, caches_wave[s_idx], 0);
    }

    const q_buf = try alloc.alloc(u16, total_rows * @as(usize, @intCast(n_heads)) * 256);
    defer alloc.free(q_buf);
    const k_buf = try alloc.alloc(u16, total_rows * 256);
    defer alloc.free(k_buf);
    const v_buf = try alloc.alloc(u16, total_rows * 256);
    defer alloc.free(v_buf);
    for (q_buf) |*b| b.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.5))) >> 16);
    for (k_buf, v_buf) |*kb, *vb| {
        kb.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.2))) >> 16);
        vb.* = @truncate(@as(u32, @bitCast(mlp.bf((rng.float(f32) - 0.5) * 1.2))) >> 16);
    }
    const q_all = try api.newData(q_buf.ptr, &.{ @intCast(total_rows), n_heads * 256 }, .bfloat16);
    defer api.free(q_all);
    const k_all = try api.newData(k_buf.ptr, &.{ @intCast(total_rows), 256 }, .bfloat16);
    defer api.free(k_all);
    const v_all = try api.newData(v_buf.ptr, &.{ @intCast(total_rows), 256 }, .bfloat16);
    defer api.free(v_all);

    var picks: [4]?A = .{ null, null, null, null };
    defer for (picks) |p| if (p) |a| api.free(a);
    const ids_buf = try alloc.alloc(i32, @as(usize, @intCast(row_counts[3])) * idx.topk);
    defer alloc.free(ids_buf);
    for (0..@intCast(row_counts[3])) |r| {
        const vis: usize = @intCast(positions[3] + @as(c_int, @intCast(r)) + 1);
        for (0..idx.topk) |j| ids_buf[r * idx.topk + j] = @intCast((j * 7 + r * 13) % vis);
    }
    picks[3] = try api.newData(ids_buf.ptr, &.{ row_counts[3], idx.topk }, .int32);

    var kv_meta_buf: [total_rows * 2]i32 = undefined;
    var row_off: usize = 0;
    for (0..4) |s_idx| {
        for (0..@intCast(row_counts[s_idx])) |r| {
            kv_meta_buf[row_off * 2 + 0] = @intCast(s_idx);
            kv_meta_buf[row_off * 2 + 1] = positions[s_idx] + @as(c_int, @intCast(r));
            row_off += 1;
        }
    }
    const kv_meta = try api.newData(&kv_meta_buf, &.{@intCast(kv_meta_buf.len)}, .int32);
    defer api.free(kv_meta);

    const out_wave = try api.zeros(&.{ @intCast(total_rows), n_heads * 256 }, .bfloat16);
    defer api.free(out_wave);
    try attentionWave(q_all, k_all, v_all, &caches_wave, &positions, &row_counts, &picks, kv_meta, out_wave, 0);

    const out_ser = try api.zeros(&.{ @intCast(total_rows), n_heads * 256 }, .bfloat16);
    defer api.free(out_ser);
    const view = @import("mistral5_model.zig").rows;
    row_off = 0;
    for (0..4) |s_idx| {
        const rc: usize = @intCast(row_counts[s_idx]);
        const qs = try view(q_all, row_off, row_off + rc);
        defer api.free(qs);
        const ks = try view(k_all, row_off, row_off + rc);
        defer api.free(ks);
        const vs = try view(v_all, row_off, row_off + rc);
        defer api.free(vs);
        try attentionInto(qs, ks, vs, caches_ser[s_idx], positions[s_idx], picks[s_idx], out_ser, @intCast(row_off));
        row_off += rc;
    }

    try std.testing.expectEqualSlices(u16, try api.data(u16, out_ser), try api.data(u16, out_wave));
    for (0..4) |s_idx| {
        try std.testing.expectEqualSlices(u8, try api.data(u8, caches_ser[s_idx]), try api.data(u8, caches_wave[s_idx]));
    }
}

test "mistral5_attn: bit-identical causal rows across p0=254 t=1..4 boundary (dense, slab and wave)" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const width = 16 * 256;
    const rows = @import("mistral5_model.zig").rows;
    // exp(-18) rounds to zero in the half softmax weights but survives the split reduction.
    var queries: [4 * width]u16 = @splat(0);
    queries[0] = 0x4180; // BF16 16
    const q = try api.newData(&queries, &.{ 4, width }, .bfloat16);
    defer api.free(q);
    const kv = try api.zeros(&.{ 4, 256 }, .bfloat16);
    defer api.free(kv);
    var k: [256]f32 = @splat(0);
    var v: [256]f32 = @splat(0);
    k[0] = -18;
    v[0] = 1;
    const first = packRef(&k, &v);
    var cache_bytes: [258 * fp8_row_bytes]u8 = @splat(0);
    @memcpy(cache_bytes[0..fp8_row_bytes], std.mem.asBytes(&first));
    const cache = try api.newData(&cache_bytes, &.{ 258, fp8_row_bytes }, .uint8);
    defer api.free(cache);
    const pages = [_]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8 };
    var pool_bytes: [pages.len * 16384]u8 = @splat(0);
    @memcpy(pool_bytes[0..fp8_row_bytes], std.mem.asBytes(&first));
    const pool = try api.newData(&pool_bytes, &.{ pages.len, 16384 }, .uint8);
    defer api.free(pool);
    const lut = try api.newData(&pages, &.{pages.len}, .int32);
    defer api.free(lut);

    var expected: [4 * width]u16 = undefined;
    for (0..4) |i| {
        const query = try rows(q, i, i + 1);
        defer api.free(query);
        const pair = try rows(kv, i, i + 1);
        defer api.free(pair);
        const pos: c_int = @intCast(254 + i);
        const dense = try attention(query, pair, pair, cache, pos, null);
        defer api.free(dense);
        const slab = try attentionSlab(query, pool, lut, null, pos, 0, 0, pages.len, pages.len, true, api.none);
        defer api.free(slab);
        const row = expected[i * width ..][0..width];
        @memcpy(row, try api.data(u16, dense));
        try std.testing.expectEqualSlices(u16, row, try api.data(u16, slab));
    }
    // Two split slots precede the boundary slot, forcing a nonzero query and output offset.
    const left = try api.newData(&cache_bytes, &.{ 258, fp8_row_bytes }, .uint8);
    defer api.free(left);
    const right = try api.newData(&cache_bytes, &.{ 258, fp8_row_bytes }, .uint8);
    defer api.free(right);
    const prefix = try rows(q, 1, 3);
    defer api.free(prefix);
    const wave_q = try api.concat(&.{ prefix, q }, 0);
    defer api.free(wave_q);
    const wave_kv = try api.zeros(&.{ 6, 256 }, .bfloat16);
    defer api.free(wave_kv);
    const meta = [_]i32{ 0, 255, 1, 256, 2, 254, 2, 255, 2, 256, 2, 257 };
    for (1..5) |t| {
        const query = try rows(q, 0, t);
        defer api.free(query);
        const pair = try rows(kv, 0, t);
        defer api.free(pair);
        const count: c_int = @intCast(t);
        const single = try api.zeros(&.{ count, width }, .bfloat16);
        defer api.free(single);
        const single_rows = [_]i32{ 0, 254, 0, 255, 0, 256, 0, 257 };
        const single_meta = try api.newData(&single_rows, &.{count * 2}, .int32);
        defer api.free(single_meta);
        try attentionWave(query, pair, pair, &.{cache}, &.{254}, &.{count}, &.{null}, single_meta, single, 0);
        try std.testing.expectEqualSlices(u16, expected[0 .. t * width], try api.data(u16, single));

        const qs = try rows(wave_q, 0, t + 2);
        defer api.free(qs);
        const pairs = try rows(wave_kv, 0, t + 2);
        defer api.free(pairs);
        const kv_meta = try api.newData(&meta, &.{(count + 2) * 2}, .int32);
        defer api.free(kv_meta);
        const mixed = try api.zeros(&.{ count + 3, width }, .bfloat16);
        defer api.free(mixed);
        const picks = try api.zeros(&.{ count, idx.topk }, .int32);
        defer api.free(picks);
        try attentionWave(qs, pairs, pairs, &.{ left, right, cache }, &.{ 255, 256, 254 }, &.{ 1, 1, count }, &.{ null, null, picks }, kv_meta, mixed, 1);
        const result = try api.data(u16, mixed);
        try std.testing.expectEqualSlices(u16, expected[width .. 3 * width], result[width .. 3 * width]);
        try std.testing.expectEqualSlices(u16, expected[0 .. t * width], result[3 * width ..]);

        if (t != 2 and t != 4) continue;
        const dense = try attention(query, pair, pair, cache, 254, null);
        defer api.free(dense);
        const slab = try attentionSlab(query, pool, lut, null, 254, 0, 0, pages.len, pages.len, true, api.none);
        defer api.free(slab);
        try std.testing.expectEqualSlices(u16, expected[0 .. t * width], try api.data(u16, dense));
        try std.testing.expectEqualSlices(u16, expected[0 .. t * width], try api.data(u16, slab));
    }

    // Reverse each causal list so reusing the prefix IDs drops the suffix's last pick.
    var packed_ids: [4][idx.topk]i32 = @splat(@splat(-1));
    for (&packed_ids, 0..) |*list, i| {
        for (0..255 + i) |j| {
            const logical = 254 + i - j;
            list[j] = @intCast((logical / 31) * 32 + logical % 31);
        }
    }
    const ids = try api.newData(&packed_ids, &.{ 4, idx.topk }, .int32);
    defer api.free(ids);
    const dst = try api.zeros(&.{ 4, width }, .bfloat16);
    defer api.free(dst);
    const joined = try attentionSlab(q, pool, lut, ids, 254, 1, 0, pages.len, pages.len, true, dst);
    defer api.free(joined);
    try std.testing.expectEqualSlices(u16, &expected, try api.data(u16, dst));
}
