//! Ragged MXFP4 routed experts. The loader owns all bank buffers.
//! Weight offsets count 16-byte units. W1 rows have L/2 bytes, W2 rows H_e/2.
//! Only the routed scratch has padding. Both sorted paths scatter W2 into
//! token/rank order before the same FP32 reduction as decode.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const mxfp4_nax = @import("mistral5_mxfp4_nax.zig");
const Arr = api.Arr;

/// ws1_offs and ws2_offs are byte offsets into raw or codes. Escape ranges are a CSR prefix [E+1],
/// with strictly increasing expert-local flat scale indices per range.
/// Bind one dummy element for empty payloads. Raw and packed bytes may alias.
/// LUT is [E,4], row_off is [E], and FoR starts each row at a byte boundary.
pub const Scales = struct {
    raw: Arr,
    codes: Arr,
    scale_mode: Arr,
    lut: Arr,
    row_base: Arr,
    row_off: Arr,
    esc_off: Arr,
    esc_idx: Arr,
    esc_val: Arr,
};

/// Loader validates H in 32..7168 (step 32), offsets, scale streams and
/// escape coverage. max_h is the largest live width, also the scratch pitch.
pub const RaggedBank = struct {
    max_h: c_int,
    expert_h: Arr,
    w1_data: Arr,
    w2_data: Arr,
    w1_offs16: Arr,
    w2_offs16: Arr,
    ws1_offs: Arr,
    ws2_offs: Arr,
    ws1: Scales,
    ws2: Scales,
};

const decoder_header =
    \\struct M5Meta { uint base,mode,roff,lo,hi; uchar4 table; };
    \\#define M5_META M5Meta{bases[e],uint(modes[e]),row_off[e],esc_off[e],esc_off[e+1],reinterpret_cast<const device uchar4*>(lut)[e]}
    \\inline uchar m5_decode_ue8m0_scale_hoisted(M5Meta meta,uint idx,uint pad,uint origin,
    \\    const device uchar *raw,const device uchar *codes,const device uint *esc_idx,const device uchar *esc_val){
    \\    if(!meta.mode) return raw[size_t(meta.base)+idx];
    \\    // FoR pads rows to bytes but escapes use unpadded keys.
    \\    uint j=idx+pad;
    \\    uint code=(codes[size_t(meta.base)+(j>>2)]>>((j&3)*2))&3;
    \\    if(code!=3) return meta.mode==1?meta.table[code]:uchar(origin+code);
    \\    uint lo=meta.lo,hi=meta.hi;
    \\    if(lo>=hi) return 0u;
    \\    if(lo+1u==hi) return esc_val[lo];
    \\    while(lo<hi){
    \\        uint mid=lo+((hi-lo)>>1);
    \\        if(esc_idx[mid]<idx) lo=mid+1; else hi=mid;
    \\    }
    \\    return esc_val[lo];
    \\}
    \\inline float m5_scale(uchar v){
    \\    return (v==255u)?NAN:as_type<float>(v?uint(v)<<23:0x00400000u);
    \\}
    \\inline float m5_load_scale(M5Meta meta,uint idx,uint pad,uint origin,
    \\    const device uchar *scale_ptr,const device uint *esc_idx,const device uchar *esc_val){
    \\    return m5_scale(!meta.mode?scale_ptr[size_t(idx)]:m5_decode_ue8m0_scale_hoisted(meta,idx,pad,origin,scale_ptr,scale_ptr,esc_idx,esc_val));
    \\}
    \\#define M5_HOIST_META(ptr) \
    \\    M5Meta meta=M5_META; \
    \\    meta.mode=simd_broadcast_first(meta.mode); \
    \\    const device uchar *ptr=(meta.mode?codes:raw)+simd_broadcast_first(meta.base); \
    \\    meta.base=0; \
    \\    meta.roff=simd_broadcast_first(meta.roff); \
    \\    meta.lo=simd_broadcast_first(meta.lo); \
    \\    meta.hi=simd_broadcast_first(meta.hi); \
    \\    meta.table=as_type<uchar4>(simd_broadcast_first(as_type<uint>(meta.table)))
;
pub const scale_header = decoder_header ++ "\n" ++ fp4_header;
pub const fp4_header =
    \\inline float4 m5_fp4_vec(uint w){
    \\    ushort4 c=ushort4(w,w>>4,w>>8,w>>12)&ushort4(15);
    \\    return float4(as_type<half4>(((c&ushort4(7))<<9)|((c&ushort4(8))<<12)))*16384.f;
    \\}
    \\inline float2 m5_fp4_pair(uint2 c){
    \\    ushort2 u=ushort2(c)&ushort2(15);
    \\    return float2(as_type<half2>(((u&ushort2(7))<<9)|((u&ushort2(8))<<12)))*16384.f;
    \\}
    \\inline float m5_act(float v,float limit){
    \\    float c=float(bfloat16_t(limit*precise::tanh(float(bfloat16_t(v))/limit)));
    \\    return c<0?0:float(bfloat16_t(c*c));
    \\}
;

// Four packed bytes per lane cover K=256. Shuffle back to the original
// pair-to-lane mapping so both banks keep the scalar FP32 reduction order.
pub fn decodeBody(comptime scale_load: []const u8) []const u8 {
    return
    \\float2 sum=0;
    \\for(uint b=0;b<blocks;b+=8){
    \\    uint available=min(8u,blocks-b);
    \\    uint2 packed=0,exponent=0;
    \\    #pragma unroll
    \\    for(uint c=0;c<2;c++){
    \\        uint row=min(col+c,N-1);
    \\        if(lane<available*4)
    \\            packed[c]=as_type<uint>(reinterpret_cast<const device uchar4*>(w+bank+size_t(row)*(K/2)+b*16)[lane]);
    \\        if(lane<available){
    ++ "\n" ++ scale_load ++ "\n" ++
        \\        }
        \\    }
        \\    #pragma unroll
        \\    for(uint i=0;i<4;i++){
        \\        uint block=2*i+lane/16;
        \\        uint2 pair=(simd_shuffle(packed,ushort(8*i+lane/4))>>((lane&3)*8))&255u;
        \\        uint2 exp8=simd_shuffle(exponent,ushort(block));
        \\        float2 sw=as_type<float2>(select(exp8<<23,uint2(0x00400000u),exp8==0));
        \\        if(block<available){
        \\            float4 v=reinterpret_cast<const device float4*>(x+a)[b*8+i*16+lane/2];
        \\            float2 act=(lane&1)?v.zw:v.xy;
        \\            sum+=m5_fp4_pair(pair&15u)*sw*act.x;
        \\            sum+=m5_fp4_pair(pair>>4)*sw*act.y;
        \\        }
        \\    }
        \\}
        \\float2 y=simd_sum(sum);
        \\if(lane==0){
        \\    out[dst+col]=fuse?m5_act(y.x,as_type<float>(CLAMP)):y.x;
        \\    if(col+1<N) out[dst+col+1]=fuse?m5_act(y.y,as_type<float>(CLAMP)):y.y;
        \\}
    ;
}

const group_source =
    \\threadgroup uint keys[512],prefix[16];
    \\uint t=thread_index_in_threadgroup,sg=simdgroup_index_in_threadgroup;
    \\uint count=ids_ndim==1?uint(ids_shape[0]):uint(ids_shape[0])*uint(ids_shape[1]),e=t<count?ids[t]:0;
    \\keys[t]=e;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\// Every fourth occurrence leads a group. Compact leaders in slot order.
    \\uint rank=0;
    \\if(t<count){
    \\    for(uint i=0;i<t;i++) rank+=uint(keys[i]==e);
    \\}
    \\uint lead=uint(t<count && (rank&3)==0);
    \\uint g=simd_prefix_exclusive_sum(lead);
    \\uint total=simd_sum(lead);
    \\if(thread_index_in_simdgroup==0) prefix[sg]=total;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\uint used=0;
    \\for(uint i=0;i<(count+31)/32;i++){
    \\    if(i<sg) g+=prefix[i];
    \\    used+=prefix[i];
    \\}
    \\if(t>=used && t<count) groups[6*t+1]=0;
    \\if(!lead) return;
    \\uint4 slots=uint4(t);
    \\uint ns=1;
    \\for(uint i=t+1;i<count && ns<4;i++) if(keys[i]==e) slots[ns++]=i;
    \\groups[6*g]=e;
    \\groups[6*g+1]=ns;
    \\for(uint i=0;i<4;i++) groups[6*g+2+i]=slots[i];
;

pub const decode_source =
    \\uint slot=threadgroup_position_in_grid.y;
    \\uint e=simd_broadcast_first(ids[slot]),ns=1;
    \\uint4 slots=uint4(slot);
    \\constexpr uint width=1;
++ "\n" ++ projection_body;

const grouped_source =
    \\uint g=6*threadgroup_position_in_grid.y,ns=simd_broadcast_first(groups[g+1]);
    \\if(!ns) return;
    \\uint e=simd_broadcast_first(groups[g]);
    \\// groupSmall compacts at most 512 routes.
    \\ushort4 slots=ushort4(uint4(simd_broadcast_first(groups[g+2]),simd_broadcast_first(groups[g+3]),simd_broadcast_first(groups[g+4]),simd_broadcast_first(groups[g+5])));
    \\constexpr uint width=4;
++ "\n" ++ projection_body;

const projection_body =
    \\uint lane=thread_index_in_simdgroup,lanes=uint(LANES),tile=(128u/lanes)*threadgroup_position_in_grid.x;
    \\uint N=FUSE_ACT?simd_broadcast_first(expert_h[e]):uint(L),K=FUSE_ACT?uint(L):simd_broadcast_first(expert_h[e]),blocks=K/32;
    \\if(tile>=N) return;
    \\// Both projections share each activation load across two rows per lane subgroup (lanes=8 or 16).
    \\uint col=tile+2*((32u/lanes)*simdgroup_index_in_threadgroup+lane/lanes);
    \\using X4 = metal::vec<metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(x[0])>>>,4>;
    \\size_t bank=size_t(simd_broadcast_first(offs16[e]))*16;
    \\M5_HOIST_META(scale_ptr);
    \\uint row_c[2]={min(col,N-1),min(col+1,N-1)};
    \\uint rblk_c[2]={row_c[0]*blocks,row_c[1]*blocks};
    \\uint pad_c[2]={meta.mode==2?row_c[0]*((4-blocks%4)%4):0u,meta.mode==2?row_c[1]*((4-blocks%4)%4):0u};
    \\uint orig_c[2]={meta.mode==2?uint(row_base[meta.roff+row_c[0]]):0u,meta.mode==2?uint(row_base[meta.roff+row_c[1]]):0u};
    \\const device uint4 *wb=reinterpret_cast<const device uint4*>(w+bank);
    \\if(width==1 || ns==1){
    \\    uint act_off0=FUSE_ACT?(slots[0]/uint(TOPK))*K:uint(slots[0])*uint(PITCH);
    \\    float2 sum0={};
    \\    #pragma clang loop unroll(disable)
    \\    for(uint b=lane%lanes;b<blocks;b+=lanes){
    \\        uint4 words[2];
    \\        float sw[2];
    \\        #pragma unroll
    \\        for(uint c=0;c<2;c++){
    \\            uint idx=rblk_c[c]+b;
    \\            words[c]=wb[idx];
    \\            sw[c]=m5_load_scale(meta,idx,pad_c[c],orig_c[c],scale_ptr,esc_idx,esc_val);
    \\        }
    \\        #pragma clang loop unroll(disable)
    \\        for(uint j=0;j<4;j++){
    \\            float4 a,d;
    \\            if constexpr (sizeof(x[0])==2) {
    \\                if(ACT_ALIGNED16){
    \\                    uint4 raw_act=reinterpret_cast<const device uint4*>(x+act_off0)[4*b+j];
    \\                    a=float4(as_type<bfloat4>(raw_act.xy));
    \\                    d=float4(as_type<bfloat4>(raw_act.zw));
    \\                } else {
    \\                    const device X4 *act=reinterpret_cast<const device X4*>(x+act_off0)+8*b+2*j;
    \\                    a=float4(act[0]); d=float4(act[1]);
    \\                }
    \\            } else {
    \\                const device X4 *act=reinterpret_cast<const device X4*>(x+act_off0)+8*b+2*j;
    \\                a=float4(act[0]); d=float4(act[1]);
    \\            }
    \\            #pragma unroll
    \\            for(uint c=0;c<2;c++){
    \\                uint v=words[c].x;
    \\                words[c]=words[c].yzwx;
    \\                sum0[c]=fma(dot(m5_fp4_vec(v),a)+dot(m5_fp4_vec(v>>16),d),sw[c],sum0[c]);
    \\            }
    \\        }
    \\    }
    \\    float2 y=sum0;
    \\    #pragma unroll
    \\    for(ushort i=ushort(lanes>>1);i;i>>=1) y+=simd_shuffle_xor(y,i);
    \\    size_t dst=size_t(slots[0])*(FUSE_ACT?uint(PITCH):N);
    \\    if(lane%lanes==0){
    \\        #pragma unroll
    \\        for(uint c=0;c<2;c++) if(col+c<N)
    \\            out[dst+col+c]=FUSE_ACT?m5_act(y[c],as_type<float>(CLAMP)):y[c];
    \\    }
    \\    return;
    \\}
    \\if constexpr (width>1) {
    \\    uint act_off[width];
    \\    #pragma unroll
    \\    for(uint s=0;s<width;s++)
    \\        act_off[s]=s<ns?(FUSE_ACT?(slots[s]/uint(TOPK))*K:uint(slots[s])*uint(PITCH)):0u;
    \\    float2 sum[width]={};
    \\    #pragma clang loop unroll(disable)
    \\    for(uint b=lane%lanes;b<blocks;b+=lanes){
    \\        uint4 words[2];
    \\        float sw[2];
    \\        #pragma unroll
    \\        for(uint c=0;c<2;c++){
    \\            uint idx=rblk_c[c]+b;
    \\            words[c]=wb[idx];
    \\            sw[c]=m5_load_scale(meta,idx,pad_c[c],orig_c[c],scale_ptr,esc_idx,esc_val);
    \\        }
    \\        #pragma clang loop unroll(disable)
    \\        for(uint j=0;j<4;j++){
    \\            float4 lo[2],hi[2];
    \\            #pragma unroll
    \\            for(uint c=0;c<2;c++){
    \\                uint v=words[c].x;
    \\                words[c]=words[c].yzwx;
    \\                lo[c]=m5_fp4_vec(v);
    \\                hi[c]=m5_fp4_vec(v>>16);
    \\            }
    \\            #pragma unroll
    \\            for(uint s=0;s<width;s++) if(s<ns){
    \\                float4 a,d;
    \\                if constexpr (sizeof(x[0])==2) {
    \\                    if(ACT_ALIGNED16){
    \\                        uint4 raw_act=reinterpret_cast<const device uint4*>(x+act_off[s])[4*b+j];
    \\                        a=float4(as_type<bfloat4>(raw_act.xy));
    \\                        d=float4(as_type<bfloat4>(raw_act.zw));
    \\                    } else {
    \\                        const device X4 *act=reinterpret_cast<const device X4*>(x+act_off[s])+8*b+2*j;
    \\                        a=float4(act[0]); d=float4(act[1]);
    \\                    }
    \\                } else {
    \\                    const device X4 *act=reinterpret_cast<const device X4*>(x+act_off[s])+8*b+2*j;
    \\                    a=float4(act[0]); d=float4(act[1]);
    \\                }
    \\                #pragma unroll
    \\                for(uint c=0;c<2;c++)
    \\                    sum[s][c]=fma(dot(lo[c],a)+dot(hi[c],d),sw[c],sum[s][c]);
    \\            }
    \\        }
    \\    }
    \\    #pragma unroll
    \\    for(uint s=0;s<width;s++) if(s<ns){
    \\        float2 y=sum[s];
    \\        #pragma unroll
    \\        for(ushort i=ushort(lanes>>1);i;i>>=1) y+=simd_shuffle_xor(y,i);
    \\        size_t dst=size_t(slots[s])*(FUSE_ACT?uint(PITCH):N);
    \\        if(lane%lanes==0){
    \\            #pragma unroll
    \\            for(uint c=0;c<2;c++) if(col+c<N)
    \\                out[dst+col+c]=FUSE_ACT?m5_act(y[c],as_type<float>(CLAMP)):y[c];
    \\        }
    \\    }
    \\}
;

pub const quant_source = mxfp4_nax.quant_source;
pub const sort_source = mxfp4_nax.sort_source;
const nax_header = decoder_header ++ "\n" ++ mxfp4_nax.gemm_header;

// Each SIMD group computes one 16x32 MPP tile. Each K=32 dot is bounded by
// 32*127*12 = 48768, exact in i32 and f32. Adjacent blocks have independent
// activation scales, so combining their integer sums would lose precision.
pub const nax_source =
    \\uint win=threadgroup_position_in_grid.y*3, live=simd_broadcast_first(windows[win+2]);
    \\if(!live) return;
    \\uint start=simd_broadcast_first(windows[win+1]), e=simd_broadcast_first(windows[win]);
    \\uint width=simd_broadcast_first(expert_h[e]);
    \\uint N=FUSE_ACT?width:uint(L), K=FUSE_ACT?uint(L):width, blocks=K/32;
    \\uint stride=FUSE_ACT?K:uint(PITCH);
++ "\n" ++ mxfp4_nax.nax_tile_coords ++ "\n" ++
    \\if(tile>=N) return;
    \\// Gather the sixteen source rows once per SIMD group.
    \\uint route=start+min(m+(lane&15),live-1);
    \\if(FUSE_ACT) route=slots[route]/uint(TOPK);
    \\uint a0=simd_shuffle(route,oy), a1=simd_shuffle(route,oy+8);
    \\const device uchar *bank=w+size_t(simd_broadcast_first(offs16[e]))*16;
    \\alignas(8) threadgroup uint2 bT_tg[2][2][8][2][16];
    \\alignas(4) threadgroup uchar exps[2][2][64];
++ "\n" ++ mxfp4_nax.nax_op_init ++ "\n" ++
    \\M5_HOIST_META(scales);
    \\uint scale_row=tile+(sg&1)*32+lane;
    \\uint padding=meta.mode==2?scale_row*((4-blocks%4)%4):0;
    \\uint origin=sg<4 && blocks && meta.mode==2 && scale_row<N?row_base[meta.roff+scale_row]:0;
    \\uint wr=tile+sg*8+oy;
    \\uint dst=oy%4+(lane&1)*4+(oy&4)*2;
    \\uint part=(sg>>1)+((lane&8)>>1);
    \\for(uint k=0;k<blocks;k+=2){
    \\    // Adjacent lanes load the same eight bytes of successive blocks.
    \\    uint block=k+(lane&1);
    \\    uint buf=(k>>1)&1;
    \\    size_t p=size_t(wr)*(K/2)+block*16+(lane&8);
    \\    uint2 pair=wr<N && block<blocks?*(const device uint2*)(bank+p):uint2(0);
    \\    // Exchange the inner words to keep both threadgroup stores contiguous.
    \\    uint other=simd_shuffle_xor((lane&1)?pair.x:pair.y,1);
    \\    uint2 words=(lane&1)?uint2(other,pair.y):uint2(pair.x,other);
    \\    #pragma clang loop unroll(full)
    \\    for(uint h=0;h<2;h++){
    \\        uint word=words[h];
    \\        bT_tg[buf][h][part][sg&1][dst]=uint2(unpack4(ushort(word)),unpack4(ushort(word>>16)));
    \\    }
    \\    if(sg<4 && scale_row<N && k+(sg>>1)<blocks)
    \\        exps[buf][sg>>1][(sg&1)*32+lane]=m5_decode_ue8m0_scale_hoisted(
    \\            meta,scale_row*blocks+k+(sg>>1),padding,origin,scales,scales,esc_idx,esc_val);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(m>=live || tile+(sg&1)*32>=N) continue;
    \\    for(uint t=0;t<2;t++){
    \\        if(k+t>=blocks) break;
++ "\n" ++ mxfp4_nax.naxMppStep("stride", "(stride/32)", "(k+t)", "bT_tg[buf][t][(h&4)+(sg&1)*2+((h>>1)&1)][h&1][lane>>1][lane&1]", "exps[buf][t]") ++ "\n" ++
    \\    }
    \\}
++ "\n" ++ mxfp4_nax.naxEpilogue("m>=live || tile+(sg&1)*32>=N", "uint(PITCH)");

pub const mix_source = mxfp4_nax.mix_source;

// 64x64x32 tile (4x2 SIMD groups, 16x32 each) with 256-thread cooperative MXFP4
// unpack into padded TG memory. Keep the UE8M0 exponent outside the half matrix.
pub const smat_source =
    \\uint win=3*threadgroup_position_in_grid.y,live=simd_broadcast_first(windows[win+2]);
    \\if(!live) return;
    \\uint e=simd_broadcast_first(windows[win]),start=simd_broadcast_first(windows[win+1]);
    \\uint tile=64*threadgroup_position_in_grid.x;
    \\uint width=simd_broadcast_first(expert_h[e]);
    \\uint N=FUSE_ACT?width:uint(L), K=FUSE_ACT?uint(L):width, blocks=K/32;
    \\if(tile>=N) return;
    \\uint tid=thread_index_in_threadgroup,lane=thread_index_in_simdgroup;
    \\uint sg=simdgroup_index_in_threadgroup;
    \\uint sg_m=sg>>1,sg_n=sg&1;
    \\uint m0=sg_m*16,n_off=sg_n*32;
    \\uint i=((lane>>2)&4)+((lane>>1)&3),j=((lane>>1)&4)+2*(lane&1);
    \\uint r0=start+min(m0+i,live-1);
    \\uint r1=start+min(m0+8+i,live-1);
    \\bool has_m1=(m0+8)<live;
    \\const device uchar *bank=w+size_t(simd_broadcast_first(offs16[e]))*16;
    \\constexpr uint W_STRIDE=40;
    \\alignas(16) threadgroup half w_tg[64][W_STRIDE];
    \\alignas(16) threadgroup half a_tg[64][W_STRIDE];
    \\alignas(8) threadgroup float sw_tg[64];
    \\M5_HOIST_META(scale_ptr);
    \\uint wr_l=tid>>2,w_chunk=tid&3,wr_w=tile+wr_l;
    \\uint route=start+min(wr_l,live-1);
    \\size_t a=FUSE_ACT?size_t(slots[route]/uint(TOPK))*K:size_t(route)*uint(PITCH);
    \\uint wr_s=tile+tid;
    \\uint padding=meta.mode==2?wr_s*((4-blocks%4)%4):0;
    \\uint origin=tid<64 && blocks && meta.mode==2 && wr_s<N?row_base[meta.roff+wr_s]:0;
    \\const device uint *w_ptr=reinterpret_cast<const device uint*>(bank+size_t(wr_w)*(K/2)+w_chunk*4);
    \\uint col_k=w_chunk*8;
    \\uint cur_word=0u;
    \\float cur_sw=0.0f;
    \\half4 ac0,ac1;
    \\if(blocks>0){
    \\    if(wr_w<N) cur_word=w_ptr[0];
    \\    if(tid<64 && wr_s<N)
    \\        cur_sw=m5_load_scale(meta,wr_s*blocks,padding,origin,scale_ptr,esc_idx,esc_val);
    \\    float4 lo=clamp(*reinterpret_cast<const device float4*>(x+a+col_k),float4(-65504.0f),float4(65504.0f));
    \\    float4 hi=clamp(*reinterpret_cast<const device float4*>(x+a+col_k+4),float4(-65504.0f),float4(65504.0f));
    \\    ac0=half4(lo); ac1=half4(hi);
    \\}
    \\float2 acc0[4]={},acc1[4]={};
    \\for(uint k=0;k<blocks;k++){
    \\    half4 h0=half4(m5_fp4_vec(cur_word));
    \\    half4 h1=half4(m5_fp4_vec(cur_word>>16));
    \\    *reinterpret_cast<threadgroup half4*>(&w_tg[wr_l][col_k])=h0;
    \\    *reinterpret_cast<threadgroup half4*>(&w_tg[wr_l][col_k+4])=h1;
    \\    *reinterpret_cast<threadgroup half4*>(&a_tg[wr_l][col_k])=ac0;
    \\    *reinterpret_cast<threadgroup half4*>(&a_tg[wr_l][col_k+4])=ac1;
    \\    if(tid<64) sw_tg[tid]=cur_sw;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if(k+1<blocks){
    \\        if(wr_w<N) cur_word=w_ptr[(k+1)*4];
    \\        if(tid<64 && wr_s<N)
    \\            cur_sw=m5_load_scale(meta,wr_s*blocks+k+1,padding,origin,scale_ptr,esc_idx,esc_val);
    \\        float4 lo=clamp(*reinterpret_cast<const device float4*>(x+a+(k+1)*32+col_k),float4(-65504.0f),float4(65504.0f));
    \\        float4 hi=clamp(*reinterpret_cast<const device float4*>(x+a+(k+1)*32+col_k+4),float4(-65504.0f),float4(65504.0f));
    \\        ac0=half4(lo); ac1=half4(hi);
    \\    }
    \\    if(m0<live && tile+n_off<N){
    \\        simdgroup_float8x8 sum0[4],sum1[4];
    \\        #pragma clang loop unroll(full)
    \\        for(uint v=0;v<4;v++){
    \\            sum0[v]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\            sum1[v]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    \\        }
    \\        #pragma clang loop unroll(disable)
    \\        for(uint u=0;u<4;u++){
    \\            simdgroup_matrix<half,8,8> left0,left1;
    \\            simdgroup_load(left0,&a_tg[m0][u*8],W_STRIDE);
    \\            if(has_m1) simdgroup_load(left1,&a_tg[m0+8][u*8],W_STRIDE);
    \\            #pragma clang loop unroll(full)
    \\            for(uint v=0;v<4;v++){
    \\                simdgroup_matrix<half,8,8> right;
    \\                simdgroup_load(right,&w_tg[n_off+v*8][u*8],W_STRIDE,ulong2(0,0),true);
    \\                simdgroup_multiply_accumulate(sum0[v],left0,right,sum0[v]);
    \\                if(has_m1) simdgroup_multiply_accumulate(sum1[v],left1,right,sum1[v]);
    \\            }
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for(uint v=0;v<4;v++){
    \\            float2 scales=float2(sw_tg[n_off+v*8+j],sw_tg[n_off+v*8+j+1]);
    \\            acc0[v]=fma(float2(sum0[v].thread_elements()[0],sum0[v].thread_elements()[1]),scales,acc0[v]);
    \\            if(has_m1) acc1[v]=fma(float2(sum1[v].thread_elements()[0],sum1[v].thread_elements()[1]),scales,acc1[v]);
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\if(m0<live && tile+n_off<N){
    \\    #pragma clang loop unroll(full)
    \\    for(uint ri=0;ri<2;ri++){
    \\        if(m0+ri*8+i<live){
    \\            uint rr=ri?r1:r0;
    \\            size_t dst=FUSE_ACT?size_t(rr)*uint(PITCH):size_t(slots[rr])*N;
    \\            #pragma clang loop unroll(full)
    \\            for(uint v=0;v<4;v++){
    \\                #pragma clang loop unroll(full)
    \\                for(uint t=0;t<2;t++){
    \\                    uint col=tile+n_off+8*v+j+t;
    \\                    if(col<N){
    \\                        float y=ri?acc1[v][t]:acc0[v][t];
    \\                        out[dst+col]=FUSE_ACT?m5_act(y,as_type<float>(CLAMP)):y;
    \\                    }
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
;

const mlp = @import("mistral5_mlp.zig");
const input = mlp.input;
const output = mlp.output;
const kernel = mlp.kernel;

const bank_inputs = [_]custom.InputSlot{
    input("expert_h", .uint32), input("w", .uint8),        input("offs16", .uint32),  input("bases", .uint32),
    input("raw", .uint8),       input("codes", .uint8),    input("modes", .uint8),    input("lut", .uint8),
    input("row_base", .uint8),  input("row_off", .uint32), input("esc_off", .uint32), input("esc_idx", .uint32),
    input("esc_val", .uint8),
};
const params: @FieldType(custom.KernelSpec, "params") = &.{
    .{ .name = "TOPK", .kind = .fc_int }, .{ .name = "FUSE_ACT", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int },
    .{ .name = "L", .kind = .fc_int },    .{ .name = "PITCH", .kind = .fc_int },
};

const decode_x: custom.InputSlot = .{ .name = "x", .ty = .{ .param = "X" } };
const decode_params = params ++ &[_]custom.ParamSpec{
    .{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } },
    .{ .name = "ACT_ALIGNED16", .kind = .fc_bool },
    .{ .name = "LANES", .kind = .fc_int, .ints = &.{ 8, 16 } },
};

pub const specs: []const custom.KernelSpec = &.{
    .{
        .name = "m5_mxfp4_ragged_decode",
        .header = scale_header,
        .source = decode_source,
        .inputs = &(bank_inputs ++ .{ decode_x, input("ids", .uint32) }),
        .outputs = &.{output("out", .float32)},
        .params = decode_params,
    },
    .{
        .name = "m5_mxfp4_ragged_nax_i8_gemm",
        .header = nax_header,
        .source = nax_source,
        .nax = true,
        .inputs = &(bank_inputs ++ .{ input("x", .int8), input("xs", .float32), input("slots", .uint32), input("windows", .uint32) }),
        .outputs = &.{ output("q", .int8), output("qs", .float32), output("pairs", .float32) },
        .params = params,
    },
    .{
        .name = "m5_mxfp4_ragged_smat_gemm",
        .header = scale_header,
        .source = smat_source,
        .inputs = &(bank_inputs ++ .{ input("x", .float32), input("slots", .uint32), input("windows", .uint32) }),
        .outputs = &.{output("out", .float32)},
        .params = params,
    },
    mxfp4_nax.quantSpec("m5_mxfp4_ragged_quant_act_i8"),
    mxfp4_nax.sortSpec("m5_mxfp4_ragged_sort_routes"),
    mxfp4_nax.mixSpec("m5_mxfp4_ragged_mix"),
    .{
        .name = "m5_mxfp4_group_small",
        .source = group_source,
        .inputs = &.{input("ids", .uint32)},
        .outputs = &.{output("groups", .uint32)},
        .params = &.{.{ .name = "COUNT", .kind = .ignored }},
    },
    .{
        .name = "m5_mxfp4_ragged_decode_grouped",
        .header = scale_header,
        .source = grouped_source,
        .inputs = &(bank_inputs ++ .{ decode_x, input("groups", .uint32) }),
        .outputs = &.{output("out", .float32)},
        .params = decode_params,
    },
};

fn groupSmall(ids: Arr, count: c_int) !Arr {
    std.debug.assert(count > 0 and count <= 512);
    const threads = @divTrunc(count + 31, 32) * 32;
    var cfg: api.KernelConfig = .{ .grid = .{ threads, 1, 1 }, .group = .{ threads, 1, 1 } };
    try cfg.addOutput(&.{ count, 6 }, .uint32);
    return api.launch1(try kernel(specs[6]), &.{ids}, &cfg);
}

fn check(a: Arr, dt: api.Dtype, n: usize) !void {
    if (api.dtype(a) != dt or api.size(a) != n) return error.TensorShape;
}

fn validateBank(bank: RaggedBank, e: usize, l: usize) !void {
    if (bank.max_h < 32 or bank.max_h > 7168 or @rem(bank.max_h, 32) != 0) return error.TensorShape;
    for ([_]Arr{ bank.expert_h, bank.w1_offs16, bank.w2_offs16, bank.ws1_offs, bank.ws2_offs }) |a| try check(a, .uint32, e);
    for ([_]Arr{ bank.w1_data, bank.w2_data }) |a| {
        if (api.dtype(a) != .uint8 or api.size(a) < e * l * 16 or api.size(a) % 16 != 0) return error.TensorShape;
    }
    for ([_]Scales{ bank.ws1, bank.ws2 }) |s| {
        try check(s.scale_mode, .uint8, e);
        try check(s.lut, .uint8, 4 * e);
        try check(s.row_off, .uint32, e);
        try check(s.esc_off, .uint32, e + 1);
        try check(s.esc_idx, .uint32, api.size(s.esc_val));
        for ([_]Arr{ s.raw, s.codes, s.row_base, s.esc_val }) |a| {
            if (api.dtype(a) != .uint8 or api.size(a) == 0) return error.TensorShape;
        }
    }
}

const Plan = struct {
    bank: RaggedBank,
    ids: Arr,
    l: c_int,
    topk: c_int,
    rows: c_int,
    limit: f32,
    groups: ?Arr = null,
    routes: ?[2]Arr = null,

    fn buffers(p: Plan, up: bool) [bank_inputs.len]Arr {
        const b = p.bank;
        const s = if (up) b.ws1 else b.ws2;
        return .{ b.expert_h, if (up) b.w1_data else b.w2_data, if (up) b.w1_offs16 else b.w2_offs16, if (up) b.ws1_offs else b.ws2_offs, s.raw, s.codes, s.scale_mode, s.lut, s.row_base, s.row_off, s.esc_off, s.esc_idx, s.esc_val };
    }

    fn decodeLanes(p: Plan, up: bool) c_int {
        if (!up) return 16;
        const blocks = @divExact(p.l, 32);
        return if (@rem(blocks, 16) != 0 and @rem(blocks, 8) == 0) 8 else 16;
    }

    fn gridConfig(p: Plan, up: bool, nax: bool, y: c_int) !api.KernelConfig {
        const n = if (up) p.bank.max_h else p.l;
        const threads: c_int = if (p.routes != null) 256 else 64;
        const tile: c_int = if (p.routes != null) 64 else @divExact(128, p.decodeLanes(up));
        var cfg: api.KernelConfig = .{ .grid = .{ @divTrunc(n + tile - 1, tile) * threads, y, 1 }, .group = .{ threads, 1, 1 } };
        try cfg.addTemplate("TOPK", .{ .int = p.topk });
        try cfg.addTemplate("FUSE_ACT", .{ .boolean = up });
        try cfg.addTemplate("CLAMP", .{ .int = @bitCast(p.limit) });
        try cfg.addTemplate("L", .{ .int = p.l });
        try cfg.addTemplate("PITCH", .{ .int = p.bank.max_h });
        if (nax) try mxfp4_nax.addNaxOutputs(&cfg, up, p.rows, n) else try cfg.addOutput(&.{ p.rows, n }, .float32);
        return cfg;
    }

    fn config(p: Plan, up: bool, nax: bool) !api.KernelConfig {
        const y = if (p.routes) |r| api.getShape(r[1])[0] else p.rows;
        return p.gridConfig(up, nax, y);
    }

    fn project(p: Plan, x: Arr, up: bool) !Arr {
        var cfg = try p.config(up, false);
        const args = p.buffers(up) ++ .{x};
        if (p.routes) |r| return api.launch1(try kernel(specs[2]), &(args ++ r), &cfg);
        // K and PITCH are multiples of 32 elements (>=64B for BF16), so every row shares element 0's mod-16 alignment.
        const act_aligned16 = if (api.engine.byteOffset(x)) |off| off % 16 == 0 else false;
        try cfg.addTemplate("ACT_ALIGNED16", .{ .boolean = act_aligned16 });
        try cfg.addTemplate("LANES", .{ .int = p.decodeLanes(up) });
        if (p.groups) |g| return api.launch1(try kernel(specs[7]), &(args ++ .{g}), &cfg);
        return api.launch1(try kernel(specs[0]), &(args ++ .{p.ids}), &cfg);
    }

    fn int8Project(p: Plan, x: Arr, xs: Arr, up: bool) ![3]Arr {
        var cfg = try p.config(up, true);
        return api.launch3(try kernel(specs[1]), &(p.buffers(up) ++ .{ x, xs } ++ p.routes.?), &cfg);
    }

    fn int8Pairs(p: Plan, x: Arr) !Arr {
        const hidden = blk: {
            const q = try mxfp4_nax.quantActI8(specs[3], x);
            defer for (q) |v| api.free(v);
            break :blk try p.int8Project(q[0], q[1], true);
        };
        defer for (hidden) |v| api.free(v);
        const out = try p.int8Project(hidden[0], hidden[1], false);
        api.free(out[0]);
        api.free(out[1]);
        return out[2];
    }
};

pub const nax_min_rows = 25;

// Decide on the original batch before streaming partitions its routes.
pub fn needsSort(rows: usize, pairs: usize, threshold: usize) bool {
    return rows >= threshold or pairs > 512;
}

fn parseNaxMinRows(raw: ?[]const u8) c_int {
    const rows = std.fmt.parseInt(c_int, raw orelse return nax_min_rows, 10) catch return nax_min_rows;
    return std.math.clamp(rows, 8, 64);
}

pub fn naxMinRows() c_int {
    const Cache = struct {
        // Zero is unset, -1 reserves initialization for the first caller.
        var rows = std.atomic.Value(c_int).init(0);
    };
    const cached = Cache.rows.load(.acquire);
    if (cached > 0) return cached;
    if (Cache.rows.cmpxchgStrong(0, -1, .acquire, .acquire) == null) {
        const raw = std.c.getenv("SUSHI_M5_NAX_MIN_ROWS");
        const rows = parseNaxMinRows(if (raw) |v| std.mem.span(v) else null);
        Cache.rows.store(rows, .release);
        return rows;
    }
    while (Cache.rows.load(.acquire) < 0) std.atomic.spinLoopHint();
    return Cache.rows.load(.acquire);
}

/// [T,L] f32 or BF16, router IDs and weights [T,top_k]. Returns the
/// deterministic FP32 mix before latent BF16 rounding and RMS norm.
pub fn forwardRagged(latent: Arr, ids: Arr, weights: Arr, bank: RaggedBank, clamp_scale: f32) !Arr {
    const pairs = try forwardRaggedPairs(latent, ids, weights, bank, clamp_scale);
    defer api.free(pairs);
    return mxfp4_nax.mixPairs(specs[5], pairs, weights);
}

/// All projection paths scatter FP32 rows in router order [T * top_k, L].
pub fn forwardRaggedPairs(latent: Arr, ids: Arr, weights: Arr, bank: RaggedBank, clamp_scale: f32) !Arr {
    const dims = api.getShape(latent);
    const shape = api.getShape(ids);
    if (dims.len != 2 or shape.len != 2 or dims[0] <= 0 or dims[0] != shape[0]) return error.TensorShape;
    const t = dims[0];
    const l = dims[1];
    const topk = shape[1];
    const e = api.size(bank.expert_h);
    if (e == 0 or e > 512 or topk <= 0 or topk > 16 or topk > e) return error.TensorShape;
    if (l <= 0 or l > 2048 or @rem(l, 32) != 0 or t > @divTrunc(std.math.maxInt(c_int), l)) return error.TensorShape;
    if (!(clamp_scale > 0) or !std.math.isFinite(clamp_scale)) return error.TensorShape;
    if (api.dtype(latent) != .float32 and api.dtype(latent) != .bfloat16) return error.TensorShape;
    if (api.dtype(ids) != .uint32 or api.dtype(weights) != .float32 or !std.mem.eql(c_int, shape, api.getShape(weights))) return error.TensorShape;
    try validateBank(bank, e, @intCast(l));
    const count = t * topk;
    var p = Plan{ .bank = bank, .ids = ids, .l = l, .topk = topk, .rows = count, .limit = clamp_scale };
    const sorted = needsSort(@intCast(t), @intCast(count), @intCast(naxMinRows()));
    if (t >= 2 and !sorted) p.groups = try groupSmall(ids, count);
    defer if (p.groups) |g| api.free(g);
    const nax = sorted and @import("sushi_device").current().has(.matrix_g17);
    if (sorted) p.routes = try mxfp4_nax.sortRoutes(specs[4], ids, @intCast(e));
    defer if (p.routes) |r| {
        for (r) |v| api.free(v);
    };
    if (nax) return p.int8Pairs(latent);
    const h = if (p.routes != null) blk: {
        const x = try api.astype(latent, .float32);
        defer api.free(x);
        break :blk try p.project(x, true);
    } else try p.project(latent, true);
    defer api.free(h);
    return p.project(h, false);
}

const CpuScales = struct {
    cols: usize = 4,
    bytes: []const u8,
    base: usize,
    mode: u8,
    table: []const u8,
    rows: []const u8,
    keys: []const u32,
    values: []const u8,
    start: usize,
    end: usize,

    fn read(s: CpuScales, row: usize, idx: usize) u8 {
        if (s.mode == 0) return s.bytes[s.base + idx];
        const j = if (s.mode == 2) row * ((s.cols + 3) / 4) * 4 + idx % s.cols else idx;
        const code = (s.bytes[s.base + j / 4] >> @intCast(2 * (j % 4))) & 3;
        if (code != 3) return if (s.mode == 1) s.table[code] else s.rows[row] + code;
        var lo = s.start;
        var hi = s.end;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (s.keys[mid] < idx) lo = mid + 1 else hi = mid;
        }
        std.debug.assert(lo < s.end and s.keys[lo] == idx);
        return s.values[lo];
    }
};

test "ragged UE8M0 raw, LUT and row FoR preserve bytes and expert-local escapes" {
    var data: [257]u8 = undefined;
    for (data[1..], 0..) |*v, i| v.* = @intCast(i);
    var s = CpuScales{ .bytes = &data, .base = 1, .mode = 0, .table = &.{ 120, 127, 134, 0 }, .rows = &.{ 0, 252 }, .keys = &.{ 99, 0, 3, 7, 0 }, .values = &.{ 55, 254, 0, 131, 44 }, .start = 1, .end = 4 };
    for (0..256) |i| try std.testing.expectEqual(@as(u8, @intCast(i)), s.read(0, i));
    data[1] = 0b11_10_01_11;
    data[2] = 0b11_01_00_10;
    s.mode = 1;
    for ([_]u8{ 254, 127, 134, 0, 134, 120, 127, 131 }, 0..) |v, i| try std.testing.expectEqual(v, s.read(i / 4, i));
    s.mode = 2;
    s.cols = 3;
    data[1] = 0b00_10_01_11;
    data[2] = 0b00_01_00_11;
    for ([_]u8{ 254, 1, 2, 0, 252, 253 }, 0..) |v, i| try std.testing.expectEqual(v, s.read(i / 3, i));
    s.cols = 4;
    data[1] = 0b11_10_01_11;
    data[2] = 0b11_01_00_10;
    for ([_]u8{ 254, 1, 2, 0, 254, 252, 253, 131 }, 0..) |v, i| try std.testing.expectEqual(v, s.read(i / 4, i));
}

const Block = mxfp4_nax.Block;
const scale = mxfp4_nax.scale;
const decode = mxfp4_nax.decode;
const quant = mxfp4_nax.quant;
const dot = mxfp4_nax.dot;
const bf = mlp.bf;
fn activate(v: f32) f32 {
    return mlp.activationRef(v, true);
}
fn simdDot(x: []const f32, w: []const u8, s: []const u8) f32 {
    var lanes: [32]f32 = @splat(0);
    for (w, 0..) |byte, i| {
        const sw = scale(s[i / 16]);
        const lane = &lanes[i % 32];
        lane.* = @mulAdd(f32, decode(byte & 15) * sw, x[i * 2], lane.*);
        lane.* = @mulAdd(f32, decode(byte >> 4) * sw, x[i * 2 + 1], lane.*);
    }
    return reduceLanes(&lanes);
}

fn reduceLanes(lanes: *[32]f32) f32 {
    var n: usize = 16;
    while (n > 0) : (n /= 2) for (0..n) |i| {
        lanes[i] += lanes[i + n];
    };
    return lanes[0];
}

test "ragged two projections match dense dead experts and block INT8 mix" {
    const l = 128;
    const full = 7168;
    var gen = std.Random.DefaultPrng.init(1254);
    const rng = gen.random();
    var x: [l]f32 = undefined;
    for (&x) |*v| v.* = bf(rng.float(f32) * 2 - 1);
    var qx: [l / 32]Block = undefined;
    for (&qx, 0..) |*b, i| b.* = quant(x[i * 32 ..][0..32]);
    var ref: [l]f32 = @splat(0);
    var exact = ref;
    var approx = ref;
    for ([_]usize{ 32, 1792, 3584, 5376, 7168 }, 0..) |h, e| {
        var dense: [full]f32 = @splat(0);
        var hidden: [full]f32 = undefined;
        var estimated: [full]f32 = undefined;
        var qh: [full / 32]Block = undefined;
        // Insert a dead span at a SIMD iteration boundary. Its w1 rows are zero.
        const split = h / 128 * 64;
        const gap = full - h;
        for (0..h) |i| {
            var w: [l / 2]u8 = undefined;
            rng.bytes(&w);
            const base: u8 = 124 + @as(u8, @intCast(i % 2));
            const raw = [_]u8{ base, base + 1, base + 2, base };
            const s = CpuScales{ .bytes = &.{0x24}, .base = 0, .mode = 2, .rows = &.{base}, .table = &.{}, .keys = &.{}, .values = &.{}, .start = 0, .end = 0 };
            var sw: [4]u8 = undefined;
            for (&sw, 0..) |*v, j| v.* = s.read(0, j);
            dense[if (i < split) i else i + gap] = activate(simdDot(&x, &w, &raw));
            hidden[i] = activate(simdDot(&x, &w, &sw));
            estimated[i] = activate(dot(&qx, &w, &sw));
        }
        for (qh[0 .. h / 32], 0..) |*b, i| b.* = quant(estimated[i * 32 ..][0..32]);
        const weight = @as(f32, @floatFromInt(e + 1)) / 15;
        // LUT codes continue across rows, including when H=32.
        var codes: [1 + l * full / 128]u8 = @splat(0);
        const down = CpuScales{ .bytes = &codes, .base = 1, .mode = 1, .rows = &.{}, .table = &.{ 118, 119, 120, 0 }, .keys = &.{}, .values = &.{}, .start = 0, .end = 0 };
        for (0..l) |c| {
            var w: [full / 2]u8 = undefined;
            rng.bytes(&w);
            var compact: [full / 2]u8 = undefined;
            @memcpy(compact[0 .. split / 2], w[0 .. split / 2]);
            @memcpy(compact[split / 2 .. h / 2], w[(split + gap) / 2 ..]);
            var raw: [full / 32]u8 = @splat(118);
            const offset = c * (h / 32);
            for (0..h / 32) |j| {
                const code: u8 = @intCast((j + c) % 3);
                codes[1 + (offset + j) / 4] |= code << @intCast(2 * ((offset + j) % 4));
                raw[if (j < split / 32) j else j + gap / 32] = 118 + code;
            }
            var sw: [full / 32]u8 = undefined;
            for (sw[0 .. h / 32], 0..) |*v, j| v.* = down.read(c, offset + j);
            ref[c] = @mulAdd(f32, weight, simdDot(&dense, &w, &raw), ref[c]);
            exact[c] = @mulAdd(f32, weight, simdDot(hidden[0..h], compact[0 .. h / 2], sw[0 .. h / 32]), exact[c]);
            approx[c] = @mulAdd(f32, weight, dot(qh[0 .. h / 32], compact[0 .. h / 2], sw[0 .. h / 32]), approx[c]);
        }
    }
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&ref), std.mem.asBytes(&exact));
    var aa: f64 = 0;
    var bb: f64 = 0;
    var ab: f64 = 0;
    for (ref, approx) |v, w| {
        const a: f64 = v;
        const b: f64 = w;
        aa += a * a;
        bb += b * b;
        ab += a * b;
    }
    try std.testing.expect(ab / @sqrt(aa * bb) > 0.99995);
}

test "mistral5 SIMD ragged decode uses live width with padded hidden pitch" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    // The first token loses the unit within an eight-value dot before
    // cancellation. The second keeps it and checks the padded W2 stride.
    var values: [192]f32 = @splat(1);
    values[0] = 0x1p24;
    values[64] = -0x1p24;
    values[96] = 0;
    values[96 + 64] = 0;
    const x = try api.newData(&values, &.{ 2, 96 }, .float32);
    defer api.free(x);
    const ids = try api.newData(&[_]u32{ 0, 0 }, &.{ 2, 1 }, .uint32);
    defer api.free(ids);
    const weights = try api.newData(&[_]f32{ 1, 0.5 }, &.{ 2, 1 }, .float32);
    defer api.free(weights);
    const width = try api.newData(&@as(u32, 32), &.{1}, .uint32);
    defer api.free(width);
    const zero = try api.newData(&@as(u32, 0), &.{1}, .uint32);
    defer api.free(zero);
    const mode = try api.newData(&@as(u8, 0), &.{1}, .uint8);
    defer api.free(mode);
    const table = try api.newData(&@as(u32, 0), &.{4}, .uint8);
    defer api.free(table);
    const raw = try api.newData(&@as([96]u8, @splat(127)), &.{96}, .uint8);
    defer api.free(raw);
    var data: [1536]u8 = @splat(0);
    for (0..96) |i| data[i * 16] = 0x02;
    const packed_w = try api.newData(&data, &.{1536}, .uint8);
    defer api.free(packed_w);
    for (0..32) |i| {
        data[i * 48 + 1] = 0x02;
        data[i * 48 + 16] = 0;
    }
    const up_w = try api.newData(&data, &.{1536}, .uint8);
    defer api.free(up_w);
    const scales = Scales{ .raw = raw, .codes = raw, .scale_mode = mode, .lut = table, .row_base = raw, .row_off = zero, .esc_off = ids, .esc_idx = zero, .esc_val = mode };
    const bank = RaggedBank{
        .max_h = 64,
        .expert_h = width,
        .w1_data = up_w,
        .w2_data = packed_w,
        .w1_offs16 = zero,
        .w2_offs16 = zero,
        .ws1_offs = zero,
        .ws2_offs = zero,
        .ws1 = scales,
        .ws2 = scales,
    };
    // Only the window count enters the sorted grid. Reuse the two-row shape.
    const sorted = Plan{ .bank = bank, .ids = ids, .l = 96, .topk = 1, .rows = 2, .limit = 16, .routes = .{ ids, ids } };
    try std.testing.expectEqual([3]c_int{ 2 * 256, 2, 1 }, (try sorted.config(false, false)).grid);
    try std.testing.expectEqual([3]c_int{ 2 * 256, 2, 1 }, (try sorted.config(false, true)).grid);
    const y = try forwardRagged(x, ids, weights, bank, 16);
    defer api.free(y);
    for (try api.data(f32, y), 0..) |v, i| try std.testing.expectEqual(@as(f32, if (i < 96) 0 else 0.5), v);

    // Probe both ends of the third iteration in opposite SIMD halves.
    var tail_bank = bank;
    var tail_w: [32 * 768]u8 = @splat(0);
    tail_w[32 * 16] = 0x02;
    tail_w[3 * 768 + 47 * 16 + 15] = 0x40;
    tail_bank.w1_data = try api.newData(&tail_w, &.{tail_w.len}, .uint8);
    defer api.free(tail_bank.w1_data);
    tail_bank.ws1.raw = try api.newData(&@as([32 * 48]u8, @splat(127)), &.{32 * 48}, .uint8);
    defer api.free(tail_bank.ws1.raw);
    const ones = try api.newData(&@as([1536]u16, @splat(0x3f80)), &.{ 1, 1536 }, .bfloat16);
    defer api.free(ones);
    const decode_plan = Plan{ .bank = tail_bank, .ids = ids, .l = 1536, .topk = 1, .rows = 1, .limit = 16 };
    const h = try decode_plan.project(ones, true);
    defer api.free(h);
    try std.testing.expectEqualSlices(f32, &.{ activate(1), 0, 0, activate(2) }, (try api.data(f32, h))[0..4]);
}

test "mistral5 ragged decode tiles sixteen rows on K=768 W1 (LANES=8) and eight rows on W2" {
    var p = Plan{ .bank = undefined, .ids = undefined, .l = 768, .topk = 10, .rows = 10, .limit = 16 };
    p.bank.max_h = 4096;
    try std.testing.expectEqual(@as(c_int, 8), p.decodeLanes(true));
    try std.testing.expectEqual(@as(c_int, 16), p.decodeLanes(false));
    for ([_]bool{ true, false }) |up| {
        const cfg = try p.config(up, false);
        try std.testing.expectEqual([3]c_int{ 64, 1, 1 }, cfg.group);
        try std.testing.expectEqual([3]c_int{ if (up) 256 * 64 else 96 * 64, 10, 1 }, cfg.grid);
    }
}

pub fn testFlashNonNaxRaggedTiles() !void {
    var p = Plan{ .bank = undefined, .ids = undefined, .l = 1536, .topk = 10, .rows = 10, .limit = 16 };
    p.bank.max_h = 7168;
    for ([_]bool{ true, false }) |up| {
        const cfg = try p.config(up, false);
        try std.testing.expectEqual([3]c_int{ 64, 1, 1 }, cfg.group);
        try std.testing.expectEqual([3]c_int{ if (up) 896 * 64 else 192 * 64, 10, 1 }, cfg.grid);
    }
    // Exercise production sorted gridConfig() for both up and down projections (64 cols x 256 threads).
    var sorted = p;
    sorted.routes = .{ undefined, undefined };
    const windows_y: c_int = 7;
    for ([_]bool{ true, false }) |up| {
        const cfg = try sorted.gridConfig(up, false, windows_y);
        try std.testing.expectEqual([3]c_int{ 256, 1, 1 }, cfg.group);
        try std.testing.expectEqual([3]c_int{ if (up) 112 * 256 else 24 * 256, windows_y, 1 }, cfg.grid);
    }
    try std.testing.expect(p.l <= 2048 and @rem(p.l, 32) == 0);
    try std.testing.expect(p.bank.max_h <= 7168 and @rem(p.bank.max_h, 32) == 0);
}

test "mistral5 Flash ragged decode and non-NAX smat tile exact widths" {
    try testFlashNonNaxRaggedTiles();
}

test "mistral5 ragged decode maps two rows and one uint4 per lane through K and row tails" {
    const n = 19;
    const max_k = 7168;
    var gen = std.Random.DefaultPrng.init(122);
    const rng = gen.random();
    var x: [max_k]f32 = undefined;
    for (&x) |*v| v.* = bf(rng.float(f32) * 2 - 1);
    var w: [max_k / 2]u8 = undefined;
    var data: [n * (max_k / 32)]u8 = undefined;
    var raw: [max_k / 32]u8 = undefined;
    var bases: [n]u8 = undefined;
    for (&bases, 0..) |*v, i| v.* = @intCast(117 + i % 3);
    for ([_]usize{ 32, 96, 352, 768, 1536, 4096, max_k }) |k| {
        const blocks = k / 32;
        const keys = [_]u32{ 0, @intCast(n * blocks - 1) };
        for (0..3) |mode| {
            @memset(&data, 0);
            const s = CpuScales{ .cols = blocks, .bytes = &data, .base = 0, .mode = @intCast(mode), .table = &.{ 119, 117, 121 }, .rows = &bases, .keys = &keys, .values = &.{ 122, 118 }, .start = 0, .end = 2 };
            for (0..n * blocks) |idx| {
                const code: u8 = if (idx == keys[0] or idx == keys[1]) 3 else @intCast((idx + idx / blocks) % 3);
                const j = if (mode == 2) idx + idx / blocks * ((4 - blocks % 4) % 4) else idx;
                if (mode == 0) data[idx] = 118 + code else data[j / 4] |= code << @intCast(2 * (j % 4));
            }
            for (0..(n + 1) / 2) |sg| {
                rng.bytes(w[0 .. k / 2]);
                for (0..2) |c| {
                    const row = 2 * sg + c;
                    if (row >= n) break;
                    var lanes: [32]f32 = @splat(0);
                    for (0..blocks) |b| {
                        const lane = 16 * (sg % 2) + b % 16;
                        const sw = scale(s.read(row, row * blocks + b));
                        var sum = lanes[lane];
                        for (0..4) |j| {
                            const word = std.mem.readInt(u32, w[b * 16 + j * 4 ..][0..4], .little);
                            var partial: f32 = 0;
                            for (0..8) |i| partial = @mulAdd(f32, decode((word >> @intCast(4 * i)) & 15), x[b * 32 + j * 8 + i], partial);
                            sum = @mulAdd(f32, partial, sw, sum);
                        }
                        lanes[lane] = sum;
                    }
                    for (raw[0..blocks], 0..) |*v, j| v.* = s.read(row, row * blocks + j);
                    const ref = simdDot(x[0..k], w[0 .. k / 2], raw[0..blocks]);
                    try std.testing.expectApproxEqAbs(ref, reduceLanes(&lanes), 1e-5);
                }
            }
        }
    }
}

test "mistral5 ragged dispatch respects both group capacity and the row threshold" {
    try std.testing.expect(!needsSort(32, 512, 64));
    try std.testing.expect(needsSort(52, 520, 64));
    try std.testing.expect(needsSort(25, 250, 25));
}

test "mistral5 SUSHI_M5_NAX_MIN_ROWS defaults and clamps the crossover" {
    try std.testing.expectEqual(25, parseNaxMinRows(null));
    try std.testing.expectEqual(25, parseNaxMinRows(""));
    try std.testing.expectEqual(25, parseNaxMinRows("16x"));
    try std.testing.expectEqual(8, parseNaxMinRows("-1"));
    try std.testing.expectEqual(20, parseNaxMinRows("20"));
    try std.testing.expectEqual(64, parseNaxMinRows("100"));
    const raw = std.c.getenv("SUSHI_M5_NAX_MIN_ROWS");
    try std.testing.expectEqual(parseNaxMinRows(if (raw) |v| std.mem.span(v) else null), naxMinRows());
}

test "mistral5 grouped routes compact first occurrences and split every fourth hit" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    for ([_]usize{ 1, 3, 8, 15, 16, 17, 31, 32 }) |t| {
        var routes: [512]u32 = undefined;
        for (&routes, 0..) |*v, i| v.* = @intCast(if (i % 16 == 0) 0 else i);
        const count: c_int = @intCast(t * 16);
        const ids = try api.newData(&routes, &.{count}, .uint32);
        defer api.free(ids);
        const groups = try groupSmall(ids, count);
        defer api.free(groups);
        const data = try api.data(u32, groups);
        var g: usize = 0;
        for (0..t * 16) |i| {
            if (i % 16 == 0 and i % 64 != 0) continue;
            const row = data[g * 6 ..][0..6];
            const n = if (i % 64 == 0) @min(t - i / 16, 4) else 1;
            try std.testing.expectEqual(routes[i], row[0]);
            try std.testing.expectEqual(n, row[1]);
            for (0..n) |j| try std.testing.expectEqual(i + 16 * j, row[2 + j]);
            g += 1;
        }
        while (g < t * 16) : (g += 1) try std.testing.expectEqual(0, data[g * 6 + 1]);
    }
}

test "mistral5 grouped SIMD projections and short NAX batches preserve parity within each path" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const n = 288;
    var rng = std.Random.DefaultPrng.init(32);
    const max_rows = 65;
    var values: [max_rows * n]f32 = undefined;
    for (&values) |*v| v.* = rng.random().float(f32) - 0.5;
    var bytes: [n * n / 2]u8 = undefined;
    rng.random().bytes(&bytes);
    const w = try api.newData(&bytes, &.{bytes.len}, .uint8);
    defer api.free(w);
    const widths = try api.newData(&[_]u32{ n, n, n }, &.{3}, .uint32);
    defer api.free(widths);
    const zero = try api.newData(&[_]u32{ 0, 0, 0 }, &.{3}, .uint32);
    defer api.free(zero);
    const modes = try api.newData(&[_]u8{ 0, 1, 2 }, &.{3}, .uint8);
    defer api.free(modes);
    const raw = try api.newData(&@as([n * 9]u8, @splat(119)), &.{n * 9}, .uint8);
    defer api.free(raw);
    var packed_codes: [n * 3]u8 = @splat(0x24);
    packed_codes[0] = 3;
    const codes = try api.newData(&packed_codes, &.{n * 3}, .uint8);
    defer api.free(codes);
    const offsets = try api.newData(&[_]u32{ 0, 0, 1, 2 }, &.{4}, .uint32);
    defer api.free(offsets);
    const table = try api.newData(&[_]u8{ 124, 122, 0, 0, 117, 118, 119, 0, 0, 0, 0, 0 }, &.{12}, .uint8);
    defer api.free(table);
    const keys = try api.newData(&@as([12]u32, @splat(0)), &.{12}, .uint32);
    defer api.free(keys);
    const scales = Scales{ .raw = raw, .codes = codes, .scale_mode = modes, .lut = table, .row_base = raw, .row_off = zero, .esc_off = offsets, .esc_idx = keys, .esc_val = table };
    const bank = RaggedBank{ .max_h = n, .expert_h = widths, .w1_data = w, .w2_data = w, .w1_offs16 = zero, .w2_offs16 = zero, .ws1_offs = zero, .ws2_offs = zero, .ws1 = scales, .ws2 = scales };
    for (1..5) |i| {
        const t: c_int = @intCast(i);
        const ids = try api.newData(&[_]u32{ 0, 1, 2, 2, 0, 1, 1, 2, 0, 0, 2, 1 }, &.{ t, 3 }, .uint32);
        defer api.free(ids);
        const x = try api.newData(&values, &.{ t, n }, .float32);
        defer api.free(x);
        const p = Plan{ .bank = bank, .ids = ids, .l = n, .topk = 3, .rows = t * 3, .limit = 16 };
        var grouped = p;
        grouped.groups = try groupSmall(ids, p.rows);
        defer api.free(grouped.groups.?);
        // Compare four live slots against the former widened-input path.
        const narrow = if (i == 4) try api.astype(x, .bfloat16) else null;
        defer if (narrow) |a| api.free(a);
        const wide = if (narrow) |a| try api.astype(a, .float32) else null;
        defer if (wide) |a| api.free(a);
        const h = try p.project(wide orelse x, true);
        defer api.free(h);
        const gh = try grouped.project(narrow orelse x, true);
        defer api.free(gh);
        const y = try p.project(h, false);
        defer api.free(y);
        const gy = try grouped.project(gh, false);
        defer api.free(gy);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h)), std.mem.sliceAsBytes(try api.data(f32, gh)));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, y)), std.mem.sliceAsBytes(try api.data(f32, gy)));
    }

    if (!@import("sushi_device").current().has(.matrix_g17)) return;
    var reference: [max_rows * n]f32 = undefined;
    var routes: [max_rows * 3]u32 = undefined;
    for (&routes, 0..) |*v, i| v.* = @intCast(i % 3);
    // Isolate the raw-scale expert for an independent two-projection check.
    var mix: [max_rows * 3]f32 = @splat(0.25);
    mix[0..3].* = .{ 1, 0, 0 };
    const moe = @import("mistral5_moe.zig");
    const norm_bits: [n]u16 = @splat(0x3f80);
    const norm = try api.newData(&norm_bits, &.{n}, .bfloat16);
    defer api.free(norm);
    const threshold = naxMinRows();
    for ([_]c_int{ 1, 7, 6, threshold + 1, threshold }) |t| {
        const ids = try api.newData(&routes, &.{ t, 3 }, .uint32);
        defer api.free(ids);
        const x = try api.newData(&values, &.{ t, n }, .float32);
        defer api.free(x);
        const weights = try api.newData(&mix, &.{ t, 3 }, .float32);
        defer api.free(weights);
        const pairs = try forwardRaggedPairs(x, ids, weights, bank, 16);
        defer api.free(pairs);
        try std.testing.expectEqual(t * 3, api.getShape(pairs)[0]);
        const y = try mxfp4_nax.mixPairs(specs[5], pairs, weights);
        defer api.free(y);
        const fused = try moe.mixNorm(pairs, weights, norm, 1e-5, n, 3);
        defer api.free(fused);
        const separate = try moe.mixNorm(y, weights, norm, 1e-5, n, 0);
        defer api.free(separate);
        try std.testing.expectEqualSlices(u16, try api.data(u16, separate), try api.data(u16, fused));
        const actual = try api.data(f32, y);
        if (t == 7) try std.testing.expectEqualSlices(f32, reference[0..n], actual[0..n]);
        if (t == 1 or t == 7 or t > threshold) {
            @memcpy(reference[0..actual.len], actual);
        } else {
            try std.testing.expectEqualSlices(f32, reference[0..actual.len], actual);
        }
    }
    var blocks: [n / 32]Block = undefined;
    for (&blocks, 0..) |*b, i| b.* = quant(values[i * 32 ..][0..32]);
    const exps: [n / 32]u8 = @splat(119);
    var hidden: [n]f32 = undefined;
    for (&hidden, 0..) |*v, i| v.* = activate(dot(&blocks, bytes[i * (n / 2) ..][0 .. n / 2], &exps));
    for (&blocks, 0..) |*b, i| b.* = quant(hidden[i * 32 ..][0..32]);
    for (reference[0..n], 0..) |v, i| {
        const expected = dot(&blocks, bytes[i * (n / 2) ..][0 .. n / 2], &exps);
        try std.testing.expectApproxEqAbs(expected, v, 1e-5);
    }
}

test "mistral5 forwardRagged matches CPU across grouped and sorted cutovers" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    // Expert e broadcasts column e in both projections. An unused peak
    // makes INT8 rounding observable even with exactly representable inputs.
    const device = @import("sushi_device");
    const k = 16;
    const n = 32;
    var packed_w: [k * n * 16]u8 = @splat(0);
    var offsets: [k]u32 = undefined;
    for (&offsets, 0..) |*off, e| {
        off.* = @intCast(e * n);
        for (0..n) |i| packed_w[(e * n + i) * 16 + e / 2] = if (e % 2 == 0) 2 else 0x20;
    }
    const w = try api.newData(&packed_w, &.{packed_w.len}, .uint8);
    defer api.free(w);
    const offs = try api.newData(&offsets, &.{k}, .uint32);
    defer api.free(offs);
    const widths = try api.newData(&@as([k]u32, @splat(n)), &.{k}, .uint32);
    defer api.free(widths);
    const mode = try api.newData(&@as([k]u8, @splat(0)), &.{k}, .uint8);
    defer api.free(mode);
    const raw = try api.newData(&@as([k * n]u8, @splat(127)), &.{k * n}, .uint8);
    defer api.free(raw);
    const table = try api.newData(&@as([4 * k]u8, @splat(0)), &.{4 * k}, .uint8);
    defer api.free(table);
    const esc = try api.newData(&@as([k + 1]u32, @splat(0)), &.{k + 1}, .uint32);
    defer api.free(esc);
    const scales = Scales{ .raw = raw, .codes = raw, .scale_mode = mode, .lut = table, .row_base = raw, .row_off = offs, .esc_off = esc, .esc_idx = offs, .esc_val = mode };
    const bank = RaggedBank{ .max_h = n, .expert_h = widths, .w1_data = w, .w2_data = w, .w1_offs16 = offs, .w2_offs16 = offs, .ws1_offs = offs, .ws2_offs = offs, .ws1 = scales, .ws2 = scales };
    var values: [322][n]f32 = @splat(@splat(8));
    var routes: [322][k]u32 = undefined;
    var mix: [322][k]f32 = undefined;
    for (0..322) |r| for (0..k) |j| {
        values[r][j] = @as(f32, @floatFromInt(r + j + 1)) / 16;
        routes[r][j] = @intCast((r + j) % k);
        mix[r][j] = @as(f32, @floatFromInt(j + 1)) / 64;
    };
    const dev = device.current();
    const Case = struct { profile: device.Profile, rows: []const c_int };
    const cases = [_]Case{
        .{ .profile = dev, .rows = &.{ 1, 2, 8, 16, 17, 24, 25, 32, 33, 321 } },
        .{ .profile = device.simdOnly(), .rows = &.{ 24, 25, 33, 321 } },
        .{ .profile = device.Profile.from("g17s", .{ .major = 26, .minor = 2 }, false), .rows = &.{ 24, 25 } },
    };
    for (cases) |case| {
        const profile = device.withProfile(case.profile);
        defer profile.end();
        for (case.rows) |t| {
            const int8 = case.profile.has(.matrix_g17) and (t >= naxMinRows() or t > 32);
            const ids = try api.newData(&routes, &.{ t, k }, .uint32);
            defer api.free(ids);
            const x = try api.newData(&values, &.{ t, n }, .float32);
            defer api.free(x);
            const weights = try api.newData(&mix, &.{ t, k }, .float32);
            defer api.free(weights);
            const y = try forwardRagged(x, ids, weights, bank, 16);
            defer api.free(y);
            const actual = try api.data(f32, y);
            for (0..@intCast(t)) |r| {
                const block = quant(&values[r]);
                var expected: f32 = 0;
                for (routes[r], mix[r]) |e, weight| {
                    const v = if (int8) @as(f32, @floatFromInt(block.x[e])) * block.sx else values[r][e];
                    const h = activate(v);
                    expected = @mulAdd(f32, weight, if (int8) (h / 127) * 127 else h, expected);
                }
                for (actual[r * n ..][0..n]) |v| try std.testing.expectApproxEqAbs(expected, v, 1e-5);
            }
        }
        if (!dev.has(.matrix_g17)) break;
    }
}

test "mistral5 lossless m5_scale guards E8M0 NaN sentinel 0xFF" {
    try std.testing.expect(std.mem.indexOf(u8, decoder_header, "(v==255u)?NAN:") != null);
}

test "mistral5 grouped decode preserves bit-exact parity for count 1, 2, 3, 4, 5, 8" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const n = 128;
    var rng = std.Random.DefaultPrng.init(2026);
    var values: [8 * n]f32 = undefined;
    for (&values) |*v| v.* = rng.random().float(f32) * 2 - 1;
    var bytes: [n * n / 2]u8 = undefined;
    rng.random().bytes(&bytes);
    const w = try api.newData(&bytes, &.{bytes.len}, .uint8);
    defer api.free(w);
    const widths = try api.newData(&[_]u32{ n, n }, &.{2}, .uint32);
    defer api.free(widths);
    const zero = try api.newData(&[_]u32{ 0, 0 }, &.{2}, .uint32);
    defer api.free(zero);
    const modes = try api.newData(&[_]u8{ 0, 1 }, &.{2}, .uint8);
    defer api.free(modes);
    const raw = try api.newData(&@as([n * 4]u8, @splat(121)), &.{n * 4}, .uint8);
    defer api.free(raw);
    var packed_codes: [n]u8 = @splat(0x24);
    packed_codes[0] = 3;
    const codes = try api.newData(&packed_codes, &.{n}, .uint8);
    defer api.free(codes);
    const offsets = try api.newData(&[_]u32{ 0, 0, 1 }, &.{3}, .uint32);
    defer api.free(offsets);
    const table = try api.newData(&[_]u8{ 118, 120, 0, 0, 119, 122, 124, 0 }, &.{8}, .uint8);
    defer api.free(table);
    const keys = try api.newData(&@as([4]u32, @splat(0)), &.{4}, .uint32);
    defer api.free(keys);
    const scales = Scales{ .raw = raw, .codes = codes, .scale_mode = modes, .lut = table, .row_base = raw, .row_off = zero, .esc_off = offsets, .esc_idx = keys, .esc_val = table };
    const bank = RaggedBank{ .max_h = n, .expert_h = widths, .w1_data = w, .w2_data = w, .w1_offs16 = zero, .w2_offs16 = zero, .ws1_offs = zero, .ws2_offs = zero, .ws1 = scales, .ws2 = scales };

    for ([_]c_int{ 1, 2, 3, 4, 5, 8 }) |count| {
        var routes: [8]u32 = @splat(0);
        // Exercise both ns==1 (expert 1) and multi-row groups (expert 0: 1..4 per group, split at 4).
        if (count >= 2) routes[0] = 1;
        const ids = try api.newData(&routes, &.{ count, 1 }, .uint32);
        defer api.free(ids);
        const x_f32 = try api.newData(&values, &.{ count, n }, .float32);
        defer api.free(x_f32);
        const x_bf16 = try api.astype(x_f32, .bfloat16);
        defer api.free(x_bf16);
        // Independent FP32 reference widened from the same BF16 values (bypasses BF16 uint4/bfloat4 load path).
        const x_ref_f32 = try api.astype(x_bf16, .float32);
        defer api.free(x_ref_f32);
        const p = Plan{ .bank = bank, .ids = ids, .l = n, .topk = 1, .rows = count, .limit = 16 };
        var grouped = p;
        grouped.groups = try groupSmall(ids, count);
        defer api.free(grouped.groups.?);

        // W1 (bfloat16 input, FUSE_ACT=1) and W2 (float32 input, FUSE_ACT=0).
        const h_ind = try p.project(x_ref_f32, true);
        defer api.free(h_ind);
        const h_ref = try p.project(x_bf16, true);
        defer api.free(h_ref);
        const h_grp = try grouped.project(x_bf16, true);
        defer api.free(h_grp);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h_ind)), std.mem.sliceAsBytes(try api.data(f32, h_ref)));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h_ind)), std.mem.sliceAsBytes(try api.data(f32, h_grp)));

        const y_ref = try p.project(h_ind, false);
        defer api.free(y_ref);
        const y_grp = try grouped.project(h_grp, false);
        defer api.free(y_grp);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, y_ref)), std.mem.sliceAsBytes(try api.data(f32, y_grp)));

        // Unaligned contiguous BF16 offset view (4 elements = 8 bytes into backing buffer) exercises ACT_ALIGNED16=false.
        if (count == 2 or count == 5) {
            const total: c_int = count * n;
            var padded: [8 * n + 4]f32 = @splat(0);
            @memcpy(padded[4 .. 4 + @as(usize, @intCast(total))], values[0..@intCast(total)]);
            const pad_f32 = try api.newData(&padded, &.{total + 4}, .float32);
            defer api.free(pad_f32);
            const pad_bf16 = try api.astype(pad_f32, .bfloat16);
            defer api.free(pad_bf16);
            const flat_unaligned = try api.slice(pad_bf16, &.{4}, &.{total + 4}, &.{1});
            defer api.free(flat_unaligned);
            const x_unaligned = try api.reshape(flat_unaligned, &.{ count, n });
            defer api.free(x_unaligned);
            try std.testing.expectEqual(@as(usize, 8), api.engine.byteOffset(x_unaligned).? % 16);

            const h_u_ref = try p.project(x_unaligned, true);
            defer api.free(h_u_ref);
            const h_u_grp = try grouped.project(x_unaligned, true);
            defer api.free(h_u_grp);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h_ind)), std.mem.sliceAsBytes(try api.data(f32, h_u_ref)));
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, h_ind)), std.mem.sliceAsBytes(try api.data(f32, h_u_grp)));
        }
    }
}

test "mistral5 lossless branchless half4 FP4 ALU decode matches all 16 codes bit-for-bit including -0.0" {
    const expected = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };
    for (0..16) |code| {
        const c: u16 = @intCast(code);
        const h_bits: u16 = ((c & 7) << 9) | ((c & 8) << 12);
        const h: f16 = @bitCast(h_bits);
        const got: f32 = @as(f32, @floatCast(h)) * 16384.0;
        try std.testing.expectEqual(@as(u32, @bitCast(expected[code])), @as(u32, @bitCast(got)));
    }
    try std.testing.expect(std.mem.indexOf(u8, fp4_header, "m5_fp4[") == null);
    try std.testing.expect(std.mem.indexOf(u8, fp4_header, "m5_fp4_vec") != null);
}

test "mistral5 lossless K=768 LANES=8 W1 and singleton/multi-hit grouped decode parity on non-NAX and NAX" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const device = @import("sushi_device");
    const l: usize = 768; // blocks = 24 -> LANES = 8 on W1
    const h_dim: usize = 160; // 10 full 16-row LANES=8 tiles (and 20 full 8-row LANES=16 tiles)
    const blocks_w1 = l / 32;
    const blocks_w2 = h_dim / 32;
    var rng = std.Random.DefaultPrng.init(7680);

    var w1_bytes: [h_dim * (l / 2)]u8 = undefined;
    var w2_bytes: [l * (h_dim / 2)]u8 = undefined;
    rng.random().bytes(&w1_bytes);
    rng.random().bytes(&w2_bytes);
    const w1 = try api.newData(&w1_bytes, &.{w1_bytes.len}, .uint8);
    defer api.free(w1);
    const w2 = try api.newData(&w2_bytes, &.{w2_bytes.len}, .uint8);
    defer api.free(w2);

    // 3 experts: mode 0 (raw), mode 1 (LUT with 1 escape at idx 0 -> fast path lo+1==hi), mode 2 (FoR with 2 escapes at idx 0,7 -> bsearch).
    const widths = try api.newData(&[_]u32{ h_dim, h_dim, h_dim }, &.{3}, .uint32);
    defer api.free(widths);
    const zero3 = try api.newData(&[_]u32{ 0, 0, 0 }, &.{3}, .uint32);
    defer api.free(zero3);
    const modes = try api.newData(&[_]u8{ 0, 1, 2 }, &.{3}, .uint8);
    defer api.free(modes);
    const raw_len = @max(h_dim * blocks_w1, l * blocks_w2);
    var raw_buf: [raw_len]u8 = @splat(121);
    const raw = try api.newData(&raw_buf, &.{raw_len}, .uint8);
    defer api.free(raw);
    const w1_code_stride = h_dim * ((blocks_w1 + 3) / 4);
    var codes_w1: [2 * w1_code_stride]u8 = @splat(0x24);
    // Expert 1 slice [0 .. w1_code_stride): only idx 0 is escaped (matches esc_idx1[0..1] = {0}).
    codes_w1[0] = 0b00_10_01_11; // idx 0 = escape
    // Expert 2 slice [w1_code_stride .. 2*w1_code_stride): idx 0 and idx 7 are escaped (matches esc_idx1[1..3] = {0, 7}).
    codes_w1[w1_code_stride + 0] = 0b00_10_01_11; // idx 0 = escape
    codes_w1[w1_code_stride + 1] = 0b11_01_00_10; // idx 7 = escape
    const c_w1 = try api.newData(&codes_w1, &.{codes_w1.len}, .uint8);
    defer api.free(c_w1);
    const ws1_offs = try api.newData(&[_]u32{ 0, 0, @intCast(w1_code_stride) }, &.{3}, .uint32);
    defer api.free(ws1_offs);
    var codes_w2: [l * ((blocks_w2 + 3) / 4)]u8 = @splat(0x24);
    codes_w2[0] = 0b00_10_01_11; // idx 0 = escape
    const c_w2 = try api.newData(&codes_w2, &.{codes_w2.len}, .uint8);
    defer api.free(c_w2);
    const esc_off1 = try api.newData(&[_]u32{ 0, 0, 1, 3 }, &.{4}, .uint32);
    defer api.free(esc_off1);
    const esc_idx1 = try api.newData(&[_]u32{ 0, 0, 7 }, &.{3}, .uint32);
    defer api.free(esc_idx1);
    const esc_val1 = try api.newData(&[_]u8{ 123, 124, 120 }, &.{3}, .uint8);
    defer api.free(esc_val1);
    const esc_off2 = try api.newData(&[_]u32{ 0, 0, 1, 2 }, &.{4}, .uint32);
    defer api.free(esc_off2);
    const esc_idx2 = try api.newData(&[_]u32{ 0, 0 }, &.{2}, .uint32);
    defer api.free(esc_idx2);
    const esc_val2 = try api.newData(&[_]u8{ 123, 122 }, &.{2}, .uint8);
    defer api.free(esc_val2);
    const lut = try api.newData(&[_]u8{ 120, 121, 122, 0, 118, 120, 122, 0, 0, 0, 0, 0 }, &.{12}, .uint8);
    defer api.free(lut);
    var rb_buf: [l]u8 = @splat(119);
    const row_base = try api.newData(&rb_buf, &.{l}, .uint8);
    defer api.free(row_base);

    const ws1 = Scales{ .raw = raw, .codes = c_w1, .scale_mode = modes, .lut = lut, .row_base = row_base, .row_off = zero3, .esc_off = esc_off1, .esc_idx = esc_idx1, .esc_val = esc_val1 };
    const ws2 = Scales{ .raw = raw, .codes = c_w2, .scale_mode = modes, .lut = lut, .row_base = row_base, .row_off = zero3, .esc_off = esc_off2, .esc_idx = esc_idx2, .esc_val = esc_val2 };
    const bank = RaggedBank{ .max_h = h_dim, .expert_h = widths, .w1_data = w1, .w2_data = w2, .w1_offs16 = zero3, .w2_offs16 = zero3, .ws1_offs = ws1_offs, .ws2_offs = zero3, .ws1 = ws1, .ws2 = ws2 };

    var x_vals: [8 * l]f32 = undefined;
    for (&x_vals) |*v| v.* = bf(rng.random().float(f32) * 2 - 1);
    const x8_f32 = try api.newData(&x_vals, &.{ 8, l }, .float32);
    defer api.free(x8_f32);
    const x8_bf16 = try api.astype(x8_f32, .bfloat16);
    defer api.free(x8_bf16);

    // CPU oracle for row 0 on expert 0 (raw scale = 121) to validate LANES=8 W1 + LANES=16 W2 values!
    var raw_w1_s: [blocks_w1]u8 = @splat(121);
    var raw_w2_s: [blocks_w2]u8 = @splat(121);
    var cpu_h0: [h_dim]f32 = undefined;
    for (0..h_dim) |r| {
        cpu_h0[r] = activate(simdDot(x_vals[0..l], w1_bytes[r * (l / 2) ..][0 .. l / 2], &raw_w1_s));
    }
    var cpu_y0: [l]f32 = undefined;
    for (0..l) |r| {
        cpu_y0[r] = simdDot(&cpu_h0, w2_bytes[r * (h_dim / 2) ..][0 .. h_dim / 2], &raw_w2_s);
    }

    const dev = device.current();
    const profiles = [_]device.Profile{ device.simdOnly(), dev };
    for (profiles, 0..) |prof, pi| {
        if (pi == 1 and !dev.has(.matrix_g17)) break;
        const p_scope = device.withProfile(prof);
        defer p_scope.end();

        // Mix of singleton (expert 2 appears once) and multi-hit (experts 0, 1 appear 1..4+ times).
        const routes = [_]u32{ 0, 1, 2, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1 };
        for ([_]c_int{ 1, 2, 4, 8 }) |t| {
            const ids = try api.newData(&routes, &.{ t, 2 }, .uint32);
            defer api.free(ids);
            const x_t = try api.slice(x8_bf16, &.{ 0, 0 }, &.{ t, l }, &.{ 1, 1 });
            defer api.free(x_t);
            const p = Plan{ .bank = bank, .ids = ids, .l = l, .topk = 2, .rows = t * 2, .limit = 16 };
            try std.testing.expectEqual(@as(c_int, 8), p.decodeLanes(true));
            try std.testing.expectEqual(@as(c_int, 16), p.decodeLanes(false));
            var grouped = p;
            grouped.groups = try groupSmall(ids, p.rows);
            defer api.free(grouped.groups.?);

            const h_ref = try p.project(x_t, true);
            defer api.free(h_ref);
            const h_grp = try grouped.project(x_t, true);
            defer api.free(h_grp);
            const h_ref_d = try api.data(f32, h_ref);
            const h_grp_d = try api.data(f32, h_grp);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(h_ref_d), std.mem.sliceAsBytes(h_grp_d));

            const y_ref = try p.project(h_ref, false);
            defer api.free(y_ref);
            const y_grp = try grouped.project(h_grp, false);
            defer api.free(y_grp);
            const y_ref_d = try api.data(f32, y_ref);
            const y_grp_d = try api.data(f32, y_grp);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(y_ref_d), std.mem.sliceAsBytes(y_grp_d));

            // Slot 0 is token 0, expert 0 -> verify against independent CPU reference!
            for (0..h_dim) |i| try std.testing.expectApproxEqAbs(cpu_h0[i], h_ref_d[i], 1e-4);
            for (0..l) |i| try std.testing.expectApproxEqAbs(cpu_y0[i], y_ref_d[i], 1e-4);
        }
    }
}

test "mistral5 lossless non-NAX smat multi-block prefetch and non-mult-64 N bit-exact parity" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const device = @import("sushi_device");
    const dev_scope = device.withProfile(device.simdOnly());
    defer dev_scope.end();

    // L = 128 (blocks = 4 on W1) exercises the if (k + 1 < blocks) activation prefetch and
    // loop-carried a_tg barrier; H = 96 exercises non-multiple-of-64 N on W1 and blocks = 3 on W2.
    const l: usize = 128;
    const h_dim: usize = 96;
    const e_cnt: usize = 2;
    const blocks_w1 = l / 32;
    const blocks_w2 = h_dim / 32;
    var rng = std.Random.DefaultPrng.init(0x51a7);

    var w1_bytes: [e_cnt * h_dim * (l / 2)]u8 = undefined;
    var w2_bytes: [e_cnt * l * (h_dim / 2)]u8 = undefined;
    rng.random().bytes(&w1_bytes);
    rng.random().bytes(&w2_bytes);
    const w1 = try api.newData(&w1_bytes, &.{w1_bytes.len}, .uint8);
    defer api.free(w1);
    const w2 = try api.newData(&w2_bytes, &.{w2_bytes.len}, .uint8);
    defer api.free(w2);

    const w1_offs = try api.newData(&[_]u32{ 0, @intCast(h_dim * (l / 2) / 16) }, &.{e_cnt}, .uint32);
    defer api.free(w1_offs);
    const w2_offs = try api.newData(&[_]u32{ 0, @intCast(l * (h_dim / 2) / 16) }, &.{e_cnt}, .uint32);
    defer api.free(w2_offs);
    const widths = try api.newData(&[_]u32{ h_dim, h_dim }, &.{e_cnt}, .uint32);
    defer api.free(widths);
    const modes = try api.newData(&[_]u8{ 0, 0 }, &.{e_cnt}, .uint8);
    defer api.free(modes);
    var raw1_buf: [e_cnt * h_dim * blocks_w1]u8 = undefined;
    for (&raw1_buf, 0..) |*v, i| v.* = @intCast(125 + (i % 3)); // 0.25, 0.5, 1.0
    var raw2_buf: [e_cnt * l * blocks_w2]u8 = undefined;
    for (&raw2_buf, 0..) |*v, i| v.* = @intCast(125 + (i % 3));
    const raw1 = try api.newData(&raw1_buf, &.{raw1_buf.len}, .uint8);
    defer api.free(raw1);
    const raw2 = try api.newData(&raw2_buf, &.{raw2_buf.len}, .uint8);
    defer api.free(raw2);
    const ws1_offs = try api.newData(&[_]u32{ 0, @intCast(h_dim * blocks_w1) }, &.{e_cnt}, .uint32);
    defer api.free(ws1_offs);
    const ws2_offs = try api.newData(&[_]u32{ 0, @intCast(l * blocks_w2) }, &.{e_cnt}, .uint32);
    defer api.free(ws2_offs);
    const zero2 = try api.newData(&[_]u32{ 0, 0 }, &.{e_cnt}, .uint32);
    defer api.free(zero2);
    const esc_off = try api.newData(&[_]u32{ 0, 0, 0 }, &.{e_cnt + 1}, .uint32);
    defer api.free(esc_off);
    const lut = try api.newData(&@as([4 * e_cnt]u8, @splat(0)), &.{4 * e_cnt}, .uint8);
    defer api.free(lut);
    const esc_idx = try api.newData(&[_]u32{0}, &.{1}, .uint32);
    defer api.free(esc_idx);
    const esc_val = try api.newData(&[_]u8{0}, &.{1}, .uint8);
    defer api.free(esc_val);

    const ws1 = Scales{ .raw = raw1, .codes = raw1, .scale_mode = modes, .lut = lut, .row_base = raw1, .row_off = zero2, .esc_off = esc_off, .esc_idx = esc_idx, .esc_val = esc_val };
    const ws2 = Scales{ .raw = raw2, .codes = raw2, .scale_mode = modes, .lut = lut, .row_base = raw2, .row_off = zero2, .esc_off = esc_off, .esc_idx = esc_idx, .esc_val = esc_val };
    const bank = RaggedBank{ .max_h = h_dim, .expert_h = widths, .w1_data = w1, .w2_data = w2, .w1_offs16 = w1_offs, .w2_offs16 = w2_offs, .ws1_offs = ws1_offs, .ws2_offs = ws2_offs, .ws1 = ws1, .ws2 = ws2 };

    // Test both a partial single window (t = 33 -> live = 33 per expert, exercising has_m1 true & false)
    // and multi-window (t = 70 -> 64 + 6 rows per expert).
    for ([_]c_int{ 33, 70 }) |t| {
        const tu: usize = @intCast(t);
        const topk: c_int = 2;
        const count: usize = tu * @as(usize, @intCast(topk));
        var routes: [70 * 2]u32 = undefined;
        for (0..tu) |r| {
            routes[r * 2 + 0] = @intCast(r % 2);
            routes[r * 2 + 1] = @intCast((r + 1) % 2);
        }
        // Exact dyadic f32/f16 inputs in [-2.0, 2.0] (step 0.25) so half*half->f32 matmul across
        // 4 K-blocks has zero rounding difference vs decode_source and CPU reference.
        var x_vals: [70 * l]f32 = undefined;
        for (0..tu) |r| for (0..l) |c_idx| {
            const v: i32 = @as(i32, @intCast((r * 13 + c_idx * 7 + (c_idx / 32) * 5) % 17)) - 8;
            x_vals[r * l + c_idx] = @as(f32, @floatFromInt(v)) * 0.25;
        };
        var h_exact_vals: [70 * 2 * h_dim]f32 = undefined;
        for (0..count) |r| for (0..h_dim) |c_idx| {
            const v: i32 = @as(i32, @intCast((r * 11 + c_idx * 3 + (c_idx / 32) * 7) % 17)) - 8;
            h_exact_vals[r * h_dim + c_idx] = @as(f32, @floatFromInt(v)) * 0.25;
        };

        const ids = try api.newData(&routes, &.{ t, topk }, .uint32);
        defer api.free(ids);
        const x = try api.newData(&x_vals, &.{ t, l }, .float32);
        defer api.free(x);
        const h_exact = try api.newData(&h_exact_vals, &.{ @intCast(count), h_dim }, .float32);
        defer api.free(h_exact);

        const p_dec = Plan{ .bank = bank, .ids = ids, .l = l, .topk = topk, .rows = @intCast(count), .limit = 16 };
        var p_smat = p_dec;
        p_smat.routes = try mxfp4_nax.sortRoutes(specs[4], ids, @intCast(e_cnt));
        defer for (p_smat.routes.?) |r_arr| api.free(r_arr);

        // W1 (FUSE_ACT = true, K = 128 -> blocks = 4, N = 96 non-mult-64): bit-exact vs decode_source.
        // Note smat_source writes W1 in sorted route order while decode_source writes in slot order,
        // so scatter-compare via the sort slots permutation.
        const h_dec = try p_dec.project(x, true);
        defer api.free(h_dec);
        const h_smat = try p_smat.project(x, true);
        defer api.free(h_smat);
        const slot_perm = try api.data(u32, p_smat.routes.?[0]);
        const h_dec_d = try api.data(f32, h_dec);
        const h_smat_d = try api.data(f32, h_smat);
        for (slot_perm, 0..) |slot, sorted_row| {
            const expected_row = h_dec_d[@as(usize, slot) * h_dim ..][0..h_dim];
            const actual_row = h_smat_d[sorted_row * h_dim ..][0..h_dim];
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected_row), std.mem.sliceAsBytes(actual_row));
        }

        // W2 (FUSE_ACT = false, K = 96 -> blocks = 3, N = 128): smat reads sorted h_exact and scatters
        // directly to slot order; verify bit-exact against decode_source on the matching slot-ordered input.
        var h_sorted_vals: [70 * 2 * h_dim]f32 = undefined;
        for (slot_perm, 0..) |slot, sorted_row| {
            @memcpy(h_sorted_vals[sorted_row * h_dim ..][0..h_dim], h_exact_vals[@as(usize, slot) * h_dim ..][0..h_dim]);
        }
        const h_sorted = try api.newData(&h_sorted_vals, &.{ @intCast(count), h_dim }, .float32);
        defer api.free(h_sorted);
        const y_dec = try p_dec.project(h_exact, false);
        defer api.free(y_dec);
        const y_smat = try p_smat.project(h_sorted, false);
        defer api.free(y_smat);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f32, y_dec)), std.mem.sliceAsBytes(try api.data(f32, y_smat)));
    }
}
