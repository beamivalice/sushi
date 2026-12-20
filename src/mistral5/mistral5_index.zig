//! Causal DSA. Each FP8 query head and cached key owns one 132-byte row.
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const input = mlp.input;
const output = mlp.output;

const sparse = @import("../sparse_select.zig");
pub const topk = 2048;

pub const fp8_header =
    \\inline float m5_scale(float peak) {
    \\    return as_type<float>((as_type<uint>(peak / 448.0f) + 0x7fffffu) & 0x7f800000u);
    \\}
    \\inline uchar m5_encode(float x) {
    \\    uint b = as_type<uint>(x);
    \\    const uint sign = (b >> 24) & 128u;
    \\    b &= 0x7fffffffu;
    \\    if (b > 0x7f800000u) return uchar(sign | 127u);
    \\    if (b < (121u << 23)) return uchar(sign | uint(rint(abs(x)*512.0f)));
    \\    uint code = ((b + 0x7ffffu + ((b >> 20) & 1u)) >> 20) - 960u;
    \\    return uchar(sign | min(code,126u));
    \\}
    \\inline float m5_decode(uchar x) {
    \\    uint m = uint(x & 127);
    \\    if (m == 127u) return NAN;
    \\    float v = m < 8 ? float(m) / 512.0f : as_type<float>((m + 960u) << 20);
    \\    return (x & 128) ? -v : v;
    \\}
    \\inline float4 m5_decode(uchar4 x) {
    \\    // E4M3 fits binary16 with a bias difference of eight, including subnormals.
    \\    ushort4 m=ushort4(x)&ushort(127);
    \\    ushort4 bits=(m<<7)|((ushort4(x)&ushort(128))<<8);
    \\    return select(float4(as_type<half4>(bits))*256.f,float4(NAN),m==ushort(127));
    \\}
;
pub const norm_source =
    \\uint tid=thread_position_in_threadgroup.x, lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    \\uint n=x_shape[1];
    \\size_t base=size_t(threadgroup_position_in_grid.y)*n;
    \\if((n&3) || n>8192) {
    \\    if(sg) return;
    \\    float sum=0, sq=0;
    \\    for(uint i=lane;i<n;i+=32) sum+=float(x[base+i]);
    \\    float mean=simd_sum(sum)/float(n);
    \\    for(uint i=lane;i<n;i+=32) {
    \\        float v=float(x[base+i])-mean;
    \\        sq+=v*v;
    \\    }
    \\    float inv=precise::rsqrt(simd_sum(sq)/float(n)+as_type<float>(EPS));
    \\    for(uint i=lane;i<n;i+=32)
    \\        out[base+i]=bfloat16_t((float(x[base+i])-mean)*inv*float(w[i])+float(bias[i]));
    \\    return;
    \\}
    \\threadgroup float red[8];
    \\bfloat4 buf[8];
    \\float4 sum=0, sq=0;
    \\#pragma clang loop unroll(full)
    \\for(uint k=0;k<8;k++) {
    \\    uint i=tid+256*k;
    \\    if(i<n/4) {
    \\        buf[k]=reinterpret_cast<const device bfloat4*>(x+base)[i];
    \\        sum+=float4(buf[k]);
    \\    }
    \\}
    \\float partial=simd_sum((sum.x+sum.y)+(sum.z+sum.w));
    \\if(!lane) red[sg]=partial;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float mean=simd_sum(lane<8?red[lane]:0.f)/float(n);
    \\#pragma clang loop unroll(full)
    \\for(uint k=0;k<8;k++) if(tid+256*k<n/4) {
    \\    float4 v=float4(buf[k])-mean;
    \\    sq=fma(v,v,sq);
    \\}
    \\partial=simd_sum((sq.x+sq.y)+(sq.z+sq.w));
    \\// All groups must finish reading the mean before reusing red.
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(!lane) red[sg]=partial;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float inv=precise::rsqrt(simd_sum(lane<8?red[lane]:0.f)/float(n)+as_type<float>(EPS));
    \\#pragma clang loop unroll(full)
    \\for(uint k=0;k<8;k++) {
    \\    uint i=tid+256*k;
    \\    if(i<n/4) {
    \\        float4 scale=float4(reinterpret_cast<const device bfloat4*>(w)[i]);
    \\        float4 shift=float4(reinterpret_cast<const device bfloat4*>(bias)[i]);
    \\        reinterpret_cast<device bfloat4*>(out+base)[i]=bfloat4((float4(buf[k])-mean)*inv*scale+shift);
    \\    }
    \\}
;
pub const quant_source =
    \\uint lane = thread_position_in_threadgroup.x, h = threadgroup_position_in_grid.y;
    \\device uchar* dst = out + size_t(start[0]+h)*132;
    \\float a[4], peak = 1e-10f;
    \\for(uint i=0;i<4;i++) {
    \\    a[i]=float(x[size_t(h)*128+lane+i*32]);
    \\    peak=max(peak,abs(a[i]));
    \\}
    \\float scale=m5_scale(simd_max(peak));
    \\if(lane==0) reinterpret_cast<device float*>(dst+128)[0]=scale;
    \\for(uint i=0;i<4;i++) dst[lane+i*32]=m5_encode(a[i]/scale);
;
pub const score_source =
    \\uint lane=thread_index_in_simdgroup, j=8*threadgroup_position_in_grid.x;
    \\uint t0=4*threadgroup_position_in_grid.y, heads=uint(N_HEADS);
    \\uint rows=uint(q_shape[0])/heads, p0=uint(start[0]), n=max(p0+rows,2048u);
    \\uint stop=min(t0+4u,rows);
    \\// A 132-byte stride guarantees uchar4 alignment, but not uint4 alignment.
    \\float4 key[8];
    \\#pragma unroll
    \\for(uint i=0;i<8;i++) {
    \\    const device uchar* p=keys+size_t(min(j+i,p0+stop-1))*132;
    \\    key[i]=m5_decode(reinterpret_cast<const device uchar4*>(p)[lane]);
    \\}
    \\float ks=lane<8 && j+lane<p0+stop ? *reinterpret_cast<const device float*>(keys+size_t(j+lane)*132+128) : 0.f;
    \\for(uint t=t0;t<stop;t++) {
    \\    float4 lo=0, hi=0;
    \\    for(uint h=0;h<heads;h++) {
    \\        size_t id=size_t(t)*heads+h;
    \\        const device uchar* p=q+id*132;
    \\        float4 query=m5_decode(reinterpret_cast<const device uchar4*>(p)[lane]);
    \\        float weight=float(weights[id])*(*reinterpret_cast<const device float*>(p+128))*as_type<float>(WSCALE);
    \\        float4 a,b;
    \\        #pragma unroll
    \\        for(uint i=0;i<4;i++) {
    \\            a[i]=dot(query,key[i]);
    \\            b[i]=dot(query,key[i+4]);
    \\        }
    \\        lo+=weight*max(simd_sum(a),0.f);
    \\        hi+=weight*max(simd_sum(b),0.f);
    \\    }
    \\    if(lane<8 && j+lane<n)
    \\        scores[size_t(t)*n+j+lane]=j+lane<=p0+t ? (lane<4?lo:hi)[lane&3]*ks : -INFINITY;
    \\}
;
const stage_keys =
    \\uint tid=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup;
    \\uint s0=threadgroup_position_in_grid.x*32, t0=threadgroup_position_in_grid.y*16;
    \\uint heads=uint(N_HEADS), rows=uint(q_shape[0])/heads, p0=uint(start[0]);
    \\uint end_key=p0+rows, n=max(end_key,2048u);
    \\uint c=tid%32, j=s0+c;
    \\if(s0>=p0+min(t0+16u,rows)) {
    \\    for(uint t=t0+tid/32;t<min(t0+16u,rows);t+=4)
    \\        if(j<n) scores[size_t(t)*n+j]=-INFINITY;
    \\    return;
    \\}
    \\threadgroup half K_s[32][136], Q_s[16][136];
    \\threadgroup float ks_s[32], qw_s[16];
    \\for(uint i=tid/32;i<32;i+=4) {
    \\    const device uchar* p=keys+size_t(min(s0+i,end_key-1))*132;
    \\    uchar4 raw=reinterpret_cast<const device uchar4*>(p)[c];
    \\    ushort4 m=ushort4(raw)&ushort(127);
    \\    ushort4 bits=(m<<7)|((ushort4(raw)&ushort(128))<<8);
    \\    *reinterpret_cast<threadgroup half4*>(&K_s[i][4*c])=select(as_type<half4>(bits)*half(256.h),half4(NAN),m==ushort(127));
    \\    if(c==0) ks_s[i]=*reinterpret_cast<const device float*>(p+128);
    \\}
;
const stage_query =
    \\for(uint h=0;h<heads;h++) {
    \\    for(uint r=tid/32;r<16;r+=4) {
    \\        size_t id=size_t(min(t0+r,rows-1))*heads+h;
    \\        const device uchar* p=q+id*132;
    \\        uchar4 raw=reinterpret_cast<const device uchar4*>(p)[c];
    \\        ushort4 m=ushort4(raw)&ushort(127);
    \\        ushort4 bits=(m<<7)|((ushort4(raw)&ushort(128))<<8);
    \\        *reinterpret_cast<threadgroup half4*>(&Q_s[r][4*c])=select(as_type<half4>(bits)*half(256.h),half4(NAN),m==ushort(127));
    \\        if(c==0) qw_s[r]=float(weights[id])*(*reinterpret_cast<const device float*>(p+128))*as_type<float>(WSCALE);
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
;
pub const score_nax_source = stage_keys ++ "\n" ++
    \\constexpr auto desc=mpp::tensor_ops::matmul2d_descriptor(16,32,128,false,true,false,
    \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<desc,metal::execution_simdgroups<4>> op;
    \\auto a=metal::tensor(&Q_s[0][0],metal::extents<int,128,16>{},metal::array<int,2>{1,136});
    \\auto b=metal::tensor(&K_s[0][0],metal::extents<int,128,32>{},metal::array<int,2>{1,136});
    \\auto sums=op.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    \\#pragma unroll
    \\for(ushort i=0;i<sums.get_capacity();i++) sums[i]=0.f;
++ "\n" ++ stage_query ++ "\n" ++
    \\    auto acc=op.get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    \\    #pragma unroll
    \\    for(ushort i=0;i<acc.get_capacity();i++) acc[i]=0.f;
    \\    op.run(a,b,acc);
    \\    #pragma unroll
    \\    for(ushort i=0;i<acc.get_capacity();i++) {
    \\        if(!acc.is_valid_element(i)) continue;
    \\        auto rc=acc.get_multidimensional_index(i);
    \\        sums[i]+=qw_s[rc[1]]*max(acc[i],0.f);
    \\    }
    \\    if(h+1u<heads) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\#pragma unroll
    \\for(ushort i=0;i<sums.get_capacity();i++) {
    \\    if(!sums.is_valid_element(i)) continue;
    \\    auto rc=sums.get_multidimensional_index(i);
    \\    uint t=t0+rc[1], x=s0+rc[0];
    \\    if(t<rows && x<n) scores[size_t(t)*n+x]=x<=p0+t ? sums[i]*ks_s[rc[0]] : -INFINITY;
    \\}
;
pub const score_mma_source =
    \\uint tid=thread_index_in_threadgroup, sg=simdgroup_index_in_threadgroup;
    \\uint s0=threadgroup_position_in_grid.x*32, t0=threadgroup_position_in_grid.y*64;
    \\uint heads=uint(N_HEADS), rows=uint(q_shape[0])/heads, p0=uint(start[0]);
    \\uint end_key=p0+rows, n=max(end_key,2048u);
    \\uint c=tid%32, j=s0+c;
    \\if(s0>=p0+min(t0+64u,rows)) {
    \\    for(uint t=t0+tid/32;t<min(t0+64u,rows);t+=8)
    \\        if(j<n) scores[size_t(t)*n+j]=-INFINITY;
    \\    return;
    \\}
    \\// Keep TG SRAM at 13,248 B (<16 KiB -> 2 TGs/core on M1 Max 32 KiB cores) while reusing K_s across all 64 Q rows.
    \\threadgroup half K_s[32][136], Q_s[16][136];
    \\threadgroup float ks_s[32], qw_s[16];
    \\for(uint i=tid/32;i<32;i+=8) {
    \\    const device uchar* p=keys+size_t(min(s0+i,end_key-1))*132;
    \\    uchar4 raw=reinterpret_cast<const device uchar4*>(p)[c];
    \\    ushort4 m=ushort4(raw)&ushort(127);
    \\    ushort4 bits=(m<<7)|((ushort4(raw)&ushort(128))<<8);
    \\    *reinterpret_cast<threadgroup half4*>(&K_s[i][4*c])=select(as_type<half4>(bits)*half(256.h),half4(NAN),m==ushort(127));
    \\    if(c==0) ks_s[i]=*reinterpret_cast<const device float*>(p+128);
    \\}
    \\uint r0=(sg>>2)*8, c0=(sg&3)*8;
    \\// Each SIMD matrix lane owns two neighboring columns in each 8x8 fragment.
    \\uint row=r0+((c>>2)&4)+((c>>1)&3), col=c0+((c>>1)&4)+2*(c&1);
    \\for(uint mb=0;mb<64u;mb+=16u) {
    \\    if(t0+mb>=rows) break;
    \\    uint m_stop=min(t0+mb+16u,rows);
    \\    if(s0>=p0+m_stop) {
    \\        for(uint t=t0+mb+tid/32;t<m_stop;t+=8)
    \\            if(j<n) scores[size_t(t)*n+j]=-INFINITY;
    \\        continue;
    \\    }
    \\    float2 l=0.f;
    \\    for(uint h=0;h<heads;h++) {
    \\        for(uint r=tid/32;r<16;r+=8) {
    \\            size_t id=size_t(min(t0+mb+r,rows-1))*heads+h;
    \\            const device uchar* p=q+id*132;
    \\            uchar4 raw=reinterpret_cast<const device uchar4*>(p)[c];
    \\            ushort4 m=ushort4(raw)&ushort(127);
    \\            ushort4 bits=(m<<7)|((ushort4(raw)&ushort(128))<<8);
    \\            *reinterpret_cast<threadgroup half4*>(&Q_s[r][4*c])=select(as_type<half4>(bits)*half(256.h),half4(NAN),m==ushort(127));
    \\            if(c==0) qw_s[r]=float(weights[id])*(*reinterpret_cast<const device float*>(p+128))*as_type<float>(WSCALE);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        simdgroup_float8x8 a=make_filled_simdgroup_matrix<float,8,8>(0.f);
    \\        #pragma unroll 4
    \\        for(uint k=0;k<128;k+=8) {
    \\            simdgroup_half8x8 x,y;
    \\            simdgroup_load(x,&Q_s[r0][k],136);
    \\            simdgroup_load(y,&K_s[c0][k],136,ulong2(0),true);
    \\            simdgroup_multiply_accumulate(a,x,y,a);
    \\        }
    \\        float w=qw_s[row];
    \\        l[0]+=w*max(a.thread_elements()[0],0.f);
    \\        l[1]+=w*max(a.thread_elements()[1],0.f);
    \\        if(h+1u<heads || (mb+16u<64u && t0+mb+16u<rows)) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    uint t_a=t0+mb+row;
    \\    if(t_a<rows) {
    \\        uint x=col;
    \\        if(s0+x<n) scores[size_t(t_a)*n+s0+x]=s0+x<=p0+t_a ? l[0]*ks_s[x] : -INFINITY;
    \\        x+=1;
    \\        if(s0+x<n) scores[size_t(t_a)*n+s0+x]=s0+x<=p0+t_a ? l[1]*ks_s[x] : -INFINITY;
    \\    }
    \\}
;
pub const quant_batch_source =
    \\uint lane = thread_position_in_threadgroup.x, h = threadgroup_position_in_grid.y;
    \\uint slot_id = uint(meta[h*2u]), dst_row = uint(meta[h*2u+1u]);
    \\device uchar* out = slot_id==0u?slot0:slot_id==1u?slot1:slot_id==2u?slot2:slot_id==3u?slot3:slot_id==4u?slot4:slot_id==5u?slot5:slot_id==6u?slot6:slot7;
    \\device uchar* dst = out + size_t(dst_row)*132u;
    \\float a[4], peak = 1e-10f;
    \\for(uint i=0;i<4;i++) {
    \\    a[i]=float(x[size_t(h)*128+lane+i*32]);
    \\    peak=max(peak,abs(a[i]));
    \\}
    \\float scale=m5_scale(simd_max(peak));
    \\if(lane==0) reinterpret_cast<device float*>(dst+128)[0]=scale;
    \\for(uint i=0;i<4;i++) dst[lane+i*32]=m5_encode(a[i]/scale);
;
pub const score_batch_source =
    \\uint lane=thread_index_in_simdgroup, j=8*threadgroup_position_in_grid.x;
    \\uint t=threadgroup_position_in_grid.y, heads=uint(N_HEADS);
    \\uint n=uint(meta[0]);
    \\int4 m=reinterpret_cast<const device int4*>(meta)[1u+t];
    \\uint slot_id=uint(m.x), visible=uint(m.y), q_row=uint(m.z);
    \\if(j>=visible) {
    \\    if(lane<8 && j+lane<n) scores[size_t(t)*n+j+lane]=-INFINITY;
    \\    return;
    \\}
    \\const device uchar* keys=slot_id==0u?keys0:slot_id==1u?keys1:slot_id==2u?keys2:slot_id==3u?keys3:slot_id==4u?keys4:slot_id==5u?keys5:slot_id==6u?keys6:keys7;
    \\// A 132-byte stride guarantees uchar4 alignment, but not uint4 alignment.
    \\float4 key[8];
    \\#pragma unroll
    \\for(uint i=0;i<8;i++) {
    \\    const device uchar* p=keys+size_t(min(j+i,visible-1u))*132;
    \\    key[i]=m5_decode(reinterpret_cast<const device uchar4*>(p)[lane]);
    \\}
    \\float ks=lane<8 && j+lane<visible ? *reinterpret_cast<const device float*>(keys+size_t(j+lane)*132+128) : 0.f;
    \\float4 lo=0, hi=0;
    \\for(uint h=0;h<heads;h++) {
    \\    size_t id=size_t(q_row)*heads+h;
    \\    const device uchar* p=q+id*132;
    \\    float4 query=m5_decode(reinterpret_cast<const device uchar4*>(p)[lane]);
    \\    float weight=float(weights[id])*(*reinterpret_cast<const device float*>(p+128))*as_type<float>(WSCALE);
    \\    float4 a,b;
    \\    #pragma unroll
    \\    for(uint i=0;i<4;i++) {
    \\        a[i]=dot(query,key[i]);
    \\        b[i]=dot(query,key[i+4]);
    \\    }
    \\    lo+=weight*max(simd_sum(a),0.f);
    \\    hi+=weight*max(simd_sum(b),0.f);
    \\}
    \\if(lane<8 && j+lane<n)
    \\    scores[size_t(t)*n+j+lane]=j+lane<visible ? (lane<4?lo:hi)[lane&3]*ks : -INFINITY;
;
pub const batch_wave = 8;
pub const specs: []const mlp.custom.KernelSpec = &.{
    .{ .name = "sushi_m5_layer_norm", .source = norm_source, .inputs = &.{ input("x", .bfloat16), input("w", .bfloat16), input("bias", .bfloat16) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{.{ .name = "EPS", .kind = .fc_int, .default_int = @bitCast(@as(f32, 1e-6)) }} },
    .{ .name = "sushi_m5_quant", .source = quant_source, .header = fp8_header, .inputs = &.{ input("x", .bfloat16), input("start", .int32) }, .outputs = &.{output("out", .uint8)} },
    .{ .name = "sushi_m5_score", .source = score_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
    .{ .name = "sushi_m5_score_mma", .source = score_mma_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
    .{ .name = "sushi_m5_score_nax", .source = score_nax_source, .nax = true, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
    .{ .name = "sushi_m5_quant_batch", .source = quant_batch_source, .header = fp8_header, .inputs = &.{ input("x", .bfloat16), input("meta", .int32) }, .outputs = &.{ output("slot0", .uint8), output("slot1", .uint8), output("slot2", .uint8), output("slot3", .uint8), output("slot4", .uint8), output("slot5", .uint8), output("slot6", .uint8), output("slot7", .uint8) } },
    .{ .name = "sushi_m5_score_batch", .source = score_batch_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys0", .uint8), input("keys1", .uint8), input("keys2", .uint8), input("keys3", .uint8), input("keys4", .uint8), input("keys5", .uint8), input("keys6", .uint8), input("keys7", .uint8), input("weights", .bfloat16), input("meta", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
};

pub const Norm = struct { w: A, bias: A };
pub const Weights = struct { q_input_norm: Norm, wq_b: @import("mistral5_weights.zig").DenseLin, wk: A, k_norm: Norm, weights_proj: A };

fn norm(x: A, p: Norm, eps: f32) !A {
    const dims = api.getShape(x);
    try mlp.check(p.w, .bfloat16, dims[1..]);
    try mlp.check(p.bias, .bfloat16, dims[1..]);
    var cfg: api.KernelConfig = .{ .grid = .{ 256, dims[0], 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(dims, .bfloat16);
    try cfg.addTemplate("EPS", .{ .int = @bitCast(eps) });
    return api.launch1(try mlp.kernel(specs[0]), &.{ x, p.w, p.bias }, &cfg);
}

pub fn capacity(cache: A, width: c_int, p0: c_int, t: c_int) !void {
    const dims = api.getShape(cache);
    if (api.dtype(cache) != .uint8 or dims.len != 2 or dims[1] != width or p0 < 0 or t <= 0 or dims[0] - t < p0) return error.TensorShape;
}

/// A null result requests dense causal attention. The key cache still advances.
/// Derives model dim (3072 Nano / 5632 Flash) and index head count (4 Nano / 8 Flash) from inputs.
pub fn forward(s: api.Stream, x: A, w: Weights, cache: A, p0: c_int) !?A {
    return forwardWithEps(s, x, w, cache, p0, 1e-6);
}

pub fn forwardWithEps(s: api.Stream, x: A, w: Weights, cache: A, p0: c_int, eps: f32) !?A {
    const dims = api.getShape(x);
    if (dims.len != 2) return error.TensorShape;
    try capacity(cache, 132, p0, dims[0]);
    var proj = try projectBatch(s, x, w, eps, p0 + dims[0] > topk);
    defer proj.deinit();
    return selectFromBatch(s, &proj, 0, dims[0], cache, p0);
}

pub const BatchProj = struct {
    kn: A,
    scores: ?struct { fq: A, weights: A } = null,

    pub fn deinit(self: *BatchProj) void {
        api.free(self.kn);
        if (self.scores) |q| {
            api.free(q.fq);
            api.free(q.weights);
        }
    }
};

/// Caller owns the normalized keys for all joined slots.
pub fn projectKeys(s: api.Stream, x: A, w: Weights, eps: f32) !A {
    _ = s;
    const x_dims = api.getShape(x);
    if (x_dims.len != 2 or x_dims[0] <= 0 or x_dims[1] <= 0 or api.dtype(x) != .bfloat16 or !(eps > 0)) return error.TensorShape;
    const t = x_dims[0];
    const k = try mlp.linear(x, w.wk);
    defer api.free(k);
    try mlp.check(k, .bfloat16, &.{ t, 128 });
    return norm(k, w.k_norm, eps);
}

pub fn writeIndexKeys(s: api.Stream, x: A, w: Weights, cache: A, p0: c_int, eps: f32) !void {
    const dims = api.getShape(x);
    if (dims.len != 2) return error.TensorShape;
    try capacity(cache, 132, p0, dims[0]);
    const kn = try projectKeys(s, x, w, eps);
    defer api.free(kn);
    try writeKeysSlice(kn, 0, dims[0], cache, p0);
}

/// Request scores if any slot ends beyond topk.
pub fn projectBatch(s: api.Stream, x: A, w: Weights, eps: f32, need_scores: bool) !BatchProj {
    const kn = try projectKeys(s, x, w, eps);
    const x_dims = api.getShape(x);
    const t = x_dims[0];
    errdefer api.free(kn);
    if (!need_scores) return .{ .kn = kn };
    const dim = x_dims[1];
    const wp_dims = api.getShape(w.weights_proj);
    if (wp_dims.len != 2 or wp_dims[0] <= 0 or wp_dims[0] > 64 or wp_dims[1] != dim or api.dtype(w.weights_proj) != .bfloat16) return error.TensorShape;
    const n_heads = wp_dims[0];
    const xn = try norm(x, w.q_input_norm, eps);
    defer api.free(xn);
    var ops: @import("../mlx_ops.zig").Ops = .{ .s = s };
    defer ops.deinit();
    const q = try @import("mistral5_forward.zig").linear(&ops, xn, w.wq_b);
    try mlp.check(q, .bfloat16, &.{ t, n_heads * 128 });
    const zero = try api.newData(&@as(i32, 0), &.{1}, .int32);
    defer api.free(zero);
    if (t > @divTrunc(@as(c_int, std.math.maxInt(c_int)), n_heads)) return error.TensorShape;
    var cfg: api.KernelConfig = .{ .grid = .{ 32, t * n_heads, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ t * n_heads, 132 }, .uint8);
    const fq = try api.launch1(try mlp.kernel(specs[1]), &.{ q, zero }, &cfg);
    errdefer api.free(fq);
    const weights = try mlp.linear(x, w.weights_proj);
    errdefer api.free(weights);
    try mlp.check(weights, .bfloat16, &.{ t, n_heads });
    return .{ .kn = kn, .scores = .{ .fq = fq, .weights = weights } };
}

pub fn writeKeysSlice(keys: A, row_off: c_int, rows: c_int, cache: A, p0: c_int) !void {
    try capacity(cache, 132, p0, rows);
    const start = try api.newData(&p0, &.{1}, .int32);
    defer api.free(start);
    try quantizeSlice(keys, row_off, rows, cache, start);
}

fn quantizeSlice(keys: A, row_off: c_int, t: c_int, cache: A, start: A) !void {
    const dims = api.getShape(keys);
    if (dims.len != 2 or dims[1] != 128 or api.dtype(keys) != .bfloat16 or row_off < 0 or row_off > dims[0] - t) return error.TensorShape;
    const view = @import("mistral5_model.zig").rows;
    const kn = try view(keys, @intCast(row_off), @intCast(row_off + t));
    defer api.free(kn);
    var cfg: api.KernelConfig = .{ .grid = .{ 32, t, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(api.getShape(cache), .uint8);
    const quant = try mlp.kernel(specs[1]);
    try api.launchInPlace(quant, &.{ kn, start }, &cfg, &.{cache});
}

pub fn quantizeBatch(keys: A, row_off: c_int, rows: c_int, caches: []const A, meta_arr: A) !void {
    if (caches.len < 2 or caches.len > batch_wave or rows <= 0) return error.TensorShape;
    const dims = api.getShape(keys);
    if (dims.len != 2 or dims[1] != 128 or api.dtype(keys) != .bfloat16 or row_off < 0 or row_off > dims[0] - rows) return error.TensorShape;
    const view = @import("mistral5_model.zig").rows;
    const kn = try view(keys, @intCast(row_off), @intCast(row_off + rows));
    defer api.free(kn);
    var dsts: [batch_wave]A = undefined;
    var cfg: api.KernelConfig = .{ .grid = .{ 32, rows, 1 }, .group = .{ 32, 1, 1 } };
    for (0..batch_wave) |i| {
        const c = caches[@min(i, caches.len - 1)];
        dsts[i] = c;
        try cfg.addOutput(api.getShape(c), .uint8);
    }
    try api.launchInPlace(try mlp.kernel(specs[5]), &.{ kn, meta_arr }, &cfg, &dsts);
}

fn selectScoresForSlot(s: api.Stream, proj: *const BatchProj, row_off: c_int, t: c_int, cache: A, p0: c_int) !A {
    const view = @import("mistral5_model.zig").rows;
    const start = try api.newData(&p0, &.{1}, .int32);
    defer api.free(start);
    const n = p0 + t;
    const scores = proj.scores.?;
    const n_heads = api.getShape(scores.weights)[1];
    const fq = try view(scores.fq, @intCast(row_off * n_heads), @intCast((row_off + t) * n_heads));
    defer api.free(fq);
    const weights = try view(scores.weights, @intCast(row_off), @intCast(row_off + t));
    defer api.free(weights);
    if (n > std.math.maxInt(c_int) / 32) return error.TensorShape;
    const tile = scoreQTile(n);
    if (t <= tile) return try selectTile(s, fq, cache, weights, start, p0, t, n_heads);

    const allocator = std.heap.c_allocator;
    const parts = try allocator.alloc(A, @intCast(@divTrunc(t - 1, tile) + 1));
    defer allocator.free(parts);
    var count: usize = 0;
    defer for (parts[0..count]) |part| api.free(part);
    var row: c_int = 0;
    while (row < t) {
        const chunk = @min(tile, t - row);
        const pos = p0 + row;
        const offset = try api.newData(&pos, &.{1}, .int32);
        defer api.free(offset);
        const queries = try api.slice(fq, &.{ row * n_heads, 0 }, &.{ (row + chunk) * n_heads, 132 }, &.{ 1, 1 });
        defer api.free(queries);
        const w_chunk = try api.slice(weights, &.{ row, 0 }, &.{ row + chunk, n_heads }, &.{ 1, 1 });
        defer api.free(w_chunk);
        parts[count] = try selectTile(s, queries, cache, w_chunk, offset, pos, chunk, n_heads);
        count += 1;
        row += chunk;
    }
    return try api.concat(parts, 0);
}

/// Quantize all wave index keys in one dispatch and batch short sparse score+topk passes.
pub fn selectWave(
    s: api.Stream,
    proj: *const BatchProj,
    row_off: c_int,
    caches: []const A,
    positions: []const c_int,
    row_counts: []const c_int,
    kv_meta: A,
    picks_out: []?A,
) !void {
    if (caches.len < 2 or caches.len > batch_wave or positions.len != caches.len or row_counts.len != caches.len or picks_out.len != caches.len) return error.TensorShape;
    var req_offs: [batch_wave]c_int = undefined;
    var total_rows: c_int = 0;
    for (0..caches.len) |i| {
        try capacity(caches[i], 132, positions[i], row_counts[i]);
        if (positions[i] + row_counts[i] > topk and proj.scores == null) return error.MissingIndices;
        req_offs[i] = total_rows;
        total_rows += row_counts[i];
        picks_out[i] = null;
    }
    errdefer for (picks_out) |*p| {
        if (p.*) |a| api.free(a);
        p.* = null;
    };
    try mlp.check(kv_meta, .int32, &.{total_rows * 2});
    try quantizeBatch(proj.kn, row_off, total_rows, caches, kv_meta);

    var n_cand: usize = 0;
    var cand_rows: c_int = 0;
    var max_n: c_int = 0;
    var sum_area: usize = 0;
    var is_cand: [batch_wave]bool = @splat(false);
    for (0..caches.len) |i| {
        const p0 = positions[i];
        const t = row_counts[i];
        if (p0 + t > topk and t < 8 and p0 >= topk - 1) {
            const w = scoreWidth(p0, t);
            if (w <= std.math.maxInt(c_int) / 32) {
                is_cand[i] = true;
                n_cand += 1;
                cand_rows += t;
                max_n = @max(max_n, w);
                sum_area += @as(usize, @intCast(t)) * @as(usize, @intCast(w));
            }
        }
    }
    const batch_area: usize = @as(usize, @intCast(cand_rows)) * @as(usize, @intCast(max_n));
    // Bound padded scratch and compute on mixed-context waves (e.g. 128k + 4k) to <= 2x serial sum.
    const use_batch_score = n_cand >= 2 and batch_area <= max_score_floats and batch_area <= sum_area * 2;
    if (use_batch_score) {
        const sc = proj.scores.?;
        const n_heads = api.getShape(sc.weights)[1];
        const allocator = std.heap.c_allocator;
        const meta_len = 4 + @as(usize, @intCast(cand_rows)) * 4;
        const meta_buf = try allocator.alloc(i32, meta_len);
        defer allocator.free(meta_buf);
        meta_buf[0] = max_n;
        meta_buf[1] = 0;
        meta_buf[2] = 0;
        meta_buf[3] = 0;
        var b_row: usize = 0;
        var cand_off: [batch_wave]usize = undefined;
        for (0..caches.len) |i| {
            if (!is_cand[i]) continue;
            cand_off[i] = b_row;
            const p0 = positions[i];
            const t = row_counts[i];
            for (0..@intCast(t)) |r| {
                const base = 4 + b_row * 4;
                meta_buf[base + 0] = @intCast(i);
                meta_buf[base + 1] = p0 + @as(c_int, @intCast(r)) + 1;
                meta_buf[base + 2] = row_off + req_offs[i] + @as(c_int, @intCast(r));
                meta_buf[base + 3] = 0;
                b_row += 1;
            }
        }
        const meta_arr = try api.newData(meta_buf.ptr, &.{@intCast(meta_len)}, .int32);
        defer api.free(meta_arr);
        var inputs: [11]A = undefined;
        inputs[0] = sc.fq;
        for (0..batch_wave) |i| inputs[1 + i] = caches[@min(i, caches.len - 1)];
        inputs[9] = sc.weights;
        inputs[10] = meta_arr;
        const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(@as(u32, @intCast(n_heads)) * 128)));
        var cfg: api.KernelConfig = .{
            .grid = .{ @divTrunc(max_n + 7, 8) * 32, cand_rows, 1 },
            .group = .{ 32, 1, 1 },
        };
        try cfg.addOutput(&.{ cand_rows, max_n }, .float32);
        try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
        try cfg.addTemplate("WSCALE", .{ .int = @bitCast(wscale) });
        const scores_all = try api.launch1(try mlp.kernel(specs[6]), &inputs, &cfg);
        defer api.free(scores_all);
        const picks_all = try sparse.topkIndices(s, scores_all, topk);
        defer api.free(picks_all);
        const view = @import("mistral5_model.zig").rows;
        for (0..caches.len) |i| {
            if (!is_cand[i]) continue;
            picks_out[i] = try view(picks_all, cand_off[i], cand_off[i] + @as(usize, @intCast(row_counts[i])));
        }
    }
    for (0..caches.len) |i| {
        if (use_batch_score and is_cand[i]) continue;
        if (positions[i] + row_counts[i] <= topk) continue;
        picks_out[i] = try selectScoresForSlot(s, proj, row_off + req_offs[i], row_counts[i], caches[i], positions[i]);
    }
}

pub fn selectFromBatch(s: api.Stream, proj: *const BatchProj, row_off: c_int, rows: c_int, cache: A, p0: c_int) !?A {
    const t = rows;
    try capacity(cache, 132, p0, t);
    const n = p0 + t;
    if (n > topk and proj.scores == null) return error.MissingIndices;
    const start = try api.newData(&p0, &.{1}, .int32);
    defer api.free(start);
    try quantizeSlice(proj.kn, row_off, t, cache, start);
    if (n <= topk) return null;
    return try selectScoresForSlot(s, proj, row_off, t, cache, p0);
}

const q_tile: c_int = 512;
const max_score_floats: usize = 8 * 1024 * 1024; // 32 MiB of f32 scores per tile

/// Dynamic Q-row tile keeping transient `[tile, n] f32` scores <= 32 MiB and aligned to the MMA Q-tile.
pub fn scoreQTile(n: c_int) c_int {
    const width: usize = @intCast(@max(n, 1));
    const raw: c_int = @intCast(@min(@as(usize, @intCast(q_tile)), max_score_floats / width));
    if (raw >= 64) return raw & ~@as(c_int, 63);
    if (raw >= 32) return 32;
    if (raw >= 16) return 16;
    return @max(1, raw);
}

fn scoreWidth(p0: c_int, t: c_int) c_int {
    // The short-row top-k path only writes n picks. Include masked columns for every -1.
    return @max(topk, p0 + t);
}

fn scoreGrid(t: c_int, n: c_int) [3]c_int {
    return scoreGridFor(t, n, true);
}

fn scoreGridFor(t: c_int, n: c_int, is_nax: bool) [3]c_int {
    if (t < 8) return .{ @divTrunc(n + 7, 8) * 32, @divTrunc(t + 3, 4), 1 };
    return if (is_nax)
        .{ @divTrunc(n + 31, 32) * 128, @divTrunc(t + 15, 16), 1 }
    else
        .{ @divTrunc(n + 31, 32) * 256, @divTrunc(t + 63, 64), 1 };
}

fn selectTile(s: api.Stream, fq: A, cache: A, weights: A, start: A, p0: c_int, t: c_int, n_heads: c_int) !A {
    const n = scoreWidth(p0, t);
    const mma = t >= 8;
    const is_nax = mma and @import("sushi_device").current().has(.matrix_g17);
    const group_x: c_int = if (!mma) 32 else if (is_nax) 128 else 256;
    var cfg: api.KernelConfig = .{ .grid = scoreGridFor(t, n, is_nax), .group = .{ group_x, 1, 1 } };
    const kernel = if (!mma)
        try mlp.kernel(specs[2])
    else if (is_nax)
        try mlp.kernel(specs[4])
    else
        try mlp.kernel(specs[3]);
    const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(@as(u32, @intCast(n_heads)) * 128)));
    try cfg.addOutput(&.{ t, n }, .float32);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
    try cfg.addTemplate("WSCALE", .{ .int = @bitCast(wscale) });
    const scores = try api.launch1(kernel, &.{ fq, cache, weights, start }, &cfg);
    defer api.free(scores);
    if (p0 < topk - 1) {
        const lens = try api.arange(@floatFromInt(p0 + 1), @floatFromInt(p0 + t + 1), 1, .int32);
        defer api.free(lens);
        return try sparse.topkIndicesBelow(s, scores, @intCast(t), topk, lens);
    }
    return try sparse.topkIndices(s, scores, topk);
}

pub const Block = extern struct { data: [128]u8, scale: f32 };
pub fn encode(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const b = bits & 0x7fffffff;
    const sign: u8 = @intCast((bits >> 24) & 128);
    if (b > 0x7f800000) return sign | 127;
    if (b < 121 << 23) {
        const rounded: u32 = @bitCast(@abs(x) + @as(f32, 16384));
        return sign | @as(u8, @truncate(rounded));
    }
    return sign | @as(u8, @intCast(@min(126, ((b + 0x7ffff + ((b >> 20) & 1)) >> 20) - 960)));
}
pub fn decode(x: u8) f32 {
    const m: u32 = x & 127;
    if (m == 127) return std.math.nan(f32);
    const a: f32 = if (m < 8) @as(f32, @floatFromInt(m)) / 512 else @bitCast((m + 960) << 20);
    return if (x & 128 != 0) -a else a;
}
pub fn quantRef(x: *const [128]f32, floor: f32) Block {
    var peak = floor;
    for (x) |v| peak = @max(peak, @abs(mlp.bf(v)));
    const bits: u32 = @bitCast(peak / 448);
    const scale: f32 = @bitCast((bits + 0x7fffff) & 0x7f800000);
    var r: Block = .{ .data = undefined, .scale = scale };
    for (x, &r.data) |v, *b| b.* = if (scale == 0) 0 else encode(mlp.bf(v) / scale);
    return r;
}
pub fn normRef(x: []const f32, w: []const f32, b: []const f32, out: []f32) void {
    const n: f32 = @floatFromInt(x.len);
    var mean: f32 = 0;
    for (x) |v| mean += mlp.bf(v);
    mean /= n;
    var sq: f32 = 0;
    for (x) |v| {
        const d = mlp.bf(v) - mean;
        sq += d * d;
    }
    const inv = 1 / @sqrt(sq / n + 1e-6);
    for (x, w, b, out) |v, g, z, *o| o.* = mlp.bf((mlp.bf(v) - mean) * inv * mlp.bf(g) + mlp.bf(z));
}
pub fn scoreRef(q: []const Block, k: *const Block, w: []const f32) f32 {
    std.debug.assert(q.len == w.len and q.len > 0);
    const wscale = 1 / @sqrt(@as(f32, @floatFromInt(128 * q.len)));
    var sum: f32 = 0;
    for (q, w) |*h, a| {
        var dot: f32 = 0;
        for (h.data, k.data) |u, v| dot += decode(u) * decode(v);
        sum += mlp.bf(a) * h.scale * wscale * @max(dot, 0);
    }
    return sum * k.scale;
}
pub fn selectRef(scores: []const f32, visible: usize, out: *[topk]i32) usize {
    const count = @min(visible, topk);
    for (0..count) |i| out[i] = @intCast(i);
    for (count..visible) |i| {
        var worst: usize = 0;
        for (1..count) |j| if (scores[@intCast(out[j])] <= scores[@intCast(out[worst])]) {
            worst = j;
        };
        if (scores[i] > scores[@intCast(out[worst])]) {
            std.mem.copyForwards(i32, out[worst .. count - 1], out[worst + 1 ..]);
            out[count - 1] = @intCast(i);
        }
    }
    return count;
}

test "mistral5 index signed head weights and causal topk (Nano 4h & Flash 8h)" {
    var x: [128]f32 = @splat(0);
    x[0] = 1;
    var q4: [4]Block = @splat(quantRef(&x, 1e-10));
    x[0] = -1;
    q4[1] = quantRef(&x, 1e-10);
    try std.testing.expectApproxEqAbs(@as(f32, -0.044194174), scoreRef(&q4, &q4[0], &.{ 1, 10, -2, 0 }), 1e-7);
    var q8: [8]Block = @splat(q4[0]);
    q8[1] = q4[1];
    try std.testing.expectApproxEqAbs(@as(f32, -0.03125), scoreRef(&q8, &q8[0], &.{ 1, 10, -2, 0, 0, 0, 0, 0 }), 1e-7);
    var scores: [2049]f32 = @splat(-1);
    scores[2048] = 1;
    var ids: [2048]i32 = undefined;
    try std.testing.expectEqual(2048, selectRef(&scores, 2048, &ids));
    try std.testing.expectEqual(2047, ids[2047]);
    _ = selectRef(&scores, 2049, &ids);
    try std.testing.expectEqual(2046, ids[2046]);
    try std.testing.expectEqual(2048, ids[2047]);
    var y: [2]f32 = undefined;
    normRef(&.{ 1, 3 }, &.{ 2, 3 }, &.{ 1, 2 }, &y);
    try std.testing.expectEqualSlices(f32, &.{ -1, 5 }, &y);
}

test "mistral5 E4M3fn round-to-even, finite saturation and NaN" {
    try std.testing.expectEqual(0x38, encode(1.0625));
    try std.testing.expectEqual(0x3a, encode(1.1875));
    try std.testing.expectEqual(2, encode(0x1.8p-9));
    try std.testing.expectEqual(0xfe, encode(-512));
    try std.testing.expect(std.math.isNan(decode(0x7f)));
    try std.testing.expectEqual(0x7f, encode(std.math.nan(f32)));
    const zeros: [128]f32 = @splat(0);
    try std.testing.expectEqual(@as(f32, 0x1p-42), quantRef(&zeros, 1e-10).scale);
}

test "mistral5 index finite E4M3 staging preserves every bit through half" {
    for (0..256) |i| {
        if (i & 127 == 127) continue;
        const x = decode(@intCast(i));
        const bits: u16 = @intCast(((i & 127) << 7) | ((i & 128) << 8));
        const raw: f16 = @bitCast(bits);
        try std.testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(@as(f32, raw) * 256)));
        const staged: f16 = @floatCast(x);
        try std.testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(@as(f32, staged))));
    }
}

test "mistral5 index causal tile widths and partial MMA groups" {
    try std.testing.expectEqual(topk, scoreWidth(0, 512));
    try std.testing.expectEqual(32768, scoreWidth(32256, 512));
    try std.testing.expectEqual(512, q_tile);
    try std.testing.expectEqual(512, scoreQTile(16384));
    try std.testing.expectEqual(256, scoreQTile(32768));
    try std.testing.expectEqual(128, scoreQTile(65536));
    try std.testing.expectEqual(64, scoreQTile(92000));
    try std.testing.expectEqual(32, scoreQTile(200000));
    try std.testing.expectEqualDeep([3]c_int{ 65 * 128, 2, 1 }, scoreGrid(17, 2049));
    try std.testing.expectEqualDeep([3]c_int{ 64 * 128, 1, 1 }, scoreGrid(8, 2048));
    try std.testing.expectEqualDeep([3]c_int{ 65 * 256, 1, 1 }, scoreGridFor(64, 2049, false));
    try std.testing.expectEqualDeep([3]c_int{ 64 * 256, 2, 1 }, scoreGridFor(65, 2048, false));
    try std.testing.expectEqualDeep([3]c_int{ 256 * 32, 1, 1 }, scoreGrid(4, 2048));
    try std.testing.expectEqualDeep([3]c_int{ 257 * 32, 2, 1 }, scoreGrid(7, 2049));
}

test "mistral5_index joined projections match serial dense, crossing and decode slots" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var o: @import("../mlx_ops.zig").Ops = .{ .s = s };
    defer o.deinit();
    const rows = @import("mistral5_model.zig").rows;
    var data: [512 * 128]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(17);
    for (&data) |*v| v.* = rng.random().float(f32) - 0.5;
    const raw = try o.own(try api.newData(&data, &.{ 512, 128 }, .float32));
    const matrix = try o.own(try api.astype(raw, .bfloat16));
    const x = try o.own(try rows(matrix, 130, 136));
    const scale = try o.own(try api.reshape(try o.own(try rows(matrix, 129, 130)), &.{128}));
    const n: Norm = .{ .w = scale, .bias = try o.own(try api.zeros(&.{128}, .bfloat16)) };
    const w: Weights = .{
        .wk = try o.own(try rows(matrix, 0, 128)),
        .wq_b = .{ .weight = matrix },
        .weights_proj = try o.own(try rows(matrix, 140, 144)),
        .q_input_norm = n,
        .k_norm = n,
    };
    var dense = try projectBatch(s, x, w, 1e-5, false);
    defer dense.deinit();
    try std.testing.expect(dense.scores == null);
    var batch = try projectBatch(s, x, w, 1e-5, true);
    defer batch.deinit();
    var prefix: [topk + 4]Block = undefined;
    for (&prefix, 0..) |*block, i| block.* = quantRef(data[i..][0..128], 1e-6);
    var off: c_int = 0;
    for ([_]c_int{ 2, 3, 1 }, [_]c_int{ topk - 2, topk - 2, topk + 3 }) |t, pos| {
        const a = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        defer api.free(a);
        const b = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        defer api.free(b);
        const slot = try rows(x, @intCast(off), @intCast(off + t));
        defer api.free(slot);
        const expected = try forwardWithEps(s, slot, w, a, pos, 1e-5);
        defer if (expected) |ids| api.free(ids);
        const actual = try selectFromBatch(s, &batch, off, t, b, pos);
        defer if (actual) |ids| api.free(ids);
        const prime = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        defer api.free(prime);
        var keys_only = w;
        keys_only.weights_proj = scale;
        try writeIndexKeys(s, slot, keys_only, prime, pos, 1e-5);
        try std.testing.expectEqualSlices(u8, try api.data(u8, a), try api.data(u8, prime));
        try std.testing.expectEqualSlices(u8, try api.data(u8, a), try api.data(u8, b));
        if (pos + t <= topk) {
            try std.testing.expect(expected == null and actual == null);
        } else {
            try std.testing.expectEqualSlices(i32, try api.data(i32, expected.?), try api.data(i32, actual.?));
        }
        off += t;
    }

    // Direct selectWave parity across partial wave (4 < 8): dense + crossing + two heterogeneous sparse slots.
    const w_rc = [_]c_int{ 1, 2, 1, 2 };
    const w_pos = [_]c_int{ topk - 3, topk - 2, topk + 1, topk + 2 };
    var c_ser: [4]A = undefined;
    var c_wav: [4]A = undefined;
    var n_c: usize = 0;
    defer for (0..n_c) |ci| {
        api.free(c_ser[ci]);
        api.free(c_wav[ci]);
    };
    for (0..4) |ci| {
        c_ser[ci] = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        c_wav[ci] = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        n_c += 1;
    }
    var kv_meta_buf: [6 * 2]i32 = undefined;
    var w_off: usize = 0;
    for (0..4) |ci| {
        for (0..@intCast(w_rc[ci])) |r| {
            kv_meta_buf[w_off * 2 + 0] = @intCast(ci);
            kv_meta_buf[w_off * 2 + 1] = w_pos[ci] + @as(c_int, @intCast(r));
            w_off += 1;
        }
    }
    const kv_meta = try api.newData(&kv_meta_buf, &.{@intCast(kv_meta_buf.len)}, .int32);
    defer api.free(kv_meta);
    var wave_picks: [4]?A = .{ null, null, null, null };
    defer for (wave_picks) |p| if (p) |a| api.free(a);
    try selectWave(s, &batch, 0, &c_wav, &w_pos, &w_rc, kv_meta, &wave_picks);

    var s_off: c_int = 0;
    for (0..4) |ci| {
        const ser_pick = try selectFromBatch(s, &batch, s_off, w_rc[ci], c_ser[ci], w_pos[ci]);
        defer if (ser_pick) |a| api.free(a);
        try std.testing.expectEqualSlices(u8, try api.data(u8, c_ser[ci]), try api.data(u8, c_wav[ci]));
        if (w_pos[ci] + w_rc[ci] <= topk) {
            try std.testing.expect(ser_pick == null and wave_picks[ci] == null);
        } else {
            try std.testing.expectEqualSlices(i32, try api.data(i32, ser_pick.?), try api.data(i32, wave_picks[ci].?));
        }
        s_off += w_rc[ci];
    }
}

test "mistral5_index score_nax matches scoreRef across heads and partial key tiles" {
    try api.requireGpu();
    if (!@import("sushi_device").current().has(.matrix_g17)) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var rng = std.Random.DefaultPrng.init(42);
    const rand = rng.random();
    const max_keys: usize = 2049;
    const max_rows: usize = 17;
    const max_heads: usize = 8;
    var key_blocks: [max_keys]Block = undefined;
    var tmp: [128]f32 = undefined;
    for (&key_blocks) |*b| {
        for (&tmp) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        b.* = quantRef(&tmp, 1e-6);
    }
    var q_blocks: [max_rows * max_heads]Block = undefined;
    for (&q_blocks) |*b| {
        for (&tmp) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        b.* = quantRef(&tmp, 1e-6);
    }
    var w_bits: [max_rows * max_heads]u16 = undefined;
    for (&w_bits) |*w| {
        const val: f32 = (rand.float(f32) - 0.3) * 4.0;
        w.* = @truncate(@as(u32, @bitCast(mlp.bf(val))) >> 16);
    }
    const keys = try api.newData(&key_blocks, &.{ max_keys, 132 }, .uint8);
    defer api.free(keys);
    const nax_kernel = try mlp.kernel(specs[4]);
    inline for (.{ 4, 8 }) |n_heads| {
        inline for (.{ 8, 17 }) |t| {
            const p0: c_int = max_keys - t;
            const n = scoreWidth(p0, t);
            const q_count = t * n_heads;
            const q = try api.newData(q_blocks[0..q_count], &.{ q_count, 132 }, .uint8);
            defer api.free(q);
            const weights = try api.newData(w_bits[0..q_count], &.{ t, n_heads }, .bfloat16);
            defer api.free(weights);
            const start = try api.newData(&p0, &.{1}, .int32);
            defer api.free(start);
            const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n_heads * 128)));
            var cfg: api.KernelConfig = .{ .grid = scoreGridFor(t, n, true), .group = .{ 128, 1, 1 } };
            try cfg.addOutput(&.{ t, n }, .float32);
            try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
            try cfg.addTemplate("WSCALE", .{ .int = @bitCast(wscale) });
            const out = try api.launch1(nax_kernel, &.{ q, keys, weights, start }, &cfg);
            defer api.free(out);
            const got = try api.data(f32, out);
            var w_f32: [n_heads]f32 = undefined;
            for (0..t) |row| {
                for (0..n_heads) |h| w_f32[h] = @bitCast(@as(u32, w_bits[row * n_heads + h]) << 16);
                const causal_end: usize = @intCast(p0 + @as(c_int, @intCast(row)));
                for (0..@intCast(n)) |col| {
                    const actual = got[row * @as(usize, @intCast(n)) + col];
                    if (col > causal_end) {
                        try std.testing.expect(actual == -std.math.inf(f32));
                    } else {
                        const expected = scoreRef(q_blocks[row * n_heads ..][0..n_heads], &key_blocks[col], &w_f32);
                        const tol = @max(@as(f32, 1e-4), @abs(expected) * 1e-3);
                        try std.testing.expectApproxEqAbs(expected, actual, tol);
                    }
                }
            }
        }
    }
}
