//! Draft-only H128 shortlist. Each strided bucket contributes one rerank candidate.
//! The coarse2 metallib entry points consume one weight sign bit and two activation planes.
const std = @import("std");
const mlp = @import("mistral5_mlp.zig");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const input = mlp.input;
const output = mlp.output;
const pickBody =
    \\threadgroup float partial[8];
    \\threadgroup uint winners[8];
    \\float best=-INFINITY;
    \\uint id=0xffffffffu;
    \\for(uint i=t;i<n;i+=256){
    \\    float z=scores[i];
    \\    uint v=MAPPED?ids[i]:i;
    \\    if(z>best || (z==best && v<id)){best=z;id=v;}
    \\}
    \\float high=simd_max(best);
    \\uint win=simd_min(best==high?id:0xffffffffu);
    \\if(l==0){partial[sg]=high;winners[sg]=win;}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float local=partial[l&7];
    \\float peak=simd_max(local);
    \\uint chosen=simd_min(local==peak?winners[l&7]:0xffffffffu);
    \\float sum=0.f;
    \\for(uint i=t;i<n;i+=256) sum+=exp(scores[i]-peak);
    \\sum=simd_sum(sum);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(l==0) partial[sg]=sum;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if(sg==0){
    \\    float total=simd_sum(l<8?partial[l]:0.f);
    \\    if(l==0){
    \\        token[0]=chosen;
    \\        float logit=clamp(-log(max(total-1.0f,1e-6f)),-12.0f,12.0f);
    \\        confidence[0]=logit;
    \\    }
    \\}
;
const scalar = [_]mlp.custom.KernelSpec{
    .{
        .name = "sushi_m5_build_coarse2",
        .inputs = &.{ input("w", .int8), input("sc", .float16) },
        .outputs = &.{ output("codes", .uint32), output("scales", .float16) },
        .params = &.{},
        .source =
        \\const uint v=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup;
        \\const uint d=w_shape[1], n=w_shape[0];
        \\float sum=0.f;
        \\for(uint j=0;j<d/32;j++){
        \\    float z=float(w[v*d+32*j+l])*float(sc[(j/4)*n+v]);
        \\    sum+=abs(z);
        \\    uint word=uint(static_cast<simd_vote::vote_t>(simd_ballot(z>=0.f)));
        \\    if(l==0) codes[v*(d/32)+j]=word;
        \\}
        \\float mean=simd_sum(sum)/float(d);
        \\if(l==0) scales[v]=half(mean);
        ,
    },
    .{
        .name = "sushi_m5_coarse2_topk",
        .inputs = &.{ input("x", .bfloat16), input("codes", .uint32), input("scales", .float16) },
        .outputs = &.{output("ids", .uint32)},
        .params = &.{},
        .source =
        \\const uint b=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\const uint width=codes_shape[1], stride=threadgroups_per_grid.x;
        \\threadgroup uint4 signs[64], high[64];
        \\threadgroup float peaks[4];
        \\threadgroup uint winners[4];
        \\float sum=0.f;
        \\for(uint j=sg;j<width;j+=4) sum+=abs(float(x[32*j+l]));
        \\sum=simd_sum(sum);
        \\if(l==0) peaks[sg]=sum;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\const float thr=(peaks[0]+peaks[1]+peaks[2]+peaks[3])*(0.7979f/float(32*width));
        \\for(uint j=sg;j<width;j+=4){
        \\    float z=float(x[32*j+l]);
        \\    uint s=uint(static_cast<simd_vote::vote_t>(simd_ballot(z>=0.f)));
        \\    uint h=uint(static_cast<simd_vote::vote_t>(simd_ballot(abs(z)>=thr)));
        \\    if(l==0){
        \\        ((threadgroup uint*)signs)[j]=s;
        \\        ((threadgroup uint*)high)[j]=h;
        \\    }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\// Center before applying each row's scale, including an odd high-bit count.
        \\uint extra=0;
        \\for(uint j=l;j<width;j+=32) extra+=popcount(((threadgroup uint*)high)[j]);
        \\const int bias=int(32*width+simd_sum(extra));
        \\float best=-INFINITY;
        \\uint id=0xffffffffu;
        \\// Up to 8192 features fit in two uint4 loads per lane. Keep both planes live across rows.
        \\const uint n=codes_shape[0], k=width/4;
        \\const device uint4* W=(const device uint4*)codes;
        \\const bool active=l<k;
        \\const uint4 ns0=active?~signs[l]:uint4(0u);
        \\const uint4 h0=active?high[l]:uint4(0u);
        \\const uint step=4u*stride;
        \\const size_t row_step=size_t(step)*k;
        \\if(k<=32){
        \\    for(uint v=b+sg*stride;v<n;v+=16u*stride){
        \\        const uint v1=v+step, v2=v1+step, v3=v2+step;
        \\        const bool ok1=v1<n, ok2=v2<n, ok3=v3<n;
        \\        const float s0=float(scales[v]);
        \\        const float s1=ok1?float(scales[v1]):0.f;
        \\        const float s2=ok2?float(scales[v2]):0.f;
        \\        const float s3=ok3?float(scales[v3]):0.f;
        \\        const device uint4* wptr=W+size_t(v)*k+l;
        \\        uint4 a0=0,a1=0,a2=0,a3=0;
        \\        if(active){
        \\            a0=wptr[0];
        \\            if(ok1) a1=wptr[row_step];
        \\            if(ok2) a2=wptr[2*row_step];
        \\            if(ok3) a3=wptr[3*row_step];
        \\        }
        \\        {
        \\            const uint4 x=active?(a0^ns0):uint4(0u);
        \\            const uint4 c=popcount(x)+popcount(x&h0);
        \\            const float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*s0;
        \\            if(score>best){best=score;id=v;}
        \\        }
        \\        if(ok1){
        \\            const uint4 x=active?(a1^ns0):uint4(0u);
        \\            const uint4 c=popcount(x)+popcount(x&h0);
        \\            const float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*s1;
        \\            if(score>best){best=score;id=v1;}
        \\        }
        \\        if(ok2){
        \\            const uint4 x=active?(a2^ns0):uint4(0u);
        \\            const uint4 c=popcount(x)+popcount(x&h0);
        \\            const float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*s2;
        \\            if(score>best){best=score;id=v2;}
        \\        }
        \\        if(ok3){
        \\            const uint4 x=active?(a3^ns0):uint4(0u);
        \\            const uint4 c=popcount(x)+popcount(x&h0);
        \\            const float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*s3;
        \\            if(score>best){best=score;id=v3;}
        \\        }
        \\    }
        \\} else {
        \\    const bool active1=l+32u<k;
        \\    const uint4 ns1=active1?~signs[l+32u]:uint4(0u);
        \\    const uint4 h1=active1?high[l+32u]:uint4(0u);
        \\    for(uint v=b+sg*stride;v<n;v+=8u*stride){
        \\        const uint u=v+step;
        \\        const bool oku=u<n;
        \\        const float sv=float(scales[v]);
        \\        const float su=oku?float(scales[u]):0.f;
        \\        const device uint4* wptr=W+size_t(v)*k+l;
        \\        uint4 a0=0,b0=0,a1=0,b1=0;
        \\        if(active) a0=wptr[0];
        \\        if(active1) b0=wptr[32];
        \\        if(oku){
        \\            if(active) a1=wptr[row_step];
        \\            if(active1) b1=wptr[row_step+32];
        \\        }
        \\        {
        \\            const uint4 x0=active?(a0^ns0):uint4(0u);
        \\            uint4 c=popcount(x0)+popcount(x0&h0);
        \\            if(active1){
        \\                const uint4 y0=b0^ns1;
        \\                c+=popcount(y0)+popcount(y0&h1);
        \\            }
        \\            const float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*sv;
        \\            if(score>best){best=score;id=v;}
        \\        }
        \\        if(oku){
        \\            const uint4 x1=active?(a1^ns0):uint4(0u);
        \\            uint4 c=popcount(x1)+popcount(x1&h0);
        \\            if(active1){
        \\                const uint4 y1=b1^ns1;
        \\                c+=popcount(y1)+popcount(y1&h1);
        \\            }
        \\            const float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*su;
        \\            if(score>best){best=score;id=u;}
        \\        }
        \\    }
        \\}
        \\if(l==0){peaks[sg]=best; winners[sg]=id;}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(sg==0){
        \\    float val=peaks[l&3];
        \\    float peak=simd_max(val);
        \\    uint win=simd_min(val==peak?winners[l&3]:0xffffffffu);
        \\    if(l==0) ids[b]=win==0xffffffffu?b:win;
        \\}
        ,
    },
    .{
        .name = "sushi_m5_fast8_rerank",
        .inputs = &.{ input("x", .bfloat16), input("w", .int8), input("sc", .float16), input("ids", .uint32) },
        .outputs = &.{output("scores", .float32)},
        .params = &.{},
        .source =
        \\const uint i=threadgroup_position_in_grid.x*4+simdgroup_index_in_threadgroup;
        \\const uint l=thread_index_in_simdgroup, v=ids[i], d=w_shape[1];
        \\float acc=0.f;
        \\for(uint j=l*16;j<d;j+=512){
        \\    const device char4* p=(const device char4*)(w+v*d+j);
        \\    const device bfloat4* a=(const device bfloat4*)(x+j);
        \\    float z=0.f;
        \\    #pragma unroll
        \\    for(uint k=0;k<4;k++) z+=dot(float4(a[k]),float4(p[k]));
        \\    acc=fma(z,float(sc[(j/128)*uint(w_shape[0])+v]),acc);
        \\}
        \\float score=simd_sum(acc);
        \\if(l==0) scores[i]=score;
        ,
    },
    .{
        .name = "sushi_m5_draft_pick",
        .inputs = &.{ input("scores", .float32), input("ids", .uint32) },
        .outputs = &.{ output("token", .uint32), output("confidence", .float32) },
        .params = &.{.{ .name = "MAPPED", .kind = .fc_bool }},
        .source =
        \\const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup, t=sg*32+l;
        \\const uint n=scores_shape[0];
        ++ "\n" ++ pickBody,
    },
};

const fast6 = @import("../fast6_dense.zig");
const build_g1: mlp.custom.KernelSpec = .{
    .name = "sushi_m5_build_coarse2_g1",
    .inputs = &.{ input("w", .int32), input("sc", .float32) },
    .outputs = scalar[0].outputs,
    .params = &.{.{ .name = "G", .kind = .fc_int }},
    .header = fast6.G1_HEADER,
    .source =
    \\const uint v=threadgroup_position_in_grid.x, lane=thread_index_in_simdgroup;
    \\const device uint* row=(const device uint*)(w+size_t(v)*w_shape[1]);
    \\const device ushort* meta=(const device ushort*)(row+24*G);
    \\float sum=0.f;
    \\for(uint j=lane;j<4u*G;j+=32){
    \\    const uint g=j/4;
    \\    uint bits=0;
    \\    #pragma unroll
    \\    for(uint part=0;part<2;part++){
    \\        char4 q[4];
    \\        fast6_g1_decode16(row+24*g,meta[g],2*(j%4)+part,q[0],q[1],q[2],q[3]);
    \\        #pragma unroll
    \\        for(uint k=0;k<4;k++){
    \\            float4 z=float4(q[k])*sc[v];
    \\            sum+=dot(abs(z),float4(1.f));
    \\            #pragma unroll
    \\            for(uint i=0;i<4;i++) bits|=uint(z[i]>=0.f)<<(16*part+4*k+i);
    \\        }
    \\    }
    \\    codes[v*4*G+j]=bits;
    \\}
    \\float mean=simd_sum(sum)/float(128*G);
    \\if(lane==0) scales[v]=half(mean);
    ,
};

/// GPUs without NAX keep a BF16 head: its sign bits come from H128-rotated rows, matching the rotated query.
const build_bf16: mlp.custom.KernelSpec = .{
    .name = "sushi_m5_build_coarse2_bf16",
    .inputs = &.{input("w", .bfloat16)},
    .outputs = scalar[0].outputs,
    .params = &.{},
    .header = mlp.rotation_header,
    .source =
    \\const uint v=threadgroup_position_in_grid.x;
    \\const ushort l=thread_index_in_simdgroup;
    \\const uint d=w_shape[1];
    \\const device bfloat16_t* row=w+size_t(v)*d;
    \\float sum=0.f;
    \\for(uint j=0;j<d;j+=128){
    \\    const uint col=j+4*l;
    \\    float4 z=rotate_f32(*(const device bfloat4*)(row+col),col,l);
    \\    sum+=dot(abs(z),float4(1.f));
    \\    uint bits=(uint(z.x>=0.f)|(uint(z.y>=0.f)<<1)|(uint(z.z>=0.f)<<2)|(uint(z.w>=0.f)<<3))<<(4*(l&7));
    \\    bits|=simd_shuffle_xor(bits,ushort(1));
    \\    bits|=simd_shuffle_xor(bits,ushort(2));
    \\    bits|=simd_shuffle_xor(bits,ushort(4));
    \\    if((l&7)==0) codes[size_t(v)*(d/32)+col/32]=bits;
    \\}
    \\float mean=simd_sum(sum)/float(d);
    \\if(l==0) scales[v]=half(mean);
    ,
};

/// Exact BF16 logits of the candidates, summed in the order of the head's rows kernel.
const bf16_rerank: mlp.custom.KernelSpec = .{
    .name = "sushi_m5_bf16_rerank",
    .inputs = &.{ input("x", .bfloat16), input("w", .bfloat16), input("ids", .uint32) },
    .outputs = &.{output("scores", .float32)},
    .params = &.{},
    .source =
    \\const uint g=threadgroups_per_grid.x*4, row=threadgroup_position_in_grid.y;
    \\const uint i=row*g+threadgroup_position_in_grid.x*4+simdgroup_index_in_threadgroup;
    \\const uint l=thread_index_in_simdgroup, d=w_shape[1];
    \\const device bfloat16_t* xr=x+size_t(row)*d;
    \\const device bfloat16_t* wr=w+size_t(ids[i])*d;
    \\float s=0.f;
    \\for(uint c=l*8;c<d;c+=256){
    \\    const float4 xa=float4(*(const device bfloat4*)(xr+c)), xb=float4(*(const device bfloat4*)(xr+c+4));
    \\    const float4 wa=float4(*(const device bfloat4*)(wr+c)), wb=float4(*(const device bfloat4*)(wr+c+4));
    \\    s=fma(wa.x,xa.x,s); s=fma(wa.y,xa.y,s); s=fma(wa.z,xa.z,s); s=fma(wa.w,xa.w,s);
    \\    s=fma(wb.x,xb.x,s); s=fma(wb.y,xb.y,s); s=fma(wb.z,xb.z,s); s=fma(wb.w,xb.w,s);
    \\}
    \\s=simd_sum(s);
    \\if(l==0) scores[i]=s;
    ,
};

pub const specs = scalar ++ [_]mlp.custom.KernelSpec{
    .{
        .name = "sushi_m5_coarse2_topk_batch",
        .inputs = scalar[1].inputs,
        .outputs = scalar[1].outputs,
        .params = &.{
            .{ .name = "CAP", .kind = .ct_int, .ints = &.{ 4, 8 } },
            .{ .name = "WIDTH", .kind = .ct_int, .ints = &.{ 44, 64 } },
            .{ .name = "ROWS", .kind = .ignored },
        },
        .source =
        \\const uint b=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\const uint width=codes_shape[1], stride=threadgroups_per_grid.x, k=width/4;
        \\const uint rows=uint(x_shape[0]);
        \\threadgroup uint4 signs[CAP][WIDTH], high[CAP][WIDTH];
        \\threadgroup float peaks[CAP][4];
        \\threadgroup uint winners[CAP][4];
        \\for (uint r=0;r<rows;r++){
        \\    float sum=0.f;
        \\    for(uint j=sg;j<width;j+=4) sum+=abs(float(x[(r*width+j)*32+l]));
        \\    sum=simd_sum(sum);
        \\    if(l==0) peaks[r][sg]=sum;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint r=0;r<rows;r++){
        \\    float thr=(peaks[r][0]+peaks[r][1]+peaks[r][2]+peaks[r][3])*(0.7979f/float(32*width));
        \\    for(uint j=sg;j<width;j+=4){
        \\        float z=float(x[(r*width+j)*32+l]);
        \\        uint s=uint(static_cast<simd_vote::vote_t>(simd_ballot(z>=0.f)));
        \\        uint h=uint(static_cast<simd_vote::vote_t>(simd_ballot(abs(z)>=thr)));
        \\        if(l==0){
        \\            ((threadgroup uint*)signs[r])[j]=~s;
        \\            ((threadgroup uint*)high[r])[j]=h;
        \\        }
        \\    }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\int bias[CAP];
        \\float best[CAP];
        \\uint id[CAP];
        \\#pragma unroll
        \\for(uint r=0;r<CAP;r++) if(r<rows){
        \\    uint extra=0;
        \\    for(uint j=l;j<width;j+=32) extra+=popcount(((threadgroup uint*)high[r])[j]);
        \\    bias[r]=int(32*width+simd_sum(extra));
        \\    best[r]=-INFINITY;
        \\    id[r]=0xffffffffu;
        \\}
        \\const uint n=uint(codes_shape[0]);
        \\const uint step=4u*stride;
        \\const size_t row_step=size_t(step)*k;
        \\const bool active=l<k;
        \\const device uint4* W=(const device uint4*)codes;
        \\if(k<=32){
        \\    // Software-pipeline 2 vocab rows per iteration; keep query planes in registers for CAP<=4.
        \\    if(CAP<=4){
        \\        uint4 ns0[CAP], h0[CAP];
        \\        #pragma unroll
        \\        for(uint r=0;r<CAP;r++){
        \\            const bool live=(r<rows)&&active;
        \\            ns0[r]=live?signs[r][l]:uint4(0u);
        \\            h0[r]=live?high[r][l]:uint4(0u);
        \\        }
        \\        for(uint v=b+sg*stride;v<n;v+=2u*step){
        \\            const uint u=v+step;
        \\            const bool oku=u<n;
        \\            const float sv=float(scales[v]);
        \\            const float su=oku?float(scales[u]):0.f;
        \\            uint4 a0=0, a1=0;
        \\            if(active){
        \\                const device uint4* wptr=W+size_t(v)*k+l;
        \\                a0=wptr[0];
        \\                if(oku) a1=wptr[row_step];
        \\            }
        \\            #pragma unroll
        \\            for(uint r=0;r<CAP;r++) if(r<rows){
        \\                const uint4 x0=active?(a0^ns0[r]):uint4(0u);
        \\                const uint4 c0=popcount(x0)+popcount(x0&h0[r]);
        \\                const float s0=float(2*int(simd_sum(c0.x+c0.y+c0.z+c0.w))-bias[r])*sv;
        \\                if(s0>best[r]){best[r]=s0;id[r]=v;}
        \\            }
        \\            if(oku){
        \\                #pragma unroll
        \\                for(uint r=0;r<CAP;r++) if(r<rows){
        \\                    const uint4 x1=active?(a1^ns0[r]):uint4(0u);
        \\                    const uint4 c1=popcount(x1)+popcount(x1&h0[r]);
        \\                    const float s1=float(2*int(simd_sum(c1.x+c1.y+c1.z+c1.w))-bias[r])*su;
        \\                    if(s1>best[r]){best[r]=s1;id[r]=u;}
        \\                }
        \\            }
        \\        }
        \\    } else {
        \\        for(uint v=b+sg*stride;v<n;v+=2u*step){
        \\            const uint u=v+step;
        \\            const bool oku=u<n;
        \\            const float sv=float(scales[v]);
        \\            const float su=oku?float(scales[u]):0.f;
        \\            uint4 a0=0, a1=0;
        \\            if(active){
        \\                const device uint4* wptr=W+size_t(v)*k+l;
        \\                a0=wptr[0];
        \\                if(oku) a1=wptr[row_step];
        \\            }
        \\            #pragma unroll
        \\            for(uint r=0;r<CAP;r++) if(r<rows){
        \\                const uint4 x0=active?(a0^signs[r][l]):uint4(0u);
        \\                const uint4 h=active?high[r][l]:uint4(0u);
        \\                const uint4 c0=popcount(x0)+popcount(x0&h);
        \\                const float s0=float(2*int(simd_sum(c0.x+c0.y+c0.z+c0.w))-bias[r])*sv;
        \\                if(s0>best[r]){best[r]=s0;id[r]=v;}
        \\            }
        \\            if(oku){
        \\                #pragma unroll
        \\                for(uint r=0;r<CAP;r++) if(r<rows){
        \\                    const uint4 x1=active?(a1^signs[r][l]):uint4(0u);
        \\                    const uint4 h=active?high[r][l]:uint4(0u);
        \\                    const uint4 c1=popcount(x1)+popcount(x1&h);
        \\                    const float s1=float(2*int(simd_sum(c1.x+c1.y+c1.z+c1.w))-bias[r])*su;
        \\                    if(s1>best[r]){best[r]=s1;id[r]=u;}
        \\                }
        \\            }
        \\        }
        \\    }
        \\} else {
        \\    const bool active1=(l+32u)<k;
        \\    for(uint v=b+sg*stride;v<n;v+=2u*step){
        \\        const uint u=v+step;
        \\        const bool oku=u<n;
        \\        const float sv=float(scales[v]);
        \\        const float su=oku?float(scales[u]):0.f;
        \\        const device uint4* wptr=W+size_t(v)*k+l;
        \\        uint4 a0=0, b0=0, a1=0, b1=0;
        \\        if(active) a0=wptr[0];
        \\        if(active1) b0=wptr[32];
        \\        if(oku){
        \\            if(active) a1=wptr[row_step];
        \\            if(active1) b1=wptr[row_step+32];
        \\        }
        \\        #pragma unroll
        \\        for(uint r=0;r<CAP;r++) if(r<rows){
        \\            const uint4 x0=active?(a0^signs[r][l]):uint4(0u);
        \\            uint4 c0=popcount(x0)+popcount(x0&high[r][l]);
        \\            if(active1){
        \\                const uint4 y0=b0^signs[r][l+32u];
        \\                c0+=popcount(y0)+popcount(y0&high[r][l+32u]);
        \\            }
        \\            const float s0=float(2*int(simd_sum(c0.x+c0.y+c0.z+c0.w))-bias[r])*sv;
        \\            if(s0>best[r]){best[r]=s0;id[r]=v;}
        \\        }
        \\        if(oku){
        \\            #pragma unroll
        \\            for(uint r=0;r<CAP;r++) if(r<rows){
        \\                const uint4 x1=active?(a1^signs[r][l]):uint4(0u);
        \\                uint4 c1=popcount(x1)+popcount(x1&high[r][l]);
        \\                if(active1){
        \\                    const uint4 y1=b1^signs[r][l+32u];
        \\                    c1+=popcount(y1)+popcount(y1&high[r][l+32u]);
        \\                }
        \\                const float s1=float(2*int(simd_sum(c1.x+c1.y+c1.z+c1.w))-bias[r])*su;
        \\                if(s1>best[r]){best[r]=s1;id[r]=u;}
        \\            }
        \\        }
        \\    }
        \\}
        \\#pragma unroll
        \\for(uint r=0;r<CAP;r++) if(r<rows && l==0){peaks[r][sg]=best[r]; winners[r][sg]=id[r];}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(sg==0) for(uint r=0;r<rows;r++){
        \\    float val=peaks[r][l&3];
        \\    float peak=simd_max(val);
        \\    uint win=simd_min(val==peak?winners[r][l&3]:0xffffffffu);
        \\    if(l==0) ids[r*stride+b]=win==0xffffffffu?b:win;
        \\}
        ,
    },
    .{
        .name = "sushi_m5_fast8_rerank_batch",
        .inputs = scalar[2].inputs,
        .outputs = scalar[2].outputs,
        .params = &.{},
        .source =
        \\const uint row=threadgroup_position_in_grid.y;
        \\x+=row*uint(w_shape[1]);
        \\ids+=row*uint(ids_shape[1]);
        \\scores+=row*uint(ids_shape[1]);
        ++ "\n" ++ scalar[2].source,
    },
    .{
        .name = "sushi_m5_draft_pick_batch",
        .inputs = scalar[3].inputs,
        .outputs = scalar[3].outputs,
        .params = scalar[3].params,
        .source =
        \\const uint row=threadgroup_position_in_grid.y;
        \\const uint l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup, t=sg*32+l;
        \\const uint n=scores_shape[1];
        \\scores+=row*n;
        \\if(MAPPED) ids+=row*n;
        \\token+=row;
        \\confidence+=row;
        ++ "\n" ++ pickBody,
    },
    build_g1,
    build_bf16,
    bf16_rerank,
};

pub const max_slots = 8;
const buckets = 1024;

// Limit collisions to two rows per bucket on small heads. Rerank uses four SIMD groups.
fn candidateCount(v: c_int) c_int {
    if (v > 4 * buckets) return buckets;
    return @max(buckets, 4 * @divTrunc(v + 7, 8));
}

pub const Pick = struct { id: u32, conf: f32 };

const Model = @import("mistral5_model.zig").Model;
const fast8 = @import("../fast8_dense.zig");
var full: ?bool = null;

// Model storage owns both allocations so a reloaded weight cannot hit a stale handle.
fn coarse(m: *Model, d: c_int, v: c_int) !?[2]A {
    const o = m.weights.output;
    const store = &m.storage;
    var buf: [64]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "\x00draft.{x}.q", .{@intFromPtr(o.weight.ctx)});
    const scale_key = key[0 .. key.len - 2];
    if (store.get(key)) |q| return .{ q, store.get(scale_key) orelse return error.InvalidFast8Weight };
    const core = api.core_mod;
    // Scratch recorded in a plan cannot escape into persistent storage.
    if (core.planActive() or core.poolGate() != .open) return null;
    if (core.poolLimit()) |limit| {
        const bytes = @as(u64, @intCast(v)) * (@as(u64, @intCast(d)) / 8 + 2);
        if (bytes > limit -| (core.poolTotal() -| core.poolFree())) return null;
    }
    try store.map.ensureUnusedCapacity(2);
    const k = try store.allocator.dupe(u8, key);
    errdefer store.allocator.free(k);
    const sk = try store.allocator.dupe(u8, scale_key);
    errdefer store.allocator.free(sk);
    var cfg: api.KernelConfig = .{ .grid = .{ 32 * v, 1, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ v, @divExact(d, 32) }, .uint32);
    try cfg.addOutput(&.{v}, .float16);
    const pair = switch (o.mode) {
        .fast6_g1 => blk: {
            try cfg.addTemplate("G", .{ .int = @divExact(d, 128) });
            break :blk try api.launch2(try mlp.kernel(build_g1), &.{ o.weight, o.scales }, &cfg);
        },
        .bf16 => try api.launch2(try mlp.kernel(build_bf16), &.{o.weight}, &cfg),
        else => try api.launch2(try mlp.kernel(scalar[0]), &.{ o.weight, o.scales }, &cfg),
    };
    store.map.putAssumeCapacityNoClobber(k, pair[0]);
    store.map.putAssumeCapacityNoClobber(sk, pair[1]);
    return pair;
}

// Confidence is normalized over candidates only. Target verification still uses every row.
fn pick(scores: A, ids: ?A, vocab: u32) !Pick {
    var cfg: api.KernelConfig = .{ .grid = .{ 256, 1, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{1}, .uint32);
    try cfg.addOutput(&.{1}, .float32);
    try cfg.addTemplate("MAPPED", .{ .boolean = ids != null });
    const dummy = if (ids == null) try api.newData(&@as(u32, 0), &.{1}, .uint32) else api.none;
    defer api.free(dummy);
    const result = try api.launch2(try mlp.kernel(specs[3]), &.{ scores, ids orelse dummy }, &cfg);
    defer api.free(result[0]);
    defer api.free(result[1]);
    try api.evalAll(&result);
    return .{ .id = (try api.hostResult(u32, result[0], vocab))[0], .conf = (try api.hostResult(f32, result[1], null))[0] };
}

pub fn coarseGeometry(v: u32, d: u32) bool {
    return v >= buckets and v <= std.math.maxInt(c_int) / 32 and d > 0 and d <= 8192 and d % 128 == 0;
}

pub fn supportsCoarse(mode: @FieldType(@import("mistral5_weights.zig").DenseLin, "mode"), v: c_int, d: c_int) bool {
    const codec = switch (mode) {
        .fast8, .fast6_g1 => true,
        .bf16 => bf16Coarse(),
        .mxfp8 => false,
    };
    return codec and v > 0 and d > 0 and coarseGeometry(@intCast(v), @intCast(d));
}

/// A BF16 head drafts through the shortlist only on GPUs without NAX.
pub fn bf16Coarse() bool {
    return !@import("sushi_device").current().has(.matrix_g17);
}

fn rerankDraft(m: *Model, x: A, ids: A, groups: c_int, n: c_int) !A {
    const o = m.weights.output;
    const shape: []const c_int = if (n == 1) &.{groups} else &.{ n, groups };
    if (o.mode == .bf16) {
        var cfg: api.KernelConfig = .{ .grid = .{ 32 * groups, n, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(shape, .float32);
        return api.launch1(try mlp.kernel(bf16_rerank), &.{ x, o.weight, ids }, &cfg);
    }
    if (o.mode == .fast6_g1) {
        const flat = try api.reshape(ids, &.{n * groups});
        defer api.free(flat);
        var cfg: api.KernelConfig = .{ .grid = .{ 128 * @divTrunc(groups + 15, 16), n, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(shape, .float32);
        try cfg.addTemplate("T", .{ .dtype = .float32 });
        try cfg.addTemplate("IT", .{ .dtype = .uint32 });
        return api.launch1(try mlp.kernel(fast6.g1_score_spec), &.{ x, o.weight, o.scales, flat }, &cfg);
    }
    var cfg: api.KernelConfig = .{ .grid = .{ 32 * groups, n, 1 }, .group = .{ 128, 1, 1 } };
    try cfg.addOutput(shape, .float32);
    const kernel = if (n == 1) try mlp.kernel(specs[2]) else try mlp.kernel(specs[5]);
    return api.launch1(kernel, &.{ x, o.weight, o.scales, ids }, &cfg);
}

pub fn pickDraft(m: *Model, h: A) !Pick {
    var out: [1]Pick = undefined;
    try pickDraftBatch(m, h, &out);
    return out[0];
}

fn coarseBatch(x: A, pair: [2]A, groups: c_int, n: c_int) !A {
    var cfg: api.KernelConfig = .{ .grid = .{ 128 * groups, 1, 1 }, .group = .{ 128, 1, 1 } };
    try cfg.addOutput(&.{ n, groups }, .uint32);
    try cfg.addTemplate("CAP", .{ .int = if (n <= 4) 4 else 8 });
    try cfg.addTemplate("WIDTH", .{ .int = if (api.getShape(x)[1] <= 5632) 44 else 64 });
    return api.launch1(try mlp.kernel(specs[4]), &.{ x, pair[0], pair[1] }, &cfg);
}

fn pickRows(scores: A, ids: ?A, vocab: u32, out: []Pick) !void {
    const n: c_int = @intCast(out.len);
    var cfg: api.KernelConfig = .{ .grid = .{ 256, n, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{n}, .uint32);
    try cfg.addOutput(&.{n}, .float32);
    try cfg.addTemplate("MAPPED", .{ .boolean = ids != null });
    const dummy = if (ids == null) try api.newData(&@as(u32, 0), &.{1}, .uint32) else api.none;
    defer api.free(dummy);
    const result = try api.launch2(try mlp.kernel(specs[6]), &.{ scores, ids orelse dummy }, &cfg);
    defer api.free(result[0]);
    defer api.free(result[1]);
    try api.evalAll(&result);
    const tokens = try api.hostResult(u32, result[0], vocab);
    const conf = try api.hostResult(f32, result[1], null);
    for (out, tokens, conf) |*p, id, c| p.* = .{ .id = id, .conf = c };
}

pub fn pickDraftBatch(m: *Model, h: A, out: []Pick) !void {
    const o = m.weights.output;
    const v: c_int = @intCast(m.config.vocab_size);
    const d: c_int = @intCast(m.config.dim);
    const n = try mlp.rows(h, d);
    if (n != out.len or n > max_slots) return error.TensorShape;
    if (supportsCoarse(o.mode, v, d) and !@import("../io_util.zig").diagEnvOnCached(&full, "SUSHI_LMHEAD_FULL")) {
        if (try coarse(m, d, v)) |pair| {
            // Share one rotation. FAST6-G1 retains F32 for exact reranking; BF16 reranks the plain rows.
            const g1 = o.mode == .fast6_g1;
            const promoted = if (g1) try api.astype(h, .float32) else api.none;
            defer api.free(promoted);
            const x = try fast8.rotateA16Rows(m.s, if (g1) promoted else h);
            defer api.free(x);
            const rounded = if (g1) try api.astype(x, .bfloat16) else api.none;
            defer api.free(rounded);
            const query = if (g1) rounded else x;
            const groups = candidateCount(v);
            const ids = if (n == 1) blk: {
                var cfg: api.KernelConfig = .{ .grid = .{ 128 * groups, 1, 1 }, .group = .{ 128, 1, 1 } };
                try cfg.addOutput(&.{groups}, .uint32);
                break :blk try api.launch1(try mlp.kernel(specs[1]), &.{ query, pair[0], pair[1] }, &cfg);
            } else try coarseBatch(query, pair, groups, n);
            defer api.free(ids);
            const scores = try rerankDraft(m, if (o.mode == .bf16) h else x, ids, groups, n);
            defer api.free(scores);
            if (n == 1) {
                out[0] = try pick(scores, ids, m.config.vocab_size);
                return;
            }
            return pickRows(scores, ids, m.config.vocab_size, out);
        }
    }
    const logits = try m.lmHead(h);
    defer api.free(logits);
    if (n == 1) {
        const flat = try api.reshape(logits, &.{v});
        defer api.free(flat);
        out[0] = try pick(flat, null, m.config.vocab_size);
        return;
    }
    return pickRows(logits, null, m.config.vocab_size, out);
}

fn pack(row: [32]f32) u32 {
    var bits: u32 = 0;
    for (row, 0..) |v, i| bits |= @as(u32, @intFromBool(v >= 0)) << @intCast(i);
    return bits;
}

fn referencePick(scores: []const f32, ids: []const u32) Pick {
    var best: usize = 0;
    for (scores, 0..) |v, i| if (v > scores[best] or (v == scores[best] and ids[i] < ids[best])) {
        best = i;
    };
    var sum: f32 = 0;
    for (scores) |v| sum += @exp(v - scores[best]);
    return .{ .id = ids[best], .conf = std.math.clamp(-@log(@max(sum - 1, 1e-6)), -12, 12) };
}

pub fn checkPacking() !void {
    var row: [32]f32 = undefined;
    for (&row, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 4)) - 2;
    try std.testing.expectEqual(@as(u32, 0xcccccccc), pack(row));
}

pub fn checkConfidence() !void {
    const p = referencePick(&.{ 1000, 999, 1000 }, &.{ 17, 2, 5 });
    try std.testing.expectEqual(5, p.id);
    try std.testing.expectApproxEqAbs(@as(f32, -@log(1 + @exp(-1.0))), p.conf, 1e-6);
    try std.testing.expectEqual(0, referencePick(&.{ 0, 0 }, &.{ 1, 2 }).conf);
    try std.testing.expectApproxEqAbs(@as(f32, 2.944439), referencePick(&.{ @log(19.0), 0 }, &.{ 1, 2 }).conf, 1e-5);
    try std.testing.expectEqual(12, referencePick(&.{-999}, &.{7}).conf);
}

pub fn checkRecall() !void {
    const Batch = @Vector(128, f32);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const x = try std.testing.allocator.alloc(Batch, 3072);
    defer std.testing.allocator.free(x);
    for (x) |*vec| {
        var a: [128]f32 = undefined;
        for (&a) |*f| f.* = rng.floatNorm(f32);
        vec.* = a;
    }
    const quant = try std.testing.allocator.alloc(Batch, x.len);
    defer std.testing.allocator.free(quant);
    const zero: Batch = @splat(0);
    const one: Batch = @splat(1);
    var mean = zero;
    for (x) |vec| mean += @abs(vec);
    const threshold = mean * @as(Batch, @splat(0.7979 / 3072.0));
    for (x, quant) |vec, *q| {
        const mag = one + @select(f32, @abs(vec) >= threshold, one, zero);
        q.* = @select(f32, vec >= zero, mag, -mag);
    }
    const neg: Batch = @splat(-std.math.inf(f32));
    var peak = neg;
    var retained = neg;
    const groups: usize = comptime candidateCount(4096);
    for (0..groups) |_| {
        var best = neg;
        var exact = neg;
        for (0..4096 / groups) |_| {
            var w: [3072]f32 = undefined;
            var sum: f32 = 0;
            for (&w) |*f| {
                f.* = rng.floatNorm(f32);
                sum += @abs(f.*);
            }
            const scale = sum / 3072.0;
            var a: Batch = @splat(0);
            var b: Batch = @splat(0);
            for (w, 0..) |weight, k| {
                a = @mulAdd(Batch, x[k], @splat(weight), a);
                b += if (weight >= 0) quant[k] else -quant[k];
            }
            b *= @as(Batch, @splat(scale));
            peak = @max(peak, a);
            exact = @select(f32, b > best, a, exact);
            best = @max(best, b);
        }
        retained = @max(retained, exact);
    }
    var hits: usize = 0;
    inline for (0..128) |i| hits += @intFromBool(peak[i] == retained[i]);
    try std.testing.expect(hits * 100 > 99 * 128);
}

pub fn checkGpu() !void {
    try checkSpikedRecall();
    try checkBf16Head();
    try checkBucketTail();
    for ([_]f32{ 0, @log(19.0), 100 }, [_]f32{ 0, 2.944439, 12 }) |gap, expected| {
        const scores = try api.newData(&[2]f32{ gap, 0 }, &.{2}, .float32);
        defer api.free(scores);
        try std.testing.expectApproxEqAbs(expected, (try pick(scores, null, 2)).conf, 1e-5);
    }
    const previous = full;
    defer full = previous;
    full = false;
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(std.testing.allocator);
    defer m.storage.deinit();
    var cfg: @import("mistral5_config.zig").Config = undefined;
    cfg.dim = 128;
    cfg.vocab_size = 2048;
    m.config = cfg;
    var h: [128]u16 = @splat(0);
    h[0] = 0x3f80;
    const x = try api.newData(&h, &.{ 1, 128 }, .bfloat16);
    defer api.free(x);
    const rotated = try @import("../fast8_dense.zig").rotateA16Rows(m.s, x);
    defer api.free(rotated);
    const data = try api.data(u16, rotated);
    const w = try std.testing.allocator.alloc(i8, 2048 * 128);
    defer std.testing.allocator.free(w);
    @memset(w, 0);
    for (data, 0..) |bits, i| w[1573 * 128 + i] = if (bits & 0x8000 == 0) 1 else -1;
    const scales: [2048]f16 = @splat(1);
    var weights: @import("mistral5_weights.zig").ModelWeights = undefined;
    weights.output = .{ .mode = .fast8, .weight = try api.newData(w.ptr, &.{ 2048, 128 }, .int8) };
    m.weights = weights;
    defer api.free(m.weights.output.weight);
    m.weights.output.scales = try api.newData(&scales, &.{ 1, 2048 }, .float16);
    defer api.free(m.weights.output.scales);
    const first = try pickDraft(&m, x);
    try std.testing.expectEqual(1573, first.id);
    const value: f32 = @bitCast(@as(u32, data[0] & 0x7fff) << 16);
    const tail = @exp(-128 * value);
    try std.testing.expectApproxEqAbs(@min(12, -@log((buckets - 1) * tail)), first.conf, 1e-4);
    try std.testing.expectEqual(first, try pickDraft(&m, x));
    try std.testing.expectEqual(2, m.storage.map.count());
    // Vary the logit gap below saturation across both halves of the largest tile.
    var batch_h: [8][128]u16 = @splat(@splat(0));
    for (&batch_h, 0..) |*row, i| row[0] = @as(u16, 0x3e00) + @as(u16, @intCast(i)) * 32;
    const many = try api.newData(&batch_h, &.{ 8, 128 }, .bfloat16);
    defer api.free(many);
    var picks: [8]Pick = undefined;
    try pickDraftBatch(&m, many, &picks);
    for (picks, 0..) |p, i| {
        const row = try @import("mistral5_model.zig").rows(many, i, i + 1);
        defer api.free(row);
        const solo = try pickDraft(&m, row);
        try std.testing.expectEqual(solo.id, p.id);
        try std.testing.expect(@abs(solo.conf - p.conf) < 1e-4);
    }
    const packed_rows = (try coarse(&m, 128, 2048)).?;
    try std.testing.expectEqual(2048 * 4, api.size(packed_rows[0]));
    const codes = try api.data(u32, packed_rows[0]);
    const means = try api.data(f16, packed_rows[1]);
    try std.testing.expectEqual(0, means[0]);
    try std.testing.expectEqual(1, means[1573]);
    try std.testing.expectEqual(std.math.maxInt(u32), codes[0]);
    for (0..4) |j| {
        var row: [32]f32 = undefined;
        for (&row, 0..) |*a, i| a.* = @floatFromInt(w[1573 * 128 + 32 * j + i]);
        try std.testing.expectEqual(pack(row), codes[1573 * 4 + j]);
    }

    full = true;
    const all = try pickDraft(&m, x);
    try std.testing.expectEqual(first.id, all.id);
    try std.testing.expectApproxEqAbs(@min(12, -@log(2047 * tail)), all.conf, 1e-4);

    full = false;
    const table = try api.zeros(&.{ 2048, 128 }, .bfloat16);
    defer api.free(table);
    const saved = m.weights.output;
    defer m.weights.output = saved;
    m.weights.output = .{ .weight = table };
    const tied = try pickDraft(&m, x);
    try std.testing.expectEqual(0, tied.id);
    // A shortlisted BF16 head normalizes over its candidates, the full head over every row.
    const rivals: f32 = if (bf16Coarse()) buckets - 1 else 2047;
    try std.testing.expectApproxEqAbs(-@log(rivals), tied.conf, 1e-6);

    // Opposite queries must select different rows from the same bucket.
    const words = comptime @import("../fast6_g1_tables.zig").wordsForK(128);
    const packed_rows_g1 = try std.testing.allocator.alloc([words]u32, 2048);
    defer std.testing.allocator.free(packed_rows_g1);
    @memset(packed_rows_g1, @splat(0));
    var sc: [2048]f32 = @splat(0);
    for ([_]usize{ 549, 1573 }, 0..) |id, side| {
        sc[id] = 0.5;
        for (data, 0..) |bits, i| {
            if ((bits >> 15) != side) packed_rows_g1[id][16 + i / 16] |= @as(u32, 2) << @intCast(2 * (i % 16));
        }
    }
    const g1_w = try api.newData(packed_rows_g1.ptr, &.{ 2048, words }, .int32);
    defer api.free(g1_w);
    const g1_sc = try api.newData(&sc, &.{ 1, 2048 }, .float32);
    defer api.free(g1_sc);
    m.weights.output = .{ .mode = .fast6_g1, .weight = g1_w, .scales = g1_sc };
    var opposite = [2][128]u16{ h, h };
    opposite[1][0] ^= 0x8000;
    const queries = try api.newData(&opposite, &.{ 2, 128 }, .bfloat16);
    defer api.free(queries);
    try pickDraftBatch(&m, queries, picks[0..2]);
    try std.testing.expectEqual(549, picks[0].id);
    try std.testing.expectEqual(1573, picks[1].id);
    const solo = try pickDraft(&m, x);
    try std.testing.expectEqual(picks[0].id, solo.id);
    try std.testing.expectApproxEqAbs(picks[0].conf, solo.conf, 1e-4);
    try std.testing.expectEqual(@as(usize, if (bf16Coarse()) 6 else 4), m.storage.map.count());
}

/// GPUs without NAX shortlist a BF16 head: each query's planted row must survive the sign
/// buckets, and a joined batch must pick what each row picks alone.
fn checkBf16Head() !void {
    if (!bf16Coarse()) return;
    const d = 1024;
    const v = 8192;
    const trials = 12;
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    const bf = struct {
        fn of(x: f32) u16 {
            return @intCast(@as(u32, @bitCast(mlp.bf(x))) >> 16);
        }
    }.of;
    const h = try alloc.alloc(u16, trials * d);
    defer alloc.free(h);
    for (h) |*a| a.* = bf(rng.floatNorm(f32));
    const w = try alloc.alloc(u16, v * d);
    defer alloc.free(w);
    for (w) |*a| a.* = bf(rng.floatNorm(f32) * 0.02);
    for (0..trials) |i| {
        const id = (i * 7919 + 1573) % v;
        for (w[id * d ..][0..d], h[i * d ..][0..d]) |*a, bits| {
            const z: f32 = @bitCast(@as(u32, bits) << 16);
            a.* = bf(@as(f32, @bitCast(@as(u32, a.*) << 16)) + 0.05 * z);
        }
    }
    const inputs = try api.newData(h.ptr, &.{ trials, d }, .bfloat16);
    defer api.free(inputs);
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(alloc);
    defer m.storage.deinit();
    m.config.dim = d;
    m.config.vocab_size = v;
    m.weights.output = .{ .weight = try api.newData(w.ptr, &.{ v, d }, .bfloat16) };
    defer api.free(m.weights.output.weight);
    const previous = full;
    defer full = previous;
    full = false;
    var batch: [4]Pick = undefined;
    const first_four = try @import("mistral5_model.zig").rows(inputs, 0, batch.len);
    defer api.free(first_four);
    try pickDraftBatch(&m, first_four, &batch);
    for (0..trials) |i| {
        const row = try @import("mistral5_model.zig").rows(inputs, i, i + 1);
        defer api.free(row);
        full = true;
        const exact = try pickDraft(&m, row);
        try std.testing.expectEqual((i * 7919 + 1573) % v, exact.id);
        full = false;
        const solo = try pickDraft(&m, row);
        try std.testing.expectEqual(exact.id, solo.id);
        if (i < batch.len) {
            try std.testing.expectEqual(solo.id, batch[i].id);
            try std.testing.expect(@abs(solo.conf - batch[i].conf) < 1e-4);
        }
    }
    try std.testing.expectEqual(2, m.storage.map.count());
}

fn checkSpikedRecall() !void {
    const d = 5632;
    const v = 32768;
    const trials = 100;
    try std.testing.expectEqual(1024, candidateCount(v));
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const h = try alloc.alloc(u16, trials * d);
    defer alloc.free(h);
    for (h) |*a| a.* = @intCast(@as(u32, @bitCast(rng.floatNorm(f32))) >> 16);
    const inputs = try api.newData(h.ptr, &.{ trials, d }, .bfloat16);
    defer api.free(inputs);
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(alloc);
    defer m.storage.deinit();
    m.config.dim = d;
    m.config.vocab_size = v;
    const rotated = try fast8.rotateA16Rows(m.s, inputs);
    defer api.free(rotated);
    const x = try api.data(u16, rotated);
    const w = try alloc.alloc(i8, v * d);
    defer alloc.free(w);
    for (w) |*a| a.* = @intFromFloat(@round(std.math.clamp(rng.floatNorm(f32) * 24, -127, 127)));
    // Add a correlated component to a different row for each query.
    for (0..trials) |i| {
        const id = (i * 7919 + 1573) % v;
        for (w[id * d ..][0..d], x[i * d ..][0..d]) |*a, bits| {
            const z: f32 = @bitCast(@as(u32, bits) << 16);
            a.* +|= @intFromFloat(@round(6 * z));
        }
    }
    const sc = try alloc.alloc(f16, v * (d / 128));
    defer alloc.free(sc);
    @memset(sc, 1.0 / 24.0);
    m.weights.output = .{ .mode = .fast8, .weight = try api.newData(w.ptr, &.{ v, d }, .int8) };
    defer api.free(m.weights.output.weight);
    m.weights.output.scales = try api.newData(sc.ptr, &.{ d / 128, v }, .float16);
    defer api.free(m.weights.output.scales);
    const previous = full;
    defer full = previous;
    full = false;
    var batch: [4]Pick = undefined;
    const first_four = try @import("mistral5_model.zig").rows(inputs, 0, 4);
    defer api.free(first_four);
    try pickDraftBatch(&m, first_four, &batch);
    for (0..trials) |i| {
        const row: c_int = @intCast(i);
        const input_row = try api.slice(inputs, &.{ row, 0 }, &.{ row + 1, d }, &.{ 1, 1 });
        defer api.free(input_row);
        full = true;
        const exact = try pickDraft(&m, input_row);
        try std.testing.expectEqual((i * 7919 + 1573) % v, exact.id);
        full = false;
        const solo = try pickDraft(&m, input_row);
        try std.testing.expectEqual(exact.id, solo.id);
        if (i < batch.len) {
            try std.testing.expectEqual(solo.id, batch[i].id);
            try std.testing.expect(@abs(solo.conf - batch[i].conf) < 1e-4);
        }
    }
    try std.testing.expectEqual(2, m.storage.map.count());
}

fn checkBucketTail() !void {
    const v = 5 * buckets + 3;
    const d = 3072;
    const x = try api.zeros(&.{ 1, d }, .bfloat16);
    defer api.free(x);
    const codes = try api.zeros(&.{ v, d / 32 }, .uint32);
    defer api.free(codes);
    // All rows disagree. The smallest scale wins, with a tie across SIMD groups.
    var scales: [v]f16 = @splat(2);
    scales[v - 1] = 0;
    scales[4 * buckets + 1] = 1;
    scales[buckets + 1] = 1;
    const sc = try api.newData(&scales, &.{v}, .float16);
    defer api.free(sc);
    var cfg: api.KernelConfig = .{ .grid = .{ 128 * buckets, 1, 1 }, .group = .{ 128, 1, 1 } };
    try cfg.addOutput(&.{buckets}, .uint32);
    const ids = try api.launch1(try mlp.kernel(specs[1]), &.{ x, codes, sc }, &cfg);
    defer api.free(ids);
    const winners = try api.data(u32, ids);
    for (winners, 0..) |id, b| try std.testing.expectEqual(@as(u32, @intCast(switch (b) {
        1 => buckets + 1,
        2 => v - 1,
        else => b,
    })), id);
}
