//! Pure MSL kernel sources and descriptors for Mistral 5 (`gen-metallib` leaf).
//! Imports ONLY `std`, `../tensor/metallib_custom.zig`, `../kernels/fast8_dense_msl.zig`, and `../kernels/fast6_dense_msl.zig`.
const std = @import("std");
const custom = @import("../tensor/metallib_custom.zig");
const fast8_msl = @import("../kernels/fast8_dense_msl.zig");
const fast6_msl = @import("../kernels/fast6_dense_msl.zig");

pub fn input(name: []const u8, dt: custom.Dtype) custom.InputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}
pub fn output(name: []const u8, dt: custom.Dtype) custom.OutputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}

pub const mlp = struct {
    // Extend the packed Fast8 signs through the widest dense FFN.
    const extra_signs = blk: {
        @setEvalBranchQuota(1000000);
        var words: [(16896 - 8192) / 32 * 12]u8 = undefined;
        for (0..words.len / 12) |i| {
            var bits: u32 = 0;
            for (0..32) |j| {
                var rng = std.Random.SplitMix64.init(8192 + i * 32 + j);
                bits |= @as(u32, @intCast(rng.next() & 1)) << @intCast(j);
            }
            _ = std.fmt.bufPrint(words[i * 12 ..][0..12], "0x{x:0>8}u,", .{bits}) catch unreachable;
        }
        break :blk words;
    };

    // Match the BF16 store/load boundary of the separate Fast8 dispatch.
    pub const rotation_header = if (custom.is_codegen) fast8_msl.HAD128_HEADER ++ "\nconstant uint extra_signs[] = {" ++ extra_signs ++ "};\n" ++
        \\static inline float4 rotate_f32(bfloat4 raw, uint col, ushort lane) {
        \\  float4 v;
        \\  if (col < 16896u) {
        \\    uint bits = (col < 8192u ? fast8_signs[col >> 5] : extra_signs[(col-8192u) >> 5]) >> (col & 31u);
        \\    ushort4 signs = (ushort4(bits) << ushort4(15,14,13,12)) & ushort4(0x8000);
        \\    v = float4(as_type<bfloat4>(as_type<ushort4>(raw) ^ signs));
        \\  } else {
        \\    v = float4(raw);
        \\    #pragma unroll
        \\    for (uint i=0; i<4; ++i) v[i] *= sm64_sign_f32(col+i);
        \\  }
        \\  return fwht128_f32(v, lane);
        \\}
        \\static inline bfloat4 rotate_bf16(bfloat4 raw, uint col, ushort lane) {
        \\  return bfloat4(rotate_f32(raw, col, lane));
        \\}
    else "";

    pub const producer_out = [_]custom.OutputSlot{.{ .name = "out", .ty = .{ .param = "Out" } }};
    pub const producer_type = custom.ParamSpec{ .name = "Out", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .int8 } };

    // The single output stores padded INT8 rows followed by aligned FP32 scales.
    pub const producer_header = rotation_header ++ "\n" ++
        \\template<int Count>
        \\static inline void store_a8(thread float4 (&rot)[Count], device char* out, uint row,
        \\    uint rpad, uint d, uint tid, uint threads, threadgroup float* maxima) {
        \\  float4 peak = 0.f;
        \\  #pragma unroll
        \\  for (int j=0; j<Count; ++j) peak = max(peak, abs(rot[j]));
        \\  float sm = simd_max(max(max(peak.x,peak.y),max(peak.z,peak.w)));
        \\  uint lane = tid % 32;
        \\  if (!lane) maxima[tid/32] = sm;
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  float amax = simd_max(lane < threads/32 ? maxima[lane] : 0.f);
        \\  float scale = amax > 0.f ? max(amax / 127.f, 1e-20f) : 0.f;
        \\  float inv = scale > 0.f ? 1.f / scale : 0.f;
        \\  if (!tid) reinterpret_cast<device float*>(out + rpad*d)[row] = scale;
        \\  #pragma unroll
        \\  for (int j=0; j<Count; ++j) {
        \\    uint col = (tid + j*threads)*4;
        \\    if (col < d) *(device char4*)(out + row*d + col) =
        \\        scale > 0.f ? char4(clamp(rint(rot[j]*inv), -127.f, 127.f)) : char4(0);
        \\  }
        \\}
    ;

    pub const activation_source =
        \\const uint i = thread_position_in_grid.x;
        \\const float sc = as_type<float>(CLAMP);
        \\if constexpr (sizeof(*out) == 1) {
        \\  uint row = threadgroup_position_in_grid.x, tid = thread_position_in_threadgroup.x;
        \\  uint threads = threads_per_threadgroup.x;
        \\  threadgroup float maxima[32];
        \\  float4 rot[5] = {};
        \\  #pragma unroll
        \\  for (uint j=0; j<5; ++j) {
        \\    uint col = (tid + j*threads)*4;
        \\    if (row >= uint(x_shape[0]) || col >= uint(D)) continue;
        \\    float4 v = float4(*(const device bfloat4*)(x + row*D + col));
        \\    float4 c = sc * precise::tanh(v / sc);
        \\    bfloat4 raw = bfloat4(select(c*c, float4(0.f), c < 0.f));
        \\    rot[j] = rotate_f32(raw, col, thread_index_in_simdgroup);
        \\  }
        \\  store_a8(rot, (device char*)out, row, threads_per_grid.x/threads, D, tid, threads, maxima);
        \\} else if (ROTATE) {
        \\  const uint off = thread_position_in_grid.y * threads_per_grid.x + i;
        \\  float4 v = float4(reinterpret_cast<const device bfloat4*>(x)[off]);
        \\  float4 c = sc * precise::tanh(v / sc);
        \\  bfloat4 raw = bfloat4(select(c*c, float4(0.f), c < 0.f));
        \\  reinterpret_cast<device bfloat4*>(out)[off] = rotate_bf16(raw, i*4, thread_index_in_simdgroup);
        \\} else {
        \\  const float c = sc * precise::tanh(float(x[i]) / sc);
        \\  out[i] = bfloat16_t(c < 0.0f ? 0.0f : c*c);
        \\}
    ;
    pub const specs: []const custom.KernelSpec = &.{
        .{
            .header = producer_header,
            .name = "sushi_m5_relu2",
            .source = activation_source,
            .inputs = &.{input("x", .bfloat16)},
            .outputs = &producer_out,
            .params = &.{ producer_type, .{ .name = "D", .kind = .fc_int, .default_int = 0 }, .{ .name = "ROTATE", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) } },
        },
        .{
            .name = "sushi_m5_split_qkv",
            .inputs = &.{input("x", .bfloat16)},
            .outputs = &.{ output("q", .bfloat16), output("k", .bfloat16), output("v", .bfloat16) },
            .params = &.{.{ .name = "Q4", .kind = .fc_int }},
            .source =
            \\const uint c = thread_position_in_grid.x;
            \\const size_t t = thread_position_in_grid.y;
            \\const ushort4 value = reinterpret_cast<const device ushort4*>(x)[t*(Q4+128)+c];
            \\if (c < uint(Q4)) reinterpret_cast<device ushort4*>(q)[t*Q4+c] = value;
            \\else if (c < uint(Q4)+64) reinterpret_cast<device ushort4*>(k)[t*64+c-Q4] = value;
            \\else reinterpret_cast<device ushort4*>(v)[t*64+c-Q4-64] = value;
            ,
        },
        .{
            .name = "sushi_m5_linear_rows",
            .source = linear_rows_source,
            .inputs = &.{ input("x", .bfloat16), input("w", .bfloat16) },
            .outputs = &.{output("out", .bfloat16)},
            .params = &.{.{ .name = "ROWS", .kind = .fc_int }},
        },
        .{
            .name = "sushi_m5_mxfp8_rows",
            .source = mxfp8_rows_source,
            .inputs = &.{ input("x", .bfloat16), input("w", .uint8), input("scales", .uint8) },
            .outputs = &.{output("out", .bfloat16)},
            .params = &.{.{ .name = "ROWS", .kind = .fc_int }},
        },
        .{
            .name = "sushi_m5_linear_rows6",
            .source = linear_rows6_source,
            .inputs = &.{ input("x", .bfloat16), input("w0", .bfloat16), input("w1", .bfloat16), input("w2", .bfloat16), input("w3", .bfloat16), input("w4", .bfloat16), input("w5", .bfloat16) },
            .outputs = &.{ output("o0", .bfloat16), output("o1", .bfloat16), output("o2", .bfloat16), output("o3", .bfloat16), output("o4", .bfloat16), output("o5", .bfloat16) },
            .params = &.{.{ .name = "ROWS", .kind = .fc_int }},
        },
    };

    /// Rows `linearRows` takes in one launch.
    pub const rows_max: c_int = 8;
    /// Weight rows a SIMD group sums, and SIMD groups a threadgroup.
    pub const rows_tm: c_int = 4;
    pub const rows_nsg: c_int = 4;

    /// GPUs without NAX: decode and verify rows (1 to `rows_max`) read a weight once, where the
    /// stock product drops from its one-row GEMV to a tiled GEMM. Each lane sums fixed columns of a
    /// weight row in FP32, so a row's bits do not depend on how many rows share the launch.
    const rows_constants =
        \\using B4 = metal::vec<bfloat16_t, 4>;
    ++ std.fmt.comptimePrint("constexpr int MAX_ROWS = {d};\nconstexpr int TM = {d};\nconstexpr int NSG = {d};\n", .{ rows_max, rows_tm, rows_nsg }) ++
        \\const int K = x_shape[1];
        \\const uint lane = thread_index_in_simdgroup;
        \\
    ;
    const rows_prologue = rows_constants ++
        \\const int N = w_shape[0];
        \\const int n0 = (int(threadgroup_position_in_grid.x) * NSG + int(simdgroup_index_in_threadgroup)) * TM;
    ++ "\n" ++ rows_sums;

    const rows_sums =
        \\if (n0 >= N) return;
        \\float acc[MAX_ROWS][TM];
        \\#pragma clang loop unroll(full)
        \\for (int t = 0; t < MAX_ROWS; ++t)
        \\  #pragma clang loop unroll(full)
        \\  for (int m = 0; m < TM; ++m) acc[t][m] = 0.0f;
        \\for (int c = int(lane) * 8; c < K; c += 256) {
        \\  float4 xa[MAX_ROWS], xb[MAX_ROWS];
        \\  #pragma clang loop unroll(full)
        \\  for (int t = 0; t < MAX_ROWS; ++t) {
        \\    if (t >= ROWS) break;
        \\    const device bfloat16_t* xr = x + size_t(t) * size_t(K) + size_t(c);
        \\    xa[t] = float4(*(const device B4*)xr);
        \\    xb[t] = float4(*(const device B4*)(xr + 4));
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (int m = 0; m < TM; ++m) {
        \\    const size_t row = size_t(metal::min(n0 + m, N - 1));
    ;

    const rows_epilogue =
        \\    #pragma clang loop unroll(full)
        \\    for (int t = 0; t < MAX_ROWS; ++t) {
        \\      if (t >= ROWS) break;
        \\      float s = acc[t][m];
        \\      s = metal::fma(wa.x, xa[t].x, s);
        \\      s = metal::fma(wa.y, xa[t].y, s);
        \\      s = metal::fma(wa.z, xa[t].z, s);
        \\      s = metal::fma(wa.w, xa[t].w, s);
        \\      s = metal::fma(wb.x, xb[t].x, s);
        \\      s = metal::fma(wb.y, xb[t].y, s);
        \\      s = metal::fma(wb.z, xb[t].z, s);
        \\      s = metal::fma(wb.w, xb[t].w, s);
        \\      acc[t][m] = s;
        \\    }
        \\  }
        \\}
        \\#pragma clang loop unroll(full)
        \\for (int t = 0; t < MAX_ROWS; ++t) {
        \\  if (t >= ROWS) break;
        \\  #pragma clang loop unroll(full)
        \\  for (int m = 0; m < TM; ++m) {
        \\    const float s = metal::simd_sum(acc[t][m]);
        \\    if (lane == 0u && n0 + m < N) out[size_t(t) * size_t(N) + size_t(n0 + m)] = OutT(s);
        \\  }
        \\}
    ;

    const bf16_rows_body = rows_prologue ++
        \\    const float4 wa = float4(*(const device B4*)(w + row * size_t(K) + c));
        \\    const float4 wb = float4(*(const device B4*)(w + row * size_t(K) + c + 4));
    ++ "\n" ++ rows_epilogue;
    pub const linear_rows_source = "using OutT = bfloat16_t;\n" ++ bf16_rows_body;

    /// Weights `w0..w5` in one launch: the threadgroups run over their row tiles in turn, each row summed as
    /// `linear_rows_source` sums it, so every output keeps the bits its own launch gives.
    pub const projections_max = 6;
    pub const linear_rows6_source = blk: {
        var pick: []const u8 = "int tile = int(threadgroup_position_in_grid.x);\n" ++
            "const device bfloat16_t* w = w0;\ndevice bfloat16_t* out = o0;\nint N = w0_shape[0];\n";
        for (1..projections_max) |i| pick = pick ++ std.fmt.comptimePrint(
            "if (tile >= (N + TM * NSG - 1) / (TM * NSG)) {{ tile -= (N + TM * NSG - 1) / (TM * NSG); w = w{d}; out = o{d}; N = w{d}_shape[0]; }}\n",
            .{ i, i, i },
        );
        break :blk "using OutT = bfloat16_t;\n" ++ rows_constants ++ pick ++
            "const int n0 = (tile * NSG + int(simdgroup_index_in_threadgroup)) * TM;\n" ++ rows_sums ++
            \\    const float4 wa = float4(*(const device B4*)(w + row * size_t(K) + c));
            \\    const float4 wb = float4(*(const device B4*)(w + row * size_t(K) + c + 4));
        ++ "\n" ++ rows_epilogue;
    };
    /// The same sums kept FP32 (the LM head's logits).
    pub const linear_rows_f32_source = "using OutT = float;\n" ++ bf16_rows_body;

    /// E4M3 codes with one E8M0 exponent per 32 columns, each weight decoded to its exact value
    /// (`code * 2^(s - 127)`) before the same FP32 sums.
    pub const mxfp8_rows_source = "using OutT = bfloat16_t;\n" ++ rows_prologue ++
        \\    const uint2 q = *(const device uint2*)(w + row * size_t(K) + c);
        \\    const uchar e = scales[row * size_t(K / 32) + size_t(c / 32)];
        \\    const float sc = (e == 255u) ? NAN : as_type<float>(e ? uint(e) << 23 : 0x00400000u);
        \\    const ushort4 lo = ushort4(q.x, q.x >> 8, q.x >> 16, q.x >> 24) & ushort4(0xff);
        \\    const ushort4 hi = ushort4(q.y, q.y >> 8, q.y >> 16, q.y >> 24) & ushort4(0xff);
        \\    const float max_bf16 = as_type<float>(0x7f7f0000u);
        \\    const float4 ua = select(float4(as_type<half4>(((lo & ushort4(0x7f)) << 7) | ((lo & ushort4(0x80)) << 8))) * 256.0f, float4(NAN), (lo & ushort4(0x7f)) == ushort4(0x7f));
        \\    const float4 ub = select(float4(as_type<half4>(((hi & ushort4(0x7f)) << 7) | ((hi & ushort4(0x80)) << 8))) * 256.0f, float4(NAN), (hi & ushort4(0x7f)) == ushort4(0x7f));
        \\    const float4 pa = ua * sc;
        \\    const float4 pb = ub * sc;
        \\    const float4 wa = select(clamp(pa, float4(-max_bf16), float4(max_bf16)), pa, isnan(pa));
        \\    const float4 wb = select(clamp(pb, float4(-max_bf16), float4(max_bf16)), pb, isnan(pb));
    ++ "\n" ++ rows_epilogue;
};

pub const lossless = struct {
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
        \\    while(lo<hi){
        \\        uint mid=lo+((hi-lo)>>1);
        \\        if(esc_idx[mid]<idx) lo=mid+1; else hi=mid;
        \\    }
        \\    return esc_val[lo];
        \\}
        \\#define M5_SCALE(r,k) m5_decode_ue8m0_scale_hoisted(meta,(r)*blocks+(k),padding,origin,raw,codes,esc_idx,esc_val)
        \\inline float m5_scale(uchar v){
        \\    return (v==255u)?NAN:as_type<float>(v?uint(v)<<23:0x00400000u);
        \\}
    ;
    pub const scale_header = decoder_header ++ "\n" ++ fp4_header;
    pub const fp4_header =
        \\constant float m5_fp4[16]={0,0.5,1,1.5,2,3,4,6,-0.0,-0.5,-1,-1.5,-2,-3,-4,-6};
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
            \\            sum+=float2(m5_fp4[pair.x&15],m5_fp4[pair.y&15])*sw*act.x;
            \\            sum+=float2(m5_fp4[pair.x>>4],m5_fp4[pair.y>>4])*sw*act.y;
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
        \\for(uint i=0;i<t && i<count;i++) rank+=uint(keys[i]==e);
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
        \\uint e=ids[slot],ns=1;
        \\uint4 slots=uint4(slot);
        \\constexpr uint width=1;
    ++ "\n" ++ projection_body;

    const grouped_source =
        \\uint g=6*threadgroup_position_in_grid.y,ns=groups[g+1];
        \\if(!ns) return;
        \\uint e=groups[g];
        \\// groupSmall compacts at most 512 routes.
        \\ushort4 slots=ushort4(uint4(groups[g+2],groups[g+3],groups[g+4],groups[g+5]));
        \\constexpr uint width=4;
    ++ "\n" ++ projection_body;

    const projection_body =
        \\uint lane=thread_index_in_simdgroup,tile=8*threadgroup_position_in_grid.x;
        \\uint N=FUSE_ACT?expert_h[e]:uint(L),K=FUSE_ACT?uint(L):expert_h[e],blocks=K/32;
        \\if(tile>=N) return;
        \\// Both projections share each activation load across two rows per half SIMD.
        \\uint lanes=16;
        \\uint col=tile+2*((32/lanes)*simdgroup_index_in_threadgroup+lane/lanes);
        \\using X4 = metal::vec<metal::remove_const_t<metal::remove_addrspace_t<metal::remove_reference_t<decltype(x[0])>>>,4>;
        \\size_t bank=size_t(offs16[e])*16;
        \\M5Meta meta=M5_META;
        \\const device uchar *scale_ptr=(meta.mode?codes:raw)+meta.base;
        \\meta.base=0;
        \\uint row_c[2]={min(col,N-1),min(col+1,N-1)};
        \\uint pad_c[2]={meta.mode==2?row_c[0]*((4-blocks%4)%4):0u,meta.mode==2?row_c[1]*((4-blocks%4)%4):0u};
        \\uint orig_c[2]={meta.mode==2?uint(row_base[meta.roff+row_c[0]]):0u,meta.mode==2?uint(row_base[meta.roff+row_c[1]]):0u};
        \\size_t act_off[width];
        \\#pragma unroll
        \\for(uint s=0;s<width;s++)
        \\    act_off[s]=s<ns?(FUSE_ACT?size_t(slots[s]/uint(TOPK))*K:size_t(slots[s])*uint(PITCH)):0;
        \\const device uint4 *wb=reinterpret_cast<const device uint4*>(w+bank);
        \\float2 sum[width]={};
        \\#pragma clang loop unroll(disable)
        \\for(uint b=lane%lanes;b<blocks;b+=lanes){
        \\    uint4 words[2];
        \\    float sw[2];
        \\    #pragma unroll
        \\    for(uint c=0;c<2;c++){
        \\        uint row=row_c[c];
        \\        words[c]=wb[row*blocks+b];
        \\        sw[c]=m5_scale(!meta.mode?scale_ptr[size_t(row)*blocks+b]:m5_decode_ue8m0_scale_hoisted(meta,row*blocks+b,pad_c[c],orig_c[c],scale_ptr,scale_ptr,esc_idx,esc_val));
        \\    }
        \\    #pragma clang loop unroll(disable)
        \\    for(uint j=0;j<4;j++){
        \\        float4 lo[2],hi[2];
        \\        #pragma unroll
        \\        for(uint c=0;c<2;c++){
        \\            uint v=words[c].x;
        \\            words[c]=words[c].yzwx;
        \\            #pragma unroll
        \\            for(uint i=0;i<4;i++){
        \\                lo[c][i]=m5_fp4[(v>>(4*i))&15];
        \\                hi[c][i]=m5_fp4[(v>>(16+4*i))&15];
        \\            }
        \\        }
        \\        #pragma unroll
        \\        for(uint s=0;s<width;s++) if(s<ns){
        \\            const device X4 *act=reinterpret_cast<const device X4*>(x+act_off[s])+8*b+2*j;
        \\            float4 a=float4(act[0]),d=float4(act[1]);
        \\            #pragma unroll
        \\            for(uint c=0;c<2;c++)
        \\                sum[s][c]=fma(dot(lo[c],a)+dot(hi[c],d),sw[c],sum[s][c]);
        \\        }
        \\    }
        \\}
        \\#pragma unroll
        \\for(uint s=0;s<width;s++) if(s<ns){
        \\    float2 y=sum[s];
        \\    #pragma unroll
        \\    for(ushort i=8;i;i>>=1) y+=simd_shuffle_xor(y,i);
        \\    size_t dst=size_t(slots[s])*(FUSE_ACT?uint(PITCH):N);
        \\    if(lane%lanes==0){
        \\        #pragma unroll
        \\        for(uint c=0;c<2;c++) if(col+c<N)
        \\            out[dst+col+c]=FUSE_ACT?m5_act(y[c],as_type<float>(CLAMP)):y[c];
        \\    }
        \\}
    ;

    pub const quant_source =
        \\uint i=thread_position_in_grid.x;
        \\float v=float(x[i]);
        \\float sx=precise::divide(simd_max(abs(v)),127.0f);
        \\q[i]=sx==0 ? 0 : int8_t(rint(clamp(precise::divide(v,sx),-127.0f,127.0f)));
        \\if(thread_index_in_simdgroup==0) scales[i/32]=sx;
    ;

    // One histogram per batch. A flattened slot encodes both token and rank.
    // Only bucket placement uses atomics. Both projections reuse the same permutation.
    pub const sort_source =
        \\threadgroup atomic_uint cursor[512];
        \\threadgroup uint2 totals[17];
        \\uint e=thread_index_in_threadgroup, lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint count=uint(ids_shape[0])*uint(ids_shape[1]);
        \\uint capacity=min(count,(count+63)/64+uint(EXPERTS)-1);
        \\atomic_store_explicit(cursor+e,0u,memory_order_relaxed);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=e;i<count;i+=512)
        \\    atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\uint n=atomic_load_explicit(cursor+e,memory_order_relaxed);
        \\uint2 size=uint2(n,(n+63)/64);
        \\uint2 base=simd_prefix_exclusive_sum(size);
        \\if(lane==31) totals[sg]=base+size;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=0;i<sg;i++) base+=totals[i];
        \\atomic_store_explicit(cursor+e,base.x,memory_order_relaxed);
        \\for(uint j=0;j<size.y;j++){
        \\    uint i=3*(base.y+j);
        \\    windows[i]=e;
        \\    windows[i+1]=base.x+64*j;
        \\    windows[i+2]=min(64u,n-64*j);
        \\}
        \\if(e==511) totals[16]=base+size;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(e+totals[16].y<capacity) windows[3*(e+totals[16].y)+2]=0;
        \\for(uint i=e;i<count;i+=512){
        \\    uint pos=atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
        \\    slots[pos]=i;
        \\}
    ;

    const nax_header = decoder_header ++ "\n" ++
        \\using namespace mpp::tensor_ops;
        \\constant int8_t MXFP4_I8_LUT[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        \\inline uint unpack4(ushort v){
        \\    return as_type<uint>(char4(MXFP4_I8_LUT[v&15],MXFP4_I8_LUT[(v>>4)&15],
        \\                               MXFP4_I8_LUT[(v>>8)&15],MXFP4_I8_LUT[v>>12]));
        \\}
        \\inline float4 weight_scale(uchar4 e){
        \\    return as_type<float4>(select(uint4(e)<<23,uint4(0x00400000u),uint4(e)==0));
        \\}
        \\inline float4 relu2(float4 v,float limit){
        \\    float4 c=limit*precise::tanh(float4(bfloat4(v))/limit);
        \\    float4 r=max(float4(bfloat4(c)),0.0f);
        \\    return float4(bfloat4(r*r));
        \\}
    ;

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
        \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint ox=((lane&1)+((lane>>2)&2))*4, oy=((lane>>1)&3)+((lane>>2)&4);
        \\uint tile=threadgroup_position_in_grid.x*64, col=(sg&1)*32+ox;
        \\uint m=(sg>>1)*16, row=m+oy;
        \\if(tile>=N) return;
        \\// Gather the sixteen source rows once per SIMD group.
        \\uint route=start+min(m+(lane&15),live-1);
        \\if(FUSE_ACT) route=slots[route]/uint(TOPK);
        \\uint a0=simd_shuffle(route,oy), a1=simd_shuffle(route,oy+8);
        \\const device uchar *bank=w+size_t(simd_broadcast_first(offs16[e]))*16;
        \\alignas(8) threadgroup uint2 bT_tg[2][2][8][2][16];
        \\alignas(4) threadgroup uchar exps[2][2][64];
        \\constexpr auto desc=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
        \\matmul2d<desc,execution_simdgroup> op;
        \\float4 acc[4]={};
        \\M5Meta meta=M5_META;
        \\const device uchar *scales=(meta.mode?codes:raw)+simd_broadcast_first(meta.base);
        \\meta.base=0;
        \\meta.roff=simd_broadcast_first(meta.roff);
        \\meta.lo=simd_broadcast_first(meta.lo);
        \\meta.hi=simd_broadcast_first(meta.hi);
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
        \\        auto left=op.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        auto right=op.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        auto c=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,metal::remove_addrspace_t<decltype(right)>,int32_t>();
        \\        thread uint *ap=(thread uint*)&left, *bp=(thread uint*)&right;
        \\        const device int8_t *x0=x+size_t(a0)*stride+(k+t)*32+ox;
        \\        const device int8_t *x1=x+size_t(a1)*stride+(k+t)*32+ox;
        \\        ap[0]=*(const device uint*)x0; ap[1]=*(const device uint*)x1;
        \\        ap[2]=*(const device uint*)(x0+16); ap[3]=*(const device uint*)(x1+16);
        \\        float s0=0.5f*xs[size_t(a0)*(stride/32)+k+t], s1=0.5f*xs[size_t(a1)*(stride/32)+k+t];
        \\        #pragma clang loop unroll(full)
        \\        for(uint h=0;h<8;h++) bp[h]=bT_tg[buf][t][(h&4)+(sg&1)*2+((h>>1)&1)][h&1][lane>>1][lane&1];
        \\        op.run(left,right,c);
        \\        #pragma clang loop unroll(full)
        \\        for(uint j=0;j<2;j++){
        \\            float4 sw=weight_scale(*(threadgroup uchar4*)(exps[buf][t]+col+16*j));
        \\            #pragma clang loop unroll(full)
        \\            for(uint i=0;i<4;i++){
        \\                acc[2*j][i]=fma(float(c[8*j+i]),s0*sw[i],acc[2*j][i]);
        \\                acc[2*j+1][i]=fma(float(c[8*j+4+i]),s1*sw[i],acc[2*j+1][i]);
        \\            }
        \\        }
        \\    }
        \\}
        \\if(m>=live || tile+(sg&1)*32>=N) return;
        \\#pragma clang loop unroll(full)
        \\for(uint j=0;j<2;j++){
        \\    uint r=row+j*8;
        \\    float4 lo=acc[j], hi=acc[j+2];
        \\    if(FUSE_ACT){
        \\        lo=relu2(lo,as_type<float>(CLAMP));
        \\        hi=relu2(hi,as_type<float>(CLAMP));
        \\        float4 v=max(lo,hi);
        \\        float peak=max(max(v.x,v.y),max(v.z,v.w));
        \\        peak=max(peak,simd_shuffle_xor(peak,1));
        \\        peak=max(peak,simd_shuffle_xor(peak,8));
        \\        float sx=precise::divide(peak,127.0f);
        \\        if(r<live){
        \\            size_t off=size_t(start+r)*uint(PITCH)+tile+col;
        \\            if(ox==0) qs[off/32]=sx;
        \\            *(device char4*)(q+off)=sx==0?char4(0):char4(rint(min(precise::divide(lo,float4(sx)),127.0f)));
        \\            *(device char4*)(q+off+16)=sx==0?char4(0):char4(rint(min(precise::divide(hi,float4(sx)),127.0f)));
        \\        }
        \\    }else if(r<live){
        \\        size_t off=size_t(slots[start+r])*N+tile+col;
        \\        *(device float4*)(pairs+off)=lo;
        \\        *(device float4*)(pairs+off+16)=hi;
        \\    }
        \\}
    ;

    pub const mix_source =
        \\uint i=thread_position_in_grid.x, n=pairs_shape[1], t=i/n;
        \\float sum=0;
        \\for(uint k=0;k<uint(TOPK);k++) sum=fma(weights[t*uint(TOPK)+k],pairs[size_t(t*uint(TOPK)+k)*n+i%n],sum);
        \\out[i]=sum;
    ;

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
        \\size_t a0=FUSE_ACT?size_t(slots[r0]/uint(TOPK))*K:size_t(r0)*uint(PITCH);
        \\size_t a1=FUSE_ACT?size_t(slots[r1]/uint(TOPK))*K:size_t(r1)*uint(PITCH);
        \\bool has_m1=(m0+8)<live;
        \\const device uchar *bank=w+size_t(simd_broadcast_first(offs16[e]))*16;
        \\constexpr uint W_STRIDE=40;
        \\alignas(16) threadgroup half w_tg[64][W_STRIDE];
        \\alignas(8) threadgroup float sw_tg[64];
        \\M5Meta meta=M5_META;
        \\const device uchar *scale_ptr=(meta.mode?codes:raw)+simd_broadcast_first(meta.base);
        \\meta.base=0;
        \\meta.roff=simd_broadcast_first(meta.roff);
        \\meta.lo=simd_broadcast_first(meta.lo);
        \\meta.hi=simd_broadcast_first(meta.hi);
        \\uint wr_l=tid>>2,w_chunk=tid&3,wr_w=tile+wr_l;
        \\uint wr_s=tile+tid;
        \\uint padding=meta.mode==2?wr_s*((4-blocks%4)%4):0;
        \\uint origin=tid<64 && blocks && meta.mode==2 && wr_s<N?row_base[meta.roff+wr_s]:0;
        \\const device uint *w_ptr=reinterpret_cast<const device uint*>(bank+size_t(wr_w)*(K/2)+w_chunk*4);
        \\uint col_k=w_chunk*8;
        \\uint cur_word=0u;
        \\float cur_sw=0.0f;
        \\if(blocks>0){
        \\    if(wr_w<N) cur_word=w_ptr[0];
        \\    if(tid<64 && wr_s<N)
        \\        cur_sw=m5_scale(!meta.mode?scale_ptr[size_t(wr_s)*blocks]:m5_decode_ue8m0_scale_hoisted(meta,wr_s*blocks,padding,origin,scale_ptr,scale_ptr,esc_idx,esc_val));
        \\}
        \\float2 acc0[4]={},acc1[4]={};
        \\for(uint k=0;k<blocks;k++){
        \\    half4 h0=half4(half(m5_fp4[cur_word&15]),half(m5_fp4[(cur_word>>4)&15]),half(m5_fp4[(cur_word>>8)&15]),half(m5_fp4[(cur_word>>12)&15]));
        \\    half4 h1=half4(half(m5_fp4[(cur_word>>16)&15]),half(m5_fp4[(cur_word>>20)&15]),half(m5_fp4[(cur_word>>24)&15]),half(m5_fp4[(cur_word>>28)&15]));
        \\    *reinterpret_cast<threadgroup half4*>(&w_tg[wr_l][col_k])=h0;
        \\    *reinterpret_cast<threadgroup half4*>(&w_tg[wr_l][col_k+4])=h1;
        \\    if(tid<64) sw_tg[tid]=cur_sw;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if(k+1<blocks){
        \\        if(wr_w<N) cur_word=w_ptr[(k+1)*4];
        \\        if(tid<64 && wr_s<N)
        \\            cur_sw=m5_scale(!meta.mode?scale_ptr[size_t(wr_s)*blocks+k+1]:m5_decode_ue8m0_scale_hoisted(meta,wr_s*blocks+k+1,padding,origin,scale_ptr,scale_ptr,esc_idx,esc_val));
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
        \\            float2 xv0=clamp(*reinterpret_cast<const device float2*>(x+a0+k*32+8*u+j),float2(-65504.0f),float2(65504.0f));
        \\            simdgroup_matrix<half,8,8> left0,left1;
        \\            left0.thread_elements()[0]=half(xv0.x);
        \\            left0.thread_elements()[1]=half(xv0.y);
        \\            if(has_m1){
        \\                float2 xv1=clamp(*reinterpret_cast<const device float2*>(x+a1+k*32+8*u+j),float2(-65504.0f),float2(65504.0f));
        \\                left1.thread_elements()[0]=half(xv1.x);
        \\                left1.thread_elements()[1]=half(xv1.y);
        \\            }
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
        \\    if(m0+i<live){
        \\        size_t dst0=FUSE_ACT?size_t(r0)*uint(PITCH):size_t(slots[r0])*N;
        \\        #pragma clang loop unroll(full)
        \\        for(uint v=0;v<4;v++){
        \\            #pragma clang loop unroll(full)
        \\            for(uint t=0;t<2;t++){
        \\                uint col=tile+n_off+8*v+j+t;
        \\                if(col<N){
        \\                    float y=acc0[v][t];
        \\                    out[dst0+col]=FUSE_ACT?m5_act(y,as_type<float>(CLAMP)):y;
        \\                }
        \\            }
        \\        }
        \\    }
        \\    if(m0+8+i<live){
        \\        size_t dst1=FUSE_ACT?size_t(r1)*uint(PITCH):size_t(slots[r1])*N;
        \\        #pragma clang loop unroll(full)
        \\        for(uint v=0;v<4;v++){
        \\            #pragma clang loop unroll(full)
        \\            for(uint t=0;t<2;t++){
        \\                uint col=tile+n_off+8*v+j+t;
        \\                if(col<N){
        \\                    float y=acc1[v][t];
        \\                    out[dst1+col]=FUSE_ACT?m5_act(y,as_type<float>(CLAMP)):y;
        \\                }
        \\            }
        \\        }
        \\    }
        \\}
    ;



    pub const bank_inputs = [_]custom.InputSlot{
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
    const decode_params = params ++ &[_]custom.ParamSpec{.{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }};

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
        .{
            .name = "m5_mxfp4_ragged_quant_act_i8",
            .source = quant_source,
            .inputs = &.{.{ .name = "x", .ty = .{ .param = "X" } }},
            .outputs = &.{ output("q", .int8), output("scales", .float32) },
            .params = &.{.{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }},
        },
        .{
            .name = "m5_mxfp4_ragged_sort_routes",
            .source = sort_source,
            .inputs = &.{input("ids", .uint32)},
            .outputs = &.{ output("slots", .uint32), output("windows", .uint32) },
            .params = &.{.{ .name = "EXPERTS", .kind = .fc_int }},
        },
        .{
            .name = "m5_mxfp4_ragged_mix",
            .source = mix_source,
            .inputs = &.{ input("pairs", .float32), input("weights", .float32) },
            .outputs = &.{output("out", .float32)},
            .params = &.{.{ .name = "TOPK", .kind = .fc_int }},
        },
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
};

pub const shortlist = struct {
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
    const scalar = [_]custom.KernelSpec{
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

    const build_g1: custom.KernelSpec = .{
        .name = "sushi_m5_build_coarse2_g1",
        .inputs = &.{ input("w", .int32), input("sc", .float32) },
        .outputs = scalar[0].outputs,
        .params = &.{.{ .name = "G", .kind = .fc_int }},
        .header = fast6_msl.G1_HEADER,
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
    const build_bf16: custom.KernelSpec = .{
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
    const bf16_rerank: custom.KernelSpec = .{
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

    pub const specs = scalar ++ [_]custom.KernelSpec{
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
            \\            ((threadgroup uint*)signs[r])[j]=s;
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
            \\const device uint4* W=(const device uint4*)codes;
            \\for(uint v=b+sg*stride;v<uint(codes_shape[0]);v+=4*stride){
            \\    uint totals[CAP]={};
            \\    for(uint j=l;j<k;j+=32){
            \\        uint4 a=W[v*k+j];
            \\        #pragma unroll
            \\        for(uint r=0;r<CAP;r++) if(r<rows){
            \\            uint4 z=~(a^signs[r][j]);
            \\            uint4 c=popcount(z)+popcount(z&high[r][j]);
            \\            totals[r]+=c.x+c.y+c.z+c.w;
            \\        }
            \\    }
            \\    float scale=float(scales[v]);
            \\    #pragma unroll
            \\    for(uint r=0;r<CAP;r++) if(r<rows){
            \\        float score=float(2*int(simd_sum(totals[r]))-bias[r])*scale;
            \\        if(score>best[r]){best[r]=score;id[r]=v;}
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
};

pub const wide_res = struct {
    pub const write_source =
        \\const uint i = thread_position_in_grid.x;
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint d = uint(D);
        \\const float mf = as_type<float>(MAX_FORGET);
        \\float w0 = 0.f, w1 = 0.f, w2 = 0.f, r0 = 0.f, r1 = 0.f, r2 = 0.f;
        \\if (lane == 0u) {
        \\  w0 = 2.f / (1.f + metal::precise::exp(-wr[0]));
        \\  w1 = 2.f / (1.f + metal::precise::exp(-wr[1]));
        \\  w2 = 2.f / (1.f + metal::precise::exp(-wr[2]));
        \\  r0 = fma(-mf, 1.f / (1.f + metal::precise::exp(ret[0])), 1.f);
        \\  r1 = fma(-mf, 1.f / (1.f + metal::precise::exp(ret[1])), 1.f);
        \\  r2 = fma(-mf, 1.f / (1.f + metal::precise::exp(ret[2])), 1.f);
        \\}
        \\w0 = metal::simd_broadcast(w0, ushort(0));
        \\w1 = metal::simd_broadcast(w1, ushort(0));
        \\w2 = metal::simd_broadcast(w2, ushort(0));
        \\r0 = metal::simd_broadcast(r0, ushort(0));
        \\r1 = metal::simd_broadcast(r1, ushort(0));
        \\r2 = metal::simd_broadcast(r2, ushort(0));
        \\if ((D & 3) == 0) {
        \\  const uint d4 = d >> 2;
        \\  const uint row = i / d4;
        \\  const uint col = i - row * d4;
        \\  const size_t base4 = size_t(row) * (3u * size_t(d4)) + col;
        \\  float4 u = float4(reinterpret_cast<const device bfloat4*>(update)[i]);
        \\  if (EXTRA) u += float4(reinterpret_cast<const device bfloat4*>(extra)[i]);
        \\  const device float4* s4_in = reinterpret_cast<const device float4*>(streams);
        \\  device float4* s4 = reinterpret_cast<device float4*>(streams);
        \\  const float4 v0 = s4_in[base4];
        \\  const float4 v1 = s4_in[base4 + size_t(d4)];
        \\  const float4 v2 = s4_in[base4 + 2u * size_t(d4)];
        \\  s4[base4] = fma(u, float4(w0), v0 * float4(r0));
        \\  s4[base4 + size_t(d4)] = fma(u, float4(w1), v1 * float4(r1));
        \\  s4[base4 + 2u * size_t(d4)] = fma(u, float4(w2), v2 * float4(r2));
        \\} else {
        \\  const uint row = i / d;
        \\  const uint col = i - row * d;
        \\  const size_t base = size_t(row) * (3u * size_t(d)) + col;
        \\  float u = float(update[i]);
        \\  if (EXTRA) u += float(extra[i]);
        \\  const float v0 = streams[base];
        \\  const float v1 = streams[base + size_t(d)];
        \\  const float v2 = streams[base + 2u * size_t(d)];
        \\  streams[base] = fma(u, w0, v0 * r0);
        \\  streams[base + size_t(d)] = fma(u, w1, v1 * r1);
        \\  streams[base + 2u * size_t(d)] = fma(u, w2, v2 * r2);
        \\}
    ;

    // Both readers share the same FP32 stream loads and round each mixed activation to BF16 before RMSNorm.
    // Dual reads overlap both norm loads with the mix. The shape check bounds all
    // element offsets to 32 bits, keeping the extra live weights below the next register tier.
    pub const read_source =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const size_t row = size_t(threadgroup_position_in_grid.x);
        \\const size_t d = size_t(D);
        \\threadgroup float2 partial[32];
        \\float2 g0 = float2(0.f), g1 = float2(0.f), g2 = float2(0.f);
        \\if (lane == 0u) {
        \\  g0.x = 1.f / (1.f + metal::precise::exp(-logits[0]));
        \\  g1.x = 1.f / (1.f + metal::precise::exp(-logits[1]));
        \\  g2.x = 1.f / (1.f + metal::precise::exp(-logits[2]));
        \\  if (DUAL) {
        \\    g0.y = 1.f / (1.f + metal::precise::exp(-logits2[0]));
        \\    g1.y = 1.f / (1.f + metal::precise::exp(-logits2[1]));
        \\    g2.y = 1.f / (1.f + metal::precise::exp(-logits2[2]));
        \\  }
        \\}
        \\float2 g[3] = {
        \\  metal::simd_broadcast(g0, ushort(0)),
        \\  metal::simd_broadcast(g1, ushort(0)),
        \\  metal::simd_broadcast(g2, ushort(0)),
        \\};
        \\const uint threads = ((D & 3) == 0) ? (D <= 1024 ? 256u : (D <= 2048 ? 512u : 768u)) : (D > 4096 ? 512u : 256u);
        \\constexpr bool quant = sizeof(*out) == 1;
        \\float4 rot[4] = {};
        \\threadgroup float maxima[32];
        \\if (quant && row >= uint(streams_shape[0])) {
        \\  device char* bytes = (device char*)out;
        \\  for (uint i=tid; i<d/4; i+=threads) ((device char4*)bytes)[row*(d/4)+i] = char4(0);
        \\  if (!tid) ((device float*)(bytes + (threads_per_grid.x/threads)*d))[row] = 0.f;
        \\  return;
        \\}
        \\const size_t d4 = d / 4;
        \\bfloat4 mixed_x[4], mixed_y[4], wx[4], wy[4];
        \\bfloat2 mixed[16];
        \\float2 ss = float2(0.f);
        \\if ((D & 3) == 0) {
        \\  const device float4* s4 = reinterpret_cast<const device float4*>(streams);
        \\  const uint d4_u = uint(d4);
        \\  const uint row_base4 = uint(3 * row) * d4_u;
        \\  if (d4_u <= threads) {
        \\    bfloat4 mx0 = bfloat4(bfloat16_t(0.f)), my0 = bfloat4(bfloat16_t(0.f)), w0 = bfloat4(bfloat16_t(0.f)), w1 = bfloat4(bfloat16_t(0.f));
        \\    if (tid < d4_u) {
        \\      w0 = reinterpret_cast<const device bfloat4*>(weight)[tid];
        \\      if (DUAL) w1 = reinterpret_cast<const device bfloat4*>(weight2)[tid];
        \\      const uint col = row_base4 + tid;
        \\      const float4 v0 = s4[col];
        \\      const float4 v1 = s4[col + d4_u];
        \\      const float4 v2 = s4[col + 2u * d4_u];
        \\      float4 mx = fma(float4(g[0].x), v0, float4(0.f));
        \\      mx = fma(float4(g[1].x), v1, mx);
        \\      mx = fma(float4(g[2].x), v2, mx);
        \\      mx0 = bfloat4(mx);
        \\      float4 fx = float4(mx0);
        \\      ss.x = dot(fx, fx);
        \\      if (DUAL) {
        \\        float4 my = fma(float4(g[0].y), v0, float4(0.f));
        \\        my = fma(float4(g[1].y), v1, my);
        \\        my = fma(float4(g[2].y), v2, my);
        \\        my0 = bfloat4(my);
        \\        float4 fy = float4(my0);
        \\        ss.y = dot(fy, fy);
        \\      }
        \\    }
        \\    ss = simd_sum(ss);
        \\    if (!lane) partial[sg] = ss;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    ss = simd_sum(lane < threads/32 ? partial[lane] : float2(0.f));
        \\    float2 inv = metal::precise::rsqrt(ss/float(D)+float2(as_type<float>(EPS),as_type<float>(EPS2)));
        \\    if (tid < d4_u) {
        \\      device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
        \\      const uint out_row = uint(row) * d4_u;
        \\      bfloat4 x = bfloat4(float4(mx0)*inv.x*float4(w0));
        \\      if (quant) rot[0] = rotate_f32(x, tid*4, lane);
        \\      else out4[out_row + tid] = ROTATE0 ? rotate_bf16(x, tid*4, lane) : x;
        \\      if (DUAL) {
        \\        const uint out_row2 = uint(row + size_t(streams_shape[0])) * d4_u;
        \\        bfloat4 y = bfloat4(float4(my0)*inv.y*float4(w1));
        \\        out4[out_row2 + tid] = ROTATE1 ? rotate_bf16(y, tid*4, lane) : y;
        \\      }
        \\    }
        \\    if (quant) store_a8(rot, (device char*)out, row, threads_per_grid.x/threads, D, tid, threads, maxima);
        \\    return;
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (uint j=0; j<4; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= d4_u) continue;
        \\    wx[j] = reinterpret_cast<const device bfloat4*>(weight)[i];
        \\    if (DUAL) wy[j] = reinterpret_cast<const device bfloat4*>(weight2)[i];
        \\    const uint col = row_base4 + i;
        \\    const float4 v0 = s4[col];
        \\    const float4 v1 = s4[col + d4_u];
        \\    const float4 v2 = s4[col + 2u * d4_u];
        \\    float4 mx = fma(float4(g[0].x), v0, float4(0.f));
        \\    mx = fma(float4(g[1].x), v1, mx);
        \\    mx = fma(float4(g[2].x), v2, mx);
        \\    mixed_x[j] = bfloat4(mx);
        \\    float4 fx = float4(mixed_x[j]);
        \\    ss.x += dot(fx,fx);
        \\    if (DUAL) {
        \\      float4 my = fma(float4(g[0].y), v0, float4(0.f));
        \\      my = fma(float4(g[1].y), v1, my);
        \\      my = fma(float4(g[2].y), v2, my);
        \\      mixed_y[j] = bfloat4(my);
        \\      float4 fy = float4(mixed_y[j]);
        \\      ss.y += dot(fy,fy);
        \\    }
        \\  }
        \\} else {
        \\  #pragma unroll
        \\  for (uint j=0; j<16; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= uint(D)) continue;
        \\    float2 m = float2(0.f);
        \\    for (uint s=0; s<3; ++s) m = fma(g[s],float2(streams[(3*row+s)*d+i]),m);
        \\    bfloat16_t bx = bfloat16_t(m.x);
        \\    bfloat16_t by = DUAL ? bfloat16_t(m.y) : bfloat16_t(0.f);
        \\    mixed[j] = bfloat2(bx,by);
        \\    float2 mf = float2(float(bx), float(by));
        \\    ss = fma(mf,mf,ss);
        \\  }
        \\}
        \\ss = simd_sum(ss);
        \\if (!lane) partial[sg] = ss;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\ss = simd_sum(lane < threads/32 ? partial[lane] : float2(0.f));
        \\float2 inv = metal::precise::rsqrt(ss/float(D)+float2(as_type<float>(EPS),as_type<float>(EPS2)));
        \\if ((D & 3) == 0) {
        \\  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
        \\  const uint d4_u = uint(d4);
        \\  const uint out_row = uint(row) * d4_u;
        \\  const uint out_row2 = DUAL ? uint(row + size_t(streams_shape[0])) * d4_u : 0u;
        \\  #pragma clang loop unroll(full)
        \\  for (uint j=0; j<4; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= d4_u) continue;
        \\    float4 w = float4(wx[j]);
        \\    bfloat4 x = bfloat4(float4(mixed_x[j])*inv.x*w);
        \\    if (quant) rot[j] = rotate_f32(x, i*4, lane);
        \\    else out4[out_row + i] = ROTATE0 ? rotate_bf16(x, i*4, lane) : x;
        \\    if (DUAL) {
        \\      float4 w2 = float4(wy[j]);
        \\      bfloat4 y = bfloat4(float4(mixed_y[j])*inv.y*w2);
        \\      out4[out_row2 + i] = ROTATE1 ? rotate_bf16(y, i*4, lane) : y;
        \\    }
        \\  }
        \\} else {
        \\  #pragma unroll
        \\  for (uint j=0; j<16; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= uint(D)) continue;
        \\    float2 y = float2(mixed[j]) * inv;
        \\    out[row*d+i] = bfloat16_t(y.x*float(weight[i]));
        \\    if (DUAL) out[(row+size_t(streams_shape[0]))*d+i] = bfloat16_t(y.y*float(weight2[i]));
        \\  }
        \\}
        \\if (quant) store_a8(rot, (device char*)out, row, threads_per_grid.x/threads, D, tid, threads, maxima);
    ;

    pub const specs = [_]custom.KernelSpec{
        .{ .name = "sushi_mistral5_wide_write", .source = write_source, .inputs = &.{
            .{ .name = "update", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "extra", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "wr", .ty = .{ .fixed = .float32 } },      .{ .name = "ret", .ty = .{ .fixed = .float32 } },
        }, .outputs = &.{.{ .name = "streams", .ty = .{ .fixed = .float32 } }}, .params = &.{
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "MAX_FORGET", .kind = .fc_int, .default_int = @bitCast(@as(f32, 0.1)) },
            .{ .name = "EXTRA", .kind = .fc_bool },
        } },
        .{ .header = mlp.producer_header, .name = "sushi_mistral5_wide_read", .source = read_source, .inputs = &.{
            .{ .name = "streams", .ty = .{ .fixed = .float32 } },  .{ .name = "logits", .ty = .{ .fixed = .float32 } },
            .{ .name = "weight", .ty = .{ .fixed = .bfloat16 } },  .{ .name = "logits2", .ty = .{ .fixed = .float32 } },
            .{ .name = "weight2", .ty = .{ .fixed = .bfloat16 } },
        }, .outputs = &mlp.producer_out, .params = &.{ mlp.producer_type, .{ .name = "ROTATE0", .kind = .fc_bool }, .{ .name = "ROTATE1", .kind = .fc_bool }, .{ .name = "D", .kind = .fc_int }, .{ .name = "EPS", .kind = .fc_int }, .{ .name = "EPS2", .kind = .fc_int }, .{ .name = "DUAL", .kind = .fc_bool } } },
    };
};

pub const gdp = struct {

    pub const conv_source =
        \\const size_t t0 = size_t(threadgroup_position_in_grid.y)*32;
        \\const size_t total = size_t(q_shape[0]);
        \\const size_t count = threadgroups_per_grid.y == 1 ? total : min(size_t(32),total-t0);
    ++ "\n" ++ conv_init ++ "\nfor (int t=0; size_t(t)<count; ++t) {\n" ++ conv_row ++ "\n" ++
        // Tile zero owns in-place history so the final tile cannot overwrite its inputs.
        \\if (t0 != 0) return;
        \\if (count < total)
        \\  for (uint r=0; r<3; ++r)
        \\    p[r] = float4(*reinterpret_cast<const device bfloat4*>(src+(total-3+r)*src_stride+src_col));
    ++ "\n" ++ conv_store;
    // Each SIMD group owns one Q/K vector or two V vectors.
    const conv_init =
        \\const uint c = thread_position_in_grid.x * 4;
        \\const uint q_dim = uint(HEADS) * 128u;
        \\const uint qk_dim = 4u * q_dim;
        \\const size_t ch = size_t(HEADS) * 704u;
        \\const uint k_dim = 3u * q_dim;
        \\const uint v_dim = uint(HEADS) * 192u;
        \\const device bfloat16_t* src = PACKED || c < q_dim ? q : (c < qk_dim ? k : v);
        \\const size_t src_stride = PACKED ? size_t(HEADS)*772u : c < q_dim ? q_dim : (c < qk_dim ? k_dim : v_dim);
        \\const size_t src_col = PACKED || c < q_dim ? c : (c < qk_dim ? c - q_dim : c - qk_dim);
        \\device float4* history = reinterpret_cast<device float4*>(hist);
        \\float4 p[3], w[4];
        \\for (uint r=0; r<3; ++r) p[r] = t0 != 0
        \\  ? float4(*reinterpret_cast<const device bfloat4*>(src+(t0-3+r)*src_stride+src_col))
        \\  : COLD ? float4(0.f) : history[(r*ch+c)/4];
        \\for (uint j=0; j<4; ++j) {
        \\  float4 taps = float4(reinterpret_cast<const device bfloat4*>(filter)[c+j]);
        \\  for (uint r=0; r<4; ++r) w[r][j] = taps[r];
        \\}
    ;
    const conv_row =
        \\  const size_t row_in = (t0+t)*src_stride + src_col;
        \\  float4 x = float4(*reinterpret_cast<const device bfloat4*>(src+row_in));
        \\  float4 y = fma(x,w[3],fma(p[2],w[2],fma(p[1],w[1],p[0]*w[0])));
        \\  p[0]=p[1]; p[1]=p[2]; p[2]=x;
        \\  y *= 1.f/(1.f+metal::precise::exp(-y));
        \\  if (c<qk_dim) {
        \\    float scale = c<q_dim ? 0.08838834764831845f : 1.f;
        \\    y *= scale * metal::precise::rsqrt(simd_sum(dot(y,y))+1.e-6f);
        \\  }
        \\  const size_t row_out = (t0+t)*ch + c;
        \\  *reinterpret_cast<device float4*>(z+row_out)=y;
        \\}
    ;
    const conv_store =
        \\for (uint r=0; r<3; ++r)
        \\  history[(r*ch+c)/4]=p[r];
    ;

    // One SIMD group per state row. Prefill keeps the row
    // in registers across the entire chunk, with no scratch for expanded GDN steps.
    pub const step_source = step_init ++ "\nfor (int t=0; t<z_shape[0]; ++t) {\n" ++ step_row;
    const step_init =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint i = thread_position_in_grid.x / 32;
        \\const uint head = i/64;
        \\const uint h_cnt = uint(HEADS);
        \\const size_t q_dim = size_t(h_cnt) * 128u;
        \\const size_t qk_dim = 4u * q_dim;
        \\const size_t ch = size_t(h_cnt) * 704u;
        \\const size_t out_dim = size_t(h_cnt) * 64u;
        \\device float4* state4 = reinterpret_cast<device float4*>(state);
        \\const device float4* z4 = reinterpret_cast<const device float4*>(z);
        \\float4 s = COLD ? float4(0.f) : state4[i*32+lane];
        \\const float rate = -metal::precise::exp(alog[head]);
    ;
    const step_row =
        \\  const size_t base = size_t(t)*ch;
        \\  float x = float(decay[(PACKED ? size_t(t)*772u+768u : size_t(t))*h_cnt+head]) + bias[head];
        \\  float g = rate * (x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
        \\  if (BOUNDED) g = max(g,as_type<float>(LOWER));
        \\  s *= metal::precise::exp(g);
        \\  #pragma clang loop unroll(full)
        \\  for (uint h=0; h<3; ++h) {
        \\    uint u = head*3+h;
        \\    float4 key = z4[(base+q_dim)/4+32u*u+lane];
        \\    float v = z[base+qk_dim+size_t(64u*u)+(i%64)];
        \\    float b = 1.f/(1.f+metal::precise::exp(-float(beta[(PACKED ? size_t(t)*772u+769u : size_t(t)*3u)*h_cnt+u])));
        \\    float delta = (v-simd_sum(dot(s,key)))*b;
        \\    s = fma(key,float4(delta),s);
        \\  }
        \\  float4 q = z4[base/4+32u*head+lane];
        \\  float y = simd_sum(dot(s,q));
        \\  if (!lane) result[size_t(t)*out_dim+i]=y;
        \\}
        \\state4[i*32+lane]=s;
    ;

    pub const gate_source =
        \\const size_t c = thread_position_in_grid.x;
        \\const size_t row = thread_position_in_grid.y;
        \\const size_t i = row*size_t(HEADS)*32u+c;
        \\const size_t off = PACKED ? (row*386u+352u)*size_t(HEADS)+c : i;
        \\float2 y = reinterpret_cast<const device float2*>(result)[i];
    ++ "\n" ++ gate_body;

    const gate_body =
        \\float2 g = float2(reinterpret_cast<const device bfloat2*>(wo_gate)[off]);
        \\g *= 1.f/(1.f+metal::precise::exp(-g));
        \\if (!BEFORE) y *= g;
        \\y *= metal::precise::rsqrt(simd_sum(dot(y,y))/64.f + as_type<float>(EPS));
        \\y *= float2(reinterpret_cast<const device bfloat2*>(weight)[c]);
        \\if (BEFORE) y *= g;
        \\reinterpret_cast<device bfloat2*>(out)[i]=bfloat2(y);
    ;

    const wave = 8;

    // Bind the last live slot again for padding. Only live lanes of grid.y run.
    fn batchSpec(comptime serial: custom.KernelSpec, comptime init: []const u8, comptime body: []const u8) custom.KernelSpec {
        const name = serial.outputs[0].name;
        var outputs: [wave + 1]custom.OutputSlot = undefined;
        var select: []const u8 = "device float* " ++ name ++ " = ";
        for (0..wave) |i| {
            const digit = std.fmt.comptimePrint("{d}", .{i});
            outputs[i] = output("slot" ++ digit, .float32);
            select = select ++ (if (i == wave - 1) "slot" ++ digit ++ ";\n" else "slot_id==" ++ digit ++ " ? slot" ++ digit ++ " : ");
        }
        outputs[wave] = serial.outputs[1];
        const out = outputs;
        return .{
            .name = serial.name ++ "_batch",
            .inputs = serial.inputs ++ &[_]custom.InputSlot{input("meta", .uint32)},
            .outputs = &out,
            .params = serial.params[0..1] ++ serial.params[2..],
            .source =
            \\const uint slot_id = thread_position_in_grid.y;
            \\const int t = int(meta[0]+slot_id);
            \\const bool COLD = (meta[1] & (1u<<slot_id)) != 0;
            ++ "\n" ++ select ++ init ++ "\n{\n" ++ body,
        };
    }

    const serial_specs = [_]custom.KernelSpec{
        .{ .name = "sushi_mistral5_gdp_conv", .source = conv_source, .inputs = &.{
            .{ .name = "q", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "k", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "v", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "filter", .ty = .{ .fixed = .bfloat16 } },
        }, .outputs = &.{ .{ .name = "hist", .ty = .{ .fixed = .float32 } }, .{ .name = "z", .ty = .{ .fixed = .float32 } } }, .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "COLD", .kind = .fc_bool }, .{ .name = "PACKED", .kind = .fc_bool } } },
        .{ .name = "sushi_mistral5_gdp_step", .source = step_source, .inputs = &.{
            .{ .name = "z", .ty = .{ .fixed = .float32 } },    .{ .name = "decay", .ty = .{ .fixed = .bfloat16 } }, .{ .name = "beta", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "alog", .ty = .{ .fixed = .float32 } }, .{ .name = "bias", .ty = .{ .fixed = .float32 } },
        }, .outputs = &.{ .{ .name = "state", .ty = .{ .fixed = .float32 } }, .{ .name = "result", .ty = .{ .fixed = .float32 } } }, .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "COLD", .kind = .fc_bool }, .{ .name = "BOUNDED", .kind = .fc_bool }, .{ .name = "LOWER", .kind = .fc_int }, .{ .name = "PACKED", .kind = .fc_bool } } },
        .{ .name = "sushi_mistral5_gdp_gate", .source = gate_source, .inputs = &.{
            .{ .name = "result", .ty = .{ .fixed = .float32 } },  .{ .name = "wo_gate", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "weight", .ty = .{ .fixed = .bfloat16 } },
        }, .outputs = &.{.{ .name = "out", .ty = .{ .fixed = .bfloat16 } }}, .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "BEFORE", .kind = .fc_bool }, .{ .name = "EPS", .kind = .fc_int }, .{ .name = "PACKED", .kind = .fc_bool } } },
        // One group owns a complete head for the gate's 32-lane float2 reduction.
        .{
            .name = "sushi_m5_gdp_step1",
            .inputs = &.{ input("packed_in", .bfloat16), input("filter", .bfloat16), input("hist", .float32), input("alog", .float32), input("bias", .float32), input("weight", .bfloat16) },
            .outputs = &.{ output("state", .float32), output("out", .bfloat16), output("next_hist", .float32) },
            .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "COLD", .kind = .fc_bool }, .{ .name = "BOUNDED", .kind = .fc_bool }, .{ .name = "LOWER", .kind = .fc_int }, .{ .name = "BEFORE", .kind = .fc_bool }, .{ .name = "EPS", .kind = .fc_int } },
            .source =
            \\const uint tid = thread_position_in_threadgroup.x;
            \\const uint lane = tid%32, sg = tid/32;
            \\const uint head = threadgroup_position_in_grid.x;
            \\threadgroup float2 values[32];
            \\const uint H = uint(HEADS), stride = H*176;
            \\threadgroup float4 vec[176];
            \\device float4* state4 = reinterpret_cast<device float4*>(state);
            \\float4 s0_pre = float4(0.f), s1_pre = float4(0.f);
            \\if (!COLD) {
            \\  const uint i0 = head*64 + 2*sg;
            \\  s0_pre = state4[i0*32+lane];
            \\  s1_pre = state4[(i0+1)*32+lane];
            \\}
            \\if (tid < 176) {
            \\  uint c = tid<32 ? head*32+tid : tid<128 ? H*32+head*96+tid-32 : H*128+head*48+tid-128;
            \\  device float4* window = reinterpret_cast<device float4*>(next_hist);
            \\  float4 a = COLD ? float4(0) : window[c];
            \\  float4 b = COLD ? float4(0) : window[c+stride];
            \\  float4 d = COLD ? float4(0) : window[c+2*stride];
            \\  float4 x = float4(reinterpret_cast<const device bfloat4*>(packed_in)[c]);
            \\  window[c]=b; window[c+stride]=d; window[c+2*stride]=x;
            \\  const device uint4* fptr = reinterpret_cast<const device uint4*>(filter) + 2*c;
            \\  const uint4 f0 = fptr[0];
            \\  const uint4 f1 = fptr[1];
            \\  const float4 t0 = float4(as_type<bfloat4>(f0.xy));
            \\  const float4 t1 = float4(as_type<bfloat4>(f0.zw));
            \\  const float4 t2 = float4(as_type<bfloat4>(f1.xy));
            \\  const float4 t3 = float4(as_type<bfloat4>(f1.zw));
            \\  const float4 w0 = float4(t0.x, t1.x, t2.x, t3.x);
            \\  const float4 w1 = float4(t0.y, t1.y, t2.y, t3.y);
            \\  const float4 w2 = float4(t0.z, t1.z, t2.z, t3.z);
            \\  const float4 w3 = float4(t0.w, t1.w, t2.w, t3.w);
            \\  float4 y = fma(x,w3,fma(d,w2,fma(b,w1,a*w0)));
            \\  y *= 1.f/(1.f+metal::precise::exp(-y));
            \\  if (tid<128) y *= (tid<32 ? 0.08838834764831845f : 1.f)*metal::precise::rsqrt(simd_sum(dot(y,y))+1.e-6f);
            \\  vec[tid]=y;
            \\}
            \\float x = float(packed_in[768*H+head])+bias[head];
            \\float g = -metal::precise::exp(alog[head])*(x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
            \\if (BOUNDED) g = max(g,as_type<float>(LOWER));
            \\const float dec = metal::precise::exp(g);
            \\float beta0 = 1.f/(1.f+metal::precise::exp(-float(packed_in[769*H+3*head+0])));
            \\float beta1 = 1.f/(1.f+metal::precise::exp(-float(packed_in[769*H+3*head+1])));
            \\float beta2 = 1.f/(1.f+metal::precise::exp(-float(packed_in[769*H+3*head+2])));
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\const float4 qv = vec[lane];
            \\const float4 k0 = vec[32+lane];
            \\const float4 k1 = vec[64+lane];
            \\const float4 k2 = vec[96+lane];
            \\const uint sg_stride = threads_per_threadgroup.x/32;
            \\for (uint idx=sg; idx<32; idx+=sg_stride) {
            \\  const uint row0 = 2*idx, i0 = head*64+row0, i1 = i0+1;
            \\  float4 s0 = (idx == sg) ? s0_pre : (COLD ? float4(0.f) : state4[i0*32+lane]);
            \\  float4 s1 = (idx == sg) ? s1_pre : (COLD ? float4(0.f) : state4[i1*32+lane]);
            \\  s0 *= dec;
            \\  s1 *= dec;
            \\  const float4 v0 = vec[128+row0/4];
            \\  const float4 v1 = vec[144+row0/4];
            \\  const float4 v2 = vec[160+row0/4];
            \\  const uint c0 = row0%4, c1 = c0+1;
            \\  {
            \\    const float d0 = (v0[c0]-simd_sum(dot(s0,k0)))*beta0;
            \\    const float d1 = (v0[c1]-simd_sum(dot(s1,k0)))*beta0;
            \\    s0 = fma(k0,float4(d0),s0);
            \\    s1 = fma(k0,float4(d1),s1);
            \\  }
            \\  {
            \\    const float d0 = (v1[c0]-simd_sum(dot(s0,k1)))*beta1;
            \\    const float d1 = (v1[c1]-simd_sum(dot(s1,k1)))*beta1;
            \\    s0 = fma(k1,float4(d0),s0);
            \\    s1 = fma(k1,float4(d1),s1);
            \\  }
            \\  {
            \\    const float d0 = (v2[c0]-simd_sum(dot(s0,k2)))*beta2;
            \\    const float d1 = (v2[c1]-simd_sum(dot(s1,k2)))*beta2;
            \\    s0 = fma(k2,float4(d0),s0);
            \\    s1 = fma(k2,float4(d1),s1);
            \\  }
            \\  state4[i0*32+lane] = s0;
            \\  state4[i1*32+lane] = s1;
            \\  const float2 pair = float2(simd_sum(dot(s0,qv)), simd_sum(dot(s1,qv)));
            \\  if (!lane) values[idx] = pair;
            \\}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\if (sg == 0) {
            \\  const uint c = head*32+lane, i = c;
            \\  const uint off = 352*H+c;
            \\  const device bfloat16_t* wo_gate = packed_in;
            \\  float2 y = values[lane];
            ++ "\n" ++ gate_body ++ "\n}",
        },
    };

    pub const specs = serial_specs ++ [_]custom.KernelSpec{
        batchSpec(serial_specs[0], "const size_t t0 = 0;\n" ++ conv_init, conv_row ++ "\n" ++ conv_store),
        batchSpec(serial_specs[1], step_init, step_row),
    };
};

pub const gdp_prefill = struct {
    const step = gdp.specs[1];

    pub const specs = [_]custom.KernelSpec{.{
        .name = "sushi_mistral5_gdp_step_prefill",
        .inputs = step.inputs,
        .outputs = step.outputs,
        .params = step.params,
        .source =
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint tg = threadgroup_position_in_grid.x;
        \\const uint head = tg / 4u;
        \\const uint sg = tid / 32u;
        \\const uint lane = tid & 31u;
        \\const uint dv_row0 = (tg & 3u) * 16u + sg * 2u;
        \\const uint i0 = head * 64u + dv_row0;
        \\const size_t q_dim = size_t(HEADS) * 128u, qk_dim = 4u * q_dim;
        \\const size_t ch = size_t(HEADS) * 704u, out_dim = size_t(HEADS) * 64u;
        \\const size_t h_cnt = size_t(HEADS);
        \\const size_t head_q_off = size_t(head) * 128u;
        \\const size_t head_k_off = q_dim + size_t(head) * 384u;
        \\const size_t head_v_off = qk_dim + size_t(head) * 192u + dv_row0;
        \\const uint T = uint(z_shape[0]);
        \\threadgroup float4 q_s[4][32];
        \\threadgroup float4 k_s[4][3][32];
        \\device float4* state4 = reinterpret_cast<device float4*>(state);
        \\float4 s0 = COLD ? float4(0.f) : state4[size_t(i0) * 32u + lane];
        \\float4 s1 = COLD ? float4(0.f) : state4[size_t(i0 + 1u) * 32u + lane];
        \\const float rate = -metal::precise::exp(alog[head]);
        \\for (uint t0 = 0u; t0 < T; t0 += 4u) {
        \\  const uint tb = min(4u, T - t0);
        \\  // Each SIMD group copies one contiguous Q or K vector per pass (2 full passes for tb==4).
        \\  for (uint slot = tid; slot < tb * 128u; slot += 256u) {
        \\    const uint dt = slot >> 7u;
        \\    const uint plane = (slot >> 5u) & 3u;
        \\    const size_t offset = plane == 0u ? head_q_off : head_k_off + size_t(plane - 1u) * 128u;
        \\    const float4 vec = *reinterpret_cast<const device float4*>(z + size_t(t0 + dt) * ch + offset + lane * 4u);
        \\    if (plane == 0u) q_s[dt][lane] = vec;
        \\    else k_s[dt][plane - 1u][lane] = vec;
        \\  }
        \\  // Preload decay, betas, and both V rows into registers (zero global reads inside dt loop).
        \\  float dec = 0.f;
        \\  float3 betas = float3(0.f);
        \\  float3 v0 = float3(0.f);
        \\  float3 v1 = float3(0.f);
        \\  if (lane < tb) {
        \\    const size_t row_t = size_t(t0 + lane);
        \\    const size_t vb = row_t * ch + head_v_off;
        \\    #pragma clang loop unroll(full)
        \\    for (uint h = 0u; h < 3u; ++h) {
        \\      const float2 vp = *reinterpret_cast<const device float2*>(z + vb + size_t(h) * 64u);
        \\      v0[h] = vp.x;
        \\      v1[h] = vp.y;
        \\    }
        \\    float x = float(decay[(PACKED ? row_t * 772u + 768u : row_t) * h_cnt + head]) + bias[head];
        \\    float g = rate * (x > 20.f ? x : metal::precise::log(1.f + metal::precise::exp(x)));
        \\    if (BOUNDED) g = max(g, as_type<float>(LOWER));
        \\    dec = metal::precise::exp(g);
        \\    #pragma clang loop unroll(full)
        \\    for (uint h = 0u; h < 3u; ++h)
        \\      betas[h] = 1.f / (1.f + metal::precise::exp(-float(beta[(PACKED ? row_t * 772u + 769u : row_t * 3u) * h_cnt + head * 3u + h])));
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (tb == 4u) {
        \\    #pragma clang loop unroll(full)
        \\    for (uint dt = 0u; dt < 4u; ++dt) {
        \\      const float d_t = simd_broadcast(dec, ushort(dt));
        \\      s0 *= d_t;
        \\      s1 *= d_t;
        \\      #pragma clang loop unroll(full)
        \\      for (uint h = 0u; h < 3u; ++h) {
        \\        const float4 key = k_s[dt][h][lane];
        \\        const float b_t = simd_broadcast(betas[h], ushort(dt));
        \\        const float v0_t = simd_broadcast(v0[h], ushort(dt));
        \\        const float v1_t = simd_broadcast(v1[h], ushort(dt));
        \\        const float p0 = simd_sum(dot(s0, key));
        \\        const float p1 = simd_sum(dot(s1, key));
        \\        const float delta0 = (v0_t - p0) * b_t;
        \\        const float delta1 = (v1_t - p1) * b_t;
        \\        s0 = fma(key, float4(delta0), s0);
        \\        s1 = fma(key, float4(delta1), s1);
        \\      }
        \\      const float4 qv = q_s[dt][lane];
        \\      const float y0 = simd_sum(dot(s0, qv));
        \\      const float y1 = simd_sum(dot(s1, qv));
        \\      if (!lane) *reinterpret_cast<device float2*>(result + size_t(t0 + dt) * out_dim + i0) = float2(y0, y1);
        \\    }
        \\  } else {
        \\    for (uint dt = 0u; dt < tb; ++dt) {
        \\      const float d_t = simd_broadcast(dec, ushort(dt));
        \\      s0 *= d_t;
        \\      s1 *= d_t;
        \\      #pragma clang loop unroll(full)
        \\      for (uint h = 0u; h < 3u; ++h) {
        \\        const float4 key = k_s[dt][h][lane];
        \\        const float b_t = simd_broadcast(betas[h], ushort(dt));
        \\        const float v0_t = simd_broadcast(v0[h], ushort(dt));
        \\        const float v1_t = simd_broadcast(v1[h], ushort(dt));
        \\        const float p0 = simd_sum(dot(s0, key));
        \\        const float p1 = simd_sum(dot(s1, key));
        \\        const float delta0 = (v0_t - p0) * b_t;
        \\        const float delta1 = (v1_t - p1) * b_t;
        \\        s0 = fma(key, float4(delta0), s0);
        \\        s1 = fma(key, float4(delta1), s1);
        \\      }
        \\      const float4 qv = q_s[dt][lane];
        \\      const float y0 = simd_sum(dot(s0, qv));
        \\      const float y1 = simd_sum(dot(s1, qv));
        \\      if (!lane) *reinterpret_cast<device float2*>(result + size_t(t0 + dt) * out_dim + i0) = float2(y0, y1);
        \\    }
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\state4[size_t(i0) * 32u + lane] = s0;
        \\state4[size_t(i0 + 1u) * 32u + lane] = s1;
        ,
    }};
};

pub const gdp_trace = struct {

    // Keep the convolution's rolling registers, omitting its final live-history store.
    fn convTrace() custom.KernelSpec {
        @setEvalBranchQuota(20000);
        var spec = gdp.specs[0];
        const start = std.mem.indexOf(u8, spec.source, "for (int t=0;") orelse @compileError("missing GDP token loop");
        const end = std.mem.lastIndexOf(u8, spec.source, "\n}") orelse @compileError("missing GDP token loop");
        spec.name = spec.name ++ "_trace";
        spec.source = spec.source[0..start] ++
            \\for (uint r=0; r<3; ++r)
            \\  *reinterpret_cast<device float4*>(hist_seq+r*ch+c)=p[r];
        ++ "\n" ++ spec.source[start..end] ++ "\n" ++
            \\  for (uint r=0; r<3; ++r)
            \\    *reinterpret_cast<device float4*>(hist_seq+(size_t(t + 1)*3+r)*ch+c)=p[r];
            \\}
        ;
        spec.outputs = spec.outputs ++ &[_]custom.OutputSlot{output("hist_seq", .float32)};
        return spec;
    }

    pub const specs = [_]custom.KernelSpec{
        convTrace(),
        .{
            .name = "sushi_mistral5_gdp_step_trace",
            .inputs = gdp.specs[1].inputs,
            .outputs = gdp.specs[1].outputs ++ &[_]custom.OutputSlot{output("post", .float32)},
            .params = gdp.specs[1].params,
            .source = step_source,
        },
        convTraceBatch(),
        stepTraceBatch(),
    };

    const wave = 8;

    fn slotInputs(comptime prefix: []const u8) [wave]custom.InputSlot {
        var out: [wave]custom.InputSlot = undefined;
        for (0..wave) |i| {
            const digit = std.fmt.comptimePrint("{d}", .{i});
            out[i] = input(prefix ++ digit, .float32);
        }
        return out;
    }

    fn slotOutputs(comptime prefix: []const u8) [wave]custom.OutputSlot {
        var out: [wave]custom.OutputSlot = undefined;
        for (0..wave) |i| {
            const digit = std.fmt.comptimePrint("{d}", .{i});
            out[i] = output(prefix ++ digit, .float32);
        }
        return out;
    }

    fn slotSelect(comptime ty: []const u8, comptime dst: []const u8, comptime prefix: []const u8) []const u8 {
        var s: []const u8 = ty ++ " " ++ dst ++ " = ";
        for (0..wave) |i| {
            const digit = std.fmt.comptimePrint("{d}", .{i});
            s = s ++ (if (i == wave - 1) prefix ++ digit ++ ";\n" else "slot_id==" ++ digit ++ " ? " ++ prefix ++ digit ++ " : ");
        }
        return s;
    }

    fn convTraceBatch() custom.KernelSpec {
        const hists = slotInputs("hist");
        const inputs = gdp.specs[0].inputs ++ &[_]custom.InputSlot{input("meta", .uint32)} ++ hists;
        const outputs = [_]custom.OutputSlot{
            output("z", .float32),
            output("hist_seq", .float32),
            output("gates", .bfloat16),
        };
        return .{
            .name = "sushi_mistral5_gdp_conv_trace_batch",
            .inputs = inputs,
            .outputs = &outputs,
            .params = gdp.specs[0].params[0..1] ++ gdp.specs[0].params[2..],
            .source =
            \\const uint slot_id = thread_position_in_grid.y;
            \\const uint T = meta[2];
            \\const size_t t0 = size_t(meta[0]) + size_t(slot_id) * size_t(T);
            \\const bool COLD = (meta[1] & (1u << slot_id)) != 0;
            ++ "\n" ++ slotSelect("const device float*", "hist_in", "hist") ++
                \\const uint c = thread_position_in_grid.x * 4;
                \\const uint h_cnt = uint(HEADS);
                \\const uint q_dim = h_cnt * 128u;
                \\const uint qk_dim = 4u * q_dim;
                \\const size_t ch = size_t(h_cnt) * 704u;
                \\const uint k_dim = 3u * q_dim;
                \\const uint v_dim = h_cnt * 192u;
                \\const device bfloat16_t* src = PACKED || c < q_dim ? q : (c < qk_dim ? k : v);
                \\const size_t src_stride = PACKED ? size_t(h_cnt) * 772u : c < q_dim ? q_dim : (c < qk_dim ? k_dim : v_dim);
                \\const size_t src_col = PACKED || c < q_dim ? c : (c < qk_dim ? c - q_dim : c - qk_dim);
                \\const device float4* history = reinterpret_cast<const device float4*>(hist_in);
                \\float4 p[3], w[4];
                \\for (uint r = 0; r < 3; ++r) p[r] = COLD ? float4(0.f) : history[(r * ch + c) / 4];
                \\for (uint j = 0; j < 4; ++j) {
                \\  float4 taps = float4(reinterpret_cast<const device bfloat4*>(filter)[c + j]);
                \\  for (uint r = 0; r < 4; ++r) w[r][j] = taps[r];
                \\}
                \\const size_t hs_base = size_t(slot_id) * size_t(T + 1u) * 3u * ch;
                \\for (uint r = 0; r < 3; ++r)
                \\  *reinterpret_cast<device float4*>(hist_seq + hs_base + r * ch + c) = p[r];
                \\for (uint t = 0; t < T; ++t) {
                \\  const size_t row_in = (t0 + t) * src_stride + src_col;
                \\  float4 x = float4(*reinterpret_cast<const device bfloat4*>(src + row_in));
                \\  float4 y = fma(x, w[3], fma(p[2], w[2], fma(p[1], w[1], p[0] * w[0])));
                \\  p[0] = p[1]; p[1] = p[2]; p[2] = x;
                \\  y *= 1.f / (1.f + metal::precise::exp(-y));
                \\  if (c < qk_dim) {
                \\    float scale = c < q_dim ? 0.08838834764831845f : 1.f;
                \\    y *= scale * metal::precise::rsqrt(simd_sum(dot(y, y)) + 1.e-6f);
                \\  }
                \\  *reinterpret_cast<device float4*>(z + (t0 + t) * ch + c) = y;
                \\  for (uint r = 0; r < 3; ++r)
                \\    *reinterpret_cast<device float4*>(hist_seq + hs_base + (size_t(t + 1u) * 3u + r) * ch + c) = p[r];
                \\}
                \\if (PACKED && thread_position_in_grid.x < h_cnt) {
                \\  const uint g_off = thread_position_in_grid.x * 4u;
                \\  for (uint t = 0; t < T; ++t) {
                \\    const size_t src_row = (t0 + t) * size_t(h_cnt) * 772u + size_t(h_cnt) * 768u;
                \\    const size_t dst_row = (size_t(slot_id) * size_t(T) + t) * size_t(h_cnt) * 4u;
                \\    *reinterpret_cast<device bfloat4*>(gates + dst_row + g_off) =
                \\      *reinterpret_cast<const device bfloat4*>(q + src_row + g_off);
                \\  }
                \\}
            ,
        };
    }

    fn stepTraceBatch() custom.KernelSpec {
        const states = slotInputs("state");
        const posts = slotOutputs("post");
        const inputs = gdp.specs[1].inputs ++ &[_]custom.InputSlot{input("meta", .uint32)} ++ states;
        const outputs = posts ++ &[_]custom.OutputSlot{output("result", .float32)};
        return .{
            .name = "sushi_mistral5_gdp_step_trace_batch",
            .inputs = inputs,
            .outputs = outputs,
            .params = gdp.specs[1].params[0..1] ++ gdp.specs[1].params[2..],
            .source =
            \\const uint tid = thread_position_in_threadgroup.x, lane = tid % 32;
            \\const uint slot_id = thread_position_in_grid.y;
            \\const uint T = meta[2];
            \\const size_t t_wave_base = size_t(meta[0]);
            \\const size_t t_slot_off = size_t(slot_id) * size_t(T);
            \\const bool COLD = (meta[1] & (1u << slot_id)) != 0;
            ++ "\n" ++ slotSelect("const device float*", "state_in", "state") ++ slotSelect("device float*", "post_out", "post") ++
                \\const uint i = thread_position_in_grid.x / 32, head = i / 64;
                \\const uint heads = uint(HEADS);
                \\const size_t ch = size_t(heads) * 704u, q_dim = size_t(heads) * 128u;
                \\threadgroup float4 tile[4][4][32];
                \\const device float4* live = reinterpret_cast<const device float4*>(state_in);
                \\float4 s = COLD ? float4(0.f) : live[i * 32 + lane];
                \\const float rate = -metal::precise::exp(alog[head]);
                \\for (uint t0 = 0; t0 < T; t0 += 4) {
                \\  const uint tb = min(4u, T - t0);
                \\  for (uint slot = tid; slot < tb * 128; slot += 256) {
                \\    const uint dt = slot / 128, plane = (slot / 32) % 4;
                \\    const uint col = plane ? uint(q_dim) + (head * 3 + plane - 1) * 128 : head * 128;
                \\    tile[dt][plane][lane] = *reinterpret_cast<const device float4*>(z + (t_wave_base + t_slot_off + t0 + dt) * ch + col + lane * 4);
                \\  }
                \\  threadgroup_barrier(mem_flags::mem_threadgroup);
                \\  for (uint dt = 0; dt < tb; ++dt) {
                \\    const size_t t_local = t_slot_off + t0 + dt;
                \\    const size_t t_global = t_wave_base + t_local;
                \\    const size_t d = (PACKED ? t_local * 4 : t_global) * size_t(heads) + head;
                \\    const size_t b = (PACKED ? t_local * 4 + 1 : t_global * 3) * size_t(heads) + head * 3;
                \\    float x = float(decay[d]) + bias[head];
                \\    float g = rate * (x > 20.f ? x : metal::precise::log(1.f + metal::precise::exp(x)));
                \\    if (BOUNDED) g = max(g, as_type<float>(LOWER));
                \\    s *= metal::precise::exp(g);
                \\    #pragma clang loop unroll(full)
                \\    for (uint h = 0; h < 3; ++h) {
                \\      float4 key = tile[dt][h + 1][lane];
                \\      float v = z[t_global * ch + 4 * q_dim + (head * 3 + h) * 64 + i % 64];
                \\      float gain = 1.f / (1.f + metal::precise::exp(-float(beta[b + h])));
                \\      float delta = (v - simd_sum(dot(s, key))) * gain;
                \\      s = fma(key, float4(delta), s);
                \\    }
                \\    float y = simd_sum(dot(s, tile[dt][0][lane]));
                \\    if (!lane) result[t_global * size_t(heads) * 64u + i] = y;
                \\  }
                \\  if (t0 + 4u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
                \\}
                \\reinterpret_cast<device float4*>(post_out)[i * 32 + lane] = s;
            ,
        };
    }

    // Replay binds a shorter z view against the original gate rows. Both paths keep
    // eight value rows per group and stage four tokens of Q/K in exactly 8 KiB.
    const step_source =
        \\const uint tid = thread_position_in_threadgroup.x, lane = tid % 32;
        \\const uint i = thread_position_in_grid.x / 32, head = i / 64;
        \\const uint T = uint(z_shape[0]), heads = uint(HEADS);
        \\const bool replay = T < uint(decay_shape[0]);
        \\const uint ch = heads*704, q_dim = heads*128;
        \\threadgroup float4 tile[4][4][32];
        \\device float4* live = reinterpret_cast<device float4*>(state);
        \\float4 s = COLD ? float4(0.f) : live[i*32+lane];
        \\const float rate = -metal::precise::exp(alog[head]);
        \\for (uint t0=0; t0<T; t0+=4) {
        \\  const uint tb = min(4u,T-t0);
        \\  for (uint slot=tid; slot<tb*128; slot+=256) {
        \\    const uint dt = slot/128, plane = (slot/32)%4;
        \\    if (plane || !replay) {
        \\      const uint col = plane ? q_dim+(head*3+plane-1)*128 : head*128;
        \\      tile[dt][plane][lane] = *reinterpret_cast<const device float4*>(z+(t0+dt)*ch+col+lane*4);
        \\    }
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint dt=0; dt<tb; ++dt) {
        \\    const uint t = t0+dt;
        \\    const uint d = (PACKED ? t*4 : t)*heads+head;
        \\    const uint b = (PACKED ? t*4+1 : t*3)*heads+head*3;
        \\    float x = float(decay[d])+bias[head];
        \\    float g = rate*(x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
        \\    if (BOUNDED) g = max(g,as_type<float>(LOWER));
        \\    s *= metal::precise::exp(g);
        \\    #pragma clang loop unroll(full)
        \\    for (uint h=0; h<3; ++h) {
        \\      float4 key = tile[dt][h+1][lane];
        \\      float v = z[t*ch+4*q_dim+(head*3+h)*64+i%64];
        \\      float gain = 1.f/(1.f+metal::precise::exp(-float(beta[b+h])));
        \\      float delta = (v-simd_sum(dot(s,key)))*gain;
        \\      s = fma(key,float4(delta),s);
        \\    }
        \\    if (!replay) {
        \\      float y = simd_sum(dot(s,tile[dt][0][lane]));
        \\      if (!lane) result[t*heads*64+i] = y;
        \\    }
        \\  }
        \\  if (t0 + 4u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
        \\}
        \\if (replay) live[i*32+lane] = s;
        \\else reinterpret_cast<device float4*>(post)[i*32+lane] = s;
    ;
};

pub const idx = struct {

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
        \\float4 buf[8], sum=0, sq=0;
        \\#pragma clang loop unroll(full)
        \\for(uint k=0;k<8;k++) {
        \\    uint i=tid+256*k;
        \\    if(i<n/4) {
        \\        buf[k]=float4(reinterpret_cast<const device bfloat4*>(x+base)[i]);
        \\        sum+=buf[k];
        \\    }
        \\}
        \\float partial=simd_sum((sum.x+sum.y)+(sum.z+sum.w));
        \\if(!lane) red[sg]=partial;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\float mean=simd_sum(lane<8?red[lane]:0.f)/float(n);
        \\#pragma clang loop unroll(full)
        \\for(uint k=0;k<8;k++) if(tid+256*k<n/4) {
        \\    buf[k]-=mean;
        \\    sq=fma(buf[k],buf[k],sq);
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
        \\        reinterpret_cast<device bfloat4*>(out+base)[i]=bfloat4(buf[k]*inv*scale+shift);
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
        \\    half4 v=half4(m5_decode(reinterpret_cast<const device uchar4*>(p)[c]));
        \\    *reinterpret_cast<threadgroup half4*>(&K_s[i][4*c])=v;
        \\    if(c==0) ks_s[i]=*reinterpret_cast<const device float*>(p+128);
        \\}
    ;
    const stage_query =
        \\for(uint h=0;h<heads;h++) {
        \\    for(uint r=tid/32;r<16;r+=4) {
        \\        size_t id=size_t(min(t0+r,rows-1))*heads+h;
        \\        const device uchar* p=q+id*132;
        \\        half4 v=half4(m5_decode(reinterpret_cast<const device uchar4*>(p)[c]));
        \\        *reinterpret_cast<threadgroup half4*>(&Q_s[r][4*c])=v;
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
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    pub const specs: []const custom.KernelSpec = &.{
        .{ .name = "sushi_m5_layer_norm", .source = norm_source, .inputs = &.{ input("x", .bfloat16), input("w", .bfloat16), input("bias", .bfloat16) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{.{ .name = "EPS", .kind = .fc_int, .default_int = @bitCast(@as(f32, 1e-6)) }} },
        .{ .name = "sushi_m5_quant", .source = quant_source, .header = fp8_header, .inputs = &.{ input("x", .bfloat16), input("start", .int32) }, .outputs = &.{output("out", .uint8)} },
        .{ .name = "sushi_m5_score", .source = score_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
        .{ .name = "sushi_m5_score_mma", .source = score_mma_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
        .{ .name = "sushi_m5_score_nax", .source = score_nax_source, .nax = true, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
    };
};

pub const attn = struct {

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

    pub const specs: []const custom.KernelSpec = &.{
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
};

pub const moe = struct {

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
        \\    if(n==1u) {
        \\        float acc0=0.f, acc1=0.f;
        \\        uint k=lane*8u;
        \\        for(;k+256u<K;k+=512u) {
        \\            uint4 w0=*reinterpret_cast<const device uint4*>(g_row+k);
        \\            uint4 x0=*reinterpret_cast<const device uint4*>(x_base+k);
        \\            uint4 w1=*reinterpret_cast<const device uint4*>(g_row+k+256u);
        \\            uint4 x1=*reinterpret_cast<const device uint4*>(x_base+k+256u);
        \\            acc0+=dot(float4(as_type<bfloat4>(x0.xy)),float4(as_type<bfloat4>(w0.xy)))
        \\                +dot(float4(as_type<bfloat4>(x0.zw)),float4(as_type<bfloat4>(w0.zw)));
        \\            acc1+=dot(float4(as_type<bfloat4>(x1.xy)),float4(as_type<bfloat4>(w1.xy)))
        \\                +dot(float4(as_type<bfloat4>(x1.zw)),float4(as_type<bfloat4>(w1.zw)));
        \\        }
        \\        for(;k<K;k+=256u) {
        \\            uint4 w0=*reinterpret_cast<const device uint4*>(g_row+k);
        \\            uint4 x0=*reinterpret_cast<const device uint4*>(x_base+k);
        \\            acc0+=dot(float4(as_type<bfloat4>(x0.xy)),float4(as_type<bfloat4>(w0.xy)))
        \\                +dot(float4(as_type<bfloat4>(x0.zw)),float4(as_type<bfloat4>(w0.zw)));
        \\        }
        \\        float y=simd_sum(acc0+acc1);
        \\        if(!lane) logits[size_t(t)*E+e]=y;
        \\        return;
        \\    }
        \\    for(uint k=lane*8u;k<K;k+=256u) {
        \\        uint4 w=*reinterpret_cast<const device uint4*>(g_row+k);
        \\        float4 lo=float4(as_type<bfloat4>(w.xy)), hi=float4(as_type<bfloat4>(w.zw));
        \\        uint4 x0=*reinterpret_cast<const device uint4*>(x_base+k);
        \\        a0+=dot(float4(as_type<bfloat4>(x0.xy)),lo)+dot(float4(as_type<bfloat4>(x0.zw)),hi);
        \\        if(second) {
        \\            uint4 x1=*reinterpret_cast<const device uint4*>(x_base+size_t(4u)*K+k);
        \\            a1+=dot(float4(as_type<bfloat4>(x1.xy)),lo)+dot(float4(as_type<bfloat4>(x1.zw)),hi);
        \\        }
        \\    }
        \\} else {
        \\    for(uint k=lane*4u;k<K;k+=128u) {
        \\        float4 w=float4(*reinterpret_cast<const device bfloat4*>(g_row+k));
        \\        a0+=dot(float4(*reinterpret_cast<const device bfloat4*>(x_base+k)),w);
        \\        if(second) a1+=dot(float4(*reinterpret_cast<const device bfloat4*>(x_base+size_t(4u)*K+k)),w);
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
        \\threadgroup half A_s[64][40], B_s[64][40];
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
        \\            *reinterpret_cast<threadgroup half4*>(&A_s[row][col])=half4(clamp(float4(as_type<bfloat4>(a.xy)),float4(-65504.0f),float4(65504.0f)));
        \\            *reinterpret_cast<threadgroup half4*>(&A_s[row][col+4])=half4(clamp(float4(as_type<bfloat4>(a.zw)),float4(-65504.0f),float4(65504.0f)));
        \\            *reinterpret_cast<threadgroup half4*>(&B_s[row][col])=half4(clamp(float4(as_type<bfloat4>(b.xy)),float4(-65504.0f),float4(65504.0f)));
        \\            *reinterpret_cast<threadgroup half4*>(&B_s[row][col+4])=half4(clamp(float4(as_type<bfloat4>(b.zw)),float4(-65504.0f),float4(65504.0f)));
        \\        } else {
        \\            *reinterpret_cast<threadgroup half4*>(&A_s[row][col])=half4(0);
        \\            *reinterpret_cast<threadgroup half4*>(&A_s[row][col+4])=half4(0);
        \\            *reinterpret_cast<threadgroup half4*>(&B_s[row][col])=half4(0);
        \\            *reinterpret_cast<threadgroup half4*>(&B_s[row][col+4])=half4(0);
        \\        }
        \\    } else {
        \\        #pragma unroll
        \\        for(uint s=0;s<8;s+=4) {
        \\            uint kc=k+col+s;
        \\            *reinterpret_cast<threadgroup half4*>(&A_s[row][col+s])=kc<K ?
        \\                half4(clamp(float4(*reinterpret_cast<const device bfloat4*>(shortcut+size_t(arow)*K+kc)),float4(-65504.0f),float4(65504.0f))):half4(0);
        \\            *reinterpret_cast<threadgroup half4*>(&B_s[row][col+s])=kc<K ?
        \\                half4(clamp(float4(*reinterpret_cast<const device bfloat4*>(gate+size_t(brow)*K+kc)),float4(-65504.0f),float4(65504.0f))):half4(0);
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
        \\const device float* row_l=logits+size_t(t)*n;
        \\float keys[16];
        \\if(!(n&3u) && n==512u) {
        \\    // Coalesced float4 loads (4x16B per lane) + hardware fast::exp for the 512-expert key scan.
        \\    #pragma unroll
        \\    for(uint g=0;g<4u;g++) {
        \\        uint e=g*128u+lane*4u;
        \\        float4 v=*reinterpret_cast<const device float4*>(row_l+e);
        \\        float4 b=*reinterpret_cast<const device float4*>(bias+e);
        \\        float4 k=BIAS_ON_LOGITS ? (v+b) : (1.f/(1.f+exp(-v))+b);
        \\        #pragma unroll
        \\        for(uint c=0;c<4u;c++) keys[g*4u+c]=isnan(k[c])?INFINITY:k[c];
        \\    }
        \\} else {
        \\    #pragma unroll
        \\    for(uint i=0;i<16u;i++) {
        \\        uint e=i*32u+lane;
        \\        float v=e<n?row_l[e]:0.f;
        \\        float key=e<n?(BIAS_ON_LOGITS?v:1.f/(1.f+exp(-v)))+bias[e]:-INFINITY;
        \\        keys[i]=isnan(key)?INFINITY:key;
        \\    }
        \\}
        \\const bool vec512=(n==512u);
        \\uint selected=0u, used=0u;
        \\for(uint k=0;k<topk;k++) {
        \\    float best=-INFINITY;
        \\    uint best_i=16u;
        \\    #pragma unroll
        \\    for(uint i=0;i<16u;i++) {
        \\        float v=keys[i];
        \\        bool avail=!(used&(1u<<i));
        \\        if(avail && (best_i==16u || v>best)) {
        \\            best=v;
        \\            best_i=i;
        \\        }
        \\    }
        \\    float peak=simd_max(best);
        \\    uint my_e=best_i<16u ? (vec512 ? ((best_i>>2)*128u+lane*4u+(best_i&3u)) : (best_i*32u+lane)) : n;
        \\    uint winner=simd_min((best_i<16u && best==peak) ? my_e : n);
        \\    if(my_e==winner) used|=1u<<best_i;
        \\    if(lane==k) selected=winner;
        \\}
        \\// One lane per rank. Preserve the serial normalization order with precise::exp on topk only.
        \\float score=lane<topk ? 1.f/(1.f+precise::exp(-row_l[selected])) : 0.f;
        \\float sum=0.f;
        \\for(uint k=0;k<topk;k++) sum+=simd_shuffle(score,ushort(k));
        \\if(lane<topk) {
        \\    ids[size_t(t)*topk+lane]=selected;
        \\    weights[size_t(t)*topk+lane]=score/sum*as_type<float>(ROUTED_SCALE);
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
    pub const up_rows: c_int = 8;
    pub const up_groups: c_int = 4;
    pub const qmv_rows: c_int = 4;
    pub const qmv_groups: c_int = 2;

    const qmv_prologue = std.fmt.comptimePrint(
        \\uint lane=thread_index_in_simdgroup;
        \\uint K=x_shape[1],N=w_shape[1];
        \\constexpr uint UP_ROWS={d},UP_GROUPS={d},ROWS={d},GROUPS={d};
        \\float limit=as_type<float>(CLAMP);
        \\
    , .{ up_rows, up_groups, qmv_rows, qmv_groups });

    pub const expert_mv_source = qmv_prologue ++
        \\uint slot[1]={threadgroup_position_in_grid.y};
        \\uint x0=threadgroup_position_in_grid.x,sg=simdgroup_index_in_threadgroup;
        \\if(UP) m5q_rows<1,UP_ROWS>(x,w,scales,out,slot,ids[slot[0]],(x0*UP_GROUPS+sg)*UP_ROWS,K,N,lane,uint(TOPK),true,limit);
        \\else m5q_rows<1,ROWS>(x,w,scales,out,slot,ids[slot[0]],(x0*GROUPS+sg)*ROWS,K,N,lane,uint(TOPK),false,limit);
    ;

    pub const expert_mm_source = qmv_prologue ++
        \\uint win=3*threadgroup_position_in_grid.y,live=windows[win+2];
        \\const device uint* run=slots+windows[win+1];
        \\size_t e=windows[win];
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
    pub const expert_mma_source =
        \\uint win=3*threadgroup_position_in_grid.y,live=windows[win+2];
        \\if(!live) return;
        \\const device uint* run=slots+windows[win+1];
        \\const size_t e=windows[win];
        \\const uint K=x_shape[1],N=w_shape[1],n0=threadgroup_position_in_grid.x*64;
        \\const uint tid=thread_index_in_threadgroup,sg=simdgroup_index_in_threadgroup,lane=thread_index_in_simdgroup;
        \\const float limit=as_type<float>(CLAMP);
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
    pub const specs: []const custom.KernelSpec = &.{
        .{ .name = "sushi_m5_router", .source = router_source, .inputs = &.{ input("logits", .float32), input("bias", .float32) }, .outputs = &.{ output("ids", .uint32), output("weights", .float32) }, .params = &.{
            .{ .name = "NUM_EXPERTS", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ROUTED_SCALE", .kind = .fc_int },
            .{ .name = "BIAS_ON_LOGITS", .kind = .fc_bool },
        } },
        .{ .name = "sushi_m5_expert", .source = expert_source, .header = lossless.fp4_header, .inputs = &.{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("ids", .uint32) }, .outputs = &.{output("out", .float32)}, .params = &.{
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) },
            .{ .name = "UP", .kind = .fc_bool },
        } },
        .{ .header = mlp.rotation_header, .name = "sushi_m5_mix_norm", .source = mix_source, .inputs = &.{ input("values", .float32), input("weights", .float32), input("norm", .bfloat16), input("eps", .float32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{
            .{ .name = "ROTATE", .kind = .fc_bool },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
        } },
        .{ .name = "sushi_m5_gate_logits", .source = gate_source, .inputs = &.{ input("shortcut", .bfloat16), input("gate", .bfloat16) }, .outputs = &.{output("logits", .float32)}, .params = &.{} },
        .{ .name = "sushi_m5_gate_logits_mma", .source = gate_mma_source, .inputs = &.{ input("shortcut", .bfloat16), input("gate", .bfloat16) }, .outputs = &.{output("logits", .float32)}, .params = &.{} },
        .{ .name = "sushi_m5_expert_mv", .source = expert_mv_source, .header = qmv_header, .inputs = &.{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("ids", .uint32) }, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
        .{ .name = "sushi_m5_expert_mm", .source = expert_mm_source, .header = qmv_header, .inputs = &.{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("slots", .uint32), input("windows", .uint32) }, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
        .{ .name = "sushi_m5_expert_mma", .source = expert_mma_source, .header = qmv_header, .inputs = &.{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("slots", .uint32), input("windows", .uint32) }, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
    };

    const qmv_params = [_]custom.ParamSpec{
        .{ .name = "TOPK", .kind = .fc_int },
        .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) },
        .{ .name = "UP", .kind = .fc_bool },
    };
};

pub const mxfp4_nax = struct {
    pub const quant_source =
        \\uint i=thread_position_in_grid.x;
        \\float v=float(x[i]);
        \\float sx=precise::divide(simd_max(abs(v)),127.0f);
        \\q[i]=sx==0 ? 0 : int8_t(rint(clamp(precise::divide(v,sx),-127.0f,127.0f)));
        \\if(thread_index_in_simdgroup==0) scales[i/32]=sx;
    ;

    // One histogram per batch. A flattened slot encodes both token and rank.
    // Only bucket placement uses atomics. Both projections reuse the same permutation.
    pub const sort_source =
        \\threadgroup atomic_uint cursor[512];
        \\threadgroup uint2 totals[17];
        \\uint e=thread_index_in_threadgroup, lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint count=uint(ids_shape[0])*uint(ids_shape[1]);
        \\uint capacity=min(count,(count+63)/64+uint(EXPERTS)-1);
        \\atomic_store_explicit(cursor+e,0u,memory_order_relaxed);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=e;i<count;i+=512)
        \\    atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\uint n=atomic_load_explicit(cursor+e,memory_order_relaxed);
        \\uint2 size=uint2(n,(n+63)/64);
        \\uint2 base=simd_prefix_exclusive_sum(size);
        \\if(lane==31) totals[sg]=base+size;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for(uint i=0;i<sg;i++) base+=totals[i];
        \\atomic_store_explicit(cursor+e,base.x,memory_order_relaxed);
        \\for(uint j=0;j<size.y;j++){
        \\    uint i=3*(base.y+j);
        \\    windows[i]=e;
        \\    windows[i+1]=base.x+64*j;
        \\    windows[i+2]=min(64u,n-64*j);
        \\}
        \\if(e==511) totals[16]=base+size;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\if(e+totals[16].y<capacity) windows[3*(e+totals[16].y)+2]=0;
        \\for(uint i=e;i<count;i+=512){
        \\    uint pos=atomic_fetch_add_explicit(cursor+min(ids[i],uint(EXPERTS)-1),1u,memory_order_relaxed);
        \\    slots[pos]=i;
        \\}
    ;

    pub const gemm_header =
        \\using namespace mpp::tensor_ops;
        \\constant int8_t MXFP4_I8_LUT[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        \\inline uint unpack4(ushort v){
        \\    return as_type<uint>(char4(MXFP4_I8_LUT[v&15],MXFP4_I8_LUT[(v>>4)&15],
        \\                               MXFP4_I8_LUT[(v>>8)&15],MXFP4_I8_LUT[v>>12]));
        \\}
        \\inline float4 weight_scale(uchar4 e){
        \\    return as_type<float4>(select(uint4(e)<<23,uint4(0x00400000u),uint4(e)==0));
        \\}
        \\inline float4 relu2(float4 v,float limit){
        \\    float4 c=limit*precise::tanh(float4(bfloat4(v))/limit);
        \\    float4 r=max(float4(bfloat4(c)),0.0f);
        \\    return float4(bfloat4(r*r));
        \\}
    ;

    // A 64x64 group has eight 16x32 MPP tiles. Each K=32 dot is bounded by
    // 32*127*12 = 48768, exact in i32 and f32. Adjacent blocks have independent
    // activation scales, so combining their integer sums would lose precision.
    pub const gemm_source =
        \\uint win=threadgroup_position_in_grid.y*3, live=windows[win+2];
        \\if(!live) return;
        \\uint start=windows[win+1], N=w_shape[1], K=x_shape[1], blocks=K/32;
        \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint ox=((lane&1)+((lane>>2)&2))*4, oy=((lane>>1)&3)+((lane>>2)&4);
        \\uint tile=threadgroup_position_in_grid.x*64, col=(sg&1)*32+ox;
        \\uint m=(sg>>1)*16, row=m+oy;
        \\uint r0=start+min(row,live-1), r1=start+min(row+8,live-1);
        \\uint a0=FUSE_ACT?slots[r0]/uint(TOPK):r0, a1=FUSE_ACT?slots[r1]/uint(TOPK):r1;
        \\size_t bank=size_t(windows[win])*N+tile;
        \\threadgroup uint bT_tg[2][8][2][32];
        \\alignas(4) threadgroup uchar exps[2][64];
        \\constexpr auto desc=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
        \\matmul2d<desc,execution_simdgroup> op;
        \\float4 acc[4]={};
        \\for(uint k=0;k<blocks;k++){
        \\    uint buf=k&1;
        \\    size_t wr=bank+(sg&3)*16+oy;
        \\    size_t p=wr*(K/2)+k*16+(sg>>2)*8+ox/2;
        \\    bT_tg[buf][sg][0][lane]=unpack4(*(const device ushort*)(w+p));
        \\    bT_tg[buf][sg][1][lane]=unpack4(*(const device ushort*)(w+p+8*(K/2)));
        \\    if(sg<2) exps[buf][sg*32+lane]=ws[(bank+sg*32+lane)*blocks+k];
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if(m<live){
        \\        auto left=op.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        auto right=op.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\        auto c=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,metal::remove_addrspace_t<decltype(right)>,int32_t>();
        \\        thread uint *ap=(thread uint*)&left, *bp=(thread uint*)&right;
        \\        const device int8_t *x0=x+size_t(a0)*K+k*32+ox;
        \\        const device int8_t *x1=x+size_t(a1)*K+k*32+ox;
        \\        ap[0]=*(const device uint*)x0; ap[1]=*(const device uint*)x1;
        \\        ap[2]=*(const device uint*)(x0+16); ap[3]=*(const device uint*)(x1+16);
        \\        #pragma clang loop unroll(full)
        \\        for(uint j=0;j<8;j++) bp[j]=bT_tg[buf][(j&4)+(sg&1)*2+((j>>1)&1)][j&1][lane];
        \\        op.run(left,right,c);
        \\        float s0=0.5f*xs[size_t(a0)*blocks+k], s1=0.5f*xs[size_t(a1)*blocks+k];
        \\        #pragma clang loop unroll(full)
        \\        for(uint j=0;j<2;j++){
        \\            float4 sw=weight_scale(*(threadgroup uchar4*)(exps[buf]+col+16*j));
        \\            #pragma clang loop unroll(full)
        \\            for(uint i=0;i<4;i++){
        \\                acc[2*j][i]=fma(float(c[8*j+i]),s0*sw[i],acc[2*j][i]);
        \\                acc[2*j+1][i]=fma(float(c[8*j+4+i]),s1*sw[i],acc[2*j+1][i]);
        \\            }
        \\        }
        \\    }
        \\}
        \\if(m>=live) return;
        \\#pragma clang loop unroll(full)
        \\for(uint j=0;j<2;j++){
        \\    uint r=row+j*8;
        \\    float4 lo=acc[j], hi=acc[j+2];
        \\    if(FUSE_ACT){
        \\        lo=relu2(lo,as_type<float>(CLAMP));
        \\        hi=relu2(hi,as_type<float>(CLAMP));
        \\        float4 v=max(lo,hi);
        \\        float peak=max(max(v.x,v.y),max(v.z,v.w));
        \\        peak=max(peak,simd_shuffle_xor(peak,1));
        \\        peak=max(peak,simd_shuffle_xor(peak,8));
        \\        float sx=precise::divide(peak,127.0f);
        \\        if(r<live){
        \\            size_t off=size_t(start+r)*N+tile+col;
        \\            if(ox==0) qs[off/32]=sx;
        \\            *(device char4*)(q+off)=sx==0?char4(0):char4(rint(min(precise::divide(lo,float4(sx)),127.0f)));
        \\            *(device char4*)(q+off+16)=sx==0?char4(0):char4(rint(min(precise::divide(hi,float4(sx)),127.0f)));
        \\        }
        \\    }else if(r<live){
        \\        size_t off=size_t(slots[start+r])*N+tile+col;
        \\        *(device float4*)(pairs+off)=lo;
        \\        *(device float4*)(pairs+off+16)=hi;
        \\    }
        \\}
    ;

    pub const mix_source =
        \\uint i=thread_position_in_grid.x, n=pairs_shape[1], t=i/n;
        \\float sum=0;
        \\for(uint k=0;k<uint(TOPK);k++) sum=fma(weights[t*uint(TOPK)+k],pairs[size_t(t*uint(TOPK)+k)*n+i%n],sum);
        \\out[i]=sum;
    ;

    pub const specs: []const custom.KernelSpec = &.{
        .{
            .name = "m5_mxfp4_quant_act_i8",
            .source = quant_source,
            .inputs = &.{.{ .name = "x", .ty = .{ .param = "X" } }},
            .outputs = &.{ output("q", .int8), output("scales", .float32) },
            .params = &.{.{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }},
        },
        .{
            .name = "m5_mxfp4_sort_routes",
            .source = sort_source,
            .inputs = &.{input("ids", .uint32)},
            .outputs = &.{ output("slots", .uint32), output("windows", .uint32) },
            .params = &.{.{ .name = "EXPERTS", .kind = .fc_int }},
        },
        .{
            .name = "m5_mxfp4_nax_i8_gemm",
            .nax = true,
            .header = gemm_header,
            .source = gemm_source,
            .inputs = &.{ input("x", .int8), input("xs", .float32), input("w", .uint8), input("ws", .uint8), input("slots", .uint32), input("windows", .uint32) },
            .outputs = &.{ output("q", .int8), output("qs", .float32), output("pairs", .float32) },
            .params = &.{ .{ .name = "TOPK", .kind = .fc_int }, .{ .name = "FUSE_ACT", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int } },
        },
        .{
            .name = "m5_mxfp4_mix",
            .source = mix_source,
            .inputs = &.{ input("pairs", .float32), input("weights", .float32) },
            .outputs = &.{output("out", .float32)},
            .params = &.{.{ .name = "TOPK", .kind = .fc_int }},
        },
    };
};
