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
        \\const uint k_base = uint(K_OFFSET) << 7;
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
        \\    rot[j] = rotate_f32(raw, col + k_base, thread_index_in_simdgroup);
        \\  }
        \\  store_a8(rot, (device char*)out, row, threads_per_grid.x/threads, D, tid, threads, maxima);
        \\} else if (ROTATE) {
        \\  const uint off = thread_position_in_grid.y * threads_per_grid.x + i;
        \\  float4 v = float4(reinterpret_cast<const device bfloat4*>(x)[off]);
        \\  float4 c = sc * precise::tanh(v / sc);
        \\  bfloat4 raw = bfloat4(select(c*c, float4(0.f), c < 0.f));
        \\  reinterpret_cast<device bfloat4*>(out)[off] = rotate_bf16(raw, i*4 + k_base, thread_index_in_simdgroup);
        \\} else if (D == 8) {
        \\  if ((((reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(out)) & 15u) == 0u)) {
        \\    const uint4 raw = reinterpret_cast<const device uint4*>(x)[i];
        \\    const bfloat4 v0 = as_type<bfloat4>(raw.xy);
        \\    const bfloat4 v1 = as_type<bfloat4>(raw.zw);
        \\    const float4 c0 = sc * precise::tanh(float4(v0) / sc);
        \\    const float4 c1 = sc * precise::tanh(float4(v1) / sc);
        \\    const bfloat4 o0 = bfloat4(select(c0 * c0, float4(0.f), c0 < 0.0f));
        \\    const bfloat4 o1 = bfloat4(select(c1 * c1, float4(0.f), c1 < 0.0f));
        \\    reinterpret_cast<device uint4*>(out)[i] = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
        \\  } else {
        \\    const size_t base = size_t(i) * 8u;
        \\    #pragma clang loop unroll(full)
        \\    for (uint j = 0; j < 8u; ++j) {
        \\      const float c = sc * precise::tanh(float(x[base + j]) / sc);
        \\      out[base + j] = bfloat16_t(c < 0.0f ? 0.0f : c * c);
        \\    }
        \\  }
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
            .params = &.{ producer_type, .{ .name = "D", .kind = .fc_int, .default_int = 0 }, .{ .name = "ROTATE", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) }, .{ .name = "K_OFFSET", .kind = .fc_int, .default_int = 0 } },
        },
        .{
            .name = "sushi_m5_split_qkv",
            .inputs = &.{input("x", .bfloat16)},
            .outputs = &.{ output("q", .bfloat16), output("k", .bfloat16), output("v", .bfloat16) },
            .params = &.{.{ .name = "Q4", .kind = .fc_int }},
            .source =
            \\const uint c = thread_position_in_grid.x;
            \\const size_t t = thread_position_in_grid.y;
            \\const size_t q8 = size_t(uint(Q4) >> 1);
            \\const size_t stride8 = q8 + 64u;
            \\if ((((reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(q) | reinterpret_cast<size_t>(k) | reinterpret_cast<size_t>(v)) & 15u) == 0u)) {
            \\  const uint4 value = reinterpret_cast<const device uint4*>(x)[t * stride8 + c];
            \\  if (c < q8) reinterpret_cast<device uint4*>(q)[t * q8 + c] = value;
            \\  else if (c < q8 + 32u) reinterpret_cast<device uint4*>(k)[t * 32u + c - q8] = value;
            \\  else reinterpret_cast<device uint4*>(v)[t * 32u + c - q8 - 32u] = value;
            \\} else {
            \\  const size_t q1 = size_t(uint(Q4)) * 4u;
            \\  const size_t stride1 = q1 + 512u;
            \\  const size_t c1 = size_t(c) * 8u;
            \\  const device ushort* xs = reinterpret_cast<const device ushort*>(x) + t * stride1 + c1;
            \\  device ushort* dst = c1 < q1
            \\      ? reinterpret_cast<device ushort*>(q) + t * q1 + c1
            \\      : (c1 < q1 + 256u
            \\          ? reinterpret_cast<device ushort*>(k) + t * 256u + (c1 - q1)
            \\          : reinterpret_cast<device ushort*>(v) + t * 256u + (c1 - q1 - 256u));
            \\  #pragma clang loop unroll(full)
            \\  for (uint j = 0; j < 8u; ++j) dst[j] = xs[j];
            \\}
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
    pub const decoder_header =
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
        \\constant half m5_fp4_lut_h[16] = {
        \\    0.h, 0.5h, 1.h, 1.5h, 2.h, 3.h, 4.h, 6.h,
        \\    -0.h, -0.5h, -1.h, -1.5h, -2.h, -3.h, -4.h, -6.h
        \\};
        \\inline float4 m5_fp4_vec(uint w){
        \\    return float4(half4(m5_fp4_lut_h[w&15u],m5_fp4_lut_h[(w>>4)&15u],m5_fp4_lut_h[(w>>8)&15u],m5_fp4_lut_h[(w>>12)&15u]));
        \\}
        \\inline float2 m5_fp4_pair(uint2 c){
        \\    return float2(half2(m5_fp4_lut_h[c.x&15u],m5_fp4_lut_h[c.y&15u]));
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
        \\uint count=ids_ndim==1?uint(ids_shape[0]):uint(ids_shape[0])*uint(ids_shape[1]);
        \\uint max_e=uint(EXPERTS);
        \\uint e=t<count?ids[t]:max_e;
        \\bool active=t<count && e<max_e;
        \\keys[t]=active?e:max_e;
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\// Every fourth occurrence leads a group. Compact leaders in slot order.
        \\uint rank=0;
        \\if(active){
        \\    for(uint i=0;i<t;i++) rank+=uint(keys[i]==e);
        \\}
        \\uint lead=uint(active && (rank&3)==0);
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
        \\if(e>=uint(expert_h_shape[0])) return;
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
        \\const device uint4 *wb=reinterpret_cast<const device uint4*>(w+bank);
        \\if(width==1 || ns==1){
        \\    uint act_off0=FUSE_ACT?(slots[0]/uint(TOPK))*K:uint(slots[0])*uint(PITCH);
        \\    float2 sum0={};
        \\    if(!meta.mode){
        \\        for(uint b=lane%lanes;b<blocks;b+=lanes){
        \\            uint4 words[2];
        \\            float sw[2];
        \\            #pragma unroll
        \\            for(uint c=0;c<2;c++){
        \\                uint idx=rblk_c[c]+b;
        \\                words[c]=wb[idx];
        \\                sw[c]=m5_scale(scale_ptr[size_t(idx)]);
        \\            }
        \\            #pragma unroll
        \\            for(uint j=0;j<4;j++){
        \\                float4 a,d;
        \\                if constexpr (sizeof(x[0])==2) {
        \\                    if(ACT_ALIGNED16){
        \\                        uint4 raw_act=reinterpret_cast<const device uint4*>(x+act_off0)[4*b+j];
        \\                        a=float4(as_type<bfloat4>(raw_act.xy));
        \\                        d=float4(as_type<bfloat4>(raw_act.zw));
        \\                    } else {
        \\                        const device X4 *act=reinterpret_cast<const device X4*>(x+act_off0)+8*b+2*j;
        \\                        a=float4(act[0]); d=float4(act[1]);
        \\                    }
        \\                } else {
        \\                    const device X4 *act=reinterpret_cast<const device X4*>(x+act_off0)+8*b+2*j;
        \\                    a=float4(act[0]); d=float4(act[1]);
        \\                }
        \\                #pragma unroll
        \\                for(uint c=0;c<2;c++){
        \\                    uint v=words[c][j];
        \\                    sum0[c]=fma(dot(m5_fp4_vec(v),a)+dot(m5_fp4_vec(v>>16),d),sw[c],sum0[c]);
        \\                }
        \\            }
        \\        }
        \\    } else {
        \\        uint pad_c[2]={meta.mode==2?row_c[0]*((4-blocks%4)%4):0u,meta.mode==2?row_c[1]*((4-blocks%4)%4):0u};
        \\        uint orig_c[2]={meta.mode==2?uint(row_base[meta.roff+row_c[0]]):0u,meta.mode==2?uint(row_base[meta.roff+row_c[1]]):0u};
        \\        #pragma clang loop unroll(disable)
        \\        for(uint b=lane%lanes;b<blocks;b+=lanes){
        \\            uint4 words[2];
        \\            float sw[2];
        \\            #pragma unroll
        \\            for(uint c=0;c<2;c++){
        \\                uint idx=rblk_c[c]+b;
        \\                words[c]=wb[idx];
        \\                sw[c]=m5_load_scale(meta,idx,pad_c[c],orig_c[c],scale_ptr,esc_idx,esc_val);
        \\            }
        \\            #pragma unroll
        \\            for(uint j=0;j<4;j++){
        \\                float4 a,d;
        \\                if constexpr (sizeof(x[0])==2) {
        \\                    if(ACT_ALIGNED16){
        \\                        uint4 raw_act=reinterpret_cast<const device uint4*>(x+act_off0)[4*b+j];
        \\                        a=float4(as_type<bfloat4>(raw_act.xy));
        \\                        d=float4(as_type<bfloat4>(raw_act.zw));
        \\                    } else {
        \\                        const device X4 *act=reinterpret_cast<const device X4*>(x+act_off0)+8*b+2*j;
        \\                        a=float4(act[0]); d=float4(act[1]);
        \\                    }
        \\                } else {
        \\                    const device X4 *act=reinterpret_cast<const device X4*>(x+act_off0)+8*b+2*j;
        \\                    a=float4(act[0]); d=float4(act[1]);
        \\                }
        \\                #pragma unroll
        \\                for(uint c=0;c<2;c++){
        \\                    uint v=words[c][j];
        \\                    sum0[c]=fma(dot(m5_fp4_vec(v),a)+dot(m5_fp4_vec(v>>16),d),sw[c],sum0[c]);
        \\                }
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
        \\    if(!meta.mode){
        \\        for(uint b=lane%lanes;b<blocks;b+=lanes){
        \\            uint4 words[2];
        \\            float sw[2];
        \\            #pragma unroll
        \\            for(uint c=0;c<2;c++){
        \\                uint idx=rblk_c[c]+b;
        \\                words[c]=wb[idx];
        \\                sw[c]=m5_scale(scale_ptr[size_t(idx)]);
        \\            }
        \\            #pragma unroll
        \\            for(uint j=0;j<4;j++){
        \\                float4 lo[2],hi[2];
        \\                #pragma unroll
        \\                for(uint c=0;c<2;c++){
        \\                    uint v=words[c][j];
        \\                    lo[c]=m5_fp4_vec(v);
        \\                    hi[c]=m5_fp4_vec(v>>16);
        \\                }
        \\                #pragma unroll
        \\                for(uint s=0;s<width;s++) if(s<ns){
        \\                    float4 a,d;
        \\                    if constexpr (sizeof(x[0])==2) {
        \\                        if(ACT_ALIGNED16){
        \\                            uint4 raw_act=reinterpret_cast<const device uint4*>(x+act_off[s])[4*b+j];
        \\                            a=float4(as_type<bfloat4>(raw_act.xy));
        \\                            d=float4(as_type<bfloat4>(raw_act.zw));
        \\                        } else {
        \\                            const device X4 *act=reinterpret_cast<const device X4*>(x+act_off[s])+8*b+2*j;
        \\                            a=float4(act[0]); d=float4(act[1]);
        \\                        }
        \\                    } else {
        \\                        const device X4 *act=reinterpret_cast<const device X4*>(x+act_off[s])+8*b+2*j;
        \\                        a=float4(act[0]); d=float4(act[1]);
        \\                    }
        \\                    #pragma unroll
        \\                    for(uint c=0;c<2;c++)
        \\                        sum[s][c]=fma(dot(lo[c],a)+dot(hi[c],d),sw[c],sum[s][c]);
        \\                }
        \\            }
        \\        }
        \\    } else {
        \\        uint pad_c[2]={meta.mode==2?row_c[0]*((4-blocks%4)%4):0u,meta.mode==2?row_c[1]*((4-blocks%4)%4):0u};
        \\        uint orig_c[2]={meta.mode==2?uint(row_base[meta.roff+row_c[0]]):0u,meta.mode==2?uint(row_base[meta.roff+row_c[1]]):0u};
        \\        #pragma clang loop unroll(disable)
        \\        for(uint b=lane%lanes;b<blocks;b+=lanes){
        \\            uint4 words[2];
        \\            float sw[2];
        \\            #pragma unroll
        \\            for(uint c=0;c<2;c++){
        \\                uint idx=rblk_c[c]+b;
        \\                words[c]=wb[idx];
        \\                sw[c]=m5_load_scale(meta,idx,pad_c[c],orig_c[c],scale_ptr,esc_idx,esc_val);
        \\            }
        \\            #pragma unroll
        \\            for(uint j=0;j<4;j++){
        \\                float4 lo[2],hi[2];
        \\                #pragma unroll
        \\                for(uint c=0;c<2;c++){
        \\                    uint v=words[c][j];
        \\                    lo[c]=m5_fp4_vec(v);
        \\                    hi[c]=m5_fp4_vec(v>>16);
        \\                }
        \\                #pragma unroll
        \\                for(uint s=0;s<width;s++) if(s<ns){
        \\                    float4 a,d;
        \\                    if constexpr (sizeof(x[0])==2) {
        \\                        if(ACT_ALIGNED16){
        \\                            uint4 raw_act=reinterpret_cast<const device uint4*>(x+act_off[s])[4*b+j];
        \\                            a=float4(as_type<bfloat4>(raw_act.xy));
        \\                            d=float4(as_type<bfloat4>(raw_act.zw));
        \\                        } else {
        \\                            const device X4 *act=reinterpret_cast<const device X4*>(x+act_off[s])+8*b+2*j;
        \\                            a=float4(act[0]); d=float4(act[1]);
        \\                        }
        \\                    } else {
        \\                        const device X4 *act=reinterpret_cast<const device X4*>(x+act_off[s])+8*b+2*j;
        \\                        a=float4(act[0]); d=float4(act[1]);
        \\                    }
        \\                    #pragma unroll
        \\                    for(uint c=0;c<2;c++)
        \\                        sum[s][c]=fma(dot(lo[c],a)+dot(hi[c],d),sw[c],sum[s][c]);
        \\                }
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

    // Four SGs compute one 16x64 MPP tile (64 rows x 64 cols). Each K=32 dot is bounded
    // by 32*127*12 = 48768, exact in i32 and f32; adjacent blocks have independent scales,
    // so integer sums combine only through the per-block FP32 fma.
    pub const nax_source =
        \\uint win=threadgroup_position_in_grid.y*3, live=simd_broadcast_first(windows[win+2]);
        \\if(!live) return;
        \\uint start=simd_broadcast_first(windows[win+1]), e=simd_broadcast_first(windows[win]);
        \\uint width=simd_broadcast_first(expert_h[e]);
        \\uint N=FUSE_ACT?width:uint(L), K=FUSE_ACT?uint(L):width, blocks=K/32;
        \\uint stride=FUSE_ACT?K:uint(PITCH);
        \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup, tid=thread_index_in_threadgroup;
        \\uint ox=((lane&1)+((lane>>2)&2))*4, oy=((lane>>1)&3)+((lane>>2)&4);
        \\uint tile=threadgroup_position_in_grid.x*64;
        \\if(tile>=N) return;
        \\uint m=sg*16, row=m+oy;
        \\uint r0=start+min(row,live-1), r1=start+min(row+8,live-1);
        \\uint a0=FUSE_ACT?slots[r0]/uint(TOPK):r0, a1=FUSE_ACT?slots[r1]/uint(TOPK):r1;
        \\const device uchar *bank=w+size_t(simd_broadcast_first(offs16[e]))*16;
        \\alignas(16) threadgroup int8_t ws_tg[2][2][64*32];
        \\alignas(16) threadgroup float exps[2][2][64];
        \\constexpr auto desc=matmul2d_descriptor(16,64,32,false,true,false,matmul2d_descriptor::mode::multiply);
        \\matmul2d<desc,execution_simdgroup> op;
        \\using bt_t=tensor<threadgroup int8_t,extents<int,32,64>,tensor_inline>;
        \\auto left=op.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();
        \\auto c=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,bt_t,int32_t>();
        \\float4 acc0[4]={}, acc1[4]={};
        \\M5_HOIST_META(scales);
        \\uint lcol=tid>>1, lqhalf=tid&1, wrow=tile+lcol;
        \\bool wvalid=wrow<N;
        \\uint scol=tid&63, st=tid>>6, scale_row=tile+scol;
        \\uint padding=meta.mode==2?scale_row*((4-blocks%4)%4):0;
        \\uint origin=(blocks && meta.mode==2 && scale_row<N)?row_base[meta.roff+scale_row]:0;
        \\for(uint k=0;k<blocks;k+=2){
        \\    uint buf=(k>>1)&1;
        \\    #pragma clang loop unroll(full)
        \\    for(uint t=0;t<2;t++){
        \\        uint block=k+t;
        \\        uint2 pair=uint2(0);
        \\        if(wvalid && block<blocks) pair=*(const device uint2*)(bank+size_t(wrow)*(K/2)+block*16+lqhalf*8);
        \\        uint4 up=uint4(unpack4(ushort(pair.x)),unpack4(ushort(pair.x>>16)),unpack4(ushort(pair.y)),unpack4(ushort(pair.y>>16)));
        \\        *(threadgroup uint4*)(ws_tg[buf][t]+lcol*32+lqhalf*16)=up;
        \\    }
        \\    if(scale_row<N && k+st<blocks){
        \\        exps[buf][st][scol]=m5_load_scale(meta,scale_row*blocks+k+st,padding,origin,scales,esc_idx,esc_val);
        \\    } else
        \\        exps[buf][st][scol]=0.0f;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if(m>=live) continue;
        \\    #pragma clang loop unroll(full)
        \\    for(uint t=0;t<2;t++){
        \\        if(k+t>=blocks) break;
        \\        thread uint *ap=(thread uint*)&left;
        \\        const device int8_t *x0=x+size_t(a0)*stride+(k+t)*32+ox;
        \\        const device int8_t *x1=x+size_t(a1)*stride+(k+t)*32+ox;
        \\        ap[0]=*(const device uint*)x0; ap[1]=*(const device uint*)x1;
        \\        ap[2]=*(const device uint*)(x0+16); ap[3]=*(const device uint*)(x1+16);
        \\        bt_t b_blk(&ws_tg[buf][t][0],extents<int,32,64>(),array<int,2>{1,32});
        \\        float s0=0.5f*xs[size_t(a0)*(stride/32)+(k+t)], s1=0.5f*xs[size_t(a1)*(stride/32)+(k+t)];
        \\        op.run(left,b_blk,c);
        \\        #pragma clang loop unroll(full)
        \\        for(uint nb=0;nb<4;nb++){
        \\            float4 sw=*(threadgroup float4*)(&exps[buf][t][nb*16+ox]);
        \\            float4 lo=float4(float(c[nb*8+0]),float(c[nb*8+1]),float(c[nb*8+2]),float(c[nb*8+3]));
        \\            float4 hi=float4(float(c[nb*8+4]),float(c[nb*8+5]),float(c[nb*8+6]),float(c[nb*8+7]));
        \\            #pragma clang loop unroll(full)
        \\            for(uint i=0;i<4;i++){
        \\                acc0[nb][i]=fma(lo[i],s0*sw[i],acc0[nb][i]);
        \\                acc1[nb][i]=fma(hi[i],s1*sw[i],acc1[nb][i]);
        \\            }
        \\        }
        \\    }
        \\}
        \\if(m>=live) return;
        \\#pragma clang loop unroll(full)
        \\for(uint qhalf=0;qhalf<2;qhalf++){
        \\    if(tile+qhalf*32>=N) continue;
        \\    uint colbase=tile+qhalf*32+ox;
        \\    if(FUSE_ACT){
        \\        float4 v0[2], v1[2];
        \\        v0[0]=relu2(acc0[2*qhalf],as_type<float>(CLAMP)); v0[1]=relu2(acc0[2*qhalf+1],as_type<float>(CLAMP));
        \\        v1[0]=relu2(acc1[2*qhalf],as_type<float>(CLAMP)); v1[1]=relu2(acc1[2*qhalf+1],as_type<float>(CLAMP));
        \\        float4 mx0=max(v0[0],v0[1]), mx1=max(v1[0],v1[1]);
        \\        float p0=max(max(mx0.x,mx0.y),max(mx0.z,mx0.w));
        \\        float p1=max(max(mx1.x,mx1.y),max(mx1.z,mx1.w));
        \\        p0=max(p0,simd_shuffle_xor(p0,1)); p0=max(p0,simd_shuffle_xor(p0,8));
        \\        p1=max(p1,simd_shuffle_xor(p1,1)); p1=max(p1,simd_shuffle_xor(p1,8));
        \\        float sx0=precise::divide(p0,127.0f), sx1=precise::divide(p1,127.0f);
        \\        if(row<live){
        \\            size_t off=size_t(start+row)*uint(PITCH)+colbase;
        \\            if(ox==0) qs[off/32]=sx0;
        \\            *(device char4*)(q+off)=sx0==0?char4(0):char4(rint(min(precise::divide(v0[0],float4(sx0)),127.0f)));
        \\            *(device char4*)(q+off+16)=sx0==0?char4(0):char4(rint(min(precise::divide(v0[1],float4(sx0)),127.0f)));
        \\        }
        \\        if(row+8<live){
        \\            size_t off=size_t(start+row+8)*uint(PITCH)+colbase;
        \\            if(ox==0) qs[off/32]=sx1;
        \\            *(device char4*)(q+off)=sx1==0?char4(0):char4(rint(min(precise::divide(v1[0],float4(sx1)),127.0f)));
        \\            *(device char4*)(q+off+16)=sx1==0?char4(0):char4(rint(min(precise::divide(v1[1],float4(sx1)),127.0f)));
        \\        }
        \\    } else {
        \\        if(row<live){
        \\            size_t off=size_t(slots[start+row])*N+colbase;
        \\            *(device float4*)(pairs+off)=acc0[2*qhalf];
        \\            *(device float4*)(pairs+off+16)=acc0[2*qhalf+1];
        \\        }
        \\        if(row+8<live){
        \\            size_t off=size_t(slots[start+row+8])*N+colbase;
        \\            *(device float4*)(pairs+off)=acc1[2*qhalf];
        \\            *(device float4*)(pairs+off+16)=acc1[2*qhalf+1];
        \\        }
        \\    }
        \\}
    ;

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
            .disambig = "range",
            .source = group_source,
            .inputs = &.{input("ids", .uint32)},
            .outputs = &.{output("groups", .uint32)},
            .params = &.{ .{ .name = "COUNT", .kind = .ignored }, .{ .name = "EXPERTS", .kind = .fc_int } },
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
    pub const scalar = [_]custom.KernelSpec{
        .{
            .name = "sushi_m5_build_coarse2",
            .inputs = &.{ input("w", .int8), input("sc", .float16) },
            .outputs = &.{ output("codes", .uint32), output("scales", .float16) },
            .params = &.{},
            .source =
            \\const uint v=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup;
            \\const uint d=w_shape[1], n=w_shape[0];
            \\const device int8_t* weight_row=w+size_t(v)*size_t(d);
            \\device uint* out_codes=codes+size_t(v)*size_t(d/32);
            \\float sum=0.f;
            \\for(uint j=0;j<d/32;j++){
            \\    float z=float(weight_row[32*j+l])*float(sc[size_t(j/4)*size_t(n)+size_t(v)]);
            \\    sum+=abs(z);
            \\    uint word=uint(static_cast<simd_vote::vote_t>(simd_ballot(z>=0.f)));
            \\    if(l==0) out_codes[j]=word;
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
            \\        ((threadgroup uint*)signs)[j]=~s;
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
            \\const uint4 ns0=active?signs[l]:uint4(0u);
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
            \\    // Software-pipeline row v+step loads across popcount+simd_sum using TG-loaded planes
            \\    // to keep peak registers below Apple10's 64-GPR occupancy cliff.
            \\    const bool active1=l+32u<k;
            \\    uint v=b+sg*stride;
            \\    if(v<n){
            \\        const device uint4* wptr=W+size_t(v)*k+l;
            \\        uint4 a0=wptr[0];
            \\        uint4 b0=active1?wptr[32]:uint4(0u);
            \\        float sv=float(scales[v]);
            \\        for(;v+step<n;v+=step){
            \\            const uint u=v+step;
            \\            const device uint4* nptr=wptr+row_step;
            \\            const uint4 a1=nptr[0];
            \\            const uint4 b1=active1?nptr[32]:uint4(0u);
            \\            const float su=float(scales[u]);
            \\            const uint4 x0=a0^signs[l];
            \\            uint4 c=popcount(x0)+popcount(x0&high[l]);
            \\            if(active1){
            \\                const uint4 y0=b0^signs[l+32u];
            \\                c+=popcount(y0)+popcount(y0&high[l+32u]);
            \\            }
            \\            const float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*sv;
            \\            if(score>best){best=score;id=v;}
            \\            wptr=nptr; a0=a1; b0=b1; sv=su;
            \\        }
            \\        const uint4 x0=a0^signs[l];
            \\        uint4 c=popcount(x0)+popcount(x0&high[l]);
            \\        if(active1){
            \\            const uint4 y0=b0^signs[l+32u];
            \\            c+=popcount(y0)+popcount(y0&high[l+32u]);
            \\        }
            \\        const float score=float(2*int(simd_sum(c.x+c.y+c.z+c.w))-bias)*sv;
            \\        if(score>best){best=score;id=v;}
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
            \\const device int8_t* weight_row=w+size_t(v)*size_t(d);
            \\float acc=0.f;
            \\for(uint j=l*16;j<d;j+=512){
            \\    const device char4* p=(const device char4*)(weight_row+j);
            \\    const device bfloat4* a=(const device bfloat4*)(x+j);
            \\    float z=0.f;
            \\    #pragma unroll
            \\    for(uint k=0;k<4;k++) z+=dot(float4(a[k]),float4(p[k]));
            \\    acc=fma(z,float(sc[size_t(j/128)*size_t(w_shape[0])+size_t(v)]),acc);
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

    const fast6 = fast6_msl;
    pub const build_g1: custom.KernelSpec = .{
        .name = "sushi_m5_build_coarse2_g1",
        .inputs = &.{ input("w", .int32), input("sc", .float32) },
        .outputs = scalar[0].outputs,
        .params = &.{.{ .name = "G", .kind = .fc_int }},
        .header = fast6.G1_HEADER,
        .source =
        \\const uint v=threadgroup_position_in_grid.x, lane=thread_index_in_simdgroup;
        \\const device uint* row=(const device uint*)(w+size_t(v)*w_shape[1]);
        \\const device ushort* meta=(const device ushort*)(row+24*G);
        \\device uint* out_codes=codes+size_t(v)*4u*size_t(G);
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
        \\    out_codes[j]=bits;
        \\}
        \\float mean=simd_sum(sum)/float(128*G);
        \\if(lane==0) scales[v]=half(mean);
        ,
    };

    /// GPUs without NAX keep a BF16 head: its sign bits come from H128-rotated rows, matching the rotated query.
    pub const build_bf16: custom.KernelSpec = .{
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
        \\device uint* out_codes=codes+size_t(v)*size_t(d/32);
        \\float sum=0.f;
        \\for(uint j=0;j<d;j+=128){
        \\    const uint col=j+4*l;
        \\    float4 z=rotate_f32(*(const device bfloat4*)(row+col),col,l);
        \\    sum+=dot(abs(z),float4(1.f));
        \\    uint bits=(uint(z.x>=0.f)|(uint(z.y>=0.f)<<1)|(uint(z.z>=0.f)<<2)|(uint(z.w>=0.f)<<3))<<(4*(l&7));
        \\    bits|=simd_shuffle_xor(bits,ushort(1));
        \\    bits|=simd_shuffle_xor(bits,ushort(2));
        \\    bits|=simd_shuffle_xor(bits,ushort(4));
        \\    if((l&7)==0) out_codes[col/32]=bits;
        \\}
        \\float mean=simd_sum(sum)/float(d);
        \\if(l==0) scales[v]=half(mean);
        ,
    };

    /// Exact BF16 logits of the candidates, summed in the order of the head's rows kernel.
    pub const bf16_rerank: custom.KernelSpec = .{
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
                .{ .name = "WIDTH", .kind = .ct_int, .ints = &.{ 24, 44, 64 } },
                .{ .name = "ROWS", .kind = .ignored },
            },
            .source =
            \\const uint b=threadgroup_position_in_grid.x, l=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
            \\const uint width=codes_shape[1], stride=threadgroups_per_grid.x, k=width/4;
            \\const uint rows=uint(x_shape[0]);
            \\threadgroup uint4 signs[CAP][WIDTH], high[CAP][WIDTH];
            \\threadgroup float peaks[CAP][4];
            \\threadgroup uint winners[CAP][4];
            \\threadgroup int bias[CAP];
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
            \\for(uint r=sg;r<rows;r+=4){
            \\    uint extra=0;
            \\    for(uint j=l;j<width;j+=32) extra+=popcount(((threadgroup uint*)high[r])[j]);
            \\    const int row_bias=int(32*width+simd_sum(extra));
            \\    if(l==0){
            \\        bias[r]=row_bias;
            \\        for(uint s=0;s<4;s++){
            \\            peaks[r][s]=-INFINITY;
            \\            winners[r][s]=0xffffffffu;
            \\        }
            \\    }
            \\}
            \\threadgroup_barrier(mem_flags::mem_threadgroup);
            \\const uint n=uint(codes_shape[0]);
            \\const uint step=4u*stride;
            \\const size_t row_step=size_t(step)*k;
            \\const bool active=l<k;
            \\const device uint4* W=(const device uint4*)codes;
            \\// Stream 1 vocab row per iteration and reuse peaks/winners/bias in TG SRAM to avoid
            \\// Apple10's 96/128-GPR cliffs (~178 GPR spill at CAP=8) and keep alloca at 0 B.
            \\if(WIDTH<=32 || k<=32){
            \\    const device uint4* wptr=W+size_t(b+sg*stride)*k+l;
            \\    for(uint v=b+sg*stride;v<n;v+=step,wptr+=row_step){
            \\        const float sv=float(scales[v]);
            \\        const uint4 a0=active?wptr[0]:uint4(0u);
            \\        for(uint r=0;r<rows;r++){
            \\            const uint4 x0=active?(a0^signs[r][l]):uint4(0u);
            \\            const uint4 c0=popcount(x0)+popcount(x0&(active?high[r][l]:uint4(0u)));
            \\            const float s0=float(2*int(simd_sum(c0.x+c0.y+c0.z+c0.w))-bias[r])*sv;
            \\            if(l==0 && s0>peaks[r][sg]){peaks[r][sg]=s0; winners[r][sg]=v;}
            \\        }
            \\    }
            \\} else {
            \\    const bool active1=(l+32u)<k;
            \\    const device uint4* wptr=W+size_t(b+sg*stride)*k+l;
            \\    for(uint v=b+sg*stride;v<n;v+=step,wptr+=row_step){
            \\        const float sv=float(scales[v]);
            \\        const uint4 a0=wptr[0];
            \\        const uint4 b0=active1?wptr[32]:uint4(0u);
            \\        for(uint r=0;r<rows;r++){
            \\            const uint4 x0=a0^signs[r][l];
            \\            uint4 c0=popcount(x0)+popcount(x0&high[r][l]);
            \\            if(active1){
            \\                const uint4 y0=b0^signs[r][l+32u];
            \\                c0+=popcount(y0)+popcount(y0&high[r][l+32u]);
            \\            }
            \\            const float s0=float(2*int(simd_sum(c0.x+c0.y+c0.z+c0.w))-bias[r])*sv;
            \\            if(l==0 && s0>peaks[r][sg]){peaks[r][sg]=s0; winners[r][sg]=v;}
            \\        }
            \\    }
            \\}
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
            \\x+=size_t(row)*size_t(w_shape[1]);
            \\ids+=size_t(row)*size_t(ids_shape[1]);
            \\scores+=size_t(row)*size_t(ids_shape[1]);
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
    // Norm weights are reloaded after the reduction barrier instead of held live across it, cutting live
    // registers to <64 LOW. The shape check bounds all element offsets to 32 bits.
    pub const read_source =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const size_t row = size_t(threadgroup_position_in_grid.x);
        \\const size_t d = size_t(D);
        \\threadgroup float partial_x[24];
        \\threadgroup float partial_y[24];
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
        \\const uint default_threads = ((D & 3) == 0) ? (D <= 1024 ? 256u : (D <= 2048 ? 512u : 768u)) : (D > 4096 ? 512u : 256u);
        \\const uint threads = ((D & 3) == 0 && D <= 3072) ? default_threads : threads_per_threadgroup.x;
        \\constexpr bool quant = sizeof(*out) == 1;
        \\const bool extra0 = (!quant) && ((ROT_EXTRA & 1) != 0);
        \\const bool extra1 = (!quant) && DUAL && ((ROT_EXTRA & 2) != 0);
        \\const size_t slot_extra0 = DUAL ? 2u : 1u;
        \\const size_t slot_extra1 = DUAL ? (2u + size_t(extra0 ? 1u : 0u)) : 0u;
        \\const size_t n_rows = size_t(streams_shape[0]);
        \\float4 rot[3] = {};
        \\threadgroup float maxima[32];
        \\if (quant && row >= n_rows) {
        \\  device char* bytes = (device char*)out;
        \\  for (uint i=tid; i<d/4; i+=threads) ((device char4*)bytes)[row*(d/4)+i] = char4(0);
        \\  if (!tid) ((device float*)(bytes + (threads_per_grid.x/threads)*d))[row] = 0.f;
        \\  return;
        \\}
        \\const size_t d4 = d / 4;
        \\bfloat4 mixed_x[3], mixed_y[3];
        \\bfloat2 mixed[16];
        \\float2 ss = float2(0.f);
        \\if ((D & 3) == 0) {
        \\  const device float4* s4 = reinterpret_cast<const device float4*>(streams);
        \\  const uint d4_u = uint(d4);
        \\  const size_t row_base4 = (3u * row) * size_t(d4_u);
        \\  if (d4_u <= 768u && d4_u <= threads) {
        \\    bfloat4 mx0 = bfloat4(bfloat16_t(0.f)), my0 = bfloat4(bfloat16_t(0.f));
        \\    if (tid < d4_u) {
        \\      const size_t col = row_base4 + tid;
        \\      const float4 v0 = s4[col];
        \\      const float4 v1 = s4[col + d4_u];
        \\      const float4 v2 = s4[col + 2u * size_t(d4_u)];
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
        \\    ss.x = simd_sum(ss.x);
        \\    if (DUAL) ss.y = simd_sum(ss.y);
        \\    if (!lane) {
        \\      partial_x[sg] = ss.x;
        \\      if (DUAL) partial_y[sg] = ss.y;
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    ss.x = simd_sum(lane < threads/32 ? partial_x[lane] : 0.f);
        \\    if (DUAL) ss.y = simd_sum(lane < threads/32 ? partial_y[lane] : 0.f);
        \\    float2 inv = metal::precise::rsqrt(ss/float(D)+float2(as_type<float>(EPS),as_type<float>(EPS2)));
        \\    if (tid < d4_u) {
        \\      device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
        \\      const size_t out_row = row * size_t(d4_u);
        \\      float4 w0 = float4(reinterpret_cast<const device bfloat4*>(weight)[tid]);
        \\      bfloat4 x = bfloat4(float4(mx0)*inv.x*w0);
        \\      if (quant) rot[0] = rotate_f32(x, tid*4, lane);
        \\      else if (extra0) {
        \\        out4[out_row + tid] = x;
        \\        out4[(row + slot_extra0 * n_rows) * size_t(d4_u) + tid] = rotate_bf16(x, tid*4, lane);
        \\      } else out4[out_row + tid] = ROTATE0 ? rotate_bf16(x, tid*4, lane) : x;
        \\      if (DUAL) {
        \\        const size_t out_row2 = (row + n_rows) * size_t(d4_u);
        \\        float4 w1 = float4(reinterpret_cast<const device bfloat4*>(weight2)[tid]);
        \\        bfloat4 y = bfloat4(float4(my0)*inv.y*w1);
        \\        if (extra1) {
        \\          out4[out_row2 + tid] = y;
        \\          out4[(row + slot_extra1 * n_rows) * size_t(d4_u) + tid] = rotate_bf16(y, tid*4, lane);
        \\        } else out4[out_row2 + tid] = ROTATE1 ? rotate_bf16(y, tid*4, lane) : y;
        \\      }
        \\    }
        \\    if (quant) store_a8(rot, (device char*)out, row, threads_per_grid.x/threads, D, tid, threads, maxima);
        \\    return;
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (uint j=0; j<3; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= d4_u) continue;
        \\    const size_t col = row_base4 + i;
        \\    const float4 v0 = s4[col];
        \\    const float4 v1 = s4[col + d4_u];
        \\    const float4 v2 = s4[col + 2u * size_t(d4_u)];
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
        \\    float2 m2 = float2(float(bx), float(by));
        \\    ss = fma(m2,m2,ss);
        \\  }
        \\}
        \\ss.x = simd_sum(ss.x);
        \\if (DUAL) ss.y = simd_sum(ss.y);
        \\if (!lane) {
        \\  partial_x[sg] = ss.x;
        \\  if (DUAL) partial_y[sg] = ss.y;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\ss.x = simd_sum(lane < threads/32 ? partial_x[lane] : 0.f);
        \\if (DUAL) ss.y = simd_sum(lane < threads/32 ? partial_y[lane] : 0.f);
        \\float2 inv = metal::precise::rsqrt(ss/float(D)+float2(as_type<float>(EPS),as_type<float>(EPS2)));
        \\if ((D & 3) == 0) {
        \\  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
        \\  const uint d4_u = uint(d4);
        \\  const size_t out_row = row * size_t(d4_u);
        \\  const size_t out_row2 = DUAL ? (row + n_rows) * size_t(d4_u) : 0u;
        \\  const size_t out_row_e0 = extra0 ? (row + slot_extra0 * n_rows) * size_t(d4_u) : 0u;
        \\  const size_t out_row_e1 = extra1 ? (row + slot_extra1 * n_rows) * size_t(d4_u) : 0u;
        \\  #pragma clang loop unroll(full)
        \\  for (uint j=0; j<3; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= d4_u) continue;
        \\    float4 w = float4(reinterpret_cast<const device bfloat4*>(weight)[i]);
        \\    bfloat4 x = bfloat4(float4(mixed_x[j])*inv.x*w);
        \\    if (quant) rot[j] = rotate_f32(x, i*4, lane);
        \\    else if (extra0) {
        \\      out4[out_row + i] = x;
        \\      out4[out_row_e0 + i] = rotate_bf16(x, i*4, lane);
        \\    } else out4[out_row + i] = ROTATE0 ? rotate_bf16(x, i*4, lane) : x;
        \\    if (DUAL) {
        \\      float4 w2 = float4(reinterpret_cast<const device bfloat4*>(weight2)[i]);
        \\      bfloat4 y = bfloat4(float4(mixed_y[j])*inv.y*w2);
        \\      if (extra1) {
        \\        out4[out_row2 + i] = y;
        \\        out4[out_row_e1 + i] = rotate_bf16(y, i*4, lane);
        \\      } else out4[out_row2 + i] = ROTATE1 ? rotate_bf16(y, i*4, lane) : y;
        \\    }
        \\  }
        \\} else {
        \\  #pragma unroll
        \\  for (uint j=0; j<16; ++j) {
        \\    uint i = tid + j*threads;
        \\    if (i >= uint(D)) continue;
        \\    float2 y = float2(mixed[j]) * inv;
        \\    out[row*d+i] = bfloat16_t(y.x*float(weight[i]));
        \\    if (DUAL) out[(row+n_rows)*d+i] = bfloat16_t(y.y*float(weight2[i]));
        \\  }
        \\}
        \\if (quant) store_a8(rot, (device char*)out, row, threads_per_grid.x/threads, D, tid, threads, maxima);
    ;

    // Fuses `wide_write` + `wide_read` at mix->ffn and ffn->next_mix boundaries: updates `streams`
    // in place and computes the BF16-rounded RMSNorm read(s) (plus optional H128 rotated copies)
    // from registers without re-reading the 3 FP32 streams from DRAM/L2.
    pub const write_read_source =
        \\const uint lane = thread_index_in_simdgroup;
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint sg = simdgroup_index_in_threadgroup;
        \\const size_t row = size_t(threadgroup_position_in_grid.x);
        \\const size_t d = size_t(D);
        \\const float mf = as_type<float>(MAX_FORGET);
        \\threadgroup float partial_x[24];
        \\threadgroup float partial_y[24];
        \\float w0 = 0.f, w1 = 0.f, w2 = 0.f, r0 = 0.f, r1 = 0.f, r2 = 0.f;
        \\float2 g0 = float2(0.f), g1 = float2(0.f), g2 = float2(0.f);
        \\if (lane == 0u) {
        \\  w0 = 2.f / (1.f + metal::precise::exp(-wr[0]));
        \\  w1 = 2.f / (1.f + metal::precise::exp(-wr[1]));
        \\  w2 = 2.f / (1.f + metal::precise::exp(-wr[2]));
        \\  r0 = fma(-mf, 1.f / (1.f + metal::precise::exp(ret[0])), 1.f);
        \\  r1 = fma(-mf, 1.f / (1.f + metal::precise::exp(ret[1])), 1.f);
        \\  r2 = fma(-mf, 1.f / (1.f + metal::precise::exp(ret[2])), 1.f);
        \\  g0.x = 1.f / (1.f + metal::precise::exp(-logits[0]));
        \\  g1.x = 1.f / (1.f + metal::precise::exp(-logits[1]));
        \\  g2.x = 1.f / (1.f + metal::precise::exp(-logits[2]));
        \\  if (DUAL) {
        \\    g0.y = 1.f / (1.f + metal::precise::exp(-logits2[0]));
        \\    g1.y = 1.f / (1.f + metal::precise::exp(-logits2[1]));
        \\    g2.y = 1.f / (1.f + metal::precise::exp(-logits2[2]));
        \\  }
        \\}
        \\w0 = metal::simd_broadcast(w0, ushort(0));
        \\w1 = metal::simd_broadcast(w1, ushort(0));
        \\w2 = metal::simd_broadcast(w2, ushort(0));
        \\r0 = metal::simd_broadcast(r0, ushort(0));
        \\r1 = metal::simd_broadcast(r1, ushort(0));
        \\r2 = metal::simd_broadcast(r2, ushort(0));
        \\float2 g[3] = {
        \\  metal::simd_broadcast(g0, ushort(0)),
        \\  metal::simd_broadcast(g1, ushort(0)),
        \\  metal::simd_broadcast(g2, ushort(0)),
        \\};
        \\const uint threads = ((D & 3) == 0) ? (D <= 1024 ? 256u : (D <= 2048 ? 512u : 768u)) : (D > 4096 ? 512u : 256u);
        \\const bool extra0 = (ROT_EXTRA & 1) != 0;
        \\const bool extra1 = DUAL && ((ROT_EXTRA & 2) != 0);
        \\const size_t slot_extra0 = DUAL ? 2u : 1u;
        \\const size_t slot_extra1 = DUAL ? (2u + size_t(extra0 ? 1u : 0u)) : 0u;
        \\const size_t n_rows = size_t(update_shape[0]);
        \\const size_t d4 = d / 4;
        \\bfloat4 mixed_x[3], mixed_y[3];
        \\bfloat2 mixed[16];
        \\float2 ss = float2(0.f);
        \\if ((D & 3) == 0) {
        \\  device float4* s4 = reinterpret_cast<device float4*>(streams);
        \\  const device bfloat4* u4 = reinterpret_cast<const device bfloat4*>(update);
        \\  const device bfloat4* e4 = reinterpret_cast<const device bfloat4*>(extra);
        \\  const uint d4_u = uint(d4);
        \\  const size_t d4_sz = size_t(d4_u);
        \\  const size_t u_base4 = row * d4_sz;
        \\  const size_t row_base4 = (3u * row) * d4_sz;
        \\  if (d4_u <= threads) {
        \\    bfloat4 mx0 = bfloat4(bfloat16_t(0.f)), my0 = bfloat4(bfloat16_t(0.f));
        \\    if (tid < d4_u) {
        \\      const size_t tid_sz = size_t(tid);
        \\      float4 u = float4(u4[u_base4 + tid_sz]);
        \\      if (EXTRA) u += float4(e4[u_base4 + tid_sz]);
        \\      const size_t col = row_base4 + tid_sz;
        \\      float4 v = fma(u, float4(w0), s4[col] * float4(r0));
        \\      s4[col] = v;
        \\      float4 mx = fma(float4(g[0].x), v, float4(0.f));
        \\      float4 my = DUAL ? fma(float4(g[0].y), v, float4(0.f)) : float4(0.f);
        \\      v = fma(u, float4(w1), s4[col + d4_sz] * float4(r1));
        \\      s4[col + d4_sz] = v;
        \\      mx = fma(float4(g[1].x), v, mx);
        \\      if (DUAL) my = fma(float4(g[1].y), v, my);
        \\      v = fma(u, float4(w2), s4[col + 2u * d4_sz] * float4(r2));
        \\      s4[col + 2u * d4_sz] = v;
        \\      mx = fma(float4(g[2].x), v, mx);
        \\      mx0 = bfloat4(mx);
        \\      float4 fx = float4(mx0);
        \\      ss.x = dot(fx, fx);
        \\      if (DUAL) {
        \\        my = fma(float4(g[2].y), v, my);
        \\        my0 = bfloat4(my);
        \\        float4 fy = float4(my0);
        \\        ss.y = dot(fy, fy);
        \\      }
        \\    }
        \\    ss.x = simd_sum(ss.x);
        \\    if (DUAL) ss.y = simd_sum(ss.y);
        \\    if (!lane) {
        \\      partial_x[sg] = ss.x;
        \\      if (DUAL) partial_y[sg] = ss.y;
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    ss.x = simd_sum(lane < threads/32 ? partial_x[lane] : 0.f);
        \\    if (DUAL) ss.y = simd_sum(lane < threads/32 ? partial_y[lane] : 0.f);
        \\    float2 inv = metal::precise::rsqrt(ss/float(D)+float2(as_type<float>(EPS),as_type<float>(EPS2)));
        \\    if (tid < d4_u) {
        \\      const size_t tid_sz = size_t(tid);
        \\      device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
        \\      const size_t out_row = row * d4_sz;
        \\      float4 wt0 = float4(reinterpret_cast<const device bfloat4*>(weight)[tid_sz]);
        \\      bfloat4 x = bfloat4(float4(mx0)*inv.x*wt0);
        \\      if (extra0) {
        \\        out4[out_row + tid_sz] = x;
        \\        out4[(row + slot_extra0 * n_rows) * d4_sz + tid_sz] = rotate_bf16(x, tid*4, lane);
        \\      } else out4[out_row + tid_sz] = ROTATE0 ? rotate_bf16(x, tid*4, lane) : x;
        \\      if (DUAL) {
        \\        const size_t out_row2 = (row + n_rows) * d4_sz;
        \\        float4 wt1 = float4(reinterpret_cast<const device bfloat4*>(weight2)[tid_sz]);
        \\        bfloat4 y = bfloat4(float4(my0)*inv.y*wt1);
        \\        if (extra1) {
        \\          out4[out_row2 + tid_sz] = y;
        \\          out4[(row + slot_extra1 * n_rows) * d4_sz + tid_sz] = rotate_bf16(y, tid*4, lane);
        \\        } else out4[out_row2 + tid_sz] = ROTATE1 ? rotate_bf16(y, tid*4, lane) : y;
        \\      }
        \\    }
        \\    return;
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (uint j=0; j<3; ++j) {
        \\    const size_t i_sz = size_t(tid) + size_t(j)*size_t(threads);
        \\    if (i_sz >= d4_sz) continue;
        \\    float4 u = float4(u4[u_base4 + i_sz]);
        \\    if (EXTRA) u += float4(e4[u_base4 + i_sz]);
        \\    const size_t col = row_base4 + i_sz;
        \\    float4 v = fma(u, float4(w0), s4[col] * float4(r0));
        \\    s4[col] = v;
        \\    float4 mx = fma(float4(g[0].x), v, float4(0.f));
        \\    float4 my = DUAL ? fma(float4(g[0].y), v, float4(0.f)) : float4(0.f);
        \\    v = fma(u, float4(w1), s4[col + d4_sz] * float4(r1));
        \\    s4[col + d4_sz] = v;
        \\    mx = fma(float4(g[1].x), v, mx);
        \\    if (DUAL) my = fma(float4(g[1].y), v, my);
        \\    v = fma(u, float4(w2), s4[col + 2u * d4_sz] * float4(r2));
        \\    s4[col + 2u * d4_sz] = v;
        \\    mx = fma(float4(g[2].x), v, mx);
        \\    mixed_x[j] = bfloat4(mx);
        \\    float4 fx = float4(mixed_x[j]);
        \\    ss.x += dot(fx,fx);
        \\    if (DUAL) {
        \\      my = fma(float4(g[2].y), v, my);
        \\      mixed_y[j] = bfloat4(my);
        \\      float4 fy = float4(mixed_y[j]);
        \\      ss.y += dot(fy,fy);
        \\    }
        \\  }
        \\} else {
        \\  const float ws[3] = {w0, w1, w2};
        \\  const float rs[3] = {r0, r1, r2};
        \\  #pragma unroll
        \\  for (uint j=0; j<16; ++j) {
        \\    const size_t i_sz = size_t(tid) + size_t(j)*size_t(threads);
        \\    if (i_sz >= d) continue;
        \\    float u = float(update[row*d+i_sz]);
        \\    if (EXTRA) u += float(extra[row*d+i_sz]);
        \\    float2 m = float2(0.f);
        \\    for (uint s=0; s<3; ++s) {
        \\      const size_t idx = (3u*row+size_t(s))*d+i_sz;
        \\      const float nv = fma(u, ws[s], streams[idx] * rs[s]);
        \\      streams[idx] = nv;
        \\      m = fma(g[s], float2(nv), m);
        \\    }
        \\    bfloat16_t bx = bfloat16_t(m.x);
        \\    bfloat16_t by = DUAL ? bfloat16_t(m.y) : bfloat16_t(0.f);
        \\    mixed[j] = bfloat2(bx,by);
        \\    float2 m2 = float2(float(bx), float(by));
        \\    ss = fma(m2,m2,ss);
        \\  }
        \\}
        \\ss.x = simd_sum(ss.x);
        \\if (DUAL) ss.y = simd_sum(ss.y);
        \\if (!lane) {
        \\  partial_x[sg] = ss.x;
        \\  if (DUAL) partial_y[sg] = ss.y;
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\ss.x = simd_sum(lane < threads/32 ? partial_x[lane] : 0.f);
        \\if (DUAL) ss.y = simd_sum(lane < threads/32 ? partial_y[lane] : 0.f);
        \\float2 inv = metal::precise::rsqrt(ss/float(D)+float2(as_type<float>(EPS),as_type<float>(EPS2)));
        \\if ((D & 3) == 0) {
        \\  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
        \\  const size_t d4_sz = d4;
        \\  const size_t out_row = row * d4_sz;
        \\  const size_t out_row_e0 = extra0 ? (row + slot_extra0 * n_rows) * d4_sz : 0u;
        \\  #pragma clang loop unroll(full)
        \\  for (uint j=0; j<3; ++j) {
        \\    const size_t i_sz = size_t(tid) + size_t(j)*size_t(threads);
        \\    if (i_sz >= d4_sz) continue;
        \\    const uint i4 = uint(i_sz) * 4u;
        \\    float4 wt = float4(reinterpret_cast<const device bfloat4*>(weight)[i_sz]);
        \\    bfloat4 x = bfloat4(float4(mixed_x[j])*inv.x*wt);
        \\    if (extra0) {
        \\      out4[out_row + i_sz] = x;
        \\      out4[out_row_e0 + i_sz] = rotate_bf16(x, i4, lane);
        \\    } else out4[out_row + i_sz] = ROTATE0 ? rotate_bf16(x, i4, lane) : x;
        \\  }
        \\  if (DUAL) {
        \\    const size_t out_row2 = (row + n_rows) * d4_sz;
        \\    const size_t out_row_e1 = extra1 ? (row + slot_extra1 * n_rows) * d4_sz : 0u;
        \\    #pragma clang loop unroll(full)
        \\    for (uint j=0; j<3; ++j) {
        \\      const size_t i_sz = size_t(tid) + size_t(j)*size_t(threads);
        \\      if (i_sz >= d4_sz) continue;
        \\      const uint i4 = uint(i_sz) * 4u;
        \\      float4 wt2 = float4(reinterpret_cast<const device bfloat4*>(weight2)[i_sz]);
        \\      bfloat4 y = bfloat4(float4(mixed_y[j])*inv.y*wt2);
        \\      if (extra1) {
        \\        out4[out_row2 + i_sz] = y;
        \\        out4[out_row_e1 + i_sz] = rotate_bf16(y, i4, lane);
        \\      } else out4[out_row2 + i_sz] = ROTATE1 ? rotate_bf16(y, i4, lane) : y;
        \\    }
        \\  }
        \\} else {
        \\  #pragma unroll
        \\  for (uint j=0; j<16; ++j) {
        \\    const size_t i_sz = size_t(tid) + size_t(j)*size_t(threads);
        \\    if (i_sz >= d) continue;
        \\    float2 y = float2(mixed[j]) * inv;
        \\    out[row*d+i_sz] = bfloat16_t(y.x*float(weight[i_sz]));
        \\    if (DUAL) out[(row+n_rows)*d+i_sz] = bfloat16_t(y.y*float(weight2[i_sz]));
        \\  }
        \\}
    ;

    /// Fused write+read descriptor (registered in `specs` for offline metallib + runtime lookup).
    pub const write_read_spec: custom.KernelSpec = .{
        .header = mlp.rotation_header,
        .name = "sushi_mistral5_wide_write_read",
        .source = write_read_source,
        .inputs = &.{
            .{ .name = "update", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "extra", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "wr", .ty = .{ .fixed = .float32 } },
            .{ .name = "ret", .ty = .{ .fixed = .float32 } },
            .{ .name = "logits", .ty = .{ .fixed = .float32 } },
            .{ .name = "weight", .ty = .{ .fixed = .bfloat16 } },
            .{ .name = "logits2", .ty = .{ .fixed = .float32 } },
            .{ .name = "weight2", .ty = .{ .fixed = .bfloat16 } },
        },
        .outputs = &.{
            .{ .name = "streams", .ty = .{ .fixed = .float32 } },
            .{ .name = "out", .ty = .{ .fixed = .bfloat16 } },
        },
        .params = &.{
            .{ .name = "ROTATE0", .kind = .fc_bool },
            .{ .name = "ROTATE1", .kind = .fc_bool },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "MAX_FORGET", .kind = .fc_int, .default_int = @bitCast(@as(f32, 0.1)) },
            .{ .name = "EXTRA", .kind = .fc_bool },
            .{ .name = "EPS", .kind = .fc_int },
            .{ .name = "EPS2", .kind = .fc_int },
            .{ .name = "DUAL", .kind = .fc_bool },
            .{ .name = "ROT_EXTRA", .kind = .fc_int, .default_int = 0, .ints = &.{ 0, 1, 2, 3 } },
        },
    };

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
        }, .outputs = &mlp.producer_out, .params = &.{ mlp.producer_type, .{ .name = "ROTATE0", .kind = .fc_bool }, .{ .name = "ROTATE1", .kind = .fc_bool }, .{ .name = "D", .kind = .fc_int }, .{ .name = "EPS", .kind = .fc_int }, .{ .name = "EPS2", .kind = .fc_int }, .{ .name = "DUAL", .kind = .fc_bool }, .{ .name = "ROT_EXTRA", .kind = .fc_int, .default_int = 0, .ints = &.{ 0, 1, 2, 3 } } } },
        write_read_spec,
    };
};

pub const gdp = struct {
    const updates = 3;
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
    pub const conv_setup =
        \\const uint c = thread_position_in_grid.x * 4;
        \\const uint q_dim = uint(HEADS) * 128u;
        \\const uint qk_dim = 4u * q_dim;
        \\const size_t ch = size_t(HEADS) * 704u;
        \\const uint k_dim = 3u * q_dim;
        \\const uint v_dim = uint(HEADS) * 192u;
        \\const device bfloat16_t* src = PACKED || c < q_dim ? q : (c < qk_dim ? k : v);
        \\const size_t src_stride = PACKED ? size_t(HEADS)*772u : c < q_dim ? q_dim : (c < qk_dim ? k_dim : v_dim);
        \\const size_t src_col = PACKED || c < q_dim ? c : (c < qk_dim ? c - q_dim : c - qk_dim);
    ;
    pub const conv_filter =
        \\if ((reinterpret_cast<size_t>(filter) & 15u) == 0u) {
        \\  const device uint4* fptr = reinterpret_cast<const device uint4*>(filter) + (c >> 1);
        \\  const uint4 f0 = fptr[0];
        \\  const uint4 f1 = fptr[1];
        \\  #pragma clang loop unroll(full)
        \\  for (uint r=0; r<4; ++r) {
        \\    w[r] = float4(
        \\      float(as_type<bfloat4>(f0.xy)[r]),
        \\      float(as_type<bfloat4>(f0.zw)[r]),
        \\      float(as_type<bfloat4>(f1.xy)[r]),
        \\      float(as_type<bfloat4>(f1.zw)[r]));
        \\  }
        \\} else {
        \\  for (uint j=0; j<4; ++j) {
        \\    float4 taps = float4(reinterpret_cast<const device bfloat4*>(filter)[c+j]);
        \\    for (uint r=0; r<4; ++r) w[r][j] = taps[r];
        \\  }
        \\}
    ;
    const conv_init = conv_setup ++ "\n" ++
        \\device float4* history = reinterpret_cast<device float4*>(hist);
        \\float4 p[3], w[4];
        \\for (uint r=0; r<3; ++r) p[r] = t0 != 0
        \\  ? float4(*reinterpret_cast<const device bfloat4*>(src+(t0-3+r)*src_stride+src_col))
        \\  : COLD ? float4(0.f) : history[(r*ch+c)/4];
    ++ "\n" ++ conv_filter;
    pub const conv_step =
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
    ;
    const conv_row = conv_step ++ "\n}";
    const conv_store =
        \\for (uint r=0; r<3; ++r)
        \\  history[(r*ch+c)/4]=p[r];
    ;

    // One SIMD group per state row. Prefill keeps the row
    // in registers across the entire chunk, with no scratch for expanded GDN steps.
    pub const step_source = step_init ++ "\nfor (int t=0; t<z_shape[0]; ++t) {\n" ++ step_body ++ "\nif (COMMIT_STATE) " ++ step_store;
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
        \\const float dt_bias = bias[head];
        \\const size_t q_base = size_t(head * 32u) + lane;
        \\const size_t k_base = q_dim / 4 + size_t(head * 96u) + lane;
        \\const size_t v_base = qk_dim + size_t(head * 192u) + (i & 63u);
        \\const uint head_b = head * 3u;
    ;
    const step_body =
        \\  const size_t base = size_t(t)*ch;
        \\  float x = float(decay[(PACKED ? size_t(t)*772u+768u : size_t(t))*h_cnt+head]) + dt_bias;
        \\  float g = rate * (x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
        \\  if (BOUNDED) g = max(g,as_type<float>(LOWER));
        \\  s *= metal::precise::exp(g);
        \\  const size_t b_base = (PACKED ? size_t(t)*772u+769u : size_t(t)*3u)*h_cnt+head_b;
        \\  #pragma clang loop unroll(full)
        \\  for (uint h=0; h<3; ++h) {
        \\    float4 key = z4[base/4+k_base+32u*h];
        \\    float v = z[base+v_base+size_t(64u*h)];
        \\    float b = 1.f/(1.f+metal::precise::exp(-float(beta[b_base+h])));
        \\    float delta = (v-simd_sum(dot(s,key)))*b;
        \\    s = fma(key,float4(delta),s);
        \\  }
        \\  float4 q = z4[base/4+q_base];
        \\  float y = simd_sum(dot(s,q));
        \\  if (!lane) result[size_t(t)*out_dim+i]=y;
        \\}
    ;
    const step_row = step_body ++ "\n" ++ step_store;
    const step_store =
        \\state4[i*32+lane]=s;
    ;

    pub const gate_source =
        \\const size_t c = thread_position_in_grid.x;
        \\const size_t row = thread_position_in_grid.y;
        \\const size_t i = row*size_t(HEADS)*32u+c;
        \\const size_t off = PACKED ? (row*386u+352u)*size_t(HEADS)+c : i;
        \\float2 y = reinterpret_cast<const device float2*>(result)[i];
    ++ "\n" ++ gate_body;

    pub const gate_body =
        \\float2 g = float2(reinterpret_cast<const device bfloat2*>(wo_gate)[off]);
        \\g *= 1.f/(1.f+metal::precise::exp(-g));
        \\if (!BEFORE) y *= g;
        \\y *= metal::precise::rsqrt(simd_sum(dot(y,y))/64.f + as_type<float>(EPS));
        \\y *= float2(reinterpret_cast<const device bfloat2*>(weight)[c]);
        \\if (BEFORE) y *= g;
        \\reinterpret_cast<device bfloat2*>(out)[i]=bfloat2(y);
    ;

    pub const wave = 8;
    const digits = "01234567";

    pub fn slotInputs(comptime prefix: []const u8) [wave]custom.InputSlot {
        var out: [wave]custom.InputSlot = undefined;
        for (0..wave) |i| out[i] = input(prefix ++ digits[i .. i + 1], .float32);
        return out;
    }

    pub fn slotOutputs(comptime prefix: []const u8) [wave]custom.OutputSlot {
        var out: [wave]custom.OutputSlot = undefined;
        for (0..wave) |i| out[i] = output(prefix ++ digits[i .. i + 1], .float32);
        return out;
    }

    pub fn slotSelect(comptime ty: []const u8, comptime dst: []const u8, comptime prefix: []const u8) []const u8 {
        var s: []const u8 = ty ++ " " ++ dst ++ " = ";
        for (0..wave) |i| {
            const digit = digits[i .. i + 1];
            s = s ++ (if (i == wave - 1) prefix ++ digit ++ ";\n" else "slot_id==" ++ digit ++ " ? " ++ prefix ++ digit ++ " : ");
        }
        return s;
    }

    fn step1Householder() []const u8 {
        var s: []const u8 = "";
        for (0..updates) |h| {
            const d = digits[h .. h + 1];
            s = s ++ "  {\n" ++
                "    const float d0 = (v" ++ d ++ "[c0]-simd_sum(dot(s0,k" ++ d ++ ")))*beta" ++ d ++ ";\n" ++
                "    const float d1 = (v" ++ d ++ "[c1]-simd_sum(dot(s1,k" ++ d ++ ")))*beta" ++ d ++ ";\n" ++
                "    s0 = fma(k" ++ d ++ ",float4(d0),s0);\n" ++
                "    s1 = fma(k" ++ d ++ ",float4(d1),s1);\n" ++
                "  }\n";
        }
        return s;
    }

    // Bind the last live slot again for padding. Only live lanes of grid.y run.
    fn batchSpec(comptime serial: custom.KernelSpec, comptime init: []const u8, comptime body: []const u8) custom.KernelSpec {
        const out = slotOutputs("slot") ++ [_]custom.OutputSlot{serial.outputs[1]};
        return .{
            .name = serial.name ++ "_batch",
            .inputs = serial.inputs ++ &[_]custom.InputSlot{input("meta", .uint32)},
            .outputs = &out,
            .params = serial.params[0..1] ++ serial.params[2..],
            .source =
            \\const uint slot_id = thread_position_in_grid.y;
            \\const int t = int(meta[0]+slot_id);
            \\const bool COLD = (meta[1] & (1u<<slot_id)) != 0;
            ++ "\n" ++ slotSelect("device float*", serial.outputs[0].name, "slot") ++ init ++ "\n{\n" ++ body,
        };
    }

    const serial_specs = [_]custom.KernelSpec{
        .{
            .name = "sushi_mistral5_gdp_conv",
            .source = conv_source,
            .inputs = &.{ input("q", .bfloat16), input("k", .bfloat16), input("v", .bfloat16), input("filter", .bfloat16) },
            .outputs = &.{ output("hist", .float32), output("z", .float32) },
            .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "COLD", .kind = .fc_bool }, .{ .name = "PACKED", .kind = .fc_bool } },
        },
        .{
            .name = "sushi_mistral5_gdp_step",
            .source = step_source,
            .inputs = &.{ input("z", .float32), input("decay", .bfloat16), input("beta", .bfloat16), input("alog", .float32), input("bias", .float32) },
            .outputs = &.{ output("state", .float32), output("result", .float32) },
            .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "COLD", .kind = .fc_bool }, .{ .name = "BOUNDED", .kind = .fc_bool }, .{ .name = "LOWER", .kind = .fc_int }, .{ .name = "PACKED", .kind = .fc_bool } },
        },
        .{
            .name = "sushi_mistral5_gdp_gate",
            .source = gate_source,
            .inputs = &.{ input("result", .float32), input("wo_gate", .bfloat16), input("weight", .bfloat16) },
            .outputs = &.{output("out", .bfloat16)},
            .params = &.{ .{ .name = "HEADS", .kind = .fc_int }, .{ .name = "BEFORE", .kind = .fc_bool }, .{ .name = "EPS", .kind = .fc_int }, .{ .name = "PACKED", .kind = .fc_bool } },
        },
        // One group owns a complete head for the gate's 32-lane float2 reduction.
        .{
            .name = "sushi_m5_gdp_step1",
            .inputs = &.{ input("packed_in", .bfloat16), input("filter", .bfloat16), input("alog", .float32), input("bias", .float32), input("weight", .bfloat16) },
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
            ++ "\n" ++ step1Householder() ++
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

    pub const specs = blk: {
        var serial = serial_specs;
        serial[1].params = serial_specs[1].params ++ &[_]custom.ParamSpec{.{ .name = "COMMIT_STATE", .kind = .fc_bool }};
        break :blk serial ++ [_]custom.KernelSpec{
            batchSpec(serial_specs[0], "const size_t t0 = 0;\n" ++ conv_init, conv_row ++ "\n" ++ conv_store),
            batchSpec(serial_specs[1], step_init, step_row),
        };
    };
};

pub const gdp_prefill = struct {
    const step = gdp.specs[1];

    const dt_body =
        \\      const float4 db = db_s[dt];
        \\      s0 *= db.x;
        \\      s1 *= db.x;
        \\      #pragma clang loop unroll(full)
        \\      for (uint h = 0u; h < 3u; ++h) {
        \\        const float4 key = qk_s[dt][h + 1u][lane];
        \\        const float2 vp = v_s[dt][h][sg];
        \\        const float b_t = h == 0u ? db.y : (h == 1u ? db.z : db.w);
        \\        const float delta0 = (vp.x - simd_sum(dot(s0, key))) * b_t;
        \\        const float delta1 = (vp.y - simd_sum(dot(s1, key))) * b_t;
        \\        s0 = fma(key, float4(delta0), s0);
        \\        s1 = fma(key, float4(delta1), s1);
        \\      }
        \\      const float4 qv = qk_s[dt][0][lane];
        \\      const float y0 = simd_sum(dot(s0, qv));
        \\      const float y1 = simd_sum(dot(s1, qv));
        \\      if (!lane) *reinterpret_cast<device float2*>(result + size_t(t0 + dt) * out_dim + i0) = float2(y0, y1);
    ;

    pub const specs = [_]custom.KernelSpec{.{
        .name = "sushi_mistral5_gdp_step_prefill",
        .inputs = step.inputs,
        .outputs = step.outputs,
        .params = step.params,
        .source =
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint tg = threadgroup_position_in_grid.x;
        \\const uint head = tg >> 2u;
        \\const uint sg = tid >> 5u;
        \\const uint lane = tid & 31u;
        \\const uint dv_row0 = (tg & 3u) * 16u + sg * 2u;
        \\const uint i0 = head * 64u + dv_row0;
        \\const uint h_cnt = uint(HEADS);
        \\const size_t ch = size_t(h_cnt) * 704u, out_dim = size_t(h_cnt) * 64u;
        \\const uint T = uint(z_shape[0]);
        \\threadgroup float4 qk_s[4][4][32];
        \\threadgroup float4 db_s[4];
        \\threadgroup float2 v_s[4][3][8];
        \\device float4* state4 = reinterpret_cast<device float4*>(state);
        \\float4 s0 = COLD ? float4(0.f) : state4[size_t(i0) * 32u + lane];
        \\float4 s1 = COLD ? float4(0.f) : state4[size_t(i0 + 1u) * 32u + lane];
        \\for (uint t0 = 0u; t0 < T; t0 += 4u) {
        \\  const uint tb = min(4u, T - t0);
        \\  // Each SIMD group copies one contiguous Q or K vector per pass (2 full passes for tb==4).
        \\  for (uint slot = tid; slot < tb * 128u; slot += 256u) {
        \\    const uint dt = slot >> 7u;
        \\    const uint plane = (slot >> 5u) & 3u;
        \\    const uint offset = plane == 0u ? head * 128u : h_cnt * 128u + head * 384u + (plane - 1u) * 128u;
        \\    qk_s[dt][plane][lane] = *reinterpret_cast<const device float4*>(z + size_t(t0 + dt) * ch + offset + lane * 4u);
        \\  }
        \\  // Preload V rows into threadgroup SRAM (1 coalesced pass; uniform broadcast per SG).
        \\  if (tid < tb * 24u) {
        \\    const uint dt = tid / 24u;
        \\    const uint rem = tid - dt * 24u;
        \\    const uint h = rem >> 3u;
        \\    const uint sg_v = rem & 7u;
        \\    const uint row_v = (tg & 3u) * 16u + sg_v * 2u;
        \\    const size_t vb = size_t(t0 + dt) * ch + size_t(h_cnt * 512u + head * 192u + row_v + h * 64u);
        \\    v_s[dt][h][sg_v] = *reinterpret_cast<const device float2*>(z + vb);
        \\  }
        \\  // Compute decay and betas once per token (uniform broadcast across all 8 SGs).
        \\  if (tid >= 224u && tid < 224u + tb) {
        \\    const uint dt = tid - 224u;
        \\    const size_t row_t = size_t(t0 + dt);
        \\    const float x = float(decay[(PACKED ? row_t * 772u + 768u : row_t) * size_t(h_cnt) + head]) + bias[head];
        \\    float g = -metal::precise::exp(alog[head]) * (x > 20.f ? x : metal::precise::log(1.f + metal::precise::exp(x)));
        \\    if (BOUNDED) g = max(g, as_type<float>(LOWER));
        \\    const size_t b_base = (PACKED ? row_t * 772u + 769u : row_t * 3u) * size_t(h_cnt) + head * 3u;
        \\    db_s[dt] = float4(
        \\      metal::precise::exp(g),
        \\      1.f / (1.f + metal::precise::exp(-float(beta[b_base + 0u]))),
        \\      1.f / (1.f + metal::precise::exp(-float(beta[b_base + 1u]))),
        \\      1.f / (1.f + metal::precise::exp(-float(beta[b_base + 2u]))));
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint dt = 0u; dt < tb; ++dt) {
        ++ "\n" ++ dt_body ++ "\n" ++
            \\  }
            \\  if (t0 + 4u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
            \\}
            \\if (COMMIT_STATE) {
            \\  state4[size_t(i0) * 32u + lane] = s0;
            \\  state4[size_t(i0 + 1u) * 32u + lane] = s1;
            \\}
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
            \\  *reinterpret_cast<device float4*>(hist_seq+(t0*3+r)*ch+c)=p[r];
        ++ "\n" ++ spec.source[start..end] ++ "\n" ++
            \\  if (size_t(t + 1) < count) {
            \\    for (uint r=0; r<3; ++r)
            \\      *reinterpret_cast<device float4*>(hist_seq+((t0+size_t(t + 1))*3+r)*ch+c)=p[r];
            \\  }
            \\}
            \\if (t0 + count == total) {
            \\  for (uint r=0; r<3; ++r)
            \\    *reinterpret_cast<device float4*>(post_hist+r*ch+c)=p[r];
            \\}
        ;
        spec.outputs = spec.outputs ++ &[_]custom.OutputSlot{
            output("hist_seq", .float32),
            output("post_hist", .float32),
        };
        return spec;
    }

    pub const specs = [_]custom.KernelSpec{
        convTrace(),
        .{
            .name = "sushi_mistral5_gdp_step_trace",
            .inputs = gdp.specs[1].inputs,
            .outputs = gdp.specs[1].outputs ++ &[_]custom.OutputSlot{output("post", .float32)},
            .params = gdp.serial_specs[1].params,
            .source = stepTraceSource(false),
        },
        convTraceBatch(),
        stepTraceBatch(),
        stepTraceFused(),
    };

    const wave = gdp.wave;

    fn convTraceBatch() custom.KernelSpec {
        const inputs = gdp.specs[0].inputs ++ &[_]custom.InputSlot{input("meta", .uint32)} ++ gdp.slotInputs("hist");
        const outputs = [_]custom.OutputSlot{
            output("z", .float32),
            output("hist_seq", .float32),
            output("gates", .bfloat16),
        } ++ gdp.slotOutputs("post_hist");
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
            ++ "\n" ++ gdp.slotSelect("const device float*", "hist_in", "hist") ++
                gdp.slotSelect("device float*", "post_hist_out", "post_hist") ++
                gdp.conv_setup ++ "\n" ++
                \\const device float4* history = reinterpret_cast<const device float4*>(hist_in);
                \\float4 p[3], w[4];
                \\for (uint r = 0; r < 3; ++r) p[r] = COLD ? float4(0.f) : history[(r * ch + c) / 4];
            ++ "\n" ++ gdp.conv_filter ++ "\n" ++
                \\const size_t hs_base = size_t(slot_id) * size_t(T) * 3u * ch;
                \\for (uint r = 0; r < 3; ++r)
                \\  *reinterpret_cast<device float4*>(hist_seq + hs_base + r * ch + c) = p[r];
                \\for (uint t = 0; t < T; ++t) {
            ++ "\n" ++ gdp.conv_step ++ "\n" ++
                \\  if (t + 1u < T) {
                \\    for (uint r = 0; r < 3; ++r)
                \\      *reinterpret_cast<device float4*>(hist_seq + hs_base + (size_t(t + 1u) * 3u + r) * ch + c) = p[r];
                \\  }
                \\}
                \\for (uint r = 0; r < 3; ++r)
                \\  *reinterpret_cast<device float4*>(post_hist_out + r * ch + c) = p[r];
                \\const uint h_cnt = uint(HEADS);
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

    // Replay binds a shorter z view against the original gate rows. Both paths keep
    // eight value rows per group and stage four tokens of Q/K in exactly 8 KiB.
    fn stepTraceSource(comptime batched: bool) []const u8 {
        return
        \\const uint tid = thread_position_in_threadgroup.x, lane = tid % 32;
        ++ (if (batched)
            "\nconst uint slot_id = thread_position_in_grid.y;\n" ++
                "const uint T = meta[2];\n" ++
                "const size_t t_wave_base = size_t(meta[0]);\n" ++
                "const size_t t_slot_off = size_t(slot_id) * size_t(T);\n" ++
                "const bool COLD = (meta[1] & (1u << slot_id)) != 0;\n" ++
                gdp.slotSelect("const device float*", "state_in", "state") ++
                gdp.slotSelect("device float*", "post_out", "post") ++
                "const device float4* live = reinterpret_cast<const device float4*>(state_in);\n"
        else
            "\nconst uint T = uint(z_shape[0]);\n" ++
                "const bool replay = T < uint(decay_shape[0]);\n" ++
                "device float4* live = reinterpret_cast<device float4*>(state);\n") ++
            \\const uint i = thread_position_in_grid.x / 32, head = i / 64;
            \\const uint row = i & 63u;
            \\const uint heads = uint(HEADS);
            \\const size_t h_cnt = size_t(heads);
            \\const size_t ch = h_cnt * 704u, q_dim = h_cnt * 128u;
            \\const size_t out_dim = h_cnt * 64u;
            \\const size_t head_q_off = size_t(head) * 128u;
            \\const size_t head_k_off = q_dim + size_t(head) * 384u;
            \\const size_t head_v_off = 4u * q_dim + size_t(head) * 192u + size_t(row);
            \\const size_t head_b_off = size_t(head) * 3u;
            \\threadgroup float4 tile[4][4][32];
            \\float4 s = COLD ? float4(0.f) : live[i * 32 + lane];
            \\const float rate = -metal::precise::exp(alog[head]);
            \\const float dt_bias = bias[head];
            \\for (uint t0 = 0; t0 < T; t0 += 4) {
            \\  const uint tb = min(4u, T - t0);
            \\  for (uint slot = tid; slot < tb * 128; slot += 256) {
            \\    const uint dt = slot >> 7u, plane = (slot >> 5u) & 3u;
        ++ (if (batched)
            "\n    const size_t col = plane ? head_k_off + size_t(plane - 1u) * 128u : head_q_off;\n" ++
                "    tile[dt][plane][lane] = *reinterpret_cast<const device float4*>(z + (t_wave_base + t_slot_off + t0 + dt) * ch + col + lane * 4u);\n"
        else
            "\n    if (plane || !replay) {\n" ++
                "      const size_t col = plane ? head_k_off + size_t(plane - 1u) * 128u : head_q_off;\n" ++
                "      tile[dt][plane][lane] = *reinterpret_cast<const device float4*>(z + size_t(t0 + dt) * ch + col + lane * 4u);\n" ++
                "    }\n") ++
            \\  }
            \\  float dec = 0.f;
            \\  float3 betas = float3(0.f);
            \\  float3 vs = float3(0.f);
            \\  if (lane < tb) {
        ++ (if (batched)
            "\n    const size_t t_local = t_slot_off + size_t(t0 + lane);\n" ++
                "    const size_t t_global = t_wave_base + t_local;\n"
        else
            "\n    const size_t t_local = size_t(t0 + lane);\n" ++
                "    const size_t t_global = t_local;\n") ++
            \\    const size_t d = (PACKED ? t_local * 4u : t_global) * h_cnt + head;
            \\    const size_t b = (PACKED ? t_local * 4u + 1u : t_global * 3u) * h_cnt + head_b_off;
            \\    const size_t vb = t_global * ch + head_v_off;
            \\    #pragma clang loop unroll(full)
            \\    for (uint h = 0u; h < 3u; ++h) vs[h] = z[vb + size_t(h) * 64u];
            \\    float x = float(decay[d]) + dt_bias;
            \\    float g = rate * (x > 20.f ? x : metal::precise::log(1.f + metal::precise::exp(x)));
            \\    if (BOUNDED) g = max(g, as_type<float>(LOWER));
            \\    dec = metal::precise::exp(g);
            \\    #pragma clang loop unroll(full)
            \\    for (uint h = 0u; h < 3u; ++h)
            \\      betas[h] = 1.f / (1.f + metal::precise::exp(-float(beta[b + h])));
            \\  }
            \\  threadgroup_barrier(mem_flags::mem_threadgroup);
            \\  for (uint dt = 0; dt < tb; ++dt) {
        ++ (if (batched)
            "\n    const size_t t_global = t_wave_base + t_slot_off + size_t(t0 + dt);\n"
        else
            "\n    const size_t t_global = size_t(t0 + dt);\n") ++
            \\    s *= simd_broadcast(dec, ushort(dt));
            \\    #pragma clang loop unroll(full)
            \\    for (uint h = 0u; h < 3u; ++h) {
            \\      const float4 key = tile[dt][h + 1u][lane];
            \\      const float v = simd_broadcast(vs[h], ushort(dt));
            \\      const float gain = simd_broadcast(betas[h], ushort(dt));
            \\      const float delta = (v - simd_sum(dot(s, key))) * gain;
            \\      s = fma(key, float4(delta), s);
            \\    }
        ++ (if (batched)
            "\n    float y = simd_sum(dot(s, tile[dt][0][lane]));\n" ++
                "    if (!lane) result[t_global * out_dim + i] = y;\n"
        else
            "\n    if (!replay) {\n" ++
                "      float y = simd_sum(dot(s, tile[dt][0][lane]));\n" ++
                "      if (!lane) result[t_global * out_dim + i] = y;\n" ++
                "    }\n") ++
            \\  }
            \\  if (t0 + 4u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
            \\}
        ++ (if (batched)
            "\nreinterpret_cast<device float4*>(post_out)[i * 32 + lane] = s;\n"
        else
            "\nif (replay) live[i * 32 + lane] = s;\n" ++
                "else reinterpret_cast<device float4*>(post)[i * 32 + lane] = s;\n");
    }

    // TILE8=false is the legacy 4-token tile (12.1 KiB TG) for rows 1..=4 (and
    // rows 5..=8 when SUSHI_M5_GDP_TRACE_TILE8=0).
    // TILE8=true fuses conv+recurrence+gate+trace for rows 5..=16 in 8-token
    // threadgroup tiles (24.1 KiB TG <= 32 KiB) with register-resident [64, 128]
    // FP32 state across all tiles and a single final store to `post`.
    fn stepTraceFused() custom.KernelSpec {
        return .{
            .name = "sushi_m5_gdp_step_trace_fused",
            .inputs = &.{
                input("packed_in", .bfloat16),
                input("filter", .bfloat16),
                input("hist", .float32),
                input("state", .float32),
                input("alog", .float32),
                input("bias", .float32),
                input("weight", .bfloat16),
            },
            .outputs = &.{
                output("out", .bfloat16),
                output("post", .float32),
                output("hist_seq", .float32),
                output("post_hist", .float32),
                output("z", .float32),
                output("gates", .bfloat16),
            },
            .params = gdp.specs[3].params ++ &[_]custom.ParamSpec{.{ .name = "TILE8", .kind = .ct_bool }},
            .source =
            \\const uint tid = thread_position_in_threadgroup.x;
            \\const uint lane = tid & 31u, sg = tid >> 5u;
            \\const uint sg_stride = threads_per_threadgroup.x >> 5u;
            \\const uint head = threadgroup_position_in_grid.x;
            \\const uint H = uint(HEADS);
            \\const uint stride = H * 176u;
            \\const uint T = uint(packed_in_shape[0]);
            \\if constexpr (!TILE8) {
            \\  threadgroup float4 vec[4][176];
            \\  threadgroup float2 values[4][32];
            \\  threadgroup float4 dec_beta[4];
            \\  for (uint t0 = 0u; t0 < T; t0 += 4u) {
            \\    const uint tb = min(4u, T - t0);
            \\    // Parallel causal conv across all tokens in chunk (6 SIMD groups per token).
            \\    for (uint g_idx = sg; g_idx < tb * 6u; g_idx += sg_stride) {
            \\      const uint dt = g_idx / 6u;
            \\      const uint c_sg = g_idx - dt * 6u;
            \\      const uint c_tid = c_sg * 32u + lane;
            \\      if (c_tid < 176u) {
            \\        const uint t = t0 + dt;
            \\        const uint c = c_tid < 32u ? head * 32u + c_tid
            \\                     : c_tid < 128u ? H * 32u + head * 96u + (c_tid - 32u)
            \\                     : H * 128u + head * 48u + (c_tid - 128u);
            \\        const device bfloat4* p4 = reinterpret_cast<const device bfloat4*>(packed_in);
            \\        const device float4* h4 = reinterpret_cast<const device float4*>(hist);
            \\        const uint p_stride = H * 193u;
            \\        const float4 p0 = int(t) < 3 ? (COLD ? float4(0.f) : h4[size_t(t) * stride + c]) : float4(p4[size_t(t - 3u) * p_stride + c]);
            \\        const float4 p1 = int(t) < 2 ? (COLD ? float4(0.f) : h4[size_t(t + 1u) * stride + c]) : float4(p4[size_t(t - 2u) * p_stride + c]);
            \\        const float4 p2 = int(t) < 1 ? (COLD ? float4(0.f) : h4[size_t(t + 2u) * stride + c]) : float4(p4[size_t(t - 1u) * p_stride + c]);
            \\        const float4 x = float4(p4[size_t(t) * p_stride + c]);
            \\        {
            \\          device float4* hs4 = reinterpret_cast<device float4*>(hist_seq) + size_t(t) * 3u * stride + c;
            \\          hs4[0] = p0;
            \\          hs4[stride] = p1;
            \\          hs4[2u * stride] = p2;
            \\        }
            \\        if (t + 1u == T) {
            \\          device float4* ph4 = reinterpret_cast<device float4*>(post_hist) + c;
            \\          ph4[0] = p1;
            \\          ph4[stride] = p2;
            \\          ph4[2u * stride] = x;
            \\        }
            \\        float4 y;
            \\        if ((reinterpret_cast<size_t>(filter) & 15u) == 0u) {
            \\          const device uint4* fptr = reinterpret_cast<const device uint4*>(filter) + 2u * c;
            \\          const uint4 f0 = fptr[0];
            \\          const uint4 f1 = fptr[1];
            \\          const float4 t_0 = float4(as_type<bfloat4>(f0.xy));
            \\          const float4 t_1 = float4(as_type<bfloat4>(f0.zw));
            \\          const float4 t_2 = float4(as_type<bfloat4>(f1.xy));
            \\          const float4 t_3 = float4(as_type<bfloat4>(f1.zw));
            \\          y = float4(
            \\            fma(x.x, t_0.w, fma(p2.x, t_0.z, fma(p1.x, t_0.y, p0.x * t_0.x))),
            \\            fma(x.y, t_1.w, fma(p2.y, t_1.z, fma(p1.y, t_1.y, p0.y * t_1.x))),
            \\            fma(x.z, t_2.w, fma(p2.z, t_2.z, fma(p1.z, t_2.y, p0.z * t_2.x))),
            \\            fma(x.w, t_3.w, fma(p2.w, t_3.z, fma(p1.w, t_3.y, p0.w * t_3.x))));
            \\        } else {
            \\          const device bfloat4* fbf = reinterpret_cast<const device bfloat4*>(filter) + 4u * c;
            \\          const float4 t_0 = float4(fbf[0]);
            \\          const float4 t_1 = float4(fbf[1]);
            \\          const float4 t_2 = float4(fbf[2]);
            \\          const float4 t_3 = float4(fbf[3]);
            \\          y = float4(
            \\            fma(x.x, t_0.w, fma(p2.x, t_0.z, fma(p1.x, t_0.y, p0.x * t_0.x))),
            \\            fma(x.y, t_1.w, fma(p2.y, t_1.z, fma(p1.y, t_1.y, p0.y * t_1.x))),
            \\            fma(x.z, t_2.w, fma(p2.z, t_2.z, fma(p1.z, t_2.y, p0.z * t_2.x))),
            \\            fma(x.w, t_3.w, fma(p2.w, t_3.z, fma(p1.w, t_3.y, p0.w * t_3.x))));
            \\        }
            \\        y *= 1.f / (1.f + metal::precise::exp(-y));
            \\        if (c_sg < 4u)
            \\          y *= (c_sg == 0u ? 0.08838834764831845f : 1.f) * metal::precise::rsqrt(simd_sum(dot(y, y)) + 1.e-6f);
            \\        vec[dt][c_tid] = y;
            \\        reinterpret_cast<device float4*>(z)[size_t(t) * stride + c] = y;
            \\      }
            \\    }
            \\    // Compute decay/betas and mirror packed gates slice for Replay.
            \\    if (sg == sg_stride - 1u && lane < tb) {
            \\      const uint t = t0 + lane;
            \\      const size_t p_row = size_t(t) * size_t(H) * 772u;
            \\      const float x_d = float(packed_in[p_row + size_t(H) * 768u + head]) + bias[head];
            \\      float g = -metal::precise::exp(alog[head]) * (x_d > 20.f ? x_d : metal::precise::log(1.f + metal::precise::exp(x_d)));
            \\      if (BOUNDED) g = max(g, as_type<float>(LOWER));
            \\      const size_t b_base = p_row + size_t(H) * 769u + head * 3u;
            \\      dec_beta[lane] = float4(
            \\        metal::precise::exp(g),
            \\        1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 0u]))),
            \\        1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 1u]))),
            \\        1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 2u]))));
            \\      *reinterpret_cast<device bfloat4*>(gates + size_t(t) * size_t(H) * 4u + head * 4u) =
            \\        *reinterpret_cast<const device bfloat4*>(packed_in + p_row + size_t(H) * 768u + head * 4u);
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    for (uint idx = sg; idx < 32u; idx += sg_stride) {
            \\      const uint row0 = 2u * idx, i0 = head * 64u + row0, i1 = i0 + 1u;
            \\      const device float4* src4 = reinterpret_cast<const device float4*>(t0 == 0u ? state : post);
            \\      float4 s0 = (t0 == 0u && COLD) ? float4(0.f) : src4[size_t(i0) * 32u + lane];
            \\      float4 s1 = (t0 == 0u && COLD) ? float4(0.f) : src4[size_t(i1) * 32u + lane];
            \\      const uint v_slot = row0 >> 2u;
            \\      const uint c0 = row0 & 3u, c1 = c0 + 1u;
            \\      for (uint dt = 0u; dt < tb; ++dt) {
            \\        const float4 db = dec_beta[dt];
            \\        s0 *= db.x;
            \\        s1 *= db.x;
            \\        #pragma clang loop unroll(full)
            \\        for (uint h = 0u; h < 3u; ++h) {
            \\          const float4 key = vec[dt][32u + 32u * h + lane];
            \\          const float4 vv = vec[dt][128u + 16u * h + v_slot];
            \\          const float bh = h == 0u ? db.y : (h == 1u ? db.z : db.w);
            \\          const float d0 = (vv[c0] - simd_sum(dot(s0, key))) * bh;
            \\          const float d1 = (vv[c1] - simd_sum(dot(s1, key))) * bh;
            \\          s0 = fma(key, float4(d0), s0);
            \\          s1 = fma(key, float4(d1), s1);
            \\        }
            \\        const float4 qv = vec[dt][lane];
            \\        const float2 pair = float2(simd_sum(dot(s0, qv)), simd_sum(dot(s1, qv)));
            \\        if (!lane) values[dt][idx] = pair;
            \\      }
            \\      device float4* post4 = reinterpret_cast<device float4*>(post);
            \\      post4[size_t(i0) * 32u + lane] = s0;
            \\      post4[size_t(i1) * 32u + lane] = s1;
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    if (sg < tb) {
            \\      const uint t = t0 + sg;
            \\      const uint c = head * 32u + lane;
            \\      const size_t i = size_t(t) * size_t(H) * 32u + c;
            \\      const size_t off = (size_t(t) * 386u + 352u) * size_t(H) + c;
            \\      const device bfloat16_t* wo_gate = packed_in;
            \\      float2 y = values[sg][lane];
            ++ "\n" ++ gdp.gate_body ++ "\n" ++
                \\    }
                \\    if (t0 + 4u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
                \\  }
                \\} else {
                \\  const uint p_stride = H * 193u;
                \\  const device bfloat4* p4 = reinterpret_cast<const device bfloat4*>(packed_in);
                \\  const device float4* h4 = reinterpret_cast<const device float4*>(hist);
                \\  const device float4* state4 = reinterpret_cast<const device float4*>(state);
                \\  device float4* post4 = reinterpret_cast<device float4*>(post);
                \\  threadgroup float4 vec[8][176];
                \\  threadgroup float2 values[8][32];
                \\  threadgroup float4 dec_beta[8];
                \\  float4 s0_reg = float4(0.f), s1_reg = float4(0.f);
                \\  if (sg_stride == 32u && !COLD) {
                \\    const uint i0 = head * 64u + 2u * sg;
                \\    s0_reg = state4[size_t(i0) * 32u + lane];
                \\    s1_reg = state4[size_t(i0 + 1u) * 32u + lane];
                \\  }
                \\  const float rate = -metal::precise::exp(alog[head]);
                \\  const float dt_bias = bias[head];
                \\  for (uint t0 = 0u; t0 < T; t0 += 8u) {
                \\    const uint tb = min(8u, T - t0);
                \\    // Parallel causal conv across up to 8 tokens in the tile (6 SIMD groups per token).
                \\    for (uint g_idx = sg; g_idx < tb * 6u; g_idx += sg_stride) {
                \\      const uint dt = g_idx / 6u;
                \\      const uint c_sg = g_idx - dt * 6u;
                \\      const uint c_tid = c_sg * 32u + lane;
                \\      if (c_tid < 176u) {
                \\        const uint t = t0 + dt;
                \\        const uint c = c_tid < 32u ? head * 32u + c_tid
                \\                     : c_tid < 128u ? H * 32u + head * 96u + (c_tid - 32u)
                \\                     : H * 128u + head * 48u + (c_tid - 128u);
                \\        const float4 p0 = t < 3u ? (COLD ? float4(0.f) : h4[size_t(t) * stride + c]) : float4(p4[size_t(t - 3u) * p_stride + c]);
                \\        const float4 p1 = t < 2u ? (COLD ? float4(0.f) : h4[size_t(t + 1u) * stride + c]) : float4(p4[size_t(t - 2u) * p_stride + c]);
                \\        const float4 p2 = t < 1u ? (COLD ? float4(0.f) : h4[size_t(t + 2u) * stride + c]) : float4(p4[size_t(t - 1u) * p_stride + c]);
                \\        const float4 x = float4(p4[size_t(t) * p_stride + c]);
                \\        {
                \\          device float4* hs4 = reinterpret_cast<device float4*>(hist_seq) + size_t(t) * 3u * stride + c;
                \\          hs4[0] = p0;
                \\          hs4[stride] = p1;
                \\          hs4[2u * stride] = p2;
                \\        }
                \\        if (t + 1u == T) {
                \\          device float4* ph4 = reinterpret_cast<device float4*>(post_hist) + c;
                \\          ph4[0] = p1;
                \\          ph4[stride] = p2;
                \\          ph4[2u * stride] = x;
                \\        }
                \\        float4 ft0, ft1, ft2, ft3;
                \\        if ((reinterpret_cast<size_t>(filter) & 15u) == 0u) {
                \\          const device uint4* fptr = reinterpret_cast<const device uint4*>(filter) + 2u * c;
                \\          const uint4 f0 = fptr[0];
                \\          const uint4 f1 = fptr[1];
                \\          ft0 = float4(as_type<bfloat4>(f0.xy));
                \\          ft1 = float4(as_type<bfloat4>(f0.zw));
                \\          ft2 = float4(as_type<bfloat4>(f1.xy));
                \\          ft3 = float4(as_type<bfloat4>(f1.zw));
                \\        } else {
                \\          const device bfloat4* fbf = reinterpret_cast<const device bfloat4*>(filter) + 4u * c;
                \\          ft0 = float4(fbf[0]);
                \\          ft1 = float4(fbf[1]);
                \\          ft2 = float4(fbf[2]);
                \\          ft3 = float4(fbf[3]);
                \\        }
                \\        const float4 w0 = float4(ft0.x, ft1.x, ft2.x, ft3.x);
                \\        const float4 w1 = float4(ft0.y, ft1.y, ft2.y, ft3.y);
                \\        const float4 w2 = float4(ft0.z, ft1.z, ft2.z, ft3.z);
                \\        const float4 w3 = float4(ft0.w, ft1.w, ft2.w, ft3.w);
                \\        float4 y = fma(x, w3, fma(p2, w2, fma(p1, w1, p0 * w0)));
                \\        y *= 1.f / (1.f + metal::precise::exp(-y));
                \\        if (c_sg < 4u)
                \\          y *= (c_sg == 0u ? 0.08838834764831845f : 1.f) * metal::precise::rsqrt(simd_sum(dot(y, y)) + 1.e-6f);
                \\        vec[dt][c_tid] = y;
                \\        reinterpret_cast<device float4*>(z)[size_t(t) * stride + c] = y;
                \\      }
                \\    }
                \\    // Compute decay/betas and mirror packed gates slice for Replay.
                \\    if (sg == sg_stride - 1u && lane < tb) {
                \\      const uint t = t0 + lane;
                \\      const size_t p_row = size_t(t) * size_t(H) * 772u;
                \\      const float x_d = float(packed_in[p_row + size_t(H) * 768u + head]) + dt_bias;
                \\      float g = rate * (x_d > 20.f ? x_d : metal::precise::log(1.f + metal::precise::exp(x_d)));
                \\      if (BOUNDED) g = max(g, as_type<float>(LOWER));
                \\      const size_t b_base = p_row + size_t(H) * 769u + size_t(head) * 3u;
                \\      dec_beta[lane] = float4(
                \\        metal::precise::exp(g),
                \\        1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 0u]))),
                \\        1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 1u]))),
                \\        1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 2u]))));
                \\      *reinterpret_cast<device bfloat4*>(gates + size_t(t) * size_t(H) * 4u + size_t(head) * 4u) =
                \\        *reinterpret_cast<const device bfloat4*>(packed_in + p_row + size_t(H) * 768u + size_t(head) * 4u);
                \\    }
                \\    threadgroup_barrier(mem_flags::mem_threadgroup);
                \\    if (sg_stride == 32u) {
                \\      const uint row0 = 2u * sg;
                \\      const uint v_slot = row0 >> 2u;
                \\      const uint c0 = row0 & 3u, c1 = c0 + 1u;
                \\      for (uint dt = 0u; dt < tb; ++dt) {
                \\        const float4 db = dec_beta[dt];
                \\        s0_reg *= db.x;
                \\        s1_reg *= db.x;
                \\        #pragma clang loop unroll(full)
                \\        for (uint h = 0u; h < 3u; ++h) {
                \\          const float4 key = vec[dt][32u + 32u * h + lane];
                \\          const float4 vv = vec[dt][128u + 16u * h + v_slot];
                \\          const float bh = h == 0u ? db.y : (h == 1u ? db.z : db.w);
                \\          const float d0 = (vv[c0] - simd_sum(dot(s0_reg, key))) * bh;
                \\          const float d1 = (vv[c1] - simd_sum(dot(s1_reg, key))) * bh;
                \\          s0_reg = fma(key, float4(d0), s0_reg);
                \\          s1_reg = fma(key, float4(d1), s1_reg);
                \\        }
                \\        const float4 qv = vec[dt][lane];
                \\        const float2 pair = float2(simd_sum(dot(s0_reg, qv)), simd_sum(dot(s1_reg, qv)));
                \\        if (!lane) values[dt][sg] = pair;
                \\      }
                \\    } else {
                \\      for (uint idx = sg; idx < 32u; idx += sg_stride) {
                \\        const uint row0 = 2u * idx, i0 = head * 64u + row0, i1 = i0 + 1u;
                \\        const device float4* src4 = t0 == 0u ? state4 : post4;
                \\        float4 s0 = (t0 == 0u && COLD) ? float4(0.f) : src4[size_t(i0) * 32u + lane];
                \\        float4 s1 = (t0 == 0u && COLD) ? float4(0.f) : src4[size_t(i1) * 32u + lane];
                \\        const uint v_slot = row0 >> 2u;
                \\        const uint c0 = row0 & 3u, c1 = c0 + 1u;
                \\        for (uint dt = 0u; dt < tb; ++dt) {
                \\          const float4 db = dec_beta[dt];
                \\          s0 *= db.x;
                \\          s1 *= db.x;
                \\          #pragma clang loop unroll(full)
                \\          for (uint h = 0u; h < 3u; ++h) {
                \\            const float4 key = vec[dt][32u + 32u * h + lane];
                \\            const float4 vv = vec[dt][128u + 16u * h + v_slot];
                \\            const float bh = h == 0u ? db.y : (h == 1u ? db.z : db.w);
                \\            const float d0 = (vv[c0] - simd_sum(dot(s0, key))) * bh;
                \\            const float d1 = (vv[c1] - simd_sum(dot(s1, key))) * bh;
                \\            s0 = fma(key, float4(d0), s0);
                \\            s1 = fma(key, float4(d1), s1);
                \\          }
                \\          const float4 qv = vec[dt][lane];
                \\          const float2 pair = float2(simd_sum(dot(s0, qv)), simd_sum(dot(s1, qv)));
                \\          if (!lane) values[dt][idx] = pair;
                \\        }
                \\        post4[size_t(i0) * 32u + lane] = s0;
                \\        post4[size_t(i1) * 32u + lane] = s1;
                \\      }
                \\    }
                \\    threadgroup_barrier(mem_flags::mem_threadgroup);
                \\    if (sg < tb) {
                \\      const uint t = t0 + sg;
                \\      const uint c = head * 32u + lane;
                \\      const size_t i = size_t(t) * size_t(H) * 32u + c;
                \\      const size_t off = (size_t(t) * 386u + 352u) * size_t(H) + c;
                \\      const device bfloat16_t* wo_gate = packed_in;
                \\      float2 y = values[sg][lane];
            ++ "\n" ++ gdp.gate_body ++ "\n" ++
                \\    }
                \\    if (t0 + 8u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
                \\  }
                \\  if (sg_stride == 32u) {
                \\    const uint i0 = head * 64u + 2u * sg;
                \\    post4[size_t(i0) * 32u + lane] = s0_reg;
                \\    post4[size_t(i0 + 1u) * 32u + lane] = s1_reg;
                \\  }
                \\}
            ,
        };
    }

    fn stepTraceBatch() custom.KernelSpec {
        const inputs = gdp.specs[1].inputs ++ &[_]custom.InputSlot{input("meta", .uint32)} ++ gdp.slotInputs("state");
        const outputs = gdp.slotOutputs("post") ++ &[_]custom.OutputSlot{output("result", .float32)};
        return .{
            .name = "sushi_mistral5_gdp_step_trace_batch",
            .inputs = inputs,
            .outputs = outputs,
            .params = gdp.serial_specs[1].params[0..1] ++ gdp.serial_specs[1].params[2..],
            .source = stepTraceSource(true),
        };
    }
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
    pub const specs: []const custom.KernelSpec = &.{
        .{ .name = "sushi_m5_layer_norm", .source = norm_source, .inputs = &.{ input("x", .bfloat16), input("w", .bfloat16), input("bias", .bfloat16) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{.{ .name = "EPS", .kind = .fc_int, .default_int = @bitCast(@as(f32, 1e-6)) }} },
        .{ .name = "sushi_m5_quant", .source = quant_source, .header = fp8_header, .inputs = &.{ input("x", .bfloat16), input("start", .int32) }, .outputs = &.{output("out", .uint8)} },
        .{ .name = "sushi_m5_score", .source = score_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
        .{ .name = "sushi_m5_score_mma", .source = score_mma_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
        .{ .name = "sushi_m5_score_nax", .source = score_nax_source, .nax = true, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys", .uint8), input("weights", .bfloat16), input("start", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
        .{ .name = "sushi_m5_quant_batch", .source = quant_batch_source, .header = fp8_header, .inputs = &.{ input("x", .bfloat16), input("meta", .int32) }, .outputs = &.{ output("slot0", .uint8), output("slot1", .uint8), output("slot2", .uint8), output("slot3", .uint8), output("slot4", .uint8), output("slot5", .uint8), output("slot6", .uint8), output("slot7", .uint8) } },
        .{ .name = "sushi_m5_score_batch", .source = score_batch_source, .header = fp8_header, .inputs = &.{ input("q", .uint8), input("keys0", .uint8), input("keys1", .uint8), input("keys2", .uint8), input("keys3", .uint8), input("keys4", .uint8), input("keys5", .uint8), input("keys6", .uint8), input("keys7", .uint8), input("weights", .bfloat16), input("meta", .int32) }, .outputs = &.{output("scores", .float32)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "WSCALE", .kind = .fc_int } } },
    };
};

pub const attn = struct {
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
        if (std.mem.eql(u8, fp8_expr, "true")) return "cache+size_t(" ++ row_var ++ ")*576u";
        return "cache+size_t(" ++ row_var ++ ")*(" ++ fp8_expr ++ " ? 576u : 1024u)";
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
            \\uint start_page=FP8 ? mulhi(start_row>>2u,0x24924925u) : (start_row>>4u);
            \\uint page_id=FP8 ? mulhi(abs_row>>2u,0x24924925u) : (abs_row>>4u);
            \\uint sub_row=FP8 ? (abs_row-page_id*28u) : (abs_row&15u);
            \\int slab_i=phys_pages[page_id-start_page];
            \\if (slab_i<0 || uint(slab_i)>=n_slabs) return;
            \\device uchar* row_base=slab_pool+size_t(uint(slab_i))*16384u+size_t(sub_row)*(FP8 ? 576u : 1024u);
        else if (batch)
            \\uint _slot=uint(meta[t*2u]), _dst_row=uint(meta[t*2u+1u]);
            \\device uchar* cache=_slot==0u?slot0:_slot==1u?slot1:_slot==2u?slot2:_slot==3u?slot3:_slot==4u?slot4:_slot==5u?slot5:_slot==6u?slot6:slot7;
            \\device uchar* row_base=cache+size_t(_dst_row)*(FP8 ? 576u : 1024u);
        else
            \\device uchar* row_base=cache+size_t(start[0]+t)*(FP8 ? 576u : 1024u);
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
            \\    // sym_i8_gs16: 4 contiguous lanes = 16 elements = 1 FP16 scale group.
            \\    // Keep 127 * scale finite in half, and exclude nonfinite channels from the group peak.
            \\    float4 a=select(float4(0),clamp(float4(qv),-65468.5f,65468.5f),isfinite(float4(qv)));
            \\    float peak=max(max(abs(a.x),abs(a.y)),max(abs(a.z),abs(a.w)));
            \\    peak=max(peak,simd_shuffle_xor(peak,ushort(1)));
            \\    peak=max(peak,simd_shuffle_xor(peak,ushort(2)));
            \\    half sc_h=half(peak/127.0f);
            \\    float sc=float(sc_h);
            \\    if ((lane&3u)==0u) {
            \\        uint grp=(g&1u)*8u+(lane>>2u);
            \\        reinterpret_cast<device half*>(row_base+512u+(g>>1u)*32u)[grp]=sc_h;
            \\    }
            \\    char4 out_b=char4(0);
            \\    if (sc>0.0f) {
            \\        float inv=1.0f/sc;
            \\        // Correct reciprocal error before rint so exact half-integer ties stay exact.
            \\        float4 q=a*inv;
            \\        q=fma(fma(-q,float4(sc),a),float4(inv),q);
            \\        out_b=char4(clamp(int4(rint(q)),int4(-127),int4(127)));
            \\    }
            \\    *reinterpret_cast<device uchar4*>(row_base+g*128u+lane*4u)=as_type<uchar4>(out_b);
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
                "    const device uchar* row_base=cache+size_t(j)*(FP8 ? 576u : 1024u);";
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
            \\        uint half_idx=lane>>4u;
            \\        const device char* row=reinterpret_cast<const device char*>(row_base)+lane;
            \\        const device half* ksc=reinterpret_cast<const device half*>(row_base+512u)+half_idx;
            \\        const device half* vsc=reinterpret_cast<const device half*>(row_base+544u)+half_idx;
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<8;i++) dotp+=query[i]*(float(row[32*i])*float(ksc[2*i]));
            \\        float s=simd_sum(dotp)*0.0625f;
            \\        float next=max(s,m), a=z>0 ? precise::exp(m-next) : 0.f, b=precise::exp(s-next);
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<8;i++) acc[i]=a*acc[i]+b*(float(row[256+32*i])*float(vsc[2*i]));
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

    // Share each INT8 KV row load and decode across 2 query heads.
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
            \\    uint half_idx=lane>>4u;
            \\    const device char* row=reinterpret_cast<const device char*>(row_base)+lane;
            \\    const device half* ksc=reinterpret_cast<const device half*>(row_base+512u)+half_idx;
            \\    float kv[8];
            \\    #pragma clang loop unroll(full)
            \\    for(uint i=0;i<8;i++) kv[i]=float(row[32*i])*float(ksc[2*i]);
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
            \\    const device half* vsc=reinterpret_cast<const device half*>(row_base+544u)+half_idx;
            \\    #pragma clang loop unroll(full)
            \\    for(uint i=0;i<8;i++) kv[i]=float(row[256+32*i])*float(vsc[2*i]);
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

    // 16-head sym_i8_gs16 MQA via simdgroup_half8x8 -> float (BK=8, 2 H x 4 D SGs, 6,848 B TG <= 8 KiB).
    // Warps 0..3 load K and warps 4..7 load V concurrently as 16B uint4 (1 row/thread = 1 exact gs=16
    // group per lane `kl`!), half4(char4)*half_sc unpacks directly with zero scale TG/shuffles.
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
            \\    half sc_h=half(0.0f);
            \\    if(pr!=0xffffffffu) {
        ++ "\n        const device uchar* row=" ++ rowPtrExpr(slab, "pr", "true") ++ ";\n" ++
            \\        sc_h=reinterpret_cast<const device half*>(row+512u+is_v*32u)[kl];
            \\        raw=*reinterpret_cast<const device uint4*>(row+is_v*256u+kl*16u);
            \\    }
            \\    if(!is_v) {
            \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+0u])=half4(as_type<char4>(raw.x))*sc_h;
            \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+4u])=half4(as_type<char4>(raw.y))*sc_h;
            \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+8u])=half4(as_type<char4>(raw.z))*sc_h;
            \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+12u])=half4(as_type<char4>(raw.w))*sc_h;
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
            \\        float sv=valid ? ((s01+s23)*0.0625f) : -INFINITY;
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
            \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+0u])=half4(as_type<char4>(raw.x))*sc_h;
            \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+4u])=half4(as_type<char4>(raw.y))*sc_h;
            \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+8u])=half4(as_type<char4>(raw.z))*sc_h;
            \\        *reinterpret_cast<threadgroup half4*>(&kv_tg[ki][kl*16u+12u])=half4(as_type<char4>(raw.w))*sc_h;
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
    // Each lane owns 8 contiguous channels (lane*8..lane*8+7) -> 1 exact sym_i8_gs16 group (lane>>1u)!
    fn splitBody(comptime slab: bool, comptime batch: bool) []const u8 {
        return
        \\uint tg=threadgroup_position_in_grid.x, t=threadgroup_position_in_grid.y;
        \\uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
        \\uint h0=(tg/16u)*heads, sp=tg%16u;
        ++ "\n" ++ metaDecl(slab, batch) ++ "\n" ++
            \\uint chunk=(n+15u)/16u, lo=sp*chunk, hi=min(n,lo+chunk);
            \\uint grp=lane>>1u, qoff=lane*8u;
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
            \\    float k_sc=float(reinterpret_cast<const device half*>(row_base+512u)[grp])*0.0625f;
            \\    float dots[heads];
            \\    {
            \\        char4 ck0=as_type<char4>(k_raw.x);
            \\        #pragma clang loop unroll(full)
            \\        for(uint r=0;r<heads;r++) {
            \\            ushort4 qv=q0[r];
            \\            dots[r]=as_type<float>(uint(qv.x)<<16u)*float(ck0.x)
            \\                   +as_type<float>(uint(qv.y)<<16u)*float(ck0.y)
            \\                   +as_type<float>(uint(qv.z)<<16u)*float(ck0.z)
            \\                   +as_type<float>(uint(qv.w)<<16u)*float(ck0.w);
            \\        }
            \\    }
            \\    {
            \\        char4 ck1=as_type<char4>(k_raw.y);
            \\        #pragma clang loop unroll(full)
            \\        for(uint r=0;r<heads;r++) {
            \\            ushort4 qv=q1[r];
            \\            dots[r]+=as_type<float>(uint(qv.x)<<16u)*float(ck1.x)
            \\                    +as_type<float>(uint(qv.y)<<16u)*float(ck1.y)
            \\                    +as_type<float>(uint(qv.z)<<16u)*float(ck1.z)
            \\                    +as_type<float>(uint(qv.w)<<16u)*float(ck1.w);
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
            \\    float v_sc=float(reinterpret_cast<const device half*>(row_base+544u)[grp]);
            \\    {
            \\        char4 cv0=as_type<char4>(v_raw.x);
            \\        #pragma clang loop unroll(full)
            \\        for(uint r=0;r<heads;r++) {
            \\            float a=a_arr[r], bs=bv_arr[r]*v_sc;
            \\            val0[r][0]=a*val0[r][0]+bs*float(cv0.x);
            \\            val0[r][1]=a*val0[r][1]+bs*float(cv0.y);
            \\            val0[r][2]=a*val0[r][2]+bs*float(cv0.z);
            \\            val0[r][3]=a*val0[r][3]+bs*float(cv0.w);
            \\        }
            \\    }
            \\    {
            \\        char4 cv1=as_type<char4>(v_raw.y);
            \\        #pragma clang loop unroll(full)
            \\        for(uint r=0;r<heads;r++) {
            \\            float a=a_arr[r], bs=bv_arr[r]*v_sc;
            \\            val1[r][0]=a*val1[r][0]+bs*float(cv1.x);
            \\            val1[r][1]=a*val1[r][1]+bs*float(cv1.y);
            \\            val1[r][2]=a*val1[r][2]+bs*float(cv1.z);
            \\            val1[r][3]=a*val1[r][3]+bs*float(cv1.w);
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

    const mma_header =
        \\inline float4 m5_kv4_bf16(const device uchar* p,uint d) {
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
            \\constexpr auto pv_desc=mpp::tensor_ops::matmul2d_descriptor(16,32,32,false,false,true,
            \\    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
            \\mpp::tensor_ops::matmul2d<pv_desc,metal::execution_simdgroup> pv;
            \\if(FP8) {
            \\    // sym_i8_gs16 register-unpack half x half NAX K=32 (1-pass half PV, <64 GPRs, 8 KiB TG).
            \\    constexpr float v_shift=128.0f;
            \\    const uint k_grp=sg*2u+(c>>3u);
            \\    auto qa=op.get_left_input_cooperative_tensor<half,half,float>();
            \\    auto kb=op.get_right_input_cooperative_tensor<half,half,float>();
            \\    #pragma clang loop unroll(full)
            \\    for(uint i=0;i<4;i++) {
            \\        bfloat4 xb=*reinterpret_cast<const device bfloat4*>(q+base+(r+8*(i&1))*256+d+c*2+4*(i/2));
            \\        half4 x=half4(clamp(float4(xb),float4(-65504.0f),float4(65504.0f)));
            \\        for(uint j=0;j<4;j++) qa[i*4+j]=x[j];
            \\    }
            \\    auto pa=pv.get_left_input_cooperative_tensor<half,half,float>();
            \\    auto vb=pv.get_right_input_cooperative_tensor<half,half,float>();
            \\    auto acc=pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>,metal::remove_addrspace_t<decltype(vb)>,float>();
            \\    #pragma clang loop unroll(full)
            \\    for(uint i=0;i<16;i++) acc[i]=0;
            \\    float peak=-INFINITY, z=0;
            \\    for(uint b=0;b<n;b+=32) {
            \\        uint my_pr=row(b+lane);
            \\        auto s=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>,metal::remove_addrspace_t<decltype(kb)>,float>();
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<16;i++) s[i]=0;
            \\        uint pr4[4];
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<4;i++) {
            \\            uint k=simd_shuffle(my_pr,r+8*i);
            \\            pr4[i]=k;
            \\            half4 x0(0), x1(0);
            \\            if(k!=0xffffffffu) {
        ++ "\n                const device uchar* kp=" ++ rowPtrExpr(slab, "k", "true") ++ ";\n" ++
            \\                half ksc=reinterpret_cast<const device half*>(kp+512u)[k_grp];
            \\                uint2 raw=*reinterpret_cast<const device uint2*>(kp+d+c*2u);
            \\                x0=half4(as_type<char4>(raw.x))*ksc;
            \\                x1=half4(as_type<char4>(raw.y))*ksc;
            \\            }
            \\            #pragma clang loop unroll(full)
            \\            for(uint j=0;j<4;j++) { kb[i*4+j]=x0[j]; kb[16+i*4+j]=x1[j]; }
            \\        }
            \\        op.run(qa,kb,s);
            \\
            \\        uint valid_mask=uint(static_cast<uint64_t>(simd_ballot(my_pr!=0xffffffffu)));
            \\        float score[2];
            \\        #pragma clang loop unroll(full)
            \\        for(uint a=0;a<2;a++) {
            \\            for(uint i=0;i<2;i++) {
            \\                uint u=a*8+i*4;
            \\                *reinterpret_cast<threadgroup float4*>(scratch+sg*256+(r+i*8)*16+c)=float4(s[u],s[u+1],s[u+2],s[u+3]);
            \\            }
            \\            threadgroup_barrier(mem_flags::mem_threadgroup);
            \\            float dot=0;
            \\            #pragma clang loop unroll(full)
            \\            for(uint i=0;i<8;i++) dot+=scratch[i*256+tid];
            \\            score[a]=((valid_mask>>(a*16u+sub))&1u) ? dot*0.0625f : -INFINITY;
            \\            if(a==0) threadgroup_barrier(mem_flags::mem_threadgroup);
            \\        }
            \\        float next=max(peak,max(score[0],score[1]));
            \\        for(ushort step=8;step;step>>=1) next=max(next,simd_shuffle_xor(next,step));
            \\        float alpha=z>0 ? precise::exp(peak-next) : 0;
            \\        float sum=0;
            \\        for(uint a=0;a<2;a++) {
            \\            float p=score[a]>-INFINITY ? precise::exp(score[a]-next) : 0;
            \\            scratch[a*256+tid]=p;
            \\            sum+=p;
            \\        }
            \\        for(ushort step=8;step;step>>=1) sum+=simd_shuffle_xor(sum,step);
            \\        z=z*alpha+sum;
            \\        peak=next;
            \\        if(sub==h) scratch[512+tid]=alpha;
            \\        threadgroup_barrier(mem_flags::mem_threadgroup);
            \\        float a0=scratch[512+r*17u];
            \\        float a1=scratch[512+(r+8u)*17u];
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<16;i++) acc[i]*=((i/4)&1) ? a1 : a0;
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<4;i++) {
            \\            float4 p=*reinterpret_cast<threadgroup float4*>(scratch+(i/2)*256+(r+8*(i&1))*16+c);
            \\            half4 ph=half4(p*v_shift);
            \\            for(uint j=0;j<4;j++) pa[i*4+j]=ph[j];
            \\        }
            \\        #pragma clang loop unroll(full)
            \\        for(uint rk=0;rk<4u;rk++) {
            \\            uint kv=pr4[rk];
            \\            half4 v0(0), v1(0);
            \\            if(kv!=0xffffffffu) {
        ++ "\n                const device uchar* vp=" ++ rowPtrExpr(slab, "kv", "true") ++ ";\n" ++
            \\                half2 vsc=*reinterpret_cast<const device half2*>(vp+544u+sg*4u);
            \\                uint raw0=*reinterpret_cast<const device uint*>(vp+256u+d+c);
            \\                uint raw1=*reinterpret_cast<const device uint*>(vp+256u+d+c+16u);
            \\                v0=half4(as_type<char4>(raw0))*vsc.x;
            \\                v1=half4(as_type<char4>(raw1))*vsc.y;
            \\            }
            \\            uint base_v=(rk>>1u)*16u+(rk&1u)*4u;
            \\            #pragma clang loop unroll(full)
            \\            for(uint j=0;j<4u;j++) {
            \\                vb[base_v+j]=v0[j];
            \\                vb[base_v+8u+j]=v1[j];
            \\            }
            \\        }
            \\        pv.run(pa,vb,acc);
            \\        threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    }
            \\    if(sub==0) scratch[h]=z;
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    #pragma clang loop unroll(full)
            \\    for(uint i=0;i<16;i++) {
            \\        uint head=r+8*((i/4)&1);
            \\        float denom=scratch[head]*v_shift;
            \\        out[base+head*256+d+c+16*(i/8)+i%4]=bfloat(denom>0 ? acc[i]/denom : 0);
            \\    }
            \\} else {
            \\    auto qa=op.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
            \\    auto kb=op.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
            \\    #pragma clang loop unroll(full)
            \\    for(uint i=0;i<4;i++) {
            \\        bfloat4 x=*reinterpret_cast<const device bfloat4*>(q+base+(r+8*(i&1))*256+d+c*2+4*(i/2));
            \\        for(uint j=0;j<4;j++) qa[i*4+j]=x[j];
            \\    }
            \\    auto pa=pv.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
            \\    auto residual=pv.get_left_input_cooperative_tensor<bfloat,bfloat,float>();
            \\    auto vb=pv.get_right_input_cooperative_tensor<bfloat,bfloat,float>();
            \\    auto acc=pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pa)>,metal::remove_addrspace_t<decltype(vb)>,float>();
            \\    #pragma clang loop unroll(full)
            \\    for(uint i=0;i<16;i++) acc[i]=0;
            \\    float peak=-INFINITY, z=0;
            \\    for(uint b=0;b<n;b+=32) {
            \\        uint my_pr=row(b+lane);
            \\        auto s=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qa)>,metal::remove_addrspace_t<decltype(kb)>,float>();
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<16;i++) s[i]=0;
            \\        uint pr4[4];
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<4;i++) {
            \\            uint k=simd_shuffle(my_pr,r+8*i);
            \\            pr4[i]=k;
            \\            for(uint a=0;a<2;a++) {
        ++ "\n                bfloat4 x=(k!=0xffffffffu) ? bfloat4(m5_kv4_bf16(" ++ rowPtrExpr(slab, "k", "false") ++ ",d+c*2+a*4)) : bfloat4(0);\n" ++
            \\                for(uint j=0;j<4;j++) kb[a*16+i*4+j]=x[j];
            \\            }
            \\        }
            \\        op.run(qa,kb,s);
            \\
            \\        uint valid_mask=uint(static_cast<uint64_t>(simd_ballot(my_pr!=0xffffffffu)));
            \\        float score[2];
            \\        #pragma clang loop unroll(full)
            \\        for(uint a=0;a<2;a++) {
            \\            for(uint i=0;i<2;i++) {
            \\                uint u=a*8+i*4;
            \\                *reinterpret_cast<threadgroup float4*>(scratch+sg*256+(r+i*8)*16+c)=float4(s[u],s[u+1],s[u+2],s[u+3]);
            \\            }
            \\            threadgroup_barrier(mem_flags::mem_threadgroup);
            \\            float dot=0;
            \\            for(uint i=0;i<8;i++) dot+=scratch[i*256+tid];
            \\            score[a]=((valid_mask>>(a*16u+sub))&1u) ? dot*0.0625f : -INFINITY;
            \\            if(a==0) threadgroup_barrier(mem_flags::mem_threadgroup);
            \\        }
            \\        float next=max(peak,max(score[0],score[1]));
            \\        for(ushort step=8;step;step>>=1) next=max(next,simd_shuffle_xor(next,step));
            \\        float alpha=z>0 ? precise::exp(peak-next) : 0;
            \\        float sum=0;
            \\        for(uint a=0;a<2;a++) {
            \\            float p=score[a]>-INFINITY ? precise::exp(score[a]-next) : 0;
            \\            scratch[a*256+tid]=p;
            \\            sum+=p;
            \\        }
            \\        for(ushort step=8;step;step>>=1) sum+=simd_shuffle_xor(sum,step);
            \\        z=z*alpha+sum;
            \\        peak=next;
            \\        if(sub==h) scratch[512+tid]=alpha;
            \\        threadgroup_barrier(mem_flags::mem_threadgroup);
            \\        float a0=scratch[512+r*17u];
            \\        float a1=scratch[512+(r+8u)*17u];
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<16;i++) acc[i]*=((i/4)&1) ? a1 : a0;
            \\        #pragma clang loop unroll(full)
            \\        for(uint i=0;i<4;i++) {
            \\            float4 p=*reinterpret_cast<threadgroup float4*>(scratch+(i/2)*256+(r+8*(i&1))*16+c);
            \\            for(uint j=0;j<4;j++) {
            \\                pa[i*4+j]=bfloat(p[j]);
            \\                residual[i*4+j]=bfloat(p[j]-float(bfloat(p[j])));
            \\            }
            \\        }
            \\        #pragma clang loop unroll(full)
            \\        for(uint rk=0;rk<4u;rk++) {
            \\            uint kv=pr4[rk];
            \\            bfloat4 v0(0), v1(0);
            \\            if(kv!=0xffffffffu) {
        ++ "\n                const device uchar* vp=" ++ rowPtrExpr(slab, "kv", "false") ++ ";\n" ++
            \\                v0=bfloat4(m5_kv4_bf16(vp,256u+d+c));
            \\                v1=bfloat4(m5_kv4_bf16(vp,256u+d+c+16u));
            \\            }
            \\            uint base_v=(rk>>1u)*16u+(rk&1u)*4u;
            \\            #pragma clang loop unroll(full)
            \\            for(uint j=0;j<4u;j++) {
            \\                vb[base_v+j]=v0[j];
            \\                vb[base_v+8u+j]=v1[j];
            \\            }
            \\        }
            \\        pv.run(residual,vb,acc);
            \\        pv.run(pa,vb,acc);
            \\        threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    }
            \\    if(sub==0) scratch[h]=z;
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    #pragma clang loop unroll(full)
            \\    for(uint i=0;i<16;i++) {
            \\        uint head=r+8*((i/4)&1);
            \\        float denom=scratch[head];
            \\        out[base+head*256+d+c+16*(i/8)+i%4]=bfloat(denom>0 ? acc[i]/denom : 0);
            \\    }
            \\}
        ;
    }

    const split_header = "";
    const attn_header = "#include <metal_simdgroup_matrix>\n";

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
        \\        uint pg = fp8 ? mulhi(u >> 2u, 0x24924925u) : (u >> 4u);
        \\        uint sub = fp8 ? (u - pg * 28u) : (u & 15u);
        \\        if (pg >= max_pages) return 0xffffffffu;
        \\        int s = page_lut[size_t(lut_off) + pg];
        \\        if (s < 0 || uint(s) >= n_slabs) return 0xffffffffu;
        \\        return (uint(s) << 5u) | sub;
        \\    }
        \\    if ((u >> 5u) >= n_slabs || (u & 31u) >= (fp8 ? 28u : 16u)) return 0xffffffffu;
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
        \\    return cache + size_t(packed_row >> 5u) * 16384u + size_t(packed_row & 31u) * (fp8 ? 576u : 1024u);
        \\}
    ;

    const slab_attn_header = attn_header ++ slab_helpers;
    const slab_split_header = slab_helpers;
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

    const batch_attn_inputs: []const custom.InputSlot = &.{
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

    pub const specs: []const custom.KernelSpec = &.{
        .{ .name = "sushi_m5_kv_write", .source = store_source, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("start", .int32) }, .outputs = &.{output("cache", .uint8)}, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
        .{ .name = "sushi_m5_sparse_mqa", .source = attention_source, .header = attn_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_mma", .source = mma_source, .nax = true, .header = mma_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_split", .source = split_source, .header = split_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("ids", .int32), input("start", .int32) }, .outputs = &.{ output("part_out", .float32), output("part_ml", .float32) }, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_reduce", .source = reduce_source, .inputs = &.{ input("part_out", .float32), input("part_ml", .float32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{.{ .name = "N_HEADS", .kind = .fc_int }} },
        .{ .name = "sushi_m5_kv_write_slab", .source = store_slab_source, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("phys_pages", .int32), input("meta", .int32) }, .outputs = &.{output("slab_pool", .uint8)}, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
        .{ .name = "sushi_m5_sparse_mqa_slab", .source = attention_slab_source, .header = slab_attn_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("page_lut", .int32), input("ids", .int32), input("meta", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_mma_slab", .source = mma_slab_source, .nax = true, .header = slab_mma_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("page_lut", .int32), input("ids", .int32), input("meta", .int32) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_split_slab", .source = split_slab_source, .header = slab_split_header, .inputs = &.{ input("q", .bfloat16), input("cache", .uint8), input("page_lut", .int32), input("ids", .int32), input("meta", .int32) }, .outputs = &.{ output("part_out", .float32), output("part_ml", .float32) }, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_kv_write_batch", .source = store_batch_source, .inputs = &.{ input("k", .bfloat16), input("v", .bfloat16), input("meta", .int32) }, .outputs = &.{ output("slot0", .uint8), output("slot1", .uint8), output("slot2", .uint8), output("slot3", .uint8), output("slot4", .uint8), output("slot5", .uint8), output("slot6", .uint8), output("slot7", .uint8) }, .params = &.{.{ .name = "FP8", .kind = .fc_bool }} },
        .{ .name = "sushi_m5_sparse_mqa_batch", .source = attention_batch_source, .header = attn_header, .inputs = batch_attn_inputs, .outputs = &.{output("out", .bfloat16)}, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
        .{ .name = "sushi_m5_sparse_mqa_split_batch", .source = split_batch_source, .header = split_header, .inputs = batch_attn_inputs, .outputs = &.{ output("part_out", .float32), output("part_ml", .float32) }, .params = &.{ .{ .name = "N_HEADS", .kind = .fc_int }, .{ .name = "FP8", .kind = .fc_bool } } },
    };
};

pub const moe = struct {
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
        \\inline half4 m5g_load4(const device bfloat16_t* p,bool aligned8){
        \\    return m5g_clamp_bf4(aligned8 ? *reinterpret_cast<const device bfloat4*>(p) : bfloat4(p[0],p[1],p[2],p[3]));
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
        \\                for(;k+768u<K;k+=1024u) {
        \\                    const size_t ks=size_t(k);
        \\                    uint4 w0=*reinterpret_cast<const device uint4*>(g_row+ks);
        \\                    uint4 x0=*reinterpret_cast<const device uint4*>(x_base+ks);
        \\                    uint4 w1=*reinterpret_cast<const device uint4*>(g_row+ks+256u);
        \\                    uint4 x1=*reinterpret_cast<const device uint4*>(x_base+ks+256u);
        \\                    uint4 w2=*reinterpret_cast<const device uint4*>(g_row+ks+512u);
        \\                    uint4 x2=*reinterpret_cast<const device uint4*>(x_base+ks+512u);
        \\                    uint4 w3=*reinterpret_cast<const device uint4*>(g_row+ks+768u);
        \\                    uint4 x3=*reinterpret_cast<const device uint4*>(x_base+ks+768u);
        \\                    acc0+=m5g_dot8(x0,w0);
        \\                    acc1+=m5g_dot8(x1,w1);
        \\                    acc0+=m5g_dot8(x2,w2);
        \\                    acc1+=m5g_dot8(x3,w3);
        \\                }
        \\                for(;k+256u<K;k+=512u) {
        \\                    const size_t ks=size_t(k);
        \\                    uint4 w0=*reinterpret_cast<const device uint4*>(g_row+ks), x0=*reinterpret_cast<const device uint4*>(x_base+ks);
        \\                    uint4 w1=*reinterpret_cast<const device uint4*>(g_row+ks+256u), x1=*reinterpret_cast<const device uint4*>(x_base+ks+256u);
        \\                    acc0+=m5g_dot8(x0,w0);
        \\                    acc1+=m5g_dot8(x1,w1);
        \\                }
        \\                for(;k<K;k+=256u) {
        \\                    const size_t ks=size_t(k);
        \\                    acc0+=m5g_dot8(*reinterpret_cast<const device uint4*>(x_base+ks),*reinterpret_cast<const device uint4*>(g_row+ks));
        \\                }
        \\                return simd_sum(acc0+acc1);
        \\            }
        \\            uint k=lane*8u;
        \\            for(;k+768u<K;k+=1024u) {
        \\                const size_t ks=size_t(k);
        \\                uint4 w0=*reinterpret_cast<const device uint4*>(g_row+ks);
        \\                uint4 x0=*reinterpret_cast<const device uint4*>(x_base+ks);
        \\                uint4 w1=*reinterpret_cast<const device uint4*>(g_row+ks+256u);
        \\                uint4 x1=*reinterpret_cast<const device uint4*>(x_base+ks+256u);
        \\                uint4 w2=*reinterpret_cast<const device uint4*>(g_row+ks+512u);
        \\                uint4 x2=*reinterpret_cast<const device uint4*>(x_base+ks+512u);
        \\                uint4 w3=*reinterpret_cast<const device uint4*>(g_row+ks+768u);
        \\                uint4 x3=*reinterpret_cast<const device uint4*>(x_base+ks+768u);
        \\                a0+=m5g_dot8(x0,w0);
        \\                a0+=m5g_dot8(x1,w1);
        \\                a0+=m5g_dot8(x2,w2);
        \\                a0+=m5g_dot8(x3,w3);
        \\            }
        \\            for(;k<K;k+=256u) {
        \\                const size_t ks=size_t(k);
        \\                a0+=m5g_dot8(*reinterpret_cast<const device uint4*>(x_base+ks),*reinterpret_cast<const device uint4*>(g_row+ks));
        \\            }
        \\        } else {
        \\            if(n_eq_1) {
        \\                float acc0=0.f, acc1=0.f;
        \\                uint k=lane*8u;
        \\                for(;k+256u<K;k+=512u) {
        \\                    const size_t ks=size_t(k);
        \\                    acc0+=m5g_dot8_bf(x_base+ks,g_row+ks);
        \\                    acc1+=m5g_dot8_bf(x_base+ks+256u,g_row+ks+256u);
        \\                }
        \\                for(;k<K;k+=256u) {
        \\                    const size_t ks=size_t(k);
        \\                    acc0+=m5g_dot8_bf(x_base+ks,g_row+ks);
        \\                }
        \\                return simd_sum(acc0+acc1);
        \\            }
        \\            for(uint k=lane*8u;k<K;k+=256u) {
        \\                const size_t ks=size_t(k);
        \\                a0+=m5g_dot8_bf(x_base+ks,g_row+ks);
        \\            }
        \\        }
        \\    } else {
        \\        const bool aligned8=(((reinterpret_cast<size_t>(x_base)|reinterpret_cast<size_t>(g_row))&7u)==0u);
        \\        if(aligned8) {
        \\            for(uint k=lane*4u;k<K;k+=128u) {
        \\                const size_t ks=size_t(k);
        \\                a0+=dot(float4(*reinterpret_cast<const device bfloat4*>(x_base+ks)),float4(*reinterpret_cast<const device bfloat4*>(g_row+ks)));
        \\            }
        \\        } else {
        \\            for(uint k=lane*4u;k<K;k+=128u) {
        \\                const size_t ks=size_t(k);
        \\                a0+=m5g_dot4_bf(x_base+ks,g_row+ks);
        \\            }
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
        \\inline __attribute__((always_inline)) float4 m5_coh_read_f32x4(const device float* p,size_t i){
        \\    return as_type<float4>(((const device coherent(device) uint4*)(p+i))[0]);
        \\}
        \\inline __attribute__((always_inline)) void m5_coh_write_f32(device float* p,size_t i,float v){
        \\    ((device coherent(device) uint*)p)[i]=as_type<uint>(v);
        \\}
        \\#else
        \\inline __attribute__((always_inline)) float m5_coh_read_f32(const device float* p,size_t i){
        \\    return as_type<float>(metal::atomic_load_explicit((device metal::atomic_uint*)((const device uint*)p+i),metal::memory_order_relaxed));
        \\}
        \\inline __attribute__((always_inline)) float4 m5_coh_read_f32x4(const device float* p,size_t i){
        \\    return float4(m5_coh_read_f32(p,i),m5_coh_read_f32(p,i+1u),m5_coh_read_f32(p,i+2u),m5_coh_read_f32(p,i+3u));
        \\}
        \\inline __attribute__((always_inline)) void m5_coh_write_f32(device float* p,size_t i,float v){
        \\    metal::atomic_store_explicit((device metal::atomic_uint*)((device uint*)p+i),as_type<uint>(v),metal::memory_order_relaxed);
        \\}
        \\#endif
        \\template<uint NKEYS,bool VEC128,bool COHERENT>
        \\inline __attribute__((always_inline)) void m5_route_row_impl(const device float* row_l,const device float* bias,
        \\    device uint* ids_out,device float* weights_out,uint n,uint topk,
        \\    float routed_scale,bool bias_on_logits,bool has_mult,uint e_lo,uint e_hi,uint lane){
        \\    float keys[NKEYS];
        \\    if(VEC128) {
        \\        // Coalesced float4 loads (1x..4x 16B per lane) + hardware fast::exp for 128/256/512 experts.
        \\        const bool coh_aligned16 = !COHERENT || ((reinterpret_cast<size_t>(row_l) & 15u) == 0u);
        \\        #pragma unroll
        \\        for(uint g=0;g<NKEYS/4u;g++) {
        \\            const size_t e=size_t(g)*128u+size_t(lane)*4u;
        \\            float4 v=COHERENT
        \\                ? (coh_aligned16 ? m5_coh_read_f32x4(row_l,e)
        \\                    : float4(m5_coh_read_f32(row_l,e),m5_coh_read_f32(row_l,e+1u),m5_coh_read_f32(row_l,e+2u),m5_coh_read_f32(row_l,e+3u)))
        \\                : *reinterpret_cast<const device float4*>(row_l+e);
        \\            float4 b=*reinterpret_cast<const device float4*>(bias+e);
        \\            float4 k;
        \\            if(bias_on_logits) {
        \\                k=v+b;
        \\            } else {
        \\                float4 s=1.f/(1.f+exp(-v));
        \\                if(has_mult) {
        \\                    float4 m=*reinterpret_cast<const device float4*>(bias+size_t(n)+e);
        \\                    k=metal::fma(s,m,b);
        \\                } else {
        \\                    k=s+b;
        \\                }
        \\            }
        \\            #pragma unroll
        \\            for(uint c=0;c<4u;c++) keys[g*4u+c]=isnan(k[c])?INFINITY:k[c];
        \\        }
        \\    } else {
        \\        #pragma unroll
        \\        for(uint i=0;i<NKEYS;i++) {
        \\            uint e=i*32u+lane;
        \\            const size_t es=size_t(e);
        \\            float v=e<n?(COHERENT?m5_coh_read_f32(row_l,es):row_l[es]):0.f;
        \\            float key=-INFINITY;
        \\            if(e<n) {
        \\                if(bias_on_logits) {
        \\                    key=v+bias[es];
        \\                } else {
        \\                    float s=1.f/(1.f+exp(-v));
        \\                    key=has_mult ? metal::fma(s,bias[size_t(n)+es],bias[es]) : (s+bias[es]);
        \\                }
        \\            }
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
        \\    float lv=lane<topk ? (COHERENT?m5_coh_read_f32(row_l,size_t(selected)):row_l[size_t(selected)]) : 0.f;
        \\    float score=lane<topk ? 1.f/(1.f+precise::exp(-lv)) : 0.f;
        \\    float sum=0.f;
        \\    for(uint k=0;k<topk;k++) sum+=simd_shuffle(score,ushort(k));
        \\    if(lane<topk) {
        \\        float w=sum>0.f ? (score/sum*routed_scale) : 0.f;
        \\        if(e_hi>0u) {
        \\            bool mine=(selected>=e_lo && selected<e_hi);
        \\            ids_out[lane]=mine ? (selected-e_lo) : (e_hi-e_lo);
        \\            weights_out[lane]=mine ? w : 0.f;
        \\        } else {
        \\            ids_out[lane]=selected;
        \\            weights_out[lane]=w;
        \\        }
        \\    }
        \\}
        \\template<bool COHERENT=false>
        \\inline __attribute__((always_inline)) void m5_route_row(const device float* row_l,const device float* bias,
        \\    device uint* ids_out,device float* weights_out,uint n,uint topk,
        \\    float routed_scale,bool bias_on_logits,bool has_mult,uint e_lo,uint e_hi,uint lane){
        \\    if(n==512u) m5_route_row_impl<16u,true,COHERENT>(row_l,bias,ids_out,weights_out,512u,topk,routed_scale,bias_on_logits,has_mult,e_lo,e_hi,lane);
        \\    else if(n==256u) m5_route_row_impl<8u,true,COHERENT>(row_l,bias,ids_out,weights_out,256u,topk,routed_scale,bias_on_logits,has_mult,e_lo,e_hi,lane);
        \\    else if(n==128u) m5_route_row_impl<4u,true,COHERENT>(row_l,bias,ids_out,weights_out,128u,topk,routed_scale,bias_on_logits,has_mult,e_lo,e_hi,lane);
        \\    else m5_route_row_impl<16u,false,COHERENT>(row_l,bias,ids_out,weights_out,n,topk,routed_scale,bias_on_logits,has_mult,e_lo,e_hi,lane);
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
        \\            for(;k+768u<K;k+=1024u) {
        \\                const size_t ks=size_t(k);
        \\                uint4 w0=*reinterpret_cast<const device uint4*>(g_row+ks);
        \\                uint4 x0=*reinterpret_cast<const device uint4*>(x_base+ks);
        \\                uint4 w1=*reinterpret_cast<const device uint4*>(g_row+ks+256u);
        \\                uint4 x1=*reinterpret_cast<const device uint4*>(x_base+ks+256u);
        \\                uint4 w2=*reinterpret_cast<const device uint4*>(g_row+ks+512u);
        \\                uint4 x2=*reinterpret_cast<const device uint4*>(x_base+ks+512u);
        \\                uint4 w3=*reinterpret_cast<const device uint4*>(g_row+ks+768u);
        \\                uint4 x3=*reinterpret_cast<const device uint4*>(x_base+ks+768u);
        \\                acc0+=m5g_dot8(x0,w0);
        \\                acc1+=m5g_dot8(x1,w1);
        \\                acc0+=m5g_dot8(x2,w2);
        \\                acc1+=m5g_dot8(x3,w3);
        \\            }
        \\            for(;k+256u<K;k+=512u) {
        \\                const size_t ks=size_t(k);
        \\                uint4 w0=*reinterpret_cast<const device uint4*>(g_row+ks), x0=*reinterpret_cast<const device uint4*>(x_base+ks);
        \\                uint4 w1=*reinterpret_cast<const device uint4*>(g_row+ks+256u), x1=*reinterpret_cast<const device uint4*>(x_base+ks+256u);
        \\                acc0+=m5g_dot8(x0,w0);
        \\                acc1+=m5g_dot8(x1,w1);
        \\            }
        \\            for(;k<K;k+=256u) {
        \\                const size_t ks=size_t(k);
        \\                acc0+=m5g_dot8(*reinterpret_cast<const device uint4*>(x_base+ks),*reinterpret_cast<const device uint4*>(g_row+ks));
        \\            }
        \\            float y=simd_sum(acc0+acc1);
        \\            if(!lane) logits[size_t(t)*E+e]=y;
        \\            return;
        \\        }
        \\        if(!second) {
        \\            uint k=lane*8u;
        \\            for(;k+768u<K;k+=1024u) {
        \\                const size_t ks=size_t(k);
        \\                uint4 w0=*reinterpret_cast<const device uint4*>(g_row+ks);
        \\                uint4 x0=*reinterpret_cast<const device uint4*>(x_base+ks);
        \\                uint4 w1=*reinterpret_cast<const device uint4*>(g_row+ks+256u);
        \\                uint4 x1=*reinterpret_cast<const device uint4*>(x_base+ks+256u);
        \\                uint4 w2=*reinterpret_cast<const device uint4*>(g_row+ks+512u);
        \\                uint4 x2=*reinterpret_cast<const device uint4*>(x_base+ks+512u);
        \\                uint4 w3=*reinterpret_cast<const device uint4*>(g_row+ks+768u);
        \\                uint4 x3=*reinterpret_cast<const device uint4*>(x_base+ks+768u);
        \\                a0+=m5g_dot8(x0,w0);
        \\                a0+=m5g_dot8(x1,w1);
        \\                a0+=m5g_dot8(x2,w2);
        \\                a0+=m5g_dot8(x3,w3);
        \\            }
        \\            for(;k<K;k+=256u) {
        \\                const size_t ks=size_t(k);
        \\                a0+=m5g_dot8(*reinterpret_cast<const device uint4*>(x_base+ks),*reinterpret_cast<const device uint4*>(g_row+ks));
        \\            }
        \\        } else {
        \\            const device bfloat16_t* x1_base=x_base+size_t(4u)*K;
        \\            uint k=lane*8u;
        \\            for(;k+256u<K;k+=512u) {
        \\                const size_t ks=size_t(k);
        \\                uint4 w0=*reinterpret_cast<const device uint4*>(g_row+ks);
        \\                uint4 w1=*reinterpret_cast<const device uint4*>(g_row+ks+256u);
        \\                uint4 x00=*reinterpret_cast<const device uint4*>(x_base+ks);
        \\                uint4 x01=*reinterpret_cast<const device uint4*>(x_base+ks+256u);
        \\                uint4 x10=*reinterpret_cast<const device uint4*>(x1_base+ks);
        \\                uint4 x11=*reinterpret_cast<const device uint4*>(x1_base+ks+256u);
        \\                float4 lo0=float4(as_type<bfloat4>(w0.xy)), hi0=float4(as_type<bfloat4>(w0.zw));
        \\                float4 lo1=float4(as_type<bfloat4>(w1.xy)), hi1=float4(as_type<bfloat4>(w1.zw));
        \\                a0+=m5g_dot8_w(x00,lo0,hi0);
        \\                a1+=m5g_dot8_w(x10,lo0,hi0);
        \\                a0+=m5g_dot8_w(x01,lo1,hi1);
        \\                a1+=m5g_dot8_w(x11,lo1,hi1);
        \\            }
        \\            for(;k<K;k+=256u) {
        \\                const size_t ks=size_t(k);
        \\                uint4 w=*reinterpret_cast<const device uint4*>(g_row+ks);
        \\                float4 lo=float4(as_type<bfloat4>(w.xy)), hi=float4(as_type<bfloat4>(w.zw));
        \\                a0+=m5g_dot8_w(*reinterpret_cast<const device uint4*>(x_base+ks),lo,hi);
        \\                a1+=m5g_dot8_w(*reinterpret_cast<const device uint4*>(x1_base+ks),lo,hi);
        \\            }
        \\        }
        \\    } else {
        \\        if(n==1u) {
        \\            float acc0=0.f, acc1=0.f;
        \\            uint k=lane*8u;
        \\            for(;k+256u<K;k+=512u) {
        \\                const size_t ks=size_t(k);
        \\                acc0+=m5g_dot8_bf(x_base+ks,g_row+ks);
        \\                acc1+=m5g_dot8_bf(x_base+ks+256u,g_row+ks+256u);
        \\            }
        \\            for(;k<K;k+=256u) {
        \\                const size_t ks=size_t(k);
        \\                acc0+=m5g_dot8_bf(x_base+ks,g_row+ks);
        \\            }
        \\            float y=simd_sum(acc0+acc1);
        \\            if(!lane) logits[size_t(t)*E+e]=y;
        \\            return;
        \\        }
        \\        for(uint k=lane*8u;k<K;k+=256u) {
        \\            const size_t ks=size_t(k);
        \\            const device bfloat16_t* gp=g_row+ks;
        \\            a0+=m5g_dot8_bf(x_base+ks,gp);
        \\            if(second) a1+=m5g_dot8_bf(x_base+size_t(4u)*K+ks,gp);
        \\        }
        \\    }
        \\} else {
        \\    const bool aligned8=(((reinterpret_cast<size_t>(x_base)|reinterpret_cast<size_t>(g_row))&7u)==0u);
        \\    if(aligned8) {
        \\        for(uint k=lane*4u;k<K;k+=128u) {
        \\            const size_t ks=size_t(k);
        \\            float4 w=float4(*reinterpret_cast<const device bfloat4*>(g_row+ks));
        \\            a0+=dot(float4(*reinterpret_cast<const device bfloat4*>(x_base+ks)),w);
        \\            if(second) a1+=dot(float4(*reinterpret_cast<const device bfloat4*>(x_base+size_t(4u)*K+ks)),w);
        \\        }
        \\    } else {
        \\        for(uint k=lane*4u;k<K;k+=128u) {
        \\            const size_t ks=size_t(k);
        \\            const device bfloat16_t* gp=g_row+ks;
        \\            a0+=m5g_dot4_bf(x_base+ks,gp);
        \\            if(second) a1+=m5g_dot4_bf(x_base+size_t(4u)*K+ks,gp);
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
        \\const size_t bases=reinterpret_cast<size_t>(shortcut)|reinterpret_cast<size_t>(gate);
        \\const bool vec8=!(K&7) && !(bases&15u);
        \\const bool vec4=!(bases&7u);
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
        \\                m5g_load4(shortcut+size_t(arow)*K+kc,vec4):half4(0);
        \\            *reinterpret_cast<threadgroup half4*>(&B_s[row][col+s])=kc<K ?
        \\                m5g_load4(gate+size_t(brow)*K+kc,vec4):half4(0);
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
        \\const uint bw=uint(bias_ndim==1?bias_shape[0]:bias_shape[1]);
        \\const bool has_mult=!BIAS_ON_LOGITS && bw==2u*n;
        \\m5_route_row(logits+size_t(t)*n,bias+(bias_ndim==1?0:size_t(t)*bw),ids+size_t(t)*topk,weights+size_t(t)*topk,
        \\    n,topk,as_type<float>(ROUTED_SCALE),BIAS_ON_LOGITS,has_mult,uint(E_LO),uint(E_HI),lane);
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
        \\    for(uint eo=0u;eo<e_per_tg;eo++) {
        \\        uint e=e_base+eo;
        \\        if(e>=E) break;
        \\        const device bfloat16_t* g_row=gate+size_t(e)*K;
        \\        if(second && !(K&7u) && (((reinterpret_cast<size_t>(x_base)|reinterpret_cast<size_t>(g_row))&15u)==0u)) {
        \\            const device bfloat16_t* x1_base=x_base+size_t(4u)*K;
        \\            float a0=0.f, a1=0.f;
        \\            uint k=lane*8u;
        \\            for(;k+256u<K;k+=512u) {
        \\                const size_t ks=size_t(k);
        \\                uint4 w0=*reinterpret_cast<const device uint4*>(g_row+ks);
        \\                uint4 w1=*reinterpret_cast<const device uint4*>(g_row+ks+256u);
        \\                uint4 x00=*reinterpret_cast<const device uint4*>(x_base+ks);
        \\                uint4 x01=*reinterpret_cast<const device uint4*>(x_base+ks+256u);
        \\                uint4 x10=*reinterpret_cast<const device uint4*>(x1_base+ks);
        \\                uint4 x11=*reinterpret_cast<const device uint4*>(x1_base+ks+256u);
        \\                float4 lo0=float4(as_type<bfloat4>(w0.xy)), hi0=float4(as_type<bfloat4>(w0.zw));
        \\                float4 lo1=float4(as_type<bfloat4>(w1.xy)), hi1=float4(as_type<bfloat4>(w1.zw));
        \\                a0+=m5g_dot8_w(x00,lo0,hi0);
        \\                a1+=m5g_dot8_w(x10,lo0,hi0);
        \\                a0+=m5g_dot8_w(x01,lo1,hi1);
        \\                a1+=m5g_dot8_w(x11,lo1,hi1);
        \\            }
        \\            for(;k<K;k+=256u) {
        \\                const size_t ks=size_t(k);
        \\                uint4 w=*reinterpret_cast<const device uint4*>(g_row+ks);
        \\                float4 lo=float4(as_type<bfloat4>(w.xy)), hi=float4(as_type<bfloat4>(w.zw));
        \\                a0+=m5g_dot8_w(*reinterpret_cast<const device uint4*>(x_base+ks),lo,hi);
        \\                a1+=m5g_dot8_w(*reinterpret_cast<const device uint4*>(x1_base+ks),lo,hi);
        \\            }
        \\            float y0=simd_sum(a0), y1=simd_sum(a1);
        \\            if(!lane) {
        \\                m5_coh_write_f32(scratch,size_t(t+sg)*E+size_t(e),y0);
        \\                m5_coh_write_f32(scratch,size_t(t+sg+4u)*E+size_t(e),y1);
        \\            }
        \\        } else {
        \\            float y=m5g_dot_row_expert(x_base,g_row,K,lane,n==1u);
        \\            if(!lane) m5_coh_write_f32(scratch,size_t(t+sg)*E+size_t(e),y);
        \\            if(second) {
        \\                float y1=m5g_dot_row_expert(x_base+size_t(4u)*K,g_row,K,lane,false);
        \\                if(!lane) m5_coh_write_f32(scratch,size_t(t+sg+4u)*E+size_t(e),y1);
        \\            }
        \\        }
        \\    }
        \\}
        \\if(!lane) metal::atomic_thread_fence(metal::mem_flags::mem_device,metal::memory_order_seq_cst,metal::thread_scope_device);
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
        \\const bool has_mult=!BIAS_ON_LOGITS && (uint(bias_shape[0])==2u*E);
        \\m5_route_row<true>(scratch+size_t(t+sg)*E,bias,ids+size_t(t+sg)*topk,weights+size_t(t+sg)*topk,
        \\    E,topk,as_type<float>(ROUTED_SCALE),BIAS_ON_LOGITS,has_mult,uint(E_LO),uint(E_HI),lane);
        \\if(second) {
        \\    m5_route_row<true>(scratch+size_t(t+sg+4u)*E,bias,ids+size_t(t+sg+4u)*topk,weights+size_t(t+sg+4u)*topk,
        \\        E,topk,as_type<float>(ROUTED_SCALE),BIAS_ON_LOGITS,has_mult,uint(E_LO),uint(E_HI),lane);
        \\}
    ;

    pub const expert_source =
        \\uint lane=thread_index_in_simdgroup,col=2*threadgroup_position_in_grid.x;
        \\uint slot=threadgroup_position_in_grid.y;
        \\uint e=ids[slot];
        \\if(e>=uint(w_shape[0])) return;
        \\uint K=x_shape[1],N=w_shape[1],blocks=K/32;
        \\bool fuse=UP;
        \\size_t base=size_t(e)*N;
        \\size_t bank=base*(K/2);
        \\size_t a=size_t(fuse?slot/uint(TOPK):slot)*K;
        \\size_t dst=size_t(slot)*N;
    ++ "\n" ++ lossless.decodeBody("exponent[c]=scales[(base+row)*blocks+b+lane];");

    // GPUs without NAX. Each lane reads eight codes of a row per 256-column step and keeps one FP32
    // sum per pair, so a pair's bits depend on neither the batch nor the rows a SIMD group takes:
    // the short up rows run eight to a group and four groups a threadgroup one pair at a time, the
    // down rows four to a group and two groups a threadgroup, as the sorted variant walks each
    // expert window in runs of 8, 4, 2 or 1 pairs over the same rows.
    pub const qmv_header = lossless.fp4_header ++ "\n" ++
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

    const qmv_win_prologue = qmv_prologue ++
        \\uint win=3*threadgroup_position_in_grid.y,live=windows[win+2];
        \\if(!live) return;
        \\const device uint* run=slots+windows[win+1];
        \\const size_t e=windows[win];
        \\
    ;

    pub const expert_mv_source = qmv_prologue ++
        \\uint slot[1]={threadgroup_position_in_grid.y};
        \\uint e=ids[slot[0]];
        \\if(e>=uint(w_shape[0])) return;
        \\uint x0=threadgroup_position_in_grid.x,sg=simdgroup_index_in_threadgroup;
        \\if(UP) m5q_rows<1,UP_ROWS>(x,w,scales,out,slot,e,(x0*UP_GROUPS+sg)*UP_ROWS,K,N,lane,uint(TOPK),true,limit);
        \\else m5q_rows<1,ROWS>(x,w,scales,out,slot,e,(x0*GROUPS+sg)*ROWS,K,N,lane,uint(TOPK),false,limit);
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
        \\            for(uint k=0;k<uint(TOPK);k++) {
        \\                float w=weights[t*topk+k];
        \\                if(w!=0.0f) sum=fma(w,src[(t*topk+k)*d+c],sum);
        \\            }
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
        \\float inv=precise::rsqrt(total/float(D)+as_type<float>(EPS));
        \\#pragma clang loop unroll(full)
        \\for(uint i=0;i<2;i++) {
        \\    uint c=base+i*256;
        \\    if(c<d) {
        \\        bfloat4 raw=bfloat4(float4(bfloat4(float4(v[i])*inv))*float4(scale[c]));
        \\        dst[t*d+c]=ROTATE ? rotate_bf16(raw,c*4,lane) : raw;
        \\    }
        \\}
    ;
    const gate_inputs = [_]custom.InputSlot{ input("shortcut", .bfloat16), input("gate", .bfloat16) };
    const expert_inputs = [_]custom.InputSlot{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("ids", .uint32) };
    const sorted_expert_inputs = [_]custom.InputSlot{ input("x", .float32), input("w", .uint8), input("scales", .uint8), input("slots", .uint32), input("windows", .uint32) };
    const qmv_params = [_]custom.ParamSpec{
        .{ .name = "TOPK", .kind = .fc_int },
        .{ .name = "CLAMP", .kind = .fc_int, .default_int = @bitCast(@as(f32, 16.0)) },
        .{ .name = "UP", .kind = .fc_bool },
    };

    pub const specs: []const custom.KernelSpec = &.{
        .{ .name = "sushi_m5_router", .disambig = "range", .header = router_header, .source = router_source, .inputs = &.{ input("logits", .float32), input("bias", .float32) }, .outputs = &.{ output("ids", .uint32), output("weights", .float32) }, .params = &.{
            .{ .name = "NUM_EXPERTS", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ROUTED_SCALE", .kind = .fc_int },
            .{ .name = "BIAS_ON_LOGITS", .kind = .fc_bool },
            .{ .name = "E_LO", .kind = .fc_int, .default_int = 0 },
            .{ .name = "E_HI", .kind = .fc_int, .default_int = 0 },
        } },
        .{ .name = "sushi_m5_expert", .source = expert_source, .header = lossless.fp4_header, .inputs = &expert_inputs, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
        .{ .header = mlp.rotation_header, .name = "sushi_m5_mix_norm", .source = mix_source, .inputs = &.{ input("values", .float32), input("weights", .float32), input("norm", .bfloat16) }, .outputs = &.{output("out", .bfloat16)}, .params = &.{
            .{ .name = "ROTATE", .kind = .fc_bool },
            .{ .name = "D", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "EPS", .kind = .fc_int, .default_int = @bitCast(@as(f32, 1e-5)) },
        } },
        .{ .name = "sushi_m5_gate_logits", .header = gate_header, .source = gate_source, .inputs = &gate_inputs, .outputs = &.{output("logits", .float32)}, .params = &.{} },
        .{ .name = "sushi_m5_gate_logits_mma", .header = gate_header, .source = gate_mma_source, .inputs = &gate_inputs, .outputs = &.{output("logits", .float32)}, .params = &.{} },
        .{ .name = "sushi_m5_expert_mv", .source = expert_mv_source, .header = qmv_header, .inputs = &expert_inputs, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
        .{ .name = "sushi_m5_expert_mm", .source = expert_mm_source, .header = qmv_header, .inputs = &sorted_expert_inputs, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
        .{ .name = "sushi_m5_expert_mma", .source = expert_mma_source, .header = qmv_header, .inputs = &sorted_expert_inputs, .outputs = &.{output("out", .float32)}, .params = &qmv_params },
        .{ .name = "sushi_m5_gate_logits_router", .disambig = "range", .header = gate_header ++ "\n" ++ router_header, .source = gate_router_source, .inputs = &.{ input("shortcut", .bfloat16), input("gate", .bfloat16), input("bias", .float32) }, .outputs = &.{ output("ids", .uint32), output("weights", .float32), output("ctr", .uint32) }, .params = &.{
            .{ .name = "NUM_EXPERTS", .kind = .fc_int },
            .{ .name = "TOPK", .kind = .fc_int },
            .{ .name = "ROUTED_SCALE", .kind = .fc_int },
            .{ .name = "BIAS_ON_LOGITS", .kind = .fc_bool },
            .{ .name = "CTR", .kind = .fc_int },
            .{ .name = "EXPERTS_PER_TG", .kind = .fc_int },
            .{ .name = "E_LO", .kind = .fc_int, .default_int = 0 },
            .{ .name = "E_HI", .kind = .fc_int, .default_int = 0 },
        } },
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
        \\for(uint i=e;i<count;i+=512){
        \\    uint id=ids[i];
        \\    if(id<uint(EXPERTS)) atomic_fetch_add_explicit(cursor+id,1u,memory_order_relaxed);
        \\}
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
        \\for(uint w=totals[16].y+e;w<capacity;w+=512) windows[3*w+2]=0;
        \\for(uint i=e;i<count;i+=512){
        \\    uint id=ids[i];
        \\    if(id<uint(EXPERTS)){
        \\        uint pos=atomic_fetch_add_explicit(cursor+id,1u,memory_order_relaxed);
        \\        slots[pos]=i;
        \\    }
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

    // Shared 64x64 NAX tile coordinates (eight 16x32 MPP tiles per threadgroup).
    pub const nax_tile_coords =
        \\uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
        \\uint ox=((lane&1)+((lane>>2)&2))*4, oy=((lane>>1)&3)+((lane>>2)&4);
        \\uint tile=threadgroup_position_in_grid.x*64, col=(sg&1)*32+ox;
        \\uint m=(sg>>1)*16, row=m+oy;
    ;

    pub const nax_op_init =
        \\constexpr auto desc=matmul2d_descriptor(16,32,32,false,true,false,matmul2d_descriptor::mode::multiply);
        \\matmul2d<desc,execution_simdgroup> op;
        \\float4 acc[4]={};
    ;

    /// Single K=32 MPP int8 matmul step plus per-block activation & UE8M0 weight scaling.
    pub fn naxMppStep(
        comptime stride: []const u8,
        comptime xs_stride: []const u8,
        comptime blk: []const u8,
        comptime b_elem: []const u8,
        comptime exp_base: []const u8,
    ) []const u8 {
        return "auto left=op.get_left_input_cooperative_tensor<int8_t,int8_t,int32_t>();\n" ++
            "auto right=op.get_right_input_cooperative_tensor<int8_t,int8_t,int32_t>();\n" ++
            "auto c=op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,metal::remove_addrspace_t<decltype(right)>,int32_t>();\n" ++
            "thread uint *ap=(thread uint*)&left, *bp=(thread uint*)&right;\n" ++
            "const device int8_t *x0=x+size_t(a0)*" ++ stride ++ "+" ++ blk ++ "*32+ox;\n" ++
            "const device int8_t *x1=x+size_t(a1)*" ++ stride ++ "+" ++ blk ++ "*32+ox;\n" ++
            "ap[0]=*(const device uint*)x0; ap[1]=*(const device uint*)x1;\n" ++
            "ap[2]=*(const device uint*)(x0+16); ap[3]=*(const device uint*)(x1+16);\n" ++
            "float s0=0.5f*xs[size_t(a0)*" ++ xs_stride ++ "+" ++ blk ++ "], s1=0.5f*xs[size_t(a1)*" ++ xs_stride ++ "+" ++ blk ++ "];\n" ++
            "#pragma clang loop unroll(full)\n" ++
            "for(uint h=0;h<8;h++) bp[h]=" ++ b_elem ++ ";\n" ++
            "op.run(left,right,c);\n" ++
            "#pragma clang loop unroll(full)\n" ++
            "for(uint j=0;j<2;j++){\n" ++
            "    float4 sw=weight_scale(*(threadgroup uchar4*)(" ++ exp_base ++ "+col+16*j));\n" ++
            "    #pragma clang loop unroll(full)\n" ++
            "    for(uint i=0;i<4;i++){\n" ++
            "        acc[2*j][i]=fma(float(c[8*j+i]),s0*sw[i],acc[2*j][i]);\n" ++
            "        acc[2*j+1][i]=fma(float(c[8*j+4+i]),s1*sw[i],acc[2*j+1][i]);\n" ++
            "    }\n" ++
            "}";
    }

    /// Shared epilogue: fuse relu2 + dynamic per-32 INT8 quant (up) or scatter FP32 pairs (down).
    pub fn naxEpilogue(comptime skip_cond: []const u8, comptime q_pitch: []const u8) []const u8 {
        return "if(" ++ skip_cond ++ ") return;\n" ++
            "#pragma clang loop unroll(full)\n" ++
            "for(uint j=0;j<2;j++){\n" ++
            "    uint r=row+j*8;\n" ++
            "    float4 lo=acc[j], hi=acc[j+2];\n" ++
            "    if(FUSE_ACT){\n" ++
            "        lo=relu2(lo,as_type<float>(CLAMP));\n" ++
            "        hi=relu2(hi,as_type<float>(CLAMP));\n" ++
            "        float4 v=max(lo,hi);\n" ++
            "        float peak=max(max(v.x,v.y),max(v.z,v.w));\n" ++
            "        peak=max(peak,simd_shuffle_xor(peak,1));\n" ++
            "        peak=max(peak,simd_shuffle_xor(peak,8));\n" ++
            "        float sx=precise::divide(peak,127.0f);\n" ++
            "        if(r<live){\n" ++
            "            size_t off=size_t(start+r)*" ++ q_pitch ++ "+tile+col;\n" ++
            "            if(ox==0) qs[off/32]=sx;\n" ++
            "            *(device char4*)(q+off)=sx==0?char4(0):char4(rint(min(precise::divide(lo,float4(sx)),127.0f)));\n" ++
            "            *(device char4*)(q+off+16)=sx==0?char4(0):char4(rint(min(precise::divide(hi,float4(sx)),127.0f)));\n" ++
            "        }\n" ++
            "    }else if(r<live){\n" ++
            "        size_t off=size_t(slots[start+r])*N+tile+col;\n" ++
            "        *(device float4*)(pairs+off)=lo;\n" ++
            "        *(device float4*)(pairs+off+16)=hi;\n" ++
            "    }\n" ++
            "}";
    }

    // A 64x64 group has eight 16x32 MPP tiles. Each K=32 dot is bounded by
    // 32*127*12 = 48768, exact in i32 and f32. Adjacent blocks have independent
    // activation scales, so combining their integer sums would lose precision.
    pub const gemm_source =
        \\uint win=threadgroup_position_in_grid.y*3, live=windows[win+2];
        \\if(!live) return;
        \\uint start=windows[win+1], N=w_shape[1], K=x_shape[1], blocks=K/32;
    ++ "\n" ++ nax_tile_coords ++ "\n" ++
        \\uint r0=start+min(row,live-1), r1=start+min(row+8,live-1);
        \\uint a0=FUSE_ACT?slots[r0]/uint(TOPK):r0, a1=FUSE_ACT?slots[r1]/uint(TOPK):r1;
        \\size_t bank=size_t(windows[win])*N+tile;
        \\threadgroup uint bT_tg[2][8][2][32];
        \\alignas(4) threadgroup uchar exps[2][64];
    ++ "\n" ++ nax_op_init ++ "\n" ++
        \\for(uint k=0;k<blocks;k++){
        \\    uint buf=k&1;
        \\    size_t wr=bank+(sg&3)*16+oy;
        \\    size_t p=wr*(K/2)+k*16+(sg>>2)*8+ox/2;
        \\    bT_tg[buf][sg][0][lane]=unpack4(*(const device ushort*)(w+p));
        \\    bT_tg[buf][sg][1][lane]=unpack4(*(const device ushort*)(w+p+8*(K/2)));
        \\    if(sg<2) exps[buf][sg*32+lane]=ws[(bank+sg*32+lane)*blocks+k];
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    if(m<live){
    ++ "\n" ++ naxMppStep("K", "blocks", "k", "bT_tg[buf][(h&4)+(sg&1)*2+((h>>1)&1)][h&1][lane]", "exps[buf]") ++ "\n" ++
        \\    }
        \\}
    ++ "\n" ++ naxEpilogue("m>=live", "N");

    pub const mix_source =
        \\uint i=thread_position_in_grid.x, n=pairs_shape[1], t=i/n;
        \\float sum=0;
        \\for(uint k=0;k<uint(TOPK);k++){
        \\    float w=weights[t*uint(TOPK)+k];
        \\    if(w!=0.0f) sum=fma(w,pairs[size_t(t*uint(TOPK)+k)*n+i%n],sum);
        \\}
        \\out[i]=sum;
    ;

    pub fn quantSpec(comptime name: []const u8) custom.KernelSpec {
        return .{
            .name = name,
            .source = quant_source,
            .inputs = &.{.{ .name = "x", .ty = .{ .param = "X" } }},
            .outputs = &.{ output("q", .int8), output("scales", .float32) },
            .params = &.{.{ .name = "X", .kind = .io_dtype, .dtypes = &.{ .bfloat16, .float32 } }},
        };
    }

    pub fn sortSpec(comptime name: []const u8) custom.KernelSpec {
        return .{
            .name = name,
            .source = sort_source,
            .inputs = &.{input("ids", .uint32)},
            .outputs = &.{ output("slots", .uint32), output("windows", .uint32) },
            .params = &.{.{ .name = "EXPERTS", .kind = .fc_int }},
        };
    }

    pub fn mixSpec(comptime name: []const u8) custom.KernelSpec {
        return .{
            .name = name,
            .source = mix_source,
            .inputs = &.{ input("pairs", .float32), input("weights", .float32) },
            .outputs = &.{output("out", .float32)},
            .params = &.{.{ .name = "TOPK", .kind = .fc_int }},
        };
    }

    pub const specs: []const custom.KernelSpec = &.{
        quantSpec("m5_mxfp4_quant_act_i8"),
        sortSpec("m5_mxfp4_sort_routes"),
        .{
            .name = "m5_mxfp4_nax_i8_gemm",
            .nax = true,
            .header = gemm_header,
            .source = gemm_source,
            .inputs = &.{ input("x", .int8), input("xs", .float32), input("w", .uint8), input("ws", .uint8), input("slots", .uint32), input("windows", .uint32) },
            .outputs = &.{ output("q", .int8), output("qs", .float32), output("pairs", .float32) },
            .params = &.{ .{ .name = "TOPK", .kind = .fc_int }, .{ .name = "FUSE_ACT", .kind = .fc_bool }, .{ .name = "CLAMP", .kind = .fc_int } },
        },
        mixSpec("m5_mxfp4_mix"),
    };
};
