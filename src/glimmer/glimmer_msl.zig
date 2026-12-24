//! Pure-MSL kernel specifications for Muse-Glimmer-1.5 (`sushi.metallib`).
//! Imports ONLY `../tensor/metallib_custom.zig` — ZERO runtime MLX/Metal imports.
//!
//! All 16 kernels are function-constant-first and strictly `<= 8,192 B` TG SRAM
//! (max `5,184 B` in `sushi_glimmer_attn_nax`).
const custom = @import("../tensor/metallib_custom.zig");
const KernelSpec = custom.KernelSpec;
const InputSlot = custom.InputSlot;
const OutputSlot = custom.OutputSlot;

fn inp(name: []const u8, dt: custom.Dtype) InputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}

fn outp(name: []const u8, dt: custom.Dtype) OutputSlot {
    return .{ .name = name, .ty = .{ .fixed = dt } };
}

// ── 1. Unified RMSNorm (MODE=0: weightless, MODE=1: centered 1+w, MODE=2: standard w) ──
// 256 threads/TG, 32 B TG SRAM, 16 B uint4 loads/stores when D % 8 == 0.

pub const rmsnorm_spec: KernelSpec = .{
    .name = "sushi_glimmer_rmsnorm",
    .inputs = &.{ inp("x", .bfloat16), inp("w", .bfloat16), inp("eps_buf", .float32) },
    .outputs = &.{outp("out", .bfloat16)},
    .params = &.{.{ .name = "MODE", .kind = .fc_int, .ints = &.{ 0, 1, 2 } }},
    .source =
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\const uint D = uint(x_shape[1]);
    \\const device bfloat16_t* xr = x + size_t(row) * size_t(D);
    \\device bfloat16_t* yr = out + size_t(row) * size_t(D);
    \\threadgroup float sg_sum[8];
    \\if ((D & 7u) == 0u) {
    \\    float acc = 0.0f;
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 raw = *reinterpret_cast<const device uint4*>(xr + i);
    \\        const float4 vlo = float4(as_type<bfloat4>(raw.xy));
    \\        const float4 vhi = float4(as_type<bfloat4>(raw.zw));
    \\        acc += vlo.x * vlo.x + vlo.y * vlo.y + vlo.z * vlo.z + vlo.w * vlo.w
    \\             + vhi.x * vhi.x + vhi.y * vhi.y + vhi.z * vhi.z + vhi.w * vhi.w;
    \\    }
    \\    const float s = simd_sum(acc);
    \\    if (lane == 0u) sg_sum[sg] = s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])
    \\                      + (sg_sum[4] + sg_sum[5]) + (sg_sum[6] + sg_sum[7]);
    \\    const float inv_rms = 1.0f / precise::sqrt(total / float(D) + eps_buf[0]);
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 raw = *reinterpret_cast<const device uint4*>(xr + i);
    \\        float4 vlo = float4(as_type<bfloat4>(raw.xy)) * inv_rms;
    \\        float4 vhi = float4(as_type<bfloat4>(raw.zw)) * inv_rms;
    \\        if (MODE == 1) {
    \\            const uint4 wraw = *reinterpret_cast<const device uint4*>(w + i);
    \\            vlo *= (float4(1.0f) + float4(as_type<bfloat4>(wraw.xy)));
    \\            vhi *= (float4(1.0f) + float4(as_type<bfloat4>(wraw.zw)));
    \\        } else if (MODE == 2) {
    \\            const uint4 wraw = *reinterpret_cast<const device uint4*>(w + i);
    \\            vlo *= float4(as_type<bfloat4>(wraw.xy));
    \\            vhi *= float4(as_type<bfloat4>(wraw.zw));
    \\        }
    \\        *reinterpret_cast<device uint4*>(yr + i) = uint4(as_type<uint2>(bfloat4(vlo)), as_type<uint2>(bfloat4(vhi)));
    \\    }
    \\} else {
    \\    float acc = 0.0f;
    \\    for (uint i = tid * 4u; i < D; i += 256u * 4u) {
    \\        const float4 v = float4(*reinterpret_cast<const device bfloat4*>(xr + i));
    \\        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    \\    }
    \\    const float s = simd_sum(acc);
    \\    if (lane == 0u) sg_sum[sg] = s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])
    \\                      + (sg_sum[4] + sg_sum[5]) + (sg_sum[6] + sg_sum[7]);
    \\    const float inv_rms = 1.0f / precise::sqrt(total / float(D) + eps_buf[0]);
    \\    for (uint i = tid * 4u; i < D; i += 256u * 4u) {
    \\        float4 v = float4(*reinterpret_cast<const device bfloat4*>(xr + i)) * inv_rms;
    \\        if (MODE == 1) {
    \\            const float4 wv = float4(*reinterpret_cast<const device bfloat4*>(w + i));
    \\            v *= (float4(1.0f) + wv);
    \\        } else if (MODE == 2) {
    \\            const float4 wv = float4(*reinterpret_cast<const device bfloat4*>(w + i));
    \\            v *= wv;
    \\        }
    \\        *reinterpret_cast<device bfloat4*>(yr + i) = bfloat4(v);
    \\    }
    \\}
    ,
};

// ── 2. Fused Post-Norm (centered 1+w, eps=1e-8) + BF16 Residual Add (32 B TG SRAM, 16 B uint4) ──

pub const post_norm_add_spec: KernelSpec = .{
    .name = "sushi_glimmer_post_norm_add",
    .inputs = &.{ inp("res", .bfloat16), inp("sub", .bfloat16), inp("w", .bfloat16), inp("eps_buf", .float32) },
    .outputs = &.{outp("out", .bfloat16)},
    .source =
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\const uint D = uint(sub_shape[1]);
    \\const device bfloat16_t* rr = res + size_t(row) * size_t(D);
    \\const device bfloat16_t* sr = sub + size_t(row) * size_t(D);
    \\device bfloat16_t* yr = out + size_t(row) * size_t(D);
    \\threadgroup float sg_sum[8];
    \\if ((D & 7u) == 0u) {
    \\    float acc = 0.0f;
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 sraw = *reinterpret_cast<const device uint4*>(sr + i);
    \\        const float4 vlo = float4(as_type<bfloat4>(sraw.xy));
    \\        const float4 vhi = float4(as_type<bfloat4>(sraw.zw));
    \\        acc += vlo.x * vlo.x + vlo.y * vlo.y + vlo.z * vlo.z + vlo.w * vlo.w
    \\             + vhi.x * vhi.x + vhi.y * vhi.y + vhi.z * vhi.z + vhi.w * vhi.w;
    \\    }
    \\    const float s = simd_sum(acc);
    \\    if (lane == 0u) sg_sum[sg] = s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])
    \\                      + (sg_sum[4] + sg_sum[5]) + (sg_sum[6] + sg_sum[7]);
    \\    const float inv_rms = 1.0f / precise::sqrt(total / float(D) + eps_buf[0]);
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 sraw = *reinterpret_cast<const device uint4*>(sr + i);
    \\        const uint4 wraw = *reinterpret_cast<const device uint4*>(w + i);
    \\        const uint4 rraw = *reinterpret_cast<const device uint4*>(rr + i);
    \\        const bfloat4 nlo = bfloat4(float4(as_type<bfloat4>(sraw.xy)) * inv_rms * (float4(1.0f) + float4(as_type<bfloat4>(wraw.xy))));
    \\        const bfloat4 nhi = bfloat4(float4(as_type<bfloat4>(sraw.zw)) * inv_rms * (float4(1.0f) + float4(as_type<bfloat4>(wraw.zw))));
    \\        const bfloat4 olo = bfloat4(float4(as_type<bfloat4>(rraw.xy)) + float4(nlo));
    \\        const bfloat4 ohi = bfloat4(float4(as_type<bfloat4>(rraw.zw)) + float4(nhi));
    \\        *reinterpret_cast<device uint4*>(yr + i) = uint4(as_type<uint2>(olo), as_type<uint2>(ohi));
    \\    }
    \\} else {
    \\    float acc = 0.0f;
    \\    for (uint i = tid * 4u; i < D; i += 256u * 4u) {
    \\        const float4 v = float4(*reinterpret_cast<const device bfloat4*>(sr + i));
    \\        acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    \\    }
    \\    const float s = simd_sum(acc);
    \\    if (lane == 0u) sg_sum[sg] = s;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])
    \\                      + (sg_sum[4] + sg_sum[5]) + (sg_sum[6] + sg_sum[7]);
    \\    const float inv_rms = 1.0f / precise::sqrt(total / float(D) + eps_buf[0]);
    \\    for (uint i = tid * 4u; i < D; i += 256u * 4u) {
    \\        const float4 sv = float4(*reinterpret_cast<const device bfloat4*>(sr + i));
    \\        const float4 wv = float4(*reinterpret_cast<const device bfloat4*>(w + i));
    \\        const bfloat4 normed = bfloat4(sv * inv_rms * (float4(1.0f) + wv));
    \\        const float4 rv = float4(*reinterpret_cast<const device bfloat4*>(rr + i));
    \\        *reinterpret_cast<device bfloat4*>(yr + i) = bfloat4(rv + float4(normed));
    \\    }
    \\}
    ,
};

// ── 2b. Fused Post-Norm Add + Next Centered RMSNorm (64 B TG SRAM, 2 barriers, 16 B uint4) ──
// params[2]: { eps1 (post_norm_eps), eps2 (rms_norm_eps) }
// Outputs both (res_out, norm_out) in one dispatch, matching post_norm_add -> rmsnorm(MODE=1).

pub const post_norm_add_rmsnorm_spec: KernelSpec = .{
    .name = "sushi_glimmer_post_norm_add_rmsnorm",
    .inputs = &.{ inp("res", .bfloat16), inp("sub", .bfloat16), inp("w1", .bfloat16), inp("w2", .bfloat16), inp("params", .float32) },
    .outputs = &.{ outp("res_out", .bfloat16), outp("norm_out", .bfloat16) },
    .source =
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\const uint D = uint(sub_shape[1]);
    \\const size_t roff = size_t(row) * size_t(D);
    \\const device bfloat16_t* rr = res + roff;
    \\const device bfloat16_t* sr = sub + roff;
    \\device bfloat16_t* yr = res_out + roff;
    \\device bfloat16_t* nr = norm_out + roff;
    \\threadgroup float sg_sum[8];
    \\threadgroup float sg_sum2[8];
    \\if ((D & 7u) == 0u) {
    \\    float acc1 = 0.0f;
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 sraw = *reinterpret_cast<const device uint4*>(sr + i);
    \\        const float4 vlo = float4(as_type<bfloat4>(sraw.xy));
    \\        const float4 vhi = float4(as_type<bfloat4>(sraw.zw));
    \\        acc1 += vlo.x * vlo.x + vlo.y * vlo.y + vlo.z * vlo.z + vlo.w * vlo.w
    \\              + vhi.x * vhi.x + vhi.y * vhi.y + vhi.z * vhi.z + vhi.w * vhi.w;
    \\    }
    \\    const float s1 = simd_sum(acc1);
    \\    if (lane == 0u) sg_sum[sg] = s1;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total1 = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])
    \\                       + (sg_sum[4] + sg_sum[5]) + (sg_sum[6] + sg_sum[7]);
    \\    const float inv_rms1 = 1.0f / precise::sqrt(total1 / float(D) + params[0]);
    \\    float acc2 = 0.0f;
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 sraw = *reinterpret_cast<const device uint4*>(sr + i);
    \\        const uint4 w1raw = *reinterpret_cast<const device uint4*>(w1 + i);
    \\        const uint4 rraw = *reinterpret_cast<const device uint4*>(rr + i);
    \\        const bfloat4 nlo = bfloat4(float4(as_type<bfloat4>(sraw.xy)) * inv_rms1 * (float4(1.0f) + float4(as_type<bfloat4>(w1raw.xy))));
    \\        const bfloat4 nhi = bfloat4(float4(as_type<bfloat4>(sraw.zw)) * inv_rms1 * (float4(1.0f) + float4(as_type<bfloat4>(w1raw.zw))));
    \\        const bfloat4 olo = bfloat4(float4(as_type<bfloat4>(rraw.xy)) + float4(nlo));
    \\        const bfloat4 ohi = bfloat4(float4(as_type<bfloat4>(rraw.zw)) + float4(nhi));
    \\        *reinterpret_cast<device uint4*>(yr + i) = uint4(as_type<uint2>(olo), as_type<uint2>(ohi));
    \\        const float4 flo = float4(olo);
    \\        const float4 fhi = float4(ohi);
    \\        acc2 += flo.x * flo.x + flo.y * flo.y + flo.z * flo.z + flo.w * flo.w
    \\              + fhi.x * fhi.x + fhi.y * fhi.y + fhi.z * fhi.z + fhi.w * fhi.w;
    \\    }
    \\    const float s2 = simd_sum(acc2);
    \\    if (lane == 0u) sg_sum2[sg] = s2;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total2 = (sg_sum2[0] + sg_sum2[1]) + (sg_sum2[2] + sg_sum2[3])
    \\                       + (sg_sum2[4] + sg_sum2[5]) + (sg_sum2[6] + sg_sum2[7]);
    \\    const float inv_rms2 = 1.0f / precise::sqrt(total2 / float(D) + params[1]);
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 yraw = *reinterpret_cast<const device uint4*>(yr + i);
    \\        const uint4 w2raw = *reinterpret_cast<const device uint4*>(w2 + i);
    \\        const bfloat4 mlo = bfloat4(float4(as_type<bfloat4>(yraw.xy)) * inv_rms2 * (float4(1.0f) + float4(as_type<bfloat4>(w2raw.xy))));
    \\        const bfloat4 mhi = bfloat4(float4(as_type<bfloat4>(yraw.zw)) * inv_rms2 * (float4(1.0f) + float4(as_type<bfloat4>(w2raw.zw))));
    \\        *reinterpret_cast<device uint4*>(nr + i) = uint4(as_type<uint2>(mlo), as_type<uint2>(mhi));
    \\    }
    \\} else {
    \\    float acc1 = 0.0f;
    \\    for (uint i = tid * 4u; i < D; i += 256u * 4u) {
    \\        const float4 v = float4(*reinterpret_cast<const device bfloat4*>(sr + i));
    \\        acc1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    \\    }
    \\    const float s1 = simd_sum(acc1);
    \\    if (lane == 0u) sg_sum[sg] = s1;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total1 = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])
    \\                       + (sg_sum[4] + sg_sum[5]) + (sg_sum[6] + sg_sum[7]);
    \\    const float inv_rms1 = 1.0f / precise::sqrt(total1 / float(D) + params[0]);
    \\    float acc2 = 0.0f;
    \\    for (uint i = tid * 4u; i < D; i += 256u * 4u) {
    \\        const float4 sv = float4(*reinterpret_cast<const device bfloat4*>(sr + i));
    \\        const float4 w1v = float4(*reinterpret_cast<const device bfloat4*>(w1 + i));
    \\        const bfloat4 nv = bfloat4(sv * inv_rms1 * (float4(1.0f) + w1v));
    \\        const float4 rv = float4(*reinterpret_cast<const device bfloat4*>(rr + i));
    \\        const bfloat4 ov = bfloat4(rv + float4(nv));
    \\        *reinterpret_cast<device bfloat4*>(yr + i) = ov;
    \\        const float4 fv = float4(ov);
    \\        acc2 += fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w;
    \\    }
    \\    const float s2 = simd_sum(acc2);
    \\    if (lane == 0u) sg_sum2[sg] = s2;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total2 = (sg_sum2[0] + sg_sum2[1]) + (sg_sum2[2] + sg_sum2[3])
    \\                       + (sg_sum2[4] + sg_sum2[5]) + (sg_sum2[6] + sg_sum2[7]);
    \\    const float inv_rms2 = 1.0f / precise::sqrt(total2 / float(D) + params[1]);
    \\    for (uint i = tid * 4u; i < D; i += 256u * 4u) {
    \\        const float4 yv = float4(*reinterpret_cast<const device bfloat4*>(yr + i));
    \\        const float4 w2v = float4(*reinterpret_cast<const device bfloat4*>(w2 + i));
    \\        *reinterpret_cast<device bfloat4*>(nr + i) = bfloat4(yv * inv_rms2 * (float4(1.0f) + w2v));
    \\    }
    \\}
    ,
};

// ── 3. Fused QK-Norm (weightless, eps=1e-5) + Asymmetric Q*3.87 + Optional Half-Split RoPE ──
// 32 threads/TG (1 SG per head), 0 B TG SRAM, zero cross-lane shuffles for RoPE!

pub const qknorm_rope_spec: KernelSpec = .{
    .name = "sushi_glimmer_qknorm_rope",
    .inputs = &.{ inp("q_in", .bfloat16), inp("k_in", .bfloat16), inp("positions", .int32), inp("params", .float32) },
    .outputs = &.{ outp("q_out", .bfloat16), outp("k_out", .bfloat16) },
    .params = &.{.{ .name = "DO_ROPE", .kind = .fc_bool }},
    .source =
    \\const uint head_global = threadgroup_position_in_grid.x;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const uint hq = uint(q_in_shape[1]) >> 7u;
    \\const uint hkv = uint(k_in_shape[1]) >> 7u;
    \\const bool is_q = (head_global < hq);
    \\const uint h = is_q ? head_global : (head_global - hq);
    \\const size_t base = is_q
    \\    ? (size_t(row) * size_t(hq) + size_t(h)) * 128u
    \\    : (size_t(row) * size_t(hkv) + size_t(h)) * 128u;
    \\const device bfloat16_t* src = (is_q ? q_in : k_in) + base;
    \\device bfloat16_t* dst = (is_q ? q_out : k_out) + base;
    \\const uint i0 = lane * 2u;
    \\const float2 lo_f = float2(*reinterpret_cast<const device bfloat2*>(src + i0));
    \\const float2 hi_f = float2(*reinterpret_cast<const device bfloat2*>(src + 64u + i0));
    \\const float sq = lo_f.x * lo_f.x + lo_f.y * lo_f.y + hi_f.x * hi_f.x + hi_f.y * hi_f.y;
    \\const float sum_sq = simd_sum(sq);
    \\const float eps = params[0];
    \\const float q_scale = is_q ? params[1] : 1.0f;
    \\const float scale = (1.0f / precise::sqrt(sum_sq * (1.0f / 128.0f) + eps)) * q_scale;
    \\// Match PyTorch BF16 rounding between QK-norm and RoPE.
    \\float2 x = float2(bfloat2(lo_f * scale));
    \\float2 y = float2(bfloat2(hi_f * scale));
    \\if (DO_ROPE) {
    \\    const float pos = float(positions[row]);
    \\    const float log_theta = params[2];
    \\    const float f0 = precise::exp(-log_theta * (float(2u * i0) * (1.0f / 128.0f)));
    \\    const float f1 = precise::exp(-log_theta * (float(2u * (i0 + 1u)) * (1.0f / 128.0f)));
    \\    const float a0 = pos * f0;
    \\    const float a1 = pos * f1;
    \\    const float c0 = precise::cos(a0), s0 = precise::sin(a0);
    \\    const float c1 = precise::cos(a1), s1 = precise::sin(a1);
    \\    const float2 rx = float2(x.x * c0 - y.x * s0, x.y * c1 - y.y * s1);
    \\    const float2 ry = float2(y.x * c0 + x.x * s0, y.y * c1 + x.y * s1);
    \\    x = rx;
    \\    y = ry;
    \\}
    \\*reinterpret_cast<device bfloat2*>(dst + i0) = bfloat2(x);
    \\*reinterpret_cast<device bfloat2*>(dst + 64u + i0) = bfloat2(y);
    ,
};

// ── 4. Fused Attention Output Gate: attn_out * sigmoid(gate) (0 B TG SRAM, 16 B uint4) ──

pub const gate_mul_spec: KernelSpec = .{
    .name = "sushi_glimmer_gate_mul",
    .inputs = &.{ inp("attn", .bfloat16), inp("gate", .bfloat16) },
    .outputs = &.{outp("out", .bfloat16)},
    .source =
    \\const size_t idx8 = size_t(thread_position_in_grid.x) * 8u;
    \\const size_t n = size_t(attn_shape[0]) * size_t(attn_shape[1]);
    \\if (idx8 + 7u < n) {
    \\    const uint4 araw = *reinterpret_cast<const device uint4*>(attn + idx8);
    \\    const uint4 graw = *reinterpret_cast<const device uint4*>(gate + idx8);
    \\    const float4 alo = float4(as_type<bfloat4>(araw.xy));
    \\    const float4 ahi = float4(as_type<bfloat4>(araw.zw));
    \\    const float4 glo = float4(as_type<bfloat4>(graw.xy));
    \\    const float4 ghi = float4(as_type<bfloat4>(graw.zw));
    \\    const bfloat4 slo = bfloat4(1.0f / (1.0f + precise::exp(-glo)));
    \\    const bfloat4 shi = bfloat4(1.0f / (1.0f + precise::exp(-ghi)));
    \\    const bfloat4 olo = bfloat4(alo * float4(slo));
    \\    const bfloat4 ohi = bfloat4(ahi * float4(shi));
    \\    *reinterpret_cast<device uint4*>(out + idx8) = uint4(as_type<uint2>(olo), as_type<uint2>(ohi));
    \\} else {
    \\    for (size_t i = idx8; i < n; ++i) {
    \\        const bfloat16_t sig = bfloat16_t(1.0f / (1.0f + precise::exp(-float(gate[i]))));
    \\        out[i] = bfloat16_t(float(attn[i]) * float(sig));
    \\    }
    \\}
    ,
};

// ── 5. Fused SwiGLU: silu(gate) * up (0 B TG SRAM, 16 B uint4) ──

pub const swiglu_spec: KernelSpec = .{
    .name = "sushi_glimmer_swiglu",
    .inputs = &.{ inp("gate", .bfloat16), inp("up", .bfloat16) },
    .outputs = &.{outp("out", .bfloat16)},
    .source =
    \\const size_t idx8 = size_t(thread_position_in_grid.x) * 8u;
    \\const size_t n = size_t(gate_shape[0]) * size_t(gate_shape[1]);
    \\if (idx8 + 7u < n) {
    \\    const uint4 graw = *reinterpret_cast<const device uint4*>(gate + idx8);
    \\    const uint4 uraw = *reinterpret_cast<const device uint4*>(up + idx8);
    \\    const float4 glo = float4(as_type<bfloat4>(graw.xy));
    \\    const float4 ghi = float4(as_type<bfloat4>(graw.zw));
    \\    const float4 ulo = float4(as_type<bfloat4>(uraw.xy));
    \\    const float4 uhi = float4(as_type<bfloat4>(uraw.zw));
    \\    const bfloat4 slo = bfloat4(glo / (1.0f + precise::exp(-glo)));
    \\    const bfloat4 shi = bfloat4(ghi / (1.0f + precise::exp(-ghi)));
    \\    const bfloat4 olo = bfloat4(float4(slo) * ulo);
    \\    const bfloat4 ohi = bfloat4(float4(shi) * uhi);
    \\    *reinterpret_cast<device uint4*>(out + idx8) = uint4(as_type<uint2>(olo), as_type<uint2>(ohi));
    \\} else {
    \\    for (size_t i = idx8; i < n; ++i) {
    \\        const float g = float(gate[i]);
    \\        const bfloat16_t silu = bfloat16_t(g / (1.0f + precise::exp(-g)));
    \\        out[i] = bfloat16_t(float(silu) * float(up[i]));
    \\    }
    \\}
    ,
};

// ── 6. FP32 Logit Softcap: softcap * tanh(logits * (output_multiplier / softcap)) (0 B TG SRAM) ──

pub const softcap_spec: KernelSpec = .{
    .name = "sushi_glimmer_softcap",
    .inputs = &.{ inp("logits", .float32), inp("params", .float32) },
    .outputs = &.{outp("out", .float32)},
    .source =
    \\const size_t idx4 = size_t(thread_position_in_grid.x) * 4u;
    \\const size_t n = size_t(logits_shape[0]) * size_t(logits_shape[1]);
    \\const float scale = params[0];
    \\const float cap = params[1];
    \\if (idx4 + 3u < n) {
    \\    const float4 x = *reinterpret_cast<const device float4*>(logits + idx4);
    \\    *reinterpret_cast<device float4*>(out + idx4) = cap * precise::tanh(x * scale);
    \\} else {
    \\    for (size_t i = idx4; i < n; ++i) {
    \\        out[i] = cap * precise::tanh(logits[i] * scale);
    \\    }
    \\}
    ,
};

// ── 7. SWA BF16 Ring Write: [T, H_kv*128] K,V -> [ring_cap, H_kv*512] uint8 (BF16 bytes, 0 B TG SRAM) ──

pub const swa_write_spec: KernelSpec = .{
    .name = "sushi_glimmer_swa_write",
    .inputs = &.{ inp("k", .bfloat16), inp("v", .bfloat16), inp("positions", .int32), inp("meta", .int32) },
    .outputs = &.{outp("cache", .uint8)},
    .source =
    \\const uint g = threadgroup_position_in_grid.x;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const uint hkv = uint(k_shape[1]) >> 7u;
    \\const uint hk = g >> 1u;
    \\const uint is_v = g & 1u;
    \\const uint ring_cap = uint(meta[0]);
    \\const size_t row_bytes = size_t(hkv) * 512u;
    \\const uint slot = uint(positions[row]) % ring_cap;
    \\const device bfloat16_t* src = (is_v ? v : k) + (size_t(row) * size_t(hkv) + size_t(hk)) * 128u;
    \\device bfloat16_t* dst = reinterpret_cast<device bfloat16_t*>(cache + size_t(slot) * row_bytes)
    \\                       + size_t(hk) * 256u + size_t(is_v) * 128u;
    \\*reinterpret_cast<device bfloat4*>(dst + lane * 4u) = *reinterpret_cast<const device bfloat4*>(src + lane * 4u);
    ,
};

// ── 8. Global KV Write (KV_MODE: 0=BF16 512B/h, 1=sym_i8_gs16 288B/h, 2=kv4_gs64 144B/h) ──
// 32 threads/TG, 0 B TG SRAM.

pub const global_write_spec: KernelSpec = .{
    .name = "sushi_glimmer_global_write",
    .inputs = &.{ inp("k", .bfloat16), inp("v", .bfloat16), inp("positions", .int32) },
    .outputs = &.{outp("cache", .uint8)},
    .params = &.{.{ .name = "KV_MODE", .kind = .fc_int, .ints = &.{ 0, 1, 2 } }},
    .source =
    \\const uint g = threadgroup_position_in_grid.x;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const uint hkv = uint(k_shape[1]) >> 7u;
    \\const uint hk = g >> 1u;
    \\const uint is_v = g & 1u;
    \\const size_t pos = size_t(positions[row]);
    \\const device bfloat16_t* src = (is_v ? v : k) + (size_t(row) * size_t(hkv) + size_t(hk)) * 128u;
    \\const bfloat4 qv = *reinterpret_cast<const device bfloat4*>(src + lane * 4u);
    \\const uint head_bytes = (KV_MODE == 0) ? 512u : ((KV_MODE == 1) ? 288u : 144u);
    \\const size_t row_bytes = size_t(hkv) * size_t(head_bytes);
    \\device uchar* hbase = cache + pos * row_bytes + size_t(hk) * size_t(head_bytes);
    \\if (KV_MODE == 0) {
    \\    device bfloat16_t* dst = reinterpret_cast<device bfloat16_t*>(hbase + size_t(is_v) * 256u);
    \\    *reinterpret_cast<device bfloat4*>(dst + lane * 4u) = qv;
    \\} else if (KV_MODE == 1) {
    \\    // sym_i8_gs16: 4 contiguous lanes = 16 elems = 1 FP16 scale group.
    \\    // Layout per head (288 B): K_q[128] | V_q[128] | K_sc[8*2] | V_sc[8*2].
    \\    const float4 a = select(float4(0.0f), clamp(float4(qv), -65468.5f, 65468.5f), isfinite(float4(qv)));
    \\    float peak = max(max(abs(a.x), abs(a.y)), max(abs(a.z), abs(a.w)));
    \\    peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
    \\    peak = max(peak, simd_shuffle_xor(peak, ushort(2)));
    \\    const half sc_h = half(peak * (1.0f / 127.0f));
    \\    const float sc = float(sc_h);
    \\    if ((lane & 3u) == 0u) {
    \\        reinterpret_cast<device half*>(hbase + 256u + size_t(is_v) * 16u)[lane >> 2u] = sc_h;
    \\    }
    \\    char4 out_b = char4(0);
    \\    if (sc > 0.0f) {
    \\        const float inv = 1.0f / sc;
    \\        float4 q = a * inv;
    \\        q = fma(fma(-q, float4(sc), a), float4(inv), q);
    \\        out_b = char4(clamp(int4(rint(q)), int4(-127), int4(127)));
    \\    }
    \\    *reinterpret_cast<device uchar4*>(hbase + size_t(is_v) * 128u + lane * 4u) = as_type<uchar4>(out_b);
    \\} else {
    \\    // kv4 affine gs=64: 16 contiguous lanes = 64 elems = 1 (half scale, half bias) group.
    \\    // Layout per head (144 B): K_q4[64] | V_q4[64] | K_sb[2*4] | V_sb[2*4].
    \\    const float4 a = select(float4(0.0f), clamp(float4(qv), -65504.0f, 65504.0f), isfinite(float4(qv)));
    \\    float vmin = min(min(a.x, a.y), min(a.z, a.w));
    \\    float vmax = max(max(a.x, a.y), max(a.z, a.w));
    \\    for (ushort st = 1u; st <= 8u; st <<= 1u) {
    \\        vmin = min(vmin, simd_shuffle_xor(vmin, st));
    \\        vmax = max(vmax, simd_shuffle_xor(vmax, st));
    \\    }
    \\    const half bias_h = half(vmin);
    \\    const float bf = float(bias_h);
    \\    const half sc_h = half(max(vmax - bf, 0.0f) * (1.0f / 15.0f));
    \\    const float sf = float(sc_h);
    \\    if ((lane & 15u) == 0u) {
    \\        reinterpret_cast<device half2*>(hbase + 128u + size_t(is_v) * 8u)[lane >> 4u] = half2(sc_h, bias_h);
    \\    }
    \\    uint4 q4 = uint4(0u);
    \\    if (sf > 0.0f) {
    \\        const float inv = 1.0f / sf;
    \\        q4 = uint4(clamp(int4(rint((a - float4(bf)) * inv)), int4(0), int4(15)));
    \\    }
    \\    const uchar b0 = uchar(q4.x | (q4.y << 4u));
    \\    const uchar b1 = uchar(q4.z | (q4.w << 4u));
    \\    *reinterpret_cast<device uchar2*>(hbase + size_t(is_v) * 64u + lane * 2u) = uchar2(b0, b1);
    \\}
    ,
};

// ── Shared Attention Unpack Helpers ──

const attn_common_header =
    \\#ifndef SUSHI_GLIMMER_ATTN_COMMON_H
    \\#define SUSHI_GLIMMER_ATTN_COMMON_H
    \\inline half4 glimmer_unpack_sym_i8(uint raw, half sc) {
    \\    return clamp(half4(as_type<char4>(raw)) * sc, half4(-65504.0h), half4(65504.0h));
    \\}
    \\inline half4 glimmer_unpack_kv4_lo(uint raw, half sc, half bias) {
    \\    const uchar b0 = uchar(raw & 0xFFu);
    \\    const uchar b1 = uchar((raw >> 8u) & 0xFFu);
    \\    const half4 q = half4(half(b0 & 0xFu), half(b0 >> 4u), half(b1 & 0xFu), half(b1 >> 4u));
    \\    return clamp(q * sc + bias, half4(-65504.0h), half4(65504.0h));
    \\}
    \\inline half4 glimmer_unpack_kv4_hi(uint raw, half sc, half bias) {
    \\    const uchar b2 = uchar((raw >> 16u) & 0xFFu);
    \\    const uchar b3 = uchar((raw >> 24u) & 0xFFu);
    \\    const half4 q = half4(half(b2 & 0xFu), half(b2 >> 4u), half(b3 & 0xFu), half(b3 >> 4u));
    \\    return clamp(q * sc + bias, half4(-65504.0h), half4(65504.0h));
    \\}
    \\#endif
;

const attn_nax_header =
    \\#include <metal_stdlib>
    \\#include <metal_tensor>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
++ "\n" ++ attn_common_header;

// ── 9. M5 NAX BD=128 GQA<=16 Attention (native BF16, SWA-BF16 ring + Global BF16/sym_i8_gs16/kv4, optional Split-K + fused HAS_GATE) ──
// 128 threads/TG (4 SGs x 32 dims = 128), 5,184 B TG SRAM (<= 8,192 B, 4+ TG/slice on Apple10).
// Native bfloat Q/K/V/P eliminates QSAFE, V_SHIFT, and BF16->FP32->clamp->FP16 conversions (+1.14x–1.72x on BF16).
// meta[6]: { p0, window_size (0 for global), ring_cap (0 for global), num_splits, hkv, out_row_off }
// When HAS_TREE_MASK=true, meta[39] appends: meta[6]=tree_len, meta[7..23]=anc_mask[0..16], meta[23..39]=depth[0..16].

pub const attn_nax_spec: KernelSpec = .{
    .name = "sushi_glimmer_attn_nax",
    .nax = true,
    .header = attn_nax_header,
    .inputs = &.{ inp("q", .bfloat16), inp("cache", .uint8), inp("meta", .int32), inp("gate", .bfloat16) },
    .outputs = &.{ outp("out_buf", .bfloat16), outp("part_out", .float32), outp("part_ml", .float32) },
    .params = &.{
        .{ .name = "KV_MODE", .kind = .fc_int, .ints = &.{ 0, 1, 2 } },
        .{ .name = "IS_SWA", .kind = .fc_bool },
        .{ .name = "SPLIT_K", .kind = .fc_bool },
        .{ .name = "HAS_GATE", .kind = .fc_bool },
        .{ .name = "HAS_TREE_MASK", .kind = .fc_bool },
    },
    .source =
    \\constexpr uint BD = 128u;
    \\constexpr float ATTN_SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f; // log2(e) / sqrt(128)
    \\constexpr float LN2 = 0.6931471805599453f;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\const uint r = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    \\const uint c = (((lane >> 2u) & 2u) | (lane & 1u)) * 4u;
    \\const uint d = sg * 32u;
    \\const uint h = tid >> 3u;
    \\const uint sub = tid & 7u;
    \\
    \\uint seg_len;
    \\uint abs_start;
    \\uint ring_cap;
    \\uint tree_mask = 0u;
    \\uint tree_p0 = 0u;
    \\const device uchar* cache_h;
    \\size_t row_bytes;
    \\uint gqa_init;
    \\const device bfloat16_t* Qp;
    \\{
    \\    const uint hq = uint(q_shape[1]) >> 7u;
    \\    const uint t_row = threadgroup_position_in_grid.y;
    \\    const int p0 = meta[0];
    \\    const int win = meta[1];
    \\    ring_cap = uint(meta[2]);
    \\    const uint num_splits = uint(meta[3]);
    \\    const uint hkv = uint(meta[4]);
    \\    gqa_init = hq / hkv;
    \\    const uint tg_x = threadgroup_position_in_grid.x;
    \\    const uint hk = SPLIT_K ? (tg_x / num_splits) : tg_x;
    \\    const uint sp = SPLIT_K ? (tg_x % num_splits) : 0u;
    \\    const int p_cur = HAS_TREE_MASK ? (p0 + meta[23u + t_row]) : (p0 + int(t_row));
    \\    const int k_start = (IS_SWA && win > 0) ? max(0, p_cur + 1 - win) : 0;
    \\    const int k_end = HAS_TREE_MASK ? (p0 + int(t_row) + 1) : (p_cur + 1);
    \\    const int k_total = k_end - k_start;
    \\    if (HAS_TREE_MASK) {
    \\        tree_mask = uint(meta[7u + t_row]);
    \\        tree_p0 = uint(p0);
    \\    }
    \\    const uint chunk = SPLIT_K ? ((uint(k_total) + num_splits - 1u) / num_splits) : uint(k_total);
    \\    const uint lo_rel = SPLIT_K ? (sp * chunk) : 0u;
    \\    const uint hi_rel = SPLIT_K ? min(uint(k_total), lo_rel + chunk) : uint(k_total);
    \\    seg_len = (hi_rel > lo_rel) ? (hi_rel - lo_rel) : 0u;
    \\    abs_start = uint(k_start) + lo_rel + r;
    \\    row_bytes = IS_SWA ? (size_t(hkv) * 512u) : size_t(cache_shape[1]);
    \\    const uint head_bytes = (IS_SWA || KV_MODE == 0) ? 512u : ((KV_MODE == 1) ? 288u : 144u);
    \\    cache_h = cache + size_t(hk) * size_t(head_bytes);
    \\    Qp = q + (size_t(t_row) * size_t(hq) + size_t(hk * gqa_init)) * BD;
    \\}
    \\
    \\// Total TG SRAM: 4096 + 1024 + 64 = 5184 B (<= 8192 B, 4+ TG/slice on Apple10).
    \\alignas(16) threadgroup float qk_scratch[1024];
    \\alignas(16) threadgroup bfloat16_t pv_h[512];
    \\threadgroup float alpha_tg[16];
    \\
    \\constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    \\auto qa = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\auto kb = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint hi = 0u; hi < 2u; ++hi) {
    \\    const uint qh = r + 8u * hi;
    \\    bfloat4 x0 = bfloat4(0.0bf), x1 = bfloat4(0.0bf);
    \\    if (qh < gqa_init) {
    \\        const uint4 qraw = *reinterpret_cast<const device uint4*>(Qp + size_t(qh) * BD + d + c * 2u);
    \\        x0 = as_type<bfloat4>(qraw.xy);
    \\        x1 = as_type<bfloat4>(qraw.zw);
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        qa[hi * 4u + j] = x0[j];
    \\        qa[8u + hi * 4u + j] = x1[j];
    \\    }
    \\}
    \\
    \\constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
    \\    16, 32, 32, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    \\mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
    \\auto pa = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\auto vb = pv_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\auto acc = pv_op.template get_destination_cooperative_tensor<
    \\    metal::remove_addrspace_t<decltype(pa)>,
    \\    metal::remove_addrspace_t<decltype(vb)>, float>();
    \\#pragma clang loop unroll(full)
    \\for (uint i = 0u; i < 16u; ++i) acc[i] = 0.0f;
    \\
    \\const uint k_grp_i8 = sg * 2u + (c >> 3u);
    \\const uint k_grp_i4 = sg >> 1u;
    \\
    \\float peak = -INFINITY, z = 0.0f;
    \\
    \\for (uint b = 0u; b < seg_len; b += 32u) {
    \\    const bool all_in = (b + 31u < seg_len);
    \\    auto st = qk_op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(qa)>,
    \\        metal::remove_addrspace_t<decltype(kb)>, float>();
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 16u; ++i) st[i] = 0.0f;
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\        bfloat4 x0 = bfloat4(0.0bf), x1 = bfloat4(0.0bf);
    \\        if (all_in || (b + r + 8u * i < seg_len)) {
    \\            const uint abs_i = abs_start + b + 8u * i;
    \\            const uint si = IS_SWA ? (abs_i % ring_cap) : abs_i;
    \\            const device uchar* hp = cache_h + size_t(si) * row_bytes;
    \\            if (IS_SWA || KV_MODE == 0) {
    \\                const uint4 kraw = *reinterpret_cast<const device uint4*>(hp + (d + c * 2u) * 2u);
    \\                x0 = as_type<bfloat4>(kraw.xy);
    \\                x1 = as_type<bfloat4>(kraw.zw);
    \\            } else if (KV_MODE == 1) {
    \\                const half ksc = reinterpret_cast<const device half*>(hp + 256u)[k_grp_i8];
    \\                const uint2 raw = *reinterpret_cast<const device uint2*>(hp + d + c * 2u);
    \\                x0 = bfloat4(glimmer_unpack_sym_i8(raw.x, ksc));
    \\                x1 = bfloat4(glimmer_unpack_sym_i8(raw.y, ksc));
    \\            } else {
    \\                const half2 ksb = reinterpret_cast<const device half2*>(hp + 128u)[k_grp_i4];
    \\                const uint raw = *reinterpret_cast<const device uint*>(hp + ((d + c * 2u) >> 1u));
    \\                x0 = bfloat4(glimmer_unpack_kv4_lo(raw, ksb.x, ksb.y));
    \\                x1 = bfloat4(glimmer_unpack_kv4_hi(raw, ksb.x, ksb.y));
    \\            }
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 4u; ++j) {
    \\            kb[i * 4u + j] = x0[j];
    \\            kb[16u + i * 4u + j] = x1[j];
    \\        }
    \\    }
    \\    qk_op.run(qa, kb, st);
    \\
    \\    // Reduce 4 SGs' partial QK^T across 2 halves of 16 keys using 4096 B qk_scratch.
    \\    float score[4];
    \\    #pragma clang loop unroll(full)
    \\    for (uint aa = 0u; aa < 2u; ++aa) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint i = 0u; i < 2u; ++i) {
    \\            const uint u = aa * 8u + i * 4u;
    \\            *reinterpret_cast<threadgroup float4*>(qk_scratch + sg * 256u + (r + i * 8u) * 16u + c) =
    \\                float4(st[u], st[u + 1u], st[u + 2u], st[u + 3u]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma clang loop unroll(full)
    \\        for (uint k2 = 0u; k2 < 2u; ++k2) {
    \\            const uint idx = h * 16u + sub + k2 * 8u;
    \\            const float dot = (qk_scratch[idx] + qk_scratch[256u + idx])
    \\                            + (qk_scratch[512u + idx] + qk_scratch[768u + idx]);
    \\            const uint rel_k = b + aa * 16u + sub + k2 * 8u;
    \\            bool valid = all_in || (rel_k < seg_len);
    \\            if (HAS_TREE_MASK && valid) {
    \\                const uint abs_k = (abs_start - r) + rel_k;
    \\                if (abs_k >= tree_p0) {
    \\                    valid = ((tree_mask >> (abs_k - tree_p0)) & 1u) != 0u;
    \\                }
    \\            }
    \\            score[aa * 2u + k2] = valid ? (dot * ATTN_SCALE_LOG2E) : -INFINITY;
    \\        }
    \\        if (aa == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    float next = max(peak, max(max(score[0], score[1]), max(score[2], score[3])));
    \\    for (ushort step = 4u; step > 0u; step >>= 1u) next = max(next, metal::simd_shuffle_xor(next, step));
    \\    const float alpha = (z > 0.0f && metal::isfinite(next)) ? fast::exp2(peak - next) : 0.0f;
    \\    float sum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        const float pv = (score[j] > -INFINITY && metal::isfinite(next)) ? fast::exp2(score[j] - next) : 0.0f;
    \\        pv_h[h * 32u + j * 8u + sub] = bfloat(pv);
    \\        sum += pv;
    \\    }
    \\    for (ushort step = 4u; step > 0u; step >>= 1u) sum += metal::simd_shuffle_xor(sum, step);
    \\    z = z * alpha + sum;
    \\    if (metal::isfinite(next)) peak = next;
    \\    if (sub == 0u) alpha_tg[h] = alpha;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    const float a0 = alpha_tg[r];
    \\    const float a1 = alpha_tg[r + 8u];
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 16u; ++i) acc[i] *= ((i >> 2u) & 1u) ? a1 : a0;
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint i = 0u; i < 4u; ++i) {
    \\        const bfloat4 ph = *reinterpret_cast<const threadgroup bfloat4*>(pv_h + (r + 8u * (i & 1u)) * 32u + (i >> 1u) * 16u + c);
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 4u; ++j) pa[i * 4u + j] = ph[j];
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint rk = 0u; rk < 4u; ++rk) {
    \\        bfloat4 v0 = bfloat4(0.0bf), v1 = bfloat4(0.0bf);
    \\        if (all_in || (b + r + 8u * rk < seg_len)) {
    \\            const uint abs_i = abs_start + b + 8u * rk;
    \\            const bool v_ok = !HAS_TREE_MASK || abs_i < tree_p0 || (((tree_mask >> (abs_i - tree_p0)) & 1u) != 0u);
    \\            if (v_ok) {
    \\                const uint si = IS_SWA ? (abs_i % ring_cap) : abs_i;
    \\                const device uchar* hp = cache_h + size_t(si) * row_bytes;
    \\                if (IS_SWA || KV_MODE == 0) {
    \\                    const device bfloat16_t* vp = reinterpret_cast<const device bfloat16_t*>(hp + 256u) + d + c;
    \\                    v0 = *reinterpret_cast<const device bfloat4*>(vp);
    \\                    v1 = *reinterpret_cast<const device bfloat4*>(vp + 16u);
    \\                } else if (KV_MODE == 1) {
    \\                    const half2 vsc = *reinterpret_cast<const device half2*>(hp + 272u + sg * 4u);
    \\                    const uint raw0 = *reinterpret_cast<const device uint*>(hp + 128u + d + c);
    \\                    const uint raw1 = *reinterpret_cast<const device uint*>(hp + 128u + d + c + 16u);
    \\                    v0 = bfloat4(glimmer_unpack_sym_i8(raw0, vsc.x));
    \\                    v1 = bfloat4(glimmer_unpack_sym_i8(raw1, vsc.y));
    \\                } else {
    \\                    const half2 vsb = reinterpret_cast<const device half2*>(hp + 136u)[k_grp_i4];
    \\                    const uint off0 = (d + c) >> 1u;
    \\                    const uint off1 = (d + c + 16u) >> 1u;
    \\                    const ushort p0_u16 = *reinterpret_cast<const device ushort*>(hp + 64u + off0);
    \\                    const ushort p1_u16 = *reinterpret_cast<const device ushort*>(hp + 64u + off1);
    \\                    v0 = bfloat4(glimmer_unpack_kv4_lo(uint(p0_u16), vsb.x, vsb.y));
    \\                    v1 = bfloat4(glimmer_unpack_kv4_lo(uint(p1_u16), vsb.x, vsb.y));
    \\                }
    \\            }
    \\        }
    \\        const uint base_v = (rk >> 1u) * 16u + (rk & 1u) * 4u;
    \\        #pragma clang loop unroll(full)
    \\        for (uint j = 0u; j < 4u; ++j) {
    \\            vb[base_v + j] = v0[j];
    \\            vb[base_v + 8u + j] = v1[j];
    \\        }
    \\    }
    \\    pv_op.run(pa, vb, acc);
    \\}
    \\
    \\if (sub == 0u) {
    \\    qk_scratch[h] = z;
    \\    qk_scratch[16u + h] = peak * LN2;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\// Recompute grid coordinates in epilogue so LLVM does not keep them live across the loop.
    \\const uint hq_e = uint(q_shape[1]) >> 7u;
    \\const uint t_row_e = threadgroup_position_in_grid.y;
    \\const uint num_splits_e = uint(meta[3]);
    \\const uint hkv_e = uint(meta[4]);
    \\const uint out_row_off_e = uint(meta[5]);
    \\const uint gqa_e = hq_e / hkv_e;
    \\const uint tg_x_e = threadgroup_position_in_grid.x;
    \\const uint hk_e = SPLIT_K ? (tg_x_e / num_splits_e) : tg_x_e;
    \\const uint sp_e = SPLIT_K ? (tg_x_e % num_splits_e) : 0u;
    \\
    \\if (!SPLIT_K) {
    \\    const size_t out_base_e = (size_t(out_row_off_e + t_row_e) * size_t(hq_e) + size_t(hk_e * gqa_e)) * BD;
    \\    const size_t gate_base_e = (size_t(t_row_e) * size_t(hq_e) + size_t(hk_e * gqa_e)) * BD;
    \\    #pragma clang loop unroll(full)
    \\    for (uint g = 0u; g < 4u; ++g) {
    \\        const uint head = r + 8u * (g & 1u);
    \\        if (head < gqa_e) {
    \\            const float denom = qk_scratch[head];
    \\            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    \\            const uint u = g * 4u;
    \\            const uint off = d + c + 16u * (g >> 1u);
    \\            float4 ov = float4(acc[u], acc[u + 1u], acc[u + 2u], acc[u + 3u]) * inv;
    \\            if (HAS_GATE) {
    \\                const float4 gv = float4(*reinterpret_cast<const device bfloat4*>(gate + gate_base_e + size_t(head) * BD + off));
    \\                ov *= (1.0f / (1.0f + precise::exp(-gv)));
    \\            }
    \\            *reinterpret_cast<device bfloat4*>(out_buf + out_base_e + size_t(head) * BD + off) = bfloat4(ov);
    \\        }
    \\    }
    \\} else {
    \\    if (tid < gqa_e) {
    \\        const size_t ml_row = (size_t(t_row_e) * size_t(hq_e) + size_t(hk_e * gqa_e + tid)) * size_t(num_splits_e) + size_t(sp_e);
    \\        part_ml[ml_row * 2u] = qk_scratch[16u + tid];
    \\        part_ml[ml_row * 2u + 1u] = qk_scratch[tid];
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint g = 0u; g < 4u; ++g) {
    \\        const uint head = r + 8u * (g & 1u);
    \\        if (head < gqa_e) {
    \\            const size_t p_row = (size_t(t_row_e) * size_t(hq_e) + size_t(hk_e * gqa_e + head)) * size_t(num_splits_e) + size_t(sp_e);
    \\            const uint u = g * 4u;
    \\            *reinterpret_cast<device float4*>(part_out + p_row * BD + d + c + 16u * (g >> 1u)) =
    \\                float4(acc[u], acc[u + 1u], acc[u + 2u], acc[u + 3u]);
    \\        }
    \\    }
    \\}
    ,
};

// ── 10. M1–M4 SIMD Fallback BD=128 GQA<=16 FlashAttention (Metal 3.2, 5,184 B TG SRAM <= 8,192 B!) ──
// 128 threads/TG (4 SGs x 32 dims = 128), packs up to 16 GQA heads sharing 1 KV head per TG
// (16x KV DRAM reduction on Glimmer GQA=16!). Uses simdgroup_half8x8 -> simdgroup_float8x8
// with BK=32 (2x16-key QK reduction halves), fast::exp2 base-2 online softmax, and zero NAX.
// Supports arbitrary gqa (via gqa_tiles = (gqa + 15) / 16 in grid.x), BF16/I8/I4, SWA/Global,
// Split-K, HAS_GATE, and HAS_TREE_MASK.

const attn_simd_header =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
++ "\n" ++ attn_common_header;

pub const attn_simd_spec: KernelSpec = .{
    .name = "sushi_glimmer_attn_simd",
    .nax = false,
    .header = attn_simd_header,
    .inputs = &.{ inp("q", .bfloat16), inp("cache", .uint8), inp("meta", .int32), inp("gate", .bfloat16) },
    .outputs = &.{ outp("out_buf", .bfloat16), outp("part_out", .float32), outp("part_ml", .float32) },
    .params = &.{
        .{ .name = "KV_MODE", .kind = .fc_int, .ints = &.{ 0, 1, 2 } },
        .{ .name = "IS_SWA", .kind = .fc_bool },
        .{ .name = "SPLIT_K", .kind = .fc_bool },
        .{ .name = "HAS_GATE", .kind = .fc_bool },
        .{ .name = "HAS_TREE_MASK", .kind = .fc_bool },
    },
    .source =
    \\constexpr uint BD = 128u;
    \\constexpr uint SP_STRIDE = 16u;
    \\constexpr float ATTN_SCALE_LOG2E = 0.08838834764831845f * 1.4426950408889634f; // log2(e) / sqrt(128)
    \\constexpr float LN2 = 0.6931471805599453f;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\// Apple simdgroup_matrix<T, 8, 8> lane -> (row, col_pair) mapping.
    \\const uint fm = ((lane >> 2u) & 4u) | ((lane >> 1u) & 3u);
    \\const uint fn = (((lane >> 2u) & 2u) | (lane & 1u)) * 2u;
    \\const uint d0 = sg * 32u;
    \\const uint h = tid >> 3u;
    \\const uint sub = tid & 7u;
    \\
    \\uint seg_len;
    \\uint abs_start;
    \\uint ring_cap;
    \\uint tree_mask = 0u;
    \\uint tree_p0 = 0u;
    \\const device uchar* cache_h;
    \\size_t row_bytes;
    \\uint gqa_rem;
    \\const device bfloat16_t* Qp;
    \\{
    \\    const uint hq = uint(q_shape[1]) >> 7u;
    \\    const uint t_row = threadgroup_position_in_grid.y;
    \\    const int p0 = meta[0];
    \\    const int win = meta[1];
    \\    ring_cap = uint(meta[2]);
    \\    const uint num_splits = uint(meta[3]);
    \\    const uint hkv = uint(meta[4]);
    \\    const uint gqa = hq / hkv;
    \\    const uint gqa_tiles = (gqa + 15u) >> 4u;
    \\    const uint tg_x = threadgroup_position_in_grid.x;
    \\    const uint hk_tile = SPLIT_K ? (tg_x / num_splits) : tg_x;
    \\    const uint sp = SPLIT_K ? (tg_x % num_splits) : 0u;
    \\    const uint hk = hk_tile / gqa_tiles;
    \\    const uint qt_idx = hk_tile % gqa_tiles;
    \\    const uint head_base = hk * gqa + qt_idx * 16u;
    \\    gqa_rem = min(16u, gqa - qt_idx * 16u);
    \\    const int p_cur = HAS_TREE_MASK ? (p0 + meta[23u + t_row]) : (p0 + int(t_row));
    \\    const int k_start = (IS_SWA && win > 0) ? max(0, p_cur + 1 - win) : 0;
    \\    const int k_end = HAS_TREE_MASK ? (p0 + int(t_row) + 1) : (p_cur + 1);
    \\    const int k_total = k_end - k_start;
    \\    if (HAS_TREE_MASK) {
    \\        tree_mask = uint(meta[7u + t_row]);
    \\        tree_p0 = uint(p0);
    \\    }
    \\    const uint chunk = SPLIT_K ? ((uint(k_total) + num_splits - 1u) / num_splits) : uint(k_total);
    \\    const uint lo_rel = SPLIT_K ? (sp * chunk) : 0u;
    \\    const uint hi_rel = SPLIT_K ? min(uint(k_total), lo_rel + chunk) : uint(k_total);
    \\    seg_len = (hi_rel > lo_rel) ? (hi_rel - lo_rel) : 0u;
    \\    abs_start = uint(k_start) + lo_rel + fm;
    \\    row_bytes = IS_SWA ? (size_t(hkv) * 512u) : size_t(cache_shape[1]);
    \\    const uint head_bytes = (IS_SWA || KV_MODE == 0) ? 512u : ((KV_MODE == 1) ? 288u : 144u);
    \\    cache_h = cache + size_t(hk) * size_t(head_bytes);
    \\    Qp = q + (size_t(t_row) * size_t(hq) + size_t(head_base)) * BD;
    \\}
    \\
    \\// Total TG SRAM: 4,096 + 1,024 + 64 = 5,184 B (<= 8,192 B, 4+ TG/core on M1-M4).
    \\alignas(16) threadgroup float qk_scratch[4u * 16u * SP_STRIDE];
    \\alignas(16) threadgroup half pv_h[16u * 32u];
    \\threadgroup float alpha_tg[16u];
    \\
    \\// Stage Q[16][32] half per SG into qk_scratch (4,096 B <= 5,120 B), then load transposed Q^T.
    \\threadgroup half* Qs = reinterpret_cast<threadgroup half*>(qk_scratch);
    \\{
    \\    const uint qr = lane >> 2u;
    \\    const uint qc = (lane & 3u) * 8u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint ri = 0u; ri < 2u; ++ri) {
    \\        const uint qh = qr + ri * 8u;
    \\        half4 h0 = half4(0.0h), h1 = half4(0.0h);
    \\        if (qh < gqa_rem) {
    \\            const uint4 qraw = *reinterpret_cast<const device uint4*>(Qp + size_t(qh) * BD + d0 + qc);
    \\            h0 = half4(clamp(float4(as_type<bfloat4>(qraw.xy)), float4(-65504.0f), float4(65504.0f)));
    \\            h1 = half4(clamp(float4(as_type<bfloat4>(qraw.zw)), float4(-65504.0f), float4(65504.0f)));
    \\        }
    \\        *reinterpret_cast<threadgroup half4*>(Qs + sg * 512u + qh * 32u + qc) = h0;
    \\        *reinterpret_cast<threadgroup half4*>(Qs + sg * 512u + qh * 32u + qc + 4u) = h1;
    \\    }
    \\}
    \\metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
    \\
    \\metal::simdgroup_matrix<half, 8, 8> qt[2][4];
    \\metal::simdgroup_matrix<float, 8, 8> o[2][4];
    \\#pragma clang loop unroll(full)
    \\for (uint r_t = 0u; r_t < 2u; ++r_t) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint d_t = 0u; d_t < 4u; ++d_t) {
    \\        metal::simdgroup_load(qt[r_t][d_t], Qs + sg * 512u + r_t * 8u * 32u + d_t * 8u, 32u, metal::ulong2(0u, 0u), true);
    \\        o[r_t][d_t] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\const uint k_grp_i4 = sg >> 1u;
    \\float peak = -INFINITY, z = 0.0f;
    \\
    \\for (uint b = 0u; b < seg_len; b += 32u) {
    \\    const bool all_in = (b + 31u < seg_len);
    \\    float score[4];
    \\
    \\    // 2 halves of 16 keys using 5,120 B qk_scratch.
    \\    #pragma clang loop unroll(full)
    \\    for (uint aa = 0u; aa < 2u; ++aa) {
    \\        metal::simdgroup_matrix<float, 8, 8> s[2][2];
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 2u; ++c) {
    \\            s[c][0] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            s[c][1] = metal::make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\            const uint rel_k_c = b + aa * 16u + c * 8u + fm;
    \\            const uint abs_i = abs_start + b + aa * 16u + c * 8u;
    \\            const bool k_ok = (all_in || (rel_k_c < seg_len))
    \\                && (!HAS_TREE_MASK || abs_i < tree_p0 || (((tree_mask >> (abs_i - tree_p0)) & 1u) != 0u));
    \\            const device uchar* hp = nullptr;
    \\            half2 ksc_pair = half2(0.0h);
    \\            half2 ksb = half2(0.0h);
    \\            if (k_ok) {
    \\                const uint si = IS_SWA ? (abs_i % ring_cap) : abs_i;
    \\                hp = cache_h + size_t(si) * row_bytes;
    \\                if (!IS_SWA && KV_MODE == 1) {
    \\                    ksc_pair = *reinterpret_cast<const device half2*>(hp + 256u + sg * 4u);
    \\                } else if (!IS_SWA && KV_MODE == 2) {
    \\                    ksb = reinterpret_cast<const device half2*>(hp + 128u)[k_grp_i4];
    \\                }
    \\            }
    \\            #pragma clang loop unroll(full)
    \\            for (uint d_t = 0u; d_t < 4u; ++d_t) {
    \\                half2 kh = half2(0.0h);
    \\                if (k_ok) {
    \\                    const uint d_col = d0 + d_t * 8u + fn;
    \\                    if (IS_SWA || KV_MODE == 0) {
    \\                        const bfloat2 kbf = *reinterpret_cast<const device bfloat2*>(
    \\                            reinterpret_cast<const device bfloat16_t*>(hp) + d_col);
    \\                        kh = half2(clamp(float2(kbf), float2(-65504.0f), float2(65504.0f)));
    \\                    } else if (KV_MODE == 1) {
    \\                        const half ksc = (d_t < 2u) ? ksc_pair.x : ksc_pair.y;
    \\                        const char2 kc = *reinterpret_cast<const device char2*>(hp + d_col);
    \\                        // global_write / qknorm_rope_kv_write clamp sym_i8 inputs to +-65468.5 (< half max).
    \\                        kh = half2(kc) * ksc;
    \\                    } else {
    \\                        const uchar pb = hp[d_col >> 1u];
    \\                        kh = clamp(half2(half(pb & 0xFu), half(pb >> 4u)) * ksb.x + ksb.y, half2(-65504.0h), half2(65504.0h));
    \\                    }
    \\                }
    \\                metal::simdgroup_matrix<half, 8, 8> km;
    \\                km.thread_elements()[0] = kh[0];
    \\                km.thread_elements()[1] = kh[1];
    \\                metal::simdgroup_multiply_accumulate(s[c][0], km, qt[0][d_t], s[c][0]);
    \\                metal::simdgroup_multiply_accumulate(s[c][1], km, qt[1][d_t], s[c][1]);
    \\            }
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 2u; ++c) {
    \\            #pragma clang loop unroll(full)
    \\            for (uint r_t = 0u; r_t < 2u; ++r_t) {
    \\                const auto e = s[c][r_t].thread_elements();
    \\                *reinterpret_cast<threadgroup float2*>(
    \\                    qk_scratch + sg * 256u + (c * 8u + fm) * SP_STRIDE + r_t * 8u + fn
    \\                ) = float2(e[0], e[1]);
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma clang loop unroll(full)
    \\        for (uint k2 = 0u; k2 < 2u; ++k2) {
    \\            const uint j = sub + k2 * 8u;
    \\            const uint idx = j * SP_STRIDE + h;
    \\            const float dot = (qk_scratch[idx] + qk_scratch[256u + idx])
    \\                            + (qk_scratch[512u + idx] + qk_scratch[768u + idx]);
    \\            const uint rel_k = b + aa * 16u + j;
    \\            bool valid = all_in || (rel_k < seg_len);
    \\            if (HAS_TREE_MASK && valid) {
    \\                const uint abs_k = (abs_start - fm) + rel_k;
    \\                if (abs_k >= tree_p0) {
    \\                    valid = ((tree_mask >> (abs_k - tree_p0)) & 1u) != 0u;
    \\                }
    \\            }
    \\            score[aa * 2u + k2] = valid ? (dot * ATTN_SCALE_LOG2E) : -INFINITY;
    \\        }
    \\        if (aa == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    float next = max(peak, max(max(score[0], score[1]), max(score[2], score[3])));
    \\    for (ushort step = 4u; step > 0u; step >>= 1u) next = max(next, metal::simd_shuffle_xor(next, step));
    \\    const bool fin = metal::isfinite(next);
    \\    const float alpha = (z > 0.0f && fin) ? fast::exp2(peak - next) : 0.0f;
    \\    float sum = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (uint j = 0u; j < 4u; ++j) {
    \\        const float pv = (score[j] > -INFINITY && fin) ? fast::exp2(score[j] - next) : 0.0f;
    \\        pv_h[h * 32u + j * 8u + sub] = half(pv);
    \\        sum += pv;
    \\    }
    \\    for (ushort step = 4u; step > 0u; step >>= 1u) sum += metal::simd_shuffle_xor(sum, step);
    \\    z = z * alpha + sum;
    \\    if (fin) peak = next;
    \\    if (sub == 0u) alpha_tg[h] = alpha;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    const float a0 = alpha_tg[fm];
    \\    const float a1 = alpha_tg[8u + fm];
    \\    if (metal::simd_any(a0 != 1.0f || a1 != 1.0f)) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint d_t = 0u; d_t < 4u; ++d_t) {
    \\            o[0][d_t].thread_elements()[0] *= a0;
    \\            o[0][d_t].thread_elements()[1] *= a0;
    \\            o[1][d_t].thread_elements()[0] *= a1;
    \\            o[1][d_t].thread_elements()[1] *= a1;
    \\        }
    \\    }
    \\
    \\    #pragma clang loop unroll(full)
    \\    for (uint c = 0u; c < 4u; ++c) {
    \\        metal::simdgroup_matrix<half, 8, 8> pa0, pa1;
    \\        metal::simdgroup_load(pa0, pv_h + c * 8u, 32u);
    \\        metal::simdgroup_load(pa1, pv_h + 8u * 32u + c * 8u, 32u);
    \\        const uint rel_k_c = b + c * 8u + fm;
    \\        const uint abs_i = abs_start + b + c * 8u;
    \\        const bool v_ok = (all_in || (rel_k_c < seg_len))
    \\            && (!HAS_TREE_MASK || abs_i < tree_p0 || (((tree_mask >> (abs_i - tree_p0)) & 1u) != 0u));
    \\        const device uchar* hp = nullptr;
    \\        half2 vsc_pair = half2(0.0h);
    \\        half2 vsb = half2(0.0h);
    \\        if (v_ok) {
    \\            const uint si = IS_SWA ? (abs_i % ring_cap) : abs_i;
    \\            hp = cache_h + size_t(si) * row_bytes;
    \\            if (!IS_SWA && KV_MODE == 1) {
    \\                vsc_pair = *reinterpret_cast<const device half2*>(hp + 272u + sg * 4u);
    \\            } else if (!IS_SWA && KV_MODE == 2) {
    \\                vsb = reinterpret_cast<const device half2*>(hp + 136u)[k_grp_i4];
    \\            }
    \\        }
    \\        #pragma clang loop unroll(full)
    \\        for (uint d_t = 0u; d_t < 4u; ++d_t) {
    \\            half2 vh = half2(0.0h);
    \\            if (v_ok) {
    \\                const uint d_col = d0 + d_t * 8u + fn;
    \\                if (IS_SWA || KV_MODE == 0) {
    \\                    const bfloat2 vbf = *reinterpret_cast<const device bfloat2*>(
    \\                        reinterpret_cast<const device bfloat16_t*>(hp + 256u) + d_col);
    \\                    vh = half2(clamp(float2(vbf), float2(-65504.0f), float2(65504.0f)));
    \\                } else if (KV_MODE == 1) {
    \\                    const half vsc = (d_t < 2u) ? vsc_pair.x : vsc_pair.y;
    \\                    const char2 vc = *reinterpret_cast<const device char2*>(hp + 128u + d_col);
    \\                    vh = half2(vc) * vsc;
    \\                } else {
    \\                    const uchar pb = hp[64u + (d_col >> 1u)];
    \\                    vh = clamp(half2(half(pb & 0xFu), half(pb >> 4u)) * vsb.x + vsb.y, half2(-65504.0h), half2(65504.0h));
    \\                }
    \\            }
    \\            metal::simdgroup_matrix<half, 8, 8> vm;
    \\            vm.thread_elements()[0] = vh[0];
    \\            vm.thread_elements()[1] = vh[1];
    \\            metal::simdgroup_multiply_accumulate(o[0][d_t], pa0, vm, o[0][d_t]);
    \\            metal::simdgroup_multiply_accumulate(o[1][d_t], pa1, vm, o[1][d_t]);
    \\        }
    \\    }
    \\}
    \\
    \\if (sub == 0u) {
    \\    qk_scratch[h] = z;
    \\    qk_scratch[16u + h] = peak * LN2;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\// Recompute grid coordinates in epilogue so LLVM does not keep them live across the loop.
    \\const uint hq_e = uint(q_shape[1]) >> 7u;
    \\const uint t_row_e = threadgroup_position_in_grid.y;
    \\const uint num_splits_e = uint(meta[3]);
    \\const uint hkv_e = uint(meta[4]);
    \\const uint out_row_off_e = uint(meta[5]);
    \\const uint gqa_e = hq_e / hkv_e;
    \\const uint gqa_tiles_e = (gqa_e + 15u) >> 4u;
    \\const uint tg_x_e = threadgroup_position_in_grid.x;
    \\const uint hk_tile_e = SPLIT_K ? (tg_x_e / num_splits_e) : tg_x_e;
    \\const uint sp_e = SPLIT_K ? (tg_x_e % num_splits_e) : 0u;
    \\const uint hk_e = hk_tile_e / gqa_tiles_e;
    \\const uint qt_e = hk_tile_e % gqa_tiles_e;
    \\const uint head_base_e = hk_e * gqa_e + qt_e * 16u;
    \\const uint gqa_rem_e = min(16u, gqa_e - qt_e * 16u);
    \\
    \\if (!SPLIT_K) {
    \\    const size_t out_base_e = (size_t(out_row_off_e + t_row_e) * size_t(hq_e) + size_t(head_base_e)) * BD;
    \\    const size_t gate_base_e = (size_t(t_row_e) * size_t(hq_e) + size_t(head_base_e)) * BD;
    \\    #pragma clang loop unroll(full)
    \\    for (uint r_t = 0u; r_t < 2u; ++r_t) {
    \\        const uint head_l = r_t * 8u + fm;
    \\        if (head_l < gqa_rem_e) {
    \\            const float denom = qk_scratch[head_l];
    \\            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    \\            #pragma clang loop unroll(full)
    \\            for (uint d_t = 0u; d_t < 4u; ++d_t) {
    \\                const auto e = o[r_t][d_t].thread_elements();
    \\                const uint d_col = d0 + d_t * 8u + fn;
    \\                float2 ov = float2(e[0], e[1]) * inv;
    \\                if (HAS_GATE) {
    \\                    const float2 gv = float2(*reinterpret_cast<const device bfloat2*>(
    \\                        gate + gate_base_e + size_t(head_l) * BD + d_col));
    \\                    ov *= (1.0f / (1.0f + precise::exp(-gv)));
    \\                }
    \\                *reinterpret_cast<device bfloat2*>(out_buf + out_base_e + size_t(head_l) * BD + d_col) = bfloat2(ov);
    \\            }
    \\        }
    \\    }
    \\} else {
    \\    if (tid < gqa_rem_e) {
    \\        const size_t ml_row = (size_t(t_row_e) * size_t(hq_e) + size_t(head_base_e + tid)) * size_t(num_splits_e) + size_t(sp_e);
    \\        part_ml[ml_row * 2u] = qk_scratch[16u + tid];
    \\        part_ml[ml_row * 2u + 1u] = qk_scratch[tid];
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint r_t = 0u; r_t < 2u; ++r_t) {
    \\        const uint head_l = r_t * 8u + fm;
    \\        if (head_l < gqa_rem_e) {
    \\            const size_t p_row = (size_t(t_row_e) * size_t(hq_e) + size_t(head_base_e + head_l)) * size_t(num_splits_e) + size_t(sp_e);
    \\            #pragma clang loop unroll(full)
    \\            for (uint d_t = 0u; d_t < 4u; ++d_t) {
    \\                const auto e = o[r_t][d_t].thread_elements();
    \\                *reinterpret_cast<device float2*>(part_out + p_row * BD + d0 + d_t * 8u + fn) = float2(e[0], e[1]);
    \\            }
    \\        }
    \\    }
    \\}
    ,
};

// ── 11. Split-K Attention Reduce (0 B TG SRAM, splits <= 32, shares meta[6], optional fused HAS_GATE) ──

pub const attn_reduce_spec: KernelSpec = .{
    .name = "sushi_glimmer_attn_reduce",
    .inputs = &.{ inp("part_out", .float32), inp("part_ml", .float32), inp("meta", .int32), inp("gate", .bfloat16) },
    .outputs = &.{outp("out_buf", .bfloat16)},
    .params = &.{.{ .name = "HAS_GATE", .kind = .fc_bool }},
    .source =
    \\const uint head = threadgroup_position_in_grid.x;
    \\const uint t_row = threadgroup_position_in_grid.y;
    \\const uint d = thread_position_in_threadgroup.x;
    \\const uint lane = d & 31u;
    \\const uint hq = uint(part_out_shape[1]);
    \\const uint splits = uint(part_out_shape[2]);
    \\const size_t row = size_t(t_row) * size_t(hq) + size_t(head);
    \\const size_t out_row = (size_t(uint(meta[5])) + size_t(t_row)) * size_t(hq) + size_t(head);
    \\const float2 ml = (lane < splits)
    \\    ? reinterpret_cast<const device float2*>(part_ml)[row * size_t(splits) + size_t(lane)]
    \\    : float2(-INFINITY, 0.0f);
    \\const float peak = simd_max(ml.x);
    \\const float w = (lane < splits && ml.y > 0.0f && metal::isfinite(peak)) ? precise::exp(ml.x - peak) : 0.0f;
    \\const float total = simd_sum(w * ml.y);
    \\float val = 0.0f;
    \\const device float* po = part_out + row * size_t(splits) * 128u + d;
    \\for (uint i = 0u; i < splits; ++i) {
    \\    val += simd_broadcast(w, ushort(i)) * po[size_t(i) * 128u];
    \\}
    \\float ov = total > 0.0f ? (val / total) : 0.0f;
    \\if (HAS_GATE) {
    \\    ov *= (1.0f / (1.0f + precise::exp(-float(gate[row * 128u + d]))));
    \\}
    \\out_buf[out_row * 128u + d] = bfloat16_t(ov);
    ,
};

// ── 12. Fused QK-Norm + Asymmetric Q*3.87 + Optional Half-Split RoPE + KV Cache Write (0 B TG SRAM) ──
// Eliminates intermediate k_rot buffer allocation & DRAM round-trip and merges qknorm_rope + kv_write.
// grid = { (hq + hkv * 2) * 32, n_rows, 1 }, group = { 32, 1, 1 }.
// meta[4]: { ring_cap (0 for global), q_row_off, slot_pos_off (0 for linear, n_rows for tree), hq }

pub const qknorm_rope_kv_write_spec: KernelSpec = .{
    .name = "sushi_glimmer_qknorm_rope_kv_write",
    .inputs = &.{
        inp("q_in", .bfloat16),
        inp("k_in", .bfloat16),
        inp("v_in", .bfloat16),
        inp("positions", .int32),
        inp("params", .float32),
        inp("meta", .int32),
    },
    .outputs = &.{ outp("q_out", .bfloat16), outp("cache", .uint8) },
    .params = &.{
        .{ .name = "DO_ROPE", .kind = .fc_bool },
        .{ .name = "IS_SWA", .kind = .fc_bool },
        .{ .name = "KV_MODE", .kind = .fc_int, .ints = &.{ 0, 1, 2 } },
        .{ .name = "IN_PLACE", .kind = .fc_bool },
    },
    .source =
    \\const uint head_global = threadgroup_position_in_grid.x;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint lane = thread_position_in_threadgroup.x;
    \\const uint hq = uint(meta[3]);
    \\const uint hkv = uint(k_in_shape[1]) >> 7u;
    \\const uint q_row_off = uint(meta[1]);
    \\const uint slot_pos_off = uint(meta[2]);
    \\if (head_global >= hq + hkv) {
    \\    // V write: contiguous bfloat4 per lane (exact parity with swa_write / global_write).
    \\    const uint hk = head_global - hq - hkv;
    \\    const uint pos_u = uint(positions[slot_pos_off + row]);
    \\    const uint slot = IS_SWA ? (pos_u % uint(meta[0])) : pos_u;
    \\    const uint head_bytes = (IS_SWA || KV_MODE == 0) ? 512u : ((KV_MODE == 1) ? 288u : 144u);
    \\    device uchar* hbase = cache + size_t(slot) * size_t(hkv) * size_t(head_bytes) + size_t(hk) * size_t(head_bytes);
    \\    const device bfloat16_t* src = v_in + (size_t(row) * size_t(hkv) + size_t(hk)) * 128u;
    \\    const bfloat4 qv = *reinterpret_cast<const device bfloat4*>(src + lane * 4u);
    \\    if (IS_SWA || KV_MODE == 0) {
    \\        device bfloat16_t* dst = reinterpret_cast<device bfloat16_t*>(hbase + 256u);
    \\        *reinterpret_cast<device bfloat4*>(dst + lane * 4u) = qv;
    \\    } else if (KV_MODE == 1) {
    \\        const float4 a = select(float4(0.0f), clamp(float4(qv), -65468.5f, 65468.5f), isfinite(float4(qv)));
    \\        float peak = max(max(abs(a.x), abs(a.y)), max(abs(a.z), abs(a.w)));
    \\        peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
    \\        peak = max(peak, simd_shuffle_xor(peak, ushort(2)));
    \\        const half sc_h = half(peak * (1.0f / 127.0f));
    \\        const float sc = float(sc_h);
    \\        if ((lane & 3u) == 0u) {
    \\            reinterpret_cast<device half*>(hbase + 272u)[lane >> 2u] = sc_h;
    \\        }
    \\        char4 out_b = char4(0);
    \\        if (sc > 0.0f) {
    \\            const float inv = 1.0f / sc;
    \\            float4 q = a * inv;
    \\            q = fma(fma(-q, float4(sc), a), float4(inv), q);
    \\            out_b = char4(clamp(int4(rint(q)), int4(-127), int4(127)));
    \\        }
    \\        *reinterpret_cast<device uchar4*>(hbase + 128u + lane * 4u) = as_type<uchar4>(out_b);
    \\    } else {
    \\        const float4 a = select(float4(0.0f), clamp(float4(qv), -65504.0f, 65504.0f), isfinite(float4(qv)));
    \\        float vmin = min(min(a.x, a.y), min(a.z, a.w));
    \\        float vmax = max(max(a.x, a.y), max(a.z, a.w));
    \\        for (ushort st = 1u; st <= 8u; st <<= 1u) {
    \\            vmin = min(vmin, simd_shuffle_xor(vmin, st));
    \\            vmax = max(vmax, simd_shuffle_xor(vmax, st));
    \\        }
    \\        const half bias_h = half(vmin);
    \\        const float bf = float(bias_h);
    \\        const half sc_h = half(max(vmax - bf, 0.0f) * (1.0f / 15.0f));
    \\        const float sf = float(sc_h);
    \\        if ((lane & 15u) == 0u) {
    \\            reinterpret_cast<device half2*>(hbase + 136u)[lane >> 4u] = half2(sc_h, bias_h);
    \\        }
    \\        uint4 q4 = uint4(0u);
    \\        if (sf > 0.0f) {
    \\            const float inv = 1.0f / sf;
    \\            q4 = uint4(clamp(int4(rint((a - float4(bf)) * inv)), int4(0), int4(15)));
    \\        }
    \\        *reinterpret_cast<device uchar2*>(hbase + 64u + lane * 2u) = uchar2(uchar(q4.x | (q4.y << 4u)), uchar(q4.z | (q4.w << 4u)));
    \\    }
    \\    return;
    \\}
    \\const bool is_q = (head_global < hq);
    \\const uint h = is_q ? head_global : (head_global - hq);
    \\const size_t src_base = is_q
    \\    ? (size_t(IN_PLACE ? (q_row_off + row) : row) * size_t(hq) + size_t(h)) * 128u
    \\    : (size_t(row) * size_t(hkv) + size_t(h)) * 128u;
    \\const device bfloat16_t* src = is_q ? (IN_PLACE ? (q_out + src_base) : (q_in + src_base)) : (k_in + src_base);
    \\const uint i0 = lane * 2u;
    \\const float2 lo_f = float2(*reinterpret_cast<const device bfloat2*>(src + i0));
    \\const float2 hi_f = float2(*reinterpret_cast<const device bfloat2*>(src + 64u + i0));
    \\const float sq = lo_f.x * lo_f.x + lo_f.y * lo_f.y + hi_f.x * hi_f.x + hi_f.y * hi_f.y;
    \\const float sum_sq = simd_sum(sq);
    \\const float eps = params[0];
    \\const float q_scale = is_q ? params[1] : 1.0f;
    \\const float scale = (1.0f / precise::sqrt(sum_sq * (1.0f / 128.0f) + eps)) * q_scale;
    \\float2 x = float2(bfloat2(lo_f * scale));
    \\float2 y = float2(bfloat2(hi_f * scale));
    \\if (DO_ROPE) {
    \\    const float pos = float(positions[row]);
    \\    const float log_theta = params[2];
    \\    const float f0 = precise::exp(-log_theta * (float(2u * i0) * (1.0f / 128.0f)));
    \\    const float f1 = precise::exp(-log_theta * (float(2u * (i0 + 1u)) * (1.0f / 128.0f)));
    \\    const float a0 = pos * f0, a1 = pos * f1;
    \\    const float c0 = precise::cos(a0), s0 = precise::sin(a0);
    \\    const float c1 = precise::cos(a1), s1 = precise::sin(a1);
    \\    const float2 rx = float2(x.x * c0 - y.x * s0, x.y * c1 - y.y * s1);
    \\    const float2 ry = float2(y.x * c0 + x.x * s0, y.y * c1 + x.y * s1);
    \\    x = rx;
    \\    y = ry;
    \\}
    \\const bfloat2 bx = bfloat2(x);
    \\const bfloat2 by = bfloat2(y);
    \\if (is_q) {
    \\    device bfloat16_t* dst = q_out + (size_t(q_row_off + row) * size_t(hq) + size_t(h)) * 128u;
    \\    *reinterpret_cast<device bfloat2*>(dst + i0) = bx;
    \\    *reinterpret_cast<device bfloat2*>(dst + 64u + i0) = by;
    \\} else {
    \\    const uint pos_u = uint(positions[slot_pos_off + row]);
    \\    const uint slot = IS_SWA ? (pos_u % uint(meta[0])) : pos_u;
    \\    const uint head_bytes = (IS_SWA || KV_MODE == 0) ? 512u : ((KV_MODE == 1) ? 288u : 144u);
    \\    device uchar* hbase = cache + size_t(slot) * size_t(hkv) * size_t(head_bytes) + size_t(h) * size_t(head_bytes);
    \\    if (IS_SWA || KV_MODE == 0) {
    \\        device bfloat16_t* dst = reinterpret_cast<device bfloat16_t*>(hbase);
    \\        *reinterpret_cast<device bfloat2*>(dst + i0) = bx;
    \\        *reinterpret_cast<device bfloat2*>(dst + 64u + i0) = by;
    \\    } else if (KV_MODE == 1) {
    \\        // Lanes 0..7 cover elems 0..15 (lo group 0) and 64..79 (hi group 4).
    \\        const float2 alo = select(float2(0.0f), clamp(float2(bx), -65468.5f, 65468.5f), isfinite(float2(bx)));
    \\        const float2 ahi = select(float2(0.0f), clamp(float2(by), -65468.5f, 65468.5f), isfinite(float2(by)));
    \\        float pk_lo = max(abs(alo.x), abs(alo.y));
    \\        float pk_hi = max(abs(ahi.x), abs(ahi.y));
    \\        for (ushort st = 1u; st <= 4u; st <<= 1u) {
    \\            pk_lo = max(pk_lo, simd_shuffle_xor(pk_lo, st));
    \\            pk_hi = max(pk_hi, simd_shuffle_xor(pk_hi, st));
    \\        }
    \\        const half sc_lo_h = half(pk_lo * (1.0f / 127.0f));
    \\        const half sc_hi_h = half(pk_hi * (1.0f / 127.0f));
    \\        const float sc_lo = float(sc_lo_h);
    \\        const float sc_hi = float(sc_hi_h);
    \\        if ((lane & 7u) == 0u) {
    \\            device half* ks = reinterpret_cast<device half*>(hbase + 256u);
    \\            ks[lane >> 3u] = sc_lo_h;
    \\            ks[4u + (lane >> 3u)] = sc_hi_h;
    \\        }
    \\        char2 o_lo = char2(0), o_hi = char2(0);
    \\        if (sc_lo > 0.0f) {
    \\            const float inv = 1.0f / sc_lo;
    \\            float2 q = alo * inv;
    \\            q = fma(fma(-q, float2(sc_lo), alo), float2(inv), q);
    \\            o_lo = char2(clamp(int2(rint(q)), int2(-127), int2(127)));
    \\        }
    \\        if (sc_hi > 0.0f) {
    \\            const float inv = 1.0f / sc_hi;
    \\            float2 q = ahi * inv;
    \\            q = fma(fma(-q, float2(sc_hi), ahi), float2(inv), q);
    \\            o_hi = char2(clamp(int2(rint(q)), int2(-127), int2(127)));
    \\        }
    \\        *reinterpret_cast<device uchar2*>(hbase + i0) = as_type<uchar2>(o_lo);
    \\        *reinterpret_cast<device uchar2*>(hbase + 64u + i0) = as_type<uchar2>(o_hi);
    \\    } else {
    \\        // All 32 lanes hold elems 0..63 (lo group 0) and 64..127 (hi group 1).
    \\        const float2 alo = select(float2(0.0f), clamp(float2(bx), -65504.0f, 65504.0f), isfinite(float2(bx)));
    \\        const float2 ahi = select(float2(0.0f), clamp(float2(by), -65504.0f, 65504.0f), isfinite(float2(by)));
    \\        const float mn_lo = simd_min(min(alo.x, alo.y));
    \\        const float mx_lo = simd_max(max(alo.x, alo.y));
    \\        const float mn_hi = simd_min(min(ahi.x, ahi.y));
    \\        const float mx_hi = simd_max(max(ahi.x, ahi.y));
    \\        const half b_lo_h = half(mn_lo), s_lo_h = half(max(mx_lo - float(b_lo_h), 0.0f) * (1.0f / 15.0f));
    \\        const half b_hi_h = half(mn_hi), s_hi_h = half(max(mx_hi - float(b_hi_h), 0.0f) * (1.0f / 15.0f));
    \\        const float b_lo = float(b_lo_h), s_lo = float(s_lo_h);
    \\        const float b_hi = float(b_hi_h), s_hi = float(s_hi_h);
    \\        if (lane == 0u) {
    \\            device half2* ksb = reinterpret_cast<device half2*>(hbase + 128u);
    \\            ksb[0] = half2(s_lo_h, b_lo_h);
    \\            ksb[1] = half2(s_hi_h, b_hi_h);
    \\        }
    \\        uint2 q_lo = uint2(0u), q_hi = uint2(0u);
    \\        if (s_lo > 0.0f) q_lo = uint2(clamp(int2(rint((alo - float2(b_lo)) * (1.0f / s_lo))), int2(0), int2(15)));
    \\        if (s_hi > 0.0f) q_hi = uint2(clamp(int2(rint((ahi - float2(b_hi)) * (1.0f / s_hi))), int2(0), int2(15)));
    \\        hbase[lane] = uchar(q_lo.x | (q_lo.y << 4u));
    \\        hbase[32u + lane] = uchar(q_hi.x | (q_hi.y << 4u));
    \\    }
    \\}
    ,
};

// ── 13. Fused SwiGLU + Dynamic Per-Token Symmetric INT8 Quant + Per-256 xsum ──
// Matches sushi_glimmer_swiglu + sushi_qad_quant_a8_per_tok bit-for-bit, zero DRAM round-trip of BF16 mlp_act.
// 512 threads/TG (16 SGs), 64 B TG SRAM. For KG <= 80 (K <= 20480, covers K=19968), caches silu(gate)*up in
// 5 uint4 registers/thread (1 DRAM read of gate/up, 1 exp() pass, Alloca=0B); falls back to 2-pass for KG > 80.

pub const swiglu_quant_a8_spec: KernelSpec = .{
    .name = "sushi_glimmer_swiglu_quant_a8",
    .inputs = &.{ inp("gate", .bfloat16), inp("up", .bfloat16) },
    .outputs = &.{ outp("xq", .int8), outp("xs", .float16), outp("xsum", .float32) },
    .source =
    \\const uint M = uint(gate_shape[0]);
    \\const uint K = uint(gate_shape[1]);
    \\const uint KG = K >> 8u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\device int8_t* xqr = xq + size_t(row) * size_t(K);
    \\device float* xsr = xsum + size_t(row) * size_t(KG);
    \\if (row >= M) {
    \\    for (uint k = tid * 8u; k < K; k += 512u * 8u)
    \\        *reinterpret_cast<device uint2*>(xqr + k) = uint2(0u);
    \\    for (uint g = tid; g < KG; g += 512u)
    \\        xsr[g] = 0.0f;
    \\    if (tid == 0u) xs[row] = half(0.0h);
    \\    return;
    \\}
    \\const device bfloat16_t* gr = gate + size_t(row) * size_t(K);
    \\const device bfloat16_t* ur = up + size_t(row) * size_t(K);
    \\threadgroup uint sg_max[16];
    \\if (KG <= 80u) {
    \\    uint4 vc[5];
    \\    uint local_max_bits = 0u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint it = 0u; it < 5u; ++it) {
    \\        const uint g = sg + it * 16u;
    \\        vc[it] = uint4(0u);
    \\        if (g < KG) {
    \\            const uint k = g * 256u + lane * 8u;
    \\            const uint4 graw = *reinterpret_cast<const device uint4*>(gr + k);
    \\            const uint4 uraw = *reinterpret_cast<const device uint4*>(ur + k);
    \\            const float4 glo = float4(as_type<bfloat4>(graw.xy));
    \\            const float4 ghi = float4(as_type<bfloat4>(graw.zw));
    \\            const float4 ulo = float4(as_type<bfloat4>(uraw.xy));
    \\            const float4 uhi = float4(as_type<bfloat4>(uraw.zw));
    \\            const bfloat4 slo = bfloat4(glo / (1.0f + precise::exp(-glo)));
    \\            const bfloat4 shi = bfloat4(ghi / (1.0f + precise::exp(-ghi)));
    \\            const bfloat4 olo = bfloat4(float4(slo) * ulo);
    \\            const bfloat4 ohi = bfloat4(float4(shi) * uhi);
    \\            vc[it] = uint4(as_type<uint2>(olo), as_type<uint2>(ohi));
    \\            const float4 f0 = float4(olo);
    \\            const float4 f1 = float4(ohi);
    \\            const uint4 ab = max(as_type<uint4>(f0) & 0x7FFFFFFFu, as_type<uint4>(f1) & 0x7FFFFFFFu);
    \\            local_max_bits = max(local_max_bits, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\        }
    \\    }
    \\    const uint sm = simd_max(local_max_bits);
    \\    if (lane == 0u) sg_max[sg] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint m0 = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    \\    const uint m1 = max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7]));
    \\    const uint m2 = max(max(sg_max[8], sg_max[9]), max(sg_max[10], sg_max[11]));
    \\    const uint m3 = max(max(sg_max[12], sg_max[13]), max(sg_max[14], sg_max[15]));
    \\    const uint amax_bits = max(max(m0, m1), max(m2, m3));
    \\    if (amax_bits > 0x7F800000u) {
    \\        for (uint k = tid * 8u; k < K; k += 512u * 8u)
    \\            *reinterpret_cast<device uint2*>(xqr + k) = uint2(0u);
    \\        for (uint g = tid; g < KG; g += 512u)
    \\            xsr[g] = 0.0f;
    \\        if (tid == 0u) xs[row] = as_type<half>(ushort(0x7E00u));
    \\        return;
    \\    }
    \\    const float amax = as_type<float>(amax_bits);
    \\    const half scale_h = half(clamp(amax / 127.0f, 0x1p-24f, 65504.0f));
    \\    const float inv_s = 1.0f / float(scale_h);
    \\    if (tid == 0u) xs[row] = scale_h;
    \\    #pragma clang loop unroll(full)
    \\    for (uint it = 0u; it < 5u; ++it) {
    \\        const uint g = sg + it * 16u;
    \\        if (g < KG) {
    \\            const uint k = g * 256u + lane * 8u;
    \\            const uint4 raw = vc[it];
    \\            const float4 f0 = float4(as_type<bfloat4>(raw.xy)) * inv_s;
    \\            const float4 f1 = float4(as_type<bfloat4>(raw.zw)) * inv_s;
    \\            const int4 q0 = int4(clamp(rint(f0), float4(-127.0f), float4(127.0f)));
    \\            const int4 q1 = int4(clamp(rint(f1), float4(-127.0f), float4(127.0f)));
    \\            *reinterpret_cast<device uint2*>(xqr + k) = uint2(as_type<uint>(char4(q0)), as_type<uint>(char4(q1)));
    \\            const int lsum = (q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w);
    \\            const int gsum = simd_sum(lsum);
    \\            if (lane == 0u) xsr[g] = float(gsum);
    \\        }
    \\    }
    \\} else {
    \\    uint local_max_bits = 0u;
    \\    for (uint g = sg; g < KG; g += 16u) {
    \\        const uint k = g * 256u + lane * 8u;
    \\        const uint4 graw = *reinterpret_cast<const device uint4*>(gr + k);
    \\        const uint4 uraw = *reinterpret_cast<const device uint4*>(ur + k);
    \\        const float4 glo = float4(as_type<bfloat4>(graw.xy));
    \\        const float4 ghi = float4(as_type<bfloat4>(graw.zw));
    \\        const float4 ulo = float4(as_type<bfloat4>(uraw.xy));
    \\        const float4 uhi = float4(as_type<bfloat4>(uraw.zw));
    \\        const bfloat4 slo = bfloat4(glo / (1.0f + precise::exp(-glo)));
    \\        const bfloat4 shi = bfloat4(ghi / (1.0f + precise::exp(-ghi)));
    \\        const float4 f0 = float4(bfloat4(float4(slo) * ulo));
    \\        const float4 f1 = float4(bfloat4(float4(shi) * uhi));
    \\        const uint4 ab = max(as_type<uint4>(f0) & 0x7FFFFFFFu, as_type<uint4>(f1) & 0x7FFFFFFFu);
    \\        local_max_bits = max(local_max_bits, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\    }
    \\    const uint sm = simd_max(local_max_bits);
    \\    if (lane == 0u) sg_max[sg] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint m0 = max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3]));
    \\    const uint m1 = max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7]));
    \\    const uint m2 = max(max(sg_max[8], sg_max[9]), max(sg_max[10], sg_max[11]));
    \\    const uint m3 = max(max(sg_max[12], sg_max[13]), max(sg_max[14], sg_max[15]));
    \\    const uint amax_bits = max(max(m0, m1), max(m2, m3));
    \\    if (amax_bits > 0x7F800000u) {
    \\        for (uint k = tid * 8u; k < K; k += 512u * 8u)
    \\            *reinterpret_cast<device uint2*>(xqr + k) = uint2(0u);
    \\        for (uint g = tid; g < KG; g += 512u)
    \\            xsr[g] = 0.0f;
    \\        if (tid == 0u) xs[row] = as_type<half>(ushort(0x7E00u));
    \\        return;
    \\    }
    \\    const float amax = as_type<float>(amax_bits);
    \\    const half scale_h = half(clamp(amax / 127.0f, 0x1p-24f, 65504.0f));
    \\    const float inv_s = 1.0f / float(scale_h);
    \\    if (tid == 0u) xs[row] = scale_h;
    \\    for (uint g = sg; g < KG; g += 16u) {
    \\        const uint k = g * 256u + lane * 8u;
    \\        const uint4 graw = *reinterpret_cast<const device uint4*>(gr + k);
    \\        const uint4 uraw = *reinterpret_cast<const device uint4*>(ur + k);
    \\        const float4 glo = float4(as_type<bfloat4>(graw.xy));
    \\        const float4 ghi = float4(as_type<bfloat4>(graw.zw));
    \\        const float4 ulo = float4(as_type<bfloat4>(uraw.xy));
    \\        const float4 uhi = float4(as_type<bfloat4>(uraw.zw));
    \\        const bfloat4 slo = bfloat4(glo / (1.0f + precise::exp(-glo)));
    \\        const bfloat4 shi = bfloat4(ghi / (1.0f + precise::exp(-ghi)));
    \\        const float4 f0 = float4(bfloat4(float4(slo) * ulo)) * inv_s;
    \\        const float4 f1 = float4(bfloat4(float4(shi) * uhi)) * inv_s;
    \\        const int4 q0 = int4(clamp(rint(f0), float4(-127.0f), float4(127.0f)));
    \\        const int4 q1 = int4(clamp(rint(f1), float4(-127.0f), float4(127.0f)));
    \\        *reinterpret_cast<device uint2*>(xqr + k) = uint2(as_type<uint>(char4(q0)), as_type<uint>(char4(q1)));
    \\        const int lsum = (q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w);
    \\        const int gsum = simd_sum(lsum);
    \\        if (lane == 0u) xsr[g] = float(gsum);
    \\    }
    \\}
    ,
};

// ── 14. Fused Post-Norm Add + Centered RMSNorm + Dynamic Per-Token Symmetric INT8 Quant ──
// Matches sushi_glimmer_post_norm_add_rmsnorm + sushi_qad_quant_a8_per_tok bit-for-bit without ever
// writing norm_out BF16 to DRAM! 256 threads/TG (8 SGs), 96 B TG SRAM.
// For KG <= 32 (D <= 8192, covers D=6656), reuses 4 uint4 registers/thread across sub -> h_new -> norm_out
// (strictly 1 DRAM read of res/sub, 1 DRAM write of res_out/xq/xsum, Alloca=0B).

pub const post_norm_add_rmsnorm_quant_a8_spec: KernelSpec = .{
    .name = "sushi_glimmer_post_norm_add_rmsnorm_quant_a8",
    .inputs = &.{ inp("res", .bfloat16), inp("sub", .bfloat16), inp("w1", .bfloat16), inp("w2", .bfloat16), inp("params", .float32) },
    .outputs = &.{ outp("res_out", .bfloat16), outp("xq", .int8), outp("xs", .float16), outp("xsum", .float32) },
    .source =
    \\const uint M = uint(sub_shape[0]);
    \\const uint D = uint(sub_shape[1]);
    \\const uint KG = D >> 8u;
    \\const uint row = threadgroup_position_in_grid.y;
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint sg = tid >> 5u;
    \\const uint lane = tid & 31u;
    \\device int8_t* xqr = xq + size_t(row) * size_t(D);
    \\device float* xsr = xsum + size_t(row) * size_t(KG);
    \\if (row >= M) {
    \\    for (uint k = tid * 8u; k < D; k += 256u * 8u)
    \\        *reinterpret_cast<device uint2*>(xqr + k) = uint2(0u);
    \\    for (uint g = tid; g < KG; g += 256u)
    \\        xsr[g] = 0.0f;
    \\    if (tid == 0u) xs[row] = half(0.0h);
    \\    return;
    \\}
    \\const size_t roff = size_t(row) * size_t(D);
    \\const device bfloat16_t* rr = res + roff;
    \\const device bfloat16_t* sr = sub + roff;
    \\device bfloat16_t* yr = res_out + roff;
    \\threadgroup float sg_sum[8];
    \\threadgroup float sg_sum2[8];
    \\threadgroup uint sg_max[8];
    \\if (KG <= 32u) {
    \\    uint4 buf[4];
    \\    float acc1 = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (uint it = 0u; it < 4u; ++it) {
    \\        const uint g = sg + it * 8u;
    \\        buf[it] = uint4(0u);
    \\        if (g < KG) {
    \\            const uint i = g * 256u + lane * 8u;
    \\            const uint4 sraw = *reinterpret_cast<const device uint4*>(sr + i);
    \\            buf[it] = sraw;
    \\            const float4 vlo = float4(as_type<bfloat4>(sraw.xy));
    \\            const float4 vhi = float4(as_type<bfloat4>(sraw.zw));
    \\            acc1 += vlo.x * vlo.x + vlo.y * vlo.y + vlo.z * vlo.z + vlo.w * vlo.w
    \\                  + vhi.x * vhi.x + vhi.y * vhi.y + vhi.z * vhi.z + vhi.w * vhi.w;
    \\        }
    \\    }
    \\    const float s1 = simd_sum(acc1);
    \\    if (lane == 0u) sg_sum[sg] = s1;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total1 = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])
    \\                       + (sg_sum[4] + sg_sum[5]) + (sg_sum[6] + sg_sum[7]);
    \\    const float inv_rms1 = 1.0f / precise::sqrt(total1 / float(D) + params[0]);
    \\    float acc2 = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (uint it = 0u; it < 4u; ++it) {
    \\        const uint g = sg + it * 8u;
    \\        if (g < KG) {
    \\            const uint i = g * 256u + lane * 8u;
    \\            const uint4 sraw = buf[it];
    \\            const uint4 w1raw = *reinterpret_cast<const device uint4*>(w1 + i);
    \\            const uint4 rraw = *reinterpret_cast<const device uint4*>(rr + i);
    \\            const bfloat4 nlo = bfloat4(float4(as_type<bfloat4>(sraw.xy)) * inv_rms1 * (float4(1.0f) + float4(as_type<bfloat4>(w1raw.xy))));
    \\            const bfloat4 nhi = bfloat4(float4(as_type<bfloat4>(sraw.zw)) * inv_rms1 * (float4(1.0f) + float4(as_type<bfloat4>(w1raw.zw))));
    \\            const bfloat4 olo = bfloat4(float4(as_type<bfloat4>(rraw.xy)) + float4(nlo));
    \\            const bfloat4 ohi = bfloat4(float4(as_type<bfloat4>(rraw.zw)) + float4(nhi));
    \\            const uint4 oraw = uint4(as_type<uint2>(olo), as_type<uint2>(ohi));
    \\            *reinterpret_cast<device uint4*>(yr + i) = oraw;
    \\            buf[it] = oraw;
    \\            const float4 flo = float4(olo);
    \\            const float4 fhi = float4(ohi);
    \\            acc2 += flo.x * flo.x + flo.y * flo.y + flo.z * flo.z + flo.w * flo.w
    \\                  + fhi.x * fhi.x + fhi.y * fhi.y + fhi.z * fhi.z + fhi.w * fhi.w;
    \\        }
    \\    }
    \\    const float s2 = simd_sum(acc2);
    \\    if (lane == 0u) sg_sum2[sg] = s2;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total2 = (sg_sum2[0] + sg_sum2[1]) + (sg_sum2[2] + sg_sum2[3])
    \\                       + (sg_sum2[4] + sg_sum2[5]) + (sg_sum2[6] + sg_sum2[7]);
    \\    const float inv_rms2 = 1.0f / precise::sqrt(total2 / float(D) + params[1]);
    \\    uint local_max_bits = 0u;
    \\    #pragma clang loop unroll(full)
    \\    for (uint it = 0u; it < 4u; ++it) {
    \\        const uint g = sg + it * 8u;
    \\        if (g < KG) {
    \\            const uint i = g * 256u + lane * 8u;
    \\            const uint4 yraw = buf[it];
    \\            const uint4 w2raw = *reinterpret_cast<const device uint4*>(w2 + i);
    \\            const bfloat4 mlo = bfloat4(float4(as_type<bfloat4>(yraw.xy)) * inv_rms2 * (float4(1.0f) + float4(as_type<bfloat4>(w2raw.xy))));
    \\            const bfloat4 mhi = bfloat4(float4(as_type<bfloat4>(yraw.zw)) * inv_rms2 * (float4(1.0f) + float4(as_type<bfloat4>(w2raw.zw))));
    \\            buf[it] = uint4(as_type<uint2>(mlo), as_type<uint2>(mhi));
    \\            const float4 f0 = float4(mlo);
    \\            const float4 f1 = float4(mhi);
    \\            const uint4 ab = max(as_type<uint4>(f0) & 0x7FFFFFFFu, as_type<uint4>(f1) & 0x7FFFFFFFu);
    \\            local_max_bits = max(local_max_bits, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\        }
    \\    }
    \\    const uint sm = simd_max(local_max_bits);
    \\    if (lane == 0u) sg_max[sg] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint amax_bits = max(
    \\        max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
    \\        max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7])));
    \\    if (amax_bits > 0x7F800000u) {
    \\        for (uint k = tid * 8u; k < D; k += 256u * 8u)
    \\            *reinterpret_cast<device uint2*>(xqr + k) = uint2(0u);
    \\        for (uint g = tid; g < KG; g += 256u)
    \\            xsr[g] = 0.0f;
    \\        if (tid == 0u) xs[row] = as_type<half>(ushort(0x7E00u));
    \\        return;
    \\    }
    \\    const float amax = as_type<float>(amax_bits);
    \\    const half scale_h = half(clamp(amax / 127.0f, 0x1p-24f, 65504.0f));
    \\    const float inv_s = 1.0f / float(scale_h);
    \\    if (tid == 0u) xs[row] = scale_h;
    \\    #pragma clang loop unroll(full)
    \\    for (uint it = 0u; it < 4u; ++it) {
    \\        const uint g = sg + it * 8u;
    \\        if (g < KG) {
    \\            const uint i = g * 256u + lane * 8u;
    \\            const uint4 mraw = buf[it];
    \\            const float4 f0 = float4(as_type<bfloat4>(mraw.xy)) * inv_s;
    \\            const float4 f1 = float4(as_type<bfloat4>(mraw.zw)) * inv_s;
    \\            const int4 q0 = int4(clamp(rint(f0), float4(-127.0f), float4(127.0f)));
    \\            const int4 q1 = int4(clamp(rint(f1), float4(-127.0f), float4(127.0f)));
    \\            *reinterpret_cast<device uint2*>(xqr + i) = uint2(as_type<uint>(char4(q0)), as_type<uint>(char4(q1)));
    \\            const int lsum = (q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w);
    \\            const int gsum = simd_sum(lsum);
    \\            if (lane == 0u) xsr[g] = float(gsum);
    \\        }
    \\    }
    \\} else {
    \\    float acc1 = 0.0f;
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 sraw = *reinterpret_cast<const device uint4*>(sr + i);
    \\        const float4 vlo = float4(as_type<bfloat4>(sraw.xy));
    \\        const float4 vhi = float4(as_type<bfloat4>(sraw.zw));
    \\        acc1 += vlo.x * vlo.x + vlo.y * vlo.y + vlo.z * vlo.z + vlo.w * vlo.w
    \\              + vhi.x * vhi.x + vhi.y * vhi.y + vhi.z * vhi.z + vhi.w * vhi.w;
    \\    }
    \\    const float s1 = simd_sum(acc1);
    \\    if (lane == 0u) sg_sum[sg] = s1;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total1 = (sg_sum[0] + sg_sum[1]) + (sg_sum[2] + sg_sum[3])
    \\                       + (sg_sum[4] + sg_sum[5]) + (sg_sum[6] + sg_sum[7]);
    \\    const float inv_rms1 = 1.0f / precise::sqrt(total1 / float(D) + params[0]);
    \\    float acc2 = 0.0f;
    \\    for (uint i = tid * 8u; i < D; i += 256u * 8u) {
    \\        const uint4 sraw = *reinterpret_cast<const device uint4*>(sr + i);
    \\        const uint4 w1raw = *reinterpret_cast<const device uint4*>(w1 + i);
    \\        const uint4 rraw = *reinterpret_cast<const device uint4*>(rr + i);
    \\        const bfloat4 nlo = bfloat4(float4(as_type<bfloat4>(sraw.xy)) * inv_rms1 * (float4(1.0f) + float4(as_type<bfloat4>(w1raw.xy))));
    \\        const bfloat4 nhi = bfloat4(float4(as_type<bfloat4>(sraw.zw)) * inv_rms1 * (float4(1.0f) + float4(as_type<bfloat4>(w1raw.zw))));
    \\        const bfloat4 olo = bfloat4(float4(as_type<bfloat4>(rraw.xy)) + float4(nlo));
    \\        const bfloat4 ohi = bfloat4(float4(as_type<bfloat4>(rraw.zw)) + float4(nhi));
    \\        *reinterpret_cast<device uint4*>(yr + i) = uint4(as_type<uint2>(olo), as_type<uint2>(ohi));
    \\        const float4 flo = float4(olo);
    \\        const float4 fhi = float4(ohi);
    \\        acc2 += flo.x * flo.x + flo.y * flo.y + flo.z * flo.z + flo.w * flo.w
    \\              + fhi.x * fhi.x + fhi.y * fhi.y + fhi.z * fhi.z + fhi.w * fhi.w;
    \\    }
    \\    const float s2 = simd_sum(acc2);
    \\    if (lane == 0u) sg_sum2[sg] = s2;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float total2 = (sg_sum2[0] + sg_sum2[1]) + (sg_sum2[2] + sg_sum2[3])
    \\                       + (sg_sum2[4] + sg_sum2[5]) + (sg_sum2[6] + sg_sum2[7]);
    \\    const float inv_rms2 = 1.0f / precise::sqrt(total2 / float(D) + params[1]);
    \\    uint local_max_bits = 0u;
    \\    for (uint g = sg; g < KG; g += 8u) {
    \\        const uint i = g * 256u + lane * 8u;
    \\        const uint4 yraw = *reinterpret_cast<const device uint4*>(yr + i);
    \\        const uint4 w2raw = *reinterpret_cast<const device uint4*>(w2 + i);
    \\        const float4 f0 = float4(bfloat4(float4(as_type<bfloat4>(yraw.xy)) * inv_rms2 * (float4(1.0f) + float4(as_type<bfloat4>(w2raw.xy)))));
    \\        const float4 f1 = float4(bfloat4(float4(as_type<bfloat4>(yraw.zw)) * inv_rms2 * (float4(1.0f) + float4(as_type<bfloat4>(w2raw.zw)))));
    \\        const uint4 ab = max(as_type<uint4>(f0) & 0x7FFFFFFFu, as_type<uint4>(f1) & 0x7FFFFFFFu);
    \\        local_max_bits = max(local_max_bits, max(max(ab.x, ab.y), max(ab.z, ab.w)));
    \\    }
    \\    const uint sm = simd_max(local_max_bits);
    \\    if (lane == 0u) sg_max[sg] = sm;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const uint amax_bits = max(
    \\        max(max(sg_max[0], sg_max[1]), max(sg_max[2], sg_max[3])),
    \\        max(max(sg_max[4], sg_max[5]), max(sg_max[6], sg_max[7])));
    \\    if (amax_bits > 0x7F800000u) {
    \\        for (uint k = tid * 8u; k < D; k += 256u * 8u)
    \\            *reinterpret_cast<device uint2*>(xqr + k) = uint2(0u);
    \\        for (uint g = tid; g < KG; g += 256u)
    \\            xsr[g] = 0.0f;
    \\        if (tid == 0u) xs[row] = as_type<half>(ushort(0x7E00u));
    \\        return;
    \\    }
    \\    const float amax = as_type<float>(amax_bits);
    \\    const half scale_h = half(clamp(amax / 127.0f, 0x1p-24f, 65504.0f));
    \\    const float inv_s = 1.0f / float(scale_h);
    \\    if (tid == 0u) xs[row] = scale_h;
    \\    for (uint g = sg; g < KG; g += 8u) {
    \\        const uint i = g * 256u + lane * 8u;
    \\        const uint4 yraw = *reinterpret_cast<const device uint4*>(yr + i);
    \\        const uint4 w2raw = *reinterpret_cast<const device uint4*>(w2 + i);
    \\        const float4 f0 = float4(bfloat4(float4(as_type<bfloat4>(yraw.xy)) * inv_rms2 * (float4(1.0f) + float4(as_type<bfloat4>(w2raw.xy))))) * inv_s;
    \\        const float4 f1 = float4(bfloat4(float4(as_type<bfloat4>(yraw.zw)) * inv_rms2 * (float4(1.0f) + float4(as_type<bfloat4>(w2raw.zw))))) * inv_s;
    \\        const int4 q0 = int4(clamp(rint(f0), float4(-127.0f), float4(127.0f)));
    \\        const int4 q1 = int4(clamp(rint(f1), float4(-127.0f), float4(127.0f)));
    \\        *reinterpret_cast<device uint2*>(xqr + i) = uint2(as_type<uint>(char4(q0)), as_type<uint>(char4(q1)));
    \\        const int lsum = (q0.x + q0.y + q0.z + q0.w) + (q1.x + q1.y + q1.z + q1.w);
    \\        const int gsum = simd_sum(lsum);
    \\        if (lane == 0u) xsr[g] = float(gsum);
    \\    }
    \\}
    ,
};

// ── 15. In-Place Speculative Tree KV Cache Compaction (0 B TG SRAM, 256 threads/TG, 16 B uint4) ──
// Copies accepted tree slots `p0 + path[i]` -> `p0 + i` sequentially for strictly increasing `path[0..keep-1]`
// (zero overwrite hazard because `path[j] > path[i] >= i` for all `j > i`, separated by `mem_device` barrier).
// meta[4 + keep]: { p0, ring_cap (0 for global), keep, row_bytes, path[0..keep-1] }.

pub const kv_compact_spec: KernelSpec = .{
    .name = "sushi_glimmer_kv_compact",
    .inputs = &.{inp("meta", .int32)},
    .outputs = &.{outp("cache", .uint8)},
    .source =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint p0 = uint(meta[0]);
    \\const uint ring_cap = uint(meta[1]);
    \\const uint keep = uint(meta[2]);
    \\const size_t row_bytes = size_t(uint(meta[3]));
    \\const size_t n_u4 = row_bytes >> 4u;
    \\for (uint i = 1u; i < keep; ++i) {
    \\    const uint src_rel = uint(meta[4u + i]);
    \\    if (src_rel == i) continue;
    \\    const uint src_abs = p0 + src_rel;
    \\    const uint dst_abs = p0 + i;
    \\    const uint src_slot = (ring_cap > 0u) ? (src_abs % ring_cap) : src_abs;
    \\    const uint dst_slot = (ring_cap > 0u) ? (dst_abs % ring_cap) : dst_abs;
    \\    const device uchar* src = cache + size_t(src_slot) * row_bytes;
    \\    device uchar* dst = cache + size_t(dst_slot) * row_bytes;
    \\    if ((row_bytes & 15u) == 0u) {
    \\        for (size_t j = tid; j < n_u4; j += 256u) {
    \\            reinterpret_cast<device uint4*>(dst)[j] = reinterpret_cast<const device uint4*>(src)[j];
    \\        }
    \\    } else {
    \\        for (size_t b = tid; b < row_bytes; b += 256u) {
    \\            dst[b] = src[b];
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_device);
    \\}
    ,
};

pub const specs = [_]KernelSpec{
    rmsnorm_spec,
    post_norm_add_spec,
    post_norm_add_rmsnorm_spec,
    qknorm_rope_spec,
    gate_mul_spec,
    swiglu_spec,
    softcap_spec,
    swa_write_spec,
    global_write_spec,
    attn_nax_spec,
    attn_simd_spec,
    attn_reduce_spec,
    qknorm_rope_kv_write_spec,
    swiglu_quant_a8_spec,
    post_norm_add_rmsnorm_quant_a8_spec,
    kv_compact_spec,
};
