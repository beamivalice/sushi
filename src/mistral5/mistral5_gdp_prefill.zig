//! One threadgroup shares four tokens of Q and K across sixteen state rows (2 rows/SIMD group).
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const step = @import("mistral5_gdp.zig").specs[1];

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

pub fn launch(heads: c_int) api.KernelConfig {
    return .{ .grid = .{ heads * 4 * 256, 1, 1 }, .group = .{ 256, 1, 1 } };
}
