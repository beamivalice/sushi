//! One threadgroup shares four tokens of Q and K across sixteen state rows (2 rows/SIMD group).
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const step = @import("mistral5_gdp.zig").specs[1];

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
        \\state4[size_t(i0) * 32u + lane] = s0;
        \\state4[size_t(i0 + 1u) * 32u + lane] = s1;
    ,
}};

pub fn launch(heads: c_int) api.KernelConfig {
    return .{ .grid = .{ heads * 4 * 256, 1, 1 }, .group = .{ 256, 1, 1 } };
}
