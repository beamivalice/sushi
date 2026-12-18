//! One threadgroup shares three tokens of Q and K across eight state rows.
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
    \\const uint sg = tid / 32, lane = tid % 32;
    \\const uint head = tg / 8, dv_row = (tg % 8) * 8 + sg;
    \\const uint i = head * 64 + dv_row;
    \\const size_t q_dim = size_t(HEADS) * 128, qk_dim = 4 * q_dim;
    \\const size_t ch = size_t(HEADS) * 704, out_dim = size_t(HEADS) * 64;
    \\const size_t h_cnt = size_t(HEADS);
    \\const uint T = uint(z_shape[0]);
    \\threadgroup float4 q_s[3][32];
    \\threadgroup float4 k_s[3][3][32];
    \\threadgroup float dec_s[3];
    \\threadgroup float beta_s[3][3];
    \\threadgroup float v_s[3][3][8];
    \\device float4* state4 = reinterpret_cast<device float4*>(state);
    \\float4 s = COLD ? float4(0.f) : state4[i*32+lane];
    \\const float rate = -metal::precise::exp(alog[head]);
    \\const float b_head = bias[head];
    \\for (uint t0=0; t0<T; t0+=3) {
    \\  const uint tb = min(3u, T-t0);
    \\  // Each SIMD group copies one contiguous Q or K vector per pass.
    \\  for (uint slot=tid; slot<tb*128; slot+=256) {
    \\    const uint dt = slot/128, plane = (slot/32)%4;
    \\    const size_t base = size_t(t0+dt)*ch;
    \\    const size_t offset = plane == 0 ? head*128 : q_dim + (head*3+plane-1)*128;
    \\    const float4 vec = *reinterpret_cast<const device float4*>(z+base+offset+lane*4);
    \\    if (plane == 0) q_s[dt][lane] = vec;
    \\    else k_s[dt][plane-1][lane] = vec;
    \\  }
    \\  if (tid < tb*24u) {
    \\    const uint dt = tid/24u, rem = tid%24u;
    \\    const uint h = rem/8u, r = rem%8u;
    \\    const uint row = (tg%8u)*8u + r;
    \\    v_s[dt][h][r] = z[size_t(t0+dt)*ch+qk_dim+(head*3u+h)*64u+row];
    \\  } else if (tid == 128u) {
    \\    for (uint dt=0; dt<tb; ++dt) {
    \\      const size_t row_t = size_t(t0+dt);
    \\      float x = float(decay[(PACKED ? row_t*772u+768u : row_t)*h_cnt+head]) + b_head;
    \\      float g = rate * (x>20.f ? x : metal::precise::log(1.f+metal::precise::exp(x)));
    \\      if (BOUNDED) g = max(g,as_type<float>(LOWER));
    \\      dec_s[dt] = metal::precise::exp(g);
    \\      #pragma clang loop unroll(full)
    \\      for (uint h=0; h<3; ++h)
    \\        beta_s[dt][h] = 1.f/(1.f+metal::precise::exp(-float(beta[(PACKED ? row_t*772u+769u : row_t*3u)*h_cnt+head*3+h])));
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint dt=0; dt<tb; ++dt) {
    \\    s *= dec_s[dt];
    \\    #pragma clang loop unroll(full)
    \\    for (uint h=0; h<3; ++h) {
    \\      float4 key = k_s[dt][h][lane];
    \\      float v = v_s[dt][h][sg];
    \\      float delta = (v-simd_sum(dot(s,key)))*beta_s[dt][h];
    \\      s = fma(key,float4(delta),s);
    \\    }
    \\    float y = simd_sum(dot(s,q_s[dt][lane]));
    \\    if (!lane) result[size_t(t0+dt)*out_dim+i] = y;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\state4[i*32+lane] = s;
    ,
}};

pub fn launch(heads: c_int) api.KernelConfig {
    return .{ .grid = .{ heads * 8 * 256, 1, 1 }, .group = .{ 256, 1, 1 } };
}
