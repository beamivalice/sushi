//! Speculative GDP keeps one final state and replays only a rejected round’s kept prefix.
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const mlp = @import("mistral5_mlp.zig");
const gdp = @import("mistral5_gdp.zig");
const expectError = @import("../test_expect.zig").expectError;
const Arr = api.Arr;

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
        \\  if (size_t(t + 1) < count) {
        \\    for (uint r=0; r<3; ++r)
        \\      *reinterpret_cast<device float4*>(hist_seq+(size_t(t + 1)*3+r)*ch+c)=p[r];
        \\  }
        \\}
        \\for (uint r=0; r<3; ++r)
        \\  *reinterpret_cast<device float4*>(post_hist+r*ch+c)=p[r];
    ;
    spec.outputs = spec.outputs ++ &[_]custom.OutputSlot{
        mlp.output("hist_seq", .float32),
        mlp.output("post_hist", .float32),
    };
    return spec;
}

pub const specs = [_]custom.KernelSpec{
    convTrace(),
    .{
        .name = "sushi_mistral5_gdp_step_trace",
        .inputs = gdp.specs[1].inputs,
        .outputs = gdp.specs[1].outputs ++ &[_]custom.OutputSlot{mlp.output("post", .float32)},
        .params = gdp.specs[1].params,
        .source = stepTraceSource(false),
    },
    convTraceBatch(),
    stepTraceBatch(),
    stepTraceFused(),
};

const wave = gdp.wave;

fn convTraceBatch() custom.KernelSpec {
    const inputs = gdp.specs[0].inputs ++ &[_]custom.InputSlot{mlp.input("meta", .uint32)} ++ gdp.slotInputs("hist");
    const outputs = [_]custom.OutputSlot{
        mlp.output("z", .float32),
        mlp.output("hist_seq", .float32),
        mlp.output("gates", .bfloat16),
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

fn stepTraceFused() custom.KernelSpec {
    return .{
        .name = "sushi_m5_gdp_step_trace_fused",
        .inputs = &.{
            mlp.input("packed_in", .bfloat16),
            mlp.input("filter", .bfloat16),
            mlp.input("hist", .float32),
            mlp.input("state", .float32),
            mlp.input("alog", .float32),
            mlp.input("bias", .float32),
            mlp.input("weight", .bfloat16),
        },
        .outputs = &.{
            mlp.output("out", .bfloat16),
            mlp.output("post", .float32),
            mlp.output("hist_seq", .float32),
            mlp.output("post_hist", .float32),
            mlp.output("z", .float32),
            mlp.output("gates", .bfloat16),
        },
        .params = gdp.specs[3].params,
        .source =
        \\const uint tid = thread_position_in_threadgroup.x;
        \\const uint lane = tid & 31u, sg = tid >> 5u;
        \\const uint sg_stride = threads_per_threadgroup.x >> 5u;
        \\const uint head = threadgroup_position_in_grid.x;
        \\const uint H = uint(HEADS);
        \\const uint stride = H * 176u;
        \\const uint T = uint(packed_in_shape[0]);
        \\threadgroup float4 vec[4][176];
        \\threadgroup float2 values[4][32];
        \\threadgroup float4 dec_beta[4];
        \\for (uint t0 = 0u; t0 < T; t0 += 4u) {
        \\  const uint tb = min(4u, T - t0);
        \\  // Parallel causal conv across all tokens in chunk (6 SIMD groups per token).
        \\  for (uint g_idx = sg; g_idx < tb * 6u; g_idx += sg_stride) {
        \\    const uint dt = g_idx / 6u;
        \\    const uint c_sg = g_idx - dt * 6u;
        \\    const uint c_tid = c_sg * 32u + lane;
        \\    if (c_tid < 176u) {
        \\      const uint t = t0 + dt;
        \\      const uint c = c_tid < 32u ? head * 32u + c_tid
        \\                   : c_tid < 128u ? H * 32u + head * 96u + (c_tid - 32u)
        \\                   : H * 128u + head * 48u + (c_tid - 128u);
        \\      const device bfloat4* p4 = reinterpret_cast<const device bfloat4*>(packed_in);
        \\      const device float4* h4 = reinterpret_cast<const device float4*>(hist);
        \\      const uint p_stride = H * 193u;
        \\      const float4 p0 = int(t) < 3 ? (COLD ? float4(0.f) : h4[size_t(t) * stride + c]) : float4(p4[size_t(t - 3u) * p_stride + c]);
        \\      const float4 p1 = int(t) < 2 ? (COLD ? float4(0.f) : h4[size_t(t + 1u) * stride + c]) : float4(p4[size_t(t - 2u) * p_stride + c]);
        \\      const float4 p2 = int(t) < 1 ? (COLD ? float4(0.f) : h4[size_t(t + 2u) * stride + c]) : float4(p4[size_t(t - 1u) * p_stride + c]);
        \\      const float4 x = float4(p4[size_t(t) * p_stride + c]);
        \\      {
        \\        device float4* hs4 = reinterpret_cast<device float4*>(hist_seq) + size_t(t) * 3u * stride + c;
        \\        hs4[0] = p0;
        \\        hs4[stride] = p1;
        \\        hs4[2u * stride] = p2;
        \\      }
        \\      if (t + 1u == T) {
        \\        device float4* ph4 = reinterpret_cast<device float4*>(post_hist) + c;
        \\        ph4[0] = p1;
        \\        ph4[stride] = p2;
        \\        ph4[2u * stride] = x;
        \\      }
        \\      float4 y;
        \\      if ((reinterpret_cast<size_t>(filter) & 15u) == 0u) {
        \\        const device uint4* fptr = reinterpret_cast<const device uint4*>(filter) + 2u * c;
        \\        const uint4 f0 = fptr[0];
        \\        const uint4 f1 = fptr[1];
        \\        const float4 t_0 = float4(as_type<bfloat4>(f0.xy));
        \\        const float4 t_1 = float4(as_type<bfloat4>(f0.zw));
        \\        const float4 t_2 = float4(as_type<bfloat4>(f1.xy));
        \\        const float4 t_3 = float4(as_type<bfloat4>(f1.zw));
        \\        y = float4(
        \\          fma(x.x, t_0.w, fma(p2.x, t_0.z, fma(p1.x, t_0.y, p0.x * t_0.x))),
        \\          fma(x.y, t_1.w, fma(p2.y, t_1.z, fma(p1.y, t_1.y, p0.y * t_1.x))),
        \\          fma(x.z, t_2.w, fma(p2.z, t_2.z, fma(p1.z, t_2.y, p0.z * t_2.x))),
        \\          fma(x.w, t_3.w, fma(p2.w, t_3.z, fma(p1.w, t_3.y, p0.w * t_3.x))));
        \\      } else {
        \\        const device bfloat4* fbf = reinterpret_cast<const device bfloat4*>(filter) + 4u * c;
        \\        const float4 t_0 = float4(fbf[0]);
        \\        const float4 t_1 = float4(fbf[1]);
        \\        const float4 t_2 = float4(fbf[2]);
        \\        const float4 t_3 = float4(fbf[3]);
        \\        y = float4(
        \\          fma(x.x, t_0.w, fma(p2.x, t_0.z, fma(p1.x, t_0.y, p0.x * t_0.x))),
        \\          fma(x.y, t_1.w, fma(p2.y, t_1.z, fma(p1.y, t_1.y, p0.y * t_1.x))),
        \\          fma(x.z, t_2.w, fma(p2.z, t_2.z, fma(p1.z, t_2.y, p0.z * t_2.x))),
        \\          fma(x.w, t_3.w, fma(p2.w, t_3.z, fma(p1.w, t_3.y, p0.w * t_3.x))));
        \\      }
        \\      y *= 1.f / (1.f + metal::precise::exp(-y));
        \\      if (c_sg < 4u)
        \\        y *= (c_sg == 0u ? 0.08838834764831845f : 1.f) * metal::precise::rsqrt(simd_sum(dot(y, y)) + 1.e-6f);
        \\      vec[dt][c_tid] = y;
        \\      reinterpret_cast<device float4*>(z)[size_t(t) * stride + c] = y;
        \\    }
        \\  }
        \\  // Compute decay/betas and mirror packed gates slice for Replay.
        \\  if (sg == sg_stride - 1u && lane < tb) {
        \\    const uint t = t0 + lane;
        \\    const size_t p_row = size_t(t) * size_t(H) * 772u;
        \\    const float x_d = float(packed_in[p_row + size_t(H) * 768u + head]) + bias[head];
        \\    float g = -metal::precise::exp(alog[head]) * (x_d > 20.f ? x_d : metal::precise::log(1.f + metal::precise::exp(x_d)));
        \\    if (BOUNDED) g = max(g, as_type<float>(LOWER));
        \\    const size_t b_base = p_row + size_t(H) * 769u + head * 3u;
        \\    dec_beta[lane] = float4(
        \\      metal::precise::exp(g),
        \\      1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 0u]))),
        \\      1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 1u]))),
        \\      1.f / (1.f + metal::precise::exp(-float(packed_in[b_base + 2u]))));
        \\    *reinterpret_cast<device bfloat4*>(gates + size_t(t) * size_t(H) * 4u + head * 4u) =
        \\      *reinterpret_cast<const device bfloat4*>(packed_in + p_row + size_t(H) * 768u + head * 4u);
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  for (uint idx = sg; idx < 32u; idx += sg_stride) {
        \\    const uint row0 = 2u * idx, i0 = head * 64u + row0, i1 = i0 + 1u;
        \\    const device float4* src4 = reinterpret_cast<const device float4*>(t0 == 0u ? state : post);
        \\    float4 s0 = (t0 == 0u && COLD) ? float4(0.f) : src4[size_t(i0) * 32u + lane];
        \\    float4 s1 = (t0 == 0u && COLD) ? float4(0.f) : src4[size_t(i1) * 32u + lane];
        \\    const uint v_slot = row0 >> 2u;
        \\    const uint c0 = row0 & 3u, c1 = c0 + 1u;
        \\    for (uint dt = 0u; dt < tb; ++dt) {
        \\      const float4 db = dec_beta[dt];
        \\      s0 *= db.x;
        \\      s1 *= db.x;
        \\      #pragma clang loop unroll(full)
        \\      for (uint h = 0u; h < 3u; ++h) {
        \\        const float4 key = vec[dt][32u + 32u * h + lane];
        \\        const float4 vv = vec[dt][128u + 16u * h + v_slot];
        \\        const float bh = h == 0u ? db.y : (h == 1u ? db.z : db.w);
        \\        const float d0 = (vv[c0] - simd_sum(dot(s0, key))) * bh;
        \\        const float d1 = (vv[c1] - simd_sum(dot(s1, key))) * bh;
        \\        s0 = fma(key, float4(d0), s0);
        \\        s1 = fma(key, float4(d1), s1);
        \\      }
        \\      const float4 qv = vec[dt][lane];
        \\      const float2 pair = float2(simd_sum(dot(s0, qv)), simd_sum(dot(s1, qv)));
        \\      if (!lane) values[dt][idx] = pair;
        \\    }
        \\    device float4* post4 = reinterpret_cast<device float4*>(post);
        \\    post4[size_t(i0) * 32u + lane] = s0;
        \\    post4[size_t(i1) * 32u + lane] = s1;
        \\  }
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  if (sg < tb) {
        \\    const uint t = t0 + sg;
        \\    const uint c = head * 32u + lane;
        \\    const size_t i = size_t(t) * size_t(H) * 32u + c;
        \\    const size_t off = (size_t(t) * 386u + 352u) * size_t(H) + c;
        \\    const device bfloat16_t* wo_gate = packed_in;
        \\    float2 y = values[sg][lane];
        ++ "\n" ++ gdp.gate_body ++ "\n" ++
            \\  }
            \\  if (t0 + 4u < T) threadgroup_barrier(mem_flags::mem_threadgroup);
            \\}
        ,
    };
}

fn stepTraceBatch() custom.KernelSpec {
    const inputs = gdp.specs[1].inputs ++ &[_]custom.InputSlot{mlp.input("meta", .uint32)} ++ gdp.slotInputs("state");
    const outputs = gdp.slotOutputs("post") ++ &[_]custom.OutputSlot{mlp.output("result", .float32)};
    return .{
        .name = "sushi_mistral5_gdp_step_trace_batch",
        .inputs = inputs,
        .outputs = outputs,
        .params = gdp.specs[1].params[0..1] ++ gdp.specs[1].params[2..],
        .source = stepTraceSource(true),
    };
}

const max_rows = @import("mistral5_mtp.zig").max_rows;

fn traceShape(t: c_int, heads: c_int) !struct { state: [3]c_int, hist: [3]c_int } {
    if (t < 1 or t > max_rows) return error.TensorShape;
    const g = gdp.Geometry.init(@intCast(heads));
    return .{ .state = .{ heads, gdp.dv, gdp.dk }, .hist = .{ t, 3, @intCast(g.channels) } };
}

/// Each BF16 projection must have contiguous rows.
/// Derives head count dynamically from `cache.state` (24 for Nano, 40 for Flash).
/// The caller owns the history trace even if a subsequent step fails.
pub fn applySeparateTrace(cache: *gdp.Cache, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, hold: *Replay, out_hist_seq: *Arr) !Arr {
    return apply(cache, false, q, k, v, wo_gate, decay, beta, p, opts, hold, out_hist_seq);
}

pub fn applyPackedTrace(cache: *gdp.Cache, packed_in: Arr, p: gdp.Params, opts: gdp.Options, hold: *Replay, out_hist_seq: *Arr) !Arr {
    return apply(cache, true, packed_in, packed_in, packed_in, packed_in, packed_in, packed_in, p, opts, hold, out_hist_seq);
}

/// Batched speculative GDP verify for multiple distinct caches that share the same row width `rows`.
/// Processes up to `wave = 8` slots per kernel launch, collapsing conv_trace, step_trace, gate, and
/// packed-gate copy dispatches across slots while preserving exact per-slot `Replay` semantics.
pub fn applyPackedTraceBatch(caches: []const *gdp.Cache, packed_in: Arr, rows: c_int, p: gdp.Params, opts: gdp.Options, holds: []Replay, out_hist_seqs: []Arr) !Arr {
    return applyBatch(caches, true, rows, packed_in, packed_in, packed_in, packed_in, packed_in, packed_in, p, opts, holds, out_hist_seqs);
}

pub fn applySeparateTraceBatch(caches: []const *gdp.Cache, rows: c_int, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, holds: []Replay, out_hist_seqs: []Arr) !Arr {
    return applyBatch(caches, false, rows, q, k, v, wo_gate, decay, beta, p, opts, holds, out_hist_seqs);
}

fn batchMeta(base_row: usize, cold_mask: u32, rows: c_int) [3]u32 {
    return .{ @intCast(base_row), cold_mask, @intCast(rows) };
}

fn applyBatch(
    caches: []const *gdp.Cache,
    is_packed: bool,
    rows: c_int,
    q: Arr,
    k: Arr,
    v: Arr,
    wo_gate: Arr,
    decay: Arr,
    beta: Arr,
    p: gdp.Params,
    opts: gdp.Options,
    holds: []Replay,
    out_hist_seqs: []Arr,
) !Arr {
    if (caches.len == 0 or caches.len != holds.len or caches.len != out_hist_seqs.len) return error.TensorShape;
    for (holds, out_hist_seqs) |h, hs| std.debug.assert(hs.ctx == null and h.post.ctx == null);
    const dims = try gdp.validate(caches[0], is_packed, q, k, v, wo_gate, decay, beta, p, opts);
    const total_rows = dims.rows;
    const n_heads = dims.n_heads;
    const ch = dims.ch;
    const out_dim = dims.out_dim;
    const slot_shape = try traceShape(rows, n_heads);
    if (total_rows != @as(c_int, @intCast(caches.len)) * rows) return error.TensorShape;
    try gdp.checkCaches(caches[1..], dims);

    var assigned: usize = 0;
    errdefer for (holds[0..assigned], out_hist_seqs[0..assigned]) |*h, *hs| {
        h.deinit();
        api.free(hs.*);
        hs.* = api.none;
    };

    const z_all = try gdp.fresh(&.{ total_rows, ch });
    defer api.free(z_all);
    const y_all = try gdp.fresh(&.{ total_rows, out_dim });
    defer api.free(y_all);

    var base: usize = 0;
    while (base < caches.len) : (base += wave) {
        const slots = caches[base..][0..@min(wave, caches.len - base)];
        const count: c_int = @intCast(slots.len);
        const wave_rows: c_int = count * rows;
        const hist_all = try gdp.fresh(&.{ count * rows, 3, ch });
        defer api.free(hist_all);
        const gates_all = if (is_packed)
            api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ wave_rows, 4 * n_heads }))
        else
            api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{1}));
        defer api.free(gates_all);

        var posts: [wave]Arr = @splat(api.none);
        var posts_owned: usize = 0;
        errdefer for (posts[0..posts_owned]) |post| api.free(post);
        var post_hists: [wave]Arr = @splat(api.none);
        var post_hists_owned: usize = 0;
        errdefer for (post_hists[0..post_hists_owned]) |ph| api.free(ph);
        for (0..slots.len) |s| {
            posts[s] = try gdp.fresh(&slot_shape.state);
            posts_owned = s + 1;
            post_hists[s] = try gdp.fresh(&.{ 3, ch });
            post_hists_owned = s + 1;
        }
        for (slots.len..wave) |s| {
            posts[s] = posts[slots.len - 1];
            post_hists[s] = post_hists[slots.len - 1];
        }

        var conv: api.KernelConfig = .{ .grid = .{ @divExact(ch, 4), count, 1 }, .group = .{ 32, 1, 1 } };
        var step: api.KernelConfig = .{ .grid = .{ out_dim * 32, count, 1 }, .group = .{ 256, 1, 1 } };
        var conv_ins: [5 + wave]Arr = undefined;
        conv_ins[0] = q;
        conv_ins[1] = k;
        conv_ins[2] = v;
        conv_ins[3] = p.conv;
        var step_ins: [6 + wave]Arr = undefined;
        step_ins[0] = z_all;
        step_ins[1] = if (is_packed) gates_all else decay;
        step_ins[2] = if (is_packed) gates_all else beta;
        step_ins[3] = p.a_log;
        step_ins[4] = p.dt_bias;
        var step_outs: [wave + 1]Arr = undefined;
        var mask: u32 = 0;
        for (0..wave) |s| {
            const slot = slots[@min(s, slots.len - 1)];
            if (s < slots.len and slot.cold) mask |= @as(u32, 1) << @intCast(s);
            conv_ins[5 + s] = slot.hist;
            step_ins[6 + s] = slot.state;
            step_outs[s] = posts[s];
            try step.addOutput(&slot_shape.state, .float32);
        }
        step_outs[wave] = y_all;
        const meta_vals = batchMeta(base * @as(usize, @intCast(rows)), mask, rows);
        const meta = try api.newData(&meta_vals, &.{3}, .uint32);
        defer api.free(meta);
        conv_ins[4] = meta;
        step_ins[5] = meta;

        try conv.addOutput(&.{ total_rows, ch }, .float32);
        try conv.addOutput(&.{ count * rows, 3, ch }, .float32);
        try conv.addOutput(if (is_packed) &.{ wave_rows, 4 * n_heads } else &.{1}, .bfloat16);
        var conv_outs: [3 + wave]Arr = undefined;
        conv_outs[0] = z_all;
        conv_outs[1] = hist_all;
        conv_outs[2] = gates_all;
        for (0..wave) |s| {
            conv_outs[3 + s] = post_hists[s];
            try conv.addOutput(&.{ 3, ch }, .float32);
        }
        try gdp.addConvTemplates(&conv, n_heads, null, is_packed);
        try api.launchInPlace(try mlp.kernel(specs[2]), &conv_ins, &conv, &conv_outs);

        try step.addOutput(&.{ total_rows, out_dim }, .float32);
        try gdp.addStepTemplates(&step, n_heads, null, opts.lower_bound, is_packed);
        try api.launchInPlace(try mlp.kernel(specs[3]), &step_ins, &step, &step_outs);

        const base_row: c_int = @intCast(base * @as(usize, @intCast(rows)));
        for (0..slots.len) |s| {
            const si: c_int = @intCast(s);
            const z_start = base_row + si * rows;
            var saved: Replay = .{ .is_packed = is_packed, .lower_bound = opts.lower_bound };
            errdefer saved.deinit();
            saved.post = posts[s];
            posts[s] = api.none;
            saved.post_hist = post_hists[s];
            post_hists[s] = api.none;
            if (is_packed) {
                saved.decay = try api.slice(gates_all, &.{ si * rows, 0 }, &.{ (si + 1) * rows, 4 * n_heads }, &.{ 1, 1 });
            } else {
                saved.decay = try api.slice(decay, &.{ z_start, 0 }, &.{ z_start + rows, n_heads }, &.{ 1, 1 });
                saved.beta = try api.slice(beta, &.{ z_start, 0 }, &.{ z_start + rows, gdp.updates * n_heads }, &.{ 1, 1 });
            }
            saved.alog = try api.retain(p.a_log);
            saved.bias = try api.retain(p.dt_bias);
            const hs_start = si * rows;
            out_hist_seqs[base + s] = try api.slice(hist_all, &.{ hs_start, 0, 0 }, &.{ hs_start + rows, 3, ch }, &.{ 1, 1, 1 });
            holds[base + s] = saved;
            assigned = base + s + 1;
        }
        posts_owned = 0;
        post_hists_owned = 0;
    }
    // Earlier slices would force a full copy on each subsequent in-place wave.
    for (holds, 0..) |*saved, i| {
        const start = @as(c_int, @intCast(i)) * rows;
        saved.z = try api.slice(z_all, &.{ start, 0 }, &.{ start + rows, ch }, &.{ 1, 1 });
    }
    return gdp.applyGate(y_all, wo_gate, p.o_norm, total_rows, n_heads, is_packed, opts);
}

fn convConfig(ch: c_int) api.KernelConfig {
    // One SIMD group normalizes a full 128-channel Q/K vector.
    return .{ .grid = .{ @divExact(ch, 4), 1, 1 }, .group = .{ 32, 1, 1 } };
}

fn stepConfig(out_dim: c_int) api.KernelConfig {
    return .{ .grid = .{ out_dim * 32, 1, 1 }, .group = .{ 256, 1, 1 } };
}

fn apply(cache: *gdp.Cache, is_packed: bool, q: Arr, k: Arr, v: Arr, wo_gate: Arr, decay: Arr, beta: Arr, p: gdp.Params, opts: gdp.Options, hold: *Replay, out_hist_seq: *Arr) !Arr {
    std.debug.assert(out_hist_seq.ctx == null and hold.post.ctx == null);
    const dims = try gdp.validate(cache, is_packed, q, k, v, wo_gate, decay, beta, p, opts);
    const rows = dims.rows;
    const n_heads = dims.n_heads;
    const ch = dims.ch;
    const out_dim = dims.out_dim;
    const shape = try traceShape(rows, n_heads);
    var saved: Replay = .{ .is_packed = is_packed, .lower_bound = opts.lower_bound };
    errdefer saved.deinit();
    saved.post = try gdp.fresh(&shape.state);
    saved.post_hist = try gdp.fresh(&.{ 3, ch });
    const hist_seq = try gdp.fresh(&shape.hist);
    errdefer if (out_hist_seq.ctx == null) api.free(hist_seq);
    saved.z = try gdp.fresh(&.{ rows, ch });
    if (is_packed and rows <= 8) {
        const out = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ rows, out_dim }));
        errdefer api.free(out);
        saved.decay = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, &.{ rows, 4 * n_heads }));
        saved.alog = try api.retain(p.a_log);
        saved.bias = try api.retain(p.dt_bias);
        var cfg: api.KernelConfig = .{ .grid = .{ n_heads * 1024, 1, 1 }, .group = .{ 1024, 1, 1 } };
        try cfg.addOutput(&.{ rows, out_dim }, .bfloat16);
        try cfg.addOutput(&shape.state, .float32);
        try cfg.addOutput(&shape.hist, .float32);
        try cfg.addOutput(&.{ 3, ch }, .float32);
        try cfg.addOutput(&.{ rows, ch }, .float32);
        try cfg.addOutput(&.{ rows, 4 * n_heads }, .bfloat16);
        try gdp.addStepTemplates(&cfg, n_heads, cache.cold, opts.lower_bound, null);
        try cfg.addTemplate("BEFORE", .{ .boolean = opts.norm_before_gate });
        try cfg.addTemplate("EPS", .{ .int = @bitCast(opts.eps) });
        const kf = try mlp.kernel(specs[4]);
        var threads: c_int = 1024;
        while (true) {
            cfg.grid = .{ n_heads * threads, 1, 1 };
            cfg.group = .{ threads, 1, 1 };
            api.launchInPlace(kf, &.{ q, p.conv, cache.hist, cache.state, p.a_log, p.dt_bias, p.o_norm }, &cfg, &.{ out, saved.post, hist_seq, saved.post_hist, saved.z, saved.decay }) catch |err| {
                if (err != error.ThreadGroupTooLarge or threads == 256) return err;
                threads = @divExact(threads, 2);
                continue;
            };
            break;
        }
        out_hist_seq.* = hist_seq;
        hold.* = saved;
        return out;
    }
    const y = try gdp.fresh(&.{ rows, out_dim });
    defer api.free(y);
    var conv = convConfig(ch);
    try conv.addOutput(&.{ 3, ch }, .float32);
    try conv.addOutput(&.{ rows, ch }, .float32);
    try conv.addOutput(&shape.hist, .float32);
    try conv.addOutput(&.{ 3, ch }, .float32);
    try gdp.addConvTemplates(&conv, n_heads, cache.cold, is_packed);
    try api.launchInPlace(try mlp.kernel(specs[0]), &.{ q, k, v, p.conv }, &conv, &.{ cache.hist, saved.z, hist_seq, saved.post_hist });
    out_hist_seq.* = hist_seq;

    if (is_packed) {
        const gates = try api.slice(q, &.{ 0, 768 * n_heads }, &.{ rows, 772 * n_heads }, &.{ 1, 1 });
        defer api.free(gates);
        saved.decay = try api.copyOwned(gates);
    } else {
        saved.decay = try api.retain(decay);
        saved.beta = try api.retain(beta);
    }
    saved.alog = try api.retain(p.a_log);
    saved.bias = try api.retain(p.dt_bias);
    try saved.run(cache, saved.z, y);
    const result = try gdp.applyGate(y, wo_gate, p.o_norm, rows, n_heads, is_packed, opts);
    hold.* = saved;
    return result;
}

pub const Replay = struct {
    post: Arr = api.none,
    post_hist: Arr = api.none,
    z: Arr = api.none,
    decay: Arr = api.none,
    beta: Arr = api.none,
    alog: Arr = api.none,
    bias: Arr = api.none,
    is_packed: bool = false,
    lower_bound: ?f32 = null,

    pub fn deinit(self: *Replay) void {
        for ([_]Arr{ self.post, self.post_hist, self.z, self.decay, self.beta, self.alog, self.bias }) |a| api.free(a);
        self.* = .{};
    }

    fn run(self: *const Replay, cache: *gdp.Cache, z: Arr, y: Arr) !void {
        const heads = api.getShape(cache.state)[0];
        var step = stepConfig(heads * gdp.dv);
        try step.addOutput(api.getShape(cache.state), .float32);
        try step.addOutput(api.getShape(y), .float32);
        try step.addOutput(api.getShape(self.post), .float32);
        try gdp.addStepTemplates(&step, heads, cache.cold, self.lower_bound, self.is_packed);
        const beta = if (self.is_packed) self.decay else self.beta;
        try api.launchInPlace(try mlp.kernel(specs[1]), &.{ z, self.decay, beta, self.alog, self.bias }, &step, &.{ cache.state, y, self.post });
    }

    pub fn commit(self: *Replay, cache: *gdp.Cache, kept: usize, total: usize) !void {
        if (self.post.ctx == null or api.getShape(self.z)[0] != total or kept == 0 or kept > total) return error.TensorShape;
        if (kept == total) {
            std.mem.swap(Arr, &cache.state, &self.post);
            if (self.post_hist.ctx != null) std.mem.swap(Arr, &cache.hist, &self.post_hist);
        } else {
            const prefix = try api.slice(self.z, &.{ 0, 0 }, &.{ @intCast(kept), api.getShape(self.z)[1] }, &.{ 1, 1 });
            defer api.free(prefix);
            // The replay branch never writes the result slot.
            const unused = try gdp.fresh(&.{1});
            defer api.free(unused);
            try self.run(cache, prefix, unused);
        }
        cache.cold = false;
    }
};

pub fn checkTraceShapes() !void {
    for ([_]c_int{ 24, 40 }) |heads| {
        const conv = convConfig(heads * 704);
        const step = stepConfig(heads * gdp.dv);
        try std.testing.expectEqual(32, conv.group[0]);
        try std.testing.expectEqual(256, step.group[0]);
        try std.testing.expectEqual(heads * 704, conv.grid[0] * 4);
        try std.testing.expectEqual(heads * gdp.dv * 32, step.grid[0]);
        for (1..max_rows + 1) |n| {
            const t: c_int = @intCast(n);
            const shape = try traceShape(t, heads);
            try std.testing.expectEqualSlices(c_int, &.{ heads, 64, 128 }, &shape.state);
            try std.testing.expectEqualSlices(c_int, &.{ t, 3, heads * 704 }, &shape.hist);
        }
    }
    try expectError(error.TensorShape, traceShape(max_rows + 1, 24));
    try expectError(error.TensorShape, traceShape(0, 40));
    try std.testing.expectEqual(@as(usize, 5), specs.len);
    try std.testing.expectEqualStrings("sushi_m5_gdp_step_trace_fused", specs[4].name);
    try std.testing.expectEqual(@as(usize, 7), specs[4].inputs.len);
    try std.testing.expectEqual(@as(usize, 6), specs[4].outputs.len);
    const conv_b = specs[2];
    const step_b = specs[3];
    try std.testing.expectEqualStrings("sushi_mistral5_gdp_conv_trace_batch", conv_b.name);
    try std.testing.expectEqualStrings("sushi_mistral5_gdp_step_trace_batch", step_b.name);
    try std.testing.expectEqual(@as(usize, 4), specs[0].outputs.len);
    try std.testing.expectEqual(@as(usize, 5 + wave), conv_b.inputs.len);
    try std.testing.expectEqual(@as(usize, 3 + wave), conv_b.outputs.len);
    try std.testing.expectEqual(@as(usize, 6 + wave), step_b.inputs.len);
    try std.testing.expectEqual(@as(usize, wave + 1), step_b.outputs.len);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0b1010, 4 }, &batchMeta(0, 0b1010, 4));
    try std.testing.expectEqualSlices(u32, &.{ 32, 0b0001, 4 }, &batchMeta(32, 0b0001, 4));
    for ([_]c_int{ 24, 40 }) |heads| {
        const g = gdp.Geometry.init(@intCast(heads));
        try std.testing.expect(convConfig(@intCast(g.channels)).grid[0] >= heads);
        try std.testing.expectEqual(@as(c_int, 256), stepConfig(@intCast(g.output_dim)).group[0]);
    }
}

pub fn checkCpuPrefixes() !void {
    const Head = struct {
        state: [gdp.dv][gdp.dk]f32 = @splat(@splat(0.125)),
        hist: [3]f32 = .{ 1, -2, 3 },

        fn project(self: *@This(), id: u32) f32 {
            return gdp.convCpu(&self.hist, @floatFromInt(id), .{ 0.25, -0.5, 0.125, 1 });
        }

        fn step(self: *@This(), z: f32) void {
            const q: [gdp.dk]f32 = @splat(0.01);
            const k: [3][gdp.dk]f32 = @splat(@splat(0.03));
            const values: [3][gdp.dv]f32 = @splat(@splat(z));
            _ = gdp.stepCpu(&self.state, &q, &k, &values, 0.9, .{ 0.2, 0.5, 0.8 });
        }
    };
    const ids = [_]u32{ 2, 7, 1, 4, 6, 3, 5, 8 };
    var z: [ids.len]f32 = undefined;
    var hist: [ids.len + 1][3]f32 = undefined;
    const live: Head = .{};
    var post = live;
    hist[0] = live.hist;
    for (ids, &z, hist[1..]) |id, *saved, *checkpoint| {
        saved.* = post.project(id);
        post.step(saved.*);
        checkpoint.* = post.hist;
    }
    var reference = live;
    for (0..ids.len + 1) |kept| {
        var committed = live;
        if (kept == ids.len) {
            committed.state = post.state;
        } else {
            for (z[0..kept]) |saved| committed.step(saved);
        }
        committed.hist = hist[kept];
        try std.testing.expectEqualDeep(reference, committed);
        if (kept < ids.len) reference.step(reference.project(ids[kept]));
    }
}
