//! Three FP32 residual streams per row. Read mix rounds to BF16 before RMSNorm
//! (matching `wide_residual.py` and `_all_reduce_wide_residual_cutedsl.py`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const custom = @import("../tensor/metallib_custom.zig");
const Arr = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const kernel = mlp.kernel;

pub const max_dim: c_int = 8192;

pub const fused_write_read_enabled = true;

pub const PendingWrite = struct {
    update: Arr,
    extra: ?Arr = null,
    wr: Arr,
    ret: Arr,

    pub fn deinit(self: *PendingWrite) void {
        api.free(self.update);
        if (self.extra) |e| api.free(e);
    }
};

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

/// One row, stream-major.
pub fn writeCpu(x: []f32, update: []const f32, extra: ?[]const f32, write_logits: [3]f32, retention: [3]f32) void {
    writeCpuWithForget(x, update, extra, write_logits, retention, 0.1);
}

pub fn writeCpuWithForget(x: []f32, update: []const f32, extra: ?[]const f32, write_logits: [3]f32, retention: [3]f32, max_forget: f32) void {
    const d = update.len;
    std.debug.assert(x.len == 3 * d and (extra == null or extra.?.len == d));
    for (write_logits, retention, 0..) |w, r, s| {
        const keep = @mulAdd(f32, -max_forget, sigmoid(-r), 1);
        for (x[s * d ..][0..d], update, 0..) |*v, u, i| {
            const sum = u + if (extra) |e| e[i] else 0;
            v.* = @mulAdd(f32, sum, 2 * sigmoid(w), v.* * keep);
        }
    }
}

pub fn readCpu(x: []const f32, logits: [3]f32, weight: []const f32, eps: f32, out: []f32) void {
    const d = out.len;
    std.debug.assert(d > 0 and x.len == 3 * d and weight.len == d);
    @memset(out, 0);
    for (logits, 0..) |l, s| {
        const gate = sigmoid(l);
        for (x[s * d ..][0..d], out) |v, *m| m.* = @mulAdd(f32, gate, v, m.*);
    }
    var ss: f32 = 0;
    for (out) |*v| {
        v.* = mlp.bf(v.*);
        ss += v.* * v.*;
    }
    const inv = 1 / @sqrt(ss / @as(f32, @floatFromInt(d)) + eps);
    for (out, weight) |*v, w| v.* = mlp.bf(v.* * inv * mlp.bf(w));
}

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
    \\const uint threads = ((D & 3) == 0) ? (D <= 1024 ? 256u : (D <= 2048 ? 512u : 768u)) : (D > 4096 ? 512u : 256u);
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
    \\  if (d4_u <= threads) {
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
    \\  const size_t u_base4 = row * size_t(d4_u);
    \\  const size_t row_base4 = (3u * row) * size_t(d4_u);
    \\  if (d4_u <= threads) {
    \\    bfloat4 mx0 = bfloat4(bfloat16_t(0.f)), my0 = bfloat4(bfloat16_t(0.f));
    \\    if (tid < d4_u) {
    \\      float4 u = float4(u4[u_base4 + tid]);
    \\      if (EXTRA) u += float4(e4[u_base4 + tid]);
    \\      const size_t col = row_base4 + tid;
    \\      float4 v = fma(u, float4(w0), s4[col] * float4(r0));
    \\      s4[col] = v;
    \\      float4 mx = fma(float4(g[0].x), v, float4(0.f));
    \\      float4 my = DUAL ? fma(float4(g[0].y), v, float4(0.f)) : float4(0.f);
    \\      v = fma(u, float4(w1), s4[col + d4_u] * float4(r1));
    \\      s4[col + d4_u] = v;
    \\      mx = fma(float4(g[1].x), v, mx);
    \\      if (DUAL) my = fma(float4(g[1].y), v, my);
    \\      v = fma(u, float4(w2), s4[col + 2u * size_t(d4_u)] * float4(r2));
    \\      s4[col + 2u * size_t(d4_u)] = v;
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
    \\      device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);
    \\      const size_t out_row = row * size_t(d4_u);
    \\      float4 wt0 = float4(reinterpret_cast<const device bfloat4*>(weight)[tid]);
    \\      bfloat4 x = bfloat4(float4(mx0)*inv.x*wt0);
    \\      if (extra0) {
    \\        out4[out_row + tid] = x;
    \\        out4[(row + slot_extra0 * n_rows) * size_t(d4_u) + tid] = rotate_bf16(x, tid*4, lane);
    \\      } else out4[out_row + tid] = ROTATE0 ? rotate_bf16(x, tid*4, lane) : x;
    \\      if (DUAL) {
    \\        const size_t out_row2 = (row + n_rows) * size_t(d4_u);
    \\        float4 wt1 = float4(reinterpret_cast<const device bfloat4*>(weight2)[tid]);
    \\        bfloat4 y = bfloat4(float4(my0)*inv.y*wt1);
    \\        if (extra1) {
    \\          out4[out_row2 + tid] = y;
    \\          out4[(row + slot_extra1 * n_rows) * size_t(d4_u) + tid] = rotate_bf16(y, tid*4, lane);
    \\        } else out4[out_row2 + tid] = ROTATE1 ? rotate_bf16(y, tid*4, lane) : y;
    \\      }
    \\    }
    \\    return;
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint j=0; j<3; ++j) {
    \\    uint i = tid + j*threads;
    \\    if (i >= d4_u) continue;
    \\    float4 u = float4(u4[u_base4 + i]);
    \\    if (EXTRA) u += float4(e4[u_base4 + i]);
    \\    const size_t col = row_base4 + i;
    \\    float4 v = fma(u, float4(w0), s4[col] * float4(r0));
    \\    s4[col] = v;
    \\    float4 mx = fma(float4(g[0].x), v, float4(0.f));
    \\    float4 my = DUAL ? fma(float4(g[0].y), v, float4(0.f)) : float4(0.f);
    \\    v = fma(u, float4(w1), s4[col + d4_u] * float4(r1));
    \\    s4[col + d4_u] = v;
    \\    mx = fma(float4(g[1].x), v, mx);
    \\    if (DUAL) my = fma(float4(g[1].y), v, my);
    \\    v = fma(u, float4(w2), s4[col + 2u * size_t(d4_u)] * float4(r2));
    \\    s4[col + 2u * size_t(d4_u)] = v;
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
    \\    uint i = tid + j*threads;
    \\    if (i >= uint(D)) continue;
    \\    float u = float(update[row*d+i]);
    \\    if (EXTRA) u += float(extra[row*d+i]);
    \\    float2 m = float2(0.f);
    \\    for (uint s=0; s<3; ++s) {
    \\      const size_t idx = (3*row+s)*d+i;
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
    \\  const uint d4_u = uint(d4);
    \\  const size_t out_row = row * size_t(d4_u);
    \\  const size_t out_row2 = DUAL ? (row + n_rows) * size_t(d4_u) : 0u;
    \\  const size_t out_row_e0 = extra0 ? (row + slot_extra0 * n_rows) * size_t(d4_u) : 0u;
    \\  const size_t out_row_e1 = extra1 ? (row + slot_extra1 * n_rows) * size_t(d4_u) : 0u;
    \\  #pragma clang loop unroll(full)
    \\  for (uint j=0; j<3; ++j) {
    \\    uint i = tid + j*threads;
    \\    if (i >= d4_u) continue;
    \\    float4 wt = float4(reinterpret_cast<const device bfloat4*>(weight)[i]);
    \\    bfloat4 x = bfloat4(float4(mixed_x[j])*inv.x*wt);
    \\    if (extra0) {
    \\      out4[out_row + i] = x;
    \\      out4[out_row_e0 + i] = rotate_bf16(x, i*4, lane);
    \\    } else out4[out_row + i] = ROTATE0 ? rotate_bf16(x, i*4, lane) : x;
    \\    if (DUAL) {
    \\      float4 wt2 = float4(reinterpret_cast<const device bfloat4*>(weight2)[i]);
    \\      bfloat4 y = bfloat4(float4(mixed_y[j])*inv.y*wt2);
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

fn shape(x: Arr) ![2]c_int {
    const sh = api.getShape(x);
    if (sh.len != 2 or sh[0] <= 0 or sh[1] <= 0 or sh[1] > 3 * max_dim or sh[0] > std.math.maxInt(c_int) / 768 or api.dtype(x) != .float32 or @rem(sh[1], 3) != 0 or api.size(x) > std.math.maxInt(c_int)) return error.TensorShape;
    return .{ sh[0], @divExact(sh[1], 3) };
}

fn writeConfig(rows: c_int, d: c_int) api.KernelConfig {
    const n = rows * (if (@rem(d, 4) == 0) @divExact(d, 4) else d);
    const max_tg: c_int = if (rows <= 2) 32 else if (rows <= 8) 64 else 256;
    return .{ .grid = .{ n, 1, 1 }, .group = .{ @min(max_tg, n), 1, 1 } };
}

fn readThreads(d: c_int) c_int {
    if (@rem(d, 4) != 0) return if (d > 4096) 512 else 256;
    const d4 = @divExact(d, 4);
    if (d4 <= 256) return 256;
    if (d4 <= 512) return 512;
    return 768;
}

fn readConfig(rows: c_int, d: c_int) api.KernelConfig {
    const threads = readThreads(d);
    return .{ .grid = .{ rows * threads, 1, 1 }, .group = .{ threads, 1, 1 } };
}

/// Mutates [rows,3*dim] streams with default max_forget = 0.1. Both update tensors are BF16.
pub fn write(streams: Arr, update: Arr, extra: ?Arr, wr: Arr, ret: Arr) !void {
    return writeWithForget(streams, update, extra, wr, ret, 0.1);
}

pub fn writeWithForget(streams: Arr, update: Arr, extra: ?Arr, wr: Arr, ret: Arr, max_forget: f32) !void {
    if (!(max_forget >= 0 and max_forget <= 1) or !std.math.isFinite(max_forget)) return error.TensorShape;
    const rows, const d = try shape(streams);
    try mlp.check(update, .bfloat16, &.{ rows, d });
    if (extra) |e| try mlp.check(e, .bfloat16, &.{ rows, d });
    try mlp.check(wr, .float32, &.{3});
    try mlp.check(ret, .float32, &.{3});
    var cfg = writeConfig(rows, d);
    try cfg.addOutput(&.{ rows, 3 * d }, .float32);
    try cfg.addTemplate("D", .{ .int = d });
    try cfg.addTemplate("MAX_FORGET", .{ .int = @bitCast(max_forget) });
    try cfg.addTemplate("EXTRA", .{ .boolean = extra != null });
    try api.launchInPlace(try kernel(specs[0]), &.{ update, extra orelse update, wr, ret }, &cfg, &.{streams});
}

pub const Read = struct { logits: Arr, weight: Arr, eps: f32 };

/// Single/final read returns [rows,dim]. Dual returns [2,rows,dim] in mixer,shortcut order.
pub fn read(streams: Arr, first: Read, shortcut: ?Read) !Arr {
    return readRotated(streams, first, shortcut, false, false);
}

pub fn readRotated(streams: Arr, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool) !Arr {
    return readImpl(streams, first, shortcut, rotate_first, rotate_second, 0, false);
}

/// Bit 0 of `rot_extra` appends H128-rotated `first` after the plain output(s);
/// bit 1 (requires `shortcut != null`) appends H128-rotated `shortcut`.
pub fn readWithExtra(streams: Arr, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool, rot_extra: i32) !Arr {
    return readImpl(streams, first, shortcut, rotate_first, rotate_second, rot_extra, false);
}

pub fn readQuantized(streams: Arr, first: Read) !mlp.fast6.QuantizedActivation {
    return readImpl(streams, first, null, true, false, 0, true);
}

fn validateReadArgs(streams: Arr, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool, rot_extra: i32) !struct { rows: c_int, d: c_int, n_out: c_int, second: Read } {
    const rows, const d = try shape(streams);
    if (rot_extra < 0 or rot_extra > 3) return error.TensorShape;
    if ((rot_extra & 1) != 0 and rotate_first) return error.TensorShape;
    if ((rot_extra & 2) != 0 and (shortcut == null or rotate_second)) return error.TensorShape;
    if ((rotate_first or rotate_second or rot_extra != 0) and @rem(d, 128) != 0) return error.TensorShape;
    if (rotate_second and shortcut == null) return error.TensorShape;
    const second = shortcut orelse first;
    for ([_]Read{ first, second }) |r| {
        try mlp.check(r.logits, .float32, &.{3});
        try mlp.check(r.weight, .bfloat16, &.{d});
        if (!(r.eps > 0)) return error.TensorShape;
    }
    const n_out: c_int = (if (shortcut != null) @as(c_int, 2) else 1) +
        @as(c_int, @intFromBool((rot_extra & 1) != 0)) +
        @as(c_int, @intFromBool((rot_extra & 2) != 0));
    return .{ .rows = rows, .d = d, .n_out = n_out, .second = second };
}

fn readImpl(streams: Arr, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool, rot_extra: i32, comptime quant: bool) !(if (quant) mlp.fast6.QuantizedActivation else Arr) {
    if (quant and rot_extra != 0) return error.TensorShape;
    const v = try validateReadArgs(streams, first, shortcut, rotate_first, rotate_second, rot_extra);
    var cfg = readConfig(v.rows, v.d);
    if (!quant) try cfg.addOutput(if (v.n_out > 1) &.{ v.n_out, v.rows, v.d } else &.{ v.rows, v.d }, .bfloat16);
    try cfg.addTemplate("ROTATE0", .{ .boolean = rotate_first });
    try cfg.addTemplate("ROTATE1", .{ .boolean = rotate_second });
    try cfg.addTemplate("D", .{ .int = v.d });
    try cfg.addTemplate("EPS", .{ .int = @bitCast(first.eps) });
    try cfg.addTemplate("EPS2", .{ .int = @bitCast(v.second.eps) });
    try cfg.addTemplate("DUAL", .{ .boolean = shortcut != null });
    try cfg.addTemplate("ROT_EXTRA", .{ .int = rot_extra });
    const inputs = [_]Arr{ streams, first.logits, first.weight, v.second.logits, v.second.weight };
    const k = try kernel(specs[1]);
    if (quant) return mlp.launchQuantized(k, &inputs, &cfg, v.rows, v.d);
    return api.launch1(k, &inputs, &cfg);
}

/// Fused in-place stream update followed immediately by `readWithExtra` in one launch.
pub fn writeReadRotated(streams: Arr, p: PendingWrite, max_forget: f32, first: Read, shortcut: ?Read, rotate_first: bool, rotate_second: bool, rot_extra: i32) !Arr {
    if (!(max_forget >= 0 and max_forget <= 1) or !std.math.isFinite(max_forget)) return error.TensorShape;
    const v = try validateReadArgs(streams, first, shortcut, rotate_first, rotate_second, rot_extra);
    try mlp.check(p.update, .bfloat16, &.{ v.rows, v.d });
    if (p.extra) |e| try mlp.check(e, .bfloat16, &.{ v.rows, v.d });
    try mlp.check(p.wr, .float32, &.{3});
    try mlp.check(p.ret, .float32, &.{3});
    var cfg = readConfig(v.rows, v.d);
    try cfg.addOutput(&.{ v.rows, 3 * v.d }, .float32);
    const out_shape = [_]c_int{ v.n_out, v.rows, v.d };
    const out_slice = if (v.n_out > 1) out_shape[0..3] else out_shape[1..3];
    try cfg.addOutput(out_slice, .bfloat16);
    try cfg.addTemplate("ROTATE0", .{ .boolean = rotate_first });
    try cfg.addTemplate("ROTATE1", .{ .boolean = rotate_second });
    try cfg.addTemplate("D", .{ .int = v.d });
    try cfg.addTemplate("MAX_FORGET", .{ .int = @bitCast(max_forget) });
    try cfg.addTemplate("EXTRA", .{ .boolean = p.extra != null });
    try cfg.addTemplate("EPS", .{ .int = @bitCast(first.eps) });
    try cfg.addTemplate("EPS2", .{ .int = @bitCast(v.second.eps) });
    try cfg.addTemplate("DUAL", .{ .boolean = shortcut != null });
    try cfg.addTemplate("ROT_EXTRA", .{ .int = rot_extra });
    const out = api.core_mod.handle(try api.core_mod.fresh(.bfloat16, out_slice));
    errdefer api.free(out);
    const inputs = [_]Arr{ p.update, p.extra orelse p.update, p.wr, p.ret, first.logits, first.weight, v.second.logits, v.second.weight };
    try api.launchInPlace(try kernel(write_read_spec), &inputs, &cfg, &.{ streams, out });
    return out;
}

pub fn writeReadout(streams: Arr, p: PendingWrite, final: Read, max_forget: f32) !Arr {
    return writeReadRotated(streams, p, max_forget, final, null, false, false, 0);
}

pub fn wideResidualReadout(streams: Arr, final: Read) !Arr {
    return read(streams, final, null);
}

test "wide write includes both branches and rounds the mixed read to BF16 before RMSNorm" {
    var x = [_]f32{ 2, 0, 0, 2, -2, 0 };
    const zero: [3]f32 = @splat(0);
    writeCpu(&x, &.{ 1, 2 }, &.{ 1, -2 }, zero, zero);
    try std.testing.expectEqualSlices(f32, &.{ 3.9, 0, 2, 1.9, 0.100000024, 0 }, &x);
    var out: [2]f32 = undefined;
    readCpu(&x, .{ 1, 0, 0 }, &.{ 2, 1 }, 0.01, &out);
    const m0 = mlp.bf(3.9 * sigmoid(1) + 2.0 * 0.5 + 0.100000024 * 0.5);
    const m1 = mlp.bf(1.9 * 0.5);
    const r = 1 / @sqrt((m0 * m0 + m1 * m1) / 2 + 0.01);
    try std.testing.expectEqual(mlp.bf(m0 * r * 2), out[0]);
    try std.testing.expectEqual(mlp.bf(m1 * r), out[1]);
}

test "wide retention protects positive logits and writes independently per stream" {
    var x = [_]f32{ 10, 10, 10 };
    const log3 = @log(@as(f32, 3));
    writeCpu(&x, &.{2}, null, .{ log3, -log3, 0 }, .{ -log3, log3, 0 });
    for (x, [_]f32{ 12.25, 10.75, 11.5 }) |v, want| try std.testing.expectApproxEqAbs(want, v, 1e-6);
}

test "mistral5 wide residual launch and CPU oracle across vector and scalar widths" {
    const zero: [3]f32 = @splat(0);
    for ([_][3]c_int{ .{ 3072, 768, 768 }, .{ 5632, 1408, 768 }, .{ 7, 7, 256 }, .{ 8192, 2048, 768 } }) |case| {
        const d, const writes, const threads = case;
        const wc1 = writeConfig(1, d);
        const wc = writeConfig(2, d);
        const wc4 = writeConfig(4, d);
        const rc = readConfig(2, d);
        try std.testing.expectEqual(writes, wc1.grid[0]);
        try std.testing.expectEqual(@min(32, writes), wc1.group[0]);
        try std.testing.expectEqual(2 * writes, wc.grid[0]);
        try std.testing.expectEqual(@min(32, 2 * writes), wc.group[0]);
        try std.testing.expectEqual(4 * writes, wc4.grid[0]);
        try std.testing.expectEqual(@min(64, 4 * writes), wc4.group[0]);
        try std.testing.expectEqual(2 * threads, rc.grid[0]);
        try std.testing.expectEqual(threads, rc.group[0]);

        const n: usize = @intCast(d);
        var x: [3 * max_dim]f32 = undefined;
        var u: [max_dim]f32 = undefined;
        var w: [max_dim]f32 = undefined;
        var out: [max_dim]f32 = undefined;
        for (u[0..n], w[0..n], 0..) |*v, *weight, i| {
            v.* = if (i % 2 == 0) 0.5 else -0.5;
            weight.* = @floatFromInt(1 + i % 4);
            for (0..3) |s| x[s * n + i] = @as(f32, @floatFromInt(s)) * v.*;
        }
        writeCpuWithForget(x[0 .. 3 * n], u[0..n], null, zero, zero, 0.1);
        readCpu(x[0 .. 3 * n], zero, w[0..n], 1e-5, out[0..n]);
        for (out[0..n], 0..) |v, i| {
            for (0..3) |s| try std.testing.expectEqual(u[i] * (1 + 0.95 * @as(f32, @floatFromInt(s))), x[s * n + i]);
            try std.testing.expectEqual(2 * u[i] * w[i], v);
        }
    }
}

test "mistral5 wide dual read keeps mixer and shortcut weights distinct through the partial tile" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const d = 5632;
    var x: [2][3 * d]f32 = @splat(@splat(0));
    @memset(x[0][0..d], 2);
    @memset(x[1][0..d], -2);
    const streams = try api.newData(&x, &.{ 2, 3 * d }, .float32);
    defer api.free(streams);
    const logits = try api.zeros(&.{3}, .float32);
    defer api.free(logits);
    var weights: [2]Arr = @splat(api.none);
    defer for (weights) |weight| api.free(weight);
    var w: [d]f32 = undefined;
    inline for (0..2) |s| {
        for (&w, 0..) |*v, i| v.* = @floatFromInt(1 + 16 * s + i % 13);
        const f = try api.newData(&w, &.{d}, .float32);
        defer api.free(f);
        weights[s] = try api.astype(f, .bfloat16);
    }
    const y = try read(streams, .{ .logits = logits, .weight = weights[0], .eps = 1e-5 }, .{ .logits = logits, .weight = weights[1], .eps = 1e-5 });
    defer api.free(y);
    const yf = try api.astype(y, .float32);
    defer api.free(yf);
    try api.synchronize(api.stream());
    for (try api.data(f32, yf), 0..) |v, i| {
        const weight: f32 = @floatFromInt(1 + 16 * (i / (2 * d)) + i % d % 13);
        try std.testing.expectEqual(if (i / d % 2 == 0) weight else -weight, v);
    }
}

test "mistral5 wide H128 matches standalone Fast8 on Nano and Flash" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    inline for (.{ 3, 7 }) |t| {
        inline for (.{ 3072, 5632 }) |d| {
            var data: [t * 3 * d]f32 = undefined;
            for (&data, 0..) |*v, i| v.* = (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
            const f = try api.newData(&data, &.{ t, 3 * d }, .float32);
            defer api.free(f);
            const logits = try api.zeros(&.{3}, .float32);
            defer api.free(logits);
            const norm = try api.newData(&@as([d]u16, @splat(0x3fa0)), &.{d}, .bfloat16);
            defer api.free(norm);
            const first: Read = .{ .logits = logits, .weight = norm, .eps = 1e-5 };
            const second: Read = .{ .logits = logits, .weight = norm, .eps = 0.25 };
            const plain = try read(f, first, null);
            defer api.free(plain);
            const fused = try readRotated(f, first, null, true, false);
            defer api.free(fused);
            try mlp.expectRotation(plain, fused);
            const dual = try read(f, first, second);
            defer api.free(dual);
            const rotated = try @import("../fast8_dense.zig").rotateA16Rows(api.stream(), dual);
            defer api.free(rotated);
            for ([_][2]bool{ .{ false, true }, .{ true, false }, .{ true, true } }) |rotate| {
                const result = try readRotated(f, first, second, rotate[0], rotate[1]);
                defer api.free(result);
                for (0..2) |s| {
                    const expected = if (rotate[s]) rotated else dual;
                    const start = s * t * d;
                    try std.testing.expectEqualSlices(u16, (try api.data(u16, expected))[start..][0 .. t * d], (try api.data(u16, result))[start..][0 .. t * d]);
                }
            }
        }
    }
}

test "mistral5 Fast6 producers match H128 A8 including padding and zero rows" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    const n = 9;
    const d = 5632;
    var data: [n * 3 * d]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = if (i < 3 * d) 0 else (@as(f32, @floatFromInt(i * 37 % 521)) - 260) / 31;
    const streams = try api.newData(&data, &.{ n, 3 * d }, .float32);
    defer api.free(streams);
    const logits = try api.zeros(&.{3}, .float32);
    defer api.free(logits);
    const norm = try api.newData(&@as([d]u16, @splat(0x3fa0)), &.{d}, .bfloat16);
    defer api.free(norm);
    const first: Read = .{ .logits = logits, .weight = norm, .eps = 1e-5 };
    const plain = try read(streams, first, null);
    defer api.free(plain);
    try expectQuantized(plain, try readQuantized(streams, first));
    const up = try api.astype(streams, .bfloat16);
    defer api.free(up);
    const act = try mlp.activateScaled(up, 7.5);
    defer api.free(act);
    try expectQuantized(act, try mlp.activateScaledQuantized(up, 7.5));
}

test "mistral5 wide read D=8192 covers 3rd vector iteration dual and quantized" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();

    const n = 9;
    const d = 8192;
    var x: [n][3 * d]f32 = @splat(@splat(0));
    for (&x, 0..) |*row, r| @memset(row[0..d], if (r % 2 == 0) 2 else -2);
    const streams = try api.newData(&x, &.{ n, 3 * d }, .float32);
    defer api.free(streams);
    const logits = try api.zeros(&.{3}, .float32);
    defer api.free(logits);
    var weights: [2]Arr = @splat(api.none);
    defer for (weights) |weight| api.free(weight);
    var w: [d]f32 = undefined;
    inline for (0..2) |s| {
        for (&w, 0..) |*v, i| v.* = @floatFromInt(1 + 16 * s + i % 13);
        const f = try api.newData(&w, &.{d}, .float32);
        defer api.free(f);
        weights[s] = try api.astype(f, .bfloat16);
    }
    const first: Read = .{ .logits = logits, .weight = weights[0], .eps = 1e-5 };
    const second: Read = .{ .logits = logits, .weight = weights[1], .eps = 1e-5 };
    const y = try read(streams, first, second);
    defer api.free(y);
    const yf = try api.astype(y, .float32);
    defer api.free(yf);
    try api.synchronize(api.stream());
    for (try api.data(f32, yf), 0..) |v, i| {
        const weight: f32 = @floatFromInt(1 + 16 * (i / (n * d)) + i % d % 13);
        try std.testing.expectEqual(if (i / d % n % 2 == 0) weight else -weight, v);
    }
    const plain = try read(streams, first, null);
    defer api.free(plain);
    try expectQuantized(plain, try readQuantized(streams, first));
}

fn expectQuantized(plain: Arr, actual: mlp.fast6.QuantizedActivation) !void {
    defer actual.deinit();
    const expected = try mlp.fast6.quantizeRowsG1(api.stream(), plain);
    defer expected.deinit();
    for ([_]Arr{ expected.xq, expected.xs }, [_]Arr{ actual.xq, actual.xs }) |a, b| {
        try std.testing.expectEqual(api.dtype(a), api.dtype(b));
        try std.testing.expectEqualSlices(c_int, api.getShape(a), api.getShape(b));
        try std.testing.expectEqualSlices(u8, try api.data(u8, a), try api.data(u8, b));
    }
}

test "mistral5 wide_read ROT_EXTRA and write_read_spec resolve cleanly" {
    var resolved: custom.Resolved = undefined;
    try std.testing.expect(custom.resolveSpecs(
        &specs,
        "sushi_mistral5_wide_read",
        &.{
            .{ .name = "streams", .dtype = .float32 },
            .{ .name = "logits", .dtype = .float32 },
            .{ .name = "weight", .dtype = .bfloat16 },
            .{ .name = "logits2", .dtype = .float32 },
            .{ .name = "weight2", .dtype = .bfloat16 },
        },
        &.{.bfloat16},
        &.{
            .{ .name = "ROTATE0", .value = .{ .boolean = false } },
            .{ .name = "ROTATE1", .value = .{ .boolean = false } },
            .{ .name = "D", .value = .{ .int = 5632 } },
            .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } },
            .{ .name = "EPS2", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } },
            .{ .name = "DUAL", .value = .{ .boolean = true } },
            .{ .name = "ROT_EXTRA", .value = .{ .int = 3 } },
        },
        &resolved,
    ));
    const wr_specs = [_]custom.KernelSpec{write_read_spec};
    try std.testing.expect(custom.resolveSpecs(
        &wr_specs,
        "sushi_mistral5_wide_write_read",
        &.{
            .{ .name = "update", .dtype = .bfloat16 },
            .{ .name = "extra", .dtype = .bfloat16 },
            .{ .name = "wr", .dtype = .float32 },
            .{ .name = "ret", .dtype = .float32 },
            .{ .name = "logits", .dtype = .float32 },
            .{ .name = "weight", .dtype = .bfloat16 },
            .{ .name = "logits2", .dtype = .float32 },
            .{ .name = "weight2", .dtype = .bfloat16 },
        },
        &.{ .float32, .bfloat16 },
        &.{
            .{ .name = "ROTATE0", .value = .{ .boolean = true } },
            .{ .name = "ROTATE1", .value = .{ .boolean = false } },
            .{ .name = "D", .value = .{ .int = 5632 } },
            .{ .name = "EXTRA", .value = .{ .boolean = true } },
            .{ .name = "EPS", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } },
            .{ .name = "EPS2", .value = .{ .int = @bitCast(@as(f32, 1e-5)) } },
            .{ .name = "DUAL", .value = .{ .boolean = true } },
            .{ .name = "ROT_EXTRA", .value = .{ .int = 2 } },
        },
        &resolved,
    ));
}
