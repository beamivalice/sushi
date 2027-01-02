pub const wave: usize = 8;
// Cooler binds twelve outputs, three planes per KV8 ring.
pub const ring_wave: usize = 4;

pub const copy_name = "sushi_hy4_joined_copy_ring";
pub const copy_inputs = &[_][]const u8{ "cf", "sf", "pf", "meta" };
pub const copy_outputs = &[_][]const u8{ "c0", "s0", "p0", "c1", "s1", "p1", "c2", "s2", "p2", "c3", "s3", "p3" };

pub const copy_source: [:0]const u8 =
    \\const int lane = thread_position_in_grid.x, r = thread_position_in_grid.y;
    \\const device int *m = meta + 2 + 6*r;
    \\const int slot = m[0], src = meta[0]+r, dst = (m[2]+m[1]-1) % W;
    \\auto codes = slot == 0 ? c0 : slot == 1 ? c1 : slot == 2 ? c2 : c3;
    \\auto scales = slot == 0 ? s0 : slot == 1 ? s1 : slot == 2 ? s2 : s3;
    \\auto rope = slot == 0 ? p0 : slot == 1 ? p1 : slot == 2 ? p2 : p3;
    \\if (lane < 32) {
    \\  ((device uint4*)codes)[dst*32+lane] = ((const device uint4*)cf)[src*32+lane];
    \\} else if (lane < 40) {
    \\  const int j = lane - 32;
    \\  ((device uint4*)rope)[dst*8+j] = ((const device uint4*)pf)[src*8+j];
    \\} else if (lane < 44) {
    \\  const int j = lane - 40;
    \\  ((device uint4*)scales)[dst*4+j] = ((const device uint4*)sf)[src*4+j];
    \\}
;

// Ragged wave offsets vary after pipeline warmup.
pub const Meta = extern struct {
    offset: i32,
    total: i32,
    rows: [64]Row = undefined,

    pub fn words(count: i32) i32 {
        return 2 + count * @divExact(@sizeOf(Row), 4);
    }
};

// One descriptor per query. Pick offsets address the compacted sparse suffixes only.
pub const Row = extern struct {
    slot: i32,
    count: i32,
    base: i32 = 0,
    p0: i32 = 0,
    fresh: i32 = 0,
    pick: i32 = -1,

    pub fn window(slot: i32, fresh: i32, p0: i32, j: i32, w: i32) Row {
        const end = p0 + j + 1;
        return .{ .slot = slot, .count = @min(end, w), .base = @max(0, end - w), .p0 = p0, .fresh = fresh };
    }

    pub fn committed(slot: i32, p0: i32, w: i32) Row {
        const end = p0 + 1;
        return .{ .slot = slot, .count = @min(end, w), .base = @mod(@max(0, end - w), w) };
    }

    pub fn sparse(slot: i32, p0: i32, j: i32, cut: i32, width: i32, offset: i32) Row {
        if (j < cut) return .{ .slot = slot, .count = p0 + j + 1 };
        return .{ .slot = slot, .count = width, .pick = offset + (j - cut) * width };
    }
};

pub fn name(comptime ring: bool, comptime kv8: bool) []const u8 {
    return "sushi_hy4_joined_" ++ (if (ring) "ring" else "sparse") ++ (if (kv8) "_kv8" else "_bf16");
}

pub fn inputs(comptime ring: bool, comptime kv8: bool) []const []const u8 {
    const size = if (ring and kv8) ring_wave else wave;
    const extra = if (ring) (if (kv8) [_][]const u8{ "qp", "cf", "sf", "pf" } else [_][]const u8{ "qp", "cf", "pf" }) else [_][]const u8{ "qp", "picks", "keep" };
    const names = [_][]const u8{ "ql", "meta", "sinks" } ++ extra;
    const planes = if (kv8) 3 else 2;
    var slots: [size * planes][]const u8 = undefined;
    for (0..size) |i| {
        const digit = "01234567"[i..][0..1];
        slots[i * planes] = "c" ++ digit;
        slots[i * planes + 1] = "p" ++ digit;
        if (kv8) slots[i * planes + 2] = "s" ++ digit;
    }
    const all = names ++ slots;
    @import("std").debug.assert(all.len + 1 <= 31);
    return &all;
}

fn selectSwitch(comptime size: usize, comptime kv8: bool) []const u8 {
    const last = "01234567"[size - 1 .. size];
    var body: []const u8 = "auto codes = c" ++ last ++ ";\nauto rope = p" ++ last ++ ";\n" ++
        (if (kv8) "auto scales = s" ++ last ++ ";\n" else "") ++
        "switch (slot) {\n";
    for (0..size - 1) |i| {
        const digit = "01234567"[i..][0..1];
        body = body ++ "  case " ++ digit ++ ": codes = c" ++ digit ++ "; rope = p" ++ digit ++ ";" ++
            (if (kv8) " scales = s" ++ digit ++ ";" else "") ++ " break;\n";
    }
    return body ++ "  default: break;\n}\n";
}

// Eight SIMD groups partition one head. Keep both the QK product and the online
// softmax numerator in float (log2-space hardware exp2), keeping quantized/bf16
// keys compact in registers to stay below the Apple10 64-GPR occupancy tier, then
// merge the eight partials in two passes (<= 8 KiB TG SRAM) with one zero-value sink.
pub fn source(comptime ring: bool, comptime kv8: bool) [:0]const u8 {
    const size = if (ring and kv8) ring_wave else wave;
    const step1 = if (kv8)
        \\#define HY4J_STEP(J, CV, PV, SV) do { \
        \\  const int _j = (J); \
        \\  const float _s_raw = float((SV)[_j*32+lane]); \
        \\  const float _s = metal::isfinite(_s_raw) ? _s_raw : 0.0f; \
        \\  const uint4 _w = ((const device uint4*)(CV))[_j*32+lane]; \
        \\  const B2 _rp = ((const device B2*)(PV))[_j*32+lane]; \
        \\  const uint _sw = (uint(lane) >> 1) & 3u; \
        \\  const threadgroup F* _tq = partial + lane * 4; \
        \\  float _d = metal::dot(x0, F(as_type<metal::char4>(_w.x))) \
        \\           + metal::dot(_tq[1u ^ _sw], F(as_type<metal::char4>(_w.y))) \
        \\           + metal::dot(_tq[2u ^ _sw], F(as_type<metal::char4>(_w.z))) \
        \\           + metal::dot(_tq[3u ^ _sw], F(as_type<metal::char4>(_w.w))); \
        \\  _d = metal::fma(_d, _s, metal::fma(qt.x, float(_rp.x), qt.y * float(_rp.y))); \
        \\  const float _sc = simd_sum(_d) * SCALE2; \
        \\  if (metal::isfinite(_sc)) { \
        \\    const float _nx = metal::max(mx, _sc); \
        \\    const float _fac = (mx > -INFINITY) ? metal::exp2(-metal::abs(mx - _sc)) : 0.0f; \
        \\    const float _old = _sc > mx ? _fac : 1.0f; \
        \\    const float _wt = _sc > mx ? 1.0f : _fac; \
        \\    const float _ws = _wt * _s; \
        \\    sum = metal::fma(sum, _old, _wt); \
        \\    mx = _nx; \
        \\    acc[0] = metal::fma(F(as_type<metal::char4>(_w.x)), _ws, acc[0] * _old); \
        \\    acc[1] = metal::fma(F(as_type<metal::char4>(_w.y)), _ws, acc[1] * _old); \
        \\    acc[2] = metal::fma(F(as_type<metal::char4>(_w.z)), _ws, acc[2] * _old); \
        \\    acc[3] = metal::fma(F(as_type<metal::char4>(_w.w)), _ws, acc[3] * _old); \
        \\  } \
        \\} while (0)
        \\
    else
        \\#define HY4J_STEP(J, CV, PV, SV) do { \
        \\  const int _j = (J); \
        \\  const B4 _v0 = ((const device B4*)(CV))[_j*128 + 0*32 + lane]; \
        \\  const B4 _v1 = ((const device B4*)(CV))[_j*128 + 1*32 + lane]; \
        \\  const B4 _v2 = ((const device B4*)(CV))[_j*128 + 2*32 + lane]; \
        \\  const B4 _v3 = ((const device B4*)(CV))[_j*128 + 3*32 + lane]; \
        \\  const B2 _rp = ((const device B2*)(PV))[_j*32+lane]; \
        \\  float _d = metal::dot(x0, F(_v0)) \
        \\           + metal::dot(partial[32 + lane], F(_v1)) \
        \\           + metal::dot(partial[64 + lane], F(_v2)) \
        \\           + metal::dot(partial[96 + lane], F(_v3)); \
        \\  _d += metal::fma(qt.x, float(_rp.x), qt.y * float(_rp.y)); \
        \\  const float _sc = simd_sum(_d) * SCALE2; \
        \\  if (metal::isfinite(_sc)) { \
        \\    const float _nx = metal::max(mx, _sc); \
        \\    const float _fac = (mx > -INFINITY) ? metal::exp2(-metal::abs(mx - _sc)) : 0.0f; \
        \\    const float _old = _sc > mx ? _fac : 1.0f; \
        \\    const float _wt = _sc > mx ? 1.0f : _fac; \
        \\    sum = metal::fma(sum, _old, _wt); \
        \\    mx = _nx; \
        \\    acc[0] = metal::fma(F(_v0), _wt, acc[0] * _old); \
        \\    acc[1] = metal::fma(F(_v1), _wt, acc[1] * _old); \
        \\    acc[2] = metal::fma(F(_v2), _wt, acc[2] * _old); \
        \\    acc[3] = metal::fma(F(_v3), _wt, acc[3] * _old); \
        \\  } \
        \\} while (0)
        \\
    ;
    const sv_ring = if (kv8) "scales" else "codes";
    const sv_fresh = if (kv8) "sf" else "cf";
    return
    \\const int lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int h = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
    \\const device int *m = meta + 2 + 6*r;
    \\const int count = m[1];
    \\constexpr float LOG2E = 1.4426950408889634f;
    \\constexpr float SCALE2 = 0.0625f * LOG2E;
    \\using F = metal::vec<float,4>;
    \\using B2 = metal::vec<bfloat16_t,2>;
    \\
    ++ (if (!kv8) "using B4 = metal::vec<bfloat16_t,4>;\n" else "") ++
        \\threadgroup F partial[7*64];
        \\threadgroup float maxima[8], sums[8];
        \\F x0, acc[4];
        \\#pragma clang loop unroll(full)
        \\for (int k=0; k<4; ++k) acc[k] = F(0.0f);
        \\float2 qt;
        \\
    ++ (if (kv8)
        \\{
        \\  const int q = (r + meta[0]) * H + h;
        \\  const device float *query = ql + q*512;
        \\  const uint tid = thread_index_in_threadgroup;
        \\  if (tid < 128u) partial[tid ^ ((tid >> 3) & 3u)] = ((const device F*)query)[tid];
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  x0 = partial[uint(lane * 4) ^ ((uint(lane) >> 1) & 3u)];
        \\  qt = ((const device float2*)(qp + q*64))[lane];
        \\}
        \\
    else
        \\{
        \\  const int q = (r + meta[0]) * H + h;
        \\  const device float *query = ql + q*512;
        \\  const uint tid = thread_index_in_threadgroup;
        \\  if (tid < 128u) partial[tid] = ((const device F*)query)[tid];
        \\  threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  x0 = partial[lane];
        \\  qt = ((const device float2*)(qp + q*64))[lane];
        \\}
        \\
    ) ++
        \\float mx = -INFINITY, sum = 0.0f;
        \\
    ++ step1 ++ (if (ring)
        \\const int m_base = m[2], m_p0 = m[3];
        \\const int ring_end = metal::clamp(m_p0 - m_base, 0, count);
        \\{
        \\  const int m_fresh = m[4];
        \\  const int rem = (sg - ring_end) & 7;
        \\  for (int i = ring_end + rem; i < count; i += 8) {
        \\    const int j = m_fresh + (m_base + i) - m_p0;
        \\    HY4J_STEP(j, cf, pf,
    ++ sv_fresh ++
        \\);
        \\  }
        \\}
        \\if (ring_end > 0) {
        \\  const int slot = m[0];
        \\
    ++ selectSwitch(size, kv8) ++
        \\  for (int i = sg; i < ring_end; i += 8) {
        \\    const int pos = m_base + i;
        \\    const int j = ((W & (W - 1)) == 0) ? (pos & (W - 1)) : (pos % W);
        \\    HY4J_STEP(j, codes, rope,
    ++ sv_ring ++
        \\);
        \\  }
        \\}
        \\
    else
        \\const int slot = m[0], m_pick = m[5];
        \\
    ++ selectSwitch(size, kv8) ++
        \\if (m_pick < 0) {
        \\  const int m_base = m[2];
        \\  for (int i = sg; i < count; i += 8) {
        \\    const int c0_i = m_base + i;
        \\    const int j = c0_i >= count ? c0_i - count : c0_i;
        \\    HY4J_STEP(j, codes, rope,
    ++ sv_ring ++
        \\);
        \\  }
        \\} else {
        \\  threadgroup int* tg_j = reinterpret_cast<threadgroup int*>(partial + 128) + sg * 32;
        \\  for (int chunk = sg * 32; chunk < count; chunk += 256) {
        \\    const int idx = chunk + lane;
        \\    int j_val = -1;
        \\    if (idx < count && keep[m_pick + idx]) j_val = int(picks[m_pick + idx]);
        \\    tg_j[lane] = j_val;
        \\    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\    const int lim = metal::min(32, count - chunk);
        \\    for (int t = 0; t < lim; ++t) {
        \\      const int j = tg_j[t];
        \\      if (j >= 0) {
        \\        HY4J_STEP(j, codes, rope,
    ++ sv_ring ++
        \\);
        \\      }
        \\    }
        \\    simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\  }
        \\}
        \\
    ) ++
        \\#undef HY4J_STEP
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\// Two-pass reduction halves TG SRAM (14.4 KiB -> 7.2 KiB <= 8 KiB) while preserving exact merge order.
        \\if (lane == 0) { maxima[sg] = mx; sums[sg] = sum; }
        \\if (sg != 0) partial[(sg == 7 ? 0 : sg)*64+lane] = acc[0];
        \\if (sg != 1) partial[(sg == 7 ? 1 : sg)*64+32+lane] = acc[1];
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\const int row = r + meta[0], meta_total = meta[1];
        \\float wgts[8];
        \\if (sg < 4) {
        \\  const float sink_raw = float(sinks[h]);
        \\  const bool sink_fin = metal::isfinite(sink_raw);
        \\  const float sink = sink_fin ? (sink_raw * LOG2E) : -INFINITY;
        \\  float top = sink;
        \\  #pragma clang loop unroll(full)
        \\  for (int i=0; i<8; ++i) top = metal::max(top, maxima[i]);
        \\  float denom = sink_fin ? metal::exp2(sink - top) : 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int i=0; i<8; ++i) {
        \\    const float w = (sums[i] > 0.0f) ? metal::exp2(maxima[i] - top) : 0.0f;
        \\    wgts[i] = w;
        \\    denom = metal::fma(w, sums[i], denom);
        \\  }
        \\  const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (int i=0; i<8; ++i) wgts[i] *= inv_denom;
        \\  if (sg < 2) {
        \\    F num(0.0f);
        \\    const F own = (sg == 0) ? acc[0] : acc[1];
        \\    #pragma clang loop unroll(full)
        \\    for (int i=0; i<8; ++i) {
        \\      num = metal::fma(F(wgts[i]), (i == sg ? own : partial[(i == 7 ? sg : i)*64+sg*32+lane]), num);
        \\    }
        \\    ((device F*)out)[(h*meta_total+row)*128 +
    ++ (if (kv8) "lane*4 + sg" else "sg*32 + lane") ++
        \\] = num;
        \\  }
        \\}
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg != 2) partial[(sg == 7 ? 2 : sg)*64+lane] = acc[2];
        \\if (sg != 3) partial[(sg == 7 ? 3 : sg)*64+32+lane] = acc[3];
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg >= 2 && sg < 4) {
        \\  F num(0.0f);
        \\  const int p = sg - 2;
        \\  const F own = (sg == 2) ? acc[2] : acc[3];
        \\  #pragma clang loop unroll(full)
        \\  for (int i=0; i<8; ++i) {
        \\    num = metal::fma(F(wgts[i]), (i == sg ? own : partial[(i == 7 ? sg : i)*64+p*32+lane]), num);
        \\  }
        \\  ((device F*)out)[(h*meta_total+row)*128 +
    ++ (if (kv8) "lane*4 + sg" else "sg*32 + lane") ++
        \\] = num;
        \\}
    ;
}
