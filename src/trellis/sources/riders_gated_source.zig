//! Pure Metal source templates for `riders_gated.zig`. Zero `tensor_host` imports.

pub const HEADER: [:0]const u8 =
    \\#include <metal_simdgroup>
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\template <int K, int GS, int FST, int RPS, typename ScPtr, typename BiPtr>
    \\inline void qmv_rows(const device uint8_t* w, ScPtr sc, BiPtr bi, const device bfloat16_t* x, uint lane, thread float* result) {
    \\  constexpr int VPT = FST != 0 ? 8 : 4;
    \\  constexpr int BLOCK = VPT * 32;
    \\  constexpr int GROUPS = K / GS;
    \\  const device uint8_t* ws = w + lane * VPT;
    \\  ScPtr sp = sc + lane / (GS / VPT);
    \\  BiPtr bp = bi + lane / (GS / VPT);
    \\  const device bfloat16_t* xp = x + lane * VPT;
    \\  int k = 0;
    \\  for (; k < (FST != 0 ? K : K - BLOCK); k += BLOCK) {
    \\    float xt[VPT];
    \\    float sums = 0.0f;
    \\    for (int i = 0; i < VPT; ++i) { sums += xp[i]; xt[i] = xp[i]; }
    \\    for (int row = 0; row < RPS; ++row) {
    \\      uchar codes[VPT];
    \\      for (int i = 0; i < VPT; ++i) codes[i] = ws[row * K + i];
    \\      const float scale = sp[row * GROUPS];
    \\      const float bias = bp[row * GROUPS];
    \\      float accum = 0.0f;
    \\      for (int i = 0; i < VPT; ++i) accum += xt[i] * codes[i];
    \\      result[row] += scale * accum + sums * bias;
    \\    }
    \\    ws += BLOCK;
    \\    sp += BLOCK / GS;
    \\    bp += BLOCK / GS;
    \\    xp += BLOCK;
    \\  }
    \\  if (FST == 0) {
    \\    const int remaining = clamp(K - k - int(lane) * VPT, 0, VPT);
    \\    if (remaining > 0) {
    \\      float xt[VPT];
    \\      float sums = 0.0f;
    \\      for (int i = 0; i < remaining; ++i) { sums += xp[i]; xt[i] = xp[i]; }
    \\      for (int row = 0; row < RPS; ++row) {
    \\        uchar codes[VPT];
    \\        for (int i = 0; i < remaining; ++i) codes[i] = ws[row * K + i];
    \\        const float scale = sp[row * GROUPS];
    \\        const float bias = bp[row * GROUPS];
    \\        float accum = 0.0f;
    \\        for (int i = 0; i < remaining; ++i) accum += xt[i] * codes[i];
    \\        result[row] += scale * accum + sums * bias;
    \\      }
    \\    }
    \\  }
    \\}
;

const GATE_UP_OPEN: [:0]const u8 =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int tgx = int(threadgroup_position_in_grid.x);
    \\const int sgi = int(simdgroup_index_in_threadgroup);
    \\const device bfloat16_t* xr = x + size_t(row) * K;
    \\
;

const LOGIT_CALC: [:0]const u8 =
    \\float result[1] = {0.0f};
    \\qmv_rows<K, LGS, 0, 1>((const device uint8_t*)lw, ls, lb, xr, lane, result);
    \\const float v = simd_sum(result[0]);
    \\if (lane == 0) gl[row] = bfloat16_t(v);
    \\
;

/// The threadgroup past the gate/up ones computes the shared-expert gate logit of its row into `gl[row]`.
const LOGIT_BRANCH: [:0]const u8 = "if (tgx == N / 8) {\n  if (sgi == 0) {\n" ++ LOGIT_CALC ++ "  }\n} else\n";

/// Eight rows a threadgroup (two row groups of four, a gate and an up simdgroup each); `x` is [rows, K] and `y`
/// [rows, N].
const GATE_UP_BLOCK: [:0]const u8 =
    \\{
    \\  const int which = sgi & 1;
    \\  const int part = (sgi >> 1) * 8;
    \\  const int r0 = tgx * 8 + (sgi >> 1) * 4;
    \\  const device uint8_t* wp = (const device uint8_t*)(which == 0 ? wg : wu);
    \\  const device bfloat16_t* sp = which == 0 ? sg : su;
    \\  const device bfloat16_t* bp = which == 0 ? bg : bu;
    \\  float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\  qmv_rows<K, GS, FAST, 4>(wp + size_t(r0) * K, sp + r0 * (K / GS), bp + r0 * (K / GS), xr, lane, result);
    \\  threadgroup float parts[16];
    \\  for (int r = 0; r < 4; ++r) {
    \\    const float v = simd_sum(result[r]);
    \\    if (lane == 0) parts[part + which * 4 + r] = float(bfloat16_t(v));
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (which == 0 && lane < 4) {
    \\    const bfloat16_t g = bfloat16_t(parts[part + lane]);
    \\    const bfloat16_t u = bfloat16_t(parts[part + 4 + lane]);
    \\    const bfloat16_t act = g * sigmoid[as_type<ushort>(g)];
    \\    y[row * N + r0 + lane] = act * u;
    \\  }
    \\}
;

pub const GATE_UP: [:0]const u8 = GATE_UP_OPEN ++ GATE_UP_BLOCK;
pub const GATE_UP_LOGIT: [:0]const u8 = GATE_UP_OPEN ++ LOGIT_BRANCH ++ GATE_UP_BLOCK;

/// Sixteen rows a threadgroup, a simdgroup of four each; `x` is [rows, K], `y` [rows, N].
pub const DOWN: [:0]const u8 =
    \\const uint lane = thread_index_in_simdgroup;
    \\const int row = int(threadgroup_position_in_grid.y);
    \\const int r0 = int(threadgroup_position_in_grid.x) * 16 + int(simdgroup_index_in_threadgroup) * 4;
    \\float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\qmv_rows<K, GS, FAST, 4>((const device uint8_t*)w + size_t(r0) * K, sc + r0 * (K / GS), bi + r0 * (K / GS), x + size_t(row) * K, lane, result);
    \\for (int r = 0; r < 4; ++r) {
    \\  const float v = simd_sum(result[r]);
    \\  if (lane == 0) y[row * N + r0 + r] = bfloat16_t(v);
    \\}
;

/// The same logit as one more threadgroup along the trellis gate/up grid, past its `TILES` columns of blocks: row
/// `x - TILES`.
pub const LOGIT_ROW: [:0]const u8 = "if (threadgroup_position_in_grid.x >= uint(TILES)) {\n  if (threadgroup_position_in_grid.y == 0u && simdgroup_index_in_threadgroup == 0u) {\n" ++
    "const uint lane = thread_index_in_simdgroup;\nconst int row = int(threadgroup_position_in_grid.x) - TILES;\nconst device bfloat16_t* xr = x + size_t(row) * K;\n" ++ LOGIT_CALC ++ "  }\n} else\n";
