//! Pure Metal codec helper templates (`WINDOW_MACROS`, `p14grpHelpers`, `P1_4GRP_TEMPLATE_HELPERS`, `HELPERS_TAIL`).
//! Zero `tensor_host` imports.

pub const WINDOW_MACROS =
    \\// Mixed 16+18 keeps n44 (2.75 bpw) on 2-word W16; W18 needs 35 > 34 bits there and hits a 3rd-word cliff.
    \\#define TRELLIS_WIN_MASK_N(N) (TRELLIS_WIN_MASK == 0x40000u ? ((N) >= 48u ? 0x3ffffu : 0xffffu) : TRELLIS_WIN_MASK)
    \\static inline constexpr uint trellis_mask_width(uint m) {
    \\  return m > 0xffffu ? 18u : m > 0x7fffu ? 16u : m > 0x3fffu ? 15u : m > 0x1fffu ? 14u : m > 0x0fffu ? 13u : m > 0x07ffu ? 12u : m > 0x03ffu ? 11u : m > 0x01ffu ? 10u : m > 0x00ffu ? 9u : 8u;
    \\}
    \\#define TRELLIS_WIDTH_N(N) trellis_mask_width(TRELLIS_WIN_MASK_N(N))
    \\
;

/// Shared by the single-rate Metal reader and the GPU bit-exactness test.
/// Every lane must read the same circular tile in physical SIMD lane order.
pub const ORDERED_W18_HELPERS =
    \\__attribute__((always_inline)) static inline uint trellis_fc_funnel(uint late, uint early, uint s) {
    \\  return uint(((ulong(early) << 32u) | ulong(late)) >> s);
    \\}
    \\__attribute__((always_inline)) static inline uint3 trellis_ordered_w18(uint N, const device uint *words, uint lane) {
    \\  if (N == 32u) {
    \\    // Two 16-bit advances per word. Odd lanes end on a word boundary.
    \\    const uint a = words[lane >> 1u];
    \\    const uint b = simd_shuffle_rotate_up(a, 1u);
    \\    return uint3((lane & 1u) ? a : ((b << 16u) | (a >> 16u)), 0u, 0u);
    \\  }
    \\  // Each lane advances 33..40 bits. Its last word advances by two when the extra
    \\  // W-32 bits exceed the space left in this word. Send the next lane its third word.
    \\  const uint W = N >> 1u, end = W * (lane + 1u), s = (0u - end) & 31u;
    \\  const uint last = (end - 1u) >> 5u;
    \\  const uint2 ab = uint2(*(const device packed_uint2 *)(words + last - 1u));
    \\  const uint c = simd_shuffle_rotate_up(s < W - 32u ? ab.y : ab.x, 1u);
    \\  return uint3(trellis_fc_funnel(ab.y, ab.x, s), trellis_fc_funnel(ab.x, c, s), 0u);
    \\}
    \\
;

/// Reusable PAIR1 4-group (`G1..G4`) M=1 loader, decoder, and MAC helpers (`N = 24..64` step 2, w16).
/// `fc = false`: template `<uint N>` for JIT (`HELPERS_TAIL`) and AOT `mixed_rate`.
/// `fc = true`: function-constant `(uint N, ...)` for AOT single-rate `fc_nhw` (`metallib_trellis_common.zig`).
pub fn p14grpHelpers(comptime fc: bool) [:0]const u8 {
    comptime {
        const tn = if (fc) "" else "template<uint N>\n";
        const tex = if (fc) "template<bool Exact = false>\n" else "template<uint N, bool Exact = false>\n";
        const sfx = if (fc) "_fc" else "";
        const na = if (fc) "uint N, " else "";
        const de = if (fc) ", N)" else ")";
        const cif = if (fc) "if" else "if constexpr";
        const cv = if (fc) "const" else "constexpr";
        const guard = struct {
            fn wrap(comptime fb: []const u8, comptime body: []const u8) []const u8 {
                if (fc) return "  if (N < 24u || N > 64u || (N & 1u) != 0u) { " ++ fb ++ " }\n" ++ body;
                return "  if constexpr (N >= 24u && N <= 64u && (N & 1u) == 0u) {\n" ++ body ++ "  } else { " ++ fb ++ " }\n";
            }
            fn mac8(comptime name: []const u8, comptime ty: []const u8, comptime stream: bool) []const u8 {
                var inner: []const u8 = "";
                for (.{ .{ "x", "xy", "lo" }, .{ "y", "zw", "lo" }, .{ "z", "xy", "hi" }, .{ "w", "zw", "hi" } }) |q| {
                    const upd = if (stream)
                        q[2] ++ " = fma(xv." ++ q[1] ++ ".y, v.y, fma(xv." ++ q[1] ++ ".x, v.x, " ++ q[2] ++ "));"
                    else
                        q[2] ++ " = fma(xv." ++ q[1] ++ ", v, " ++ q[2] ++ ");";
                    inner = inner ++ "    { const float2 v = trellis_decode2" ++ sfx ++ "(uint2(0u, c16." ++ q[0] ++ ")" ++ de ++ "; " ++ upd ++ " }\n";
                }
                return tex ++ "__attribute__((always_inline)) static inline void trellis_p1_" ++ name ++ "_mac8" ++ sfx ++ "(" ++ na ++ "uint4 c16, float4 xv, thread " ++ ty ++ " &lo, thread " ++ ty ++ " &hi) {\n" ++
                    wrap("return;", "  if constexpr (Exact) {\n    #pragma clang fp reassociate(off)\n" ++ inner ++ "  } else {\n" ++ inner ++ "  }\n") ++ "}\n";
            }
        };
        return tn ++ "__attribute__((always_inline)) static inline uint2 trellis_p1_load" ++ sfx ++ "(" ++ na ++ "const device uint *words, uint lane) {\n" ++
            guard.wrap("return uint2(0u);", "  " ++ cv ++ " uint W = N / 2u;\n" ++
                "  " ++ cif ++ " (N == 32u) return uint2(((const device ushort *)words)[lane ^ 1u], 0u);\n" ++
                "  else " ++ cif ++ " (N == 64u) return uint2(words[lane], words[(lane + 31u) & 31u]);\n" ++
                "  else " ++ cif ++ " (N <= 44u) {\n    const uint last = (W * lane + W - 1u) >> 5u;\n    return uint2(*(const device packed_uint2 *)(words + (last == 0u ? 0u : last - 1u)));\n  } else {\n" ++
                "    const uint last = (W * lane + W - 1u) >> 5u;\n    return uint2(words[last], words[last == 0u ? (W - 1u) : (last - 1u)]);\n  }\n") ++
            "}\n" ++
            tn ++ "__attribute__((always_inline)) static inline uint4 trellis_p1_decode4" ++ sfx ++ "(" ++ na ++ "uint2 raw, uint lane) {\n" ++
            guard.wrap("return uint4(0u);", "  " ++ cv ++ " uint W = N / 2u;\n" ++
                "  " ++ cif ++ " (N == 32u) {\n    const uint a = raw.x, v = (simd_shuffle_rotate_up(a, 1u) << 16u) | a;\n    return uint4(extract_bits(v, 12u, 16u), extract_bits(v, 8u, 16u), extract_bits(v, 4u, 16u), a);\n  } else " ++
                cif ++ " (N == 64u) {\n    const uint curr = raw.x, prev = raw.y;\n    return uint4(((prev << 8u) | (curr >> 24u)) & 0xFFFFu, curr >> 16u, extract_bits(curr, 8u, 16u), curr & 0xFFFFu);\n  } else {\n" ++
                "    " ++ cv ++ " uint sh1 = trellis_lane_sh(N, 1u), sh3 = trellis_lane_sh(N, 3u), sh5 = trellis_lane_sh(N, 5u);\n" ++
                "    " ++ cv ++ " uint low = W & (0u - W);\n    " ++ cv ++ " bool pk1 = (sh1 + 16u <= 32u);\n" ++
                "    " ++ cv ++ " bool full = (sh1 + 16u > 32u + (low < 32u ? low : 32u));\n" ++
                "    const uint end = W * lane + W, s = (0u - end) & 31u;\n    uint a, b;\n" ++
                "    " ++ cif ++ " (N <= 44u) {\n      const uint last = (end - 1u) >> 5u, wrap = simd_broadcast(raw.y, 31u);\n      a = (last == 0u) ? raw.x : raw.y; b = (last == 0u) ? wrap : raw.x;\n    } else { a = raw.x; b = raw.y; }\n" ++
                "    const uint w0 = uint((((ulong)b << 32u) | (ulong)a) >> s);\n    uint c0;\n" ++
                "    " ++ cif ++ " (pk1) { c0 = (sh1 == 16u) ? (w0 >> 16u) : extract_bits(w0, sh1 & 15u, 16u); }\n" ++
                "    else " ++ cif ++ " (full) {\n      const uint prior = simd_shuffle_rotate_up(w0, 1u);\n      c0 = (w0 >> sh1) | (extract_bits(prior, 0u, (16u - W + sh1) & 31u) << ((W - sh1) & 31u));\n    } else { c0 = ((w0 >> sh1) | ((b >> s) << ((32u - sh1) & 31u))) & 0xFFFFu; }\n" ++
                "    const uint c1 = (sh3 == 16u) ? (w0 >> 16u) : extract_bits(w0, sh3 & 15u, 16u);\n" ++
                "    return uint4(c0, c1, extract_bits(w0, sh5 & 15u, 16u), w0 & 0xFFFFu);\n  }\n") ++
            "}\n" ++
            guard.mac8("stream", "float", true) ++
            guard.mac8("pi", "float2", false) ++
            tn ++ "__attribute__((always_inline)) static inline void trellis_p1_decode_w4" ++ sfx ++ "(" ++ na ++ "uint4 c16, thread float2 (&w)[4]) {\n" ++
            guard.wrap("w[0] = w[1] = w[2] = w[3] = float2(0.0f);", "  w[0] = trellis_decode2" ++ sfx ++ "(uint2(0u, c16.x)" ++ de ++ ";\n" ++
                "  w[1] = trellis_decode2" ++ sfx ++ "(uint2(0u, c16.y)" ++ de ++ ";\n" ++
                "  w[2] = trellis_decode2" ++ sfx ++ "(uint2(0u, c16.z)" ++ de ++ ";\n" ++
                "  w[3] = trellis_decode2" ++ sfx ++ "(uint2(0u, c16.w)" ++ de ++ ";\n") ++
            "}\n";
    }
}

pub const P1_4GRP_TEMPLATE_HELPERS: [:0]const u8 = p14grpHelpers(false);

pub const HELPERS_TAIL: [:0]const u8 =
    \\// Eight weights span N/2 whole bits, so weight j of an eight-weight group
    \\// ends trellis_end(N, j) bits past the group's first bit.
    \\static inline constexpr uint trellis_end(uint N, uint j) { return ((j + 1u) * N) >> 4u; }
    \\// The 64 stream bits ending at bit `end` of a tile of `nwords` words (the tile
    \\// wraps). Two words carry only the last 32 + end % 32 of them; `full` reads a third.
    \\__attribute__((always_inline)) static inline ulong trellis_window(const device uint *words, uint end, uint nwords, bool full) {
    \\  const uint last = (end - 1u) >> 5u;
    \\  const uint prev = last == 0u ? nwords - 1u : last - 1u;
    \\  const uint s = (0u - end) & 31u;
    \\  ulong bits = (((ulong)words[prev] << 32u) | (ulong)words[last]) >> s;
    \\  if (full) bits |= ((ulong)words[prev == 0u ? nwords - 1u : prev - 1u] << 32u) << (32u - s);
    \\  return bits;
    \\}
    \\// Lane l reads weights 8l..8l+7 from the bits ending at its group's last bit; weight
    \\// j's codeword ends trellis_lane_sh(N, j) bits before that. The least nonzero end % 32 is
    \\// W's lowest set bit, so a longer first codeword takes the third word.
    \\static inline constexpr uint trellis_lane_sh(uint N, uint j) { return N / 2u - trellis_end(N, j); }
    \\// The first codeword a codebook decodes: a pair codec that reads only odd weights skips weight 0's.
    \\#ifndef TRELLIS_WIN_MASK
    \\#define TRELLIS_WIN_MASK 0xffffu
    \\#endif
    \\
++ WINDOW_MACROS ++
    \\#ifndef TRELLIS_LANE_FIRST
    \\#define TRELLIS_LANE_FIRST 0u
    \\#endif
    \\template<bool Wide, bool Funnel = false, uint PairKind = 0u> struct trellis_lane_type {
    \\  using type = ulong;
    \\  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool full) {
    \\    return trellis_window(words, end, W, full);
    \\  }
    \\};
    \\// trellis_window's bits with a third word, built as two 32-bit funnels of adjacent words
    \\// (s < 32): OR-ing the third word into a 64-bit shift costs the ALU-bound decode GEMV far more.
    \\template<> struct trellis_lane_type<false, true, 0u> {
    \\  using type = ulong;
    \\  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last];
    \\    const uint b = words[prev];
    \\    const uint c = words[third];
    \\    return as_type<ulong>(uint2(uint((((ulong)b << 32u) | (ulong)a) >> s), uint((((ulong)c << 32u) | (ulong)b) >> s)));
    \\  }
    \\};
    \\// PAIR1 narrow (N <= 42, TRELLIS_LANE_FIRST == 1u): all 4 odd codewords lie in bits 0..31 -> single 32-bit uint.
    \\template<> struct trellis_lane_type<false, false, 1u> {
    \\  using type = uint;
    \\  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    return uint((((ulong)words[prev] << 32u) | (ulong)words[last]) >> s);
    \\  }
    \\};
    \\// PAIR1 uses a funnel when the shifted window crosses bit 32.
    \\template<> struct trellis_lane_type<false, false, 2u> {
    \\  using type = uint2;
    \\  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last];
    \\    const uint b = words[prev];
    \\    return uint2(uint((((ulong)b << 32u) | (ulong)a) >> s), b >> s);
    \\  }
    \\};
    \\template<> struct trellis_lane_type<false, true, 2u> {
    \\  using type = uint2;
    \\  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last];
    \\    const uint b = words[prev];
    \\    const uint c = words[third];
    \\    return uint2(uint((((ulong)b << 32u) | (ulong)a) >> s), uint((((ulong)c << 32u) | (ulong)b) >> s));
    \\  }
    \\};
    \\// Wide lane read (N > 108, up to 72 bits spanning 3 words when 64 + low >= sh0 + 16, else 4 words):
    \\// uint3 holds bits [0..95] with 3-4 loads and 2-3 hardware funnels instead of double 64-bit trellis_window.
    \\template<> struct trellis_lane_type<true, false, 0u> {
    \\  using type = uint3;
    \\  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last];
    \\    const uint b = words[prev];
    \\    const uint c = words[third];
    \\    return uint3(uint((((ulong)b << 32u) | (ulong)a) >> s), uint((((ulong)c << 32u) | (ulong)b) >> s), c >> s);
    \\  }
    \\};
    \\template<> struct trellis_lane_type<true, true, 0u> {
    \\  using type = uint3;
    \\  __attribute__((always_inline)) static inline type read(const device uint *words, uint end, uint W, bool) {
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\    const uint fourth = third == 0u ? W - 1u : third - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last];
    \\    const uint b = words[prev];
    \\    const uint c = words[third];
    \\    const uint d = words[fourth];
    \\    return uint3(uint((((ulong)b << 32u) | (ulong)a) >> s), uint((((ulong)c << 32u) | (ulong)b) >> s), uint((((ulong)d << 32u) | (ulong)c) >> s));
    \\  }
    \\};
    \\static inline constexpr uint trellis_pair_kind(uint N) {
    \\  return (TRELLIS_LANE_FIRST == 1u && trellis_lane_sh(N, 0u) + TRELLIS_WIDTH_N(N) <= 64u)
    \\    ? (trellis_lane_sh(N, 1u) + TRELLIS_WIDTH_N(N) <= 32u ? 1u : 2u)
    \\    : (trellis_lane_sh(N, 0u) + TRELLIS_WIDTH_N(N) <= 32u ? 1u : 0u);
    \\}
    \\template<uint N> using trellis_lane_bits = typename trellis_lane_type<(trellis_lane_sh(N, 0u) + TRELLIS_WIDTH_N(N) > 64u), false, trellis_pair_kind(N)>::type;
    \\__attribute__((always_inline)) static inline uint trellis_lane_word_impl(uint N, uint bits, uint sh) {
    \\  if (TRELLIS_LANE_FIRST == 1u && TRELLIS_WIDTH_N(N) == 16u && __builtin_constant_p(sh) && sh < 16u) {
    \\    return sh == 0u ? (bits & 0xFFFFu) : extract_bits(bits, sh, 16u);
    \\  }
    \\  return bits >> sh;
    \\}
    \\__attribute__((always_inline)) static inline uint trellis_lane_word_impl(uint N, uint2 bits, uint sh) {
    \\  if (TRELLIS_LANE_FIRST == 1u && TRELLIS_WIDTH_N(N) == 16u && __builtin_constant_p(sh) && sh <= 16u) {
    \\    return sh == 0u ? (bits.x & 0xFFFFu) : (sh == 16u ? (bits.x >> 16u) : extract_bits(bits.x, sh, 16u));
    \\  }
    \\  return sh <= 32u - TRELLIS_WIDTH_N(N) ? (bits.x >> sh) : uint(as_type<ulong>(bits) >> sh);
    \\}
    \\__attribute__((always_inline)) static inline uint trellis_lane_word_impl(uint N, ulong bits, uint sh) { return uint(bits >> sh); }
    \\__attribute__((always_inline)) static inline uint trellis_lane_word_impl(uint N, uint3 bits, uint sh) {
    \\  return sh <= 64u - TRELLIS_WIDTH_N(N) ? uint(as_type<ulong>(uint2(bits.x, bits.y)) >> sh) : uint(as_type<ulong>(uint2(bits.y, bits.z)) >> (sh - 32u));
    \\}
    \\#define trellis_lane_word(bits, sh) trellis_lane_word_impl(N, bits, sh)
    \\static inline constexpr bool trellis_use_p2(uint N) {
    \\  return TRELLIS_LANE_FIRST == 1u && N >= 24u && N <= 44u && N != 32u;
    \\}
    \\static inline constexpr bool trellis_use_p1_4grp(uint N) {
    \\  return TRELLIS_LANE_FIRST == 1u && TRELLIS_WIDTH_N(N) == 16u && N >= 24u && N <= 64u && (N & 1u) == 0u;
    \\}
    \\template<uint N>
    \\__attribute__((always_inline)) static inline uint2 trellis_p2_load(const device uint *words, uint lane) {
    \\  constexpr uint W = N / 2u;
    \\  const uint end = W * lane + W;
    \\  const uint last = (end - 1u) >> 5u;
    \\  return uint2(*(const device packed_uint2 *)(words + (last == 0u ? 0u : last - 1u)));
    \\}
    \\template<uint N>
    \\__attribute__((always_inline)) static inline trellis_lane_bits<N> trellis_p2_finish(uint2 ab, uint lane) {
    \\  constexpr uint W = N / 2u;
    \\  constexpr uint pk = trellis_pair_kind(N);
    \\  const uint end = W * lane + W;
    \\  const uint last = (end - 1u) >> 5u;
    \\  const uint s = (0u - end) & 31u;
    \\  const uint wrap = simd_broadcast(ab.y, 31u);
    \\  const uint a = (last == 0u) ? ab.x : ab.y;
    \\  const uint b = (last == 0u) ? wrap : ab.x;
    \\  const uint w0 = uint((((ulong)b << 32u) | (ulong)a) >> s);
    \\  if constexpr (pk == 1u) {
    \\    return w0;
    \\  } else {
    \\    constexpr uint low = W & (0u - W);
    \\    constexpr bool full = (trellis_lane_sh(N, TRELLIS_LANE_FIRST) + TRELLIS_WIDTH_N(N) > 32u + low);
    \\    if constexpr (full) {
    \\      const uint prior = simd_shuffle_rotate_up(w0, 1u);
    \\      return uint2(w0, prior >> (32u - W));
    \\    } else {
    \\      return uint2(w0, b >> s);
    \\    }
    \\  }
    \\}
    \\template<uint N>
    \\__attribute__((always_inline)) static inline trellis_lane_bits<N> trellis_lane(const device uint *words, uint lane) {
    \\  constexpr uint W = N / 2u;
    \\  constexpr uint low = W & (0u - W);
    \\  constexpr bool wide = trellis_lane_sh(N, 0u) + TRELLIS_WIDTH_N(N) > 64u;
    \\  constexpr uint pk = trellis_pair_kind(N);
    \\  constexpr bool full = wide
    \\    ? (trellis_lane_sh(N, TRELLIS_LANE_FIRST) + TRELLIS_WIDTH_N(N) > 64u + (low < 32u ? low : 32u))
    \\    : (trellis_lane_sh(N, TRELLIS_LANE_FIRST) + TRELLIS_WIDTH_N(N) > 32u + (low < 32u ? low : 32u));
    \\  if constexpr (TRELLIS_LANE_FIRST == 1u && N == 32u && pk == 1u) {
    \\    const uint a = ((const device ushort *)words)[lane ^ 1u];
    \\    return (simd_shuffle_rotate_up(a, 1u) << 16u) | a;
    \\  }
    \\  if constexpr (TRELLIS_LANE_FIRST == 1u && N == 64u && pk == 2u) {
    \\    return uint2(words[lane], words[(lane + 31u) & 31u]);
    \\  }
    \\  if constexpr (trellis_use_p2(N)) {
    \\    return trellis_p2_finish<N>(trellis_p2_load<N>(words, lane), lane);
    \\  }
    \\  const uint end = W * lane + W;
    \\  // Whenever a PAIR1 lane needs a third word and W < 32, the W bits under its 32-bit window are
    \\  // the high W bits of the preceding lane's window, so a shuffle stands in for the third load and
    \\  // second funnel. Every caller runs the simdgroup in step.
    \\  if constexpr (TRELLIS_LANE_FIRST == 1u && full && W < 32u && trellis_lane_sh(N, 1u) + TRELLIS_WIDTH_N(N) <= W + 32u) {
    \\    const uint low_bits = uint(trellis_window(words, end, W, false));
    \\    const uint prior = simd_shuffle_rotate_up(low_bits, 1u);
    \\    return uint2(low_bits, prior >> (32u - W));
    \\  }
    \\  return trellis_lane_type<wide, full, pk>::read(words, end, W, full);
    \\}
    \\
++ P1_4GRP_TEMPLATE_HELPERS ++
    \\// Weight t's codeword is the window ending at floor((t+1)*K), with
    \\// K = N/16; the pair (t0, t0+1) shares one 32-bit funnel read.
    \\struct trellis_win { uint i0; uint i1; uint sh; uint fresh; };
    \\__attribute__((always_inline)) static inline trellis_win trellis_pair_window(uint t0, uint N) {
    \\  const uint e0 = ((t0 + 1u) * N) >> 4u;
    \\  const uint e1 = ((t0 + 2u) * N) >> 4u;
    \\  const uint b0 = e0 + 16u * N - TRELLIS_WIDTH_N(N);
    \\  const uint b2 = e1 + 16u * N;
    \\  const uint j0 = b0 >> 5u;
    \\  const uint j1 = (b2 - 1u) >> 5u;
    \\  trellis_win w;
    \\  w.i0 = j0 % (N >> 1u);
    \\  w.i1 = j1 % (N >> 1u);
    \\  w.sh = (j1 + 1u) * 32u - b2;
    \\  w.fresh = e1 - e0;
    \\  return w;
    \\}
    \\
;
