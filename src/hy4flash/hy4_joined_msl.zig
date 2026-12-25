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
    \\((device uint*)codes)[dst*128+lane] = ((const device uint*)cf)[src*128+lane];
    \\if (lane < 32) scales[dst*32+lane] = sf[src*32+lane];
    \\if (lane < 64) rope[dst*64+lane] = pf[src*64+lane];
;

pub const header: [:0]const u8 =
    \\inline metal::vec<float, 4> hy4_kv8_unpack4(uint32_t word, half scale) {
    \\  const float s = float(scale);
    \\  return metal::vec<float, 4>(
    \\    float(as_type<char>(uchar(word & 0xffu))) * s,
    \\    float(as_type<char>(uchar((word >> 8) & 0xffu))) * s,
    \\    float(as_type<char>(uchar((word >> 16) & 0xffu))) * s,
    \\    float(as_type<char>(uchar((word >> 24) & 0xffu))) * s);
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
// softmax numerator in float, then merge the eight partials with one zero-value sink.
pub fn source(comptime ring: bool, comptime kv8: bool) [:0]const u8 {
    const size = if (ring and kv8) ring_wave else wave;
    return
    \\const int lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int h = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
    \\const device int *m = meta + 2 + 6*r;
    \\const int meta_off = meta[0], meta_total = meta[1];
    \\const int slot = m[0], count = m[1], m_base = m[2];
    \\
    ++ (if (ring) "const int m_p0 = m[3], m_fresh = m[4];\n" else "const int m_pick = m[5];\n") ++
        \\const int row = r + meta_off, q = row * H + h;
        \\using F = metal::vec<float,4>;
        \\using B2 = metal::vec<bfloat16_t,2>;
        \\
    ++ selectSwitch(size, kv8) ++
        \\const device float *query = ql + q*512;
        \\const device float *tail = qp + q*64;
        \\F x[4], acc[4];
        \\#pragma unroll
        \\for (int k=0; k<4; ++k) {
        \\  x[k] = ((const device F*)query)[lane*4+k];
        \\  acc[k] = F(0.0f);
        \\}
        \\const float a = tail[lane], b = tail[lane+32];
        \\float mx = -INFINITY, sum = 0.0f;
        \\for (int i=sg; i<count; i+=8) {
        \\
    ++ (if (ring)
        \\  const int pos = m_base+i;
        \\  const bool fresh = pos >= m_p0;
        \\  const int wrap = ((W & (W - 1)) == 0) ? (pos & (W - 1)) : (pos % W);
        \\  const int j = fresh ? m_fresh+pos-m_p0 : wrap;
        \\  const auto cv = fresh ? cf : codes;
        \\  const auto pv = fresh ? pf : rope;
        \\
    else
        \\  if (m_pick >= 0 && !keep[m_pick+i]) continue;
        \\  const int col = m_base+i;
        \\  const int j = m_pick < 0 ? (col >= count ? col-count : col) : int(picks[m_pick+i]);
        \\  const auto cv = codes;
        \\  const auto pv = rope;
        \\
    ) ++ (if (kv8) (if (ring) "  const auto sv = fresh ? sf : scales;\n" else "  const auto sv = scales;\n") ++
        \\  const float s = float(sv[j*32+lane]);
        \\  const auto words = ((const device uint4*)cv)[j*32+lane];
        \\
    else "") ++
        \\  const B2 rp = B2(pv[j*64+lane], pv[j*64+lane+32]);
        \\  F v[4];
        \\  float d = 0.0f;
        \\  #pragma unroll
        \\  for (int k=0; k<4; ++k) {
        \\
    ++ (if (kv8) "    v[k] = F(as_type<metal::char4>(words[k])) * s;\n" else "    v[k] = F(((const device metal::vec<bfloat16_t,4>*)cv)[j*128+lane*4+k]);\n") ++
        \\    d += metal::dot(x[k], v[k]);
        \\  }
        \\  d += a*float(rp[0]) + b*float(rp[1]);
        \\  const float score = simd_sum(d) * 0.0625f;
        \\  const float next = metal::max(mx, score);
        \\  const float factor = metal::precise::exp(-metal::abs(mx-score));
        \\  const float old = score > mx ? factor : 1.0f, weight = score > mx ? 1.0f : factor;
        \\  sum = sum*old + weight;
        \\  mx = next;
        \\  #pragma unroll
        \\  for (int k=0; k<4; ++k) acc[k] = acc[k]*old + v[k]*weight;
        \\}
        \\// Each merging SIMD group keeps its own vector in registers. Group seven uses its vacant slot.
        \\F own(0.0f);
        \\threadgroup F partial[7*128];
        \\threadgroup float maxima[8], sums[8];
        \\if (lane == 0) { maxima[sg] = mx; sums[sg] = sum; }
        \\// Literal indices let AIR scalarize acc across the conditional stores.
        \\if (sg == 0) own = acc[0]; else partial[(sg == 7 ? 0 : sg)*128+0+lane] = acc[0];
        \\if (sg == 1) own = acc[1]; else partial[(sg == 7 ? 1 : sg)*128+32+lane] = acc[1];
        \\if (sg == 2) own = acc[2]; else partial[(sg == 7 ? 2 : sg)*128+64+lane] = acc[2];
        \\if (sg == 3) own = acc[3]; else partial[(sg == 7 ? 3 : sg)*128+96+lane] = acc[3];
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg < 4) {
        \\  const float sink = float(sinks[h]);
        \\  float top = sink;
        \\  for (int i=0; i<8; ++i) top = metal::max(top, maxima[i]);
        \\  float denom = metal::precise::exp(sink-top);
        \\  F num(0.0f);
        \\  const int col = lane*4+sg;
        \\  for (int i=0; i<8; ++i) {
        \\    const float w = metal::precise::exp(maxima[i]-top);
        \\    denom += w*sums[i];
        \\    num += w*(i == sg ? own : partial[(i == 7 ? sg : i)*128+sg*32+lane]);
        \\  }
        \\  ((device F*)out)[(h*meta_total+row)*128+col] = num/denom;
        \\}
    ;
}
