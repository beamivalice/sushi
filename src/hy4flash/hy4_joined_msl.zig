pub const wave = 8;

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
    const extra = if (ring) (if (kv8) [_][]const u8{ "cf", "sf", "pf" } else [_][]const u8{ "qp", "cf", "pf" }) else [_][]const u8{ "qp", "picks", "keep" };
    const names = [_][]const u8{ "ql", "meta", "sinks" } ++ extra;
    const planes = if (kv8) 3 else 2;
    var slots: [wave * planes][]const u8 = undefined;
    for (0..wave) |i| {
        const digit = "01234567"[i..][0..1];
        slots[i * planes] = "c" ++ digit;
        slots[i * planes + 1] = "p" ++ digit;
        if (kv8) slots[i * planes + 2] = "s" ++ digit;
    }
    const all = names ++ slots;
    return &all;
}

fn select(comptime prefix: []const u8) []const u8 {
    var expr: []const u8 = prefix ++ "7";
    for (0..wave - 1) |i| {
        const digit = "01234567"[i..][0..1];
        expr = "slot == " ++ digit ++ " ? " ++ prefix ++ digit ++ " : " ++ expr;
    }
    return expr;
}

// Eight SIMD groups partition one head. Keep both the QK product and the online
// softmax numerator in float, then merge the eight partials with one zero-value sink.
pub fn source(comptime ring: bool, comptime kv8: bool) [:0]const u8 {
    return
    \\const int lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    \\const int h = threadgroup_position_in_grid.x, r = threadgroup_position_in_grid.y;
    \\const device int *m = meta + 2 + 6*r;
    \\const int slot = m[0], count = m[1];
    \\const int row = r + meta[0], q = row * H + h;
    \\using F = metal::vec<float,4>;
    \\
    ++ "const auto codes = " ++ select("c") ++ ";\nconst auto rope = " ++ select("p") ++ ";\n" ++
        (if (kv8) "const auto scales = " ++ select("s") ++ ";\n" else "") ++
        (if (ring and kv8)
            \\const device float *query = ql + q*576;
            \\const device float *tail = query + 512;
            \\
        else
            \\const device float *query = ql + q*512;
            \\const device float *tail = qp + q*64;
            \\
        ) ++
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
        \\  const int pos = m[2]+i;
        \\  const bool fresh = pos >= m[3];
        \\  const int j = fresh ? m[4]+pos-m[3] : pos % W;
        \\  const auto cv = fresh ? cf : codes;
        \\  const auto pv = fresh ? pf : rope;
        \\
    else
        \\  const int pick = m[5];
        \\  if (pick >= 0 && !keep[pick+i]) continue;
        \\  const int col = m[2]+i;
        \\  const int j = pick < 0 ? (col >= count ? col-count : col) : int(picks[pick+i]);
        \\  const auto cv = codes;
        \\  const auto pv = rope;
        \\
    ) ++ (if (kv8) (if (ring) "  const auto sv = fresh ? sf : scales;\n" else "  const auto sv = scales;\n") ++
        \\  const half sc = sv[j*32+lane];
        \\  const auto words = (const device uint*)cv + j*128 + lane*4;
        \\
    else "") ++
        \\  F v[4];
        \\  float d = 0.0f;
        \\  #pragma unroll
        \\  for (int k=0; k<4; ++k) {
        \\
    ++ (if (kv8) "    v[k] = hy4_kv8_unpack4(words[k], sc);\n" else "    v[k] = F(((const device metal::vec<bfloat16_t,4>*)cv)[j*128+lane*4+k]);\n") ++
        \\    d += metal::dot(x[k], v[k]);
        \\  }
        \\  d += a*float(pv[j*64+lane]) + b*float(pv[j*64+lane+32]);
        \\  const float score = simd_sum(d) * 0.0625f;
        \\  const float next = metal::max(mx, score);
        \\  const float factor = metal::precise::exp(-metal::abs(mx-score));
        \\  const float old = score > mx ? factor : 1.0f, weight = score > mx ? 1.0f : factor;
        \\  sum = sum*old + weight;
        \\  mx = next;
        \\  #pragma unroll
        \\  for (int k=0; k<4; ++k) acc[k] = acc[k]*old + v[k]*weight;
        \\}
        \\threadgroup F partial[8*128];
        \\threadgroup float maxima[8], sums[8];
        \\if (lane == 0) { maxima[sg] = mx; sums[sg] = sum; }
        \\#pragma unroll
        \\for (int k=0; k<4; ++k) partial[sg*128+lane*4+k] = acc[k];
        \\threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        \\if (sg < 4) {
        \\  const float sink = float(sinks[h]);
        \\  float top = sink;
        \\  for (int i=0; i<8; ++i) top = metal::max(top, maxima[i]);
        \\  float denom = metal::precise::exp(sink-top);
        \\  F num(0.0f);
        \\  const int col = sg*32+lane;
        \\  for (int i=0; i<8; ++i) {
        \\    const float w = metal::precise::exp(maxima[i]-top);
        \\    denom += w*sums[i];
        \\    num += w*partial[i*128+col];
        \\  }
        \\  ((device F*)out)[(h*meta[1]+row)*128+col] = num/denom;
        \\}
    ;
}
