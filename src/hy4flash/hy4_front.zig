//! The `kv_a` rows' tail in one launch, a threadgroup a row: the latent `c` rms-normed (`hy4_norm`'s arithmetic),
//! then `k_pe` rotated (`hy4_rope.tail`'s arithmetic). `into_kv8_source` fuses RMSNorm, `sym_i8_gs16` packing
//! (2 planes: `c_dst` uint8 codes, `s_dst` float16 scales, zero bias — exact match to `dsv41_pack_sym_i8.metal`),
//! and RoPE into one launch writing directly into the ring or linear store.
const std = @import("std");
const api = @import("../tensor/api.zig");
const Arr = api.Arr;
const kcfg = @import("hy4_row.zig");
const hy4_latent = @import("hy4_latent.zig");

pub const source: [:0]const u8 =
    \\#ifdef SUSHI_METALLIB
    \\#define HY4F_IN(idx) sushi_fc_ld(ckv, (size_t)gid * (size_t)CKW + (idx), T_DT)
    \\#define HY4F_W(idx) sushi_fc_ld(w, (idx), TW_DT)
    \\#define HY4F_OUT(idx, val) sushi_fc_st(c_out, (size_t)gid * (size_t)LAT + (idx), (val), OT_DT)
    \\#else
    \\#define HY4F_IN(idx) float(ckv[(size_t)gid * (size_t)CKW + (idx)])
    \\#define HY4F_W(idx) float(w[(idx)])
    \\#define HY4F_OUT(idx, val) c_out[(size_t)gid * (size_t)LAT + (idx)] = static_cast<OT>(val)
    \\#endif
    \\constexpr int N_READS = 4;
    \\constexpr int SIMD_SIZE = 32;
    \\uint gid = threadgroup_position_in_grid.x;
    \\uint lid = thread_position_in_threadgroup.x;
    \\uint simd_lane_id = thread_index_in_simdgroup;
    \\uint simd_group_id = simdgroup_index_in_threadgroup;
    \\threadgroup float local_inv_mean[1];
    \\threadgroup float local_sums[SIMD_SIZE];
    \\{
    \\  const uint axis_size = uint(LAT);
    \\  float acc = 0;
    \\  float thread_x[N_READS];
    \\  for (int i = 0; i < N_READS; i++) {
    \\    uint c = lid * N_READS + i;
    \\    float v = 0;
    \\    if (c < axis_size) v = HY4F_IN(c);
    \\    thread_x[i] = v;
    \\    acc += thread_x[i] * thread_x[i];
    \\  }
    \\  acc = simd_sum(acc);
    \\  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simd_group_id == 0) {
    \\    acc = simd_sum(local_sums[simd_lane_id]);
    \\    if (simd_lane_id == 0) {
    \\      local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (int i = 0; i < N_READS; i++) {
    \\    uint c = lid * N_READS + i;
    \\    if (c < axis_size) {
    \\      float v = HY4F_W(c) * static_cast<float>(thread_x[i] * local_inv_mean[0]);
    \\      HY4F_OUT(c, v);
    \\    }
    \\  }
    \\  if (lid < uint(HALF)) {
    \\    uint i = lid;
    \\    uint t = gid;
    \\    device bfloat16_t* dst = k_out + (size_t)t * (size_t)(2 * HALF);
    \\    float d = static_cast<float>(i) / static_cast<float>(HALF);
    \\    float inv_freq = metal::exp2(-d * as_type<float>(BASE));
    \\    float L = as_type<float>(SCALE) * static_cast<float>(PER_ROW ? pos[t] : (pos[0] + int(t)));
    \\    float theta = L * inv_freq;
    \\    float costheta = metal::fast::cos(theta);
    \\    float sintheta = metal::fast::sin(theta);
    \\    float x1 = HY4F_IN(LAT + 2 * i);
    \\    float x2 = HY4F_IN(LAT + 2 * i + 1);
    \\    dst[2 * i] = static_cast<bfloat16_t>(x1 * costheta - x2 * sintheta);
    \\    dst[2 * i + 1] = static_cast<bfloat16_t>(x1 * sintheta + x2 * costheta);
    \\  }
    \\}
    \\#undef HY4F_IN
    \\#undef HY4F_W
    \\#undef HY4F_OUT
;

/// Direct in-place BF16 store variant of `source`.
pub const into_source: [:0]const u8 =
    \\#ifdef SUSHI_METALLIB
    \\#define HY4I_IN(idx) sushi_fc_ld(ckv, (size_t)gid * (size_t)CKW + (idx), T_DT)
    \\#define HY4I_W(idx) sushi_fc_ld(w, (idx), TW_DT)
    \\#else
    \\#define HY4I_IN(idx) float(ckv[(size_t)gid * (size_t)CKW + (idx)])
    \\#define HY4I_W(idx) float(w[(idx)])
    \\#endif
    \\constexpr int N_READS = 4;
    \\constexpr int SIMD_SIZE = 32;
    \\uint gid = threadgroup_position_in_grid.x;
    \\uint lid = thread_position_in_threadgroup.x;
    \\uint simd_lane_id = thread_index_in_simdgroup;
    \\uint simd_group_id = simdgroup_index_in_threadgroup;
    \\threadgroup float local_inv_mean[1];
    \\threadgroup float local_sums[SIMD_SIZE];
    \\{
    \\  const uint axis_size = uint(LAT);
    \\  float acc = 0;
    \\  float thread_x[N_READS];
    \\  for (int i = 0; i < N_READS; i++) {
    \\    uint c = lid * N_READS + i;
    \\    float v = 0;
    \\    if (c < axis_size) v = HY4I_IN(c);
    \\    thread_x[i] = v;
    \\    acc += thread_x[i] * thread_x[i];
    \\  }
    \\  acc = simd_sum(acc);
    \\  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simd_group_id == 0) {
    \\    acc = simd_sum(local_sums[simd_lane_id]);
    \\    if (simd_lane_id == 0) {
    \\      local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint start_row = uint(meta[1]);
    \\  const uint ring_len = uint(meta[2]);
    \\  const uint dst_row = ring_len > 0u ? ((start_row + gid) % ring_len) : (start_row + gid);
    \\  device bfloat16_t* o = c_dst + (size_t)dst_row * (size_t)LAT;
    \\  for (int i = 0; i < N_READS; i++) {
    \\    uint c = lid * N_READS + i;
    \\    if (c < axis_size) {
    \\      o[c] = static_cast<bfloat16_t>(HY4I_W(c) * static_cast<float>(thread_x[i] * local_inv_mean[0]));
    \\    }
    \\  }
    \\  if (lid < uint(HALF)) {
    \\    uint i = lid;
    \\    device bfloat16_t* dst = k_dst + (size_t)dst_row * (size_t)(2 * HALF);
    \\    float d = static_cast<float>(i) / static_cast<float>(HALF);
    \\    float inv_freq = metal::exp2(-d * as_type<float>(BASE));
    \\    float L = as_type<float>(SCALE) * static_cast<float>(meta[0] + int(gid));
    \\    float theta = L * inv_freq;
    \\    float costheta = metal::fast::cos(theta);
    \\    float sintheta = metal::fast::sin(theta);
    \\    float x1 = HY4I_IN(LAT + 2 * i);
    \\    float x2 = HY4I_IN(LAT + 2 * i + 1);
    \\    dst[2 * i] = static_cast<bfloat16_t>(x1 * costheta - x2 * sintheta);
    \\    dst[2 * i + 1] = static_cast<bfloat16_t>(x1 * sintheta + x2 * costheta);
    \\  }
    \\}
    \\#undef HY4I_IN
    \\#undef HY4I_W
;

/// Direct in-place `sym_i8_gs16` variant of `into_source`: fuses RMSNorm, symmetric INT8 group-16 packing
/// (exact `dsv41_pack_sym_i8.metal` scale clamp `[0x1p-24f, 515.5f]` and midpoint tie-break round-to-even),
/// and RoPE into one launch writing `(c_dst: uint8, s_dst: float16, k_dst: bfloat16)`. Zero bias plane.
/// Each thread handles 4 consecutive columns; 4 consecutive lanes = 16 elements = 1 group (2 xor shuffles).
pub const into_kv8_source: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\#ifdef SUSHI_METALLIB
    \\#define HY4I_IN(idx) sushi_fc_ld(ckv, (size_t)gid * (size_t)CKW + (idx), T_DT)
    \\#define HY4I_W(idx) sushi_fc_ld(w, (idx), TW_DT)
    \\#else
    \\#define HY4I_IN(idx) float(ckv[(size_t)gid * (size_t)CKW + (idx)])
    \\#define HY4I_W(idx) float(w[(idx)])
    \\#endif
    \\constexpr int N_READS = 4;
    \\constexpr int SIMD_SIZE = 32;
    \\uint gid = threadgroup_position_in_grid.x;
    \\uint lid = thread_position_in_threadgroup.x;
    \\uint simd_lane_id = thread_index_in_simdgroup;
    \\uint simd_group_id = simdgroup_index_in_threadgroup;
    \\threadgroup float local_inv_mean[1];
    \\threadgroup float local_sums[SIMD_SIZE];
    \\{
    \\  const uint axis_size = uint(LAT);
    \\  float acc = 0;
    \\  float thread_x[N_READS];
    \\  for (int i = 0; i < N_READS; i++) {
    \\    uint c = lid * N_READS + i;
    \\    float v = 0;
    \\    if (c < axis_size) v = HY4I_IN(c);
    \\    thread_x[i] = v;
    \\    acc += thread_x[i] * thread_x[i];
    \\  }
    \\  acc = simd_sum(acc);
    \\  if (simd_group_id == 0) local_sums[simd_lane_id] = 0;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simd_lane_id == 0) local_sums[simd_group_id] = acc;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (simd_group_id == 0) {
    \\    acc = simd_sum(local_sums[simd_lane_id]);
    \\    if (simd_lane_id == 0) {
    \\      local_inv_mean[0] = metal::precise::rsqrt(acc / axis_size + as_type<float>(EPS));
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const uint start_row = uint(meta[1]);
    \\  const uint ring_len = uint(meta[2]);
    \\  const uint dst_row = ring_len > 0u ? ((start_row + gid) % ring_len) : (start_row + gid);
    \\  const uint words = axis_size >> 2;
    \\  if (lid < words) {
    \\    float qv[4];
    \\    float amax = 0.0f;
    \\    const float inv_m = local_inv_mean[0];
    \\    for (int i = 0; i < 4; i++) {
    \\      uint c = lid * 4u + uint(i);
    \\      float v = HY4I_W(c) * static_cast<float>(thread_x[i] * inv_m);
    \\      v = static_cast<float>(static_cast<bfloat16_t>(v));
    \\      v = (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u ? v : 0.0f;
    \\      qv[i] = v;
    \\      amax = metal::max(amax, metal::fabs(v));
    \\    }
    \\    amax = metal::max(amax, simd_shuffle_xor(amax, ushort(1)));
    \\    amax = metal::max(amax, simd_shuffle_xor(amax, ushort(2)));
    \\    const half stored = amax == 0.0f ? half(0) :
    \\        half(metal::clamp(amax * (1.0f / 127.0f), 0x1p-24f, 515.5f));
    \\    const uint groups = axis_size >> 4;
    \\    const uint g = lid >> 2;
    \\    if ((simd_lane_id & 3u) == 0u) {
    \\      s_dst[size_t(dst_row) * size_t(groups) + size_t(g)] = stored;
    \\    }
    \\    const float sc = float(stored);
    \\    const float inv_s = sc > 0.0f ? 1.0f / sc : 0.0f;
    \\    device uchar* out_c = c_dst + size_t(dst_row) * size_t(axis_size) + size_t(lid) * 4u;
    \\    for (int i = 0; i < 4; i++) {
    \\      const float v = qv[i];
    \\      const float a = metal::min(metal::fabs(v), 127.0f * sc);
    \\      const int lo = int(metal::min(a * inv_s, 126.0f));
    \\      const float mid = (float(lo) + 0.5f) * sc;
    \\      const int q = lo + int(a > mid || (a == mid && (lo & 1)));
    \\      out_c[i] = as_type<uchar>(char(v < 0.0f ? -q : q));
    \\    }
    \\  }
    \\  if (lid < uint(HALF)) {
    \\    uint i = lid;
    \\    device bfloat16_t* dst = k_dst + (size_t)dst_row * (size_t)(2 * HALF);
    \\    float d = static_cast<float>(i) / static_cast<float>(HALF);
    \\    float inv_freq = metal::exp2(-d * as_type<float>(BASE));
    \\    float L = as_type<float>(SCALE) * static_cast<float>(meta[0] + int(gid));
    \\    float theta = L * inv_freq;
    \\    float costheta = metal::fast::cos(theta);
    \\    float sintheta = metal::fast::sin(theta);
    \\    float x1 = HY4I_IN(LAT + 2 * i);
    \\    float x2 = HY4I_IN(LAT + 2 * i + 1);
    \\    dst[2 * i] = static_cast<bfloat16_t>(x1 * costheta - x2 * sintheta);
    \\    dst[2 * i + 1] = static_cast<bfloat16_t>(x1 * sintheta + x2 * costheta);
    \\  }
    \\}
    \\#undef HY4I_IN
    \\#undef HY4I_W
;

var kernel: ?api.Kernel = null;
var into_kernel: ?api.Kernel = null;
var into_kv8_kernel: ?api.Kernel = null;

fn getKernel() !api.Kernel {
    if (kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_front", &.{ "ckv", "w", "pos" }, &.{ "c_out", "k_out" }, source, "", true, false);
    kernel = k;
    return k;
}

fn getIntoKernel() !api.Kernel {
    if (into_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_front_into", &.{ "ckv", "w", "meta" }, &.{ "c_dst", "k_dst" }, into_source, "", true, false);
    into_kernel = k;
    return k;
}

fn getIntoKv8Kernel() !api.Kernel {
    if (into_kv8_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_front_into_kv8", &.{ "ckv", "w", "meta" }, &.{ "c_dst", "s_dst", "k_dst" }, into_kv8_source, "", true, false);
    into_kv8_kernel = k;
    return k;
}

fn normGroup(lat: c_int) c_int {
    return 32 * @divFloor(@divFloor(lat + 3, 4) + 31, 32);
}

pub fn applies(s: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int) bool {
    const cs = api.getShape(ckv);
    const cd = api.dtype(ckv);
    const wd = api.dtype(w);
    if (cs.len != 2 or api.getShape(w).len != 1) return false;
    return api.streamIsGpu(s) and cs[1] == latent + rope and latent > 0 and latent <= 4096 and
        api.getShape(w)[0] == latent and @rem(rope, 2) == 0 and rope > 0 and @divExact(rope, 2) <= normGroup(latent) and
        (cd == .float32 or cd == .bfloat16) and (wd == .float32 or wd == .bfloat16);
}

const Key = struct { t: c_int, lat: c_int, half: c_int, in_dt: api.Dtype, c_dt: api.Dtype, w_dt: api.Dtype, base: c_int, eps: c_int, per_row: bool = false };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const tg = normGroup(k.lat);
    try cfg.addOutput(&.{ k.t, k.lat }, k.c_dt);
    try cfg.addOutput(&.{ k.t, 2 * k.half }, .bfloat16);
    cfg.grid = .{ k.t * tg, 1, 1 };
    cfg.group = .{ tg, 1, 1 };
    inline for (.{ "LAT", "CKW", "HALF", "BASE", "EPS", "SCALE" }, .{ k.lat, k.lat + 2 * k.half, k.half, k.base, k.eps, kcfg.bits(1.0) }) |n, v|
        try cfg.addTemplate(n, .{ .int = v });
    try cfg.addTemplate("T", .{ .dtype = k.in_dt });
    try cfg.addTemplate("OT", .{ .dtype = k.c_dt });
    try cfg.addTemplate("PER_ROW", .{ .boolean = k.per_row });
    return cfg;
}

pub const Front = struct { c: Arr, k_pe: Arr };

pub fn run(s: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, theta: f32, eps: f32, pos0: c_int, c_dt: api.Dtype) !Front {
    const pv = [_]i32{pos0};
    return runWith(s, ckv, w, latent, rope, theta, eps, &pv, c_dt, false);
}

pub fn runPerRow(s: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, theta: f32, eps: f32, positions: []const c_int, c_dt: api.Dtype) !Front {
    return runWith(s, ckv, w, latent, rope, theta, eps, positions, c_dt, true);
}

fn runWith(_: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, theta: f32, eps: f32, positions: []const c_int, c_dt: api.Dtype, per_row: bool) !Front {
    const t = api.getShape(ckv)[0];
    if (per_row and positions.len != @as(usize, @intCast(t))) return error.Hy4RowsPositionsLen;
    const cfg = try cfgs.get(.{ .t = t, .lat = latent, .half = @divExact(rope, 2), .in_dt = api.dtype(ckv), .c_dt = c_dt, .w_dt = api.dtype(w), .base = kcfg.bits(std.math.log2(theta)), .eps = kcfg.bits(eps), .per_row = per_row }, build);
    const pos = try api.newData(positions.ptr, &.{@intCast(positions.len)}, .int32);
    defer api.free(pos);
    const out = try api.launch2(try getKernel(), &.{ ckv, w, pos }, cfg);
    return .{ .c = out[0], .k_pe = out[1] };
}

/// Destination buffers for `runInto`: ring (`ring_len > 0`) or linear store (`ring_len == 0`) starting at `start_row`.
/// When `s_dst` is non-null, writes `sym_i8_gs16` quantized `c` directly into `(c_dst: uint8, s_dst: float16)` (no bias plane).
pub const Into = struct {
    c_dst: Arr,
    k_dst: Arr,
    s_dst: ?Arr = null,
    start_row: c_int,
    ring_len: c_int,

    pub fn isKv8(self: Into) bool {
        return self.s_dst != null;
    }
};

const IntoKey = struct { t: c_int, lat: c_int, half: c_int, in_dt: api.Dtype, w_dt: api.Dtype, base: c_int, eps: c_int, kv8: bool = false };
var into_cfgs: kcfg.Cache(IntoKey) = .{};

fn buildInto(k: IntoKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const tg = normGroup(k.lat);
    if (k.kv8) {
        try cfg.addOutput(&.{ 1, k.lat }, .uint8);
        try cfg.addOutput(&.{ 1, @divExact(k.lat, @as(c_int, @intCast(hy4_latent.group_size))) }, .float16);
    } else {
        try cfg.addOutput(&.{ 1, k.lat }, .bfloat16);
    }
    try cfg.addOutput(&.{ 1, 2 * k.half }, .bfloat16);
    cfg.grid = .{ k.t * tg, 1, 1 };
    cfg.group = .{ tg, 1, 1 };
    inline for (.{ "LAT", "CKW", "HALF", "BASE", "EPS", "SCALE" }, .{ k.lat, k.lat + 2 * k.half, k.half, k.base, k.eps, kcfg.bits(1.0) }) |n, v|
        try cfg.addTemplate(n, .{ .int = v });
    try cfg.addTemplate("T", .{ .dtype = k.in_dt });
    return cfg;
}

pub fn intoApplies(s: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, into: Into) bool {
    if (!api.isStream(s) or !applies(s, ckv, w, latent, rope)) return false;
    if (into.start_row < 0 or into.ring_len < 0) return false;
    if (api.dtype(into.k_dst) != .bfloat16) return false;
    const cs = api.getShape(into.c_dst);
    const ks = api.getShape(into.k_dst);
    if (cs.len != 2 or ks.len != 2 or ks[1] != rope or cs[0] != ks[0]) return false;
    if (into.isKv8()) {
        const gs: c_int = @intCast(hy4_latent.group_size);
        if (@rem(latent, gs) != 0) return false;
        if (api.dtype(into.c_dst) != .uint8 or cs[1] != latent) return false;
        const sc = into.s_dst.?;
        if (api.dtype(sc) != .float16) return false;
        const ss = api.getShape(sc);
        return ss.len == 2 and ss[0] == cs[0] and ss[1] == @divExact(latent, gs);
    }
    return api.dtype(into.c_dst) == .bfloat16 and cs[1] == latent;
}

pub fn runInto(_: api.Stream, ckv: Arr, w: Arr, latent: c_int, rope: c_int, theta: f32, eps: f32, pos0: c_int, into: Into) !void {
    const t = api.getShape(ckv)[0];
    const kv8 = into.isKv8();
    const cfg = try into_cfgs.get(.{ .t = t, .lat = latent, .half = @divExact(rope, 2), .in_dt = api.dtype(ckv), .w_dt = api.dtype(w), .base = kcfg.bits(std.math.log2(theta)), .eps = kcfg.bits(eps), .kv8 = kv8 }, buildInto);
    const mv = [_]i32{ pos0, into.start_row, into.ring_len };
    const meta = try api.newData(&mv, &.{3}, .int32);
    defer api.free(meta);
    const ins = [_]Arr{ ckv, w, meta };
    if (kv8) {
        const dsts = [_]Arr{ into.c_dst, into.s_dst.?, into.k_dst };
        try api.launchInPlace(try getIntoKv8Kernel(), &ins, cfg, &dsts);
    } else {
        const dsts = [_]Arr{ into.c_dst, into.k_dst };
        try api.launchInPlace(try getIntoKernel(), &ins, cfg, &dsts);
    }
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;
const tensor_pages = @import("../tensor_pages.zig");

test "hy4 front into sym_i8_gs16: matches run + hy4_latent.packSymI8 byte for byte" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();

    const rows: c_int = 4;
    const lat: c_int = 512;
    const rope: c_int = 64;
    const groups: c_int = @divExact(lat, 16);
    var rng = std.Random.DefaultPrng.init(1337);
    const ckv_h = try testing.allocator.alloc(f32, @intCast(rows * (lat + rope)));
    defer testing.allocator.free(ckv_h);
    for (ckv_h) |*v| v.* = @floatCast(rng.random().floatNorm(f64));
    const w_h = try testing.allocator.alloc(f32, @intCast(lat));
    defer testing.allocator.free(w_h);
    for (w_h) |*v| v.* = @floatCast(0.5 + rng.random().float(f64));

    const ckv = try o.own(try api.newData(ckv_h.ptr, &.{ rows, lat + rope }, .float32));
    const w = try o.own(try api.newData(w_h.ptr, &.{lat}, .float32));
    const ref = try run(es, ckv, w, lat, rope, 1e4, 1e-5, 10, .bfloat16);
    defer api.free(ref.c);
    defer api.free(ref.k_pe);
    var ref_q = try hy4_latent.packSymI8(es, ref.c, 16);
    defer ref_q.deinit();
    try api.eval(ref_q.codes);
    try api.eval(ref_q.scales);
    try api.eval(ref.k_pe);

    const c_dst = (try tensor_pages.ringBuffer(&.{ rows, lat }, .uint8, es)).array;
    defer api.free(c_dst);
    const s_dst = (try tensor_pages.ringBuffer(&.{ rows, groups }, .float16, es)).array;
    defer api.free(s_dst);
    const k_dst = (try tensor_pages.ringBuffer(&.{ rows, rope }, .bfloat16, es)).array;
    defer api.free(k_dst);
    const into: Into = .{ .c_dst = c_dst, .s_dst = s_dst, .k_dst = k_dst, .start_row = 0, .ring_len = rows };
    try testing.expect(intoApplies(es, ckv, w, lat, rope, into));
    try runInto(es, ckv, w, lat, rope, 1e4, 1e-5, 10, into);
    try api.eval(c_dst);
    try api.eval(s_dst);
    try api.eval(k_dst);
    try testing.expectEqualSlices(u8, try api.data(u8, ref_q.codes), try api.data(u8, c_dst));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(f16, ref_q.scales)), std.mem.sliceAsBytes(try api.data(f16, s_dst)));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(try api.data(u16, ref.k_pe)), std.mem.sliceAsBytes(try api.data(u16, k_dst)));
}
