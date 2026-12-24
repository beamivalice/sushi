//! Hy4.1 `sushi-int8` (`sym_i8_gs16`) latent KV pack/unpack, append, ring copy, and causal ring windows.
//! Stores compressed latent `c[512]` in 2 planes: `c_codes: uint8 [..., 512]` (two's-complement signed `int8_t`)
//! and `c_scales: float16 [..., 32]` (`gs = 16`, symmetric, zero bias), plus BF16 `k_pe[64]` (`704 B/tok/layer`).
//! Exact symmetric rounding and `f16` scale clamp (`[0x1p-24f, 515.5f]`) match
//! `src/kernels/dsv41/dsv41_pack_sym_i8.metal` & `dsv41_unpack_sym_i8.metal`.
const std = @import("std");
const api = @import("../tensor/api.zig");
const tensor_pages = @import("../tensor_pages.zig");
const kcfg = @import("hy4_row.zig");
const Arr = api.Arr;

pub const group_size: u32 = 16;
pub const append_rows_max: c_int = 16;

/// Two-plane `sym_i8` packed latent rows (`codes`: `[N, W]` uint8 bitcast `int8_t`, `scales`: `[N, W/G]` float16).
pub const Packed = struct {
    codes: Arr,
    scales: Arr,

    pub fn deinit(self: *Packed) void {
        api.free(self.codes);
        api.free(self.scales);
    }
};

/// Exact `sym_i8` pack matching `src/kernels/dsv41/dsv41_pack_sym_i8.metal`.
pub const pack_sym_i8_source: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\const size_t gid = size_t(thread_position_in_grid.x);
    \\const size_t ng = size_t(x_shape[0]) * size_t(x_shape[1]) / size_t(G);
    \\if (gid >= ng) return;
    \\const size_t base = gid * size_t(G);
    \\auto finite_x = [&](size_t i) {
    \\  const float v = float(x[i]);
    \\  return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u ? v : 0.0f;
    \\};
    \\float amax = 0.0f;
    \\for (uint k = 0; k < uint(G); ++k)
    \\  amax = metal::max(amax, metal::fabs(finite_x(base + k)));
    \\const half stored = amax == 0.0f ? half(0) :
    \\    half(metal::clamp(amax * (1.0f / 127.0f), 0x1p-24f, 515.5f));
    \\scales[gid] = stored;
    \\const float sc = float(stored);
    \\const float inv_s = sc > 0.0f ? 1.0f / sc : 0.0f;
    \\for (uint k = 0; k < uint(G); ++k) {
    \\  const float v = finite_x(base + k);
    \\  const float a = metal::min(metal::fabs(v), 127.0f * sc);
    \\  const int lo = int(metal::min(a * inv_s, 126.0f));
    \\  const float mid = (float(lo) + 0.5f) * sc;
    \\  const int q = lo + int(a > mid || (a == mid && (lo & 1)));
    \\  codes[base + k] = as_type<uchar>(char(v < 0.0f ? -q : q));
    \\}
;

/// Reads 4 consecutive `sym_i8` bytes (`uint32_t` word) times their group's `float16` scale into `float4`.
pub const source: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\uint col_w = thread_position_in_grid.x;
    \\uint out_row = thread_position_in_grid.y;
    \\uint src_row = GATHER ? uint(idx[size_t(out_row) * size_t(idx_strides[0])]) : out_row;
    \\const device uchar* row_c = codes + size_t(src_row) * size_t(codes_strides[0]) + size_t(col_w) * 4u;
    \\uint g = (col_w * 4u) / uint(GS);
    \\float s = float(scales[size_t(src_row) * size_t(scales_strides[0]) + size_t(g) * size_t(scales_strides[1])]);
    \\device float4* dst = reinterpret_cast<device float4*>(out + (size_t(out_row) * size_t(WORDS) + size_t(col_w)) * 4u);
    \\*dst = float4(
    \\  float(as_type<char>(row_c[0])) * s,
    \\  float(as_type<char>(row_c[1])) * s,
    \\  float(as_type<char>(row_c[2])) * s,
    \\  float(as_type<char>(row_c[3])) * s);
;

/// Range read returning `bfloat16` (4 values per thread).
pub const source_bf16: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\uint col_w = thread_position_in_grid.x;
    \\uint out_row = thread_position_in_grid.y;
    \\const device uchar* row_c = codes + size_t(out_row) * size_t(codes_strides[0]) + size_t(col_w) * 4u;
    \\uint g = (col_w * 4u) / uint(GS);
    \\float s = float(scales[size_t(out_row) * size_t(scales_strides[0]) + size_t(g) * size_t(scales_strides[1])]);
    \\device bfloat16_t* dst = out + (size_t(out_row) * size_t(WORDS) + size_t(col_w)) * 4u;
    \\dst[0] = static_cast<bfloat16_t>(float(as_type<char>(row_c[0])) * s);
    \\dst[1] = static_cast<bfloat16_t>(float(as_type<char>(row_c[1])) * s);
    \\dst[2] = static_cast<bfloat16_t>(float(as_type<char>(row_c[2])) * s);
    \\dst[3] = static_cast<bfloat16_t>(float(as_type<char>(row_c[3])) * s);
;

/// Packs `c` [rows, GROUPS*16] BF16 via `sym_i8_gs16` and writes `(c_dst, s_dst, pe_dst)` in place.
/// Each thread handles 4 consecutive values; 4 consecutive lanes (16 values) form one symmetric group.
pub const append_source: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\uint tid = thread_position_in_grid.x;
    \\uint row = thread_position_in_grid.y;
    \\uint start_row = uint(meta[0]);
    \\uint ring_len = uint(meta[1]);
    \\uint dst_row = ring_len > 0u ? ((start_row + row) % ring_len) : (start_row + row);
    \\uint words = uint(GROUPS) * 4u;
    \\if (tid < words) {
    \\  float xv[4];
    \\  float amax = 0.0f;
    \\  size_t base = (size_t(row) * size_t(words) + size_t(tid)) * 4u;
    \\  for (uint k = 0; k < 4u; ++k) {
    \\    float v = float(c[base + k]);
    \\    v = (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u ? v : 0.0f;
    \\    xv[k] = v;
    \\    amax = metal::max(amax, metal::fabs(v));
    \\  }
    \\  amax = metal::max(amax, simd_shuffle_xor(amax, ushort(1)));
    \\  amax = metal::max(amax, simd_shuffle_xor(amax, ushort(2)));
    \\  const half stored = amax == 0.0f ? half(0) :
    \\      half(metal::clamp(amax * (1.0f / 127.0f), 0x1p-24f, 515.5f));
    \\  const uint g = tid >> 2;
    \\  if ((tid & 3u) == 0u) {
    \\    s_dst[size_t(dst_row) * size_t(GROUPS) + size_t(g)] = stored;
    \\  }
    \\  const float sc = float(stored);
    \\  const float inv_s = sc > 0.0f ? 1.0f / sc : 0.0f;
    \\  device uchar* dst_c = c_dst + size_t(dst_row) * size_t(words * 4u) + size_t(tid) * 4u;
    \\  for (uint k = 0; k < 4u; ++k) {
    \\    const float v = xv[k];
    \\    const float a = metal::min(metal::fabs(v), 127.0f * sc);
    \\    const int lo = int(metal::min(a * inv_s, 126.0f));
    \\    const float mid = (float(lo) + 0.5f) * sc;
    \\    const int q = lo + int(a > mid || (a == mid && (lo & 1)));
    \\    dst_c[k] = as_type<uchar>(char(v < 0.0f ? -q : q));
    \\  }
    \\}
    \\for (uint j = tid; j < uint(ROPE); j += uint(GROUPS * 4u)) {
    \\  pe_dst[size_t(dst_row) * size_t(ROPE) + size_t(j)] = k_pe[size_t(row) * size_t(ROPE) + size_t(j)];
    \\}
;

/// Copies `rows` `sym_i8` rows `(c_codes, c_scales, k_pe)` between linear/ring stores in one launch.
pub const copy_ring_source: [:0]const u8 =
    \\const uint col = thread_position_in_grid.x;
    \\const uint r = thread_position_in_grid.y;
    \\const uint s0 = uint(meta[0]), d0 = uint(meta[1]), s_ring = uint(meta[2]), d_ring = uint(meta[3]);
    \\const uint s_row = s_ring > 0u ? ((s0 + r) % s_ring) : (s0 + r);
    \\const uint d_row = d_ring > 0u ? ((d0 + r) % d_ring) : (d0 + r);
    \\if (col < uint(WIDTH)) {
    \\  c_dst[size_t(d_row) * size_t(WIDTH) + size_t(col)] = c_src[size_t(s_row) * size_t(WIDTH) + size_t(col)];
    \\}
    \\if (col < uint(GROUPS)) {
    \\  s_dst[size_t(d_row) * size_t(GROUPS) + size_t(col)] = s_src[size_t(s_row) * size_t(GROUPS) + size_t(col)];
    \\}
    \\if (col < uint(ROPE)) {
    \\  pe_dst[size_t(d_row) * size_t(ROPE) + size_t(col)] = pe_src[size_t(s_row) * size_t(ROPE) + size_t(col)];
    \\}
;

/// Builds all `rows` (`2..append_rows_max`) causal ring-order windows `[rows, win, width]` f32 and
/// `[rows, win, rope]` bf16 in one launch from the post-update `sym_i8` ring plus `rows - 1` saved rows.
pub const ring_windows_source: [:0]const u8 =
    \\#pragma clang fp contract(off)
    \\uint col_w = thread_position_in_grid.x;
    \\uint s = thread_position_in_grid.y;
    \\uint r = thread_position_in_grid.z;
    \\uint p0_mod = uint(meta[0]);
    \\uint w_len = uint(meta[1]);
    \\uint d = (s + w_len - p0_mod) % w_len;
    \\bool use_saved = (d >= 1u) && (d < uint(ROWS)) && (r < d);
    \\float4 cv;
    \\if (use_saved) {
    \\  const device float4* src = reinterpret_cast<const device float4*>(saved_c + size_t(d - 1u) * size_t(saved_c_strides[0]) + size_t(col_w) * 4u);
    \\  cv = *src;
    \\} else {
    \\  const device uchar* row_c = codes + size_t(s) * size_t(codes_strides[0]) + size_t(col_w) * 4u;
    \\  uint g = (col_w * 4u) / uint(GS);
    \\  float sc = float(scales[size_t(s) * size_t(scales_strides[0]) + size_t(g) * size_t(scales_strides[1])]);
    \\  cv = float4(
    \\    float(as_type<char>(row_c[0])) * sc,
    \\    float(as_type<char>(row_c[1])) * sc,
    \\    float(as_type<char>(row_c[2])) * sc,
    \\    float(as_type<char>(row_c[3])) * sc);
    \\}
    \\device float4* cdst = reinterpret_cast<device float4*>(c_out + ((size_t(r) * size_t(w_len) + size_t(s)) * size_t(WORDS) + size_t(col_w)) * 4u);
    \\*cdst = cv;
    \\for (uint j = col_w; j < uint(ROPE); j += uint(WORDS)) {
    \\  bfloat16_t pv = use_saved
    \\      ? saved_pe[size_t(d - 1u) * size_t(saved_pe_strides[0]) + size_t(j) * size_t(saved_pe_strides[1])]
    \\      : k_pe[size_t(s) * size_t(k_pe_strides[0]) + size_t(j) * size_t(k_pe_strides[1])];
    \\  pe_out[(size_t(r) * size_t(w_len) + size_t(s)) * size_t(ROPE) + size_t(j)] = pv;
    \\}
;

var pack_kernel: ?api.Kernel = null;
var read_kernel: ?api.Kernel = null;
var read_kernel_bf16: ?api.Kernel = null;
var append_kernel: ?api.Kernel = null;
var copy_ring_kernel: ?api.Kernel = null;
var ring_windows_kernel: ?api.Kernel = null;

fn getPackKernel() !api.Kernel {
    if (pack_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_pack_sym_i8", &.{"x"}, &.{ "codes", "scales" }, pack_sym_i8_source, "", true, false);
    pack_kernel = k;
    return k;
}

fn getReadKernel(bf16_out: bool) !api.Kernel {
    if (bf16_out) {
        if (read_kernel_bf16) |k| return k;
    } else if (read_kernel) |k| return k;
    const all_ins = [_][]const u8{ "codes", "scales", "idx" };
    const ins = if (bf16_out) all_ins[0..2] else &all_ins;
    const k = try api.createKernel(
        if (bf16_out) "sushi_hy4_latent_read_bf16" else "sushi_hy4_latent_read",
        ins,
        &.{"out"},
        if (bf16_out) source_bf16 else source,
        "",
        false,
        false,
    );
    if (bf16_out) read_kernel_bf16 = k else read_kernel = k;
    return k;
}

fn getAppendKernel() !api.Kernel {
    if (append_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_latent_append", &.{ "c", "k_pe", "meta" }, &.{ "c_dst", "s_dst", "pe_dst" }, append_source, "", true, false);
    append_kernel = k;
    return k;
}

fn getCopyRingKernel() !api.Kernel {
    if (copy_ring_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_latent_copy_ring", &.{ "c_src", "s_src", "pe_src", "meta" }, &.{ "c_dst", "s_dst", "pe_dst" }, copy_ring_source, "", true, false);
    copy_ring_kernel = k;
    return k;
}

fn getRingWindowsKernel() !api.Kernel {
    if (ring_windows_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_latent_ring_windows", &.{ "codes", "scales", "k_pe", "saved_c", "saved_pe", "meta" }, &.{ "c_out", "pe_out" }, ring_windows_source, "", false, false);
    ring_windows_kernel = k;
    return k;
}

const PackKey = struct { rows: c_int, width: c_int, gs: c_int, dt: api.Dtype };
var pack_cfgs: kcfg.Cache(PackKey) = .{};

fn buildPack(k: PackKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const ng = @divExact(k.rows * k.width, k.gs);
    try cfg.addOutput(&.{ k.rows, k.width }, .uint8);
    try cfg.addOutput(&.{ k.rows, @divExact(k.width, k.gs) }, .float16);
    cfg.grid = .{ @max(ng, 1), 1, 1 };
    cfg.group = .{ @min(@max(ng, 1), 256), 1, 1 };
    try cfg.addTemplate("G", .{ .int = k.gs });
    try cfg.addTemplate("T", .{ .dtype = k.dt });
    return cfg;
}

/// Packs 2D `x` `[rows, width]` (BF16/F16/F32) into symmetric int8 codes (`uint8`) and `float16` scales.
pub fn packSymI8(_: api.Stream, x: Arr, gs: u32) !Packed {
    const sh = api.getShape(x);
    std.debug.assert(sh.len == 2 and gs >= 8 and gs % 8 == 0 and @rem(sh[1], @as(c_int, @intCast(gs))) == 0);
    const cfg = try pack_cfgs.get(.{ .rows = sh[0], .width = sh[1], .gs = @intCast(gs), .dt = api.dtype(x) }, buildPack);
    const out = try api.launch2(try getPackKernel(), &.{x}, cfg);
    return .{ .codes = out[0], .scales = out[1] };
}

const Key = struct { gather: bool, rows: c_int, words: c_int, gs: c_int, idx_dt: api.Dtype, bf16_out: bool = false };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const tg_x: c_int = @min(k.words, 128);
    const tg_y: c_int = @min(k.rows, @divTrunc(256, tg_x));
    try cfg.addOutput(&.{ k.rows, k.words * 4 }, if (k.bf16_out) .bfloat16 else .float32);
    cfg.grid = .{ k.words, k.rows, 1 };
    cfg.group = .{ tg_x, tg_y, 1 };
    try cfg.addTemplate("GATHER", .{ .boolean = k.gather });
    try cfg.addTemplate("WORDS", .{ .int = k.words });
    try cfg.addTemplate("GS", .{ .int = k.gs });
    return cfg;
}

fn commonApplies(s: api.Stream, codes: Arr, scales: Arr, gs: u32, bits: u8) bool {
    if (!api.streamIsGpu(s) or bits != 8 or gs < 4 or gs % 4 != 0) return false;
    if (api.dtype(codes) != .uint8 or api.dtype(scales) != .float16) return false;
    const cs = api.getShape(codes);
    const ss = api.getShape(scales);
    if (cs.len != 2 or ss.len != 2) return false;
    if (cs[0] <= 0 or cs[1] <= 0 or ss[0] != cs[0]) return false;
    const gsi: c_int = @intCast(gs);
    return @rem(cs[1], gsi) == 0 and ss[1] == @divExact(cs[1], gsi);
}

pub fn rangeApplies(s: api.Stream, codes: Arr, scales: Arr, gs: u32, bits: u8) bool {
    return commonApplies(s, codes, scales, gs, bits);
}

pub fn gatherApplies(s: api.Stream, codes: Arr, scales: Arr, idx: Arr, gs: u32, bits: u8) bool {
    if (!commonApplies(s, codes, scales, gs, bits)) return false;
    const is = api.getShape(idx);
    const dt = api.dtype(idx);
    return is.len == 1 and is[0] > 0 and (dt == .uint32 or dt == .int32);
}

fn launchRead(_: api.Stream, codes: Arr, scales: Arr, idx: Arr, gather_on: bool, rows: c_int, gs: u32, bf16_out: bool) !Arr {
    const words = @divExact(api.getShape(codes)[1], 4);
    const cfg = try cfgs.get(.{ .gather = gather_on, .rows = rows, .words = words, .gs = @intCast(gs), .idx_dt = api.dtype(idx), .bf16_out = bf16_out }, build);
    const all_ins = [_]Arr{ codes, scales, idx };
    const ins = if (bf16_out) all_ins[0..2] else &all_ins;
    return api.launch1(try getReadKernel(bf16_out), ins, cfg);
}

/// Every stored `sym_i8` row dequantized to f32: `[rows, width]`. Caller frees result.
pub fn range(s: api.Stream, codes: Arr, scales: Arr, gs: u32) !Arr {
    return launchRead(s, codes, scales, codes, false, api.getShape(codes)[0], gs, false);
}

/// Every stored `sym_i8` row dequantized to BF16: `[rows, width]`. Caller frees result.
pub fn rangeBf16(s: api.Stream, codes: Arr, scales: Arr, gs: u32) !Arr {
    return launchRead(s, codes, scales, codes, false, api.getShape(codes)[0], gs, true);
}

/// Gathered `sym_i8` rows at `idx` dequantized to f32: `[idx.len, width]`. Caller frees result.
pub fn gather(s: api.Stream, codes: Arr, scales: Arr, idx: Arr, gs: u32) !Arr {
    return launchRead(s, codes, scales, idx, true, api.getShape(idx)[0], gs, false);
}

const AppendKey = struct { rows: c_int, groups: c_int, rope: c_int };
var append_cfgs: kcfg.Cache(AppendKey) = .{};

fn buildAppend(k: AppendKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const gx = k.groups * 4;
    try cfg.addOutput(&.{ 1, k.groups * 16 }, .uint8);
    try cfg.addOutput(&.{ 1, k.groups }, .float16);
    try cfg.addOutput(&.{ 1, k.rope }, .bfloat16);
    cfg.grid = .{ gx, k.rows, 1 };
    cfg.group = .{ @min(gx, 256), 1, 1 };
    try cfg.addTemplate("GROUPS", .{ .int = k.groups });
    try cfg.addTemplate("ROPE", .{ .int = k.rope });
    return cfg;
}

pub fn appendApplies(s: api.Stream, c: Arr, k_pe: Arr, gs: u32, bits: u8, ring_len: c_int) bool {
    if (api.dtype(c) != .bfloat16 or api.dtype(k_pe) != .bfloat16) return false;
    const cs = api.getShape(c);
    const ps = api.getShape(k_pe);
    if (cs.len != 2 or ps.len != 2 or ps[0] != cs[0]) return false;
    return appendFits(s, cs[0], cs[1], ps[1], gs, bits, ring_len);
}

pub fn appendFits(s: api.Stream, rows: c_int, width: c_int, rope: c_int, gs: u32, bits: u8, ring_len: c_int) bool {
    if (!api.isStream(s) or bits != 8 or gs != group_size) return false;
    if (rows < 1 or rows > append_rows_max) return false;
    if (width <= 0 or @rem(width, @as(c_int, @intCast(group_size))) != 0 or rope <= 0) return false;
    if (ring_len < 0 or (ring_len > 0 and rows > ring_len)) return false;
    return true;
}

/// Packs `c` via `sym_i8_gs16` and writes `(c_dst, s_dst, pe_dst)` at `start_row` (`ring_len > 0` wraps).
pub fn append(_: api.Stream, c: Arr, k_pe: Arr, dsts: []const Arr, start_row: c_int, ring_len: c_int) !void {
    std.debug.assert(dsts.len == 3);
    const cs = api.getShape(c);
    const groups = @divExact(cs[1], @as(c_int, @intCast(group_size)));
    const rope = api.getShape(k_pe)[1];
    const cfg = try append_cfgs.get(.{ .rows = cs[0], .groups = groups, .rope = rope }, buildAppend);
    const mv = [_]i32{ start_row, ring_len };
    const meta = try api.newData(&mv, &.{2}, .int32);
    defer api.free(meta);
    try api.launchInPlace(try getAppendKernel(), &.{ c, k_pe, meta }, cfg, dsts);
}

const CopyRingKey = struct { rows: c_int, width: c_int, groups: c_int, rope: c_int };
var copy_ring_cfgs: kcfg.Cache(CopyRingKey) = .{};

fn buildCopyRing(k: CopyRingKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const gx = @max(@max(k.width, k.groups), k.rope);
    const tg_x = @min(gx, 128);
    const tg_y = @min(k.rows, @divTrunc(256, tg_x));
    try cfg.addOutput(&.{ 1, k.width }, .uint8);
    try cfg.addOutput(&.{ 1, k.groups }, .float16);
    try cfg.addOutput(&.{ 1, k.rope }, .bfloat16);
    cfg.grid = .{ gx, k.rows, 1 };
    cfg.group = .{ tg_x, tg_y, 1 };
    try cfg.addTemplate("WIDTH", .{ .int = k.width });
    try cfg.addTemplate("GROUPS", .{ .int = k.groups });
    try cfg.addTemplate("ROPE", .{ .int = k.rope });
    return cfg;
}

pub fn copyRingApplies(s: api.Stream, c_src: Arr, s_src: Arr, pe_src: Arr, rows: c_int) bool {
    if (!api.isStream(s) or rows <= 0) return false;
    if (api.dtype(c_src) != .uint8 or api.dtype(s_src) != .float16 or api.dtype(pe_src) != .bfloat16) return false;
    const cs = api.getShape(c_src);
    const ss = api.getShape(s_src);
    const ps = api.getShape(pe_src);
    return cs.len == 2 and ss.len == 2 and ps.len == 2 and
        cs[0] > 0 and ss[0] == cs[0] and ps[0] == cs[0] and
        cs[1] > 0 and ss[1] > 0 and ps[1] > 0;
}

pub fn copyRing(_: api.Stream, srcs: [3]Arr, dsts: [3]Arr, rows: c_int, src_start: c_int, dst_start: c_int, src_ring: c_int, dst_ring: c_int) !void {
    const width = api.getShape(srcs[0])[1];
    const groups = api.getShape(srcs[1])[1];
    const rope = api.getShape(srcs[2])[1];
    const cfg = try copy_ring_cfgs.get(.{ .rows = rows, .width = width, .groups = groups, .rope = rope }, buildCopyRing);
    const mv = [_]i32{ src_start, dst_start, src_ring, dst_ring };
    const meta = try api.newData(&mv, &.{4}, .int32);
    defer api.free(meta);
    try api.launchInPlace(try getCopyRingKernel(), &.{ srcs[0], srcs[1], srcs[2], meta }, cfg, &dsts);
}

const RingWindowsKey = struct { rows: c_int, win: c_int, words: c_int, gs: c_int, rope: c_int };
var ring_windows_cfgs: kcfg.Cache(RingWindowsKey) = .{};

fn buildRingWindows(k: RingWindowsKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const tg_x: c_int = @min(k.words, 128);
    const tg_y: c_int = @min(k.win, @divTrunc(256, tg_x));
    try cfg.addOutput(&.{ k.rows, k.win, k.words * 4 }, .float32);
    try cfg.addOutput(&.{ k.rows, k.win, k.rope }, .bfloat16);
    cfg.grid = .{ k.words, k.win, k.rows };
    cfg.group = .{ tg_x, tg_y, 1 };
    try cfg.addTemplate("ROWS", .{ .int = k.rows });
    try cfg.addTemplate("WORDS", .{ .int = k.words });
    try cfg.addTemplate("GS", .{ .int = k.gs });
    try cfg.addTemplate("ROPE", .{ .int = k.rope });
    return cfg;
}

pub fn ringWindowsFits(s: api.Stream, width: c_int, rope: c_int, gs: u32, bits: u8) bool {
    if (!api.streamIsGpu(s) or !api.isStream(s) or bits != 8 or gs < 4 or gs % 4 != 0) return false;
    return width > 0 and @rem(width, @as(c_int, @intCast(gs))) == 0 and rope > 0;
}

pub fn ringWindows(
    _: api.Stream,
    codes: Arr,
    scales: Arr,
    k_pe: Arr,
    saved_c: Arr,
    saved_pe: Arr,
    p0: c_int,
    rows: c_int,
    win: c_int,
    gs: u32,
) !struct { c: Arr, pe: Arr } {
    const words = @divExact(api.getShape(codes)[1], 4);
    const rope = api.getShape(k_pe)[1];
    const cfg = try ring_windows_cfgs.get(.{ .rows = rows, .win = win, .words = words, .gs = @intCast(gs), .rope = rope }, buildRingWindows);
    const mv = [_]i32{ @mod(p0, win), win };
    const meta = try api.newData(&mv, &.{2}, .int32);
    defer api.free(meta);
    const out = try api.launch2(try getRingWindowsKernel(), &.{ codes, scales, k_pe, saved_c, saved_pe, meta }, cfg);
    return .{ .c = out[0], .pe = out[1] };
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const Ops = @import("../tensor_ops.zig").Ops;

fn packSymI8Host(x: []const f32, width: usize, gs: usize, out_codes: []i8, out_scales: []f16) void {
    const rows = x.len / width;
    const groups = width / gs;
    for (0..rows) |r| {
        for (0..groups) |g| {
            const base = r * width + g * gs;
            var amax: f32 = 0.0;
            for (0..gs) |k| {
                const v = if (std.math.isFinite(x[base + k])) x[base + k] else 0.0;
                amax = @max(amax, @abs(v));
            }
            const stored: f16 = if (amax == 0.0) 0 else @floatCast(std.math.clamp(amax * (1.0 / 127.0), 0x1p-24, 515.5));
            out_scales[r * groups + g] = stored;
            const sc: f32 = @floatCast(stored);
            const inv_s: f32 = if (sc > 0.0) 1.0 / sc else 0.0;
            for (0..gs) |k| {
                const v = if (std.math.isFinite(x[base + k])) x[base + k] else 0.0;
                const a = @min(@abs(v), 127.0 * sc);
                const lo: i32 = @intFromFloat(@min(a * inv_s, 126.0));
                const mid: f32 = (@as(f32, @floatFromInt(lo)) + 0.5) * sc;
                const q: i32 = lo + @intFromBool(a > mid or (a == mid and (lo & 1) != 0));
                out_codes[base + k] = @intCast(if (v < 0.0) -q else q);
            }
        }
    }
}

test "hy4 latent sym_i8_gs16: pack, range (f32/bf16), gather, append, copyRing match exact CPU ref" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    var o: Ops = .{ .s = es };
    defer o.deinit();

    const rows: usize = 8;
    const width: usize = 512;
    const rope: usize = 64;
    const groups = width / group_size;
    var rng = std.Random.DefaultPrng.init(42);
    const host_x = try testing.allocator.alloc(f32, rows * width);
    defer testing.allocator.free(host_x);
    for (host_x) |*v| v.* = @floatCast(rng.random().floatNorm(f64) * 3.0);
    // Test exact zero group and tie edge.
    @memset(host_x[0..group_size], 0.0);

    const x_f32 = try o.own(try api.newData(host_x.ptr, &.{ @intCast(rows), @intCast(width) }, .float32));
    const x_bf = try o.cast(x_f32, .bfloat16);
    try api.eval(x_bf);
    const bf_f32 = try o.cast(x_bf, .float32);
    try api.eval(bf_f32);
    const bf_host = try api.data(f32, bf_f32);

    const want_codes = try testing.allocator.alloc(i8, rows * width);
    defer testing.allocator.free(want_codes);
    const want_scales = try testing.allocator.alloc(f16, rows * groups);
    defer testing.allocator.free(want_scales);
    packSymI8Host(bf_host, width, group_size, want_codes, want_scales);

    var p = try packSymI8(es, x_bf, group_size);
    defer p.deinit();
    try api.eval(p.codes);
    try api.eval(p.scales);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_codes), try api.data(u8, p.codes));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_scales), std.mem.sliceAsBytes(try api.data(f16, p.scales)));

    // Range f32 read matches exact char * f16_scale.
    try testing.expect(rangeApplies(es, p.codes, p.scales, group_size, 8));
    const got_r = try o.own(try range(es, p.codes, p.scales, group_size));
    try api.eval(got_r);
    const got_rf = try api.data(f32, got_r);
    for (0..rows) |r| for (0..width) |c_i| {
        const sc: f32 = @floatCast(want_scales[r * groups + c_i / group_size]);
        const want_v = @as(f32, @floatFromInt(want_codes[r * width + c_i])) * sc;
        try testing.expectEqual(want_v, got_rf[r * width + c_i]);
    };

    // Gather read matches picked rows.
    const idx_host = [_]u32{ 5, 0, 7, 5, 2 };
    const idx = try o.own(try api.newData(&idx_host, &.{idx_host.len}, .uint32));
    try testing.expect(gatherApplies(es, p.codes, p.scales, idx, group_size, 8));
    const got_g = try o.own(try gather(es, p.codes, p.scales, idx, group_size));
    try api.eval(got_g);
    const got_gf = try api.data(f32, got_g);
    for (idx_host, 0..) |sr, dr| for (0..width) |c_i| {
        try testing.expectEqual(got_rf[sr * width + c_i], got_gf[dr * width + c_i]);
    };

    // Append into ring buffer matches packSymI8 byte for byte.
    const pe_host = try testing.allocator.alloc(f32, rows * rope);
    defer testing.allocator.free(pe_host);
    for (pe_host) |*v| v.* = @floatCast(rng.random().floatNorm(f64));
    const pe_bf = try o.cast(try o.own(try api.newData(pe_host.ptr, &.{ @intCast(rows), @intCast(rope) }, .float32)), .bfloat16);
    try api.eval(pe_bf);

    const ring_c = (try tensor_pages.ringBuffer(&.{ @intCast(rows), @intCast(width) }, .uint8, es)).array;
    defer api.free(ring_c);
    const ring_s = (try tensor_pages.ringBuffer(&.{ @intCast(rows), @intCast(groups) }, .float16, es)).array;
    defer api.free(ring_s);
    const ring_pe = (try tensor_pages.ringBuffer(&.{ @intCast(rows), @intCast(rope) }, .bfloat16, es)).array;
    defer api.free(ring_pe);
    try testing.expect(appendApplies(es, x_bf, pe_bf, group_size, 8, @intCast(rows)));
    try append(es, x_bf, pe_bf, &.{ ring_c, ring_s, ring_pe }, 0, @intCast(rows));
    try api.eval(ring_c);
    try api.eval(ring_s);
    try api.eval(ring_pe);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_codes), try api.data(u8, ring_c));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_scales), std.mem.sliceAsBytes(try api.data(f16, ring_s)));
}
