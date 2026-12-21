//! Shared EXL3 / STQ metallib constants, threadgroup capacity guards (`tg_caps`), function-constant
//! slot assignments, unified FC codebook header emission, and build-time MSL rewrite helpers.
//! Tier 0 leaf under `src/tensor/metallib_exl3*.zig`.
const std = @import("std");
const custom = @import("metallib_custom.zig");
const spec = @import("metallib_spec.zig");
const exl3_mod = @import("sushi_exl3");
const format = exl3_mod.format;
const tables = exl3_mod.codebook_tables;
const src_f16 = exl3_mod.kernels_source_f16;
const kernel_src = exl3_mod.kernel_source;
const project_rows = exl3_mod.project_rows;
const Dtype = custom.Dtype;
const KernelSpec = custom.KernelSpec;
const ParamSpec = custom.ParamSpec;
const InputSlot = custom.InputSlot;
const OutputSlot = custom.OutputSlot;
const CtVal = custom.CtVal;
const TypeRef = custom.TypeRef;
const RuntimeTarg = custom.RuntimeTarg;

/// Fixed capacities substituted into Metal threadgroup/register arrays when template dimensions
/// are folded into `[[function_constant]]`s. Both build-time MSL rewriting (`fcCleanSource`,
/// `srcClampedMidDown`, `transformRowsSource`) and runtime `fc_filter` checks read exclusively
/// from this table so no kernel can silently overflow threadgroup SRAM.
pub const tg_caps = struct {
    pub const topk: i32 = 32;
    pub const topk_fused: i32 = 31;
    pub const experts: i32 = 512;
    pub const pair_prepared: i32 = 7680;
    pub const down_prepared: i32 = 4096;
    pub const clamped_mid_prepared: i32 = 8192;
    pub const rows_prep_halves: i32 = 4096; // PREP_F = 2048 float32 = 4096 half
    pub const rms_fin: i32 = 4096;
    pub const rms_kfin: i32 = 2048;
    pub const expand_hc: i32 = 8;
};

pub fn capTopk(targs: []const RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    return topk >= 1 and topk <= tg_caps.topk;
}

pub fn capTopkFused(targs: []const RuntimeTarg) bool {
    const topk = findIntTarg(targs, "TOPK") orelse return false;
    return topk >= 1 and topk <= tg_caps.topk_fused;
}

pub fn capExperts(targs: []const RuntimeTarg) bool {
    const experts = findIntTarg(targs, "EXPERTS") orelse return false;
    return experts >= 1 and experts <= tg_caps.experts;
}

pub fn capPairPrepared(targs: []const RuntimeTarg) bool {
    const idim = findIntTarg(targs, "IDIM") orelse return false;
    const nsplit = findIntTarg(targs, "NSPLIT") orelse return false;
    if (idim <= 0 or nsplit <= 0 or @rem(idim, nsplit) != 0) return false;
    const kspan = @divExact(@as(i64, idim), @as(i64, nsplit));
    return @rem(kspan, 128) == 0 and 2 * kspan <= tg_caps.pair_prepared;
}

pub fn capDownPrepared(targs: []const RuntimeTarg) bool {
    const idim = findIntTarg(targs, "IDIM") orelse return false;
    return idim > 0 and idim <= tg_caps.down_prepared;
}

pub fn capDownDevicePrepared(targs: []const RuntimeTarg) bool {
    const idim = findIntTarg(targs, "IDIM") orelse return false;
    return idim > 0 and @rem(idim, 128) == 0;
}

pub fn capClampedMidDown(targs: []const RuntimeTarg) bool {
    const idim = findIntTarg(targs, "IDIM") orelse return false;
    return idim > 0 and idim <= tg_caps.clamped_mid_prepared;
}

pub fn capRmsNorm(targs: []const RuntimeTarg) bool {
    const norm = findIntTarg(targs, "NORM") orelse return false;
    return norm >= 1 and norm <= tg_caps.rms_fin;
}

pub fn capRmsRing(targs: []const RuntimeTarg) bool {
    const norm = findIntTarg(targs, "NORM") orelse return false;
    const kv_d = findIntTarg(targs, "KV_D") orelse return false;
    return norm >= 1 and norm <= tg_caps.rms_fin and kv_d >= 1 and kv_d <= tg_caps.rms_kfin;
}

pub fn capExpandHc(targs: []const RuntimeTarg) bool {
    const hc = findIntTarg(targs, "HC") orelse return false;
    return hc >= 1 and hc <= tg_caps.expand_hc;
}

pub const fc_b_mode: u32 = 34; // Part B SIMD mode: 0=lane, 1=one, 2=shared_rows(2), 3=shared_rows(3), 4=shared_rows(4)

pub const fc_b_pair1_mask1: u32 = 35; // Part B PAIR1 mask1 (0 when Part B is scalar)

pub const fc_cb_kind: u32 = 36; // 0=mul1, 1=mcg, 2=hash_mask (Part A)

pub const fc_win_mask: u32 = 37; // uint bitcast to i32 (Part A)

pub const fc_hash_mult: u32 = 38; // uint bitcast to i32 (Part A single-rate scalar)

pub const fc_hash_mask: u32 = 39; // uint bitcast to i32 (Part A single-rate scalar)

pub const fc_table_id: u32 = 40; // 0=alpha, 1=spec1-w15, 2=spec1-w16, 3=std1 (Part A mixed)

// Single-rate PAIR1 reuses slots 36, 38, 39, 40 (unused by PAIR1) for its 4 per-rate pair constants.
pub const fc_pair1_rot: u32 = fc_cb_kind;

pub const fc_pair1_mult: u32 = fc_hash_mult;

pub const fc_pair1_mask0: u32 = fc_hash_mask;

pub const fc_pair1_mask1: u32 = fc_table_id;

pub const fc_clamp_limit: u32 = 41; // non-negative int: 0 unclamped, 1..128 pre-SiLU, 256+L post-SiLU (rg_mid / rg_down / fz_mid / rg_fold_down)

pub const post_silu_clamp_bias: i32 = src_f16.POST_SILU_CLAMP_BIAS;

pub const fc_b_cb_kind: u32 = 42; // Part B scalar cb_kind

pub const fc_b_win_mask: u32 = 43; // Part B win_mask

pub const fc_b_hash_mult: u32 = 44; // Part B scalar hash_mult

pub const fc_b_hash_mask: u32 = 45; // Part B scalar hash_mask

// Secondary (Part B) PAIR1 reuses slots 42, 44, 45 plus dedicated slot 35 (`fc_b_pair1_mask1`).
pub const fc_b_pair1_rot: u32 = fc_b_cb_kind;

pub const fc_b_pair1_mult: u32 = fc_b_hash_mult;

pub const fc_b_pair1_mask0: u32 = fc_b_hash_mask;

pub const fc_rate_mask_g: u32 = 46; // Active rate-index bitmask for gate/down mixed-rate switch

pub const fc_rate_mask_u: u32 = 47; // Active rate-index bitmask for up mixed-rate switch

pub const fc_a_is_pair1: u32 = spec.fc_bool_base + 11; // FC_B11 (index 59): Part A PAIR1 vs scalar selector

pub const fc_a_is_pair1_b: u32 = fc_a_is_pair1 - spec.fc_bool_base;

pub const fc_fold_out: u32 = spec.fc_bool_base + 12; // FC_B12 (index 60)

pub const fc_tile_major: u32 = spec.fc_bool_base + 13; // FC_B13 (index 61)

pub const fc_b_fold_out: u32 = spec.fc_bool_base + 14; // FC_B14 (index 62)

pub const fc_b_is_pair1: u32 = spec.fc_bool_base + 15; // FC_B15 (index 63): Part B PAIR1 vs scalar selector

/// Served & tested scalar rates for mixed-rate switches (`rg_simd`, Part A of `fz_*` / `rg_fold_*`) (30 values).
pub const served_scalar_rates = [_]i32{
    16,  18,  20, 22,
    24,  26,  28, 30,
    32,  34,  36, 38,
    40,  42,  44, 46,
    48,  50,  52, 54,
    56,  58,  60, 62,
    64,  72,  80, 96,
    112, 128,
};

pub fn admittedSingleRate(cb: format.Codebook, n: u32) bool {
    if (cb == .pair1) return format.pair1Pair(.{ .n = n }) != null;
    return n >= format.Rate.min_n and n <= format.Rate.max_n and (n & 1) == 0;
}

pub fn fix(d: Dtype) TypeRef {
    return .{ .fixed = d };
}

pub fn par(n: []const u8) TypeRef {
    return .{ .param = n };
}

pub fn inSlot(n: []const u8, ty: TypeRef) InputSlot {
    return .{ .name = n, .ty = ty };
}

pub fn idxSlot(n: []const u8) InputSlot {
    return .{ .name = n, .ty = fix(.uint32), .allow_i32_as_u32 = true };
}

pub fn outSlot(n: []const u8, ty: TypeRef) OutputSlot {
    return .{ .name = n, .ty = ty };
}

pub fn fcInt(n: []const u8) ParamSpec {
    return .{ .name = n, .kind = .fc_int };
}

pub fn fcIntDefault(n: []const u8, val: i32) ParamSpec {
    return .{ .name = n, .kind = .fc_int, .default_int = val };
}

pub fn fcIntIn(n: []const u8, ints: []const i32) ParamSpec {
    return .{ .name = n, .kind = .fc_int, .ints = ints };
}

pub fn ign(n: []const u8) ParamSpec {
    return .{ .name = n, .kind = .ignored };
}

pub const floats = [_]Dtype{ .float16, .bfloat16, .float32 };

pub const bf_f16 = [_]Dtype{ .bfloat16, .float16 };

pub const bf_f32 = [_]Dtype{ .bfloat16, .float32 };

pub fn replaceOnceAlloc(a: std.mem.Allocator, src: []const u8, old: []const u8, new: []const u8) ![]u8 {
    const at = std.mem.indexOf(u8, src, old) orelse std.debug.panic("metallib_exl3: missing anchor '{s}'", .{old});
    if (std.mem.indexOf(u8, src[at + old.len ..], old) != null) std.debug.panic("metallib_exl3: duplicate anchor '{s}'", .{old});
    return std.mem.concat(a, u8, &.{ src[0..at], new, src[at + old.len ..] });
}

pub fn replaceAllAlloc(a: std.mem.Allocator, src: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, src, old) == null) std.debug.panic("metallib_exl3: missing anchor '{s}'", .{old});
    return std.mem.replaceOwned(u8, a, src, old, new);
}

pub fn replaceOptAlloc(a: std.mem.Allocator, src: []const u8, old: []const u8, new: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, src, old) == null) return a.dupe(u8, src);
    return std.mem.replaceOwned(u8, a, src, old, new);
}

fn isIdentStart(c: u8) bool {
    return std.ascii.isAlphabetic(c) or c == '_';
}

fn isIdent(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// Same identifier renamer as `src/exl3/fuse.zig:renameB` for build-time fused sources/headers.
pub fn renamePartB(
    a: std.mem.Allocator,
    src: []const u8,
    io_names: []const []const u8,
    int_names: []const []const u8,
    rewrite_tgp: bool,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (std.ascii.isDigit(c)) {
            const start = i;
            while (i < src.len and isIdent(src[i])) i += 1;
            try out.appendSlice(a, src[start..i]);
            continue;
        }
        if (!isIdentStart(c)) {
            try out.append(a, c);
            i += 1;
            continue;
        }
        const start = i;
        while (i < src.len and isIdent(src[i])) i += 1;
        const word = src[start..i];
        const member = start > 0 and src[start - 1] == '.';
        if (member) {
            try out.appendSlice(a, word);
        } else if (rewrite_tgp and std.mem.eql(u8, word, "threadgroup_position_in_grid")) {
            try out.appendSlice(a, "fz_tgp");
        } else if (std.mem.startsWith(u8, word, "exl3_") or std.mem.startsWith(u8, word, "EXL3_")) {
            try out.appendSlice(a, "sx_");
            try out.appendSlice(a, word);
        } else if (io_hit: for (io_names) |n| {
            if (std.mem.eql(u8, n, word)) break :io_hit true;
            inline for (.{ "_shape", "_strides", "_ndim" }) |suffix| {
                if (std.mem.endsWith(u8, word, suffix) and std.mem.eql(u8, n, word[0 .. word.len - suffix.len])) break :io_hit true;
            }
        } else false) {
            try out.appendSlice(a, "s_");
            try out.appendSlice(a, word);
        } else if (for (int_names) |n| {
            if (std.mem.eql(u8, n, word)) break true;
        } else false) {
            try out.appendSlice(a, "S_");
            try out.appendSlice(a, word);
        } else {
            try out.appendSlice(a, word);
        }
    }
    return out.toOwnedSlice(a);
}

pub const CodecHeaderOpts = struct {
    mixed_rate: bool = false,
    secondary: bool = false,
    fc_nhw: bool = false,
};

fn emitPair1RowsTable(out: *std.ArrayList(u8), a: std.mem.Allocator) !void {
    try out.appendSlice(a,
        \\struct exl3_pair_row { uint mult; uint rot; uint mask0; uint mask1; };
        \\__attribute__((always_inline)) static inline constexpr exl3_pair_row exl3_pair_row_at(uint n) {
        \\  switch (n) {
        \\
    );
    var n: u32 = format.Rate.min_n;
    while (n <= format.Rate.max_n) : (n += 2) {
        const p = format.pair1Pair(.{ .n = n }) orelse continue;
        try out.print(a, "    case {d}u: return {{0x{X}u, {d}u, 0x{X}u, 0x{X}u}};\n", .{ n, p.mult, p.rot, p.mask0, p.mask1 });
    }
    try out.appendSlice(a,
        \\  }
        \\  return {0u, 0u, 0u, 0u};
        \\}
        \\
    );
}

fn emitMixedHashTables(out: *std.ArrayList(u8), a: std.mem.Allocator) !void {
    const alpha = format.Codebook.alpha.hashMask().?;
    try out.appendSlice(a,
        \\struct exl3_hash_row { uint mult; uint mask; };
        \\__attribute__((always_inline)) static inline exl3_hash_row exl3_hash_row_at(int tid, uint n) {
        \\  if (tid == 0) {
        \\
    );
    try out.print(a, "    return {{0x{X}u, 0x{X}u}};\n", .{ alpha.mult, alpha.mask });
    try out.appendSlice(a, "  }\n");

    const table_names = [_]struct { id: u32, name: []const u8 }{
        .{ .id = 1, .name = "spec1-w15" },
        .{ .id = 2, .name = "spec1-w16" },
        .{ .id = 3, .name = "std1" },
    };
    for (table_names) |tn| {
        const tbl = tables.lookup(tn.name).?;
        try out.print(a, "  if (tid == {d}) {{\n    switch (n) {{\n", .{tn.id});
        for (tbl.rows, 0..) |r, i| {
            try out.print(a, "      case {d}u: return {{0x{X}u, 0x{X}u}};\n", .{ tbl.rateOf(i).n, r[0], r[1] });
        }
        try out.appendSlice(a, "      default: return {0u, 0u};\n    }\n  }\n");
    }
    try out.appendSlice(a, "  return {0u, 0u};\n}\n");
}

pub fn buildCodecHeader(a: std.mem.Allocator, opts: CodecHeaderOpts) ![]u8 {
    var raw: std.ArrayList(u8) = .empty;
    errdefer raw.deinit(a);

    const cb_fc = if (opts.secondary) fc_b_cb_kind else fc_cb_kind;
    const win_fc = if (opts.secondary) fc_b_win_mask else fc_win_mask;
    const mult_fc = if (opts.secondary) fc_b_hash_mult else fc_hash_mult;
    const mask_fc = if (opts.secondary) fc_b_hash_mask else fc_hash_mask;
    const p1_rot = if (opts.secondary) fc_b_pair1_rot else fc_pair1_rot;
    const p1_mult = if (opts.secondary) fc_b_pair1_mult else fc_pair1_mult;
    const p1_mask0 = if (opts.secondary) fc_b_pair1_mask0 else fc_pair1_mask0;
    const p1_mask1 = if (opts.secondary) fc_b_pair1_mask1 else fc_pair1_mask1;
    const fold_b = (if (opts.secondary) fc_b_fold_out else fc_fold_out) - spec.fc_bool_base;
    const p1_b = (if (opts.secondary) fc_b_is_pair1 else fc_a_is_pair1) - spec.fc_bool_base;

    try raw.print(a, "#define EXL3_WIN_MASK as_type<uint>(FC_I{d})\n", .{win_fc});
    try raw.appendSlice(a, kernel_src.WINDOW_MACROS);
    if (opts.fc_nhw) {
        // Unified single-rate FC header (Part A via FC_B11, Part B via FC_B15): serves BOTH scalar
        // (mul1/mcg/alpha/spec1/std1) and PAIR1, dead-code-eliminated at PSO specialization time.
        std.debug.assert(!opts.mixed_rate);
        try raw.print(a,
            \\#define EXL3_LANE_FIRST (FC_B{d} ? 1u : 0u)
            \\__attribute__((always_inline)) static inline half2 exl3_unscaled_fc(uint2 cw, uint) {{
            \\  if (FC_B{d}) {{
            \\    const uint c = cw.y & as_type<uint>(FC_I{d});
            \\    const uint p = c * as_type<uint>(FC_I{d});
            \\    const half4 h = as_type<half4>(uint2(p & as_type<uint>(FC_I{d}), rotate(p, as_type<uint>(FC_I{d})) & as_type<uint>(FC_I{d})));
            \\    return h.xz + h.yw;
            \\  }}
            \\  cw &= uint2(as_type<uint>(FC_I{d}));
            \\  if (FC_I{d} == 2) {{
            \\    const half4 h = as_type<half4>((cw * uint2(as_type<uint>(FC_I{d}))) & uint2(as_type<uint>(FC_I{d})));
            \\    return half2(h.x + h.y, h.z + h.w);
            \\  }} else if (FC_I{d} == 1) {{
            \\    const uint2 r = ((cw * uint2(0xCBAC1FEDu)) & uint2(0x8FFF8FFFu)) ^ uint2(0x3B603B60u);
            \\    const half4 h = as_type<half4>(r);
            \\    return half2(h.x + h.y, h.z + h.w);
            \\  }} else {{
            \\    const uint2 mixed = cw * uint2(0x83DCD12Du);
            \\    const uint2 pair_sums = (mixed & uint2(0x00FF00FFu)) + ((mixed >> uint2(8u)) & uint2(0x00FF00FFu));
            \\    const uint2 byte_sum = uint2(0x6400u) + (pair_sums & uint2(0xFFFFu)) + (pair_sums >> uint2(16u));
            \\    const half2 h = as_type<half2>(ushort2(byte_sum));
            \\    return fma(h, as_type<half2>(ushort2(0x1EEEu)), as_type<half2>(ushort2(0xC931u)));
            \\  }}
            \\}}
            \\__attribute__((always_inline)) static inline half2 exl3_pairh_fc(uint2 cw, uint N) {{
            \\  return (FC_B{d} || FC_I{d} == 2) ? (exl3_unscaled_fc(cw, N) * half2(4096.0h)) : exl3_unscaled_fc(cw, N);
            \\}}
            \\__attribute__((always_inline)) static inline half2 exl3_mma_pairh_fc(uint2 cw, uint N) {{
            \\  return ((FC_B{d} || FC_I{d} == 2) && FC_B{d}) ? exl3_unscaled_fc(cw, N) : exl3_pairh_fc(cw, N);
            \\}}
            \\__attribute__((always_inline)) static inline float2 exl3_decode2_fc(uint2 cw, uint N) {{
            \\  return ((FC_B{d} || FC_I{d} == 2) && FC_B{d}) ? float2(exl3_unscaled_fc(cw, N)) : float2(exl3_pairh_fc(cw, N));
            \\}}
            \\__attribute__((always_inline)) static inline float exl3_out(float v) {{
            \\  return ((FC_B{d} || FC_I{d} == 2) && FC_B{d}) ? (v * 4096.0f) : v;
            \\}}
            \\__attribute__((always_inline)) static inline float exl3_slot_fc(thread const ushort *cw, uint slot, uint N) {{
            \\  if (FC_B{d}) {{
            \\    const float2 w = exl3_decode2_fc(uint2(0u, uint(cw[slot | 1u])), N);
            \\    return (slot & 1u) != 0u ? w.y : w.x;
            \\  }}
            \\  return exl3_decode2_fc(uint2(uint(cw[slot]), 0u), N).x;
            \\}}
            \\__attribute__((always_inline)) static inline bool exl3_fold4096_fc() {{ return (FC_B{d} || FC_I{d} == 2) && FC_B{d}; }}
            \\#define exl3_pairh(cw) exl3_pairh_fc((cw), N)
            \\#define exl3_mma_pairh(cw) exl3_mma_pairh_fc((cw), N)
            \\#define exl3_decode2(cw) exl3_decode2_fc((cw), N)
            \\#define exl3_slot(cw, slot) exl3_slot_fc((cw), (slot), N)
            \\
        , .{
            p1_b,
            p1_b,
            win_fc,
            p1_mult,
            p1_mask0,
            p1_rot,
            p1_mask1,
            win_fc,
            cb_fc,
            mult_fc,
            mask_fc,
            cb_fc,
            p1_b,
            cb_fc,
            p1_b,
            cb_fc,
            fold_b,
            p1_b,
            cb_fc,
            fold_b,
            p1_b,
            cb_fc,
            fold_b,
            p1_b,
            p1_b,
            cb_fc,
            fold_b,
        });
    } else {
        // Unified mixed-rate FC header (Part A via FC_B11): serves BOTH scalar (mul1/mcg/alpha/spec1/std1)
        // and PAIR1 across a single rate switch, dead-code-eliminated at PSO specialization time.
        std.debug.assert(opts.mixed_rate and !opts.secondary);
        try raw.print(a, "#define EXL3_LANE_FIRST (FC_B{d} ? 1u : 0u)\n", .{p1_b});
        try emitPair1RowsTable(&raw, a);
        try emitMixedHashTables(&raw, a);
        try raw.print(a,
            \\template<uint N> __attribute__((always_inline)) static inline half2 exl3_unscaled_n(uint2 cw) {{
            \\  if (FC_B{d}) {{
            \\    constexpr exl3_pair_row r = exl3_pair_row_at(N);
            \\    const uint c = cw.y & EXL3_WIN_MASK_N(N);
            \\    const uint p = c * r.mult;
            \\    const half4 h = as_type<half4>(uint2(p & r.mask0, rotate(p, r.rot) & r.mask1));
            \\    return h.xz + h.yw;
            \\  }}
            \\  cw &= uint2(as_type<uint>(FC_I{d}));
            \\  if (FC_I{d} == 2) {{
            \\    const exl3_hash_row r = exl3_hash_row_at(FC_I{d}, N);
            \\    const half4 h = as_type<half4>((cw * uint2(r.mult)) & uint2(r.mask));
            \\    return half2(h.x + h.y, h.z + h.w);
            \\  }} else if (FC_I{d} == 1) {{
            \\    const uint2 r = ((cw * uint2(0xCBAC1FEDu)) & uint2(0x8FFF8FFFu)) ^ uint2(0x3B603B60u);
            \\    const half4 h = as_type<half4>(r);
            \\    return half2(h.x + h.y, h.z + h.w);
            \\  }} else {{
            \\    const uint2 mixed = cw * uint2(0x83DCD12Du);
            \\    const uint2 pair_sums = (mixed & uint2(0x00FF00FFu)) + ((mixed >> uint2(8u)) & uint2(0x00FF00FFu));
            \\    const uint2 byte_sum = uint2(0x6400u) + (pair_sums & uint2(0xFFFFu)) + (pair_sums >> uint2(16u));
            \\    const half2 h = as_type<half2>(ushort2(byte_sum));
            \\    return fma(h, as_type<half2>(ushort2(0x1EEEu)), as_type<half2>(ushort2(0xC931u)));
            \\  }}
            \\}}
            \\template<uint N> __attribute__((always_inline)) static inline half2 exl3_pairh_n(uint2 cw) {{
            \\  return (FC_B{d} || FC_I{d} == 2) ? (exl3_unscaled_n<N>(cw) * half2(4096.0h)) : exl3_unscaled_n<N>(cw);
            \\}}
            \\template<uint N> __attribute__((always_inline)) static inline half2 exl3_mma_pairh_n(uint2 cw) {{
            \\  return ((FC_B{d} || FC_I{d} == 2) && FC_B{d}) ? exl3_unscaled_n<N>(cw) : exl3_pairh_n<N>(cw);
            \\}}
            \\template<uint N> __attribute__((always_inline)) static inline float2 exl3_decode2_n(uint2 cw) {{
            \\  return ((FC_B{d} || FC_I{d} == 2) && FC_B{d}) ? float2(exl3_unscaled_n<N>(cw)) : float2(exl3_pairh_n<N>(cw));
            \\}}
            \\__attribute__((always_inline)) static inline float exl3_out(float v) {{
            \\  return ((FC_B{d} || FC_I{d} == 2) && FC_B{d}) ? (v * 4096.0f) : v;
            \\}}
            \\template<uint N> __attribute__((always_inline)) static inline float exl3_slot_n(thread const ushort *cw, uint slot) {{
            \\  if (FC_B{d}) {{
            \\    const float2 w = exl3_decode2_n<N>(uint2(0u, uint(cw[slot | 1u])));
            \\    return (slot & 1u) != 0u ? w.y : w.x;
            \\  }}
            \\  return exl3_decode2_n<N>(uint2(uint(cw[slot]), 0u)).x;
            \\}}
            \\__attribute__((always_inline)) static inline bool exl3_fold4096_fc() {{ return (FC_B{d} || FC_I{d} == 2) && FC_B{d}; }}
            \\#define exl3_pairh(cw) exl3_pairh_n<N>((cw))
            \\#define exl3_mma_pairh(cw) exl3_mma_pairh_n<N>((cw))
            \\#define exl3_decode2(cw) exl3_decode2_n<N>((cw))
            \\#define exl3_slot(cw, slot) exl3_slot_n<N>((cw), (slot))
            \\
        , .{
            p1_b,
            win_fc,
            cb_fc,
            fc_table_id,
            cb_fc,
            p1_b,
            cb_fc,
            p1_b,
            cb_fc,
            fold_b,
            p1_b,
            cb_fc,
            fold_b,
            p1_b,
            cb_fc,
            fold_b,
            p1_b,
            p1_b,
            cb_fc,
            fold_b,
        });
    }

    // Include only the non-template parts of `HELPERS_TAIL` (`exl3_end`, `exl3_window`, `exl3_lane_sh`,
    // and `exl3_win` / `exl3_pair_window`) since `EXL3_LANE_FIRST` is a function constant here.
    const tpl_cut = std.mem.indexOf(u8, kernel_src.HELPERS_TAIL, "// The first codeword a codebook decodes") orelse std.debug.panic("metallib_exl3: missing HELPERS_TAIL cut", .{});
    const win_at = std.mem.indexOf(u8, kernel_src.HELPERS_TAIL, "struct exl3_win") orelse std.debug.panic("metallib_exl3: missing exl3_win anchor", .{});
    try raw.appendSlice(a, kernel_src.HELPERS_TAIL[0..tpl_cut]);
    try raw.appendSlice(a, kernel_src.HELPERS_TAIL[win_at..]);
    try raw.appendSlice(a, FC_LANE_HELPERS);
    if (opts.mixed_rate) {
        try raw.appendSlice(a, kernel_src.P1_4GRP_TEMPLATE_HELPERS);
    } else {
        try raw.appendSlice(a, FC_P1_4GRP_HELPERS);
    }

    if (opts.secondary) {
        const base = try raw.toOwnedSlice(a);
        defer a.free(base);
        return renamePartB(a, base, &.{}, &.{}, false);
    }
    return raw.toOwnedSlice(a);
}

/// Function-constant lane reader (`exl3_lane_fc`) with small structural leaf arms:
/// dead branches and unused `uint3` channels are eliminated at PSO specialization time.
pub const FC_LANE_HELPERS: []const u8 =
    \\__attribute__((always_inline)) static inline uint exl3_fc_funnel(uint late, uint early, uint s) {
    \\  return uint(((ulong(early) << 32u) | ulong(late)) >> s);
    \\}
    \\__attribute__((always_inline)) static inline bool exl3_use_p2(uint N) {
    \\  return EXL3_LANE_FIRST == 1u && N >= 24u && N <= 44u && N != 32u;
    \\}
    \\__attribute__((always_inline)) static inline bool exl3_use_p1_4grp(uint N) {
    \\  return EXL3_LANE_FIRST == 1u && EXL3_WIDTH_N(N) == 16u && N >= 24u && N <= 64u && (N & 1u) == 0u;
    \\}
    \\__attribute__((always_inline)) static inline uint2 exl3_p2_load_fc(uint N, const device uint *words, uint lane) {
    \\  const uint W = N / 2u;
    \\  const uint end = W * lane + W;
    \\  const uint last = (end - 1u) >> 5u;
    \\  return uint2(*(const device packed_uint2 *)(words + (last == 0u ? 0u : last - 1u)));
    \\}
    \\__attribute__((always_inline)) static inline uint3 exl3_p2_finish_fc(uint N, uint2 ab, uint lane) {
    \\  const uint W = N / 2u;
    \\  const uint low = W & (0u - W);
    \\  const uint end = W * lane + W;
    \\  const uint last = (end - 1u) >> 5u;
    \\  const uint s = (0u - end) & 31u;
    \\  const uint wrap = simd_broadcast(ab.y, 31u);
    \\  const uint a = (last == 0u) ? ab.x : ab.y;
    \\  const uint b = (last == 0u) ? wrap : ab.x;
    \\  const uint w0 = exl3_fc_funnel(a, b, s);
    \\  const uint shf = exl3_lane_sh(N, EXL3_LANE_FIRST);
    \\  if (shf + EXL3_WIDTH_N(N) <= 32u) return uint3(w0, 0u, 0u);
    \\  const bool full = (shf + EXL3_WIDTH_N(N) > 32u + low);
    \\  if (full) {
    \\    const uint prior = simd_shuffle_rotate_up(w0, 1u);
    \\    return uint3(w0, prior >> ((32u - W) & 31u), 0u);
    \\  }
    \\  return uint3(w0, b >> s, 0u);
    \\}
    \\__attribute__((always_inline)) static inline uint3 exl3_lane_fc(uint N, const device uint *words, uint lane) {
    \\  if (EXL3_LANE_FIRST == 1u) {
    \\    if (N == 32u) {
    \\      const uint a = ((const device ushort *)words)[lane ^ 1u];
    \\      return uint3((simd_shuffle_rotate_up(a, 1u) << 16u) | a, 0u, 0u);
    \\    }
    \\    if (N == 64u) {
    \\      return uint3(words[lane], words[(lane + 31u) & 31u], 0u);
    \\    }
    \\    if (exl3_use_p2(N)) {
    \\      return exl3_p2_finish_fc(N, exl3_p2_load_fc(N, words, lane), lane);
    \\    }
    \\  }
    \\  const uint W = N / 2u;
    \\  const uint low = W & (0u - W);
    \\  const uint end = W * lane + W;
    \\  const uint last = (end - 1u) >> 5u;
    \\  const uint prev = last == 0u ? W - 1u : last - 1u;
    \\  const uint s = (0u - end) & 31u;
    \\  const uint sh0 = exl3_lane_sh(N, 0u);
    \\  const uint shf = exl3_lane_sh(N, EXL3_LANE_FIRST);
    \\  if (shf + EXL3_WIDTH_N(N) <= 32u) {
    \\    return uint3(exl3_fc_funnel(words[last], words[prev], s), 0u, 0u);
    \\  }
    \\  if (EXL3_LANE_FIRST == 1u || sh0 + EXL3_WIDTH_N(N) <= 64u) {
    \\    const bool full = (shf + EXL3_WIDTH_N(N) > 32u + (low < 32u ? low : 32u));
    \\    const uint a = words[last];
    \\    const uint b = words[prev];
    \\    const uint w0 = exl3_fc_funnel(a, b, s);
    \\    if (full) {
    \\      if (EXL3_LANE_FIRST == 1u) {
    \\        const uint prior = simd_shuffle_rotate_up(w0, 1u);
    \\        return uint3(w0, prior >> ((32u - W) & 31u), 0u);
    \\      }
    \\      const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\      return uint3(w0, exl3_fc_funnel(b, words[third], s), 0u);
    \\    }
    \\    return uint3(w0, b >> s, 0u);
    \\  }
    \\  const bool full = (shf + EXL3_WIDTH_N(N) > 64u + (low < 32u ? low : 32u));
    \\  const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\  const uint a = words[last];
    \\  const uint b = words[prev];
    \\  const uint c = words[third];
    \\  const uint w0 = exl3_fc_funnel(a, b, s);
    \\  const uint w1 = exl3_fc_funnel(b, c, s);
    \\  if (full) {
    \\    const uint fourth = third == 0u ? W - 1u : third - 1u;
    \\    return uint3(w0, w1, exl3_fc_funnel(c, words[fourth], s));
    \\  }
    \\  return uint3(w0, w1, c >> s);
    \\}
    \\__attribute__((always_inline)) static inline uint exl3_lane_word_fc(uint N, uint3 bits, uint sh) {
    \\  if (EXL3_LANE_FIRST == 1u) {
    \\    if (EXL3_WIDTH_N(N) == 16u && __builtin_constant_p(sh) && sh <= 16u) {
    \\      return sh == 0u ? (bits.x & 0xFFFFu) : (sh == 16u ? (bits.x >> 16u) : extract_bits(bits.x, sh, 16u));
    \\    }
    \\    return (sh <= 32u - EXL3_WIDTH_N(N)) ? (bits.x >> sh) : uint(as_type<ulong>(uint2(bits.x, bits.y)) >> sh);
    \\  }
    \\  return (sh <= 32u - EXL3_WIDTH_N(N)) ? (bits.x >> sh)
    \\    : (sh < 32u) ? uint(as_type<ulong>(uint2(bits.x, bits.y)) >> sh)
    \\    : (sh <= 64u - EXL3_WIDTH_N(N)) ? (bits.y >> (sh - 32u))
    \\    : uint(as_type<ulong>(uint2(bits.y, bits.z)) >> (sh - 32u));
    \\}
    \\
;

/// Function-constant PAIR1 4-group (`G1..G4`) helpers for single-rate `fc_nhw` kernels where `N` is an FC.
pub const FC_P1_4GRP_HELPERS: []const u8 =
    \\__attribute__((always_inline)) static inline uint2 exl3_p1_load_fc(uint N, const device uint *words, uint lane) {
    \\  if (N < 24u || N > 64u || (N & 1u) != 0u) return uint2(0u);
    \\  if (N == 32u) return uint2(((const device ushort *)words)[lane ^ 1u], 0u);
    \\  if (N == 64u) return uint2(words[lane], words[(lane + 31u) & 31u]);
    \\  const uint W = N / 2u;
    \\  const uint end = W * lane + W;
    \\  const uint last = (end - 1u) >> 5u;
    \\  if (N <= 44u) return uint2(*(const device packed_uint2 *)(words + (last == 0u ? 0u : last - 1u)));
    \\  const uint prev = (last == 0u) ? (W - 1u) : (last - 1u);
    \\  return uint2(words[last], words[prev]);
    \\}
    \\__attribute__((always_inline)) static inline uint4 exl3_p1_decode4_fc(uint N, uint2 raw, uint lane) {
    \\  if (N < 24u || N > 64u || (N & 1u) != 0u) return uint4(0u);
    \\  if (N == 32u) {
    \\    const uint a = raw.x;
    \\    const uint v = (simd_shuffle_rotate_up(a, 1u) << 16u) | a;
    \\    return uint4(extract_bits(v, 12u, 16u), extract_bits(v, 8u, 16u), extract_bits(v, 4u, 16u), a);
    \\  }
    \\  if (N == 64u) {
    \\    const uint curr = raw.x;
    \\    const uint prev = raw.y;
    \\    return uint4(((prev << 8u) | (curr >> 24u)) & 0xFFFFu, curr >> 16u, extract_bits(curr, 8u, 16u), curr & 0xFFFFu);
    \\  }
    \\  const uint W = N / 2u;
    \\  const uint sh1 = exl3_lane_sh(N, 1u);
    \\  const uint sh3 = exl3_lane_sh(N, 3u);
    \\  const uint sh5 = exl3_lane_sh(N, 5u);
    \\  const uint end = W * lane + W;
    \\  const uint s = (0u - end) & 31u;
    \\  uint a, b;
    \\  if (N <= 44u) {
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint wrap = simd_broadcast(raw.y, 31u);
    \\    a = (last == 0u) ? raw.x : raw.y;
    \\    b = (last == 0u) ? wrap : raw.x;
    \\  } else {
    \\    a = raw.x;
    \\    b = raw.y;
    \\  }
    \\  const uint w0 = exl3_fc_funnel(a, b, s);
    \\  if (sh1 + 16u <= 32u) {
    \\    const uint c0 = (sh1 == 16u) ? (w0 >> 16u) : extract_bits(w0, sh1 & 15u, 16u);
    \\    return uint4(c0, extract_bits(w0, sh3 & 15u, 16u), extract_bits(w0, sh5 & 15u, 16u), w0 & 0xFFFFu);
    \\  }
    \\  const uint low = W & (0u - W);
    \\  const bool full = (sh1 + 16u > 32u + (low < 32u ? low : 32u));
    \\  uint c0;
    \\  if (full) {
    \\    const uint prior = simd_shuffle_rotate_up(w0, 1u);
    \\    c0 = (w0 >> sh1) | (extract_bits(prior, 0u, (16u - W + sh1) & 31u) << ((W - sh1) & 31u));
    \\  } else {
    \\    c0 = ((w0 >> sh1) | ((b >> s) << ((32u - sh1) & 31u))) & 0xFFFFu;
    \\  }
    \\  const uint c1 = (sh3 == 16u) ? (w0 >> 16u) : extract_bits(w0, sh3 & 15u, 16u);
    \\  return uint4(c0, c1, extract_bits(w0, sh5 & 15u, 16u), w0 & 0xFFFFu);
    \\}
    \\template<bool Exact = false>
    \\__attribute__((always_inline)) static inline void exl3_p1_stream_mac2_fc(uint N, uint cw16, float2 xv, thread float &acc) {
    \\  if constexpr (Exact) {
    \\    #pragma clang fp reassociate(off)
    \\    const float2 v = exl3_decode2_fc(uint2(0u, cw16), N);
    \\    acc = fma(xv.y, v.y, fma(xv.x, v.x, acc));
    \\  } else {
    \\    const float2 v = exl3_decode2_fc(uint2(0u, cw16), N);
    \\    acc = fma(xv.y, v.y, fma(xv.x, v.x, acc));
    \\  }
    \\}
    \\template<bool Exact = false>
    \\__attribute__((always_inline)) static inline void exl3_p1_stream_mac8_fc(uint N, uint4 c16, float4 xv, thread float &lo, thread float &hi) {
    \\  exl3_p1_stream_mac2_fc<Exact>(N, c16.x, xv.xy, lo);
    \\  exl3_p1_stream_mac2_fc<Exact>(N, c16.y, xv.zw, lo);
    \\  exl3_p1_stream_mac2_fc<Exact>(N, c16.z, xv.xy, hi);
    \\  exl3_p1_stream_mac2_fc<Exact>(N, c16.w, xv.zw, hi);
    \\}
    \\template<bool Exact = false>
    \\__attribute__((always_inline)) static inline void exl3_p1_pi_mac2_fc(uint N, uint cw16, float2 xv, thread float2 &acc) {
    \\  if constexpr (Exact) {
    \\    #pragma clang fp reassociate(off)
    \\    const float2 v = exl3_decode2_fc(uint2(0u, cw16), N);
    \\    acc = fma(xv, v, acc);
    \\  } else {
    \\    const float2 v = exl3_decode2_fc(uint2(0u, cw16), N);
    \\    acc = fma(xv, v, acc);
    \\  }
    \\}
    \\template<bool Exact = false>
    \\__attribute__((always_inline)) static inline void exl3_p1_pi_mac8_fc(uint N, uint4 c16, float4 xv, thread float2 &lo, thread float2 &hi) {
    \\  exl3_p1_pi_mac2_fc<Exact>(N, c16.x, xv.xy, lo);
    \\  exl3_p1_pi_mac2_fc<Exact>(N, c16.y, xv.zw, lo);
    \\  exl3_p1_pi_mac2_fc<Exact>(N, c16.z, xv.xy, hi);
    \\  exl3_p1_pi_mac2_fc<Exact>(N, c16.w, xv.zw, hi);
    \\}
    \\__attribute__((always_inline)) static inline void exl3_p1_decode_w4_fc(uint N, uint4 c16, thread float2 (&w)[4]) {
    \\  w[0] = exl3_decode2_fc(uint2(0u, c16.x), N);
    \\  w[1] = exl3_decode2_fc(uint2(0u, c16.y), N);
    \\  w[2] = exl3_decode2_fc(uint2(0u, c16.z), N);
    \\  w[3] = exl3_decode2_fc(uint2(0u, c16.w), N);
    \\}
    \\
;

/// Function-constant `simdgroup_matrix` fragment reader (`smat_group_fc`) with structural leaf arms.
pub const FC_SMAT_FRAGS: []const u8 =
    \\#define SMAT_UNROLL _Pragma("clang loop unroll(full)")
    \\__attribute__((always_inline)) static inline uint smat_funnel(uint late, uint early, uint s) {
    \\  return uint(((ulong(early) << 32u) | ulong(late)) >> s);
    \\}
    \\template<bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 smat_pairh_fc(uint2 cw, uint N) {
    \\  if constexpr (Scaled) return exl3_pairh_fc(cw, N);
    \\  else return exl3_mma_pairh_fc(cw, N);
    \\}
    \\template<bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 smat_pair_fc(uint f, uint s0, uint s1, uint N) {
    \\  return smat_pairh_fc<Scaled>(uint2(f >> s0, f >> s1), N);
    \\}
    \\static inline constexpr uint smat_split(uint N, uint max_span) {
    \\  return exl3_end(N, 7u) - exl3_end(N, 0u) <= max_span ? 7u : exl3_end(N, 5u) - exl3_end(N, 0u) <= max_span ? 5u : 3u;
    \\}
    \\template<bool Scaled = false>
    \\__attribute__((always_inline)) static inline void smat_group_fc(uint N, const device uint *words, uint g, thread half2 *p) {
    \\  if (EXL3_LANE_FIRST == 1u) {
    \\    if (EXL3_WIDTH_N(N) == 18u) {
    \\      const uint W = N / 2u;
    \\      const uint low = W & (0u - W);
    \\      const bool full = exl3_lane_sh(N, 1u) + 18u > 32u + (low < 32u ? low : 32u);
    \\      const ulong bits = exl3_window(words, (g + 1u)*W, W, full);
    \\      for (uint j = 0u; j < 4u; ++j) p[j] = smat_pairh_fc<Scaled>(uint2(0u, uint(bits >> exl3_lane_sh(N, 2u*j+1u))), N);
    \\    } else if (N == 64u) {
    \\      const uint curr = words[g];
    \\      const uint prev = words[(g + 31u) & 31u];
    \\      p[0] = smat_pairh_fc<Scaled>(uint2(0u, (prev << 8u) | (curr >> 24u)), N);
    \\      p[1] = smat_pairh_fc<Scaled>(uint2(0u, curr >> 16u), N);
    \\      p[2] = smat_pairh_fc<Scaled>(uint2(0u, curr >> 8u), N);
    \\      p[3] = smat_pairh_fc<Scaled>(uint2(0u, curr), N);
    \\    } else if (N <= 42u) {
    \\      const uint W = N / 2u;
    \\      const uint lo = uint(exl3_window(words, W * g + W, W, false));
    \\      p[0] = smat_pair_fc<Scaled>(lo, 0u, W - exl3_end(N, 1u), N);
    \\      p[1] = smat_pair_fc<Scaled>(lo, 0u, W - exl3_end(N, 3u), N);
    \\      p[2] = smat_pair_fc<Scaled>(lo, 0u, W - exl3_end(N, 5u), N);
    \\      p[3] = smat_pair_fc<Scaled>(lo, 0u, 0u, N);
    \\    } else {
    \\      const uint W = N / 2u;
    \\      const uint E = exl3_end(N, 5u);
    \\      const uint lo = uint(exl3_window(words, W * g + E, W, false));
    \\      const uint hi = uint(exl3_window(words, W * g + W, W, false));
    \\      p[0] = smat_pair_fc<Scaled>(lo, 0u, E - exl3_end(N, 1u), N);
    \\      p[1] = smat_pair_fc<Scaled>(lo, 0u, E - exl3_end(N, 3u), N);
    \\      p[2] = smat_pair_fc<Scaled>(lo, 0u, 0u, N);
    \\      p[3] = smat_pair_fc<Scaled>(hi, 0u, 0u, N);
    \\    }
    \\    return;
    \\  }
    \\  if (N == 64u) {
    \\    const uint cur = words[g];
    \\    const uint prev = words[(g + 31u) & 31u];
    \\    const uint hi = (cur >> 16u) | (prev << 16u);
    \\    p[0] = smat_pair_fc<Scaled>(hi, 12u, 8u, N);
    \\    p[1] = smat_pair_fc<Scaled>(hi, 4u, 0u, N);
    \\    p[2] = smat_pair_fc<Scaled>(cur, 12u, 8u, N);
    \\    p[3] = smat_pair_fc<Scaled>(cur, 4u, 0u, N);
    \\  } else if (N == 80u) {
    \\    const uint end = 40u * g + 40u;
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last - 1u;
    \\    const uint third = prev == 0u ? 39u : prev - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last], b = words[prev], c = words[third];
    \\    const ulong bits = as_type<ulong>(uint2(smat_funnel(a, b, s), smat_funnel(b, c, s)));
    \\    p[0] = smat_pairh_fc<Scaled>(uint2(uint(bits >> 35u), uint(bits >> 30u)), 80u);
    \\    p[1] = smat_pairh_fc<Scaled>(uint2(uint(bits >> 25u), uint(bits >> 20u)), 80u);
    \\    p[2] = smat_pairh_fc<Scaled>(uint2(uint(bits >> 15u), uint(bits >> 10u)), 80u);
    \\    p[3] = smat_pairh_fc<Scaled>(uint2(uint(bits >> 5u), uint(bits)), 80u);
    \\  } else if (exl3_end(N, 3u) - exl3_end(N, 0u) > 32u - EXL3_WIDTH_N(N) || N / 2u - exl3_end(N, 4u) > 32u - EXL3_WIDTH_N(N)) {
    \\    const uint W = N / 2u;
    \\    const uint end = W * g + W;
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last], b = words[prev], c = words[third];
    \\    const uint w0 = smat_funnel(a, b, s);
    \\    const uint w1 = smat_funnel(b, c, s);
    \\    if (exl3_lane_sh(N, 0u) + EXL3_WIDTH_N(N) <= 64u) {
    \\      const ulong bits = as_type<ulong>(uint2(w0, w1));
    \\      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\        p[j] = smat_pairh_fc<Scaled>(uint2(uint(bits >> exl3_lane_sh(N, 2u * j)), uint(bits >> exl3_lane_sh(N, 2u * j + 1u))), N);
    \\      }
    \\    } else {
    \\      const uint low = W & (0u - W);
    \\      const bool need4 = exl3_lane_sh(N, 0u) + EXL3_WIDTH_N(N) > 64u + (low < 32u ? low : 32u);
    \\      const uint w2 = need4 ? smat_funnel(c, words[third == 0u ? W - 1u : third - 1u], s) : (c >> s);
    \\      const ulong b0 = as_type<ulong>(uint2(w0, w1));
    \\      const ulong b1 = as_type<ulong>(uint2(w1, w2));
    \\      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\        const uint sh0 = exl3_lane_sh(N, 2u * j);
    \\        const uint sh1 = exl3_lane_sh(N, 2u * j + 1u);
    \\        const uint c0 = sh0 <= 64u - EXL3_WIDTH_N(N) ? uint(b0 >> sh0) : uint(b1 >> (sh0 - 32u));
    \\        const uint c1 = sh1 <= 64u - EXL3_WIDTH_N(N) ? uint(b0 >> sh1) : uint(b1 >> (sh1 - 32u));
    \\        p[j] = smat_pairh_fc<Scaled>(uint2(c0, c1), N);
    \\      }
    \\    }
    \\  } else {
    \\    const uint W = N / 2u;
    \\    const uint L = smat_split(N, 32u - EXL3_WIDTH_N(N));
    \\    const uint lo = uint(exl3_window(words, W * g + exl3_end(N, L), W, false));
    \\    const uint hi = (L < 7u) ? uint(exl3_window(words, W * g + W, W, false)) : 0u;
    \\    const uint E = exl3_end(N, L);
    \\    p[0] = smat_pair_fc<Scaled>(lo, E - exl3_end(N, 0u), E - exl3_end(N, 1u), N);
    \\    p[1] = smat_pair_fc<Scaled>(lo, E - exl3_end(N, 2u), E - exl3_end(N, 3u), N);
    \\    if (L >= 5u) p[2] = smat_pair_fc<Scaled>(lo, E - exl3_end(N, 4u), E - exl3_end(N, 5u), N);
    \\    else p[2] = smat_pair_fc<Scaled>(hi, W - exl3_end(N, 4u), W - exl3_end(N, 5u), N);
    \\    if (L == 7u) p[3] = smat_pair_fc<Scaled>(lo, E - exl3_end(N, 6u), 0u, N);
    \\    else p[3] = smat_pair_fc<Scaled>(hi, W - exl3_end(N, 6u), 0u, N);
    \\  }
    \\}
    \\
;

/// Function-constant NAX fragment reader (`nax_wfrag_fc` / `rows_wfrag_fc`) with structural leaf arms,
/// sharing `nax_origin`..`nax_store` verbatim from `src_f16.GEMM_NAX_FRAGS`.
pub fn buildNaxFragsFc(a: std.mem.Allocator) ![]u8 {
    const tail_anchor = "__attribute__((always_inline)) static inline short2 nax_origin(";
    const tail_at = std.mem.indexOf(u8, src_f16.GEMM_NAX_FRAGS, tail_anchor) orelse std.debug.panic("metallib_exl3: missing nax_origin anchor", .{});
    const prefix =
        \\using nfrag = vec<half, 8>;
        \\template<bool Scaled = false>
        \\__attribute__((always_inline)) static inline half2 nax_pairh_fc(uint2 cw, uint N) {
        \\  if constexpr (Scaled) return exl3_pairh_fc(cw, N);
        \\  else return exl3_mma_pairh_fc(cw, N);
        \\}
        \\__attribute__((always_inline)) static inline uint nax_funnel(uint late, uint early, uint s) { return uint(((ulong(early) << 32u) | ulong(late)) >> s); }
        \\template<bool Scaled = false>
        \\__attribute__((always_inline)) static inline nfrag nax_wfrag_fc64(const device uint *words, uint lane) {
        \\  const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
        \\  const uint2 current = *(const device uint2 *)(words + source0);
        \\  const uint previous = words[(source0 + 31u) & 31u];
        \\  const uint slot = ((lane >> 3u) & 1u) * 2u;
        \\  const uint hi0 = (current.x >> 16u) | (previous << 16u);
        \\  const uint hi1 = (current.y >> 16u) | (current.x << 16u);
        \\  const uint sh = 12u - slot * 4u;
        \\  const half2 p00 = nax_pairh_fc<Scaled>(uint2(hi0 >> sh, hi0 >> (sh - 4u)), 64u);
        \\  const half2 p01 = nax_pairh_fc<Scaled>(uint2(hi1 >> sh, hi1 >> (sh - 4u)), 64u);
        \\  const half2 p10 = nax_pairh_fc<Scaled>(uint2(current.x >> sh, current.x >> (sh - 4u)), 64u);
        \\  const half2 p11 = nax_pairh_fc<Scaled>(uint2(current.y >> sh, current.y >> (sh - 4u)), 64u);
        \\  return nfrag(p00.x, p00.y, p01.x, p01.y, p10.x, p10.y, p11.x, p11.y);
        \\}
        \\static inline constexpr uint nax_end(uint N, uint b, uint j) { return ((2u * b + j + 1u) * N) >> 4u; }
        \\__attribute__((always_inline)) static inline uint nax_sh(uint N, uint b, uint j) {
        \\  const uint s0 = nax_end(N, 0u, 5u) - nax_end(N, 0u, j);
        \\  return s0 + b * (nax_end(N, 1u, 5u) - nax_end(N, 1u, j) - s0);
        \\}
        \\template<bool Scaled = false, typename F>
        \\__attribute__((always_inline)) static inline nfrag nax_quads_fc(uint N, F lo, F hi, uint s0, uint s1, uint s4) {
        \\  const half2 p0 = nax_pairh_fc<Scaled>(uint2(uint(lo >> s0), uint(lo >> s1)), N);
        \\  const half2 p1 = nax_pairh_fc<Scaled>(uint2(uint(lo >> s4), uint(lo)), N);
        \\  const half2 p2 = nax_pairh_fc<Scaled>(uint2(uint(hi >> s0), uint(hi >> s1)), N);
        \\  const half2 p3 = nax_pairh_fc<Scaled>(uint2(uint(hi >> s4), uint(hi)), N);
        \\  return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
        \\}
        \\template<bool Scaled = false>
        \\__attribute__((always_inline)) static inline half2 nax_k5_pair_fc(uint bits) {
        \\  return nax_pairh_fc<Scaled>(uint2(bits >> 5u, bits), 80u);
        \\}
        \\template<bool Scaled = false>
        \\__attribute__((always_inline)) static inline nfrag nax_k5_frag_fc(const device uint *words, uint lane) {
        \\  const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
        \\  const uint word = (5u * group) >> 1u;
        \\  const uint shift = 26u - 16u * (group & 1u) - 10u * ((lane >> 3u) & 1u);
        \\  const uint prev = words[word == 0u ? 39u : word - 1u];
        \\  const uint x = words[word], y = words[word + 1u], z = words[word + 2u];
        \\  const uint a = nax_funnel(x, prev, shift);
        \\  const uint b = nax_funnel(y, x, shift);
        \\  const uint c = nax_funnel(z, y, shift);
        \\  const half2 p0 = nax_k5_pair_fc<Scaled>(nax_funnel(b, a, 28u));
        \\  const half2 p1 = nax_k5_pair_fc<Scaled>(b >> 8u);
        \\  const half2 p2 = nax_k5_pair_fc<Scaled>(nax_funnel(c, b, 20u));
        \\  const half2 p3 = nax_k5_pair_fc<Scaled>(c);
        \\  return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
        \\}
        \\template<bool Scaled = false>
        \\__attribute__((always_inline)) static inline nfrag nax_wfrag_fc(uint N, const device uint *words, uint lane) {
        \\  if (EXL3_LANE_FIRST == 1u) {
        \\    if (EXL3_WIDTH_N(N) == 18u && N == 64u) {
        \\      const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
        \\      const uint2 cur = *(const device uint2 *)(words + source0);
        \\      const uint prev = words[(source0 + 31u) & 31u];
        \\      const uint s = 8u - (((lane >> 3u) & 1u) << 3u);
        \\      const half2 p0 = nax_pairh_fc<Scaled>(uint2(0u, nax_funnel(cur.x, prev, s + 16u)), 64u);
        \\      const half2 p1 = nax_pairh_fc<Scaled>(uint2(0u, nax_funnel(cur.x, prev, s)), 64u);
        \\      const half2 p2 = nax_pairh_fc<Scaled>(uint2(0u, nax_funnel(cur.y, cur.x, s + 16u)), 64u);
        \\      const half2 p3 = nax_pairh_fc<Scaled>(uint2(0u, nax_funnel(cur.y, cur.x, s)), 64u);
        \\      return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
        \\    } else if (EXL3_WIDTH_N(N) == 18u && (N == 58u || N == 60u)) {
        \\      const uint W = N / 2u;
        \\      const uint b = (lane >> 3u) & 1u;
        \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
        \\      const uint end = group * N + W + nax_end(N, b, 5u);
        \\      const uint last = (end - 1u) >> 5u;
        \\      const uint s = (0u - end) & 31u;
        \\      const uint d = nax_sh(N, b, 1u);
        \\      uint a, c, p2;
        \\      if (N == 60u) {
        \\        const uint prev_i = last - 1u;
        \\        const uint even = prev_i & ~1u;
        \\        const bool odd = (prev_i & 1u) != 0u;
        \\        const uint third_i = odd ? last : (prev_i == 0u ? W - 1u : prev_i - 1u);
        \\        const uint2 pair = *(const device uint2 *)(words + even);
        \\        const uint third = words[third_i];
        \\        p2 = odd ? pair.x : third;
        \\        c = odd ? pair.y : pair.x;
        \\        a = odd ? third : pair.y;
        \\      } else {
        \\        a = words[last];
        \\        c = words[last - 1u];
        \\        p2 = words[last == 1u ? W - 1u : last - 2u];
        \\      }
        \\      const uint w0 = nax_funnel(a, c, s);
        \\      const uint w1 = nax_funnel(c, p2, s);
        \\      const half2 p0 = nax_pairh_fc<Scaled>(uint2(0u, w1 >> (W + d - 32u)), N);
        \\      const half2 p1 = nax_pairh_fc<Scaled>(uint2(0u, nax_funnel(w0, w1, W)), N);
        \\      const half2 p2h = nax_pairh_fc<Scaled>(uint2(0u, nax_funnel(w0, w1, d)), N);
        \\      const half2 p3 = nax_pairh_fc<Scaled>(uint2(0u, w0), N);
        \\      return nfrag(p0.x, p0.y, p2h.x, p2h.y, p1.x, p1.y, p3.x, p3.y);
        \\    } else if (EXL3_WIDTH_N(N) == 18u && N >= 58u) {
        \\      // N == 62: even an aligned end needs bit 64. Merge after alignment.
        \\      const uint W = N / 2u;
        \\      const uint b = (lane >> 3u) & 1u;
        \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
        \\      const uint end = group * N + W + nax_end(N, b, 5u);
        \\      const uint last = (end - 1u) >> 5u;
        \\      const uint s = (0u - end) & 31u;
        \\      const uint a = words[last], c = words[last - 1u];
        \\      const uint d = words[last == 1u ? W - 1u : last - 2u];
        \\      const ulong hi = (ulong(c) << 32u) | a;
        \\      const ulong lo = (ulong(d) << 32u) | c;
        \\      // At N=62 even an aligned end needs bit 64. Merge after alignment.
        \\      const ulong bottom = uint(hi >> s);
        \\      const ulong top = lo >> s;
        \\      const ulong earlier = (bottom >> W) | (top << (32u - W));
        \\      const ulong later = bottom | (top << 32u);
        \\      return nax_quads_fc<Scaled>(N, earlier, later, 0u, nax_sh(N, b, 1u), 0u);
        \\    } else if (N == 64u) {
        \\      const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
        \\      const uint2 current = *(const device uint2 *)(words + source0);
        \\      const uint previous = words[(source0 + 31u) & 31u];
        \\      const uint s = 8u - (((lane >> 3u) & 1u) << 3u);
        \\      return nax_quads_fc<Scaled>(64u, nax_funnel(current.x, previous, s), nax_funnel(current.y, current.x, s), 0u, 16u, 0u);
        \\    } else if (N == 32u) {
        \\      const uint b = (lane >> 3u) & 1u;
        \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
        \\      const uint a = words[group];
        \\      const uint pw = words[(group + 15u) & 15u];
        \\      const uint s = 4u - (b << 2u);
        \\      return nax_quads_fc<Scaled>(32u, nax_funnel(a, pw, s + 16u), nax_funnel(a, pw, s), 0u, 8u, 0u);
        \\    } else {
        \\      const uint W = N / 2u;
        \\      const uint b = (lane >> 3u) & 1u;
        \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
        \\      const uint end = group * N + W + nax_end(N, 0u, 5u) + b * (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u));
        \\      const uint last = (end - 1u) >> 5u;
        \\      const uint s = (0u - end) & 31u;
        \\      const uint d = nax_sh(N, b, 1u);
        \\      if (N == 24u) {
        \\        const uint pw = words[last == 0u ? W - 1u : last - 1u];
        \\        const uint lo = nax_funnel(words[last], pw, s);
        \\        return nax_quads_fc<Scaled>(N, nax_funnel(lo, pw >> s, W), lo, 0u, d, 0u);
        \\      } else {
        \\        const uint prev_i = (N >= 38u) ? (last - 1u) : (last == 0u ? W - 1u : last - 1u);
        \\        uint w_last, pw, p2;
        \\        if ((N & 3u) == 0u) {
        \\          const uint even = prev_i & ~1u;
        \\          const bool odd = (prev_i & 1u) != 0u;
        \\          const uint third_i = odd ? last : (prev_i == 0u ? (W - 1u) : (prev_i - 1u));
        \\          const uint2 pair = *(const device uint2 *)(words + even);
        \\          const uint third = words[third_i];
        \\          p2 = odd ? pair.x : third;
        \\          pw = odd ? pair.y : pair.x;
        \\          w_last = odd ? third : pair.y;
        \\        } else {
        \\          w_last = words[last];
        \\          pw = words[prev_i];
        \\          p2 = words[prev_i == 0u ? W - 1u : prev_i - 1u];
        \\        }
        \\        const uint lo = nax_funnel(w_last, pw, s);
        \\        const bool small = (s + W) < 32u;
        \\        const uint hi_w = nax_funnel(small ? w_last : pw, small ? pw : p2, (s + W) & 31u);
        \\        return nax_quads_fc<Scaled>(N, hi_w, lo, 0u, d, 0u);
        \\      }
        \\    }
        \\  }
        \\  if (N == 32u) {
        \\    const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
        \\    const uint cur = words[group];
        \\    const uint prev = words[(group + 15u) & 15u];
        \\    const uint s = ((lane >> 3u) & 1u) ? 0u : 4u;
        \\    const uint lo = cur >> s;
        \\    const uint hi = ((cur >> 16u) | (prev << 16u)) >> s;
        \\    const half2 p0 = nax_pairh_fc<Scaled>(uint2(hi >> 10u, hi >> 8u), 32u);
        \\    const half2 p1 = nax_pairh_fc<Scaled>(uint2(hi >> 2u, hi), 32u);
        \\    const half2 p2 = nax_pairh_fc<Scaled>(uint2(lo >> 10u, lo >> 8u), 32u);
        \\    const half2 p3 = nax_pairh_fc<Scaled>(uint2(lo >> 2u, lo), 32u);
        \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
        \\  }
        \\  if (N == 64u) return nax_wfrag_fc64<Scaled>(words, lane);
        \\  if (N == 80u) return nax_k5_frag_fc<Scaled>(words, lane);
        \\  if (N == 96u) {
        \\    constexpr uint W = 48u;
        \\    const uint b = (lane >> 3u) & 1u;
        \\    const uint end = 8u * 96u * (lane >> 4u) + 96u * (lane & 7u) + (nax_end(96u, 1u, 5u) - nax_end(96u, 0u, 5u)) * b + nax_end(96u, 0u, 5u);
        \\    const uint l = (end - 1u) >> 5u;
        \\    const uint s = (0u - end) & 31u;
        \\    const uint sp = (s + 16u) & 31u;
        \\    const uint wm = words[l == 1u ? W - 1u : l - 2u];
        \\    const uint w0 = words[l - 1u];
        \\    const uint w1 = words[l];
        \\    const uint w2 = words[l + 1u];
        \\    const uint2 lo = uint2(nax_funnel(w1, w0, s), nax_funnel(w0, wm, sp));
        \\    const uint2 hi = uint2(nax_funnel(w2, w1, sp), nax_funnel(w2, w1, s));
        \\    const half2 p0 = nax_pairh_fc<Scaled>(uint2(lo.y >> 14u, lo.y >> 8u), 96u);
        \\    const half2 p1 = nax_pairh_fc<Scaled>(uint2(lo.x >> 6u, lo.x), 96u);
        \\    const half2 p2 = nax_pairh_fc<Scaled>(uint2(hi.y >> 14u, hi.y >> 8u), 96u);
        \\    const half2 p3 = nax_pairh_fc<Scaled>(uint2(hi.x >> 6u, hi.x), 96u);
        \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
        \\  }
        \\  if (N == 128u) {
        \\    const uint wbase = (((lane & 16u) >> 1u) + (lane & 7u)) << 2u;
        \\    const uint4 v = *(const device uint4 *)(words + wbase);
        \\    const uint prev = words[(wbase + 63u) & 63u];
        \\    const uint s = ((lane >> 3u) & 1u) ? 0u : 16u;
        \\    const uint u0 = nax_funnel(v.x, prev, s);
        \\    const uint u1 = nax_funnel(v.y, v.x, s);
        \\    const uint u2 = nax_funnel(v.z, v.y, s);
        \\    const uint u3 = nax_funnel(v.w, v.z, s);
        \\    const half2 p0 = nax_pairh_fc<Scaled>(uint2(u0 >> 8u, u0), 128u);
        \\    const half2 p1 = nax_pairh_fc<Scaled>(uint2(u1 >> 8u, u1), 128u);
        \\    const half2 p2 = nax_pairh_fc<Scaled>(uint2(u2 >> 8u, u2), 128u);
        \\    const half2 p3 = nax_pairh_fc<Scaled>(uint2(u3 >> 8u, u3), 128u);
        \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
        \\  }
        \\  const uint W = N / 2u;
        \\  const uint b = (lane >> 3u) & 1u;
        \\  const uint end_lo = 8u * N * (lane >> 4u) + N * (lane & 7u) + (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u)) * b + nax_end(N, 0u, 5u);
        \\  const uint end_hi = end_lo + W;
        \\  const uint l = (end_hi - 1u) >> 5u;
        \\  const uint s = (0u - end_hi) & 31u;
        \\  const uint s0 = nax_sh(N, b, 0u);
        \\  const uint s1 = nax_sh(N, b, 1u);
        \\  const uint s4 = nax_sh(N, b, 4u);
        \\  const uint max_s0 = (nax_end(N, 0u, 5u) - nax_end(N, 0u, 0u)) > (nax_end(N, 1u, 5u) - nax_end(N, 1u, 0u))
        \\    ? (nax_end(N, 0u, 5u) - nax_end(N, 0u, 0u)) : (nax_end(N, 1u, 5u) - nax_end(N, 1u, 0u));
        \\  if (W + max_s0 + EXL3_WIDTH_N(N) <= 64u) {
        \\    const uint p1 = l == 0u ? W - 1u : l - 1u;
        \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
        \\    const uint w2 = words[l], w1 = words[p1], w0 = words[p0];
        \\    const ulong bits = as_type<ulong>(uint2(nax_funnel(w2, w1, s), nax_funnel(w1, w0, s)));
        \\    const half2 hp0 = nax_pairh_fc<Scaled>(uint2(uint(bits >> (W + s0)), uint(bits >> (W + s1))), N);
        \\    const half2 hp1 = nax_pairh_fc<Scaled>(uint2(uint(bits >> (W + s4)), uint(bits >> W)), N);
        \\    const half2 hp2 = nax_pairh_fc<Scaled>(uint2(uint(bits >> s0), uint(bits >> s1)), N);
        \\    const half2 hp3 = nax_pairh_fc<Scaled>(uint2(uint(bits >> s4), uint(bits)), N);
        \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
        \\  } else if (N <= 98u) {
        \\    const uint p2 = l == 0u ? W - 1u : l - 1u;
        \\    const uint p1 = p2 == 0u ? W - 1u : p2 - 1u;
        \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
        \\    const uint w3 = words[l], w2 = words[p2], w1 = words[p1], w0 = words[p0];
        \\    const uint c = nax_funnel(w3, w2, s);
        \\    const uint m = nax_funnel(w2, w1, s);
        \\    const uint a = nax_funnel(w1, w0, s);
        \\    const ulong lo = as_type<ulong>(uint2(c, m));
        \\    const ulong hi = as_type<ulong>(uint2(m, a));
        \\    uint cw5;
        \\    if (N <= 62u) cw5 = uint(lo >> W);
        \\    else cw5 = uint(hi >> (W - 32u));
        \\    const half2 hp0 = nax_pairh_fc<Scaled>(uint2(uint(hi >> (W + s0 - 32u)), uint(hi >> (W + s1 - 32u))), N);
        \\    const half2 hp1 = nax_pairh_fc<Scaled>(uint2(uint(hi >> (W + s4 - 32u)), cw5), N);
        \\    const half2 hp2 = nax_pairh_fc<Scaled>(uint2(uint(lo >> s0), uint(lo >> s1)), N);
        \\    const half2 hp3 = nax_pairh_fc<Scaled>(uint2(c >> s4, c), N);
        \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
        \\  } else {
        \\    const uint p3 = l == 0u ? W - 1u : l - 1u;
        \\    const uint p2 = p3 == 0u ? W - 1u : p3 - 1u;
        \\    const uint p1 = p2 == 0u ? W - 1u : p2 - 1u;
        \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
        \\    const uint w4 = words[l], w3 = words[p3], w2 = words[p2], w1 = words[p1], w0 = words[p0];
        \\    const uint d0 = nax_funnel(w4, w3, s);
        \\    const uint d1 = nax_funnel(w3, w2, s);
        \\    const uint d2 = nax_funnel(w2, w1, s);
        \\    const uint d3 = nax_funnel(w1, w0, s);
        \\    const ulong q0 = as_type<ulong>(uint2(d0, d1));
        \\    const ulong q1 = as_type<ulong>(uint2(d1, d2));
        \\    const ulong q2 = as_type<ulong>(uint2(d2, d3));
        \\    const half2 hp0 = nax_pairh_fc<Scaled>(uint2(uint(q2 >> (W + s0 - 64u)), uint(q2 >> (W + s1 - 64u))), N);
        \\    const half2 hp1 = nax_pairh_fc<Scaled>(uint2(uint(q1 >> (W + s4 - 32u)), uint(q1 >> (W - 32u))), N);
        \\    const half2 hp2 = nax_pairh_fc<Scaled>(uint2(uint(q0 >> s0), uint(q0 >> s1)), N);
        \\    const half2 hp3 = nax_pairh_fc<Scaled>(uint2(d0 >> s4, d0), N);
        \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
        \\  }
        \\}
        \\__attribute__((always_inline)) static inline nfrag rows_wfrag_fc(uint N, const device uint *words, uint lane, uint, uint) {
        \\  return nax_wfrag_fc<false>(N, words, lane);
        \\}
        \\__attribute__((always_inline)) static inline uint nax_pack_i8_4(half2 a, half2 b) {
        \\  const uchar4 c0 = as_type<uchar4>(a);
        \\  const uchar4 c1 = as_type<uchar4>(b);
        \\  return as_type<uint>(uchar4(c0.x, c0.z, c1.x, c1.z));
        \\}
        \\__attribute__((always_inline)) static inline uint2 nax_wfrag_i8_fc(uint N, const device uint *words, uint lane, half inv_sw_h) {
        \\  const half2 inv2 = half2(inv_sw_h);
        \\  const bool fold = exl3_fold4096_fc();
        \\  const nfrag w = fold ? nax_wfrag_fc<false>(N, words, lane) : nax_wfrag_fc<true>(N, words, lane);
        \\  const half2 bias = fold ? half2(0.375h) : half2(1536.0h);
        \\  const half2 q0 = metal::fma(half2(w[0], w[1]), inv2, bias);
        \\  const half2 q1 = metal::fma(half2(w[2], w[3]), inv2, bias);
        \\  const half2 q2 = metal::fma(half2(w[4], w[5]), inv2, bias);
        \\  const half2 q3 = metal::fma(half2(w[6], w[7]), inv2, bias);
        \\  return uint2(nax_pack_i8_4(q0, q1), nax_pack_i8_4(q2, q3));
        \\}
        \\
    ;
    return std.mem.concat(a, u8, &.{ prefix, src_f16.GEMM_NAX_FRAGS[tail_at..] });
}

pub const hdr_codec: usize = 0;

pub const hdr_codec_smat: usize = 1;

pub const hdr_codec_nax: usize = 2;

pub const hdr_codec_rows_simd: usize = 3;

pub const hdr_codec_rows_simd_cnt: usize = 4;

pub const hdr_codec_rows_nax: usize = 5;

pub const hdr_codec_rows_nax_cnt: usize = 6;

pub const hdr_rg_codec: usize = 7;

pub const hdr_codec_rows_smat: usize = 8;

pub const hdr_codec_rows_smat_cnt: usize = 9;

pub const EXL3_FC_DT_HELPERS: []const u8 =
    \\static inline uint exl3_dt_bytes(int dt) { return (dt == SUSHI_DT_F32) ? 4u : 2u; }
    \\static inline float exl3_fc_mul_round(float a, float b, int dt) {
    \\  #pragma clang fp contract(off)
    \\  if (dt == SUSHI_DT_BF16) return float(bfloat16_t(a) * bfloat16_t(b));
    \\  if (dt == SUSHI_DT_F16) return float(half(a) * half(b));
    \\  return a * b;
    \\}
    \\static inline float exl3_rope_lane_fc(float a, uint ch, uint lane, float pf, const device float *freqs, int HD, int RD, int dt) {
    \\  #pragma clang fp contract(off)
    \\  const uint HEAD = uint(HD - RD);
    \\  if (ch < HEAD) return a;
    \\  const float partner = metal::simd_shuffle_xor(a, ushort(1));
    \\  const float x1 = (lane & 1u) == 0u ? a : partner;
    \\  const float x2 = (lane & 1u) == 0u ? partner : a;
    \\  const float theta = pf * freqs[(ch - HEAD) >> 1u];
    \\  const float cs = metal::precise::cos(theta), sn = metal::precise::sin(theta);
    \\  return sushi_fc_round((lane & 1u) == 0u ? x1 * cs - x2 * sn : x1 * sn + x2 * cs, dt);
    \\}
    \\
;

pub const ROWS_HELPERS_FC: [:0]const u8 = project_rows.ROWS_HELPERS ++ EXL3_FC_DT_HELPERS;
pub const ROWS_RING_HELPERS_FC: [:0]const u8 = project_rows.ROWS_RING_HELPERS ++ EXL3_FC_DT_HELPERS;

pub fn exl3HeaderFn(a: std.mem.Allocator, arg: usize) ![]const u8 {
    switch (arg) {
        hdr_codec => return buildCodecHeader(a, .{ .fc_nhw = true }),
        hdr_codec_smat => {
            const c = try buildCodecHeader(a, .{ .fc_nhw = true });
            return std.mem.concat(a, u8, &.{ c, FC_SMAT_FRAGS });
        },
        hdr_codec_nax => {
            const c = try buildCodecHeader(a, .{ .fc_nhw = true });
            const f = try buildNaxFragsFc(a);
            return std.mem.concat(a, u8, &.{ src_f16.GEMM_NAX_INCLUDES, c, f });
        },
        hdr_codec_rows_simd => {
            const c = try buildCodecHeader(a, .{ .fc_nhw = true });
            return std.mem.concat(a, u8, &.{ c, project_rows.ROWS_HELPERS, EXL3_FC_DT_HELPERS });
        },
        hdr_codec_rows_simd_cnt => {
            const c = try buildCodecHeader(a, .{ .fc_nhw = true });
            return std.mem.concat(a, u8, &.{ c, project_rows.ROWS_HELPERS, EXL3_FC_DT_HELPERS, project_rows.COUNTED_STORE });
        },
        hdr_codec_rows_nax => {
            const c = try buildCodecHeader(a, .{ .fc_nhw = true });
            const f = try buildNaxFragsFc(a);
            return std.mem.concat(a, u8, &.{ src_f16.GEMM_NAX_INCLUDES, c, f, project_rows.ROWS_HELPERS, EXL3_FC_DT_HELPERS });
        },
        hdr_codec_rows_nax_cnt => {
            const c = try buildCodecHeader(a, .{ .fc_nhw = true });
            const f = try buildNaxFragsFc(a);
            return std.mem.concat(a, u8, &.{ src_f16.GEMM_NAX_INCLUDES, c, f, project_rows.ROWS_HELPERS, EXL3_FC_DT_HELPERS, project_rows.COUNTED_STORE });
        },
        hdr_rg_codec => return buildCodecHeader(a, .{ .mixed_rate = true }),
        hdr_codec_rows_smat => {
            const c = try buildCodecHeader(a, .{ .fc_nhw = true });
            return std.mem.concat(a, u8, &.{ c, FC_SMAT_FRAGS, project_rows.ROWS_HELPERS, EXL3_FC_DT_HELPERS });
        },
        hdr_codec_rows_smat_cnt => {
            const c = try buildCodecHeader(a, .{ .fc_nhw = true });
            return std.mem.concat(a, u8, &.{ c, FC_SMAT_FRAGS, project_rows.ROWS_HELPERS, EXL3_FC_DT_HELPERS, project_rows.COUNTED_STORE });
        },
        else => unreachable,
    }
}

fn ensureUnrollLoop(a: std.mem.Allocator, src: []const u8, needle: []const u8) ![]u8 {
    if (std.mem.indexOf(u8, src, needle) == null) return a.dupe(u8, src);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, needle)) |at| {
        try out.appendSlice(a, src[pos..at]);
        // Check whether the immediately preceding non-whitespace line already has `unroll(full)`.
        const prefix = std.mem.trimEnd(u8, src[0..at], " \t\r\n");
        if (!std.mem.endsWith(u8, prefix, "unroll(full)")) {
            try out.appendSlice(a, "#pragma clang loop unroll(full)\n");
        }
        try out.appendSlice(a, needle);
        pos = at + needle.len;
    }
    try out.appendSlice(a, src[pos..]);
    return out.toOwnedSlice(a);
}

fn ensureUnrollP4(a: std.mem.Allocator, src: []const u8) ![]u8 {
    var s = try ensureUnrollLoop(a, src, "for (uint u = 0u; u < 2u; u++) {");
    s = try ensureUnrollLoop(a, s, "for (uint o = 0u; o < 2u; o++) {");
    s = try ensureUnrollLoop(a, s, "for (uint p = 0u; p < 4u; p++) {");
    return s;
}

/// Rewrites template-parameterized lane readers to their function-constant (`_fc`) equivalents.
pub fn fcLaneRewrites(a: std.mem.Allocator, base: []u8) ![]u8 {
    var s = base;
    s = try replaceOptAlloc(a, s, "exl3_lane_bits<N>", "uint3");
    s = try replaceOptAlloc(a, s, "exl3_lane<N>(", "exl3_lane_fc(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p2_load<N>(", "exl3_p2_load_fc(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p2_finish<N>(", "exl3_p2_finish_fc(N, ");
    s = try replaceOptAlloc(a, s, "if constexpr (exl3_use_p2(N))", "if (exl3_use_p2(N))");
    s = try replaceOptAlloc(a, s, "if constexpr (exl3_use_p1_4grp(N))", "if (exl3_use_p1_4grp(N))");
    s = try replaceOptAlloc(a, s, "exl3_lane_word(", "exl3_lane_word_fc(N, ");
    return s;
}

/// Converts a single-rate kernel body whose `NHW` is a `[[function_constant]]` so its fragment/lane readers
/// dispatch via small structural leaf arms specialized at PSO creation, with zero whole-body rate duplication.
pub fn fcSingleRateNhw(a: std.mem.Allocator, base: []const u8) ![]u8 {
    var s = try a.dupe(u8, base);
    s = try replaceOptAlloc(a, s, "constexpr uint N = uint(NHW);", "const uint N = uint(NHW);");
    s = try replaceOptAlloc(a, s, "constexpr uint PACKED_HW = N;", "const uint PACKED_HW = N;");
    s = try replaceOptAlloc(a, s, "constexpr uint PACKED_W = N / 2u;", "const uint PACKED_W = N / 2u;");
    s = try replaceOptAlloc(a, s, "constexpr uint sh[8] = ", "const uint sh[8] = ");
    s = try fcLaneRewrites(a, s);
    s = try replaceOptAlloc(a, s, "exl3_p1_load<N>(", "exl3_p1_load_fc(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_decode4<N>(", "exl3_p1_decode4_fc(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_stream_mac8<N, true>(", "exl3_p1_stream_mac8_fc<true>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_stream_mac8<N,true>(", "exl3_p1_stream_mac8_fc<true>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_stream_mac8<N, false>(", "exl3_p1_stream_mac8_fc<false>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_stream_mac8<N,false>(", "exl3_p1_stream_mac8_fc<false>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_stream_mac8<N>(", "exl3_p1_stream_mac8_fc<false>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_pi_mac8<N, true>(", "exl3_p1_pi_mac8_fc<true>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_pi_mac8<N,true>(", "exl3_p1_pi_mac8_fc<true>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_pi_mac8<N, false>(", "exl3_p1_pi_mac8_fc<false>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_pi_mac8<N,false>(", "exl3_p1_pi_mac8_fc<false>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_pi_mac8<N>(", "exl3_p1_pi_mac8_fc<false>(N, ");
    s = try replaceOptAlloc(a, s, "exl3_p1_decode_w4<N>(", "exl3_p1_decode_w4_fc(N, ");
    s = try replaceOptAlloc(a, s, "smat_group<N>(", "smat_group_fc<false>(N, ");
    s = try replaceOptAlloc(a, s, "nax_wfrag_k<N, true>(", "nax_wfrag_fc<true>(N, ");
    s = try replaceOptAlloc(a, s, "nax_wfrag_k<N>(", "nax_wfrag_fc<false>(N, ");
    s = try replaceOptAlloc(a, s, "nax_wfrag_i8_k<N>(", "nax_wfrag_i8_fc(N, ");
    s = try replaceOptAlloc(a, s, "rows_wfrag<N>(", "rows_wfrag_fc(N, ");
    s = try ensureUnrollP4(a, s);
    return s;
}

/// Converts runtime `CLAMP_LIMIT` / `vals` / `counts` / `prepared` / `seen` / `if constexpr` to FC-safe MSL.
pub fn fcCleanSource(a: std.mem.Allocator, base: []const u8) ![]u8 {
    var s = try a.dupe(u8, base);
    s = try replaceOptAlloc(a, s, "if constexpr (CLAMP_LIMIT > 0) {", "if (CLAMP_LIMIT > 0) {");
    s = try replaceOptAlloc(a, s, "if constexpr (CLAMP_LIMIT <= 128) {", "if (CLAMP_LIMIT <= 128) {");
    s = try replaceOptAlloc(a, s, "if constexpr (CLAMP_LIMIT > 256) {", "if (CLAMP_LIMIT > 256) {");
    s = try replaceOptAlloc(a, s, "threadgroup float vals[uint(TOPK) * 128u];", std.fmt.comptimePrint("threadgroup float vals[{d}u * 128u];", .{tg_caps.topk}));
    s = try replaceOptAlloc(a, s, "threadgroup float4 vals4[(uint(TOPK) + 1u) * 32u];", std.fmt.comptimePrint("threadgroup float4 vals4[{d}u * 32u];", .{tg_caps.topk_fused + 1}));
    s = try replaceOptAlloc(a, s, "threadgroup uint counts[uint(EXPERTS)];", std.fmt.comptimePrint("threadgroup uint counts[{d}u];", .{tg_caps.experts}));
    s = try replaceOptAlloc(a, s, "constexpr uint IT = uint(IDIM) / TILE;", "const uint IT = uint(IDIM) / TILE;");
    s = try replaceOptAlloc(a, s, "constexpr uint KB = uint(IDIM) / 128u;", "const uint KB = uint(IDIM) / 128u;");
    s = try replaceOptAlloc(a, s, "constexpr uint OT = uint(ODIM) / TILE;", "const uint OT = uint(ODIM) / TILE;");
    s = try replaceOptAlloc(a, s, "constexpr uint OT = uint(ODIM) / 16u;", "const uint OT = uint(ODIM) / 16u;");
    s = try replaceOptAlloc(a, s, "constexpr uint SGS = uint(IDIM) / 128u;", "const uint SGS = uint(IDIM) / 128u;");
    s = try replaceOptAlloc(a, s, "constexpr uint KSPAN = uint(IDIM) / uint(NSPLIT);", "const uint KSPAN = uint(IDIM) / uint(NSPLIT);");
    s = try replaceOptAlloc(a, s, "constexpr uint NW = (uint(NSLOTS) + 31u) / 32u;", "const uint NW = (uint(NSLOTS) + 31u) / 32u;");
    s = try replaceOptAlloc(a, s, "constexpr uint CHUNK_FIT = (4096u / uint(GROUP)) / 128u * 128u;\nconstexpr uint CHUNK = CHUNK_FIT < KSPAN ? CHUNK_FIT : KSPAN;", "const uint CHUNK_FIT = (4096u / uint(GROUP)) / 128u * 128u;\nconst uint CHUNK = CHUNK_FIT < KSPAN ? CHUNK_FIT : KSPAN;");
    s = try replaceOptAlloc(a, s, "threadgroup half prepared[uint(GROUP) * CHUNK];", std.fmt.comptimePrint("threadgroup half prepared[{d}];", .{tg_caps.down_prepared}));
    s = try replaceOptAlloc(a, s, "threadgroup half prepared[2u * KSPAN];", std.fmt.comptimePrint("threadgroup half prepared[{d}];", .{tg_caps.pair_prepared}));
    s = try replaceOptAlloc(a, s, "threadgroup half prepared[uint(IDIM)];", std.fmt.comptimePrint("threadgroup half prepared[{d}];", .{tg_caps.down_prepared}));
    s = try replaceOptAlloc(a, s, "threadgroup float partial[SERIAL_REDUCTION?1024:2048];", "threadgroup float partial[2048];");
    s = try replaceOptAlloc(a, s, "threadgroup float partial[SERIAL_REDUCTION?1024:3072];", "threadgroup float partial[3072];");
    s = try replaceOptAlloc(a, s, "if constexpr(SERIAL_REDUCTION)", "if (SERIAL_REDUCTION)");
    s = try replaceOptAlloc(a, s, "threadgroup float fin[NORM];", std.fmt.comptimePrint("threadgroup float fin[{d}];", .{tg_caps.rms_fin}));
    s = try replaceOptAlloc(a, s, "constexpr uint U = uint(KV_D) * sizeof(OutT) / 16u;", "const uint U = uint(KV_D) * sizeof(OutT) / 16u;");
    s = try replaceOptAlloc(a, s, "constexpr uint Q_SGS = uint(NORM) / 128u;", "const uint Q_SGS = uint(NORM) / 128u;");
    s = try replaceOptAlloc(a, s, "constexpr uint KHEAD = uint(KV_D - RD);", "const uint KHEAD = uint(KV_D - RD);");
    s = try replaceOptAlloc(a, s, "float sv[HC];", std.fmt.comptimePrint("float sv[{d}];", .{tg_caps.expand_hc}));
    return s;
}

/// Adds FC_I41 (`EXL3_CLAMP_LIMIT`) SwiGLU clamping to `DECODE_MID_SOURCE` / `DOWN_FUSED_SOURCE`:
/// `1..128` clamps gate pre-SiLU (`silu(min(g, L)) * clamp(u, -L, L)`),
/// `256 + L` (`> 256`) clamps post-SiLU (`min(silu(g), L) * clamp(u, -L, L)`).
pub fn addFcClamp(a: std.mem.Allocator, base: []const u8) ![]u8 {
    var s = try a.dupe(u8, base);
    for ([_][]const u8{ "g", "u", "silu" }) |w| for (0..4) |k| {
        var old_buf: [32]u8 = undefined;
        var new_buf: [32]u8 = undefined;
        const old = std.fmt.bufPrint(&old_buf, "const float {s}{d} = ", .{ w, k }) catch unreachable;
        const new = std.fmt.bufPrint(&new_buf, "float {s}{d} = ", .{ w, k }) catch unreachable;
        s = try replaceOnceAlloc(a, s, old, new);
    };
    const clamp_block =
        \\if (FC_I41 > 0 && FC_I41 <= 128) {
        \\  g0 = min(g0, float(FC_I41)); g1 = min(g1, float(FC_I41));
        \\  g2 = min(g2, float(FC_I41)); g3 = min(g3, float(FC_I41));
        \\  u0 = clamp(u0, -float(FC_I41), float(FC_I41));
        \\  u1 = clamp(u1, -float(FC_I41), float(FC_I41));
        \\  u2 = clamp(u2, -float(FC_I41), float(FC_I41));
        \\  u3 = clamp(u3, -float(FC_I41), float(FC_I41));
        \\}
        \\const float ysig0 =
    ;
    s = try replaceOnceAlloc(a, s, "const float ysig0 =", clamp_block);
    const post_clamp_block =
        \\if (FC_I41 > 256) {
        \\  const float plim = float(FC_I41 - 256);
        \\  silu0 = min(silu0, plim); silu1 = min(silu1, plim);
        \\  silu2 = min(silu2, plim); silu3 = min(silu3, plim);
        \\  u0 = clamp(u0, -plim, plim);
        \\  u1 = clamp(u1, -plim, plim);
        \\  u2 = clamp(u2, -plim, plim);
        \\  u3 = clamp(u3, -plim, plim);
        \\}
        \\const float h0 = silu0 * u0;
    ;
    return replaceOnceAlloc(a, s, "const float h0 = silu0 * u0;", post_clamp_block);
}

/// Builds a mixed-rate `rate_groups` kernel body with unrolled `proj = 0u` / `proj = 1u` rate switches,
/// `FC_B13` (`EXL3_TILE_MAJOR`) retile, and `FC_I41` (`EXL3_CLAMP_LIMIT`) SwiGLU clamp.
pub const RgKind = enum { pair, down, pair_prepared, down_prepared, pair_split };

pub fn emitFuseBranch(out: *std.ArrayList(u8), a: std.mem.Allocator, ax: []const u8, ay: []const u8, body: []const u8, is_a: bool) !void {
    try out.print(a, "{{\nconst uint fz_l = {s};\nconst uint3 fz_tgp = uint3(fz_l % uint({s}), (fz_l / uint({s})) % uint({s}), fz_l / uint({s} * {s}));\n", .{
        if (is_a) "(FZ_B_FIRST != 0 ? fz_lin - uint(FZ_NB) : fz_lin)" else "(FZ_B_FIRST != 0 ? fz_lin : fz_lin - uint(FZ_NA))",
        ax,
        ax,
        ay,
        ax,
        ay,
    });
    try out.appendSlice(a, body);
    try out.appendSlice(a, "\n}\n");
}

pub fn buildFusedSource(a: std.mem.Allocator, a_body_raw: []const u8, b_body_raw: []const u8, b_io: []const []const u8, b_ints: []const []const u8) ![]u8 {
    return buildFusedSourceGrid(a, a_body_raw, b_body_raw, b_io, b_ints, linear_grid);
}

pub const linear_grid = "const uint fz_lin = uint(threadgroup_position_in_grid.x);\n";

pub fn buildFusedSourceGrid(a: std.mem.Allocator, a_body_raw: []const u8, b_body_raw: []const u8, b_io: []const []const u8, b_ints: []const []const u8, comptime grid: []const u8) ![]u8 {
    const a_body = try std.mem.replaceOwned(u8, a, a_body_raw, "threadgroup_position_in_grid", "fz_tgp");
    const b_body = try renamePartB(a, b_body_raw, b_io, b_ints, true);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, grid);
    try out.appendSlice(a, "if (FZ_B_FIRST != 0 ? fz_lin >= uint(FZ_NB) : fz_lin < uint(FZ_NA)) ");
    try emitFuseBranch(&out, a, "FZ_AX", "FZ_AY", a_body, true);
    try out.appendSlice(a, "else ");
    try emitFuseBranch(&out, a, "FZ_BX", "FZ_BY", b_body, false);
    return out.toOwnedSlice(a);
}

/// Fold optional resident `OT_STRIDE`/`OT_LO` (default 0) into fused specs in-place so TP1 and
/// adaptive TP2/TP4 share the same AIR functions while specializing away `OT_STRIDE == 0` at PSO time.
pub fn foldResidentFusedSpecs(comptime list: []const KernelSpec, comptime prefill: bool) [list.len]KernelSpec {
    @setEvalBranchQuota(1000000);
    var specs: [list.len]KernelSpec = undefined;
    inline for (list, 0..) |base, idx| {
        const is_mid = if (prefill)
            std.mem.startsWith(u8, base.name, "sushi_exl3_fz_prefill_mid")
        else
            std.mem.eql(u8, base.name, "sushi_exl3_fz_mid") or std.mem.eql(u8, base.name, "sushi_exl3_fz_mid_snax");
        const is_pair = !prefill and std.mem.startsWith(u8, base.name, "sushi_exl3_fz_pair");
        const is_down = !prefill and std.mem.startsWith(u8, base.name, "sushi_exl3_fz_down");
        if (is_mid or is_pair or is_down) {
            var result = base;
            result.params = base.params ++ &[_]ParamSpec{ fcIntDefault("OT_STRIDE", 0), fcIntDefault("OT_LO", 0) };
            result.source_fn = custom.codegenFn(struct {
                fn emit(a: std.mem.Allocator, arg: usize) ![]const u8 {
                    const body = try base.source_fn.?(a, arg);
                    defer a.free(body);
                    const patch = @import("sushi_exl3").rate_groups_kernels;
                    return if (prefill) patch.foldResidentPrefillMid(a, body) else patch.foldResidentBody(a, body, .{
                        .down = !is_pair,
                        .pack_pair = is_pair,
                        .shared_nax_pair = is_pair and (std.mem.indexOf(u8, base.name, "_snax") != null or std.mem.indexOf(u8, base.name, "_smat") != null),
                        .pm_down = if (!is_down) .none else if (std.mem.indexOf(u8, base.name, "_g") != null) .grouped else .ungrouped,
                        .mid = is_mid,
                    });
                }
            }.emit);
            specs[idx] = result;
        } else {
            specs[idx] = base;
        }
    }
    return specs;
}

pub fn srcClean(comptime raw: []const u8) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            return fcCleanSource(a, raw);
        }
    }.f;
}

pub fn srcSingleClean(comptime raw: []const u8) ?custom.SourceFn {
    if (!custom.is_codegen) return null;
    return struct {
        fn f(a: std.mem.Allocator, _: usize) ![]const u8 {
            const clean = try fcCleanSource(a, raw);
            return fcSingleRateNhw(a, clean);
        }
    }.f;
}

pub fn sameOrBfFilter(vals: []const CtVal) bool {
    const t = vals[0].dtype;
    const sh = vals[1].dtype;
    return t == sh or sh == .bfloat16;
}

pub fn codecSpec(
    comptime base: []const u8,
    comptime nax: bool,
    comptime h_codec: usize,
    comptime sfn: ?custom.SourceFn,
    comptime ins: []const InputSlot,
    comptime outs: []const OutputSlot,
    comptime params: []const ParamSpec,
) [1]KernelSpec {
    return codecSpecFiltered(base, nax, h_codec, sfn, ins, outs, params, null);
}

pub fn codecSpecFiltered(
    comptime base: []const u8,
    comptime nax: bool,
    comptime h_codec: usize,
    comptime sfn: ?custom.SourceFn,
    comptime ins: []const InputSlot,
    comptime outs: []const OutputSlot,
    comptime params: []const ParamSpec,
    comptime fc_filter: ?custom.FcFilterFn,
) [1]KernelSpec {
    return .{
        .{ .name = base, .nax = nax, .header_fn = custom.codegenFn(exl3HeaderFn), .source_arg = h_codec, .source_fn = sfn, .inputs = ins, .outputs = outs, .params = params, .fc_filter = fc_filter },
    };
}

pub fn nhwParams(comptime rest: []const ParamSpec) [rest.len + 1]ParamSpec {
    var out: [rest.len + 1]ParamSpec = undefined;
    out[0] = fcInt("NHW");
    for (rest, 0..) |p, i| out[i + 1] = p;
    return out;
}

pub const gemm_ins = [_]InputSlot{
    inSlot("x", fix(.float16)),
    inSlot("trellis", fix(.uint16)),
    idxSlot("eids"),
    inSlot("wstarts", fix(.uint32)),
    inSlot("wnlive", fix(.uint32)),
};

pub const gemm_outs = [_]OutputSlot{outSlot("y", fix(.float16))};

pub const gemm_sorted_p = nhwParams(&.{ fcInt("IDIM"), fcInt("ODIM"), fcInt("WIN") });

pub fn findIntTarg(targs: []const RuntimeTarg, name: []const u8) ?i32 {
    for (targs) |ta| {
        if (std.mem.eql(u8, ta.name, name) and ta.value == .int) return ta.value.int;
    }
    return null;
}

pub const RowsSourceKind = enum { simd, smat, nax };

/// Transforms `project_rows` SIMD, SMAT, or NAX body to FC-safe MSL (`IDIM, ODIM, ROWS, GROUPS, NSPLIT, CHUNK, FOLD, SB1..3, R32, SW` as FCs).
pub fn transformRowsSource(a: std.mem.Allocator, base: []const u8, kind: RowsSourceKind, is_counted: bool) ![]u8 {
    var s = try a.dupe(u8, base);
    // Common ROWS_HEAD CT->FC conversions
    s = try replaceOnceAlloc(a, s, "constexpr uint OT = uint(ODIM) / TILE;", "const uint OT = uint(ODIM) / TILE;");
    s = try replaceOnceAlloc(a, s, "constexpr uint KT = uint(IDIM) / uint(NSPLIT) / TILE;", "const uint KT = uint(IDIM) / uint(NSPLIT) / TILE;");
    s = try replaceOnceAlloc(a, s, "constexpr uint CT = uint(CHUNK) / TILE;", "const uint CT = uint(CHUNK) / TILE;");
    if (kind == .nax and !is_counted) {
        s = try replaceOnceAlloc(a, s, "constexpr uint PREP_F = uint(ROWS) * uint(CHUNK) / 2u;", std.fmt.comptimePrint("constexpr uint PREP_F = (NAX_K32 && KPH == 2 && RC_ == 8u) ? {d}u : {d}u;", .{ @divExact(tg_caps.rows_prep_halves, 4), @divExact(tg_caps.rows_prep_halves, 2) }));
    } else {
        s = try replaceOnceAlloc(a, s, "constexpr uint PREP_F = uint(ROWS) * uint(CHUNK) / 2u;", std.fmt.comptimePrint("constexpr uint PREP_F = {d}u;", .{@divExact(tg_caps.rows_prep_halves, 2)}));
    }
    s = try replaceAllAlloc(a, s, "if constexpr (GROUPS > 1) {", "if (GROUPS > 1) {");
    s = try replaceOnceAlloc(a, s, "if constexpr (uint(SB1) < uint(ODIM)) {", "if (uint(SB1) < uint(ODIM)) {");
    s = try replaceOptAlloc(a, s, "static_assert(GROUPS == 1, \"a launch that reads partials has one bank\");", "");

    switch (kind) {
        .nax => {
            s = try replaceOnceAlloc(a, s, "constexpr uint PART_F = ((ROWS <= 8 ? (uint)ROWS : 8u) * KPARTS > (uint)ROWS ? (ROWS <= 8 ? (uint)ROWS : 8u) * KPARTS : (uint)ROWS) * 128u;", "constexpr uint RC_ = uint(ROW_CAP); constexpr uint PART_F = ((RC_ <= 8u ? RC_ : 8u) * KPARTS > RC_ ? (RC_ <= 8u ? RC_ : 8u) * KPARTS : RC_) * 128u;");
            s = try replaceOnceAlloc(a, s, "constexpr uint NBUF = PART_F >= 2u * PREP_F ? 2u : 1u;", "const uint NBUF = ((PREP_F > PART_F ? PREP_F : PART_F) >= uint(ROWS) * uint(CHUNK)) ? 2u : 1u;");
            s = try replaceOnceAlloc(a, s, "if constexpr (NBUF == 1u) {", "if (NBUF == 1u) {");
            s = try replaceAllAlloc(a, s, "rows_wfrag<N, R32, SW>(wp, lane)", "rows_wfrag<N>(wp, lane, uint(R32), uint(SW))");
            s = try replaceOptAlloc(a, s, "rows_wfrag<N, R32, SW>(wp1, lane)", "rows_wfrag<N>(wp1, lane, uint(R32), uint(SW))");
            s = try replaceOnceAlloc(a, s, "rows_wfrag<N, R32, SW>(wp + PACKED_W, lane)", "rows_wfrag<N>(wp + PACKED_W, lane, uint(R32), uint(SW))");
            s = try replaceAllAlloc(a, s, "if constexpr (FOLD || KPARTS > 1u)", "if (FOLD != 0 || KPARTS > 1u)");
            s = try replaceOnceAlloc(a, s, "if constexpr (FOLD) {", "if (FOLD != 0) {");
            s = try replaceOnceAlloc(a, s, "} else if constexpr (KPARTS > 1u) {", "} else if (KPARTS > 1u) {");
        },
        .smat => {
            s = try replaceOnceAlloc(a, s, "constexpr uint PART_F = uint(ROWS) * KPARTS * 128u;", "constexpr uint PART_F = uint(ROW_CAP) * KPARTS * 128u;");
            s = try replaceOnceAlloc(a, s, "constexpr uint MB = (uint(ROWS) + 7u) / 8u;", "constexpr uint MB = (uint(ROW_CAP) + 7u) / 8u;");
            s = try replaceOptAlloc(a, s, "if constexpr (EXL3_LANE_FIRST == 0u) {", "if (EXL3_LANE_FIRST == 0u) {");
            s = try replaceAllAlloc(a, s, "if constexpr (FOLD || KPARTS > 1u) tgm[", "if (FOLD != 0 || KPARTS > 1u) tgm[");
            s = try replaceOnceAlloc(a, s, "if constexpr (FOLD) {", "if (FOLD != 0) {");
            s = try replaceOnceAlloc(a, s, "} else if constexpr (KPARTS > 1u) {", "} else if (KPARTS > 1u) {");
        },
        .simd => {
            s = try replaceOnceAlloc(a, s, "constexpr uint PART_F = uint(ROWS) * KPARTS * TGT * 16u;", "constexpr uint PART_F = uint(ROW_CAP) * KPARTS * TGT * 16u;");
            s = try replaceOnceAlloc(a, s, "float acc[ROWS][2][2] = {};", "float acc[ROW_CAP][2][2] = {};");
            s = try replaceOnceAlloc(a, s, "if constexpr (uint(ROWS) > 0u) {\n        constexpr uint RN = uint(ROWS) - 0u < 4u ? uint(ROWS) - 0u : 4u;", "if (uint(ROWS) > 0u) {\n        const uint RN = uint(ROWS) < 4u ? uint(ROWS) : 4u;");
            s = try replaceOnceAlloc(a, s, "if constexpr (uint(ROWS) > 4u) {\n        constexpr uint RN = uint(ROWS) - 4u < 4u ? uint(ROWS) - 4u : 4u;", "if constexpr (ROW_CAP > 4) { if (uint(ROWS) > 4u) {\n        const uint RN = uint(ROWS) - 4u < 4u ? uint(ROWS) - 4u : 4u;");
            // Close the extra `{` opened by `if constexpr (ROW_CAP > 4) {` right after the second block.
            s = try replaceOnceAlloc(a, s, "acc[4u + r][o][p >> 1u] = fma(i2.y, wd[o][p].y, fma(i2.x, wd[o][p].x, acc[4u + r][o][p >> 1u]));\n            }\n          }\n        }\n      }", "acc[4u + r][o][p >> 1u] = fma(i2.y, wd[o][p].y, fma(i2.x, wd[o][p].x, acc[4u + r][o][p >> 1u]));\n            }\n          }\n        }\n      } }");
            s = try replaceOnceAlloc(a, s, "if constexpr (FOLD) {", "if (FOLD != 0) {");
        },
    }

    if (is_counted) {
        s = try replaceOptAlloc(a, s, "static_assert(PART_F >= uint(ROWS) * 128u, \"the finish sums a block's rows in tgm\");", "static_assert(PART_F >= 128u, \"tgm holds at least one block\");");
        s = try replaceOptAlloc(a, s, "static_assert(GROUPS == 2, \"a pair is two banks\");", "");
        // Replace COUNTED_SUM block (handles both plain PB=y and pair PB=(y0 + ...))
        const old_sum_prefix =
            \\    constexpr uint TT = SGS * 32u;
            \\    constexpr uint PER = (uint(ROWS) * 128u + TT - 1u) / TT;
            \\    constexpr uint BATCH = PER * uint(NSPLIT) <= 96u ? PER : 1u;
            \\    for (uint k0 = 0u; k0 < PER; k0 += BATCH) {
            \\      float pv[BATCH][NSPLIT];
            \\      #pragma clang loop unroll(full)
            \\      for (uint k = 0u; k < BATCH; k++) {
            \\        const uint i = lid + (k0 + k) * TT;
            \\        if (i < uint(ROWS) * 128u) {
            \\          const uint r = i / 128u;
            \\          device metal::atomic_float *p = (device metal::atomic_float *)
        ;
        const old_sum_suffix =
            \\ + (size_t)r * uint(NSPLIT) * uint(ODIM) + blk * 128u + (i - r * 128u);
            \\          #pragma clang loop unroll(full)
            \\          for (uint s = 0u; s < uint(NSPLIT); s++) pv[k][s] = metal::atomic_load_explicit(p + (size_t)s * uint(ODIM), metal::memory_order_relaxed);
            \\        }
            \\      }
            \\      #pragma clang loop unroll(full)
            \\      for (uint k = 0u; k < BATCH; k++) {
            \\        const uint i = lid + (k0 + k) * TT;
            \\        if (i < uint(ROWS) * 128u) {
            \\          float acc = 0.0f;
            \\          #pragma clang loop unroll(full)
            \\          for (uint s = 0u; s < uint(NSPLIT); s++) acc += pv[k][s];
            \\          tgm[i] = acc;
            \\        }
            \\      }
            \\    }
        ;
        const p_start = std.mem.indexOf(u8, s, old_sum_prefix) orelse std.debug.panic("metallib_exl3: missing COUNTED_SUM prefix", .{});
        const pb_start = p_start + old_sum_prefix.len;
        const pb_end = std.mem.indexOfPos(u8, s, pb_start, old_sum_suffix) orelse std.debug.panic("metallib_exl3: missing COUNTED_SUM suffix", .{});
        const pb_expr = s[pb_start..pb_end];
        const new_sum = try std.fmt.allocPrint(a,
            \\    constexpr uint TT = SGS * 32u;
            \\    const uint PER = (uint(ROWS) * 128u + TT - 1u) / TT;
            \\    for (uint k = 0u; k < PER; k++) {{
            \\      const uint i = lid + k * TT;
            \\      if (i < uint(ROWS) * 128u) {{
            \\        const uint r = i / 128u;
            \\        device metal::atomic_float *p = (device metal::atomic_float *){s} + (size_t)r * uint(NSPLIT) * uint(ODIM) + blk * 128u + (i - r * 128u);
            \\        float acc = 0.0f;
            \\        for (uint s = 0u; s < uint(NSPLIT); s++) acc += metal::atomic_load_explicit(p + (size_t)s * uint(ODIM), metal::memory_order_relaxed);
            \\        tgm[i] = acc;
            \\      }}
            \\    }}
        , .{pb_expr});
        s = try std.mem.concat(a, u8, &.{ s[0..p_start], new_sum, s[pb_end + old_sum_suffix.len ..] });

        // COUNTED_NORM FC conversions (present on _rms): avoid stack-spilling `tx[PP][4]` (up to 1 KiB/thread)
        // by reading L1-hot `fin` in two register-only passes while keeping exact fma/rsqrt/mul order.
        s = try replaceOptAlloc(a, s, "constexpr uint NB = uint(ODIM) / 128u;\n    constexpr uint PAIRS = uint(ROWS) * NB;\n    constexpr uint PP = (PAIRS + SGS - 1u) / SGS;\n    static_assert(NB <= 32u, \"a row's block sums are one simdgroup's lanes\");\n    threadgroup float t_sums[uint(ROWS) * 32u];\n    threadgroup float t_inv[ROWS];", "const uint NB = uint(ODIM) / 128u;\n    const uint PAIRS = uint(ROWS) * NB;\n    const uint PP = (PAIRS + SGS - 1u) / SGS;\n    threadgroup float t_sums[uint(ROW_CAP) * 32u];\n    threadgroup float t_inv[ROW_CAP];");
        s = try replaceOptAlloc(a, s,
            \\    for (uint i = lid; i < uint(ROWS) * 32u; i += SGS * 32u) t_sums[i] = 0.0f;
            \\    float tx[PP][4];
            \\    #pragma clang loop unroll(full)
            \\    for (uint k = 0u; k < PP; k++) {
            \\      const uint p = sg + k * SGS;
            \\      if (p < PAIRS) {
            \\        device metal::atomic_float *fp = (device metal::atomic_float *)fin + (size_t)(p / NB) * uint(ODIM) + (p % NB) * 128u + lane * 4u;
            \\        for (int i = 0; i < 4; i++) tx[k][i] = metal::atomic_load_explicit(fp + i, metal::memory_order_relaxed);
            \\      }
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    #pragma clang loop unroll(full)
            \\    for (uint k = 0u; k < PP; k++) {
            \\      const uint p = sg + k * SGS;
            \\      if (p < PAIRS) {
            \\        float acc = 0.0f;
            \\        for (int i = 0; i < 4; i++) acc = metal::fma(tx[k][i], tx[k][i], acc);
            \\        acc = simd_sum(acc);
            \\        if (lane == 0u) t_sums[(p / NB) * 32u + p % NB] = acc;
            \\      }
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    for (uint r = sg; r < uint(ROWS); r += SGS) {
            \\      const float acc = simd_sum(t_sums[r * 32u + lane]);
            \\      if (lane == 0u) t_inv[r] = metal::precise::rsqrt(acc / uint(ODIM) + eps[0]);
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    #pragma clang loop unroll(full)
            \\    for (uint k = 0u; k < PP; k++) {
            \\      const uint p = sg + k * SGS;
            \\      if (p < PAIRS) {
            \\        const uint c0 = (p % NB) * 128u + lane * 4u;
            \\        device float *fr = fin + (size_t)(p / NB) * uint(ODIM) + c0;
            \\        for (int i = 0; i < 4; i++) fr[i] = float(w[c0 + uint(i)]) * (tx[k][i] * t_inv[p / NB]);
            \\      }
            \\    }
        ,
            \\    for (uint i = lid; i < uint(ROWS) * 32u; i += SGS * 32u) t_sums[i] = 0.0f;
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    for (uint k = 0u; k < PP; k++) {
            \\      const uint p = sg + k * SGS;
            \\      if (p < PAIRS) {
            \\        device metal::atomic_float *fp = (device metal::atomic_float *)fin + (size_t)(p / NB) * uint(ODIM) + (p % NB) * 128u + lane * 4u;
            \\        float acc = 0.0f;
            \\        #pragma clang loop unroll(full)
            \\        for (int i = 0; i < 4; i++) {
            \\          const float xv = metal::atomic_load_explicit(fp + i, metal::memory_order_relaxed);
            \\          acc = metal::fma(xv, xv, acc);
            \\        }
            \\        acc = simd_sum(acc);
            \\        if (lane == 0u) t_sums[(p / NB) * 32u + p % NB] = acc;
            \\      }
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    for (uint r = sg; r < uint(ROWS); r += SGS) {
            \\      const float acc = simd_sum(t_sums[r * 32u + lane]);
            \\      if (lane == 0u) t_inv[r] = metal::precise::rsqrt(acc / uint(ODIM) + eps[0]);
            \\    }
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    for (uint k = 0u; k < PP; k++) {
            \\      const uint p = sg + k * SGS;
            \\      if (p < PAIRS) {
            \\        const uint r = p / NB;
            \\        const uint c0 = (p % NB) * 128u + lane * 4u;
            \\        device metal::atomic_float *fp = (device metal::atomic_float *)fin + (size_t)r * uint(ODIM) + c0;
            \\        device float *fr = fin + (size_t)r * uint(ODIM) + c0;
            \\        const float inv = t_inv[r];
            \\        #pragma clang loop unroll(full)
            \\        for (int i = 0; i < 4; i++) {
            \\          const float xv = metal::atomic_load_explicit(fp + i, metal::memory_order_relaxed);
            \\          fr[i] = float(w[c0 + uint(i)]) * (xv * inv);
            \\        }
            \\      }
            \\    }
        );
        // COUNTED_PAIR_FIN FC conversions (present on _pair): ROW_CAP <= 8 and SGS >= 4 => RPS <= 2,
        // so two scalar float4 registers replace dynamic array indexing on `gv[q]` with zero stack.
        s = try replaceOptAlloc(a, s, "constexpr uint RPS = (uint(ROWS) + SGS - 1u) / SGS;\n  float4 gv[RPS];", "const uint RPS = (uint(ROWS) + SGS - 1u) / SGS;\n  float4 gv0 = 0.0f, gv1 = 0.0f;");
        s = try replaceOptAlloc(a, s,
            \\    #pragma clang loop unroll(full)
            \\    for (uint q = 0u; q < RPS; q++) {
            \\      const uint r = sg + q * SGS;
            \\      if (r < uint(ROWS)) {
            \\        const threadgroup float *pr = tgm + r * 128u + lane;
            \\        const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
            \\        const float4 o = float4(float(OutT(v.x * psc * float(sv[b]))), float(OutT(v.y * psc * float(sv[b + 32u]))), float(OutT(v.z * psc * float(sv[b + 64u]))), float(OutT(v.w * psc * float(sv[b + 96u]))));
            \\        if (h == 0u) {
            \\          gv[q] = o;
            \\        } else {
            \\          device float *yr = fin + (size_t)r * uint(ODIM) + b;
            \\          yr[0] = exl3_swiglu(gv[q].x, o.x);
            \\          yr[32] = exl3_swiglu(gv[q].y, o.y);
            \\          yr[64] = exl3_swiglu(gv[q].z, o.z);
            \\          yr[96] = exl3_swiglu(gv[q].w, o.w);
            \\        }
            \\      }
            \\    }
        ,
            \\    for (uint q = 0u; q < RPS; q++) {
            \\      const uint r = sg + q * SGS;
            \\      if (r < uint(ROWS)) {
            \\        const threadgroup float *pr = tgm + r * 128u + lane;
            \\        const float4 v = exl3_h128(float4(pr[0], pr[32], pr[64], pr[96]), lane);
            \\        const float4 o = float4(float(OutT(v.x * psc * float(sv[b]))), float(OutT(v.y * psc * float(sv[b + 32u]))), float(OutT(v.z * psc * float(sv[b + 64u]))), float(OutT(v.w * psc * float(sv[b + 96u]))));
            \\        if (h == 0u) {
            \\          if (q == 0u) gv0 = o; else gv1 = o;
            \\        } else {
            \\          const float4 g = (q == 0u) ? gv0 : gv1;
            \\          device float *yr = fin + (size_t)r * uint(ODIM) + b;
            \\          yr[0] = exl3_swiglu(g.x, o.x);
            \\          yr[32] = exl3_swiglu(g.y, o.y);
            \\          yr[64] = exl3_swiglu(g.z, o.z);
            \\          yr[96] = exl3_swiglu(g.w, o.w);
            \\        }
            \\      }
            \\    }
        );
    }
    return s;
}

/// Rewrites every `exl3_store(y + <idx>, <val>);` into `sushi_fc_st(y, <idx>, <val>, <dt_name>);`.
pub fn replaceExl3StoreFc(a: std.mem.Allocator, src: []const u8, dt_name: []const u8) ![]u8 {
    const needle = "exl3_store(y + ";
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, src, pos, needle)) |at| {
        try out.appendSlice(a, src[pos..at]);
        var i = at + needle.len;
        var depth: usize = 1;
        var comma_at: ?usize = null;
        while (i < src.len and depth > 0) : (i += 1) {
            const c = src[i];
            if (c == '(') {
                depth += 1;
            } else if (c == ')') {
                depth -= 1;
                if (depth == 0) break;
            } else if (c == ',' and depth == 1 and comma_at == null) {
                comma_at = i;
            }
        }
        const ca = comma_at orelse std.debug.panic("metallib_exl3: malformed exl3_store call", .{});
        const idx_expr = src[at + needle.len .. ca];
        const val_expr = std.mem.trim(u8, src[ca + 1 .. i], " \t");
        try out.print(a, "sushi_fc_st(y, {s}, {s}, {s})", .{ idx_expr, val_expr, dt_name });
        pos = i + 1;
    }
    try out.appendSlice(a, src[pos..]);
    return out.toOwnedSlice(a);
}

pub const RowsFcOpts = struct {
    x_dt: ?[]const u8 = null,
    y_dt: ?[]const u8 = null,
    out_dt: ?[]const u8 = null,
    xt_dt: ?[]const u8 = null,
    fin_dt: ?[]const u8 = null,
    w_dt: ?[]const u8 = null,
    is_rope: bool = false,
};

/// Rewrites `project_rows` dtype-dependent buffer loads/stores/pointer offsets to `[[function_constant]]`
/// `sushi_fc_ld`/`sushi_fc_st`/`sushi_fc_round`/`exl3_dt_bytes` calls while preserving exact arithmetic order.
pub fn transformRowsFcDtypes(a: std.mem.Allocator, base: []const u8, opts: RowsFcOpts) ![]u8 {
    var s = try a.dupe(u8, base);
    if (opts.x_dt) |xdt| {
        s = try replaceOptAlloc(a, s, "x += grp * uint(ROWS) * uint(IDIM);", try std.fmt.allocPrint(a, "x += grp * uint(ROWS) * uint(IDIM) * exl3_dt_bytes({s});", .{xdt}));
        s = try replaceOptAlloc(a, s, "x += grp * RN * uint(IDIM);", try std.fmt.allocPrint(a, "x += grp * RN * uint(IDIM) * exl3_dt_bytes({s});", .{xdt}));
        if (std.mem.indexOf(u8, s, "float(bfloat16_t(xr[lane]))") != null) {
            s = try replaceOnceAlloc(
                a,
                s,
                \\    const auto xr = x + (size_t)r * uint(IDIM) + k;
                \\    const float4 v = exl3_h128(float4(
                \\      float(bfloat16_t(xr[lane])) * float(suh[k + lane]),
                \\      float(bfloat16_t(xr[lane + 32u])) * float(suh[k + lane + 32u]),
                \\      float(bfloat16_t(xr[lane + 64u])) * float(suh[k + lane + 64u]),
                \\      float(bfloat16_t(xr[lane + 96u])) * float(suh[k + lane + 96u])), lane);
            ,
                try std.fmt.allocPrint(a,
                    \\    const size_t xoff = (size_t)r * uint(IDIM) + k;
                    \\    const float4 v = exl3_h128(float4(
                    \\      float(bfloat16_t(sushi_fc_ld(x, xoff + lane, {0s}))) * float(suh[k + lane]),
                    \\      float(bfloat16_t(sushi_fc_ld(x, xoff + lane + 32u, {0s}))) * float(suh[k + lane + 32u]),
                    \\      float(bfloat16_t(sushi_fc_ld(x, xoff + lane + 64u, {0s}))) * float(suh[k + lane + 64u]),
                    \\      float(bfloat16_t(sushi_fc_ld(x, xoff + lane + 96u, {0s}))) * float(suh[k + lane + 96u])), lane);
                , .{xdt}),
            );
        } else {
            s = try replaceOnceAlloc(
                a,
                s,
                \\    const auto xr = x + (size_t)r * uint(IDIM) + k;
                \\    const float4 v = exl3_h128(float4(
                \\      float(xr[lane]) * float(suh[k + lane]),
                \\      float(xr[lane + 32u]) * float(suh[k + lane + 32u]),
                \\      float(xr[lane + 64u]) * float(suh[k + lane + 64u]),
                \\      float(xr[lane + 96u]) * float(suh[k + lane + 96u])), lane);
            ,
                try std.fmt.allocPrint(a,
                    \\    const size_t xoff = (size_t)r * uint(IDIM) + k;
                    \\    const float4 v = exl3_h128(float4(
                    \\      sushi_fc_ld(x, xoff + lane, {0s}) * float(suh[k + lane]),
                    \\      sushi_fc_ld(x, xoff + lane + 32u, {0s}) * float(suh[k + lane + 32u]),
                    \\      sushi_fc_ld(x, xoff + lane + 64u, {0s}) * float(suh[k + lane + 64u]),
                    \\      sushi_fc_ld(x, xoff + lane + 96u, {0s}) * float(suh[k + lane + 96u])), lane);
                , .{xdt}),
            );
        }
    }
    if (opts.xt_dt) |xtdt| {
        s = try replaceOnceAlloc(
            a,
            s,
            "xv = float4(float(XT(xv.x * psc * float(xw[0]))), float(XT(xv.y * psc * float(xw[32]))), float(XT(xv.z * psc * float(xw[64]))), float(XT(xv.w * psc * float(xw[96]))));",
            try std.fmt.allocPrint(a, "xv = float4(sushi_fc_round(xv.x * psc * float(xw[0]), {0s}), sushi_fc_round(xv.y * psc * float(xw[32]), {0s}), sushi_fc_round(xv.z * psc * float(xw[64]), {0s}), sushi_fc_round(xv.w * psc * float(xw[96]), {0s}));", .{xtdt}),
        );
    }
    if (opts.y_dt) |ydt| {
        s = try replaceOptAlloc(a, s, "y += grp * (FOLD ? uint(ROWS) : uint(ROWS) * uint(NSPLIT)) * uint(ODIM);", try std.fmt.allocPrint(a, "y += grp * (FOLD ? uint(ROWS) : uint(ROWS) * uint(NSPLIT)) * uint(ODIM) * exl3_dt_bytes({s});", .{ydt}));
        s = try replaceOptAlloc(a, s, "y += grp * (FOLD ? RN : RN * uint(NSPLIT)) * uint(ODIM);", try std.fmt.allocPrint(a, "y += grp * (FOLD ? RN : RN * uint(NSPLIT)) * uint(ODIM) * exl3_dt_bytes({s});", .{ydt}));
        s = try replaceExl3StoreFc(a, s, ydt);
        if (opts.is_rope) {
            const odt = opts.out_dt orelse unreachable;
            s = try replaceOnceAlloc(a, s, "const auto yr = y + exl3_seg_at(", "const size_t yoff = exl3_seg_at(");
            s = try replaceOnceAlloc(
                a,
                s,
                \\    yr[0] = exl3_rope_lane<OutT>(OutT(v.x * psc * float(svh[ob])), ch, lane, pf, freqs, HD, RD);
                \\    yr[32] = exl3_rope_lane<OutT>(OutT(v.y * psc * float(svh[ob + 32u])), ch + 32u, lane, pf, freqs, HD, RD);
                \\    yr[64] = exl3_rope_lane<OutT>(OutT(v.z * psc * float(svh[ob + 64u])), ch + 64u, lane, pf, freqs, HD, RD);
                \\    yr[96] = exl3_rope_lane<OutT>(OutT(v.w * psc * float(svh[ob + 96u])), ch + 96u, lane, pf, freqs, HD, RD);
            ,
                try std.fmt.allocPrint(a,
                    \\    sushi_fc_st(y, yoff, exl3_rope_lane_fc(sushi_fc_round(v.x * psc * float(svh[ob]), {0s}), ch, lane, pf, freqs, HD, RD, {0s}), {1s});
                    \\    sushi_fc_st(y, yoff + 32u, exl3_rope_lane_fc(sushi_fc_round(v.y * psc * float(svh[ob + 32u]), {0s}), ch + 32u, lane, pf, freqs, HD, RD, {0s}), {1s});
                    \\    sushi_fc_st(y, yoff + 64u, exl3_rope_lane_fc(sushi_fc_round(v.z * psc * float(svh[ob + 64u]), {0s}), ch + 64u, lane, pf, freqs, HD, RD, {0s}), {1s});
                    \\    sushi_fc_st(y, yoff + 96u, exl3_rope_lane_fc(sushi_fc_round(v.w * psc * float(svh[ob + 96u]), {0s}), ch + 96u, lane, pf, freqs, HD, RD, {0s}), {1s});
                , .{ odt, ydt }),
            );
        } else {
            s = try replaceOnceAlloc(a, s, "const auto yr = y + exl3_seg_at(", "const size_t yoff = exl3_seg_at(");
            const fold_rep = if (opts.out_dt) |odt|
                try std.fmt.allocPrint(a,
                    \\    sushi_fc_st(y, yoff, sushi_fc_round(v.x * psc * float(svh[ob]), {0s}), {1s});
                    \\    sushi_fc_st(y, yoff + 32u, sushi_fc_round(v.y * psc * float(svh[ob + 32u]), {0s}), {1s});
                    \\    sushi_fc_st(y, yoff + 64u, sushi_fc_round(v.z * psc * float(svh[ob + 64u]), {0s}), {1s});
                    \\    sushi_fc_st(y, yoff + 96u, sushi_fc_round(v.w * psc * float(svh[ob + 96u]), {0s}), {1s});
                , .{ odt, ydt })
            else
                try std.fmt.allocPrint(a,
                    \\    sushi_fc_st(y, yoff, float(OutT(v.x * psc * float(svh[ob]))), {0s});
                    \\    sushi_fc_st(y, yoff + 32u, float(OutT(v.y * psc * float(svh[ob + 32u]))), {0s});
                    \\    sushi_fc_st(y, yoff + 64u, float(OutT(v.z * psc * float(svh[ob + 64u]))), {0s});
                    \\    sushi_fc_st(y, yoff + 96u, float(OutT(v.w * psc * float(svh[ob + 96u]))), {0s});
                , .{ydt});
            s = try replaceOnceAlloc(
                a,
                s,
                \\    yr[0] = OutT(v.x * psc * float(svh[ob]));
                \\    yr[32] = OutT(v.y * psc * float(svh[ob + 32u]));
                \\    yr[64] = OutT(v.z * psc * float(svh[ob + 64u]));
                \\    yr[96] = OutT(v.w * psc * float(svh[ob + 96u]));
            ,
                fold_rep,
            );
        }
    } else if (opts.out_dt) |odt| {
        // `y` is fixed `device float*`, only `OutT` is FC-folded (e.g. `rows*_thru_counted`).
        s = try replaceOnceAlloc(
            a,
            s,
            \\    yr[0] = OutT(v.x * psc * float(svh[ob]));
            \\    yr[32] = OutT(v.y * psc * float(svh[ob + 32u]));
            \\    yr[64] = OutT(v.z * psc * float(svh[ob + 64u]));
            \\    yr[96] = OutT(v.w * psc * float(svh[ob + 96u]));
        ,
            try std.fmt.allocPrint(a,
                \\    yr[0] = sushi_fc_round(v.x * psc * float(svh[ob]), {0s});
                \\    yr[32] = sushi_fc_round(v.y * psc * float(svh[ob + 32u]), {0s});
                \\    yr[64] = sushi_fc_round(v.z * psc * float(svh[ob + 64u]), {0s});
                \\    yr[96] = sushi_fc_round(v.w * psc * float(svh[ob + 96u]), {0s});
            , .{odt}),
        );
    }
    if (opts.fin_dt) |fdt| {
        const odt = opts.out_dt orelse unreachable;
        s = try replaceOptAlloc(a, s, "fin += grp * uint(ROWS) * uint(ODIM);", try std.fmt.allocPrint(a, "fin += grp * uint(ROWS) * uint(ODIM) * exl3_dt_bytes({s});", .{fdt}));
        s = try replaceOnceAlloc(a, s, "const auto yr = fin + exl3_seg_at(", "const size_t yoff = exl3_seg_at(");
        s = try replaceOnceAlloc(
            a,
            s,
            \\    exl3_fin(yr, OutT(v.x * psc * float(svh[b])));
            \\    exl3_fin(yr + 32u, OutT(v.y * psc * float(svh[b + 32u])));
            \\    exl3_fin(yr + 64u, OutT(v.z * psc * float(svh[b + 64u])));
            \\    exl3_fin(yr + 96u, OutT(v.w * psc * float(svh[b + 96u])));
        ,
            try std.fmt.allocPrint(a,
                \\    sushi_fc_st(fin, yoff, sushi_fc_round(v.x * psc * float(svh[b]), {0s}), {1s});
                \\    sushi_fc_st(fin, yoff + 32u, sushi_fc_round(v.y * psc * float(svh[b + 32u]), {0s}), {1s});
                \\    sushi_fc_st(fin, yoff + 64u, sushi_fc_round(v.z * psc * float(svh[b + 64u]), {0s}), {1s});
                \\    sushi_fc_st(fin, yoff + 96u, sushi_fc_round(v.w * psc * float(svh[b + 96u]), {0s}), {1s});
            , .{ odt, fdt }),
        );
    }
    if (opts.w_dt) |wdt| {
        s = try replaceOnceAlloc(
            a,
            s,
            "fr[i] = float(w[c0 + uint(i)]) * (xv * inv);",
            try std.fmt.allocPrint(a, "fr[i] = sushi_fc_ld(w, c0 + uint(i), {s}) * (xv * inv);", .{wdt}),
        );
    }
    return s;
}
