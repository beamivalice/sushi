const sources = @import("sushi_trellis_sources");
const codebook_tables = sources.codebook_tables;
const exl3 = sources.format;
const mlx = @import("tensor_host").tensor;
const std = @import("std");
const kernels = @import("expert_trellis_kernels.zig");
const src_f16 = sources.kernels_source_f16;

const N_CB = exl3.Codebook.count;

const N_WIN = exl3.Window.count;

const N_TABLES = codebook_tables.pack_table_count;

const TABLED_ROW0 = 2 * N_CB;

/// A table-keyed kernel needs its own slot for both folded and unfolded weights.
pub const SLOT_ROWS = TABLED_ROW0 + 2 * N_TABLES;

pub const KernelSlots = [SLOT_ROWS][N_WIN]?mlx.mlx_fast_metal_kernel;

pub const no_kernels: KernelSlots = @splat(@splat(null));

fn cbIndex(cb: exl3.Codebook) usize {
    return @backingInt(cb);
}

fn tableOf(dec: exl3.Decode) usize {
    return dec.table.?;
}

/// The slot row of `dec`, `unfolded` for the test seam's scale-in-weights variant.
pub fn slotRow(dec: exl3.Decode, unfolded: bool) usize {
    if (dec.usesTableKey()) return TABLED_ROW0 + 2 * tableOf(dec) + @intFromBool(unfolded);
    const row: usize = if (unfolded) N_CB else 0;
    return row + cbIndex(dec.codebook);
}

pub fn winSuffix(win: exl3.Window) [:0]const u8 {
    return switch (win) {
        .w16 => "",
        .w8 => "_w8",
        .w9 => "_w9",
        .w10 => "_w10",
        .w11 => "_w11",
        .w12 => "_w12",
        .w13 => "_w13",
        .w14 => "_w14",
        .w15 => "_w15",
        .w18 => "_w18",
        .w16_18 => "_w1618",
    };
}

pub fn cbSuffix(cb: exl3.Codebook) [:0]const u8 {
    return switch (cb) {
        .mul1 => "",
        .mcg => "_mcg",
        .alpha => "_alpha",
        .spec1 => "_spec1",
        .std1 => "_std1",
        .pair1 => "_pair1",
    };
}

/// The power of two `trellis_decode2` and `trellis_mma_pairh` leave out of a codebook's weights: a hash-mask or PAIR1
/// codebook's scale, restored by `trellis_out` once per stored sum instead of once per decoded pair.
pub fn foldScale(cb: exl3.Codebook) u32 {
    return if (cb.isHashMask()) exl3.hash_mask_scale else if (cb == .pair1) PAIR1_SCALE else 1;
}

/// Every PAIR1 row's scale; `pair1Helpers` refuses a row that differs.
const PAIR1_SCALE: u32 = 4096;

/// The one decode every weight kernel calls, two codewords to two halves. A
/// pack whose search hashed a narrower window masks the sliding window down to
/// it first; w16 masks nothing and emits the source it always did.
/// `trellis_pairh` is the weight itself, an MMA operand. `trellis_decode1`/`trellis_decode2` are the weight
/// over `foldScale`, and a kernel that reads them passes every f32 sum it stores through
/// `trellis_out`: a power of two, so its sums and stored bytes are the unfolded ones.
pub fn codebookHelpers(comptime cb: exl3.Codebook, comptime win: exl3.Window) [:0]const u8 {
    return decodeHelpers(cb, win, foldScale(cb));
}

pub const WINDOW_MACROS = sources.kernel_helpers.WINDOW_MACROS;
pub const p14grpHelpers = sources.kernel_helpers.p14grpHelpers;
pub const P1_4GRP_TEMPLATE_HELPERS = sources.kernel_helpers.P1_4GRP_TEMPLATE_HELPERS;
pub const HELPERS_TAIL = sources.kernel_helpers.HELPERS_TAIL;

fn decodePrefix(comptime cb: exl3.Codebook, comptime win: exl3.Window, comptime fold: u32) [:0]const u8 {
    if (cb == .pair1) return comptime pair1Helpers(win, fold);
    if (cb.tabledHashMask()) return comptime tabledHelpers(win, fold);
    // The half sum rounds once, as `decodeHashMask` does on the host; its power-of-two rescale is exact.
    const body: [:0]const u8 = comptime if (cb.hashMask()) |hm| std.fmt.comptimePrint(
        \\  const uint2 r = (cw * uint2(0x{X}u)) & uint2(0x{X}u);
        \\  const half4 h = as_type<half4>(r);
        \\  return half2(h.x + h.y, h.z + h.w);
    , .{ hm.mult, hm.mask }) else switch (cb) {
        .mul1 =>
        \\  const uint2 mixed = cw * uint2(0x83DCD12Du);
        \\  const uint2 pair_sums = (mixed & uint2(0x00FF00FFu)) + ((mixed >> uint2(8u)) & uint2(0x00FF00FFu));
        \\  const uint2 byte_sum = uint2(0x6400u) + (pair_sums & uint2(0xFFFFu)) + (pair_sums >> uint2(16u));
        \\  const half2 h = as_type<half2>(ushort2(byte_sum));
        \\  return fma(h, as_type<half2>(ushort2(0x1EEEu)), as_type<half2>(ushort2(0xC931u)));
        ,
        .mcg =>
        \\  const uint2 r = ((cw * uint2(0xCBAC1FEDu)) & uint2(0x8FFF8FFFu)) ^ uint2(0x3B603B60u);
        \\  const half4 h = as_type<half4>(r);
        \\  return half2(h.x + h.y, h.z + h.w);
        ,
        else => unreachable,
    };
    return comptime helpersWithBody("", body, win, if (cb.hashMask()) |hm| hm.scale else null, fold);
}

fn decodeHelpers(comptime cb: exl3.Codebook, comptime win: exl3.Window, comptime fold: u32) [:0]const u8 {
    return comptime decodePrefix(cb, win, fold) ++ HELPERS_TAIL;
}

/// `hash_scale` is a hash-mask codebook's scale, left out of `body`'s half sums (`fold` == it, or 1 to carry it).
fn helpersWithBody(comptime prefix: [:0]const u8, comptime body: [:0]const u8, comptime win: exl3.Window, comptime hash_scale: ?u32, comptime fold: u32) [:0]const u8 {
    const win_def: [:0]const u8 = comptime winMaskDefine(win);
    const mask: [:0]const u8 = comptime windowMask(win);
    const pair = comptime if (hash_scale) |scale|
        win_def ++ prefix ++ "static inline half2 trellis_unscaled(uint2 cw) {\n" ++ mask ++ body ++ "\n}\n" ++
            std.fmt.comptimePrint("static inline half2 trellis_pairh(uint2 cw) {{ return trellis_unscaled(cw) * half2({d}.0h); }}\n", .{scale})
    else
        win_def ++ prefix ++ "static inline half2 trellis_pairh(uint2 cw) {\n" ++ mask ++ body ++ "\n}\n";
    const decode = comptime if (fold == 1)
        \\#define TRELLIS_FOLD4096 0u
        \\static inline half2 trellis_mma_pairh(uint2 cw) { return trellis_pairh(cw); }
        \\static inline float2 trellis_decode2(uint2 cw) { return float2(trellis_pairh(cw)); }
        \\static inline float trellis_out(float v) { return v; }
        \\
    else if (hash_scale != null and fold == hash_scale.?)
        (if (fold == 4096) "#define TRELLIS_FOLD4096 1u\n" else "#define TRELLIS_FOLD4096 0u\n") ++
            \\static inline half2 trellis_mma_pairh(uint2 cw) { return trellis_unscaled(cw); }
            \\static inline float2 trellis_decode2(uint2 cw) { return float2(trellis_unscaled(cw)); }
            \\
        ++ std.fmt.comptimePrint("static inline float trellis_out(float v) {{ return v * {d}.0f; }}\n", .{fold})
    else
        @compileError("a fold is the hash-mask scale or none");
    return comptime pair ++ decode ++
        \\static inline float trellis_decode1(uint cw) { return trellis_decode2(uint2(cw, 0u)).x; }
        \\// A generic reader's weight `slot` of a tile's unpacked codewords.
        \\static inline float trellis_slot(thread const ushort *cw, uint slot) { return trellis_decode1(uint(cw[slot])); }
        \\
    ;
}

/// What the row-driven codebooks (SPEC1, PAIR1) build over their `trellis_unscaled_n<N>`: the weight, the decode that
/// leaves `scale` out or keeps it, `slot` (a generic reader's weight), and the macros that hand every kernel's rate
/// `N` to them, so each row constant is a compile-time immediate of its own kernel instance.
fn rowedHelpers(comptime fold: u32, comptime scale: u32, comptime slot: [:0]const u8) [:0]const u8 {
    const out: [:0]const u8 = comptime if (fold == 1)
        "#define TRELLIS_FOLD4096 0u\n" ++
            "template<uint N> static inline half2 trellis_mma_pairh_n(uint2 cw) { return trellis_pairh_n<N>(cw); }\n" ++
            "template<uint N> static inline float2 trellis_decode2_n(uint2 cw) { return float2(trellis_pairh_n<N>(cw)); }\n" ++
            "static inline float trellis_out(float v) { return v; }\n"
    else if (fold == scale)
        (if (fold == 4096) "#define TRELLIS_FOLD4096 1u\n" else "#define TRELLIS_FOLD4096 0u\n") ++
            "template<uint N> static inline half2 trellis_mma_pairh_n(uint2 cw) { return trellis_unscaled_n<N>(cw); }\n" ++
            "template<uint N> static inline float2 trellis_decode2_n(uint2 cw) { return float2(trellis_unscaled_n<N>(cw)); }\n" ++
            std.fmt.comptimePrint("static inline float trellis_out(float v) {{ return v * {d}.0f; }}\n", .{fold})
    else
        @compileError("a fold is the codebook's scale or none");
    return comptime std.fmt.comptimePrint("template<uint N> static inline half2 trellis_pairh_n(uint2 cw) {{ return trellis_unscaled_n<N>(cw) * half2({d}.0h); }}\n", .{scale}) ++
        out ++ slot ++
        "#define trellis_pairh(cw) trellis_pairh_n<N>((cw))\n" ++
        "#define trellis_mma_pairh(cw) trellis_mma_pairh_n<N>((cw))\n" ++
        "#define trellis_decode2(cw) trellis_decode2_n<N>((cw))\n" ++
        "#define trellis_slot(cw, slot) trellis_slot_n<N>((cw), (slot))\n";
}

fn winMaskDefine(comptime win: exl3.Window) [:0]const u8 {
    return if (win == .w16_18)
        "#define TRELLIS_WIN_MASK 0x40000u\n"
    else
        std.fmt.comptimePrint("#define TRELLIS_WIN_MASK 0x{X}u\n", .{win.mask()});
}

fn windowMask(comptime win: exl3.Window) [:0]const u8 {
    return std.fmt.comptimePrint("  cw &= uint2(0x{X}u);\n", .{win.mask()});
}

const w18_v3: exl3.Decode = .{ .codebook = .pair1, .window = .w18, .table = codebook_tables.indexOf("pair1-w18-v3") };

const w18_v3_rows = "#define TRELLIS_PAIR_TABLE 1\n" ++ pair1Rows(w18_v3);

fn pair1Rows(comptime dec: exl3.Decode) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        var rows: [:0]const u8 = "";
        var n: u32 = exl3.Rate.min_n;
        while (n <= exl3.Rate.max_n) : (n += 2) {
            const p = dec.pairForRate(.{ .n = n }) orelse continue;
            if (p.scale != PAIR1_SCALE) @compileError("a PAIR1 row scales by 4096");
            rows = rows ++ std.fmt.comptimePrint("    case {d}u: return {{0x{X}u, {d}u, 0x{X}u, 0x{X}u}};\n", .{ n, p.mult, p.rot, p.mask0, p.mask1 });
        }
        return "struct trellis_pair_row { uint mult; uint rot; uint mask0; uint mask1; };\n" ++
            "static inline constexpr trellis_pair_row trellis_pair_row_at(uint n) {\n  switch (n) {\n" ++ rows ++
            "  }\n  return {0u, 0u, 0u, 0u};\n}\n";
    }
}

/// PAIR1's pair decode: weights 2j and 2j+1 both come from the window of weight 2j+1 (`cw.y`; `cw.x` is
/// never read). A bank's rate is the kernel's `N`, which the macros of `rowedHelpers` look the constants up by in
/// `trellis_pair_row_at`; the row table is generated from `Decode.pairForRate`, the one definition the host decodes with.
fn pair1Helpers(comptime win: exl3.Window, comptime fold: u32) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        const mask_y: [:0]const u8 = if (win == .w16_18)
            "  const uint c = cw.y & (N >= 48u ? 0x3ffffu : 0xffffu);\n"
        else
            std.fmt.comptimePrint("  const uint c = cw.y & 0x{X}u;\n", .{win.mask()});
        return winMaskDefine(win) ++ "#define TRELLIS_LANE_FIRST 1u\n#ifndef TRELLIS_PAIR_TABLE\n" ++
            pair1Rows(.{ .codebook = .pair1 }) ++ "#endif\n" ++
            "template<uint N> static inline half2 trellis_unscaled_n(uint2 cw) {\n" ++
            "  constexpr trellis_pair_row r = trellis_pair_row_at(N);\n" ++
            "  static_assert(r.mult != 0u, \"PAIR1 has no pair row at this rate\");\n" ++ mask_y ++
            "  const uint p = c * r.mult;\n" ++
            "  const half4 h = as_type<half4>(uint2(p & r.mask0, uint(as_type<ulong>(uint2(p, p)) >> (32u - r.rot)) & r.mask1));\n" ++
            "  return h.xz + h.yw;\n}\n" ++
            rowedHelpers(fold, PAIR1_SCALE, "template<uint N> static inline float trellis_slot_n(thread const ushort *cw, uint slot) {\n" ++
                "  const float2 w = trellis_decode2_n<N>(uint2(0u, uint(cw[slot | 1u])));\n" ++
                "  return (slot & 1u) != 0u ? w.y : w.x;\n}\n");
    }
}

/// SPEC1's hash-mask decode with the (multiplier, mask) of the bank's rate: `trellis_hash_row_at(N)` is the table's row
/// lookup, which `withTableRows` puts ahead of this text because the rows are the pack's data, not the kernel's.
fn tabledHelpers(comptime win: exl3.Window, comptime fold: u32) [:0]const u8 {
    return comptime winMaskDefine(win) ++ "#undef TRELLIS_LANE_FIRST\ntemplate<uint N> static inline half2 trellis_unscaled_n(uint2 cw) {\n" ++
        "  constexpr trellis_hash_row r = trellis_hash_row_at(N);\n" ++
        "  static_assert(r.mult != 0u, \"the codebook table has no row at this rate\");\n" ++ windowMask(win) ++
        "  const half4 h = as_type<half4>((cw * uint2(r.mult)) & uint2(r.mask));\n" ++
        "  return half2(h.x + h.y, h.z + h.w);\n}\n" ++
        rowedHelpers(fold, exl3.hash_mask_scale, "template<uint N> static inline float trellis_slot_n(thread const ushort *cw, uint slot) { return trellis_decode2_n<N>(uint2(uint(cw[slot]), 0u)).x; }\n");
}

/// Named tables supply their own row lookup before the codebook helpers.
fn tableRowsText(alloc: std.mem.Allocator, which: u8) ![:0]u8 {
    if (which == w18_v3.table.?) return alloc.dupeSentinel(u8, w18_v3_rows, 0);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    const table = &codebook_tables.tables[which];
    try out.print(alloc, "struct trellis_hash_row {{ uint mult; uint mask; }};\nstatic inline constexpr trellis_hash_row trellis_hash_row_at(uint n) {{\n  switch (n) {{\n", .{});
    for (table.rows, 0..) |r, i| try out.print(alloc, "    case {d}u: return {{0x{X}u, 0x{X}u}};\n", .{ table.rateOf(i).n, r[0], r[1] });
    try out.print(alloc, "  }}\n  return {{0u, 0u}};\n}}\n", .{});
    return out.toOwnedSliceSentinel(alloc, 0);
}

fn decodePrefixTable(comptime unfolded: bool) [N_CB][N_WIN][:0]const u8 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        var table: [N_CB][N_WIN][:0]const u8 = undefined;
        for (std.enums.values(exl3.Codebook)) |cb| {
            for (std.enums.values(exl3.Window)) |win| {
                table[cbIndex(cb)][win.index()] = decodePrefix(cb, if (win == .w16_18 and cb != .pair1) .w16 else win, if (unfolded) 1 else foldScale(cb));
            }
        }
        return table;
    }
}

fn decodePrefixFor(cb: exl3.Codebook, win: exl3.Window, unfolded: bool) [:0]const u8 {
    if (@import("build_options").test_seams and unfolded) {
        const table = comptime decodePrefixTable(true);
        return table[cbIndex(cb)][win.index()];
    }
    const table = comptime decodePrefixTable(false);
    return table[cbIndex(cb)][win.index()];
}

/// `header` as a kernel of `dec` needs it: a named table supplies rows ahead of the helpers, on
/// `alloc` (a build's arena: MLX copies a kernel's header).
pub fn withTableRows(alloc: std.mem.Allocator, dec: exl3.Decode, header: [:0]const u8) ![:0]const u8 {
    if (!dec.usesTableKey()) return header;
    const rows = try tableRowsText(alloc, dec.table.?);
    defer alloc.free(rows);
    return std.mem.concatWithSentinel(alloc, u8, &.{ rows, header }, 0);
}

/// MLX keys a kernel library by name, so include the digest for each table-keyed decode.
pub fn tableKernelName(alloc: std.mem.Allocator, dec: exl3.Decode, name: [:0]const u8) ![:0]const u8 {
    if (!dec.usesTableKey()) return name;
    return std.fmt.allocPrintSentinel(alloc, "{s}_t{s}", .{ name, codebook_tables.tables[tableOf(dec)].digest }, 0);
}

/// Runtime kernel name for `dec`: `base ++ cbSuffix ++ ["_unfolded"] ++ winSuffix ++ ["_t<digest>"]`.
pub fn codebookKernelName(alloc: std.mem.Allocator, dec: exl3.Decode, base: [:0]const u8, unfolded: bool) ![:0]const u8 {
    const raw = try std.fmt.allocPrintSentinel(alloc, "{s}{s}{s}{s}", .{
        base,
        cbSuffix(dec.codebook),
        if (unfolded) "_unfolded" else "",
        winSuffix(dec.window),
    }, 0);
    if (!dec.usesTableKey()) return raw;
    defer alloc.free(raw);
    return tableKernelName(alloc, dec, raw);
}

/// Runtime kernel header for `dec`: optional table rows, `prefix`, codebook decode helpers, `frags`.
pub fn codebookHeader(alloc: std.mem.Allocator, dec: exl3.Decode, unfolded: bool, prefix: [:0]const u8, frags: [:0]const u8) ![:0]const u8 {
    const rows: ?[:0]u8 = if (dec.usesTableKey()) try tableRowsText(alloc, dec.table.?) else null;
    defer if (rows) |r| alloc.free(r);
    return std.mem.concatWithSentinel(alloc, u8, &.{
        rows orelse "",
        prefix,
        decodePrefixFor(dec.codebook, dec.window, unfolded),
        HELPERS_TAIL,
        frags,
    }, 0);
}

/// `getNamedKernel` for a kernel of `dec`: a tabled kernel carries its table's rows and
/// spells the table in its name, since MLX keys a library by name.
fn tableKernel(slot: *?mlx.mlx_fast_metal_kernel, dec: exl3.Decode, base: [:0]const u8, unfolded: bool, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8, frags: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const name = try codebookKernelName(alloc, dec, base, unfolded);
    const header = try codebookHeader(alloc, dec, unfolded, "", frags);
    return kernels.getNamedKernel(slot, name.ptr, ins, outs, source, header);
}

pub fn naxHeader(comptime cb: exl3.Codebook, comptime win: exl3.Window) [:0]const u8 {
    return comptime src_f16.GEMM_NAX_INCLUDES ++ codebookHelpers(cb, win) ++ src_f16.GEMM_NAX_FRAGS;
}

pub fn naxHeaderUnfolded(comptime cb: exl3.Codebook, comptime win: exl3.Window) [:0]const u8 {
    return comptime src_f16.GEMM_NAX_INCLUDES ++ decodeHelpers(cb, win, 1) ++ src_f16.GEMM_NAX_FRAGS;
}

/// Fast zero-allocation lookup for an already-built kernel in `slots`.
pub fn cachedCodebookKernel(slots: *const KernelSlots, dec: exl3.Decode) ?mlx.mlx_fast_metal_kernel {
    const unfolded = @import("build_options").test_seams and foldScale(dec.codebook) != 1 and kernels.unfolded_for_test;
    return slots[slotRow(dec, unfolded)][dec.window.index()];
}

/// A weight kernel for explicit decode parameters `dec`: its own slot, name and header.
pub fn codebookKernel(slots: *KernelSlots, dec: exl3.Decode, base: [:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    return codebookKernelWith(slots, dec, base, ins, outs, source, "");
}

/// `codebookKernel` with helpers of its own appended to the codebook header.
pub fn codebookKernelWith(slots: *KernelSlots, dec: exl3.Decode, base: [:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8, frags: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    const unfolded = @import("build_options").test_seams and foldScale(dec.codebook) != 1 and kernels.unfolded_for_test;
    const slot = &slots[slotRow(dec, unfolded)][dec.window.index()];
    if (slot.*) |k| return k;
    return tableKernel(slot, dec, base, unfolded, ins, outs, source, frags);
}

fn hashValue(h: *std.hash.Wyhash, val: anytype) void {
    const T = @TypeOf(val);
    switch (@typeInfo(T)) {
        .int, .@"enum", .bool => h.update(std.mem.asBytes(&val)),
        .float => |f| {
            const U = std.meta.Int(.unsigned, f.bits);
            const bits: U = @bitCast(val);
            h.update(std.mem.asBytes(&bits));
        },
        .array => |a| {
            const elem_info = @typeInfo(a.child);
            if (elem_info == .int or elem_info == .@"enum" or elem_info == .bool) {
                h.update(std.mem.sliceAsBytes(&val));
            } else {
                for (val) |e| hashValue(h, e);
            }
        },
        .@"struct" => |s| {
            inline for (s.field_names) |name| hashValue(h, @field(val, name));
        },
        .optional => {
            if (val) |inner| {
                h.update(&.{1});
                hashValue(h, inner);
            } else {
                h.update(&.{0});
            }
        },
        .@"union" => |u| {
            if (u.tag_type) |_| {
                const tag = std.meta.activeTag(val);
                h.update(std.mem.asBytes(&tag));
                switch (val) {
                    inline else => |payload| hashValue(h, payload),
                }
            } else {
                h.update(std.mem.asBytes(&val));
            }
        },
        .pointer => |p| {
            if (p.size == .slice) {
                const len: usize = val.len;
                h.update(std.mem.asBytes(&len));
                for (val) |e| hashValue(h, e);
            } else {
                const addr: usize = @intFromPtr(val);
                h.update(std.mem.asBytes(&addr));
            }
        },
        .void => {},
        else => @compileError("CfgCache unsupported key field type: " ++ @typeName(T)),
    }
}

fn hashKey(key: anytype) u64 {
    var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    hashValue(&h, key);
    return h.final();
}

pub fn CfgCache(comptime Key: type, comptime CAP: usize) type {
    const use_hash = CAP > 16;
    const TABLE_CAP: usize = if (use_hash) std.math.ceilPowerOfTwoAssert(usize, CAP * 2) else 1;
    const MASK: usize = TABLE_CAP - 1;
    const EMPTY: u16 = std.math.maxInt(u16);
    comptime std.debug.assert(CAP < EMPTY);

    return struct {
        const Self = @This();
        keys: [CAP]Key = @splat(std.mem.zeroes(Key)),
        cfgs: [CAP]?mlx.mlx_fast_metal_kernel_config = @splat(null),
        used: [CAP]u64 = @splat(0),
        hashes: [if (use_hash) CAP else 0]u64 = @splat(0),
        table: [if (use_hash) TABLE_CAP else 0]u16 = @splat(EMPTY),
        len: usize = 0,
        tick: u64 = 0,

        fn findSlot(self: *const Self, key: Key, h: u64) ?usize {
            if (comptime use_hash) {
                var pos = @as(usize, @truncate(h)) & MASK;
                while (self.table[pos] != EMPTY) : (pos = (pos + 1) & MASK) {
                    const idx: usize = self.table[pos];
                    if (self.hashes[idx] == h and std.meta.eql(self.keys[idx], key)) return idx;
                }
                return null;
            } else {
                for (0..self.len) |i| {
                    if (std.meta.eql(self.keys[i], key)) return i;
                }
                return null;
            }
        }

        fn tableInsert(self: *Self, slot_idx: u16, h: u64) void {
            if (comptime !use_hash) return;
            var pos = @as(usize, @truncate(h)) & MASK;
            while (self.table[pos] != EMPTY) : (pos = (pos + 1) & MASK) {}
            self.table[pos] = slot_idx;
        }

        fn tableRemove(self: *Self, slot_idx: u16, h: u64) void {
            if (comptime !use_hash) return;
            var pos = @as(usize, @truncate(h)) & MASK;
            while (self.table[pos] != EMPTY) : (pos = (pos + 1) & MASK) {
                if (self.table[pos] == slot_idx) {
                    var hole = pos;
                    var cur = (pos + 1) & MASK;
                    while (self.table[cur] != EMPTY) : (cur = (cur + 1) & MASK) {
                        const home = @as(usize, @truncate(self.hashes[self.table[cur]])) & MASK;
                        const dist_hole = (hole -% home) & MASK;
                        const dist_cur = (cur -% home) & MASK;
                        if (dist_hole < dist_cur) {
                            self.table[hole] = self.table[cur];
                            hole = cur;
                        }
                    }
                    self.table[hole] = EMPTY;
                    return;
                }
            }
        }

        pub fn get(self: *Self, key: Key) ?mlx.mlx_fast_metal_kernel_config {
            if (self.len == 0) return null;
            const h = if (comptime use_hash) hashKey(key) else 0;
            const idx = self.findSlot(key, h) orelse return null;
            self.tick +%= 1;
            self.used[idx] = self.tick;
            return self.cfgs[idx].?;
        }

        pub fn put(self: *Self, key: Key, cfg: mlx.mlx_fast_metal_kernel_config) void {
            const h = if (comptime use_hash) hashKey(key) else 0;
            if (self.findSlot(key, h)) |existing| {
                if (self.cfgs[existing]) |old| _ = mlx.mlx_fast_metal_kernel_config_free(old);
                self.cfgs[existing] = cfg;
                self.keys[existing] = key;
                self.tick +%= 1;
                self.used[existing] = self.tick;
                return;
            }
            const victim: usize = if (self.len < CAP) blk: {
                const pos = self.len;
                self.len += 1;
                break :blk pos;
            } else blk: {
                var v: usize = 0;
                var oldest: u64 = self.used[0];
                for (1..CAP) |i| {
                    if (self.used[i] < oldest) {
                        oldest = self.used[i];
                        v = i;
                    }
                }
                if (comptime use_hash) self.tableRemove(@intCast(v), self.hashes[v]);
                if (self.cfgs[v]) |old| {
                    _ = mlx.mlx_fast_metal_kernel_config_free(old);
                    self.cfgs[v] = null;
                }
                break :blk v;
            };
            self.cfgs[victim] = cfg;
            self.keys[victim] = key;
            if (comptime use_hash) {
                self.hashes[victim] = h;
                self.tableInsert(@intCast(victim), h);
            }
            self.tick +%= 1;
            self.used[victim] = self.tick;
        }

        pub fn deinit(self: *Self) void {
            for (self.cfgs[0..self.len]) |c| if (c) |v| {
                _ = mlx.mlx_fast_metal_kernel_config_free(v);
            };
            self.cfgs = @splat(null);
            self.len = 0;
            self.tick = 0;
            if (comptime use_hash) self.table = @splat(EMPTY);
        }
    };
}

/// Minimal test-only direct Metal shader compiler & dispatcher for ad-hoc MSL reader/helper unit tests
/// that are intentionally not part of shipping `sushi.metallib`. Uses the system Metal device directly
/// without touching Cooler's precompiled pipeline cache or MLX.
pub const TestMetalKernel = struct {
    const id = ?*anyopaque;
    const SEL = ?*anyopaque;
    const MTLSize = extern struct { x: usize, y: usize, z: usize };

    extern fn sel_registerName(name: [*:0]const u8) SEL;
    extern fn objc_getClass(name: [*:0]const u8) id;
    extern fn objc_msgSend() void;
    extern fn objc_autoreleasePoolPush() ?*anyopaque;
    extern fn objc_autoreleasePoolPop(pool: ?*anyopaque) void;
    extern fn MTLCreateSystemDefaultDevice() id;

    fn send(comptime R: type, target: id, comptime name: [:0]const u8, args: anytype) R {
        const T = @typeInfo(@TypeOf(args)).@"struct".field_types;
        const F = switch (T.len) {
            0 => *const fn (id, SEL) callconv(.c) R,
            1 => *const fn (id, SEL, T[0]) callconv(.c) R,
            2 => *const fn (id, SEL, T[0], T[1]) callconv(.c) R,
            3 => *const fn (id, SEL, T[0], T[1], T[2]) callconv(.c) R,
            else => @compileError("TestMetalKernel.send: unsupported arity"),
        };
        const f: F = @ptrCast(&objc_msgSend);
        return @call(.auto, f, .{ target, sel_registerName(name) } ++ args);
    }

    var cached_dev: id = null;
    var cached_queue: id = null;

    fn deviceAndQueue() !struct { dev: id, queue: id } {
        if (cached_dev == null) {
            cached_dev = MTLCreateSystemDefaultDevice() orelse return error.MetalUnavailable;
            cached_queue = send(id, cached_dev, "newCommandQueue", .{}) orelse return error.MetalUnavailable;
        }
        return .{ .dev = cached_dev, .queue = cached_queue };
    }

    fn printNsError(tag: []const u8, ns_err: id) void {
        const e = ns_err orelse return;
        const desc = send(id, e, "localizedDescription", .{}) orelse return;
        const utf8 = send(?[*:0]const u8, desc, "UTF8String", .{}) orelse return;
        std.debug.print("[test-metal] {s}: {s}\n", .{ tag, std.mem.span(utf8) });
    }

    lib: id,
    pso: id,

    pub fn compile(source: [:0]const u8, fn_name: [:0]const u8, metal4: bool) !TestMetalKernel {
        comptime std.debug.assert(@import("build_options").test_seams);
        const dq = try deviceAndQueue();
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);

        const ns_src = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{source.ptr}) orelse return error.MetalCompile;
        const opts = send(id, send(id, objc_getClass("MTLCompileOptions"), "alloc", .{}), "init", .{}) orelse return error.MetalCompile;
        defer send(void, opts, "release", .{});
        // Match `sushi.metallib` (`-fmetal-math-mode=safe`, `MTLMathModeSafe = 0`) for bit-exact GPU math.
        send(void, opts, "setMathMode:", .{@as(usize, 0)});
        if (metal4) send(void, opts, "setLanguageVersion:", .{@as(usize, 4 << 16)});

        var ns_err: id = null;
        const lib = send(id, dq.dev, "newLibraryWithSource:options:error:", .{ ns_src, opts, &ns_err }) orelse {
            printNsError(fn_name, ns_err);
            return error.MetalCompile;
        };
        errdefer send(void, lib, "release", .{});

        const ns_fn = send(id, objc_getClass("NSString"), "stringWithUTF8String:", .{fn_name.ptr}) orelse return error.MetalCompile;
        const fn_obj = send(id, lib, "newFunctionWithName:", .{ns_fn}) orelse return error.MetalCompile;
        defer send(void, fn_obj, "release", .{});

        ns_err = null;
        const pso = send(id, dq.dev, "newComputePipelineStateWithFunction:error:", .{ fn_obj, &ns_err }) orelse {
            printNsError(fn_name, ns_err);
            return error.MetalCompile;
        };
        return .{ .lib = lib, .pso = pso };
    }

    pub fn deinit(self: TestMetalKernel) void {
        send(void, self.pso, "release", .{});
        send(void, self.lib, "release", .{});
    }

    pub fn run(self: TestMetalKernel, inputs: []const []const u8, outputs: []const []u8, grid: [3]usize, group: [3]usize) !void {
        comptime std.debug.assert(@import("build_options").test_seams);
        const dq = try deviceAndQueue();
        const pool = objc_autoreleasePoolPush();
        defer objc_autoreleasePoolPop(pool);

        var bufs: [32]id = @splat(null);
        var n_bufs: usize = 0;
        defer for (bufs[0..n_bufs]) |b| send(void, b, "release", .{});
        if (inputs.len + outputs.len > bufs.len) return error.MetalBuffer;

        for (inputs) |in_slice| {
            const alloc_len: usize = @max(in_slice.len, 16);
            const b = send(id, dq.dev, "newBufferWithLength:options:", .{ alloc_len, @as(usize, 0) }) orelse return error.MetalBuffer;
            bufs[n_bufs] = b;
            n_bufs += 1;
            const dst = send([*]u8, b, "contents", .{});
            if (in_slice.len > 0) @memcpy(dst[0..in_slice.len], in_slice);
        }
        const out_start = n_bufs;
        for (outputs) |out_slice| {
            const alloc_len: usize = @max(out_slice.len, 16);
            const b = send(id, dq.dev, "newBufferWithLength:options:", .{ alloc_len, @as(usize, 0) }) orelse return error.MetalBuffer;
            bufs[n_bufs] = b;
            n_bufs += 1;
            const dst = send([*]u8, b, "contents", .{});
            @memset(dst[0..alloc_len], 0);
        }

        const cb = send(id, dq.queue, "commandBuffer", .{}) orelse return error.MetalCommand;
        const enc = send(id, cb, "computeCommandEncoder", .{}) orelse return error.MetalCommand;
        send(void, enc, "setComputePipelineState:", .{self.pso});
        for (bufs[0..n_bufs], 0..) |b, idx| {
            send(void, enc, "setBuffer:offset:atIndex:", .{ b, @as(usize, 0), idx });
        }
        const g_sz: MTLSize = .{ .x = grid[0], .y = grid[1], .z = grid[2] };
        const tg_sz: MTLSize = .{ .x = @min(group[0], grid[0]), .y = @min(group[1], grid[1]), .z = @min(group[2], grid[2]) };
        send(void, enc, "dispatchThreads:threadsPerThreadgroup:", .{ g_sz, tg_sz });
        send(void, enc, "endEncoding", .{});
        send(void, cb, "commit", .{});
        send(void, cb, "waitUntilCompleted", .{});

        const status = send(usize, cb, "status", .{});
        if (status != 4) {
            printNsError("commandBuffer", send(id, cb, "error", .{}));
            return error.MetalCommand;
        }
        for (outputs, 0..) |out_slice, oi| {
            const src = send([*]const u8, bufs[out_start + oi], "contents", .{});
            if (out_slice.len > 0) @memcpy(out_slice, src[0..out_slice.len]);
        }
    }
};

const TestReaderArm = enum { lane, nax, simdmat };
const TestReaderSpec = struct { n: u32, reader: TestReaderArm };

/// Verifies multiple `(n, reader)` weight-reader cases sharing `(cb, win, raw, table)` in ONE Metal kernel compile and ONE GPU eval.
fn weightReaderBatchAt(
    comptime tag: [:0]const u8,
    comptime specs: []const TestReaderSpec,
    comptime cb: exl3.Codebook,
    comptime win: exl3.Window,
    comptime raw: bool,
    table: ?u8,
) !void {
    const t = std.testing;
    const dec: exl3.Decode = .{ .codebook = cb, .window = win, .table = table };
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;

    const has_nax_or_lane = comptime blk: {
        for (specs) |sp| if (sp.reader != .simdmat) break :blk true;
        break :blk false;
    };
    const has_simdmat = comptime blk: {
        for (specs) |sp| if (sp.reader == .simdmat) break :blk true;
        break :blk false;
    };
    const source = comptime blk: {
        @setEvalBranchQuota(2_000_000);
        var buf: [:0]const u8 =
            \\const uint lane = thread_position_in_grid.x % 32u;
            \\const uint tile = thread_position_in_grid.x / 32u;
            \\const uint cid = thread_position_in_grid.y;
            \\device uint *dst = result + cid * (128u * 256u) + tile * 256u + lane * 8u;
            \\switch (cid) {
            \\
        ;
        for (specs, 0..) |sp, ci| {
            buf = buf ++ std.fmt.comptimePrint("  case {d}u: {{\n    constexpr uint N = {d}u;\n", .{ ci, sp.n });
            buf = buf ++ switch (sp.reader) {
                .simdmat =>
                \\    half2 p[4];
                \\    smat_group<N, true>((const device uint *)trellis + tile * (N / 2u), lane, p);
                \\    for (uint j = 0u; j < 4u; j++) {
                \\      dst[2u * j] = as_type<ushort>(p[j].x);
                \\      dst[2u * j + 1u] = as_type<ushort>(p[j].y);
                \\    }
                \\
                ,
                .lane =>
                \\    const device uint *words = (const device uint *)trellis + tile * (N / 2u);
                \\    const auto bits = trellis_lane<N>(words, lane);
                \\    for (uint j = 0u; j < 8u; j += 2u) {
                \\      const uint2 cw = uint2(trellis_lane_word(bits, trellis_lane_sh(N, j)), trellis_lane_word(bits, trellis_lane_sh(N, j + 1u)));
                \\      const half2 h = trellis_pairh(cw);
                \\      dst[j] = as_type<ushort>(h.x);
                \\      dst[j + 1u] = as_type<ushort>(h.y);
                \\    }
                \\
                ,
                .nax =>
                \\    const nfrag f = nax_wfrag_k<N, true>((const device uint *)trellis + tile * (N / 2u), lane);
                \\    for (uint j = 0u; j < 8u; j++) dst[j] = as_type<ushort>(f[j]);
                \\
                ,
            } ++ "    break;\n  }\n";
        }
        break :blk buf ++ "}\n";
    };
    const identity =
        \\static inline half2 trellis_raw_pair(uint2 cw) { return as_type<half2>(ushort2(cw & uint2(TRELLIS_WIN_MASK))); }
        \\#undef trellis_pairh
        \\#undef trellis_mma_pairh
        \\#define trellis_pairh trellis_raw_pair
        \\#define trellis_mma_pairh trellis_raw_pair
        \\
    ;
    const header = comptime (if (has_nax_or_lane) src_f16.GEMM_NAX_INCLUDES else "") ++
        codebookHelpers(cb, win) ++
        (if (raw) identity else "") ++
        (if (has_simdmat) src_f16.GEMM_SIMDMAT_FRAGS else "") ++
        (if (has_nax_or_lane) src_f16.GEMM_NAX_FRAGS else "");

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const hdr = try withTableRows(alloc, dec, header);
    const full_src = try std.fmt.allocPrintSentinel(
        alloc,
        "#include <metal_stdlib>\nusing namespace metal;\n{s}\nkernel void trellis_test_batch(\n  const device ushort *trellis [[buffer(0)]],\n  device uint *result [[buffer(1)]],\n  uint3 thread_position_in_grid [[thread_position_in_grid]]) {{\n{s}\n}}\n",
        .{ hdr, source },
        0,
    );
    _ = tag;
    const mk = try TestMetalKernel.compile(full_src, "trellis_test_batch", has_nax_or_lane);
    defer mk.deinit();

    const max_n = comptime blk: {
        var m: u32 = 0;
        for (specs) |sp| m = @max(m, sp.n);
        break :blk m;
    };
    const trellis_data = try alloc.alloc(u16, 128 * max_n);
    var prng = std.Random.DefaultPrng.init(430);
    for (trellis_data) |*v| v.* = prng.random().int(u16);
    const got = try alloc.alloc(u32, specs.len * 128 * 256);
    try mk.run(
        &.{std.mem.sliceAsBytes(trellis_data)},
        &.{std.mem.sliceAsBytes(got)},
        .{ 128 * 32, specs.len, 1 },
        .{ 128, 1, 1 },
    );

    var perm: [exl3.TILE_VALUES]usize = undefined;
    exl3.tensorCorePerm(&perm);
    for (specs, 0..) |sp, ci| {
        const base_off = ci * 128 * 256;
        for (0..128) |tile| {
            var codes: [256]u16 = undefined;
            var tile_w: [256]u16 = undefined;
            const use_tile = !raw and cb == .pair1 and (win == .w18 or win == .w16_18);
            if (use_tile) {
                exl3.decodeTile(trellis_data[tile * sp.n ..][0..sp.n], .{ .n = sp.n }, dec, &tile_w);
            } else {
                exl3.unpackTile(trellis_data[tile * sp.n ..][0..sp.n], .{ .n = sp.n }, &codes);
            }
            for (0..32) |lane| {
                const tau = 64 * (lane >> 4) + ((lane & 7) << 3) + ((lane >> 3) & 1);
                for ([_]usize{ 0, 1, 8, 9, 4, 5, 12, 13 }, 0..) |offset, j| {
                    const weight = if (sp.reader == .nax) 2 * tau + offset else lane * 8 + j;
                    const want = if (use_tile)
                        tile_w[perm[weight]]
                    else if (raw)
                        codes[weight] & win.scalarMask()
                    else if (cb == .pair1)
                        exl3.decodePair(codes[weight | 1] & win.scalarMask(), exl3.pair1Pair(.{ .n = sp.n }).?)[weight & 1]
                    else if (dec.hashMask(.{ .n = sp.n })) |hm|
                        exl3.decodeHashMask(codes[weight] & win.scalarMask(), hm)
                    else
                        exl3.decodeCodeword(codes[weight] & win.scalarMask(), cb);
                    try t.expectEqual(want, got[base_off + tile * 256 + lane * 8 + j]);
                }
            }
        }
    }
}

fn weightReaderBatch(
    comptime tag: [:0]const u8,
    comptime specs: []const TestReaderSpec,
    comptime cb: exl3.Codebook,
    comptime win: exl3.Window,
    comptime raw: bool,
) !void {
    return weightReaderBatchAt(tag, specs, cb, win, raw, if (cb.tabledHashMask()) exl3.Decode.tabled(cb, .w15).table else null);
}

fn allThreeReaders(comptime ns: []const u32) [ns.len * 3]TestReaderSpec {
    var out: [ns.len * 3]TestReaderSpec = undefined;
    for (ns, 0..) |n, i| {
        out[i * 3] = .{ .n = n, .reader = .lane };
        out[i * 3 + 1] = .{ .n = n, .reader = .nax };
        out[i * 3 + 2] = .{ .n = n, .reader = .simdmat };
    }
    return out;
}

const MultiReaderSpec = struct {
    n: u32,
    reader: TestReaderArm,
    cb: exl3.Codebook,
    win: exl3.Window,
    raw: bool = false,
};

/// Verifies multiple `(n, reader, cb, win, raw)` cases in ONE Metal library compile and ONE GPU eval
/// by isolating each case's exact production `codebookHelpers` and reader fragment in its own MSL namespace.
fn weightReaderMulti(comptime tag: [:0]const u8, comptime specs: []const MultiReaderSpec) !void {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const has_nax_or_lane = comptime blk: {
        for (specs) |sp| if (sp.reader != .simdmat) break :blk true;
        break :blk false;
    };
    const identity =
        \\static inline half2 trellis_raw_pair(uint2 cw) { return as_type<half2>(ushort2(cw & uint2(TRELLIS_WIN_MASK))); }
        \\#undef trellis_pairh
        \\#undef trellis_mma_pairh
        \\#define trellis_pairh trellis_raw_pair
        \\#define trellis_mma_pairh trellis_raw_pair
        \\
    ;
    const undefs =
        \\#undef TRELLIS_FOLD4096
        \\#undef TRELLIS_LANE_FIRST
        \\#undef TRELLIS_WIN_MASK
        \\#undef TRELLIS_WIN_MASK_N
        \\#undef TRELLIS_WIDTH_N
        \\#undef trellis_pairh
        \\#undef trellis_mma_pairh
        \\#undef trellis_decode2
        \\#undef trellis_slot
        \\
    ;
    const header = comptime blk: {
        @setEvalBranchQuota(5_000_000);
        var buf: [:0]const u8 = if (has_nax_or_lane) src_f16.GEMM_NAX_INCLUDES else "";
        for (specs, 0..) |sp, ci| {
            const body = switch (sp.reader) {
                .simdmat =>
                \\    half2 p[4];
                \\    smat_group<N, true>((const device uint *)trellis + tile * (N / 2u), lane, p);
                \\    for (uint j = 0u; j < 4u; j++) {
                \\      dst[2u * j] = as_type<ushort>(p[j].x);
                \\      dst[2u * j + 1u] = as_type<ushort>(p[j].y);
                \\    }
                \\
                ,
                .lane =>
                \\    const device uint *words = (const device uint *)trellis + tile * (N / 2u);
                \\    const auto bits = trellis_lane<N>(words, lane);
                \\    for (uint j = 0u; j < 8u; j += 2u) {
                \\      const uint2 cw = uint2(trellis_lane_word(bits, trellis_lane_sh(N, j)), trellis_lane_word(bits, trellis_lane_sh(N, j + 1u)));
                \\      const half2 h = trellis_pairh(cw);
                \\      dst[j] = as_type<ushort>(h.x);
                \\      dst[j + 1u] = as_type<ushort>(h.y);
                \\    }
                \\
                ,
                .nax =>
                \\    const nfrag f = nax_wfrag_k<N, true>((const device uint *)trellis + tile * (N / 2u), lane);
                \\    for (uint j = 0u; j < 8u; j++) dst[j] = as_type<ushort>(f[j]);
                \\
                ,
            };
            const frags = switch (sp.reader) {
                .simdmat => src_f16.GEMM_SIMDMAT_FRAGS,
                .nax => src_f16.GEMM_NAX_FRAGS,
                .lane => "",
            };
            buf = buf ++ std.fmt.comptimePrint("namespace trellis_case_{d} {{\n", .{ci}) ++
                codebookHelpers(sp.cb, sp.win) ++
                (if (sp.raw) identity else "") ++
                frags ++
                std.fmt.comptimePrint(
                    \\  static inline void run(const device ushort *trellis, device uint *dst, uint tile, uint lane) {{
                    \\    constexpr uint N = {d}u;
                    \\
                , .{sp.n}) ++
                body ++ "  }\n}\n" ++ undefs;
        }
        break :blk buf;
    };
    const source = comptime blk: {
        @setEvalBranchQuota(2_000_000);
        var buf: [:0]const u8 =
            \\const uint lane = thread_position_in_grid.x % 32u;
            \\const uint tile = thread_position_in_grid.x / 32u;
            \\const uint cid = thread_position_in_grid.y;
            \\device uint *dst = result + cid * (128u * 256u) + tile * 256u + lane * 8u;
            \\switch (cid) {
            \\
        ;
        for (0..specs.len) |ci| {
            buf = buf ++ std.fmt.comptimePrint("  case {d}u: trellis_case_{d}::run(trellis, dst, tile, lane); break;\n", .{ ci, ci });
        }
        break :blk buf ++ "}\n";
    };

    _ = tag;
    const full_src = comptime "#include <metal_stdlib>\nusing namespace metal;\n" ++
        header ++
        "\nkernel void trellis_test_multi(\n  const device ushort *trellis [[buffer(0)]],\n  device uint *result [[buffer(1)]],\n  uint3 thread_position_in_grid [[thread_position_in_grid]]) {\n" ++
        source ++ "\n}\n";
    const mk = try TestMetalKernel.compile(full_src, "trellis_test_multi", has_nax_or_lane);
    defer mk.deinit();

    const max_n = comptime blk: {
        var m: u32 = 0;
        for (specs) |sp| m = @max(m, sp.n);
        break :blk m;
    };
    const trellis_data = try t.allocator.alloc(u16, 128 * max_n);
    defer t.allocator.free(trellis_data);
    var prng = std.Random.DefaultPrng.init(430);
    for (trellis_data) |*v| v.* = prng.random().int(u16);
    const got = try t.allocator.alloc(u32, specs.len * 128 * 256);
    defer t.allocator.free(got);
    try mk.run(
        &.{std.mem.sliceAsBytes(trellis_data)},
        &.{std.mem.sliceAsBytes(got)},
        .{ 128 * 32, specs.len, 1 },
        .{ 128, 1, 1 },
    );

    for (specs, 0..) |sp, ci| {
        const base_off = ci * 128 * 256;
        for (0..128) |tile| {
            var codes: [256]u16 = undefined;
            exl3.unpackTile(trellis_data[tile * sp.n ..][0..sp.n], .{ .n = sp.n }, &codes);
            for (0..32) |lane| {
                const tau = 64 * (lane >> 4) + ((lane & 7) << 3) + ((lane >> 3) & 1);
                for ([_]usize{ 0, 1, 8, 9, 4, 5, 12, 13 }, 0..) |offset, j| {
                    const weight = if (sp.reader == .nax) 2 * tau + offset else lane * 8 + j;
                    const code = codes[weight];
                    const want = if (sp.raw) code & sp.win.scalarMask() else exl3.decodeCodeword(code & sp.win.scalarMask(), sp.cb);
                    try t.expectEqual(want, got[base_off + tile * 256 + lane * 8 + j]);
                }
            }
        }
    }
}

// Both helpers, every codeword: the MMA operand `trellis_pairh`, and a GEMV's `trellis_decode2` as its
// f32 sums carry it (the weight over the fold) and as `trellis_out` stores it, each against the host
// decode. Alpha's and spec1's halves are often subnormal; spec1's half sum rounds, alike on both.
/// The host decode of one codeword at the probe rate n40.
fn hostWeight(cw: u16, dec: exl3.Decode) u16 {
    return if (dec.hashMask(.{ .n = 40 })) |hm| exl3.decodeHashMask(cw, hm) else exl3.decodeCodeword(cw, dec.codebook);
}

test "exl3 PAIR1 ordered W18 GEMV matches circular bits at K2 and K4.125 through K5" {
    try mlx.requireGpu();
    // One dispatch covers all rates. Each SIMD group reads one independent tile.
    const source = "#include <metal_stdlib>\nusing namespace metal;\n" ++ sources.kernel_helpers.ORDERED_W18_HELPERS ++
        \\kernel void ordered_w18(const device uint *words [[buffer(0)]],
        \\                        device uint2 *out [[buffer(1)]],
        \\                        uint2 id [[thread_position_in_grid]]) {
        \\  const uint N = id.y == 0u ? 32u : 64u + 2u * id.y;
        \\  const uint tile = id.x / 32u;
        \\  out[id.y * 512u + id.x] = trellis_ordered_w18(N, words + tile * (N / 2u), id.x % 32u).xy;
        \\}
    ;
    const mk = try TestMetalKernel.compile(source, "ordered_w18", false);
    defer mk.deinit();
    var words: [16 * 40]u32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x4655);
    prng.random().bytes(std.mem.sliceAsBytes(&words));
    var got: [9][16][32]u64 = undefined;
    try mk.run(&.{std.mem.sliceAsBytes(&words)}, &.{std.mem.sliceAsBytes(&got)}, .{ 512, 9, 1 }, .{ 32, 1, 1 });
    for (&got, 0..) |*tiles, r| {
        const step: usize = if (r == 0) 16 else 32 + r;
        const bits = 32 * step;
        const width: usize = if (r == 0) 32 else 64;
        for (tiles, 0..) |*lanes, tile| {
            for (lanes, 0..) |actual, lane| {
                const end = (lane + 1) * step;
                var expected: u64 = 0;
                for (0..width) |i| {
                    const pos = (bits + end - width + i) % bits;
                    const word = words[tile * step + pos / 32];
                    expected = (expected << 1) | ((word >> @intCast(31 - pos % 32)) & 1);
                }
                try std.testing.expectEqual(expected, actual);
            }
        }
    }
}

test "exl3 n40 NAX codewords and decoded weights are exact" {
    const specs = [_]MultiReaderSpec{
        .{ .n = 40, .reader = .nax, .cb = .mcg, .win = .w12, .raw = true },
        .{ .n = 40, .reader = .nax, .cb = .mcg, .win = .w12, .raw = false },
        .{ .n = 40, .reader = .nax, .cb = .mul1, .win = .w8, .raw = false },
        .{ .n = 40, .reader = .nax, .cb = .mul1, .win = .w16, .raw = false },
    };
    try weightReaderMulti("n40_nax", &specs);
}

test "exl3 n42 funnel readers preserve decoded weights at w15 and a narrowed window" {
    const specs = [_]MultiReaderSpec{
        .{ .n = 42, .reader = .lane, .cb = .mcg, .win = .w15 },
        .{ .n = 42, .reader = .nax, .cb = .mcg, .win = .w15 },
        .{ .n = 42, .reader = .simdmat, .cb = .mcg, .win = .w15 },
        .{ .n = 42, .reader = .lane, .cb = .mcg, .win = .w12 },
        .{ .n = 42, .reader = .nax, .cb = .mcg, .win = .w12 },
        .{ .n = 42, .reader = .simdmat, .cb = .mcg, .win = .w12 },
    };
    try weightReaderMulti("n42_funnel", &specs);
}

test "exl3 n36 simdgroup reader codewords and decoded weights are exact" {
    const specs = [_]MultiReaderSpec{
        .{ .n = 36, .reader = .simdmat, .cb = .mcg, .win = .w12, .raw = true },
        .{ .n = 36, .reader = .simdmat, .cb = .mcg, .win = .w8 },
        .{ .n = 36, .reader = .simdmat, .cb = .mcg, .win = .w12 },
        .{ .n = 36, .reader = .simdmat, .cb = .mcg, .win = .w16 },
        .{ .n = 36, .reader = .simdmat, .cb = .mul1, .win = .w8 },
        .{ .n = 36, .reader = .simdmat, .cb = .mul1, .win = .w12 },
        .{ .n = 36, .reader = .simdmat, .cb = .mul1, .win = .w16 },
    };
    try weightReaderMulti("n36_simdmat", &specs);
}

test "exl3 n40 decode lane codewords and decoded weights are exact" {
    const specs = [_]MultiReaderSpec{
        .{ .n = 40, .reader = .lane, .cb = .mcg, .win = .w12, .raw = true },
        .{ .n = 40, .reader = .lane, .cb = .mcg, .win = .w12, .raw = false },
        .{ .n = 40, .reader = .lane, .cb = .mul1, .win = .w8, .raw = false },
    };
    try weightReaderMulti("n40_lane", &specs);
}

test "exl3 MCG, spec1 and std1 decode every codeword, masked and unmasked, through both decode helpers" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const source =
        \\constexpr uint N = 40u;
        \\const uint i = thread_position_in_grid.x;
        \\const uint2 cw = uint2(codes[i], codes[65535u - i]);
        \\pairs[i] = as_type<uint>(trellis_pairh(cw));
        \\const float2 w = trellis_decode2(cw);
        \\stored[i] = as_type<uint>(half2(half(trellis_out(w.x)), half(trellis_out(w.y))));
        \\carried[i] = as_type<uint>(w.x);
    ;
    const codes = try t.allocator.alloc(u32, 65536);
    defer t.allocator.free(codes);
    for (codes, 0..) |*v, i| v.* = @intCast(i);
    const out_pairs = try t.allocator.alloc(u32, 65536);
    defer t.allocator.free(out_pairs);
    const out_stored = try t.allocator.alloc(u32, 65536);
    defer t.allocator.free(out_stored);
    const out_carried = try t.allocator.alloc(u32, 65536);
    defer t.allocator.free(out_carried);
    // A window is one mask, w16 none; a table's rows are data the per-rate reader tests vary.
    inline for (.{ exl3.Codebook.mcg, exl3.Codebook.spec1, exl3.Codebook.std1 }) |cb| inline for (.{ exl3.Window.w12, exl3.Window.w16 }) |win| for (@as([]const ?u8, if (cb == .spec1) &.{kernels.SPEC1_W15.table} else if (cb == .std1) &.{kernels.STD1_W15.table} else &.{null})) |table| {
        const dec: exl3.Decode = .{ .codebook = cb, .window = win, .table = table };
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const hdr = try withTableRows(arena.allocator(), dec, comptime codebookHelpers(cb, win));
        const full_src = try std.fmt.allocPrintSentinel(
            arena.allocator(),
            "#include <metal_stdlib>\nusing namespace metal;\n{s}\nkernel void trellis_half_pairs(\n  const device uint *codes [[buffer(0)]],\n  device uint *pairs [[buffer(1)]],\n  device uint *stored [[buffer(2)]],\n  device uint *carried [[buffer(3)]],\n  uint3 thread_position_in_grid [[thread_position_in_grid]]) {{\n{s}\n}}\n",
            .{ hdr, source },
            0,
        );
        const mk = try TestMetalKernel.compile(full_src, "trellis_half_pairs", false);
        defer mk.deinit();
        try mk.run(
            &.{std.mem.sliceAsBytes(codes)},
            &.{ std.mem.sliceAsBytes(out_pairs), std.mem.sliceAsBytes(out_stored), std.mem.sliceAsBytes(out_carried) },
            .{ 65536, 1, 1 },
            .{ 128, 1, 1 },
        );
        for ([_][]const u32{ out_pairs, out_stored, out_carried }, 0..) |got, o| {
            for (codes, 0..) |cw, i| {
                const lo = hostWeight(@as(u16, @intCast(cw)) & win.scalarMask(), dec);
                const hi = hostWeight(@as(u16, @intCast(65535 - cw)) & win.scalarMask(), dec);
                const want = if (o < 2)
                    @as(u32, lo) | (@as(u32, hi) << 16)
                else
                    @as(u32, @bitCast(exl3.f16BitsToF32(lo) / @as(f32, @floatFromInt(foldScale(cb)))));
                try t.expectEqual(want, got[i]);
            }
        }
    };
}

// PAIR1 at every row of the pack contract: the odd weight's window alone decodes both weights, through the
// MMA operand and through a GEMV's folded sums, bit-identical to the host's `decodePair`.
test "exl3 PAIR1 decodes every codeword at every rate through both decode helpers" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const source = comptime blk: {
        @setEvalBranchQuota(2_000_000);
        var buf: [:0]const u8 =
            \\const uint i = thread_position_in_grid.x;
            \\const uint row = thread_position_in_grid.y;
            \\const uint2 cw = uint2(codes[i], codes[65535u - i]);
            \\const uint o = row * 65536u + i;
            \\switch (row) {
            \\
        ;
        for (0..21) |row| {
            const n = 24 + 2 * row;
            buf = buf ++ std.fmt.comptimePrint(
                \\  case {d}u: {{
                \\    constexpr uint N = {d}u;
                \\    pairs[o] = as_type<uint>(trellis_pairh(cw));
                \\    const float2 w = trellis_decode2(cw);
                \\    stored[o] = as_type<uint>(half2(half(trellis_out(w.x)), half(trellis_out(w.y))));
                \\    carried[o] = as_type<uint>(w.x);
                \\    break;
                \\  }}
                \\
            , .{ row, n });
        }
        break :blk buf ++ "}\n";
    };
    const codes = try t.allocator.alloc(u32, 65536);
    defer t.allocator.free(codes);
    for (codes, 0..) |*v, i| v.* = @intCast(i);
    const out_pairs = try t.allocator.alloc(u32, 21 * 65536);
    defer t.allocator.free(out_pairs);
    const out_stored = try t.allocator.alloc(u32, 21 * 65536);
    defer t.allocator.free(out_stored);
    const out_carried = try t.allocator.alloc(u32, 21 * 65536);
    defer t.allocator.free(out_carried);
    const full_src = comptime "#include <metal_stdlib>\nusing namespace metal;\n" ++
        codebookHelpers(.pair1, .w16) ++
        "\nkernel void trellis_pair1_pairs_all_rates(\n  const device uint *codes [[buffer(0)]],\n  device uint *pairs [[buffer(1)]],\n  device uint *stored [[buffer(2)]],\n  device uint *carried [[buffer(3)]],\n  uint3 thread_position_in_grid [[thread_position_in_grid]]) {\n" ++
        source ++ "\n}\n";
    const mk = try TestMetalKernel.compile(full_src, "trellis_pair1_pairs_all_rates", false);
    defer mk.deinit();
    try mk.run(
        &.{std.mem.sliceAsBytes(codes)},
        &.{ std.mem.sliceAsBytes(out_pairs), std.mem.sliceAsBytes(out_stored), std.mem.sliceAsBytes(out_carried) },
        .{ 65536, 21, 1 },
        .{ 128, 1, 1 },
    );
    for ([_][]const u32{ out_pairs, out_stored, out_carried }, 0..) |got, o| {
        for (0..21) |row| {
            const n: u32 = @intCast(24 + 2 * row);
            const pair = exl3.pair1Pair(.{ .n = n }).?;
            const off = row * 65536;
            for (0..65536) |i| {
                const w = exl3.decodePair(@intCast(65535 - i), pair);
                const want = if (o < 2)
                    @as(u32, w[0]) | (@as(u32, w[1]) << 16)
                else
                    @as(u32, @bitCast(exl3.f16BitsToF32(w[0]) / @as(f32, @floatFromInt(foldScale(.pair1)))));
                try t.expectEqual(want, got[off + i]);
            }
        }
    }
}

test "exl3 n48 funnel readers preserve codewords and weights" {
    const specs = [_]MultiReaderSpec{
        .{ .n = 48, .reader = .nax, .cb = .mcg, .win = .w12, .raw = true },
        .{ .n = 48, .reader = .lane, .cb = .mcg, .win = .w12, .raw = true },
        .{ .n = 48, .reader = .nax, .cb = .mcg, .win = .w8 },
        .{ .n = 48, .reader = .lane, .cb = .mcg, .win = .w8 },
        .{ .n = 48, .reader = .nax, .cb = .mcg, .win = .w16 },
        .{ .n = 48, .reader = .lane, .cb = .mcg, .win = .w16 },
    };
    try weightReaderMulti("n48_funnel", &specs);
}

// PAIR1's pair reads the odd weight's window alone; every reader hands trellis_pairh a trellis-adjacent
// (even, odd) pair. Covers every structural leaf-arm boundary across nax_wfrag_k, smat_group, and trellis_lane:
// 24 (2-word K1.5), 32 (K2 special), 36 (3-word wrap upper), 38 (N>=38 lower), 42 (smat<=42 & lane narrow upper),
// 44 (smat>42 & lane uint2 full=0), 46 (lane simd_shuffle lower, odd W), 56 (DS41 K3.5 simd_shuffle, even W), 64 (K4 special).
test "exl3 PAIR1 weight readers decode K1.5 to K4 exactly" {
    const specs = comptime allThreeReaders(&.{ 24, 32, 36, 38, 42, 44, 46, 56, 64 });
    try weightReaderBatch("pair1_k1p5_k4", &specs, .pair1, .w16, false);
    // PAIR1-W18 boundary anchors (cf. `proof/pair1/Pair1BitExtract.lean`: `smat_w18_n48_two_word_exact`,
    // `nax_w18_n64_opt_exact`, `nax_w18_n58_n60_pure32_exact`, `nax_w18_n60_uint2_coalesce_safe`).
    const w18_specs = comptime allThreeReaders(&.{ 44, 48, 56, 58, 60, 62, 64 });
    try weightReaderBatch("pair1_w18_k2p75_k4", &w18_specs, .pair1, .w18, false);
    // Mixed 16+18 cutoff at n48 (#1091): n46 stays W16, n48/60/64 use W18.
    const w16_18_specs = comptime allThreeReaders(&.{ 46, 48, 60, 64 });
    try weightReaderBatch("pair1_w16_18_cutoff", &w16_18_specs, .pair1, .w16_18, false);
}

test "exl3 PAIR1 W18 v3 weight readers match decodeTile at all 25 rates" {
    const specs = comptime allThreeReaders(&.{ 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80 });
    try weightReaderBatchAt("pair1_w18_v3", &specs, .pair1, .w18, false, w18_v3.table);
}

test "exl3 PAIR1 W18 v3 has its own kernel names, slots and rows" {
    const t = std.testing;
    const v1: exl3.Decode = .{ .codebook = .pair1, .window = .w18 };
    const table = codebook_tables.tables[w18_v3.table.?];
    for ([_]bool{ false, true }) |unfolded| {
        const slot = slotRow(w18_v3, unfolded);
        try t.expect(slot < SLOT_ROWS and slot != slotRow(v1, unfolded));
        const name = try codebookKernelName(t.allocator, w18_v3, "sushi_trellis_rows", unfolded);
        defer t.allocator.free(name);
        try t.expect(std.mem.endsWith(u8, name, "_w18_t" ++ table.digest));
        const header = try codebookHeader(t.allocator, w18_v3, unfolded, "", "");
        defer t.allocator.free(header);
        try t.expect(std.mem.startsWith(u8, header, w18_v3_rows));
    }
}

// The NAX fragment, simdgroup-matrix and decode-lane readers decode spec1 and std1 through the same
// helper as every other codebook; held to the host decode on w15 (std1 at K1.5, three-word funnel, K4;
// spec1 at K1.5 and three-word funnel — K2/K4/K5/K8 spec1/w15 are covered in the rate-tier test below).
test "exl3 spec1 and std1 weight readers decode K1.5 to K4 exactly at w15" {
    const std1_specs = [_]TestReaderSpec{
        .{ .n = 24, .reader = .lane }, .{ .n = 24, .reader = .nax },     .{ .n = 24, .reader = .simdmat },
        .{ .n = 42, .reader = .lane }, .{ .n = 42, .reader = .nax },     .{ .n = 42, .reader = .simdmat },
        .{ .n = 64, .reader = .nax },  .{ .n = 64, .reader = .simdmat },
    };
    try weightReaderBatch("std1_k1p5_k4", &std1_specs, .std1, .w15, false);
    const spec1_specs = comptime allThreeReaders(&.{ 24, 42 });
    try weightReaderBatch("spec1_k1p5_k4", &spec1_specs, .spec1, .w15, false);
}

test "exl3 SPEC1 per-rate table: every reader decodes every rate with its own row" {
    const specs = [_]TestReaderSpec{
        .{ .n = 24, .reader = .lane }, .{ .n = 24, .reader = .nax },     .{ .n = 24, .reader = .simdmat },
        .{ .n = 32, .reader = .lane }, .{ .n = 32, .reader = .nax },     .{ .n = 32, .reader = .simdmat },
        .{ .n = 42, .reader = .lane }, .{ .n = 42, .reader = .nax },     .{ .n = 42, .reader = .simdmat },
        .{ .n = 48, .reader = .lane }, .{ .n = 48, .reader = .nax },     .{ .n = 48, .reader = .simdmat },
        .{ .n = 64, .reader = .nax },  .{ .n = 64, .reader = .simdmat },
    };
    try weightReaderBatchAt("spec1_per_rate", &specs, .spec1, .w12, false, kernels.SPEC1_PER_RATE.table);
}

test "exl3 SPEC1 below K1.5 and above K4: every reader decodes every rate with its own row" {
    const dec = kernels.SPEC1_PER_RATE;
    const specs = comptime allThreeReaders(&kernels.SPEC1_WIDE_NS);
    try weightReaderBatchAt("spec1_wide", &specs, .spec1, dec.window, false, dec.table);
}

// Exhaustive hardware fidelity gate: verifies that subnormal half weights from `trellis_mma_pairh`
// pass through BOTH `simdgroup_matrix<half, 8, 8>` (M1-M5) and NAX `matmul2d(relaxed_precision=true)`
// (M5+) without flush-to-zero, matching unfolded `trellis_pairh` bit-for-bit across all 32,768 w15
// codewords and K=256 accumulated random dot products at K5.
test "exl3 MMA subnormal fold is bit-exact across all 32768 w15 codewords on simdgroup_matrix and NAX" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const dec = kernels.SPEC1_W15;

    const smat_src =
        \\constexpr uint N = uint(NHW);
        \\const uint tg = uint(threadgroup_position_in_grid.x);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\threadgroup half eye[64];
        \\eye[lane] = half(((lane >> 3u) == (lane & 7u)) ? 1.0h : 0.0h);
        \\eye[lane + 32u] = half((((lane + 32u) >> 3u) == ((lane + 32u) & 7u)) ? 1.0h : 0.0h);
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\simdgroup_matrix<half, 8, 8> a, bf, bu;
        \\simdgroup_matrix<float, 8, 8> af = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\simdgroup_matrix<float, 8, 8> au = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\simdgroup_load(a, eye, 8u);
        \\const uint base = tg * 64u + lane * 2u;
        \\const uint2 cw = uint2(base, base + 1u);
        \\const half2 wf = trellis_mma_pairh(cw);
        \\const half2 wu = trellis_pairh(cw);
        \\bf.thread_elements()[0] = wf.x; bf.thread_elements()[1] = wf.y;
        \\bu.thread_elements()[0] = wu.x; bu.thread_elements()[1] = wu.y;
        \\simdgroup_multiply_accumulate(af, a, bf, af);
        \\simdgroup_multiply_accumulate(au, a, bu, au);
        \\uint diffs = 0u;
        \\if (as_type<uint>(trellis_out(af.thread_elements()[0])) != as_type<uint>(au.thread_elements()[0])) diffs++;
        \\if (as_type<uint>(trellis_out(af.thread_elements()[1])) != as_type<uint>(au.thread_elements()[1])) diffs++;
        \\// K=256 accumulated dot products across 3 activation scales (1e-3, 1.0, 50.0)
        \\if (tg < 3u) {
        \\  const float scales[3] = { 1e-3f, 1.0f, 50.0f };
        \\  const float sc = scales[tg];
        \\  af = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\  au = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        \\  for (uint k = 0u; k < 32u; k++) {
        \\    const uint h0 = (k * 73856093u) ^ (lane * 19349663u) ^ (tg * 83492791u);
        \\    const uint h1 = h0 * 2654435761u + 17u;
        \\    a.thread_elements()[0] = half((float(int(h0 & 0xFFFFu) - 32768) / 32768.0f) * sc);
        \\    a.thread_elements()[1] = half((float(int(h1 & 0xFFFFu) - 32768) / 32768.0f) * sc);
        \\    const uint cbase = ((k * 1024u + tg * 64u + lane * 2u) & 0x7FFEu);
        \\    const uint2 kcw = uint2(cbase, cbase + 1u);
        \\    const half2 kwf = trellis_mma_pairh(kcw);
        \\    const half2 kwu = trellis_pairh(kcw);
        \\    bf.thread_elements()[0] = kwf.x; bf.thread_elements()[1] = kwf.y;
        \\    bu.thread_elements()[0] = kwu.x; bu.thread_elements()[1] = kwu.y;
        \\    simdgroup_multiply_accumulate(af, a, bf, af);
        \\    simdgroup_multiply_accumulate(au, a, bu, au);
        \\  }
        \\  if (as_type<uint>(trellis_out(af.thread_elements()[0])) != as_type<uint>(au.thread_elements()[0])) diffs++;
        \\  if (as_type<uint>(trellis_out(af.thread_elements()[1])) != as_type<uint>(au.thread_elements()[1])) diffs++;
        \\}
        \\out[tg * 32u + lane] = diffs;
    ;

    const nax_src =
        \\constexpr uint N = uint(NHW);
        \\const uint tg = uint(threadgroup_position_in_grid.x);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        \\matmul2d<desc, execution_simdgroup> op;
        \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
        \\auto rf = op.get_right_input_cooperative_tensor<half, half, float>();
        \\auto ru = op.get_right_input_cooperative_tensor<half, half, float>();
        \\auto df = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(rf)>, float>();
        \\auto du = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(ru)>, float>();
        \\nax_zero(df);
        \\nax_zero(du);
        \\const short2 o = nax_origin(lane);
        \\for (uint c = 0u; c < 4u; c++) {
        \\  left[c] = half((uint(o.y) == uint(o.x) + c) ? 1.0h : 0.0h);
        \\  left[4u + c] = half((uint(o.y) + 8u == uint(o.x) + c) ? 1.0h : 0.0h);
        \\}
        \\const uint base = tg * 512u + lane * 16u;
        \\for (uint p = 0u; p < 8u; p++) {
        \\  const uint2 cw = uint2(base + 2u * p, base + 2u * p + 1u);
        \\  const half2 wf = trellis_mma_pairh(cw);
        \\  const half2 wu = trellis_pairh(cw);
        \\  rf[2u * p] = wf.x; rf[2u * p + 1u] = wf.y;
        \\  ru[2u * p] = wu.x; ru[2u * p + 1u] = wu.y;
        \\}
        \\op.run(left, rf, df);
        \\op.run(left, ru, du);
        \\uint diffs = 0u;
        \\for (uint s = 0u; s < df.get_capacity(); s++) {
        \\  if (as_type<uint>(trellis_out(float(df[s]))) != as_type<uint>(float(du[s]))) diffs++;
        \\}
        \\if (tg < 3u) {
        \\  const float scales[3] = { 1e-3f, 1.0f, 50.0f };
        \\  const float sc = scales[tg];
        \\  nax_zero(df);
        \\  nax_zero(du);
        \\  for (uint k = 0u; k < 16u; k++) {
        \\    for (uint c = 0u; c < 8u; c++) {
        \\      const uint h = ((k * 31u + c) * 73856093u) ^ (lane * 19349663u) ^ (tg * 83492791u);
        \\      left[c] = half((float(int(h & 0xFFFFu) - 32768) / 32768.0f) * sc);
        \\    }
        \\    for (uint p = 0u; p < 8u; p++) {
        \\      const uint cbase = ((k * 2048u + tg * 512u + lane * 16u + 2u * p) & 0x7FFEu);
        \\      const uint2 kcw = uint2(cbase, cbase + 1u);
        \\      const half2 kwf = trellis_mma_pairh(kcw);
        \\      const half2 kwu = trellis_pairh(kcw);
        \\      rf[2u * p] = kwf.x; rf[2u * p + 1u] = kwf.y;
        \\      ru[2u * p] = kwu.x; ru[2u * p + 1u] = kwu.y;
        \\    }
        \\    op.run(left, rf, df);
        \\    op.run(left, ru, du);
        \\  }
        \\  for (uint s = 0u; s < df.get_capacity(); s++) {
        \\    if (as_type<uint>(trellis_out(float(df[s]))) != as_type<uint>(float(du[s]))) diffs++;
        \\  }
        \\}
        \\out[tg * 32u + lane] = diffs;
    ;

    const dummy_data = [_]u32{0};
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    // 1. simdgroup_matrix<half, 8, 8> across all 32,768 w15 codewords (M1-M5)
    {
        const header = try withTableRows(alloc, dec, comptime codebookHelpers(.spec1, .w15));
        const full_src = try std.fmt.allocPrintSentinel(
            alloc,
            "#include <metal_stdlib>\nusing namespace metal;\n{s}\nkernel void trellis_subnormal_smat(\n  const device uint *dummy [[buffer(0)]],\n  device uint *out [[buffer(1)]],\n  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n  (void)dummy;\n  constexpr int NHW = 80;\n{s}\n}}\n",
            .{ header, smat_src },
            0,
        );
        const mk = try TestMetalKernel.compile(full_src, "trellis_subnormal_smat", false);
        defer mk.deinit();
        const got = try alloc.alloc(u32, 512 * 32);
        try mk.run(&.{std.mem.sliceAsBytes(&dummy_data)}, &.{std.mem.sliceAsBytes(got)}, .{ 512 * 32, 1, 1 }, .{ 32, 1, 1 });
        for (0..512 * 32) |i| try t.expectEqual(@as(u32, 0), got[i]);
    }

    // 2. NAX matmul2d(relaxed_precision=true) across all 32,768 w15 codewords (M5+)
    if (kernels.gemmNaxOn()) {
        const header = try withTableRows(alloc, dec, comptime naxHeader(.spec1, .w15));
        const full_src = try std.fmt.allocPrintSentinel(
            alloc,
            "#include <metal_stdlib>\nusing namespace metal;\n{s}\nkernel void trellis_subnormal_nax(\n  const device uint *dummy [[buffer(0)]],\n  device uint *out [[buffer(1)]],\n  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {{\n  (void)dummy;\n  constexpr int NHW = 80;\n{s}\n}}\n",
            .{ header, nax_src },
            0,
        );
        const mk = try TestMetalKernel.compile(full_src, "trellis_subnormal_nax", true);
        defer mk.deinit();
        const got = try alloc.alloc(u32, 64 * 32);
        try mk.run(&.{std.mem.sliceAsBytes(&dummy_data)}, &.{std.mem.sliceAsBytes(got)}, .{ 64 * 32, 1, 1 }, .{ 32, 1, 1 });
        for (0..64 * 32) |i| try t.expectEqual(@as(u32, 0), got[i]);
    }
}

test "exl3 all rate-tier readers match host across w16 and w15 boundaries" {
    // One rate per distinct structural leaf arm and boundary across nax_wfrag_k, smat_group, and trellis_lane at w16
    // (n=42 three-word L=5 funnel is covered in the n42 funnel reader test above).
    const mcg_specs = comptime allThreeReaders(&.{ 16, 32, 36, 38, 58, 62, 64, 66, 80, 86, 96, 100, 110, 126, 128 });
    try weightReaderBatch("rate_tiers_mcg", &mcg_specs, .mcg, .w16, false);
    // SPEC1-W15 narrow-window boundary anchors (cf. `proof/spec1/TrellisBits.lean`: `w15_n38_fits_u32_lane`,
    // `w15_n60_fits_3word_nax`, `w15_smat_rate_savings`, `w15_n110_n112_fit_u64_lane`, `w15_drop_4th_word_rates`).
    const spec1_specs = comptime allThreeReaders(&.{ 32, 38, 60, 64, 80, 86, 110, 112, 114, 116, 120, 128 });
    try weightReaderBatchAt("rate_tiers_spec1", &spec1_specs, .spec1, .w15, false, kernels.SPEC1_W15.table);
}

test "exl3 tableKernelName and withTableRows handle tabled and non-tabled codebooks at runtime" {
    const t = std.testing;

    const base: [:0]const u8 = "sushi_trellis_unit_probe";
    const hdr: [:0]const u8 = "// header-body\n";

    // Non-tabled codebooks return the original slices untouched with no allocation.
    for ([_]exl3.Codebook{ .mul1, .mcg, .alpha, .pair1 }) |cb| {
        const dec: exl3.Decode = .{ .codebook = cb, .window = .w16, .table = null };
        const got_name = try tableKernelName(t.allocator, dec, base);
        try t.expectEqual(base.ptr, got_name.ptr);
        try t.expectEqualStrings(base, got_name);
        const got_hdr = try withTableRows(t.allocator, dec, hdr);
        try t.expectEqual(hdr.ptr, got_hdr.ptr);
        try t.expectEqualStrings(hdr, got_hdr);
    }

    // Tabled codebooks (SPEC1, STD1) append `_t<digest>` and prepend `trellis_hash_row_at` ahead of `hdr`,
    // without touching any global decode state.
    for ([_]exl3.Decode{ kernels.SPEC1_W15, kernels.SPEC1_PER_RATE, kernels.STD1_W15 }) |dec| {
        const tbl = &codebook_tables.tables[dec.table.?];

        const got_name = try tableKernelName(t.allocator, dec, base);
        defer t.allocator.free(got_name);
        const want_name = try std.fmt.allocPrintSentinel(t.allocator, "{s}_t{s}", .{ base, tbl.digest }, 0);
        defer t.allocator.free(want_name);
        try t.expectEqualStrings(want_name, got_name);

        const got_hdr = try withTableRows(t.allocator, dec, hdr);
        defer t.allocator.free(got_hdr);
        try t.expect(std.mem.startsWith(u8, got_hdr, "struct trellis_hash_row { uint mult; uint mask; };\n"));
        try t.expect(std.mem.endsWith(u8, got_hdr, hdr));
        const first_row = try std.fmt.allocPrint(t.allocator, "case {d}u: return {{0x{X}u, 0x{X}u}};", .{ tbl.rateOf(0).n, tbl.rows[0][0], tbl.rows[0][1] });
        defer t.allocator.free(first_row);
        try t.expect(std.mem.indexOf(u8, got_hdr, first_row) != null);
    }
}

test "exl3 runtime codebookKernelName and codebookHeader match comptime helpers byte-for-byte" {
    const t = std.testing;

    inline for (std.enums.values(exl3.Codebook)) |cb| {
        const table: ?u8 = switch (cb) {
            .spec1 => kernels.SPEC1_W15.table,
            .std1 => kernels.STD1_W15.table,
            else => null,
        };
        inline for ([_]exl3.Window{ .w16, .w15, .w12, .w8 }) |win| {
            const dec: exl3.Decode = .{ .codebook = cb, .window = win, .table = table };
            inline for ([_]bool{ false, true }) |unfolded| {
                const got_name = try codebookKernelName(t.allocator, dec, "sushi_probe", unfolded);
                defer t.allocator.free(got_name);
                const raw_want = comptime "sushi_probe" ++ cbSuffix(cb) ++ (if (unfolded) "_unfolded" else "") ++ winSuffix(win);
                const want_name = try tableKernelName(t.allocator, dec, raw_want);
                defer if (cb.tabledHashMask()) t.allocator.free(want_name);
                try t.expectEqualStrings(want_name, got_name);

                const got_hdr = try codebookHeader(t.allocator, dec, unfolded, src_f16.GEMM_NAX_INCLUDES, src_f16.GEMM_NAX_FRAGS);
                defer t.allocator.free(got_hdr);
                const comptime_hdr = if (unfolded) comptime naxHeaderUnfolded(cb, win) else comptime naxHeader(cb, win);
                const want_hdr = try withTableRows(t.allocator, dec, comptime_hdr);
                defer if (cb.tabledHashMask()) t.allocator.free(want_hdr);
                try t.expectEqualStrings(want_hdr, got_hdr);
            }
        }
    }
}

test "exl3 activeDecode is thread-local and explicit Decode helpers ignore thread state" {
    const t = std.testing;
    const prev = kernels.activeDecode();
    defer kernels.setDecodeParams(prev);

    kernels.setDecodeParams(kernels.SPEC1_W15);
    // Explicit `dec` helpers resolve a different tabled decode without touching the caller's thread-local state.
    const std1_name = try codebookKernelName(t.allocator, kernels.STD1_W15, "sushi_probe", false);
    defer t.allocator.free(std1_name);
    try t.expect(std.mem.indexOf(u8, std1_name, "_std1_") != null);
    try t.expectEqual(kernels.SPEC1_W15, kernels.activeDecode());
    try t.expect(slotRow(kernels.SPEC1_W15, false) != slotRow(kernels.STD1_W15, false));

    // A worker thread sees its own default `.mul1` decode and mutating it never leaks back to this thread.
    const Worker = struct {
        saw_default: bool = false,
        saw_own: bool = false,
        fn run(self: *@This()) void {
            self.saw_default = std.meta.eql(kernels.activeDecode(), exl3.Decode.mul1);
            kernels.setDecodeParams(kernels.STD1_W15);
            self.saw_own = std.meta.eql(kernels.activeDecode(), kernels.STD1_W15);
        }
    };
    var w: Worker = .{};
    const th = try std.Thread.spawn(.{}, Worker.run, .{&w});
    th.join();
    try t.expect(w.saw_default);
    try t.expect(w.saw_own);
    try t.expectEqual(kernels.SPEC1_W15, kernels.activeDecode());
}

test "exl3 CfgCache: linear and open-addressed modes match LRU lookup, overwrite, and eviction parity" {
    const t = std.testing;
    const K = struct { a: c_int, b: u8, tag: ?u16 };
    inline for (.{ 8, 32 }) |cap| {
        var cache: CfgCache(K, cap) = .{};
        defer cache.deinit();

        try t.expect(cache.get(.{ .a = 1, .b = 0, .tag = null }) == null);

        // Fill to capacity and verify every inserted key hits.
        var inserted: [cap]mlx.mlx_fast_metal_kernel_config = undefined;
        for (0..cap) |i| {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            inserted[i] = c;
            cache.put(.{ .a = @intCast(i), .b = @intCast(i & 7), .tag = if (i % 2 == 0) @intCast(i) else null }, c);
        }
        try t.expectEqual(@as(usize, cap), cache.len);
        for (0..cap) |i| {
            const got = cache.get(.{ .a = @intCast(i), .b = @intCast(i & 7), .tag = if (i % 2 == 0) @intCast(i) else null });
            try t.expect(got != null);
            try t.expectEqual(inserted[i].ctx, got.?.ctx);
        }

        // Touch key 0 so key 1 becomes the LRU victim; churn well past capacity to exercise backward-shift deletion.
        _ = cache.get(.{ .a = 0, .b = 0, .tag = 0 });
        for (0..cap * 3) |j| {
            const c = mlx.mlx_fast_metal_kernel_config_new();
            cache.put(.{ .a = @intCast(1000 + j), .b = @intCast(j & 7), .tag = @intCast(j) }, c);
            if (j == 0) {
                try t.expect(cache.get(.{ .a = 1, .b = 1, .tag = null }) == null);
                try t.expect(cache.get(.{ .a = 0, .b = 0, .tag = 0 }) != null);
            }
        }
        try t.expectEqual(@as(usize, cap), cache.len);
        // The most recent `cap` churn keys must all be present.
        for (cap * 2..cap * 3) |j| {
            try t.expect(cache.get(.{ .a = @intCast(1000 + j), .b = @intCast(j & 7), .tag = @intCast(j) }) != null);
        }
        // Overwriting an existing key replaces its config without growing len.
        const repl = mlx.mlx_fast_metal_kernel_config_new();
        const k_last: K = .{ .a = @intCast(1000 + cap * 3 - 1), .b = @intCast((cap * 3 - 1) & 7), .tag = @intCast(cap * 3 - 1) };
        cache.put(k_last, repl);
        try t.expectEqual(@as(usize, cap), cache.len);
        try t.expectEqual(repl.ctx, cache.get(k_last).?.ctx);
    }
}

test "exl3 PAIR1 4-group helpers and p2<=44 cutoff are emitted in codebookHelpers and codebookHeader" {
    const t = std.testing;
    const comptime_hdr = comptime codebookHelpers(.pair1, .w16);
    try t.expect(std.mem.indexOf(u8, comptime_hdr, "N >= 24u && N <= 44u && N != 32u") != null);
    try t.expect(std.mem.indexOf(u8, comptime_hdr, "trellis_use_p1_4grp(uint N)") != null);
    inline for (.{
        "trellis_p1_load(",
        "trellis_p1_decode4(",
        "trellis_p1_stream_mac8(",
        "trellis_p1_pi_mac8(",
        "trellis_p1_decode_w4(",
    }) |needle| {
        try t.expect(std.mem.indexOf(u8, comptime_hdr, needle) != null);
    }
    const rt_hdr = try codebookHeader(t.allocator, .{ .codebook = .pair1, .window = .w16 }, false, "", "");
    defer t.allocator.free(rt_hdr);
    try t.expectEqualStrings(comptime_hdr, rt_hdr);
}

test "exl3 PAIR1 4-group helpers match host decodePair across all 21 rates" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;

    const source = comptime blk: {
        @setEvalBranchQuota(5_000_000);
        var buf: [:0]const u8 =
            \\const uint lane = thread_position_in_grid.x % 32u;
            \\const uint tile = thread_position_in_grid.x / 32u;
            \\const uint row = thread_position_in_grid.y;
            \\device uint *dst = result + row * (16u * 256u) + tile * 256u + lane * 8u;
            \\device uint *mac_err = errs + row * (16u * 32u) + tile * 32u + lane;
            \\uint bad = 0u;
            \\const float4 xv = float4(0.5f, -0.25f, 0.75f, -0.125f);
            \\switch (row) {
            \\
        ;
        for (0..21) |row| {
            const n = 24 + 2 * row;
            buf = buf ++ std.fmt.comptimePrint(
                \\  case {d}u: {{
                \\    constexpr uint N = {d}u;
                \\    const device uint *words = (const device uint *)trellis + tile * (N / 2u);
                \\    const uint2 raw = trellis_p1_load<N>(words, lane);
                \\    const uint4 c16 = trellis_p1_decode4<N>(raw, lane);
                \\    float2 w4[4];
                \\    trellis_p1_decode_w4<N>(c16, w4);
                \\    for (uint p = 0u; p < 4u; p++) {{
                \\      dst[2u * p] = as_type<ushort>(half(trellis_out(w4[p].x)));
                \\      dst[2u * p + 1u] = as_type<ushort>(half(trellis_out(w4[p].y)));
                \\    }}
                \\    float slo = 0.0f, shi = 0.0f;
                \\    trellis_p1_stream_mac8<N, true>(c16, xv, slo, shi);
                \\    float ref_lo = fma(xv.w, w4[1].y, fma(xv.z, w4[1].x, fma(xv.y, w4[0].y, fma(xv.x, w4[0].x, 0.0f))));
                \\    float ref_hi = fma(xv.w, w4[3].y, fma(xv.z, w4[3].x, fma(xv.y, w4[2].y, fma(xv.x, w4[2].x, 0.0f))));
                \\    if (as_type<uint>(slo) != as_type<uint>(ref_lo) || as_type<uint>(shi) != as_type<uint>(ref_hi)) bad++;
                \\    float2 plo = 0.0f, phi = 0.0f;
                \\    trellis_p1_pi_mac8<N, true>(c16, xv, plo, phi);
                \\    float2 ref_plo = fma(xv.zw, w4[1], fma(xv.xy, w4[0], float2(0.0f)));
                \\    float2 ref_phi = fma(xv.zw, w4[3], fma(xv.xy, w4[2], float2(0.0f)));
                \\    if (as_type<uint>(plo.x) != as_type<uint>(ref_plo.x) || as_type<uint>(plo.y) != as_type<uint>(ref_plo.y) ||
                \\        as_type<uint>(phi.x) != as_type<uint>(ref_phi.x) || as_type<uint>(phi.y) != as_type<uint>(ref_phi.y)) bad++;
                \\    const auto lb = trellis_lane<N>(words, lane);
                \\    const uint4 lcw = uint4(
                \\      trellis_lane_word(lb, trellis_lane_sh(N, 1u)) & 0xFFFFu,
                \\      trellis_lane_word(lb, trellis_lane_sh(N, 3u)) & 0xFFFFu,
                \\      trellis_lane_word(lb, trellis_lane_sh(N, 5u)) & 0xFFFFu,
                \\      trellis_lane_word(lb, trellis_lane_sh(N, 7u)) & 0xFFFFu);
                \\    if (any(lcw != c16)) bad++;
                \\    break;
                \\  }}
                \\
            , .{ row, n });
        }
        break :blk buf ++ "}\n*mac_err = bad;\n";
    };

    const full_src = comptime "#include <metal_stdlib>\nusing namespace metal;\n" ++
        codebookHelpers(.pair1, .w16) ++
        "\nkernel void trellis_pair1_4grp_all21(\n  const device ushort *trellis [[buffer(0)]],\n  device uint *result [[buffer(1)]],\n  device uint *errs [[buffer(2)]],\n  uint3 thread_position_in_grid [[thread_position_in_grid]]) {\n" ++
        source ++ "\n}\n";
    const mk = try TestMetalKernel.compile(full_src, "trellis_pair1_4grp_all21", false);
    defer mk.deinit();

    const trellis_data = try t.allocator.alloc(u16, 16 * 64);
    defer t.allocator.free(trellis_data);
    var prng = std.Random.DefaultPrng.init(0x50414952);
    for (trellis_data) |*v| v.* = prng.random().int(u16);
    const got = try t.allocator.alloc(u32, 21 * 16 * 256);
    defer t.allocator.free(got);
    const got_err = try t.allocator.alloc(u32, 21 * 16 * 32);
    defer t.allocator.free(got_err);
    try mk.run(
        &.{std.mem.sliceAsBytes(trellis_data)},
        &.{ std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(got_err) },
        .{ 16 * 32, 21, 1 },
        .{ 128, 1, 1 },
    );
    for (0..21 * 16 * 32) |i| try t.expectEqual(@as(u32, 0), got_err[i]);

    for (0..21) |row| {
        const n: u32 = @intCast(24 + 2 * row);
        const pair = exl3.pair1Pair(.{ .n = n }).?;
        for (0..16) |tile| {
            var codes: [256]u16 = undefined;
            exl3.unpackTile(trellis_data[tile * n ..][0..n], .{ .n = n }, &codes);
            for (0..32) |lane| {
                for (0..8) |j| {
                    const weight = lane * 8 + j;
                    const want = exl3.decodePair(codes[weight | 1], pair)[weight & 1];
                    try t.expectEqual(@as(u32, want), got[row * (16 * 256) + tile * 256 + weight]);
                }
            }
        }
    }
}
