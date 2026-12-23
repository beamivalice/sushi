//! Mistral 5 SSD KV-offload 16 KiB slab layout (strictly `std`-only, host tier).
//! Shared by billing (`mistral5_bill.zig`), the offload runtime (`mistral5_offload.zig`),
//! and the paged Metal attention/store kernels (`mistral5_attn.zig`).
//!
//! Uniform `page_bytes = 16384` (16 KiB native Apple NVMe quantum) accommodates BOTH
//! INT8 `sym_i8_gs16` KV rows (`576 B`, 28 rows/slab = 16,128 B, 98.44% density) and BF16 KV rows
//! (`1024 B`, 16 rows/slab = 16,384 B, 100.00% density) in the same slab pool and `.kvp`
//! store — so a quantized trunk and a BF16 MTP head share one `kv_offload.Manager`.
//!
//! Bit-packed physical row id for Split-CB GPU attention:
//!   `phys_row = (slab_id << 5) | sub_row` (`sub_row < 32`, zero integer division on GPU,
//!   `-1` sentinel; supports up to 2^26 = 67M slabs = 1 TiB pool).
const std = @import("std");

pub const SlabLayout = struct {
    fp8: bool,
    page_bytes: u32,
    row_bytes: u32,
    rows_per_slab: u32,
    used_bytes: u32,

    pub const default_page_bytes: u32 = 16384;
    pub const fp8_row_bytes: u32 = 576;
    pub const bf16_row_bytes: u32 = 1024;
    pub const fp8_rows_per_slab: u32 = default_page_bytes / fp8_row_bytes; // 28 (16,128 B)
    pub const bf16_rows_per_slab: u32 = default_page_bytes / bf16_row_bytes; // 16 (16,384 B)
    pub const sub_row_shift: u5 = 5;
    pub const sub_row_mask: u32 = 0x1F;
    pub const max_sub_rows: u32 = 32;

    pub fn init(fp8: bool) SlabLayout {
        const row_bytes: u32 = if (fp8) fp8_row_bytes else bf16_row_bytes;
        const rows_per_slab: u32 = if (fp8) fp8_rows_per_slab else bf16_rows_per_slab;
        return .{
            .fp8 = fp8,
            .page_bytes = default_page_bytes,
            .row_bytes = row_bytes,
            .rows_per_slab = rows_per_slab,
            .used_bytes = rows_per_slab * row_bytes,
        };
    }

    /// Bit-packed `(slab_id << 5) | sub_row` for zero-division Metal shift+mask addressing.
    pub inline fn packPhysRow(slab_id: u32, sub_row: u32) i32 {
        std.debug.assert(sub_row < max_sub_rows);
        std.debug.assert(slab_id < (@as(u32, 1) << (31 - sub_row_shift)));
        return @bitCast((slab_id << sub_row_shift) | (sub_row & sub_row_mask));
    }

    pub inline fn unpackPhysRow(phys_row: i32) struct { slab_id: u32, sub_row: u32 } {
        const raw: u32 = @bitCast(phys_row);
        return .{ .slab_id = raw >> sub_row_shift, .sub_row = raw & sub_row_mask };
    }

    pub inline fn logicalToPageSub(self: SlabLayout, row_id: u32) struct { page_id: u32, sub_row: u32 } {
        return .{ .page_id = row_id / self.rows_per_slab, .sub_row = row_id % self.rows_per_slab };
    }

    pub inline fn pagesForRows(self: SlabLayout, n_rows: u64) u64 {
        if (n_rows == 0) return 0;
        return (n_rows - 1) / self.rows_per_slab + 1;
    }
};

pub const Row = extern struct {
    k: [256]i8,
    v: [256]i8,
    k_scales: [16]f16,
    v_scales: [16]f16,
};

fn rintEven(x: f32) f32 {
    if (!std.math.isFinite(x) or @abs(x) >= 8388608.0) return x;
    const f = @floor(x);
    const diff = x - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    return if (@rem(f, 2.0) == 0.0) f else f + 1.0;
}

fn quantizeGroup16(src: *const [16]f32, dst: *[16]i8) f16 {
    var peak: f32 = 0;
    for (src) |x| {
        if (!std.math.isFinite(x)) continue;
        const ax = @abs(x);
        if (ax > peak) peak = ax;
    }
    // 515.5 is the largest half scale whose product with 127 stays finite in half.
    const sc_h: f16 = @floatCast(@min(peak, 65468.5) / 127.0);
    const sc: f32 = @floatCast(sc_h);
    if (sc > 0.0) {
        for (src, dst) |x, *d| {
            const q = if (std.math.isFinite(x)) rintEven(std.math.clamp(x, -65468.5, 65468.5) / sc) else 0;
            d.* = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
        }
    } else {
        @memset(dst, 0);
    }
    return sc_h;
}

pub fn packRef(k: *const [256]f32, v: *const [256]f32) Row {
    var row: Row = undefined;
    for (0..16) |g| {
        row.k_scales[g] = quantizeGroup16(k[g * 16 ..][0..16], row.k[g * 16 ..][0..16]);
        row.v_scales[g] = quantizeGroup16(v[g * 16 ..][0..16], row.v[g * 16 ..][0..16]);
    }
    return row;
}

comptime {
    std.debug.assert(SlabLayout.fp8_rows_per_slab == 28);
    std.debug.assert(SlabLayout.bf16_rows_per_slab == 16);
    std.debug.assert(SlabLayout.fp8_rows_per_slab <= SlabLayout.max_sub_rows);
    std.debug.assert(SlabLayout.bf16_rows_per_slab <= SlabLayout.max_sub_rows);
    std.debug.assert(SlabLayout.fp8_row_bytes % 16 == 0);
    std.debug.assert(SlabLayout.bf16_row_bytes % 16 == 0);
}

test "mistral5 SlabLayout: sym_i8_gs16 (28 rows/16KiB) and BF16 (16 rows/16KiB) share 16 KiB pages with lossless phys bit-packing" {
    const t = std.testing;
    const fp8 = SlabLayout.init(true);
    try t.expectEqual(@as(u32, 16384), fp8.page_bytes);
    try t.expectEqual(@as(u32, 576), fp8.row_bytes);
    try t.expectEqual(@as(u32, 28), fp8.rows_per_slab);
    try t.expectEqual(@as(u32, 16128), fp8.used_bytes);
    try t.expect(fp8.used_bytes <= fp8.page_bytes);

    const bf16 = SlabLayout.init(false);
    try t.expectEqual(@as(u32, 16384), bf16.page_bytes);
    try t.expectEqual(@as(u32, 1024), bf16.row_bytes);
    try t.expectEqual(@as(u32, 16), bf16.rows_per_slab);
    try t.expectEqual(@as(u32, 16384), bf16.used_bytes);
    try t.expect(bf16.used_bytes <= bf16.page_bytes);

    for ([_][2]u32{ .{ 0, 0 }, .{ 0, 27 }, .{ 1, 15 }, .{ 65535, 31 }, .{ 1_000_000, 17 } }) |c| {
        const p = SlabLayout.packPhysRow(c[0], c[1]);
        try t.expect(p >= 0);
        const u = SlabLayout.unpackPhysRow(p);
        try t.expectEqual(c[0], u.slab_id);
        try t.expectEqual(c[1], u.sub_row);
    }

    const ps_fp8 = fp8.logicalToPageSub(28 * 4 + 19);
    try t.expectEqual(@as(u32, 4), ps_fp8.page_id);
    try t.expectEqual(@as(u32, 19), ps_fp8.sub_row);

    const ps_bf = bf16.logicalToPageSub(16 * 7 + 9);
    try t.expectEqual(@as(u32, 7), ps_bf.page_id);
    try t.expectEqual(@as(u32, 9), ps_bf.sub_row);

    try t.expectEqual(@as(u64, 0), fp8.pagesForRows(0));
    try t.expectEqual(@as(u64, 1), fp8.pagesForRows(28));
    try t.expectEqual(@as(u64, 2), fp8.pagesForRows(29));
    try t.expectEqual(@as(u64, 2341), fp8.pagesForRows(65536));
    try t.expectEqual(@as(u64, 4096), bf16.pagesForRows(65536));
}

test "mistral5 sym_i8_gs16 keeps finite half products and isolates nonfinite channels" {
    const t = std.testing;
    var k: [256]f32 = @splat(0);
    k[0] = 127;
    k[1] = std.math.nan(f32);
    k[2] = std.math.inf(f32);
    k[3] = -std.math.inf(f32);
    k[4] = 0.5;
    k[5] = -1.5;
    k[6] = -0.5;
    k[7] = 1.5;
    k[16] = 127 * 0x1p-24;
    k[32] = std.math.floatMax(f32);
    // Scale 7 * 2^-24 makes reciprocal multiplication round ±6.5 away from zero.
    k[48] = 828 * 0x1p-24;
    k[49] = 45.5 * 0x1p-24;
    k[50] = -45.5 * 0x1p-24;
    const row = packRef(&k, &k);
    try t.expectEqualSlices(i8, &.{ 127, 0, 0, 0, 0, -2, 0, 2 }, row.k[0..8]);
    try t.expectEqual(@as(f16, 0x1p-24), row.v_scales[1]);
    try t.expectEqual(@as(i8, 127), row.v[16]);
    try t.expectEqual(@as(i8, 127), row.k[32]);
    try t.expect(std.math.isFinite(row.k_scales[2] * 127));
    try t.expectEqualSlices(i8, &.{ 6, -6 }, row.k[49..51]);
    try t.expectEqual(576, @sizeOf(Row));
    try t.expectEqual(256, @offsetOf(Row, "v"));
    try t.expectEqual(512, @offsetOf(Row, "k_scales"));
    try t.expectEqual(544, @offsetOf(Row, "v_scales"));
}
