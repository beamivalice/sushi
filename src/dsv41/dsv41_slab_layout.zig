//! DeepSeek-V4.1 SSD KV-offload 16 KiB slab layout (strictly `std`-only, host tier).
//! No `mlx`/`tensor` imports: shared by billing (`dsv41_bill.pageGeometryFor`), the offload
//! runtime (`dsv41_offload.zig`) and the two slab Metal kernels.
//!
//! Only the 4 `isKvSource` compressed stores (`ls.comp`, layers 2/8/14/20 release) offload.
//! Each compressed row is packed FP4 E2M1 codes + E4M3 scales, interleaved row-by-row:
//!   codes  at [0, codes_bytes)            codes_bytes  = head_dim/2   (256 B @512)
//!   scales at [scales_off, +scales_bytes) scales_bytes = head_dim/16  (32 B @512)
//!   row_bytes = alignUp(scales_off+scales_bytes,16) = 288 B @512/16
//!   rows_per_slab = min(page_bytes/row_bytes, 64) = 56 @16 KiB (16,128 B used, 98.4%)
//! Physical row id is bit-packed: phys_row = (slab_id<<6)|sub_row (zero division on GPU).
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;

pub const SlabLayout = struct {
    head_dim: u32,
    group: u32,
    page_bytes: u32,
    codes_bytes: u32,
    scales_off: u32,
    scales_bytes: u32,
    row_bytes: u32,
    rows_per_slab: u32,
    used_bytes: u32,

    pub const default_page_bytes: u32 = 16384;
    pub const max_page_bytes: u32 = 1 << 30;
    pub const default_group: u32 = 16;
    pub const sub_row_shift: u5 = 6;
    pub const sub_row_mask: u32 = 0x3F;
    pub const max_sub_rows: u32 = 64;
    pub const plane_align: u32 = 16;

    pub const Error = error{Dsv41SlabLayoutUnsupported};

    pub fn init(head_dim: u32, group: u32) Error!SlabLayout {
        if (head_dim == 0 or group == 0) return error.Dsv41SlabLayoutUnsupported;
        if (head_dim % 8 != 0 or head_dim % group != 0) return error.Dsv41SlabLayoutUnsupported;
        const codes_bytes = @as(u64, head_dim) / 2;
        const scales_off = alignUpU64(codes_bytes, plane_align);
        const scales_bytes = @as(u64, head_dim) / group;
        const row_bytes_u64 = alignUpU64(scales_off + scales_bytes, plane_align);
        if (row_bytes_u64 == 0 or row_bytes_u64 > max_page_bytes) return error.Dsv41SlabLayoutUnsupported;
        const row_bytes: u32 = @intCast(row_bytes_u64);
        var page_bytes: u32 = @max(default_page_bytes, row_bytes);
        if (!std.math.isPowerOfTwo(page_bytes)) {
            page_bytes = std.math.ceilPowerOfTwo(u32, page_bytes) catch return error.Dsv41SlabLayoutUnsupported;
        }
        const rows_per_slab = @min(page_bytes / row_bytes, max_sub_rows);
        if (rows_per_slab == 0) return error.Dsv41SlabLayoutUnsupported;
        return .{
            .head_dim = head_dim,
            .group = group,
            .page_bytes = page_bytes,
            .codes_bytes = @intCast(codes_bytes),
            .scales_off = @intCast(scales_off),
            .scales_bytes = @intCast(scales_bytes),
            .row_bytes = row_bytes,
            .rows_per_slab = rows_per_slab,
            .used_bytes = rows_per_slab * row_bytes,
        };
    }

    fn alignUpU64(x: u64, a: u64) u64 {
        return (x + a - 1) / a * a;
    }

    /// Bit-packed `(slab_id << 6) | sub_row` for Metal shift+mask addressing.
    pub inline fn packPhysRow(slab_id: u32, sub_row: u32) i32 {
        std.debug.assert(sub_row < max_sub_rows);
        return @bitCast((slab_id << sub_row_shift) | (sub_row & sub_row_mask));
    }

    pub inline fn unpackPhysRow(phys_row: i32) struct { slab_id: u32, sub_row: u32 } {
        const raw: u32 = @bitCast(phys_row);
        return .{ .slab_id = raw >> sub_row_shift, .sub_row = raw & sub_row_mask };
    }

    pub inline fn logicalToPageSub(self: SlabLayout, row_id: u32) struct { page_id: u32, sub_row: u32 } {
        return .{ .page_id = row_id / self.rows_per_slab, .sub_row = row_id % self.rows_per_slab };
    }

    pub fn pageTokens(self: SlabLayout) u32 {
        return self.rows_per_slab;
    }
};

// ── Host Unit Tests ──────────────────────────────────────────────────────────────────────────────

test "dsv41 SlabLayout: release head_dim=512 group=16 packs 56 rows per 16 KiB slab" {
    const t = std.testing;
    const l = try SlabLayout.init(512, 16);
    try t.expectEqual(@as(u32, 512), l.head_dim);
    try t.expectEqual(@as(u32, 16), l.group);
    try t.expectEqual(@as(u32, 16384), l.page_bytes);
    try t.expectEqual(@as(u32, 256), l.codes_bytes);
    try t.expectEqual(@as(u32, 256), l.scales_off);
    try t.expectEqual(@as(u32, 32), l.scales_bytes);
    try t.expectEqual(@as(u32, 288), l.row_bytes);
    try t.expectEqual(@as(u32, 56), l.rows_per_slab);
    try t.expectEqual(@as(u32, 16128), l.used_bytes);
    try t.expect(l.used_bytes <= l.page_bytes);
    try t.expect(std.math.isPowerOfTwo(l.page_bytes));
    // pack/unpack round-trip + zero-slab/subrow edges
    for ([_][2]u32{ .{ 0, 0 }, .{ 0, 55 }, .{ 1, 0 }, .{ 12345, 63 }, .{ 999999, 17 } }) |c| {
        const p = SlabLayout.packPhysRow(c[0], c[1]);
        const u = SlabLayout.unpackPhysRow(p);
        try t.expectEqual(c[0], u.slab_id);
        try t.expectEqual(c[1], u.sub_row);
    }
    const ps = l.logicalToPageSub(56 * 3 + 5);
    try t.expectEqual(@as(u32, 3), ps.page_id);
    try t.expectEqual(@as(u32, 5), ps.sub_row);
    const ps0 = l.logicalToPageSub(0);
    try t.expectEqual(@as(u32, 0), ps0.page_id);
    try t.expectEqual(@as(u32, 0), ps0.sub_row);
}

test "dsv41 SlabLayout: small fixtures 64/128/256 stay 16B aligned and capped at 64 rows" {
    const t = std.testing;
    const a = try SlabLayout.init(64, 16);
    try t.expectEqual(@as(u32, 32), a.codes_bytes);
    try t.expectEqual(@as(u32, 32), a.scales_off);
    try t.expectEqual(@as(u32, 4), a.scales_bytes);
    try t.expectEqual(@as(u32, 48), a.row_bytes); // alignUp(36,16)
    try t.expectEqual(@as(u32, 64), a.rows_per_slab); // min(16384/48=341,64)
    try t.expectEqual(@as(u32, 3072), a.used_bytes);
    const b = try SlabLayout.init(128, 16);
    try t.expectEqual(@as(u32, 64), b.codes_bytes);
    try t.expectEqual(@as(u32, 8), b.scales_bytes);
    try t.expectEqual(@as(u32, 80), b.row_bytes); // alignUp(72,16)
    try t.expectEqual(@as(u32, 64), b.rows_per_slab);
    const c = try SlabLayout.init(256, 16);
    try t.expectEqual(@as(u32, 128), c.codes_bytes);
    try t.expectEqual(@as(u32, 16), c.scales_bytes);
    try t.expectEqual(@as(u32, 144), c.row_bytes);
    try t.expectEqual(@as(u32, 64), c.rows_per_slab); // min(113,64)
    for ([_]SlabLayout{ a, b, c }) |l| {
        try t.expect(l.row_bytes % 16 == 0);
        try t.expect(l.scales_off % 16 == 0);
        try t.expect(l.scales_off + l.scales_bytes <= l.row_bytes);
        try t.expect(l.rows_per_slab <= SlabLayout.max_sub_rows);
        try t.expect(l.used_bytes == l.rows_per_slab * l.row_bytes);
    }
    // group=32 variant (index-style width sanity)
    const d = try SlabLayout.init(512, 32);
    try t.expectEqual(@as(u32, 16), d.scales_bytes);
    try t.expectEqual(@as(u32, 272), d.row_bytes);
}

test "dsv41 SlabLayout: rejects zero/unaligned geometry" {
    try expectError(error.Dsv41SlabLayoutUnsupported, SlabLayout.init(0, 16));
    try expectError(error.Dsv41SlabLayoutUnsupported, SlabLayout.init(512, 0));
    try expectError(error.Dsv41SlabLayoutUnsupported, SlabLayout.init(500, 16)); // 500%8!=0
    try expectError(error.Dsv41SlabLayoutUnsupported, SlabLayout.init(512, 24)); // 512%24!=0
    try expectError(error.Dsv41SlabLayoutUnsupported, SlabLayout.init(7, 16));
}

test "dsv41 SlabLayout: reject oversized rows before rounding the page size" {
    try expectError(error.Dsv41SlabLayoutUnsupported, SlabLayout.init(0x8000_0000, 16));
    try expectError(error.Dsv41SlabLayoutUnsupported, SlabLayout.init(0xF000_0000, 16));
    try expectError(error.Dsv41SlabLayoutUnsupported, SlabLayout.init(0xFFFF_FFE0, 16));
}
