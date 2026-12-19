//! Mistral 5 SSD KV-offload 16 KiB slab layout (strictly `std`-only, host tier).
//! Shared by billing (`mistral5_bill.zig`), the offload runtime (`mistral5_offload.zig`),
//! and the paged Metal attention/store kernels (`mistral5_attn.zig`).
//!
//! Uniform `page_bytes = 16384` (16 KiB native Apple NVMe quantum) accommodates BOTH
//! FP8 KV rows (`528 B`, 31 rows/slab = 16,368 B, 99.90% density) and BF16 KV rows
//! (`1024 B`, 16 rows/slab = 16,384 B, 100.00% density) in the same slab pool and `.kvp`
//! store — so an FP8 trunk and a BF16 MTP head share one `kv_offload.Manager`.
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
    pub const fp8_row_bytes: u32 = 528;
    pub const bf16_row_bytes: u32 = 1024;
    pub const fp8_rows_per_slab: u32 = default_page_bytes / fp8_row_bytes; // 31 (16,368 B)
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

comptime {
    std.debug.assert(SlabLayout.fp8_rows_per_slab == 31);
    std.debug.assert(SlabLayout.bf16_rows_per_slab == 16);
    std.debug.assert(SlabLayout.fp8_rows_per_slab <= SlabLayout.max_sub_rows);
    std.debug.assert(SlabLayout.bf16_rows_per_slab <= SlabLayout.max_sub_rows);
    std.debug.assert(SlabLayout.fp8_row_bytes % 16 == 0);
    std.debug.assert(SlabLayout.bf16_row_bytes % 16 == 0);
}

test "mistral5 SlabLayout: FP8 (31 rows/16KiB) and BF16 (16 rows/16KiB) share 16 KiB pages with lossless phys bit-packing" {
    const t = std.testing;
    const fp8 = SlabLayout.init(true);
    try t.expectEqual(@as(u32, 16384), fp8.page_bytes);
    try t.expectEqual(@as(u32, 528), fp8.row_bytes);
    try t.expectEqual(@as(u32, 31), fp8.rows_per_slab);
    try t.expectEqual(@as(u32, 16368), fp8.used_bytes);
    try t.expect(fp8.used_bytes <= fp8.page_bytes);

    const bf16 = SlabLayout.init(false);
    try t.expectEqual(@as(u32, 16384), bf16.page_bytes);
    try t.expectEqual(@as(u32, 1024), bf16.row_bytes);
    try t.expectEqual(@as(u32, 16), bf16.rows_per_slab);
    try t.expectEqual(@as(u32, 16384), bf16.used_bytes);
    try t.expect(bf16.used_bytes <= bf16.page_bytes);

    for ([_][2]u32{ .{ 0, 0 }, .{ 0, 30 }, .{ 1, 15 }, .{ 65535, 31 }, .{ 1_000_000, 17 } }) |c| {
        const p = SlabLayout.packPhysRow(c[0], c[1]);
        try t.expect(p >= 0);
        const u = SlabLayout.unpackPhysRow(p);
        try t.expectEqual(c[0], u.slab_id);
        try t.expectEqual(c[1], u.sub_row);
    }

    const ps_fp8 = fp8.logicalToPageSub(31 * 4 + 19);
    try t.expectEqual(@as(u32, 4), ps_fp8.page_id);
    try t.expectEqual(@as(u32, 19), ps_fp8.sub_row);

    const ps_bf = bf16.logicalToPageSub(16 * 7 + 9);
    try t.expectEqual(@as(u32, 7), ps_bf.page_id);
    try t.expectEqual(@as(u32, 9), ps_bf.sub_row);

    try t.expectEqual(@as(u64, 0), fp8.pagesForRows(0));
    try t.expectEqual(@as(u64, 1), fp8.pagesForRows(31));
    try t.expectEqual(@as(u64, 2), fp8.pagesForRows(32));
    try t.expectEqual(@as(u64, 2115), fp8.pagesForRows(65536));
    try t.expectEqual(@as(u64, 4096), bf16.pagesForRows(65536));
}
