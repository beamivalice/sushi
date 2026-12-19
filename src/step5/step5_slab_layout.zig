//! Step-5 SSD KV-offload slab layout (strictly `std`-only, host tier): the exact byte offsets of every K/V plane inside
//! one KV page ("slab"), shared by the slab pack/attention kernels (`step5_attn.zig`), the static bill
//! (`step5_bill.pageGeometryFor`) and the offload runtime, so no consumer ever recomputes an offset.
//!
//! One slab = one DSA region = `page_tokens = 8` consecutive tokens of one layer, K and V together, so a single `pread`
//! lands every plane a sparse attention tile needs. Planes are token-major exactly like the all-RAM row store.
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;

/// Exact byte offsets of every plane inside one slab, shared by the pack kernel, the attention kernels (through
/// `meta[10..16]`) and the host/billing side (`page_bytes`). Single source of truth: Metal never recomputes offsets.
pub const SlabLayout = struct {
    hkv: u32,
    head_dim: u32,
    /// `16` = BF16 planes (`k_q` / `v_q` hold the K / V planes, scale and bias offsets are 0); `8` / `6` / `4` = affine g64.
    bits: u8,
    /// Slab size in bytes: the used bytes rounded up to a power of two (`kv4` 8 KiB, `kv6`/`kv8` 16 KiB, BF16 32 KiB at hkv=4).
    page_bytes: u32,
    /// Bytes of the planes themselves (before the power-of-two padding).
    used_bytes: u32,
    k_q: u32,
    k_s: u32,
    k_b: u32,
    v_q: u32,
    v_s: u32,
    v_b: u32,

    /// Tokens in one slab: one DSA region (`RSIZE`).
    pub const page_tokens: u32 = 8;
    pub const group_size: u32 = 64;
    const plane_align: u32 = 16;
    const min_page_bytes: u32 = 4096;
    const max_row_cols: u64 = 1 << 16;

    pub const Error = error{Step5SlabLayoutUnsupported};

    pub fn init(hkv: u32, head_dim: u32, bits: u8) Error!SlabLayout {
        if (hkv == 0 or head_dim == 0) return error.Step5SlabLayoutUnsupported;
        var out: SlabLayout = .{ .hkv = hkv, .head_dim = head_dim, .bits = bits, .page_bytes = 0, .used_bytes = 0, .k_q = 0, .k_s = 0, .k_b = 0, .v_q = 0, .v_s = 0, .v_b = 0 };
        const row_cols: u64 = @as(u64, hkv) * head_dim;
        // A slab holds 8 token rows of K and V: bound the row width so every offset below fits `u32` for any input.
        if (row_cols > max_row_cols) return error.Step5SlabLayoutUnsupported;
        if (bits == 16) {
            const plane: u64 = page_tokens * row_cols * 2;
            out.k_q = 0;
            out.v_q = alignUp(@intCast(plane), plane_align);
            out.used_bytes = alignUp(out.v_q + @as(u32, @intCast(plane)), plane_align);
        } else {
            if (bits != 8 and bits != 6 and bits != 4) return error.Step5SlabLayoutUnsupported;
            if (row_cols % group_size != 0 or (row_cols * bits) % 32 != 0) return error.Step5SlabLayoutUnsupported;
            const qbytes: u32 = @intCast(page_tokens * (row_cols * bits / 32) * 4);
            const sbytes: u32 = @intCast(page_tokens * (row_cols / group_size) * 2);
            var at: u32 = 0;
            out.k_q = at;
            at = alignUp(at + qbytes, plane_align);
            out.k_s = at;
            at = alignUp(at + sbytes, plane_align);
            out.k_b = at;
            at = alignUp(at + sbytes, plane_align);
            out.v_q = at;
            at = alignUp(at + qbytes, plane_align);
            out.v_s = at;
            at = alignUp(at + sbytes, plane_align);
            out.v_b = at;
            at = alignUp(at + sbytes, plane_align);
            out.used_bytes = at;
        }
        var pb: u32 = min_page_bytes;
        while (pb < out.used_bytes) pb <<= 1;
        out.page_bytes = pb;
        return out;
    }

    fn alignUp(x: u32, a: u32) u32 {
        return (x + a - 1) / a * a;
    }

    pub fn isQuant(self: SlabLayout) bool {
        return self.bits != 16;
    }

    /// Elements of one token's K (or V) row across all KV heads.
    pub fn cols(self: SlabLayout) u32 {
        return self.hkv * self.head_dim;
    }

    /// Packed U32 words of one quantized token row (`bits` in `{8, 6, 4}`).
    pub fn rowWords(self: SlabLayout) u32 {
        return self.cols() * self.bits / 32;
    }

    /// Affine scale/bias groups of one token row.
    pub fn rowGroups(self: SlabLayout) u32 {
        return self.cols() / group_size;
    }

    /// The `meta[10..16]` block the slab attention kernels read: `page_bytes`, then BF16 `{k, v}` plane offsets or quant
    /// `{k_q, k_s, k_b, v_q, v_s, v_b}`.
    pub fn metaBlock(self: SlabLayout) [7]i32 {
        if (!self.isQuant()) return .{ @intCast(self.page_bytes), @intCast(self.k_q), @intCast(self.v_q), 0, 0, 0, 0 };
        return .{
            @intCast(self.page_bytes),
            @intCast(self.k_q),
            @intCast(self.k_s),
            @intCast(self.k_b),
            @intCast(self.v_q),
            @intCast(self.v_s),
            @intCast(self.v_b),
        };
    }
};

test "SlabLayout: Step-5 geometry (hkv=4, head_dim=192) packs 8-token slabs into 8/16/16/32 KiB pages with exact plane offsets" {
    const t = std.testing;
    const kv4 = try SlabLayout.init(4, 192, 4);
    try t.expectEqual(@as(u32, 6912), kv4.used_bytes);
    try t.expectEqual(@as(u32, 8192), kv4.page_bytes);
    const kv6 = try SlabLayout.init(4, 192, 6);
    try t.expectEqual(@as(u32, 9984), kv6.used_bytes);
    try t.expectEqual(@as(u32, 16384), kv6.page_bytes);
    const kv8 = try SlabLayout.init(4, 192, 8);
    try t.expectEqual(@as(u32, 13056), kv8.used_bytes);
    try t.expectEqual(@as(u32, 16384), kv8.page_bytes);
    const bf = try SlabLayout.init(4, 192, 16);
    try t.expectEqual(@as(u32, 24576), bf.used_bytes);
    try t.expectEqual(@as(u32, 32768), bf.page_bytes);
    try t.expectEqual(@as(u32, 12288), bf.v_q);

    // kv8: 8 tokens x 192 words x 4 B = 6144 B per code plane; 8 x 12 groups x 2 B = 192 B per scale/bias plane.
    try t.expectEqual(@as(u32, 0), kv8.k_q);
    try t.expectEqual(@as(u32, 6144), kv8.k_s);
    try t.expectEqual(@as(u32, 6336), kv8.k_b);
    try t.expectEqual(@as(u32, 6528), kv8.v_q);
    try t.expectEqual(@as(u32, 12672), kv8.v_s);
    try t.expectEqual(@as(u32, 12864), kv8.v_b);
    try t.expectEqual(@as(u32, 192), kv8.rowWords());
    try t.expectEqual(@as(u32, 12), kv8.rowGroups());
}

test "SlabLayout: planes never overlap, stay 16-byte aligned, and fit the page for every supported width and head count" {
    const t = std.testing;
    for ([_]u32{ 1, 2, 3, 4, 8 }) |hkv| {
        for ([_]u8{ 16, 8, 6, 4 }) |bits| {
            const l = SlabLayout.init(hkv, 192, bits) catch |e| {
                // Only widths whose bits do not tile into whole U32 words may refuse.
                try t.expect(e == error.Step5SlabLayoutUnsupported);
                try t.expect(bits != 16 and (hkv * 192 * bits) % 32 != 0);
                continue;
            };
            try t.expect(l.used_bytes <= l.page_bytes);
            try t.expect(std.math.isPowerOfTwo(l.page_bytes) and l.page_bytes >= 4096);
            const offs = [_]u32{ l.k_q, l.v_q };
            if (l.isQuant()) {
                const mb = l.metaBlock();
                try t.expectEqual(@as(i32, @intCast(l.page_bytes)), mb[0]);
                const sizes = [_]struct { u32, u32 }{
                    .{ l.k_q, SlabLayout.page_tokens * l.rowWords() * 4 }, .{ l.k_s, SlabLayout.page_tokens * l.rowGroups() * 2 },
                    .{ l.k_b, SlabLayout.page_tokens * l.rowGroups() * 2 }, .{ l.v_q, SlabLayout.page_tokens * l.rowWords() * 4 },
                    .{ l.v_s, SlabLayout.page_tokens * l.rowGroups() * 2 }, .{ l.v_b, SlabLayout.page_tokens * l.rowGroups() * 2 },
                };
                for (sizes, 0..) |a, i| {
                    try t.expect(a[0] % 16 == 0);
                    try t.expect(a[0] + a[1] <= l.used_bytes);
                    for (sizes[i + 1 ..]) |b| try t.expect(a[0] + a[1] <= b[0] or b[0] + b[1] <= a[0]);
                }
            } else {
                const plane = SlabLayout.page_tokens * l.cols() * 2;
                try t.expect(offs[0] + plane <= offs[1]);
                try t.expect(offs[1] + plane <= l.used_bytes);
                const mb = l.metaBlock();
                try t.expectEqual(@as(i32, @intCast(l.v_q)), mb[2]);
            }
        }
    }
    try expectError(error.Step5SlabLayoutUnsupported, SlabLayout.init(4, 192, 5));
    try expectError(error.Step5SlabLayoutUnsupported, SlabLayout.init(0, 192, 8));
    try expectError(error.Step5SlabLayoutUnsupported, SlabLayout.init(4, 100, 8));
}
