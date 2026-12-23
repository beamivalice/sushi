//! Qwen4 (QSA + MTP head + Looped) SSD KV-offload 16 KiB multi-block slab layout (strictly `std`-only, host tier).
//!
//! Single source of truth for exact 16-byte-aligned interleaved plane offsets inside one 16 KiB slab, shared by:
//! - Metal slab append & QSA attention kernels (`qsa_nax.metal`, `attn_kernels.zig`, `qwen4_qsa_gather.zig`)
//! - Static billing (`qwen4_bill.pageGeometryFor`, `ledgerTermsOffloaded`)
//! - Offload runtime (`qwen4_offload.zig`)
//!
//! Layout:
//! - Each QSA block holds `ratio = 4` consecutive tokens across all `H_kv` heads and all 6 planes
//!   (`k_q, k_s, k_b, v_q, v_s, v_b`; BF16 uses `k_q` and `v_q`) packed contiguously inside `blk_bytes`,
//!   head-major `[hkv, 4, row]` so 1 `16 KiB` `pread` lands `blocks_per_slab` complete QSA blocks:
//!   - `BF16` (`hkv=2, D=256`): `blk_bytes = 8,192 B` -> `2` blocks (`8` tok = `16,384 B` / `16 KiB`, `sub_blk ∈ 0..1`)
//!   - `kv8`  (`hkv=2, D=256`): `blk_bytes = 4,352 B` -> `3` blocks (`12` tok = `13,056 B` / `16 KiB`, `sub_blk ∈ 0..2`)
//!   - `kv6`  (`hkv=2, D=256`): `blk_bytes = 3,328 B` -> `4` blocks (`16` tok = `13,312 B` / `16 KiB`, `sub_blk ∈ 0..3`)
//!   - `kv4`  (`hkv=2, D=256`): `blk_bytes = 2,304 B` -> `7` blocks (`28` tok = `16,128 B` / `16 KiB`, `sub_blk ∈ 0..6`)
//! - Physical block addressing uses bit-packed `phys_blk = (slab_id << 4) | sub_blk` (`sub_blk < 16`):
//!   Metal computes `blk_base = ulong(uint(phys_blk) >> 4) * page_bytes + ulong(uint(phys_blk) & 0xFu) * blk_bytes`
//!   (shift + mask, zero division, zero padding collision!).
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;

pub const SlabLayout = struct {
    hkv: u32,
    head_dim: u32,
    /// `16` = BF16 (`k_q` / `v_q` hold K / V planes, scale/bias offsets 0); `8` / `6` / `4` = affine g64 or sym_i8 g16.
    bits: u8,
    /// True when storing symmetric INT8 (`gs=16`, fp16 scales, zero biases).
    sym_i8: bool = false,
    /// Tokens per QSA block (`ratio = 4`).
    ratio: u32,
    /// Slab size in bytes (`16,384` for all release Qwen4 widths so BF16 MTP head and kv8/kv4 trunk share ONE pool).
    page_bytes: u32,
    /// Size of one complete QSA block (`ratio` tokens × `hkv` heads × K+V planes), 16-byte aligned.
    blk_bytes: u32,
    /// Complete QSA blocks packed per `page_bytes` slab (`<= 15`, fits in 4-bit `sub_blk`).
    blocks_per_slab: u32,
    /// Logical tokens packed per slab (`blocks_per_slab * ratio`).
    page_tokens: u32,
    /// Used bytes per slab (`blocks_per_slab * blk_bytes <= page_bytes`).
    used_bytes: u32,
    /// Plane byte offsets inside a single `blk_bytes` block (head-major `[hkv, ratio, row]`).
    k_q: u32,
    k_s: u32,
    k_b: u32,
    v_q: u32,
    v_s: u32,
    v_b: u32,

    pub const default_ratio: u32 = 4;
    pub const default_page_bytes: u32 = 16384;
    /// Largest slab size representable both as a power-of-two `u32` and a positive `i32` in `metaHeader`.
    pub const max_page_bytes: u32 = 1 << 30;
    pub const group_size: u32 = 64;
    pub const sub_blk_shift: u5 = 4;
    pub const sub_blk_mask: u32 = 0xF;
    pub const max_sub_blocks: u32 = 16;
    const plane_align: u32 = 16;

    pub const Error = error{Qwen4SlabLayoutUnsupported};

    pub fn initSymI8(hkv: u32, head_dim: u32, ratio: u32) Error!SlabLayout {
        if (hkv == 0 or head_dim == 0 or ratio == 0 or head_dim % 16 != 0) return error.Qwen4SlabLayoutUnsupported;
        if (hkv > std.math.maxInt(i32)) return error.Qwen4SlabLayoutUnsupported;
        const rows_per_blk: u128 = @as(u128, hkv) * @as(u128, ratio);
        const qbytes_128: u128 = rows_per_blk * @as(u128, head_dim);
        const sbytes_128: u128 = rows_per_blk * (@as(u128, head_dim) / 16) * 2;
        if (qbytes_128 > max_page_bytes or sbytes_128 > max_page_bytes) return error.Qwen4SlabLayoutUnsupported;
        const qbytes: u64 = @intCast(qbytes_128);
        const sbytes: u64 = @intCast(sbytes_128);
        var at: u64 = 0;
        const k_q = at;
        at = alignUpU64(at + qbytes, plane_align);
        const k_s = at;
        at = alignUpU64(at + sbytes, plane_align);
        const v_q = at;
        at = alignUpU64(at + qbytes, plane_align);
        const v_s = at;
        at = alignUpU64(at + sbytes, plane_align);
        if (at > max_page_bytes) return error.Qwen4SlabLayoutUnsupported;
        var pb: u32 = default_page_bytes;
        const blk_bytes: u32 = @intCast(at);
        while (pb < blk_bytes) pb <<= 1;
        const bps: u32 = @min(pb / blk_bytes, max_sub_blocks);
        if (bps == 0) return error.Qwen4SlabLayoutUnsupported;
        return .{
            .hkv = hkv,
            .head_dim = head_dim,
            .bits = 8,
            .sym_i8 = true,
            .ratio = ratio,
            .page_bytes = pb,
            .blk_bytes = blk_bytes,
            .blocks_per_slab = bps,
            .page_tokens = std.math.mul(u32, bps, ratio) catch return error.Qwen4SlabLayoutUnsupported,
            .used_bytes = bps * blk_bytes,
            .k_q = @intCast(k_q),
            .k_s = @intCast(k_s),
            .k_b = 0,
            .v_q = @intCast(v_q),
            .v_s = @intCast(v_s),
            .v_b = 0,
        };
    }

    pub fn init(hkv: u32, head_dim: u32, bits: u8, ratio: u32) Error!SlabLayout {
        if (hkv == 0 or head_dim == 0 or ratio == 0) return error.Qwen4SlabLayoutUnsupported;
        if (hkv > std.math.maxInt(i32)) return error.Qwen4SlabLayoutUnsupported;
        var out: SlabLayout = .{
            .hkv = hkv,
            .head_dim = head_dim,
            .bits = bits,
            .ratio = ratio,
            .page_bytes = default_page_bytes,
            .blk_bytes = 0,
            .blocks_per_slab = 0,
            .page_tokens = 0,
            .used_bytes = 0,
            .k_q = 0,
            .k_s = 0,
            .k_b = 0,
            .v_q = 0,
            .v_s = 0,
            .v_b = 0,
        };
        const rows_per_blk: u128 = @as(u128, hkv) * @as(u128, ratio);
        if (bits == 16) {
            const plane_128: u128 = rows_per_blk * @as(u128, head_dim) * 2;
            if (plane_128 > max_page_bytes / 2) return error.Qwen4SlabLayoutUnsupported;
            const plane: u64 = @intCast(plane_128);
            const v_q = alignUpU64(plane, plane_align);
            const blk_bytes = alignUpU64(v_q + plane, plane_align);
            if (blk_bytes > max_page_bytes) return error.Qwen4SlabLayoutUnsupported;
            out.k_q = 0;
            out.v_q = @intCast(v_q);
            out.blk_bytes = @intCast(blk_bytes);
        } else {
            if (bits != 8 and bits != 6 and bits != 4) return error.Qwen4SlabLayoutUnsupported;
            const hd_bits: u64 = @as(u64, head_dim) * bits;
            if (head_dim % group_size != 0 or hd_bits % 32 != 0) return error.Qwen4SlabLayoutUnsupported;
            if (hd_bits > std.math.maxInt(u32)) return error.Qwen4SlabLayoutUnsupported;
            const q_row_bytes: u128 = (hd_bits / 32) * 4;
            const s_row_bytes: u128 = (@as(u128, head_dim) / group_size) * 2;
            const qbytes_128: u128 = rows_per_blk * q_row_bytes;
            const sbytes_128: u128 = rows_per_blk * s_row_bytes;
            if (qbytes_128 > max_page_bytes or sbytes_128 > max_page_bytes) return error.Qwen4SlabLayoutUnsupported;
            const qbytes: u64 = @intCast(qbytes_128);
            const sbytes: u64 = @intCast(sbytes_128);
            var at: u64 = 0;
            const k_q = at;
            at = alignUpU64(at + qbytes, plane_align);
            const k_s = at;
            at = alignUpU64(at + sbytes, plane_align);
            const k_b = at;
            at = alignUpU64(at + sbytes, plane_align);
            const v_q = at;
            at = alignUpU64(at + qbytes, plane_align);
            const v_s = at;
            at = alignUpU64(at + sbytes, plane_align);
            const v_b = at;
            at = alignUpU64(at + sbytes, plane_align);
            if (at > max_page_bytes) return error.Qwen4SlabLayoutUnsupported;
            out.k_q = @intCast(k_q);
            out.k_s = @intCast(k_s);
            out.k_b = @intCast(k_b);
            out.v_q = @intCast(v_q);
            out.v_s = @intCast(v_s);
            out.v_b = @intCast(v_b);
            out.blk_bytes = @intCast(at);
        }
        // Standard Qwen4 slab is 16 KiB; if an oversized non-standard geometry exceeds 16 KiB for 1 block,
        // round up to the smallest power-of-two page >= blk_bytes.
        var pb: u32 = default_page_bytes;
        while (pb < out.blk_bytes) pb <<= 1;
        out.page_bytes = pb;
        out.blocks_per_slab = @min(pb / out.blk_bytes, max_sub_blocks);
        if (out.blocks_per_slab == 0) return error.Qwen4SlabLayoutUnsupported;
        out.page_tokens = std.math.mul(u32, out.blocks_per_slab, ratio) catch return error.Qwen4SlabLayoutUnsupported;
        out.used_bytes = out.blocks_per_slab * out.blk_bytes;
        return out;
    }

    fn alignUpU64(x: u64, a: u64) u64 {
        return (x + a - 1) / a * a;
    }

    pub fn isQuant(self: SlabLayout) bool {
        return self.bits != 16;
    }

    /// Packed U32 words per `(head, token)` row for quantized widths (`bits` in `{8, 6, 4}`).
    pub fn rowWords(self: SlabLayout) u32 {
        return self.head_dim * self.bits / 32;
    }

    /// Scale/bias groups per `(head, token)` row.
    pub fn rowGroups(self: SlabLayout) u32 {
        return self.head_dim / (if (self.sym_i8) @as(u32, 16) else group_size);
    }

    /// Bit-packs `(slab_id << 4) | sub_blk` for Metal shift+mask addressing (zero division).
    pub inline fn packPhysBlk(slab_id: u32, sub_blk: u32) i32 {
        std.debug.assert(sub_blk < max_sub_blocks);
        return @bitCast((slab_id << sub_blk_shift) | (sub_blk & sub_blk_mask));
    }

    /// Extracts `(slab_id, sub_blk)` from a bit-packed physical block ID.
    pub inline fn unpackPhysBlk(phys_blk: i32) struct { slab_id: u32, sub_blk: u32 } {
        const raw: u32 = @bitCast(phys_blk);
        return .{ .slab_id = raw >> sub_blk_shift, .sub_blk = raw & sub_blk_mask };
    }

    /// Maps logical QSA block `blk_id` to `(page_id, sub_blk)` inside the slab pool.
    pub inline fn logicalToPageSub(self: SlabLayout, blk_id: u32) struct { page_id: u32, sub_blk: u32 } {
        return .{
            .page_id = blk_id / self.blocks_per_slab,
            .sub_blk = blk_id % self.blocks_per_slab,
        };
    }

    /// 11-element `meta` header passed to every Qwen4 slab attention & append kernel:
    /// `[0]=logical_kL, [1]=n_slabs, [2]=page_bytes, [3]=blk_bytes, [4]=k_q, [5]=k_s, [6]=k_b, [7]=v_q, [8]=v_s, [9]=v_b, [10]=hkv`.
    pub fn metaHeader(self: SlabLayout, logical_kL: i32, n_slabs: i32) [11]i32 {
        return .{
            logical_kL,
            n_slabs,
            @intCast(self.page_bytes),
            @intCast(self.blk_bytes),
            @intCast(self.k_q),
            @intCast(self.k_s),
            @intCast(self.k_b),
            @intCast(self.v_q),
            @intCast(self.v_s),
            @intCast(self.v_b),
            @intCast(self.hkv),
        };
    }
};

// ── Host Unit Tests ──────────────────────────────────────────────────────────────────────────────

test "Qwen4 SlabLayout: release geometry (hkv=2, D=256, ratio=4) packs BF16/kv8/kv4 into 16 KiB slabs with exact offsets" {
    const t = std.testing;

    // BF16: 2 blocks (8 tok) = 16,384 B / 16 KiB slab (100% density).
    const bf = try SlabLayout.init(2, 256, 16, 4);
    try t.expectEqual(@as(u32, 16384), bf.page_bytes);
    try t.expectEqual(@as(u32, 8192), bf.blk_bytes);
    try t.expectEqual(@as(u32, 2), bf.blocks_per_slab);
    try t.expectEqual(@as(u32, 8), bf.page_tokens);
    try t.expectEqual(@as(u32, 16384), bf.used_bytes);
    try t.expectEqual(@as(u32, 0), bf.k_q);
    try t.expectEqual(@as(u32, 4096), bf.v_q);

    // kv8: 3 blocks (12 tok) = 13,056 B / 16 KiB slab (blk = 4,352 B).
    const q8 = try SlabLayout.init(2, 256, 8, 4);
    try t.expectEqual(@as(u32, 16384), q8.page_bytes);
    try t.expectEqual(@as(u32, 4352), q8.blk_bytes);
    try t.expectEqual(@as(u32, 3), q8.blocks_per_slab);
    try t.expectEqual(@as(u32, 12), q8.page_tokens);
    try t.expectEqual(@as(u32, 13056), q8.used_bytes);
    try t.expectEqual(@as(u32, 0), q8.k_q);
    try t.expectEqual(@as(u32, 2048), q8.k_s);
    try t.expectEqual(@as(u32, 2112), q8.k_b);
    try t.expectEqual(@as(u32, 2176), q8.v_q);
    try t.expectEqual(@as(u32, 4224), q8.v_s);
    try t.expectEqual(@as(u32, 4288), q8.v_b);
    try t.expectEqual(@as(u32, 64), q8.rowWords());
    try t.expectEqual(@as(u32, 4), q8.rowGroups());

    // kv4: 7 blocks (28 tok) = 16,128 B / 16 KiB slab (blk = 2,304 B).
    const q4 = try SlabLayout.init(2, 256, 4, 4);
    try t.expectEqual(@as(u32, 16384), q4.page_bytes);
    try t.expectEqual(@as(u32, 2304), q4.blk_bytes);
    try t.expectEqual(@as(u32, 7), q4.blocks_per_slab);
    try t.expectEqual(@as(u32, 28), q4.page_tokens);
    try t.expectEqual(@as(u32, 16128), q4.used_bytes);
    try t.expectEqual(@as(u32, 0), q4.k_q);
    try t.expectEqual(@as(u32, 1024), q4.k_s);
    try t.expectEqual(@as(u32, 1088), q4.k_b);
    try t.expectEqual(@as(u32, 1152), q4.v_q);
    try t.expectEqual(@as(u32, 2176), q4.v_s);
    try t.expectEqual(@as(u32, 2240), q4.v_b);
    try t.expectEqual(@as(u32, 32), q4.rowWords());
    try t.expectEqual(@as(u32, 4), q4.rowGroups());

    // Bit-packed (slab_id << 4) | sub_blk round-trip & zero padding collision.
    const packed_id = SlabLayout.packPhysBlk(12345, 5);
    const unpacked = SlabLayout.unpackPhysBlk(packed_id);
    try t.expectEqual(@as(u32, 12345), unpacked.slab_id);
    try t.expectEqual(@as(u32, 5), unpacked.sub_blk);
    const ps = q4.logicalToPageSub(17);
    try t.expectEqual(@as(u32, 2), ps.page_id);
    try t.expectEqual(@as(u32, 3), ps.sub_blk);
}

test "Qwen4 SlabLayout: planes never overlap, stay 16B-aligned, and reject unsupported widths" {
    const t = std.testing;
    for ([_]u32{ 1, 2, 4 }) |hkv| {
        for ([_]u8{ 16, 8, 6, 4 }) |bits| {
            const l = try SlabLayout.init(hkv, 256, bits, 4);
            try t.expect(l.used_bytes <= l.page_bytes);
            try t.expect(l.blocks_per_slab >= 1 and l.blocks_per_slab <= SlabLayout.max_sub_blocks);
            try t.expect(std.math.isPowerOfTwo(l.page_bytes));
            try t.expect(l.blk_bytes % 16 == 0);
            const mh = l.metaHeader(4096, 128);
            try t.expectEqual(@as(i32, 4096), mh[0]);
            try t.expectEqual(@as(i32, 128), mh[1]);
            try t.expectEqual(@as(i32, @intCast(l.page_bytes)), mh[2]);
            try t.expectEqual(@as(i32, @intCast(l.blk_bytes)), mh[3]);
            if (l.isQuant()) {
                const rows = hkv * l.ratio;
                const sizes = [_][2]u32{
                    .{ l.k_q, rows * l.rowWords() * 4 },
                    .{ l.k_s, rows * l.rowGroups() * 2 },
                    .{ l.k_b, rows * l.rowGroups() * 2 },
                    .{ l.v_q, rows * l.rowWords() * 4 },
                    .{ l.v_s, rows * l.rowGroups() * 2 },
                    .{ l.v_b, rows * l.rowGroups() * 2 },
                };
                for (sizes, 0..) |a, i| {
                    try t.expect(a[0] % 16 == 0);
                    try t.expect(a[0] + a[1] <= l.blk_bytes);
                    for (sizes[i + 1 ..]) |b| try t.expect(a[0] + a[1] <= b[0] or b[0] + b[1] <= a[0]);
                }
            }
        }
    }
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(2, 256, 5, 4));
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(0, 256, 8, 4));
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(2, 100, 8, 4));
}

// Regression witnesses for proof/bill-qwen4/KvOffloadSlab.lean:
// `slabLayout_bf16_alignUp_u32_overflow_counterexample` and `release_slab_layouts_valid`.
test "Qwen4 SlabLayout: rejects oversized BF16 and quantized geometries without u32/u64 overflow or shift trap" {
    const t = std.testing;

    // BF16 counterexample: `plane = 0x7FFF_FFFE` previously passed `<= maxInt(u32)/2` and overflowed `alignUp`.
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(1, 0x3FFF_FFFF, 16, 1));
    // BF16 `blk_bytes == 1 << 31` exceeds `max_page_bytes` (`1 << 30`, max positive i32 power of two).
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(1, 0x2000_0000, 16, 1));
    // BF16 exact `max_page_bytes` boundary (`plane = 512 MiB`, `blk_bytes = 1 GiB`) succeeds with valid i32 `metaHeader`.
    const max_ok = try SlabLayout.init(1, 0x1000_0000, 16, 1);
    try t.expectEqual(SlabLayout.max_page_bytes, max_ok.page_bytes);
    try t.expectEqual(SlabLayout.max_page_bytes, max_ok.blk_bytes);
    try t.expectEqual(@as(u32, 1), max_ok.blocks_per_slab);
    const mh = max_ok.metaHeader(4, 1);
    try t.expectEqual(@as(i32, @intCast(SlabLayout.max_page_bytes)), mh[2]);
    // BF16 `u64` product overflow in `rows_per_blk * head_dim * 2` is rejected cleanly.
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(std.math.maxInt(u32), std.math.maxInt(u32), 16, 4));
    // `hkv > maxInt(i32)` is rejected cleanly so `metaHeader` never traps on `@intCast(self.hkv)`.
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(@as(u32, 1) << 31, 1, 16, 1));
    // Quantized oversized `head_dim * bits`, `qbytes`, and total `at > max_page_bytes` are rejected cleanly.
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(2, 0x4000_0000, 8, 4));
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(1 << 20, 256, 8, 4));
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(1 << 20, 256, 4, 4));
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(1 << 20, 256, 6, 4));
    // `page_tokens = blocks_per_slab * ratio` overflow is rejected cleanly.
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.init(1, 1, 16, 0x7FFF_FFFF));
}

test "Qwen4 SlabLayout.initSymI8: release geometry (hkv=2, D=256, ratio=4) packs 3 x 4608 B blocks per 16 KiB slab with zero biases" {
    const t = std.testing;
    const s8 = try SlabLayout.initSymI8(2, 256, 4);
    try t.expect(s8.sym_i8);
    try t.expect(s8.isQuant());
    try t.expectEqual(@as(u8, 8), s8.bits);
    try t.expectEqual(@as(u32, 16), s8.rowGroups());
    try t.expectEqual(@as(u32, 0), s8.k_b);
    try t.expectEqual(@as(u32, 0), s8.v_b);
    try t.expectEqual(@as(u32, 4608), s8.blk_bytes);
    try t.expectEqual(@as(u32, 3), s8.blocks_per_slab);
    try t.expectEqual(@as(u32, 12), s8.page_tokens);
    try t.expectEqual(@as(u32, 13824), s8.used_bytes);
    try t.expectEqual(@as(u32, 16384), s8.page_bytes);
    try expectError(error.Qwen4SlabLayoutUnsupported, SlabLayout.initSymI8(2, 100, 4));
}
