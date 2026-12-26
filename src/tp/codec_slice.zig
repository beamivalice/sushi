//! Pure-leaf unified multi-format TP weight slicers & strided disk-read planner.
//!
//! Unifies `[n_lo..n_hi)` and `[k_lo..k_hi)` slicing across all Sushi weight codecs behind
//! typed `SliceAxis`, `SliceCodec`, and `ShardedSlice(Codec, Axis)`:
//! - `bf16` (2B elements)
//! - `fp8_mxfp8` (1B weights + 1B/32-col MXFP8 scales)
//! - `mxfp4_dense` (4-bit packed weights + 1B/32-col E8M0 scales)
//! - `mxfp4_ragged` (expert-ID sharded variable-`H_e` banks with re-based offsets)
//! - `fast6_g1` (24w/128-col blocks + padded u16 metadata; K-slice returns typed `KGrainOffset`)
//! - `fast8` (i8 `[N, K]` weights + group-major f16 `[K/128, N]` scales; K-slice returns `KGrainOffset`)
//! - `stq_pair1` (expert-ID sharded PAIR1 group overlap + local row ranges)
//!
//! Also provides zero-temp-buffer strided `ReadSpan` planners (`planColReads`, `planFast6G1Reads`)
//! so `mistral5_store.zig:fillSliced` reads only the rank's slice directly into the weight arena.
const std = @import("std");
const k_grain = @import("k_grain_offset.zig");
const expectError = @import("../test_expect.zig").expectError;

pub const KGrainOffset = k_grain.KGrainOffset;

pub const SliceAxis = enum {
    /// Output-channel / row / expert-ID axis `[n_lo..n_hi)`.
    n_rows,
    /// Input-channel / column axis `[k_lo..k_hi)`.
    k_cols,
};

pub const SliceCodec = enum {
    bf16,
    fp8_mxfp8,
    mxfp4_dense,
    mxfp4_ragged,
    fast6_g1,
    fast8,
    stq_pair1,
};

/// Exact SplitMix64 sign sequence matching `fast6_dense` / `fast8_dense` activation rotation (`sm64_sign_f32(k)`).
pub fn sm64Sign(k: usize) f32 {
    var z: u64 = @as(u64, k) +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) != 0) -1.0 else 1.0;
}

/// Number of `u32` words per row for `FAST6-G1` (`K % 128 == 0`, 8-byte aligned per row).
pub fn fast6WordsForK(k: usize) usize {
    std.debug.assert(k % 128 == 0);
    const g = k / 128;
    return 24 * g + ((g + 3) / 4) * 2;
}

/// Format-agnostic strided disk read descriptor (binary-compatible with `expert_io.ReadOp` fields).
pub const StridedReadSpan = struct {
    file_offset: u64,
    dst_offset: usize,
    len: usize,
};

/// Contiguous axis-0 slice `[row_lo .. row_hi)` of a row-major buffer with `row_stride_elems` elements per row.
pub fn sliceRowContig(
    dst: []u8,
    src: []const u8,
    elem_bytes: usize,
    row_stride_elems: usize,
    row_lo: usize,
    row_hi: usize,
) !void {
    if (elem_bytes == 0 or row_stride_elems == 0 or row_lo >= row_hi) return error.InvalidWeightShape;
    const row_bytes = std.math.mul(usize, row_stride_elems, elem_bytes) catch return error.InvalidWeightShape;
    const start = std.math.mul(usize, row_lo, row_bytes) catch return error.InvalidWeightShape;
    const end = std.math.mul(usize, row_hi, row_bytes) catch return error.InvalidWeightShape;
    if (end > src.len or dst.len != end - start) return error.InvalidWeightShape;
    @memcpy(dst, src[start..end]);
}

/// Axis-1 (column) slice `[col_lo .. col_hi)` of a row-major 2D matrix `[n_rows, full_cols]`.
/// Works for `BF16`, `FAST8` weights (`i8`), `FAST8` scales (`f16`, `[K/128, N]`), `MXFP8`, and `MXFP4` dense.
pub fn sliceColContig(
    dst: []u8,
    src: []const u8,
    elem_bytes: usize,
    n_rows: usize,
    full_cols: usize,
    col_lo: usize,
    col_hi: usize,
) !void {
    if (elem_bytes == 0 or n_rows == 0 or full_cols == 0 or col_lo >= col_hi or col_hi > full_cols)
        return error.InvalidWeightShape;
    const full_row_bytes = std.math.mul(usize, full_cols, elem_bytes) catch return error.InvalidWeightShape;
    const local_row_bytes = std.math.mul(usize, col_hi - col_lo, elem_bytes) catch return error.InvalidWeightShape;
    const col_off_bytes = std.math.mul(usize, col_lo, elem_bytes) catch return error.InvalidWeightShape;
    const expected_src = std.math.mul(usize, n_rows, full_row_bytes) catch return error.InvalidWeightShape;
    const expected_dst = std.math.mul(usize, n_rows, local_row_bytes) catch return error.InvalidWeightShape;
    if (src.len != expected_src or dst.len != expected_dst) return error.InvalidWeightShape;
    for (0..n_rows) |r| {
        const s_off = r * full_row_bytes + col_off_bytes;
        const d_off = r * local_row_bytes;
        @memcpy(dst[d_off..][0..local_row_bytes], src[s_off..][0..local_row_bytes]);
    }
}

/// Bit-exact K-axis slicer for `FAST6-G1` packed weights `[n_rows, fast6WordsForK(full_k)]`.
/// Slices 128-element groups `[g_lo .. g_hi)` cleanly even when `(g_hi - g_lo) % 4 != 0`,
/// zero-padding metadata tail entries to a multiple of 4 `u16`s (= 2 `u32`s), and returns
/// the validated `KGrainOffset` for activation rotation.
pub fn sliceColFast6G1(
    dst: []u32,
    src: []const u32,
    n_rows: usize,
    full_k: usize,
    g_lo: usize,
    g_hi: usize,
) !KGrainOffset {
    if (n_rows == 0 or full_k == 0 or full_k % 128 != 0) return error.InvalidWeightShape;
    const full_g = full_k / 128;
    if (g_lo >= g_hi or g_hi > full_g) return error.InvalidWeightShape;
    const local_g = g_hi - g_lo;
    const src_words = fast6WordsForK(full_k);
    const dst_words = fast6WordsForK(local_g * 128);
    const exp_src = std.math.mul(usize, n_rows, src_words) catch return error.InvalidWeightShape;
    const exp_dst = std.math.mul(usize, n_rows, dst_words) catch return error.InvalidWeightShape;
    if (src.len != exp_src or dst.len != exp_dst) return error.InvalidWeightShape;
    const k_off_elems = std.math.cast(u32, g_lo * 128) orelse return error.InvalidWeightShape;
    const k_offset = KGrainOffset.checkedFromElements(k_off_elems) catch return error.InvalidWeightShape;

    const src_meta_word_off = 24 * full_g;
    const dst_meta_word_off = 24 * local_g;
    const dst_meta_u16_len = (dst_words - dst_meta_word_off) * 2;
    const blk_words = 24 * local_g;
    const src_blk_off = 24 * g_lo;

    for (0..n_rows) |r| {
        const s_row = src[r * src_words ..][0..src_words];
        const d_row = dst[r * dst_words ..][0..dst_words];
        @memcpy(d_row[0..blk_words], s_row[src_blk_off..][0..blk_words]);
        const s_meta = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(s_row[src_meta_word_off..]));
        const d_meta = std.mem.bytesAsSlice(u16, std.mem.sliceAsBytes(d_row[dst_meta_word_off..]));
        @memcpy(d_meta[0..local_g], s_meta[g_lo..g_hi]);
        if (dst_meta_u16_len > local_g) {
            @memset(d_meta[local_g..dst_meta_u16_len], 0);
        }
    }
    return k_offset;
}

/// Plans `n_rows` strided disk reads directly into `dst` for a 2D column slice `[col_lo..col_hi)`
/// of `[n_rows, full_cols]` with element size `elem_bytes`. Zero temporary buffer required.
pub fn planColReads(
    base_file_offset: u64,
    elem_bytes: usize,
    n_rows: usize,
    full_cols: usize,
    col_lo: usize,
    col_hi: usize,
    out_spans: []StridedReadSpan,
) !usize {
    if (elem_bytes == 0 or n_rows == 0 or full_cols == 0 or col_lo >= col_hi or col_hi > full_cols)
        return error.InvalidWeightShape;
    if (out_spans.len < n_rows) return error.InvalidWeightShape;
    const full_row_bytes = std.math.mul(usize, full_cols, elem_bytes) catch return error.InvalidWeightShape;
    const local_row_bytes = std.math.mul(usize, col_hi - col_lo, elem_bytes) catch return error.InvalidWeightShape;
    const col_off_bytes = std.math.mul(usize, col_lo, elem_bytes) catch return error.InvalidWeightShape;
    _ = std.math.mul(usize, n_rows, local_row_bytes) catch return error.InvalidWeightShape;
    for (0..n_rows) |r| {
        const r_off = std.math.mul(u64, @as(u64, r), @as(u64, full_row_bytes)) catch return error.InvalidWeightShape;
        const rel_off = std.math.add(u64, r_off, @as(u64, col_off_bytes)) catch return error.InvalidWeightShape;
        const row_file_off = std.math.add(u64, base_file_offset, rel_off) catch return error.InvalidWeightShape;
        out_spans[r] = .{
            .file_offset = row_file_off,
            .dst_offset = r * local_row_bytes,
            .len = local_row_bytes,
        };
    }
    return n_rows;
}

/// Plans `2 * n_rows` strided disk reads directly into `dst` for a `FAST6-G1` K-column slice
/// over 128-element groups `[g_lo..g_hi)` (blocks + metadata per row). Call `fillFast6G1TailZeros`
/// on `dst` after executing the planned reads to zero-pad any trailing `u16` metadata slots.
pub fn planFast6G1Reads(
    base_file_offset: u64,
    n_rows: usize,
    full_k: usize,
    g_lo: usize,
    g_hi: usize,
    out_spans: []StridedReadSpan,
) !struct { count: usize, k_offset: KGrainOffset } {
    if (n_rows == 0 or full_k == 0 or full_k % 128 != 0) return error.InvalidWeightShape;
    const full_g = full_k / 128;
    if (g_lo >= g_hi or g_hi > full_g) return error.InvalidWeightShape;
    const need_spans = std.math.mul(usize, n_rows, 2) catch return error.InvalidWeightShape;
    if (out_spans.len < need_spans) return error.InvalidWeightShape;

    const local_g = g_hi - g_lo;
    const k_off_elems = std.math.cast(u32, g_lo * 128) orelse return error.InvalidWeightShape;
    const k_offset = KGrainOffset.checkedFromElements(k_off_elems) catch return error.InvalidWeightShape;

    const src_row_bytes: u64 = std.math.mul(u64, @as(u64, fast6WordsForK(full_k)), 4) catch return error.InvalidWeightShape;
    const dst_row_bytes: usize = std.math.mul(usize, fast6WordsForK(local_g * 128), 4) catch return error.InvalidWeightShape;
    _ = std.math.mul(usize, n_rows, dst_row_bytes) catch return error.InvalidWeightShape;
    const blk_src_off: u64 = @as(u64, 24 * g_lo) * 4;
    const blk_len: usize = 24 * local_g * 4;
    const meta_src_off: u64 = @as(u64, 24 * full_g) * 4 + @as(u64, g_lo) * 2;
    const meta_dst_off: usize = 24 * local_g * 4;
    const meta_len: usize = local_g * 2;

    for (0..n_rows) |r| {
        const r_off = std.math.mul(u64, @as(u64, r), src_row_bytes) catch return error.InvalidWeightShape;
        const row_file = std.math.add(u64, base_file_offset, r_off) catch return error.InvalidWeightShape;
        const row_dst = r * dst_row_bytes;
        out_spans[2 * r] = .{
            .file_offset = std.math.add(u64, row_file, blk_src_off) catch return error.InvalidWeightShape,
            .dst_offset = row_dst,
            .len = blk_len,
        };
        out_spans[2 * r + 1] = .{
            .file_offset = std.math.add(u64, row_file, meta_src_off) catch return error.InvalidWeightShape,
            .dst_offset = row_dst + meta_dst_off,
            .len = meta_len,
        };
    }
    return .{ .count = need_spans, .k_offset = k_offset };
}

/// Zero-fills the trailing `0..6` metadata padding bytes at the end of every row in a `FAST6-G1`
/// K-sliced weight buffer filled via `planFast6G1Reads`.
pub fn fillFast6G1TailZeros(dst: []u8, n_rows: usize, local_g: usize) !void {
    if (n_rows == 0 or local_g == 0) return error.InvalidWeightShape;
    const local_k = std.math.mul(usize, local_g, 128) catch return error.InvalidWeightShape;
    const dst_row_bytes = std.math.mul(usize, fast6WordsForK(local_k), 4) catch return error.InvalidWeightShape;
    const exp_dst = std.math.mul(usize, n_rows, dst_row_bytes) catch return error.InvalidWeightShape;
    if (dst.len != exp_dst) return error.InvalidWeightShape;
    const tail_start = 24 * local_g * 4 + local_g * 2;
    if (tail_start >= dst_row_bytes) return;
    const pad_bytes = dst_row_bytes - tail_start;
    for (0..n_rows) |r| {
        @memset(dst[r * dst_row_bytes + tail_start ..][0..pad_bytes], 0);
    }
}

/// Descriptor for a contiguous expert-ID slice `[e_lo..e_hi)` of a ragged MXFP4 bank.
pub const RaggedSliceRange = struct {
    e_lo: usize,
    e_hi: usize,
    local_experts: usize,
    weight_byte_lo: usize,
    weight_byte_hi: usize,
    scale_byte_lo: usize,
    scale_byte_hi: usize,
};

/// Computes byte ranges and re-bases per-expert offsets for an expert-ID slice `[e_lo..e_hi)`
/// of a ragged MXFP4 bank whose cumulative per-expert byte offsets are `w_offs` and `s_offs`
/// (each of length `total_experts + 1`).
pub fn sliceMxfp4RaggedOffsets(
    w_offs: []const u32,
    s_offs: []const u32,
    e_lo: usize,
    e_hi: usize,
    out_w_offs: []u32,
    out_s_offs: []u32,
) !RaggedSliceRange {
    if (w_offs.len < 2 or s_offs.len != w_offs.len) return error.InvalidWeightShape;
    const total_e = w_offs.len - 1;
    if (e_lo >= e_hi or e_hi > total_e) return error.InvalidWeightShape;
    const local_e = e_hi - e_lo;
    if (out_w_offs.len != local_e + 1 or out_s_offs.len != local_e + 1) return error.InvalidWeightShape;
    const w_base = w_offs[e_lo];
    const s_base = s_offs[e_lo];
    for (0..local_e + 1) |i| {
        if (w_offs[e_lo + i] < w_base or s_offs[e_lo + i] < s_base) return error.InvalidWeightShape;
        out_w_offs[i] = w_offs[e_lo + i] - w_base;
        out_s_offs[i] = s_offs[e_lo + i] - s_base;
    }
    return .{
        .e_lo = e_lo,
        .e_hi = e_hi,
        .local_experts = local_e,
        .weight_byte_lo = w_base,
        .weight_byte_hi = w_offs[e_hi],
        .scale_byte_lo = s_base,
        .scale_byte_hi = s_offs[e_hi],
    };
}

/// Overlap between a PAIR1 rate group covering global experts `[g_lo..g_hi)` and this rank's
/// expert shard `[e_lo..e_hi)`. Returns `null` when disjoint.
pub const Pair1GroupOverlap = struct {
    global_lo: usize,
    global_hi: usize,
    local_row_lo: usize,
    local_row_hi: usize,

    pub fn count(self: Pair1GroupOverlap) usize {
        return self.global_hi - self.global_lo;
    }
};

pub fn pair1GroupOverlap(g_lo: usize, g_hi: usize, e_lo: usize, e_hi: usize) ?Pair1GroupOverlap {
    if (g_lo >= g_hi or e_lo >= e_hi) return null;
    const ov_lo = @max(g_lo, e_lo);
    const ov_hi = @min(g_hi, e_hi);
    if (ov_lo >= ov_hi) return null;
    return .{
        .global_lo = ov_lo,
        .global_hi = ov_hi,
        .local_row_lo = ov_lo - g_lo,
        .local_row_hi = ov_hi - g_lo,
    };
}

/// Comptime-typed multi-format TP weight slicer parameterized by `(Codec, Axis)`.
/// - Slicing K-axis (`k_cols`) on `fast6_g1` or `fast8` returns a typed `KGrainOffset` in `Result`,
///   making Rank-1 activation-rotation offsets impossible to omit or confuse with element indices.
/// - Unsupported codec/axis pairings (`mxfp4_ragged` or `stq_pair1` on `k_cols`) are compile errors.
pub fn ShardedSlice(comptime codec: SliceCodec, comptime axis: SliceAxis) type {
    comptime {
        if ((codec == .mxfp4_ragged or codec == .stq_pair1) and axis == .k_cols) {
            @compileError("ShardedSlice: " ++ @tagName(codec) ++ " is expert-ID sharded (`n_rows`), never K-column sharded (`k_cols`)");
        }
    }
    return struct {
        pub const codec_kind = codec;
        pub const slice_axis = axis;
        pub const has_k_offset: bool = (axis == .k_cols) and (codec == .fast6_g1 or codec == .fast8);
        pub const k_grain_elems: usize = switch (codec) {
            .bf16 => 1,
            .fp8_mxfp8, .mxfp4_dense => 32,
            .fast6_g1, .fast8 => 128,
            .mxfp4_ragged, .stq_pair1 => 1,
        };

        pub const Result = if (has_k_offset) struct {
            rows: usize,
            cols: usize,
            weight_bytes: usize,
            scale_bytes: usize,
            k_offset: KGrainOffset,
        } else struct {
            rows: usize,
            cols: usize,
            weight_bytes: usize,
            scale_bytes: usize,
        };

        pub fn validate(full_rows: usize, full_cols: usize, lo: usize, hi: usize) !Result {
            if (full_rows == 0 or full_cols == 0 or lo >= hi) return error.InvalidWeightShape;
            const limit = if (axis == .n_rows) full_rows else full_cols;
            if (hi > limit) return error.InvalidWeightShape;
            if (axis == .k_cols and (full_cols % k_grain_elems != 0 or lo % k_grain_elems != 0 or hi % k_grain_elems != 0))
                return error.InvalidWeightShape;
            if (axis == .n_rows and (codec == .fp8_mxfp8 or codec == .mxfp4_dense or codec == .fast6_g1 or codec == .fast8)) {
                if (full_cols % k_grain_elems != 0) return error.InvalidWeightShape;
            }

            const out_rows = if (axis == .n_rows) hi - lo else full_rows;
            const out_cols = if (axis == .k_cols) hi - lo else full_cols;

            const w_bytes: usize = switch (codec) {
                .bf16 => std.math.mul(usize, std.math.mul(usize, out_rows, out_cols) catch return error.InvalidWeightShape, 2) catch return error.InvalidWeightShape,
                .fp8_mxfp8, .fast8, .mxfp4_ragged, .stq_pair1 => std.math.mul(usize, out_rows, out_cols) catch return error.InvalidWeightShape,
                .mxfp4_dense => std.math.mul(usize, out_rows, out_cols / 2) catch return error.InvalidWeightShape,
                .fast6_g1 => std.math.mul(usize, out_rows, std.math.mul(usize, fast6WordsForK(out_cols), 4) catch return error.InvalidWeightShape) catch return error.InvalidWeightShape,
            };
            const s_bytes: usize = switch (codec) {
                .bf16, .mxfp4_ragged, .stq_pair1 => 0,
                .fp8_mxfp8, .mxfp4_dense => std.math.mul(usize, out_rows, out_cols / 32) catch return error.InvalidWeightShape,
                .fast6_g1 => std.math.mul(usize, out_rows, 4) catch return error.InvalidWeightShape,
                .fast8 => std.math.mul(usize, std.math.mul(usize, out_cols / 128, out_rows) catch return error.InvalidWeightShape, 2) catch return error.InvalidWeightShape,
            };

            if (comptime has_k_offset) {
                const lo_u32 = std.math.cast(u32, lo) orelse return error.InvalidWeightShape;
                return .{
                    .rows = out_rows,
                    .cols = out_cols,
                    .weight_bytes = w_bytes,
                    .scale_bytes = s_bytes,
                    .k_offset = KGrainOffset.checkedFromElements(lo_u32) catch return error.InvalidWeightShape,
                };
            } else {
                return .{
                    .rows = out_rows,
                    .cols = out_cols,
                    .weight_bytes = w_bytes,
                    .scale_bytes = s_bytes,
                };
            }
        }

        /// Slices in-memory weight (+ optional scale) buffers bit-exactly for `(codec, axis)`.
        pub fn sliceBuffers(
            full_rows: usize,
            full_cols: usize,
            lo: usize,
            hi: usize,
            dst_w: []u8,
            src_w: []const u8,
            dst_s: ?[]u8,
            src_s: ?[]const u8,
        ) !Result {
            const res = try validate(full_rows, full_cols, lo, hi);
            if (dst_w.len != res.weight_bytes) return error.InvalidWeightShape;
            if ((dst_s == null) != (src_s == null)) return error.InvalidWeightShape;

            switch (codec) {
                .bf16 => switch (axis) {
                    .n_rows => try sliceRowContig(dst_w, src_w, 2, full_cols, lo, hi),
                    .k_cols => try sliceColContig(dst_w, src_w, 2, full_rows, full_cols, lo, hi),
                },
                .fp8_mxfp8 => {
                    switch (axis) {
                        .n_rows => {
                            try sliceRowContig(dst_w, src_w, 1, full_cols, lo, hi);
                            if (dst_s != null and src_s != null) {
                                try sliceRowContig(dst_s.?, src_s.?, 1, full_cols / 32, lo, hi);
                            }
                        },
                        .k_cols => {
                            try sliceColContig(dst_w, src_w, 1, full_rows, full_cols, lo, hi);
                            if (dst_s != null and src_s != null) {
                                try sliceColContig(dst_s.?, src_s.?, 1, full_rows, full_cols / 32, lo / 32, hi / 32);
                            }
                        },
                    }
                },
                .mxfp4_dense => {
                    switch (axis) {
                        .n_rows => {
                            try sliceRowContig(dst_w, src_w, 1, full_cols / 2, lo, hi);
                            if (dst_s != null and src_s != null) {
                                try sliceRowContig(dst_s.?, src_s.?, 1, full_cols / 32, lo, hi);
                            }
                        },
                        .k_cols => {
                            try sliceColContig(dst_w, src_w, 1, full_rows, full_cols / 2, lo / 2, hi / 2);
                            if (dst_s != null and src_s != null) {
                                try sliceColContig(dst_s.?, src_s.?, 1, full_rows, full_cols / 32, lo / 32, hi / 32);
                            }
                        },
                    }
                },
                .fast6_g1 => switch (axis) {
                    .n_rows => {
                        const words = fast6WordsForK(full_cols);
                        try sliceRowContig(dst_w, src_w, 4, words, lo, hi);
                        if (dst_s != null and src_s != null) {
                            // FAST6-G1 scales are [1, N] f32.
                            try sliceRowContig(dst_s.?, src_s.?, 4, 1, lo, hi);
                        }
                    },
                    .k_cols => {
                        if (src_w.len % 4 != 0 or dst_w.len % 4 != 0 or
                            @intFromPtr(src_w.ptr) % @alignOf(u32) != 0 or
                            @intFromPtr(dst_w.ptr) % @alignOf(u32) != 0)
                            return error.InvalidWeightShape;
                        const src_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, src_w));
                        const dst_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, dst_w));
                        const k_off = try sliceColFast6G1(dst_u32, src_u32, full_rows, full_cols, lo / 128, hi / 128);
                        std.debug.assert(k_off == res.k_offset);
                        if (dst_s != null and src_s != null) {
                            // Scales are per output channel [1, N] f32, unchanged on K-slice.
                            if (dst_s.?.len != res.scale_bytes or src_s.?.len != res.scale_bytes) return error.InvalidWeightShape;
                            @memcpy(dst_s.?, src_s.?);
                        }
                    },
                },
                .fast8 => switch (axis) {
                    .n_rows => {
                        try sliceRowContig(dst_w, src_w, 1, full_cols, lo, hi);
                        if (dst_s != null and src_s != null) {
                            // FAST8 scales are group-major [K/128, N] f16 -> N-slice slices columns!
                            try sliceColContig(dst_s.?, src_s.?, 2, full_cols / 128, full_rows, lo, hi);
                        }
                    },
                    .k_cols => {
                        try sliceColContig(dst_w, src_w, 1, full_rows, full_cols, lo, hi);
                        if (dst_s != null and src_s != null) {
                            // FAST8 scales are group-major [K/128, N] f16 -> K-slice slices rows!
                            try sliceRowContig(dst_s.?, src_s.?, 2, full_rows, lo / 128, hi / 128);
                        }
                    },
                },
                .mxfp4_ragged, .stq_pair1 => {
                    try sliceRowContig(dst_w, src_w, 1, full_cols, lo, hi);
                },
            }
            return res;
        }
    };
}

// ── Pure-Host Bit-Exact Unit Tests ────────────────────────────────────────

test "codec_slice: ShardedSlice covers BF16, FP8/MXFP8, MXFP4 dense+ragged, FAST6-G1 (+KGrainOffset), FAST8 (+KGrainOffset), STQ PAIR1" {
    const t = std.testing;
    const alloc = t.allocator;

    // 1. BF16 N-slice and K-slice.
    {
        var src: [4 * 6]u16 = undefined;
        for (&src, 0..) |*v, i| v.* = @intCast(100 + i);
        var dst_n: [2 * 6]u16 = undefined;
        const rn = try ShardedSlice(.bf16, .n_rows).sliceBuffers(4, 6, 1, 3, std.mem.sliceAsBytes(&dst_n), std.mem.sliceAsBytes(&src), null, null);
        try t.expectEqual(@as(usize, 2), rn.rows);
        try t.expectEqual(@as(usize, 6), rn.cols);
        try t.expectEqualSlices(u16, src[6..18], &dst_n);

        var dst_k: [4 * 3]u16 = undefined;
        const rk = try ShardedSlice(.bf16, .k_cols).sliceBuffers(4, 6, 2, 5, std.mem.sliceAsBytes(&dst_k), std.mem.sliceAsBytes(&src), null, null);
        try t.expectEqual(@as(usize, 4), rk.rows);
        try t.expectEqual(@as(usize, 3), rk.cols);
        for (0..4) |r| try t.expectEqualSlices(u16, src[r * 6 + 2 ..][0..3], dst_k[r * 3 ..][0..3]);
    }

    // 2. FP8 / MXFP8 N-slice and K-slice (weights + 1B/32-col scales).
    {
        var w_src: [4 * 64]u8 = undefined;
        var s_src: [4 * 2]u8 = undefined;
        for (&w_src, 0..) |*b, i| b.* = @truncate(i *% 13 +% 7);
        for (&s_src, 0..) |*b, i| b.* = @intCast(120 + i);

        var w_k: [4 * 32]u8 = undefined;
        var s_k: [4 * 1]u8 = undefined;
        const res = try ShardedSlice(.fp8_mxfp8, .k_cols).sliceBuffers(4, 64, 32, 64, &w_k, &w_src, &s_k, &s_src);
        try t.expectEqual(@as(usize, 4), res.rows);
        try t.expectEqual(@as(usize, 32), res.cols);
        for (0..4) |r| {
            try t.expectEqualSlices(u8, w_src[r * 64 + 32 ..][0..32], w_k[r * 32 ..][0..32]);
            try t.expectEqual(s_src[r * 2 + 1], s_k[r]);
        }
        // Misaligned K-slice (< 32 grain) rejected.
        try expectError(error.InvalidWeightShape, ShardedSlice(.fp8_mxfp8, .k_cols).validate(4, 64, 16, 48));
    }

    // 3. MXFP4 dense (4-bit packed [N, K/2] + [N, K/32] scales) N-slice and K-slice.
    {
        var w_src: [4 * 32]u8 = undefined; // N=4, K=64 -> K/2 = 32 bytes/row
        var s_src: [4 * 2]u8 = undefined; // N=4, K/32 = 2 bytes/row
        for (&w_src, 0..) |*b, i| b.* = @truncate(i *% 29 +% 1);
        for (&s_src, 0..) |*b, i| b.* = @intCast(110 + i);

        var w_n: [2 * 32]u8 = undefined;
        var s_n: [2 * 2]u8 = undefined;
        _ = try ShardedSlice(.mxfp4_dense, .n_rows).sliceBuffers(4, 64, 2, 4, &w_n, &w_src, &s_n, &s_src);
        try t.expectEqualSlices(u8, w_src[64..128], &w_n);
        try t.expectEqualSlices(u8, s_src[4..8], &s_n);

        var w_k: [4 * 16]u8 = undefined;
        var s_k: [4 * 1]u8 = undefined;
        _ = try ShardedSlice(.mxfp4_dense, .k_cols).sliceBuffers(4, 64, 32, 64, &w_k, &w_src, &s_k, &s_src);
        for (0..4) |r| {
            try t.expectEqualSlices(u8, w_src[r * 32 + 16 ..][0..16], w_k[r * 16 ..][0..16]);
            try t.expectEqual(s_src[r * 2 + 1], s_k[r]);
        }
    }

    // 4. MXFP4 ragged offset re-basing for expert-ID shards.
    {
        const w_offs = [_]u32{ 0, 128, 320, 448, 768 };
        const s_offs = [_]u32{ 0, 8, 20, 28, 48 };
        var loc_w: [3]u32 = undefined;
        var loc_s: [3]u32 = undefined;
        const r = try sliceMxfp4RaggedOffsets(&w_offs, &s_offs, 2, 4, &loc_w, &loc_s);
        try t.expectEqual(@as(usize, 2), r.local_experts);
        try t.expectEqual(@as(usize, 320), r.weight_byte_lo);
        try t.expectEqual(@as(usize, 768), r.weight_byte_hi);
        try t.expectEqual(@as(usize, 20), r.scale_byte_lo);
        try t.expectEqual(@as(usize, 48), r.scale_byte_hi);
        try t.expectEqualSlices(u32, &.{ 0, 128, 448 }, &loc_w);
        try t.expectEqualSlices(u32, &.{ 0, 8, 28 }, &loc_s);
    }

    // 5. FAST6-G1 K-slice returns typed KGrainOffset and matches bit-exact strided read!
    {
        var prng = std.Random.DefaultPrng.init(0xC0DE_51C3);
        const rng = prng.random();
        const n_rows: usize = 5;
        const full_k: usize = 1536; // G=12 -> slice [768..1536) (g=6..12, odd % 4 == 2!)
        const src_words = fast6WordsForK(full_k);
        const dst_words = fast6WordsForK(768);
        const src = try alloc.alloc(u32, n_rows * src_words);
        defer alloc.free(src);
        for (src) |*w| w.* = rng.int(u32);
        var scales_src: [n_rows]f32 = .{ 1.0, 2.0, 3.0, 4.0, 5.0 };
        var scales_dst: [n_rows]f32 = @splat(0);

        const dst_mem = try alloc.alloc(u32, n_rows * dst_words);
        defer alloc.free(dst_mem);
        @memset(dst_mem, 0xAAAA_AAAA);

        const res = try ShardedSlice(.fast6_g1, .k_cols).sliceBuffers(
            n_rows,
            full_k,
            768,
            1536,
            std.mem.sliceAsBytes(dst_mem),
            std.mem.sliceAsBytes(src),
            std.mem.sliceAsBytes(&scales_dst),
            std.mem.sliceAsBytes(&scales_src),
        );
        try t.expectEqual(KGrainOffset.fromElements(768), res.k_offset);
        try t.expectEqual(@as(u32, 6), res.k_offset.grains());
        try t.expectEqualSlices(f32, &scales_src, &scales_dst);

        // Strided read planner must produce BIT-IDENTICAL bytes to in-memory sliceColFast6G1!
        const dst_strided = try alloc.alloc(u8, n_rows * dst_words * 4);
        defer alloc.free(dst_strided);
        @memset(dst_strided, 0xCC);
        var spans: [2 * n_rows]StridedReadSpan = undefined;
        const planned = try planFast6G1Reads(1024, n_rows, full_k, 6, 12, &spans);
        try t.expectEqual(@as(usize, 2 * n_rows), planned.count);
        try t.expectEqual(res.k_offset, planned.k_offset);
        const src_bytes = std.mem.sliceAsBytes(src);
        for (spans[0..planned.count]) |sp| {
            const rel: usize = @intCast(sp.file_offset - 1024);
            @memcpy(dst_strided[sp.dst_offset..][0..sp.len], src_bytes[rel..][0..sp.len]);
        }
        try fillFast6G1TailZeros(dst_strided, n_rows, 6);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(dst_mem), dst_strided);
    }

    // 6. FAST8 N-slice (group-major scales slice cols) & K-slice (returns KGrainOffset, scales slice rows).
    {
        var w_src: [4 * 256]u8 = undefined;
        for (&w_src, 0..) |*b, i| b.* = @truncate(i *% 37 +% 3);
        var s_src: [2 * 4]u16 = .{ 10, 11, 12, 13, 20, 21, 22, 23 };

        var w_n: [2 * 256]u8 = undefined;
        var s_n: [2 * 2]u16 = undefined;
        _ = try ShardedSlice(.fast8, .n_rows).sliceBuffers(4, 256, 2, 4, &w_n, &w_src, std.mem.sliceAsBytes(&s_n), std.mem.sliceAsBytes(&s_src));
        try t.expectEqualSlices(u8, w_src[512..1024], &w_n);
        try t.expectEqualSlices(u16, &.{ 12, 13, 22, 23 }, &s_n);

        var w_k: [4 * 128]u8 = undefined;
        var s_k: [1 * 4]u16 = undefined;
        const rk = try ShardedSlice(.fast8, .k_cols).sliceBuffers(4, 256, 128, 256, &w_k, &w_src, std.mem.sliceAsBytes(&s_k), std.mem.sliceAsBytes(&s_src));
        try t.expectEqual(KGrainOffset.fromElements(128), rk.k_offset);
        try t.expectEqual(@as(u32, 1), rk.k_offset.grains());
        for (0..4) |r| try t.expectEqualSlices(u8, w_src[r * 256 + 128 ..][0..128], w_k[r * 128 ..][0..128]);
        try t.expectEqualSlices(u16, &.{ 20, 21, 22, 23 }, &s_k);

        // Strided col read planner matches sliceColContig bit-for-bit.
        var w_k_strided: [4 * 128]u8 = @splat(0xEE);
        var spans: [4]StridedReadSpan = undefined;
        const n_sp = try planColReads(4096, 1, 4, 256, 128, 256, &spans);
        try t.expectEqual(@as(usize, 4), n_sp);
        for (spans[0..n_sp]) |sp| {
            const rel: usize = @intCast(sp.file_offset - 4096);
            @memcpy(w_k_strided[sp.dst_offset..][0..sp.len], w_src[rel..][0..sp.len]);
        }
        try t.expectEqualSlices(u8, &w_k, &w_k_strided);
    }

    // 7. STQ PAIR1 group overlap + N-row slice.
    {
        try t.expectEqual(@as(?Pair1GroupOverlap, null), pair1GroupOverlap(0, 128, 256, 512));
        const ov = pair1GroupOverlap(200, 300, 256, 512).?;
        try t.expectEqual(@as(usize, 256), ov.global_lo);
        try t.expectEqual(@as(usize, 300), ov.global_hi);
        try t.expectEqual(@as(usize, 56), ov.local_row_lo);
        try t.expectEqual(@as(usize, 100), ov.local_row_hi);
        try t.expectEqual(@as(usize, 44), ov.count());
    }

    // 8. Alignment & mismatched optional scale guards reject invalid inputs cleanly.
    {
        var unaligned_src: [1 + 26 * 4]u8 align(4) = @splat(0);
        var aligned_dst: [26]u32 = @splat(0);
        try expectError(
            error.InvalidWeightShape,
            ShardedSlice(.fast6_g1, .k_cols).sliceBuffers(1, 128, 0, 128, std.mem.sliceAsBytes(&aligned_dst), unaligned_src[1..], null, null),
        );
        var w_src: [4 * 64]u8 = @splat(0);
        var w_dst: [4 * 32]u8 = @splat(0);
        var s_dst: [4]u8 = @splat(0);
        try expectError(
            error.InvalidWeightShape,
            ShardedSlice(.fp8_mxfp8, .k_cols).sliceBuffers(4, 64, 0, 32, &w_dst, &w_src, &s_dst, null),
        );
    }
}
