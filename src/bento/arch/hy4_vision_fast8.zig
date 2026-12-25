//! Bento `FAST8` (`I8-H128-B128H` `G=128`) encoder for Hy4.1-flash's ViT linear projections.
//!
//! Wire contract (matches `src/fast8_dense.zig` and `src/bento/arch/mistral5_lossless_pack.zig`):
//! - Weights `*.weight`: `I8` row-major `[N, K_pad]`, values in `[-127, 127]`, `K_pad = alignUp(K, 128)`,
//!   pre-rotated along `K` by `sm64_fwht128_v1` (reusing `src/bento/codecs/fast_dense.zig`).
//! - Scales `*.scales`: `F16` group-major `[K_pad / 128, N]`.
//! - Encodes all 6 linear projections in each `vit.layers.<L>.*` block:
//!   - `self_attn.{q,k,v,o}_proj.weight` (`[1152, 1152]`, exact `K % 128 == 0`)
//!   - `mlp.dense_h_to_4h.weight` (`[4304, 1152]`, exact `K % 128 == 0`)
//!   - `mlp.dense_4h_to_h.weight` (`[1152, 4304]`, right-zero-padded to `[1152, 4352]` = `34 * 128`)
//! - Leaves `vit.embeddings.*`, norms, biases, and `vit.perceive.*` convs/small tensors BF16.
const std = @import("std");
const fast_dense = @import("../codecs/fast_dense.zig");

pub const group_size: usize = 128;

pub const EncodedFast8 = struct {
    /// Row-major `I8 [rows, padded_cols]`, pre-rotated by `sm64_fwht128_v1`.
    codes: []i8,
    /// Group-major `F16 [padded_cols / 128, rows]`.
    scales: []f16,
    rows: usize,
    cols: usize,
    padded_cols: usize,

    pub fn groups(self: EncodedFast8) usize {
        return self.padded_cols / group_size;
    }

    pub fn deinit(self: *EncodedFast8, allocator: std.mem.Allocator) void {
        allocator.free(self.codes);
        allocator.free(self.scales);
        self.* = undefined;
    }
};

const weight_suffix = ".weight";
const scale_suffix = ".scales";

const vision_linear_leaves = [_][]const u8{
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.dense_h_to_4h",
    "mlp.dense_4h_to_h",
};

fn isVisionLinearStem(stem: []const u8) bool {
    const prefix = "vit.layers.";
    if (!std.mem.startsWith(u8, stem, prefix)) return false;
    const rest = stem[prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return false;
    const idx = rest[0..dot];
    if (idx.len == 0) return false;
    for (idx) |ch| if (ch < '0' or ch > '9') return false;
    const leaf = rest[dot + 1 ..];
    for (vision_linear_leaves) |want| {
        if (std.mem.eql(u8, leaf, want)) return true;
    }
    return false;
}

/// True for the 6 per-layer ViT linear weight tensors eligible for `FAST8` encoding.
pub fn isVisionLinearWeight(key: []const u8) bool {
    if (!std.mem.endsWith(u8, key, weight_suffix)) return false;
    return isVisionLinearStem(key[0 .. key.len - weight_suffix.len]);
}

/// True for the matching `.scales` companion key of a `FAST8`-encoded ViT linear weight.
pub fn isVisionLinearScale(key: []const u8) bool {
    if (!std.mem.endsWith(u8, key, scale_suffix)) return false;
    return isVisionLinearStem(key[0 .. key.len - scale_suffix.len]);
}

/// Rounds `k` up to the next multiple of `128` (`1152 -> 1152`, `4304 -> 4352`).
pub fn paddedCols(k: usize) usize {
    if (k == 0) return 0;
    const rem = k % group_size;
    return if (rem == 0) k else k + (group_size - rem);
}

/// Maps `foo.weight` -> `foo.scales` (matches `mistral5_lossless_pack.zig` / `hy4_vision.zig`).
pub fn scaleKey(allocator: std.mem.Allocator, weight_key: []const u8) ![]u8 {
    if (!std.mem.endsWith(u8, weight_key, weight_suffix)) return error.BadKey;
    const stem = weight_key[0 .. weight_key.len - weight_suffix.len];
    return std.mem.concat(allocator, u8, &.{ stem, scale_suffix });
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

/// Encodes a row-major BF16 weight matrix `[rows, cols]` into `FAST8` (`I8 [rows, K_pad]` +
/// `F16 [K_pad / 128, rows]`), right-zero-padding each row from `cols` to `paddedCols(cols)`
/// when `cols % 128 != 0`.
pub fn encodeBf16RowMajor(
    allocator: std.mem.Allocator,
    src_bf16_bytes: []const u8,
    rows: usize,
    cols: usize,
) !EncodedFast8 {
    if (rows == 0 or cols == 0) return error.BadShape;
    const elems = try std.math.mul(usize, rows, cols);
    const expected_bytes = try std.math.mul(usize, elems, 2);
    if (src_bf16_bytes.len != expected_bytes) return error.BadShape;

    const k_pad = paddedCols(cols);
    const num_groups = k_pad / group_size;
    const codes_len = try std.math.mul(usize, rows, k_pad);
    const scales_len = try std.math.mul(usize, num_groups, rows);

    const codes = try allocator.alloc(i8, codes_len);
    errdefer allocator.free(codes);
    const scales = try allocator.alloc(f16, scales_len);
    errdefer allocator.free(scales);

    const row_f32 = try allocator.alloc(f32, k_pad);
    defer allocator.free(row_f32);
    if (k_pad > cols) @memset(row_f32[cols..k_pad], 0.0);

    for (0..rows) |r| {
        const row_bytes = src_bf16_bytes[r * cols * 2 ..][0 .. cols * 2];
        for (0..cols) |c| {
            const v = bf16ToF32(std.mem.readInt(u16, row_bytes[c * 2 ..][0..2], .little));
            if (!std.math.isFinite(v)) return error.InvalidWeight;
            row_f32[c] = v;
        }
        try fast_dense.encodeFast8(
            row_f32,
            codes[r * k_pad ..][0..k_pad],
            scales[r..],
            rows,
        );
    }

    return .{
        .codes = codes,
        .scales = scales,
        .rows = rows,
        .cols = cols,
        .padded_cols = k_pad,
    };
}

fn dequantRowForTest(codes: []const i8, scales: []const f16, row: usize, rows: usize, k_pad: usize, out: []f32) void {
    const groups = k_pad / group_size;
    const inv_sqrt128: f32 = 0.08838834764831845;
    for (0..groups) |g| {
        const sc: f32 = @floatCast(scales[g * rows + row]);
        var blk: fast_dense.Block = undefined;
        for (0..group_size) |i| {
            blk[i] = @as(f32, @floatFromInt(codes[row * k_pad + g * group_size + i])) * sc;
        }
        fast_dense.fwht(&blk);
        for (0..group_size) |i| {
            const col = g * group_size + i;
            out[col] = blk[i] * inv_sqrt128 * fast_dense.sm64Sign(col);
        }
    }
}

fn f32ToBf16Bits(v: f32) u16 {
    const u: u32 = @bitCast(v);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% (0x7fff + lsb)) >> 16);
}

test "hy4_vision_fast8: key matching, paddedCols, and scaleKey" {
    const t = std.testing;
    try t.expect(isVisionLinearWeight("vit.layers.0.self_attn.q_proj.weight"));
    try t.expect(isVisionLinearWeight("vit.layers.12.self_attn.k_proj.weight"));
    try t.expect(isVisionLinearWeight("vit.layers.26.self_attn.v_proj.weight"));
    try t.expect(isVisionLinearWeight("vit.layers.3.self_attn.o_proj.weight"));
    try t.expect(isVisionLinearWeight("vit.layers.7.mlp.dense_h_to_4h.weight"));
    try t.expect(isVisionLinearWeight("vit.layers.26.mlp.dense_4h_to_h.weight"));
    try t.expect(isVisionLinearScale("vit.layers.0.mlp.dense_4h_to_h.scales"));

    const rejected = [_][]const u8{
        "vit.embeddings.patch_embedding.weight",
        "vit.embeddings.patch_embedding.bias",
        "vit.embeddings.position_embedding.weight",
        "vit.layers.0.input_layernorm.weight",
        "vit.layers.0.post_attention_layernorm.weight",
        "vit.layers.0.self_attn.q_proj.bias",
        "vit.layers.0.mlp.dense_h_to_4h.bias",
        "vit.layers.0.mlp.dense_4h_to_h.bias",
        "vit.perceive.norm.weight",
        "vit.perceive.proj.0.weight",
        "vit.perceive.proj.2.weight",
        "vit.perceive.image_newline",
        "vit.layers..self_attn.q_proj.weight",
        "vit.layers.x.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
    };
    for (rejected) |k| try t.expect(!isVisionLinearWeight(k));

    try t.expectEqual(@as(usize, 0), paddedCols(0));
    try t.expectEqual(@as(usize, 128), paddedCols(128));
    try t.expectEqual(@as(usize, 256), paddedCols(129));
    try t.expectEqual(@as(usize, 1152), paddedCols(1152));
    try t.expectEqual(@as(usize, 4352), paddedCols(4304));

    const sk = try scaleKey(t.allocator, "vit.layers.5.mlp.dense_4h_to_h.weight");
    defer t.allocator.free(sk);
    try t.expectEqualStrings("vit.layers.5.mlp.dense_4h_to_h.scales", sk);
    if (scaleKey(t.allocator, "vit.layers.5.mlp.dense_4h_to_h.bias")) |_| {
        return error.TestUnexpectedResult;
    } else |err| {
        try t.expectEqual(error.BadKey, err);
    }
}

test "hy4_vision_fast8: round-trip accuracy for exact K=1152 and padded K=4304->4352" {
    const t = std.testing;
    const a = t.allocator;
    var rng = std.Random.DefaultPrng.init(0x4879_4638);
    const r = rng.random();

    const Case = struct { rows: usize, cols: usize, want_pad: usize };
    for ([_]Case{
        .{ .rows = 8, .cols = 1152, .want_pad = 1152 },
        .{ .rows = 8, .cols = 4304, .want_pad = 4352 },
    }) |c| {
        const src_f32 = try a.alloc(f32, c.rows * c.cols);
        defer a.free(src_f32);
        const src_bytes = try a.alloc(u8, c.rows * c.cols * 2);
        defer a.free(src_bytes);
        for (src_f32, 0..) |*dst, i| {
            const raw = (r.float(f32) * 2.0 - 1.0) * 0.25;
            const bits = f32ToBf16Bits(raw);
            std.mem.writeInt(u16, src_bytes[i * 2 ..][0..2], bits, .little);
            dst.* = bf16ToF32(bits);
        }

        var enc = try encodeBf16RowMajor(a, src_bytes, c.rows, c.cols);
        defer enc.deinit(a);
        try t.expectEqual(c.rows, enc.rows);
        try t.expectEqual(c.cols, enc.cols);
        try t.expectEqual(c.want_pad, enc.padded_cols);
        try t.expectEqual(c.want_pad / 128, enc.groups());
        try t.expectEqual(c.rows * c.want_pad, enc.codes.len);
        try t.expectEqual((c.want_pad / 128) * c.rows, enc.scales.len);

        const rec = try a.alloc(f32, c.want_pad);
        defer a.free(rec);
        var err2: f64 = 0;
        var ref2: f64 = 0;
        var dot: f64 = 0;
        var rec2: f64 = 0;
        var max_err: f64 = 0;
        var max_tail_err: f64 = 0;
        for (0..c.rows) |row| {
            dequantRowForTest(enc.codes, enc.scales, row, c.rows, c.want_pad, rec);
            for (0..c.cols) |col| {
                const want: f64 = src_f32[row * c.cols + col];
                const got: f64 = rec[col];
                const d = got - want;
                err2 += d * d;
                ref2 += want * want;
                rec2 += got * got;
                dot += got * want;
                max_err = @max(max_err, @abs(d));
            }
            for (c.cols..c.want_pad) |col| {
                max_tail_err = @max(max_tail_err, @abs(@as(f64, rec[col])));
            }
        }
        const rel_l2 = @sqrt(err2 / ref2);
        const cosine = dot / @sqrt(ref2 * rec2);
        try t.expect(rel_l2 < 0.015);
        try t.expect(cosine > 0.9999);
        try t.expect(max_err < 0.01);
        if (c.want_pad > c.cols) try t.expect(max_tail_err < 0.01);
    }
}
