const std = @import("std");
const format = @import("sushi_trellis").format;
const st = @import("safetensors.zig");
const expectError = @import("test_expect.zig").expectError;

pub const Arch = enum {
    qwen4_exp,
    deepseek_v41,
    mistral5,
    hy_v4_flash,

    pub fn defaultTrunkBits(self: Arch) u32 {
        return switch (self) {
            .qwen4_exp => 8,
            .deepseek_v41 => 4,
            .mistral5, .hy_v4_flash => 6,
        };
    }

    pub fn defaultTrunkGroup(self: Arch) u32 {
        return switch (self) {
            .qwen4_exp => 64,
            .deepseek_v41, .mistral5, .hy_v4_flash => 128,
        };
    }
};

pub const ProjRole = enum(u8) {
    gate = 0,
    up = 1,
    down = 2,

    pub fn suffix(self: ProjRole) []const u8 {
        return switch (self) {
            .gate => "gate_proj",
            .up => "up_proj",
            .down => "down_proj",
        };
    }

    pub fn shortName(self: ProjRole) []const u8 {
        return switch (self) {
            .gate => "gate",
            .up => "up",
            .down => "down",
        };
    }
};

pub const TrunkAction = union(enum) {
    retain_source,
    retain_plus_one,
    retain_conv_last,
    retain_channels_last,
    affine: struct { bits: u32, group_size: u32, override_in_config: bool },
};

pub const AffineTriple = struct {
    weight: []u32,
    scales: []u16,
    biases: []u16,
    rows: usize,
    w_cols: usize,
    s_cols: usize,

    pub fn deinit(self: *AffineTriple, allocator: std.mem.Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.scales);
        allocator.free(self.biases);
    }
};

pub fn identifyConfigJson(allocator: std.mem.Allocator, raw_json: []const u8) !Arch {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, raw_json, .{}) catch return error.UnknownSourceFormat;
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnknownSourceFormat;
    const root = parsed.value.object;
    const mt_val = root.get("model_type") orelse blk: {
        if (root.get("text_config")) |tc| {
            if (tc == .object) if (tc.object.get("model_type")) |v| break :blk v;
        }
        return error.UnknownSourceFormat;
    };
    if (mt_val != .string) return error.UnknownSourceFormat;
    const mt = mt_val.string;
    if (std.mem.eql(u8, mt, "qwen4_exp") or std.mem.eql(u8, mt, "qwen4_exp_text") or
        std.mem.eql(u8, mt, "qwen4_moe") or std.mem.eql(u8, mt, "qwen4_moe_text")) return .qwen4_exp;
    if (std.mem.eql(u8, mt, "deepseek_v41")) return .deepseek_v41;
    if (std.mem.eql(u8, mt, "hy_v4_flash")) return .hy_v4_flash;
    return error.ArchitectureUnsupported;
}

pub fn identifySourceDir(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !Arch {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".gguf")) return error.ModelFormatUnsupported;
    }
    if (dir.readFileAlloc(io, "config.json", allocator, .limited(16 << 20))) |cfg| {
        defer allocator.free(cfg);
        return identifyConfigJson(allocator, cfg) catch |err| switch (err) {
            error.UnknownSourceFormat => identifyNativeParams(allocator, io, dir),
            else => err,
        };
    } else |err| if (err != error.FileNotFound) return err;
    return identifyNativeParams(allocator, io, dir);
}

fn identifyNativeParams(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !Arch {
    const raw = dir.readFileAlloc(io, "params.json", allocator, .limited(16 << 20)) catch |err| switch (err) {
        error.FileNotFound => return error.UnknownSourceFormat,
        else => return err,
    };
    defer allocator.free(raw);
    const Params = struct { hybrid_layer_pattern: []const u8, n_layers: usize };
    const parsed = std.json.parseFromSlice(Params, allocator, raw, .{ .ignore_unknown_fields = true }) catch |err|
        return if (err == error.OutOfMemory) err else error.UnknownSourceFormat;
    defer parsed.deinit();
    if (parsed.value.hybrid_layer_pattern.len == 0 or parsed.value.n_layers == 0) return error.UnknownSourceFormat;
    return .mistral5;
}

const Bf16U16x8 = @Vector(8, u16);
const Bf16U32x8 = @Vector(8, u32);
const Bf16F32x8 = @Vector(8, f32);
const Bf16U16x16 = @Vector(16, u16);
const F32x4 = @Vector(4, f32);
const U32x4 = @Vector(4, u32);
const U16x4 = @Vector(4, u16);

/// Returns true iff every BF16 bit pattern in `raw` is finite (exponent != 0xFF).
pub fn isBf16SliceFinite(raw: []const u16) bool {
    const exp_mask: Bf16U16x16 = @splat(0x7F80);
    var bad: @Vector(16, u1) = @splat(0);
    var i: usize = 0;
    while (i + 16 <= raw.len) : (i += 16) {
        const v: Bf16U16x16 = raw[i..][0..16].*;
        bad |= @as(@Vector(16, u1), @bitCast((v & exp_mask) == exp_mask));
    }
    if (@reduce(.Or, bad) != 0) return false;
    while (i < raw.len) : (i += 1) {
        if ((raw[i] & 0x7F80) == 0x7F80) return false;
    }
    return true;
}

pub fn decodeBf16ToF32(raw_u16: []const u16, out: []f32) !void {
    if (raw_u16.len == 0) return error.EmptyTensor;
    if (out.len != raw_u16.len) return error.ShapeMismatch;
    const exp_mask: Bf16U16x8 = @splat(0x7F80);
    const shift16: @Vector(8, u5) = @splat(16);
    var bad: @Vector(8, u1) = @splat(0);
    var i: usize = 0;
    while (i + 8 <= raw_u16.len) : (i += 8) {
        const w: Bf16U16x8 = raw_u16[i..][0..8].*;
        bad |= @as(@Vector(8, u1), @bitCast((w & exp_mask) == exp_mask));
        const wide: Bf16U32x8 = @as(Bf16U32x8, w) << shift16;
        out[i..][0..8].* = @as(Bf16F32x8, @bitCast(wide));
    }
    if (@reduce(.Or, bad) != 0) return error.NonFiniteSourceWeight;
    while (i < raw_u16.len) : (i += 1) {
        const w = raw_u16[i];
        if ((w & 0x7F80) == 0x7F80) return error.NonFiniteSourceWeight;
        out[i] = @bitCast(@as(u32, w) << 16);
    }
}

/// 4x4 in-register NEON transpose of four 4-lane f32 rows into four 4-lane columns.
pub inline fn transpose4x4F32(r0: F32x4, r1: F32x4, r2: F32x4, r3: F32x4) [4]F32x4 {
    const a0 = @shuffle(f32, r0, r1, [4]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1) });
    const a1 = @shuffle(f32, r0, r1, [4]i32{ 2, ~@as(i32, 2), 3, ~@as(i32, 3) });
    const b0 = @shuffle(f32, r2, r3, [4]i32{ 0, ~@as(i32, 0), 1, ~@as(i32, 1) });
    const b1 = @shuffle(f32, r2, r3, [4]i32{ 2, ~@as(i32, 2), 3, ~@as(i32, 3) });
    return .{
        @shuffle(f32, a0, b0, [4]i32{ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }),
        @shuffle(f32, a0, b0, [4]i32{ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }),
        @shuffle(f32, a1, b1, [4]i32{ 0, 1, ~@as(i32, 0), ~@as(i32, 1) }),
        @shuffle(f32, a1, b1, [4]i32{ 2, 3, ~@as(i32, 2), ~@as(i32, 3) }),
    };
}

pub fn publicFromBf16(raw_u16: []const u16, out_rows: usize, in_cols: usize, out_public: []f32) !void {
    if (out_rows == 0 or in_cols == 0) return error.EmptyTensor;
    const total = std.math.mul(usize, out_rows, in_cols) catch return error.ShapeMismatch;
    if (raw_u16.len != total or out_public.len != total) return error.ShapeMismatch;
    // Square 32x32 tiles with 4x4 NEON transpose kernels keep both row loads and transposed stores contiguous.
    const tile = 32;
    const exp_mask: U16x4 = @splat(0x7F80);
    const shift16: @Vector(4, u5) = @splat(16);
    var bad: @Vector(4, u1) = @splat(0);
    var r0: usize = 0;
    while (r0 < out_rows) : (r0 += tile) {
        const r1 = @min(r0 + tile, out_rows);
        var c0: usize = 0;
        while (c0 < in_cols) : (c0 += tile) {
            const c1 = @min(c0 + tile, in_cols);
            var r = r0;
            while (r + 4 <= r1) : (r += 4) {
                var c = c0;
                while (c + 4 <= c1) : (c += 4) {
                    const w0: U16x4 = raw_u16[(r + 0) * in_cols + c ..][0..4].*;
                    const w1: U16x4 = raw_u16[(r + 1) * in_cols + c ..][0..4].*;
                    const w2: U16x4 = raw_u16[(r + 2) * in_cols + c ..][0..4].*;
                    const w3: U16x4 = raw_u16[(r + 3) * in_cols + c ..][0..4].*;
                    bad |= @as(@Vector(4, u1), @bitCast((w0 & exp_mask) == exp_mask)) |
                        @as(@Vector(4, u1), @bitCast((w1 & exp_mask) == exp_mask)) |
                        @as(@Vector(4, u1), @bitCast((w2 & exp_mask) == exp_mask)) |
                        @as(@Vector(4, u1), @bitCast((w3 & exp_mask) == exp_mask));
                    const f0: F32x4 = @bitCast(@as(U32x4, w0) << shift16);
                    const f1: F32x4 = @bitCast(@as(U32x4, w1) << shift16);
                    const f2: F32x4 = @bitCast(@as(U32x4, w2) << shift16);
                    const f3: F32x4 = @bitCast(@as(U32x4, w3) << shift16);
                    const cols = transpose4x4F32(f0, f1, f2, f3);
                    out_public[(c + 0) * out_rows + r ..][0..4].* = cols[0];
                    out_public[(c + 1) * out_rows + r ..][0..4].* = cols[1];
                    out_public[(c + 2) * out_rows + r ..][0..4].* = cols[2];
                    out_public[(c + 3) * out_rows + r ..][0..4].* = cols[3];
                }
                while (c < c1) : (c += 1) {
                    for (0..4) |dr| {
                        const w = raw_u16[(r + dr) * in_cols + c];
                        if ((w & 0x7F80) == 0x7F80) return error.NonFiniteSourceWeight;
                        out_public[c * out_rows + r + dr] = @bitCast(@as(u32, w) << 16);
                    }
                }
            }
            while (r < r1) : (r += 1) {
                for (c0..c1) |c| {
                    const w = raw_u16[r * in_cols + c];
                    if ((w & 0x7F80) == 0x7F80) return error.NonFiniteSourceWeight;
                    out_public[c * out_rows + r] = @bitCast(@as(u32, w) << 16);
                }
            }
        }
    }
    if (@reduce(.Or, bad) != 0) return error.NonFiniteSourceWeight;
}

pub fn decodeFp8E4m3Byte(b: u8) !f32 {
    if ((b & 0x7F) == 0x7F) return error.NonFiniteSourceWeight;
    const h_bits: u16 = (@as(u16, b & 0x7F) << 7) | (@as(u16, b & 0x80) << 8);
    return format.f16BitsToF32(h_bits) * 256.0;
}

const e2m1_mag = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
const e2m1_lut = [16]f32{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

pub fn e2m1Value(nibble: u4) f32 {
    const mag = e2m1_mag[nibble & 7];
    return if ((nibble & 8) != 0) -mag else mag;
}

pub fn e8m0Value(code: u8) !f32 {
    if (code == 0) return 0.0;
    if (code == 255) return error.NonFiniteSourceWeight;
    return @bitCast(@as(u32, code) << 23);
}

inline fn decodeMxfp4Block32(bytes16: *const [16]u8, sc: f32, out32: *[32]f32, bad: *@Vector(8, u1)) void {
    const exp_mask: Bf16U32x8 = @splat(0x7F80_0000);
    const sc_v: Bf16F32x8 = @splat(sc);
    inline for (0..4) |g| {
        const b0 = bytes16[g * 4 + 0];
        const b1 = bytes16[g * 4 + 1];
        const b2 = bytes16[g * 4 + 2];
        const b3 = bytes16[g * 4 + 3];
        const raw: Bf16F32x8 = .{
            e2m1_lut[b0 & 0x0F], e2m1_lut[b0 >> 4],
            e2m1_lut[b1 & 0x0F], e2m1_lut[b1 >> 4],
            e2m1_lut[b2 & 0x0F], e2m1_lut[b2 >> 4],
            e2m1_lut[b3 & 0x0F], e2m1_lut[b3 >> 4],
        };
        const scaled = raw * sc_v;
        bad.* |= @as(@Vector(8, u1), @bitCast((@as(Bf16U32x8, @bitCast(scaled)) & exp_mask) == exp_mask));
        out32[g * 8 ..][0..8].* = scaled;
    }
}

pub fn publicFromMxfp4(weight: []const u8, scale: []const u8, out_rows: usize, in_cols: usize, out_public: []f32) !void {
    if (out_rows == 0 or in_cols == 0) return error.EmptyTensor;
    if (in_cols % 32 != 0) return error.GeometryUnsupported;
    const half_cols = in_cols / 2;
    const scale_cols = in_cols / 32;
    if (weight.len != out_rows * half_cols or scale.len != out_rows * scale_cols or out_public.len != in_cols * out_rows) {
        return error.ShapeMismatch;
    }
    var bad: @Vector(8, u1) = @splat(0);
    var r: usize = 0;
    while (r + 4 <= out_rows) : (r += 4) {
        for (0..scale_cols) |sb| {
            var blk: [4][32]f32 = undefined;
            inline for (0..4) |dr| {
                const sc = try e8m0Value(scale[(r + dr) * scale_cols + sb]);
                decodeMxfp4Block32(weight[(r + dr) * half_cols + sb * 16 ..][0..16], sc, &blk[dr], &bad);
            }
            const c_base = sb * 32;
            var k: usize = 0;
            while (k < 32) : (k += 4) {
                const cols = transpose4x4F32(
                    blk[0][k..][0..4].*,
                    blk[1][k..][0..4].*,
                    blk[2][k..][0..4].*,
                    blk[3][k..][0..4].*,
                );
                out_public[(c_base + k + 0) * out_rows + r ..][0..4].* = cols[0];
                out_public[(c_base + k + 1) * out_rows + r ..][0..4].* = cols[1];
                out_public[(c_base + k + 2) * out_rows + r ..][0..4].* = cols[2];
                out_public[(c_base + k + 3) * out_rows + r ..][0..4].* = cols[3];
            }
        }
    }
    while (r < out_rows) : (r += 1) {
        const w_row = weight[r * half_cols ..][0..half_cols];
        const s_row = scale[r * scale_cols ..][0..scale_cols];
        for (0..scale_cols) |sb| {
            const sc = try e8m0Value(s_row[sb]);
            var tmp: [32]f32 = undefined;
            decodeMxfp4Block32(w_row[sb * 16 ..][0..16], sc, &tmp, &bad);
            const c_base = sb * 32;
            for (0..32) |k| out_public[(c_base + k) * out_rows + r] = tmp[k];
        }
    }
    if (@reduce(.Or, bad) != 0) return error.NonFiniteSourceWeight;
}

/// Direct cache-tiled MXFP4 -> BF16 public `[in_cols, out_rows]` (bit-exact for e2m1 + e8m0, 2x less RAM traffic).
pub fn publicFromMxfp4Bf16(weight: []const u8, scale: []const u8, out_rows: usize, in_cols: usize, out_bf16: []u16) !void {
    if (out_rows == 0 or in_cols == 0) return error.EmptyTensor;
    if (in_cols % 32 != 0) return error.GeometryUnsupported;
    const half_cols = in_cols / 2;
    const scale_cols = in_cols / 32;
    if (weight.len != out_rows * half_cols or scale.len != out_rows * scale_cols or out_bf16.len != in_cols * out_rows) {
        return error.ShapeMismatch;
    }
    var bad: @Vector(8, u1) = @splat(0);
    var buf: [32][32]u16 = undefined;
    var r0: usize = 0;
    while (r0 < out_rows) : (r0 += 32) {
        const nr = @min(32, out_rows - r0);
        for (0..scale_cols) |sb| {
            for (0..nr) |dr| {
                const r = r0 + dr;
                const sc = try e8m0Value(scale[r * scale_cols + sb]);
                var tmp: [32]f32 = undefined;
                decodeMxfp4Block32(weight[r * half_cols + sb * 16 ..][0..16], sc, &tmp, &bad);
                for (0..32) |dc| buf[dc][dr] = @truncate(@as(u32, @bitCast(tmp[dc])) >> 16);
            }
            const c_base = sb * 32;
            for (0..32) |dc| {
                @memcpy(out_bf16[(c_base + dc) * out_rows + r0 ..][0..nr], buf[dc][0..nr]);
            }
        }
    }
    if (@reduce(.Or, bad) != 0) return error.NonFiniteSourceWeight;
}

fn qwenIsVisual(key: []const u8) bool {
    return std.mem.startsWith(u8, key, "model.visual.") or std.mem.startsWith(u8, key, "vision_tower.");
}

fn qwenRetainedAction(key: []const u8, dtype: []const u8, shape: []const usize) ?TrunkAction {
    if (!std.mem.eql(u8, dtype, "BF16")) return null;
    if (shape.len == 1 and std.mem.endsWith(u8, key, ".weight") and !qwenIsVisual(key) and !std.mem.endsWith(u8, key, ".linear_attn.norm.weight")) {
        const stem = key[0 .. key.len - ".weight".len];
        const leaf = stem[(std.mem.lastIndexOfScalar(u8, stem, '.') orelse 0)..];
        if (std.mem.indexOf(u8, leaf, "norm") != null) return .retain_plus_one;
    }
    if (shape.len == 3 and shape[1] == 1 and std.mem.endsWith(u8, key, ".conv1d.weight")) return .retain_conv_last;
    if (shape.len == 5 and std.mem.endsWith(u8, key, "patch_embed.proj.weight")) return .retain_channels_last;
    return null;
}

pub fn trunkSpecForTensor(arch: Arch, key: []const u8, dtype: []const u8, shape: []const usize, trunk_bits: u32, trunk_group: u32) TrunkAction {
    if (arch == .qwen4_exp) if (qwenRetainedAction(key, dtype, shape)) |action| return action;
    if (!std.mem.eql(u8, dtype, "BF16") or shape.len != 2 or !std.mem.endsWith(u8, key, ".weight")) {
        return .retain_source;
    }
    switch (arch) {
        .qwen4_exp => {
            if (std.mem.startsWith(u8, key, "model.visual.") or
                std.mem.startsWith(u8, key, "vision_tower.") or
                std.mem.endsWith(u8, key, ".block_inject_weight.weight") or
                std.mem.endsWith(u8, key, ".mlp.gate.weight") or
                std.mem.endsWith(u8, key, ".mlp.shared_expert_gate.weight") or
                shape[0] < 32 or shape[1] % 64 != 0)
            {
                return .retain_source;
            }
            if (std.mem.endsWith(u8, key, ".embed_tokens.weight")) {
                return .{ .affine = .{ .bits = trunk_bits, .group_size = 64, .override_in_config = trunk_group != 64 } };
            }
            const gs: u32 = if (shape[1] % trunk_group == 0) trunk_group else 64;
            return .{ .affine = .{ .bits = trunk_bits, .group_size = gs, .override_in_config = gs != trunk_group } };
        },
        .deepseek_v41, .mistral5, .hy_v4_flash => return .retain_source,
    }
}

pub const TensorLoc = struct {
    shard_idx: usize,
    data_start: u64,
    start: u64,
    end: u64,
    dtype: []u8,
    shape: []usize,
};

fn isSafeRelativePath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/') return false;
    if (std.mem.indexOfAny(u8, path, "\\\x00") != null) return false;
    var segs = std.mem.splitScalar(u8, path, '/');
    while (segs.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

pub const SafetensorsSource = struct {
    allocator: std.mem.Allocator,
    root_path: []u8,
    shards: [][]u8,
    tensors: std.StringHashMap(TensorLoc),

    pub fn open(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !SafetensorsSource {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path_len = try dir.realPath(io, &path_buf);
        const root_path = try allocator.dupe(u8, path_buf[0..path_len]);
        errdefer allocator.free(root_path);

        var shard_names = std.ArrayList([]u8).empty;
        errdefer {
            for (shard_names.items) |s| allocator.free(s);
            shard_names.deinit(allocator);
        }

        if (dir.readFileAlloc(io, "model.safetensors.index.json", allocator, .limited(32 * 1024 * 1024))) |idx_raw| {
            defer allocator.free(idx_raw);
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_raw, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.BadSafetensorsIndex;
            const wm = parsed.value.object.get("weight_map") orelse return error.BadSafetensorsIndex;
            if (wm != .object) return error.BadSafetensorsIndex;
            var seen = std.StringHashMap(void).init(allocator);
            defer seen.deinit();
            var it = wm.object.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.* != .string) return error.BadSafetensorsIndex;
                const fname = e.value_ptr.*.string;
                if (!isSafeRelativePath(fname)) return error.BadSafetensorsIndex;
                if (!seen.contains(fname)) {
                    try shard_names.ensureUnusedCapacity(allocator, 1);
                    const dup = try allocator.dupe(u8, fname);
                    errdefer allocator.free(dup);
                    try seen.put(dup, {});
                    shard_names.appendAssumeCapacity(dup);
                }
            }
        } else |_| {
            try shard_names.ensureUnusedCapacity(allocator, 1);
            shard_names.appendAssumeCapacity(try allocator.dupe(u8, "model.safetensors"));
        }

        var tensors = std.StringHashMap(TensorLoc).init(allocator);
        errdefer {
            var it = tensors.iterator();
            while (it.next()) |e| {
                allocator.free(e.key_ptr.*);
                allocator.free(e.value_ptr.dtype);
                allocator.free(e.value_ptr.shape);
            }
            tensors.deinit();
        }

        for (shard_names.items, 0..) |fname, s_idx| {
            const full = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ root_path, fname }, 0);
            defer allocator.free(full);
            const fd = std.c.open(full.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
            if (fd < 0) return error.SourceOpenFailed;
            defer _ = std.c.close(fd);

            var len_buf: [8]u8 = undefined;
            try preadAll(fd, &len_buf, 0);
            const hdr_len = std.mem.readInt(u64, &len_buf, .little);
            if (hdr_len > 64 * 1024 * 1024) return error.BadSafetensorsHeader;
            const hdr = try allocator.alloc(u8, hdr_len);
            defer allocator.free(hdr);
            try preadAll(fd, hdr, 8);
            const parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.BadSafetensorsHeader;
            var it = parsed.value.object.iterator();
            while (it.next()) |entry| {
                if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
                if (tensors.contains(entry.key_ptr.*)) continue;
                if (entry.value_ptr.* != .object) return error.BadSafetensorsHeader;
                const obj = entry.value_ptr.*.object;
                const dt = obj.get("dtype") orelse return error.BadSafetensorsHeader;
                const sh = obj.get("shape") orelse return error.BadSafetensorsHeader;
                const offs = obj.get("data_offsets") orelse return error.BadSafetensorsHeader;
                if (dt != .string or sh != .array or offs != .array or offs.array.items.len != 2) return error.BadSafetensorsHeader;
                const shape = try allocator.alloc(usize, sh.array.items.len);
                errdefer allocator.free(shape);
                for (sh.array.items, 0..) |d, i| {
                    if (d != .integer or d.integer < 0) return error.BadSafetensorsHeader;
                    shape[i] = @intCast(d.integer);
                }
                const lo = offs.array.items[0];
                const hi = offs.array.items[1];
                if (lo != .integer or hi != .integer) return error.BadSafetensorsHeader;
                const start = std.math.cast(u64, lo.integer) orelse return error.BadSafetensorsHeader;
                const end = std.math.cast(u64, hi.integer) orelse return error.BadSafetensorsHeader;
                if (end < start) return error.BadSafetensorsHeader;
                const data_start = std.math.add(u64, 8, hdr_len) catch return error.BadSafetensorsHeader;
                _ = std.math.add(u64, data_start, end) catch return error.BadSafetensorsHeader;
                try tensors.ensureUnusedCapacity(1);
                const key = try allocator.dupe(u8, entry.key_ptr.*);
                errdefer allocator.free(key);
                tensors.putAssumeCapacity(key, .{
                    .shard_idx = s_idx,
                    .data_start = data_start,
                    .start = start,
                    .end = end,
                    .dtype = try allocator.dupe(u8, dt.string),
                    .shape = shape,
                });
            }
        }
        return .{
            .allocator = allocator,
            .root_path = root_path,
            .shards = try shard_names.toOwnedSlice(allocator),
            .tensors = tensors,
        };
    }

    pub fn deinit(self: *SafetensorsSource) void {
        var it = self.tensors.iterator();
        while (it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            self.allocator.free(e.value_ptr.dtype);
            self.allocator.free(e.value_ptr.shape);
        }
        self.tensors.deinit();
        for (self.shards) |s| self.allocator.free(s);
        self.allocator.free(self.shards);
        self.allocator.free(self.root_path);
    }

    pub fn readRange(self: *const SafetensorsSource, loc: TensorLoc, rel_offset: u64, dst: []u8) !void {
        if (loc.end < loc.start) return error.TruncatedSafetensors;
        const end_rel = std.math.add(u64, rel_offset, dst.len) catch return error.TruncatedSafetensors;
        if (end_rel > loc.end - loc.start) return error.TruncatedSafetensors;
        const base_off = std.math.add(u64, loc.data_start, loc.start) catch return error.TruncatedSafetensors;
        const file_off = std.math.add(u64, base_off, rel_offset) catch return error.TruncatedSafetensors;
        var path_buf: [std.fs.max_path_bytes + 1]u8 = undefined;
        const s = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ self.root_path, self.shards[loc.shard_idx] });
        path_buf[s.len] = 0;
        const fd = std.c.open(path_buf[0..s.len :0].ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.SourceOpenFailed;
        defer _ = std.c.close(fd);
        try preadAll(fd, dst, file_off);
    }

    /// Streams one routed expert's public weight `[in_dim, out_dim]` in f32 without loading the whole shard.
    pub fn readExpertPublic(
        self: *const SafetensorsSource,
        allocator: std.mem.Allocator,
        arch: Arch,
        layer: u32,
        mtp: bool,
        role: ProjRole,
        expert: usize,
        in_dim: usize,
        out_dim: usize,
        dst_public: []f32,
    ) !void {
        const elems = std.math.mul(usize, in_dim, out_dim) catch return error.ShapeMismatch;
        if (dst_public.len != elems) return error.ShapeMismatch;
        var key_buf: [192]u8 = undefined;
        switch (arch) {
            .qwen4_exp => {
                const pfx = if (mtp) "mtp.layers" else "model.language_model.layers";
                const leaf = if (role == .down) "down_proj" else "gate_up_proj";
                const key = try std.fmt.bufPrint(&key_buf, "{s}.{d}.mlp.experts.{s}", .{ pfx, layer, leaf });
                const loc = self.tensors.get(key) orelse return error.MissingTensor;
                if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 3) return error.UnknownDtype;
                const exp_rows: usize = if (role == .down) out_dim else std.math.mul(usize, out_dim, 2) catch return error.BadShape;
                if (expert >= loc.shape[0] or loc.shape[1] != exp_rows or loc.shape[2] != in_dim) return error.BadShape;
                const row_offset: usize = if (role == .up) out_dim else 0;
                const exp_base = std.math.mul(usize, expert, exp_rows) catch return error.BadShape;
                const total_rows = std.math.add(usize, exp_base, row_offset) catch return error.BadShape;
                const byte_elems = std.math.mul(usize, total_rows, in_dim) catch return error.BadShape;
                const byte_off_usize = std.math.mul(usize, byte_elems, 2) catch return error.BadShape;
                const byte_offset: u64 = std.math.cast(u64, byte_off_usize) orelse return error.BadShape;
                const raw_u16 = try allocator.alloc(u16, elems);
                defer allocator.free(raw_u16);
                try self.readRange(loc, byte_offset, std.mem.sliceAsBytes(raw_u16));
                try publicFromBf16(raw_u16, out_dim, in_dim, dst_public);
            },
            .hy_v4_flash => {
                // Hy4.1-flash fused BF16 banks: `gate_up_proj` [E, 2I, L] (gate 0..I, up I..2I), `down_proj` [E, L, I].
                if (mtp) return error.ArchitectureUnsupported;
                const leaf = if (role == .down) "down_proj" else "gate_up_proj";
                const key = try std.fmt.bufPrint(&key_buf, "model.layers.{d}.mlp.experts.{s}", .{ layer, leaf });
                const loc = self.tensors.get(key) orelse return error.MissingTensor;
                if (!std.mem.eql(u8, loc.dtype, "BF16") or loc.shape.len != 3) return error.UnknownDtype;
                const exp_rows: usize = if (role == .down) out_dim else std.math.mul(usize, out_dim, 2) catch return error.BadShape;
                if (expert >= loc.shape[0] or loc.shape[1] != exp_rows or loc.shape[2] != in_dim) return error.BadShape;
                const row_offset: usize = if (role == .up) out_dim else 0;
                const exp_base = std.math.mul(usize, expert, exp_rows) catch return error.BadShape;
                const total_rows = std.math.add(usize, exp_base, row_offset) catch return error.BadShape;
                const byte_elems = std.math.mul(usize, total_rows, in_dim) catch return error.BadShape;
                const byte_off_usize = std.math.mul(usize, byte_elems, 2) catch return error.BadShape;
                const byte_offset: u64 = std.math.cast(u64, byte_off_usize) orelse return error.BadShape;
                const raw_u16 = try allocator.alloc(u16, elems);
                defer allocator.free(raw_u16);
                try self.readRange(loc, byte_offset, std.mem.sliceAsBytes(raw_u16));
                try publicFromBf16(raw_u16, out_dim, in_dim, dst_public);
            },
            .mistral5 => return error.ArchitectureUnsupported,
            .deepseek_v41 => {
                // `mtp` reads DSpark stage `layer`'s experts.
                var skey_buf: [192]u8 = undefined;
                const name = switch (role) {
                    .gate => "w1",
                    .up => "w3",
                    .down => "w2",
                };
                const pfx = if (mtp) "mtp" else "layers";
                const wkey = try std.fmt.bufPrint(&key_buf, "{s}.{d}.ffn.experts.{d}.{s}.weight", .{ pfx, layer, expert, name });
                const skey = try std.fmt.bufPrint(&skey_buf, "{s}.{d}.ffn.experts.{d}.{s}.scale", .{ pfx, layer, expert, name });
                try self.readMxfp4Public(allocator, wkey, "I8", skey, "F8_E8M0", out_dim, in_dim, dst_public);
            },
        }
    }

    /// Direct MXFP4 -> BF16 public `[in_dim, out_dim]` for DeepSeek-V4.1 experts (skips f32 intermediate).
    pub fn readExpertPublicBf16(
        self: *const SafetensorsSource,
        allocator: std.mem.Allocator,
        layer: u32,
        mtp: bool,
        role: ProjRole,
        expert: usize,
        in_dim: usize,
        out_dim: usize,
        dst_bf16: []u16,
    ) !void {
        const elems = std.math.mul(usize, in_dim, out_dim) catch return error.ShapeMismatch;
        if (dst_bf16.len != elems) return error.ShapeMismatch;
        if (in_dim == 0 or in_dim % 32 != 0) return error.BadShape;
        var key_buf: [192]u8 = undefined;
        var skey_buf: [192]u8 = undefined;
        const name = switch (role) {
            .gate => "w1",
            .up => "w3",
            .down => "w2",
        };
        const pfx = if (mtp) "mtp" else "layers";
        const wkey = try std.fmt.bufPrint(&key_buf, "{s}.{d}.ffn.experts.{d}.{s}.weight", .{ pfx, layer, expert, name });
        const skey = try std.fmt.bufPrint(&skey_buf, "{s}.{d}.ffn.experts.{d}.{s}.scale", .{ pfx, layer, expert, name });
        const wloc = self.tensors.get(wkey) orelse return error.MissingTensor;
        const sloc = self.tensors.get(skey) orelse return error.MissingTensor;
        if (!std.mem.eql(u8, wloc.dtype, "I8") or !std.mem.eql(u8, sloc.dtype, "F8_E8M0")) return error.UnknownDtype;
        if (wloc.shape.len != 2 or sloc.shape.len != 2) return error.BadShape;
        if (wloc.shape[0] != out_dim or wloc.shape[1] != in_dim / 2 or sloc.shape[0] != out_dim or sloc.shape[1] != in_dim / 32) return error.BadShape;
        const w_len = std.math.mul(usize, out_dim, in_dim / 2) catch return error.BadShape;
        const s_len = std.math.mul(usize, out_dim, in_dim / 32) catch return error.BadShape;
        const w_bytes = try allocator.alloc(u8, w_len);
        defer allocator.free(w_bytes);
        const s_bytes = try allocator.alloc(u8, s_len);
        defer allocator.free(s_bytes);
        try self.readRange(wloc, 0, w_bytes);
        try self.readRange(sloc, 0, s_bytes);
        try publicFromMxfp4Bf16(w_bytes, s_bytes, out_dim, in_dim, dst_bf16);
    }

    /// A dense linear `<base>.weight` `[out, in]` as the public `[in, out]` f32: BF16, or F8_E4M3 codes with one
    /// F8_E8M0 scale per square block (the block from the scale's shape: DeepSeek-V4.1's are 32 x 32).
    pub fn readLinearPublic(self: *const SafetensorsSource, allocator: std.mem.Allocator, base: []const u8, out_dim: usize, in_dim: usize, dst_public: []f32) !void {
        const elems = std.math.mul(usize, in_dim, out_dim) catch return error.ShapeMismatch;
        if (dst_public.len != elems) return error.ShapeMismatch;
        var key_buf: [192]u8 = undefined;
        const wloc = self.tensors.get(try std.fmt.bufPrint(&key_buf, "{s}.weight", .{base})) orelse return error.MissingTensor;
        if (wloc.shape.len != 2 or wloc.shape[0] != out_dim or wloc.shape[1] != in_dim) return error.BadShape;
        if (std.mem.eql(u8, wloc.dtype, "BF16")) {
            const raw = try allocator.alloc(u16, elems);
            defer allocator.free(raw);
            try self.readRange(wloc, 0, std.mem.sliceAsBytes(raw));
            return publicFromBf16(raw, out_dim, in_dim, dst_public);
        }
        if (!std.mem.eql(u8, wloc.dtype, "F8_E4M3")) return error.UnknownDtype;
        const sloc = self.tensors.get(try std.fmt.bufPrint(&key_buf, "{s}.scale", .{base})) orelse return error.MissingTensor;
        if (!std.mem.eql(u8, sloc.dtype, "F8_E8M0") or sloc.shape.len != 2) return error.UnknownDtype;
        const s_rows = sloc.shape[0];
        const s_cols = sloc.shape[1];
        if (out_dim == 0 or in_dim == 0 or s_rows == 0 or s_cols == 0) return error.BadShape;
        const lo = @max(
            std.math.divCeil(usize, out_dim, s_rows) catch return error.BadShape,
            std.math.divCeil(usize, in_dim, s_cols) catch return error.BadShape,
        );
        const hi_r: usize = if (s_rows > 1) (out_dim - 1) / (s_rows - 1) else std.math.maxInt(usize);
        const hi_c: usize = if (s_cols > 1) (in_dim - 1) / (s_cols - 1) else std.math.maxInt(usize);
        const hi = @min(hi_r, hi_c);
        if (lo == 0 or lo > hi) return error.BadShape;
        const block: usize = if (lo == hi) lo else blk: {
            const p2 = std.math.ceilPowerOfTwo(usize, lo) catch break :blk lo;
            break :blk if (p2 <= hi) p2 else lo;
        };
        if ((std.math.divCeil(usize, out_dim, block) catch return error.BadShape) != s_rows or
            (std.math.divCeil(usize, in_dim, block) catch return error.BadShape) != s_cols) return error.BadShape;
        const s_elems = std.math.mul(usize, s_rows, s_cols) catch return error.BadShape;
        const codes = try allocator.alloc(u8, elems);
        defer allocator.free(codes);
        const scale_codes = try allocator.alloc(u8, s_elems);
        defer allocator.free(scale_codes);
        try self.readRange(wloc, 0, codes);
        try self.readRange(sloc, 0, scale_codes);
        const scales = try allocator.alloc(f32, s_elems);
        defer allocator.free(scales);
        for (scales, scale_codes) |*o, c| o.* = try e8m0Value(c);
        const tile = 32;
        var r0: usize = 0;
        while (r0 < out_dim) : (r0 += tile) {
            var c0: usize = 0;
            while (c0 < in_dim) : (c0 += tile) for (r0..@min(r0 + tile, out_dim)) |r| for (c0..@min(c0 + tile, in_dim)) |c| {
                const v = (try decodeFp8E4m3Byte(codes[r * in_dim + c])) * scales[(r / block) * s_cols + c / block];
                if (!std.math.isFinite(v)) return error.NonFiniteSourceWeight;
                dst_public[c * out_dim + r] = v;
            };
        }
    }

    /// A tensor's stored bytes.
    pub fn readAllAlloc(self: *const SafetensorsSource, allocator: std.mem.Allocator, name: []const u8) ![]u8 {
        const loc = self.tensors.get(name) orelse return error.MissingTensor;
        const bytes = try allocator.alloc(u8, loc.end - loc.start);
        errdefer allocator.free(bytes);
        try self.readRange(loc, 0, bytes);
        return bytes;
    }

    /// An e2m1 weight `[out, in / 2]` bytes (low nibble first) with one e8m0 scale per 32 columns, as the public `[in, out]` f32.
    fn readMxfp4Public(
        self: *const SafetensorsSource,
        allocator: std.mem.Allocator,
        weight_key: []const u8,
        weight_dtype: []const u8,
        scale_key: []const u8,
        scale_dtype: []const u8,
        out_dim: usize,
        in_dim: usize,
        dst_public: []f32,
    ) !void {
        const elems = std.math.mul(usize, in_dim, out_dim) catch return error.ShapeMismatch;
        if (dst_public.len != elems) return error.ShapeMismatch;
        if (in_dim == 0 or in_dim % 32 != 0) return error.BadShape;
        const wloc = self.tensors.get(weight_key) orelse return error.MissingTensor;
        const sloc = self.tensors.get(scale_key) orelse return error.MissingTensor;
        if (!std.mem.eql(u8, wloc.dtype, weight_dtype) or !std.mem.eql(u8, sloc.dtype, scale_dtype)) return error.UnknownDtype;
        if (wloc.shape.len != 2 or sloc.shape.len != 2) return error.BadShape;
        if (wloc.shape[0] != out_dim or wloc.shape[1] != in_dim / 2 or sloc.shape[0] != out_dim or sloc.shape[1] != in_dim / 32) return error.BadShape;
        const w_len = std.math.mul(usize, out_dim, in_dim / 2) catch return error.BadShape;
        const s_len = std.math.mul(usize, out_dim, in_dim / 32) catch return error.BadShape;
        const w_bytes = try allocator.alloc(u8, w_len);
        defer allocator.free(w_bytes);
        const s_bytes = try allocator.alloc(u8, s_len);
        defer allocator.free(s_bytes);
        try self.readRange(wloc, 0, w_bytes);
        try self.readRange(sloc, 0, s_bytes);
        try publicFromMxfp4(w_bytes, s_bytes, out_dim, in_dim, dst_public);
    }
};

/// macOS `pread` returns EINVAL when `nbyte >= 2 GiB`; cap each syscall at 1 GiB (matches `pack.read_chunk`).
pub const pread_chunk: usize = 1 << 30;

pub fn preadAll(fd: std.c.fd_t, dst: []u8, offset: u64) !void {
    try preadAllChunked(fd, dst, offset, pread_chunk);
}

fn preadAllChunked(fd: std.c.fd_t, dst: []u8, offset: u64, max_chunk: usize) !void {
    std.debug.assert(max_chunk > 0 and max_chunk <= std.math.maxInt(c_int));
    var done: usize = 0;
    while (done < dst.len) {
        const want = @min(dst.len - done, max_chunk);
        const pos = std.math.add(u64, offset, done) catch return error.SourceReadFailed;
        const off = std.math.cast(std.c.off_t, pos) orelse return error.SourceReadFailed;
        const got = std.c.pread(fd, dst[done..].ptr, want, off);
        if (got < 0) {
            if (std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            return error.SourceReadFailed;
        }
        if (got == 0) return error.TruncatedSafetensors;
        done += @intCast(got);
    }
}

test "source: a safetensors header whose data_offsets run backwards is refused" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const header = "{\"model.language_model.embed_tokens.weight\":{\"dtype\":\"BF16\",\"shape\":[1,1],\"data_offsets\":[8,0]}}";
    var bytes: [8 + header.len]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..], header);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &bytes });
    try expectError(error.BadSafetensorsHeader, SafetensorsSource.open(t.allocator, io, tmp.dir));
}

test "source: BF16 and MXFP4 readers match the reference dequant fixtures" {
    const t = std.testing;
    var file = try st.parse(t.allocator, st.sources);
    defer file.deinit(t.allocator);

    const bf16_raw = st.slice(u16, file.tensors.get("bf16.raw").?);
    const bf16_want = st.slice(f32, file.tensors.get("bf16.f32").?);
    const bf16_pub_want = st.slice(f32, file.tensors.get("bf16.public").?);
    const bf16_got = try t.allocator.alloc(f32, bf16_want.len);
    defer t.allocator.free(bf16_got);
    try decodeBf16ToF32(bf16_raw, bf16_got);
    try t.expectEqualSlices(f32, bf16_want, bf16_got);

    const bf16_pub_got = try t.allocator.alloc(f32, bf16_pub_want.len);
    defer t.allocator.free(bf16_pub_got);
    try publicFromBf16(bf16_raw, 32, 128, bf16_pub_got);
    try t.expectEqualSlices(f32, bf16_pub_want, bf16_pub_got);

    const mxfp4_w = file.tensors.get("mxfp4.weight").?.bytes;
    const mxfp4_s = file.tensors.get("mxfp4.scale").?.bytes;
    const mxfp4_pub_want = st.slice(f32, file.tensors.get("mxfp4.public").?);

    const mxfp4_pub_got = try t.allocator.alloc(f32, mxfp4_pub_want.len);
    defer t.allocator.free(mxfp4_pub_got);
    try publicFromMxfp4(mxfp4_w, mxfp4_s, 64, 128, mxfp4_pub_got);
    try t.expectEqualSlices(f32, mxfp4_pub_want, mxfp4_pub_got);

    try expectError(error.NonFiniteSourceWeight, decodeFp8E4m3Byte(0x7F));
    try expectError(error.NonFiniteSourceWeight, decodeFp8E4m3Byte(0xFF));
    try expectError(error.NonFiniteSourceWeight, e8m0Value(0xFF));
}

test "source: architecture identification and per-tensor trunk rules match served packs and refuse unknown sources" {
    const t = std.testing;
    try t.expectEqual(Arch.qwen4_exp, try identifyConfigJson(t.allocator, "{\"model_type\":\"qwen4_exp\"}"));
    try t.expectEqual(Arch.deepseek_v41, try identifyConfigJson(t.allocator, "{\"model_type\":\"deepseek_v41\"}"));
    try t.expectEqual(Arch.hy_v4_flash, try identifyConfigJson(t.allocator, "{\"model_type\":\"hy_v4_flash\"}"));
    try expectError(error.ArchitectureUnsupported, identifyConfigJson(t.allocator, "{\"model_type\":\"llama\"}"));
    try expectError(error.UnknownSourceFormat, identifyConfigJson(t.allocator, "{}"));

    const q_in_proj_a = trunkSpecForTensor(.qwen4_exp, "language_model.model.layers.0.linear_attn.in_proj_a.weight", "BF16", &.{ 48, 2560 }, 8, 64);
    try t.expectEqual(@as(u32, 64), q_in_proj_a.affine.group_size);
    try t.expect(!q_in_proj_a.affine.override_in_config);
    const q_lm_head = trunkSpecForTensor(.qwen4_exp, "lm_head.weight", "BF16", &.{ 248320, 2560 }, 8, 64);
    try t.expectEqual(@as(u32, 64), q_lm_head.affine.group_size);
    const q_hc_up = trunkSpecForTensor(.qwen4_exp, "language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "BF16", &.{ 10240, 320 }, 8, 64);
    try t.expectEqual(@as(u32, 64), q_hc_up.affine.group_size);
    const q_router = trunkSpecForTensor(.qwen4_exp, "language_model.model.layers.0.mlp.gate.weight", "BF16", &.{ 512, 2560 }, 8, 64);
    try t.expect(q_router == .retain_source);
}

test "source: SafetensorsSource streams per-expert public weights for Qwen and refuses GGUF" {
    const t = std.testing;
    const io = t.io;
    var file = try st.parse(t.allocator, st.sources);
    defer file.deinit(t.allocator);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.gguf", .data = "GGUF" });
    try expectError(error.ModelFormatUnsupported, identifySourceDir(t.allocator, io, tmp.dir));
    try tmp.dir.deleteFile(io, "model.gguf");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen4_exp\"}" });
    try t.expectEqual(Arch.qwen4_exp, try identifySourceDir(t.allocator, io, tmp.dir));

    const bf16_raw = file.tensors.get("bf16.raw").?.bytes;
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(t.allocator);
    try hdr.print(t.allocator,
        \\{{"model.language_model.layers.0.mlp.experts.gate_up_proj":{{"dtype":"BF16","shape":[1,32,128],"data_offsets":[0,{d}]}}}}
    , .{bf16_raw.len});
    while (hdr.items.len % 8 != 0) try hdr.append(t.allocator, ' ');

    var st_file = std.ArrayList(u8).empty;
    defer st_file.deinit(t.allocator);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, hdr.items.len, .little);
    try st_file.appendSlice(t.allocator, &len_buf);
    try st_file.appendSlice(t.allocator, hdr.items);
    try st_file.appendSlice(t.allocator, bf16_raw);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st_file.items });

    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();

    const qwen_gate = try t.allocator.alloc(f32, 128 * 16);
    defer t.allocator.free(qwen_gate);
    try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .gate, 0, 128, 16, qwen_gate);
    const qwen_up = try t.allocator.alloc(f32, 128 * 16);
    defer t.allocator.free(qwen_up);
    try src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .up, 0, 128, 16, qwen_up);

    const expected = st.slice(f32, file.tensors.get("bf16.public").?);
    for (0..128) |r| {
        try t.expectEqualSlices(f32, expected[r * 32 ..][0..16], qwen_gate[r * 16 ..][0..16]);
        try t.expectEqualSlices(f32, expected[r * 32 + 16 ..][0..16], qwen_up[r * 16 ..][0..16]);
    }
}

test "source: DeepSeek-V4.1 FP4 experts (I8 e2m1 pairs, F8_E8M0 per 32) read as numpy dequantizes them" {
    const t = std.testing;
    const io = t.io;
    var file = try st.parse(t.allocator, st.dsv41_expert);
    defer file.deinit(t.allocator);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"deepseek_v41\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = st.dsv41_expert });
    try t.expectEqual(Arch.deepseek_v41, try identifySourceDir(t.allocator, io, tmp.dir));
    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();
    const dim = 64;
    const inter = 32;
    for ([_]struct { role: ProjRole, name: []const u8, in_dim: usize, out_dim: usize }{
        .{ .role = .gate, .name = "w1", .in_dim = dim, .out_dim = inter },
        .{ .role = .up, .name = "w3", .in_dim = dim, .out_dim = inter },
        .{ .role = .down, .name = "w2", .in_dim = inter, .out_dim = dim },
    }) |c| {
        var key_buf: [96]u8 = undefined;
        const want = st.slice(f32, file.tensors.get(try std.fmt.bufPrint(&key_buf, "layers.3.ffn.experts.5.{s}.public", .{c.name})).?);
        const got = try t.allocator.alloc(f32, c.in_dim * c.out_dim);
        defer t.allocator.free(got);
        try src.readExpertPublic(t.allocator, .deepseek_v41, 3, false, c.role, 5, c.in_dim, c.out_dim, got);
        try t.expectEqualSlices(f32, want, got);
    }
    var scratch: [dim * inter]f32 = undefined;
    var big: [dim * inter * 2]f32 = undefined;
    try expectError(error.MissingTensor, src.readExpertPublic(t.allocator, .deepseek_v41, 3, false, .gate, 6, dim, inter, &scratch));
    try expectError(error.BadShape, src.readExpertPublic(t.allocator, .deepseek_v41, 3, false, .gate, 5, dim, inter * 2, &big));
    try expectError(error.MissingTensor, src.readExpertPublic(t.allocator, .deepseek_v41, 3, true, .gate, 5, dim, inter, &scratch));
}

test "source: a DeepSeek-V4.1 FP8 linear (E4M3 codes, one E8M0 scale per 32 x 32 block) and a BF16 one read as public [in, out]" {
    const t = std.testing;
    const io = t.io;
    const out = 64;
    const in = 96;
    // e4m3 1.0, 1.5, -2.0 and the smallest subnormal 2^-9, cycled; block (rb, cb) scaled by 2^(rb - cb).
    const pick = [_]u8{ 0x38, 0x3C, 0xC0, 0x01 };
    const value = [_]f32{ 1.0, 1.5, -2.0, 1.0 / 512.0 };
    var codes: [out * in]u8 = undefined;
    for (&codes, 0..) |*c, i| c.* = pick[i % 4];
    var scale_codes: [2 * 3]u8 = undefined;
    for (0..2) |rb| for (0..3) |cb| {
        scale_codes[rb * 3 + cb] = @intCast(127 + rb - cb);
    };
    var bf: [32 * 128]u16 = undefined;
    for (&bf, 0..) |*v, i| v.* = @truncate(@as(u32, @bitCast(bfValue(i))) >> 16);
    const header = try std.fmt.allocPrint(t.allocator, "{{\"q.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"q.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[2,3],\"data_offsets\":[{d},{d}]}},\"b.weight\":{{\"dtype\":\"BF16\",\"shape\":[32,128],\"data_offsets\":[{d},{d}]}}}}", .{ out, in, out * in, out * in, out * in + 6, out * in + 6, out * in + 6 + bf.len * 2 });
    defer t.allocator.free(header);
    var raw = std.ArrayList(u8).empty;
    defer raw.deinit(t.allocator);
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, header.len, .little);
    try raw.appendSlice(t.allocator, &len_buf);
    try raw.appendSlice(t.allocator, header);
    try raw.appendSlice(t.allocator, &codes);
    try raw.appendSlice(t.allocator, &scale_codes);
    try raw.appendSlice(t.allocator, std.mem.sliceAsBytes(&bf));
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = raw.items });
    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();
    var got: [out * in]f32 = undefined;
    try src.readLinearPublic(t.allocator, "q", out, in, &got);
    for (0..out) |r| for (0..in) |c| {
        const e: i32 = @as(i32, @intCast(r / 32)) - @as(i32, @intCast(c / 32));
        try t.expectEqual(value[(r * in + c) % 4] * std.math.pow(f32, 2, @floatFromInt(e)), got[c * out + r]);
    };
    var got_b: [32 * 128]f32 = undefined;
    try src.readLinearPublic(t.allocator, "b", 32, 128, &got_b);
    for (0..32) |r| for (0..128) |c| try t.expectEqual(bfValue(r * 128 + c), got_b[c * 32 + r]);
    try expectError(error.BadShape, src.readLinearPublic(t.allocator, "q", in, out, &got));
    try expectError(error.MissingTensor, src.readLinearPublic(t.allocator, "nope", out, in, &got));
}

fn bfValue(i: usize) f32 {
    return @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25;
}

test "source: qwen4_moe aliases identify as qwen4_exp" {
    const t = std.testing;
    try t.expectEqual(Arch.qwen4_exp, try identifyConfigJson(t.allocator, "{\"model_type\":\"qwen4_moe\"}"));
    try t.expectEqual(Arch.qwen4_exp, try identifyConfigJson(t.allocator, "{\"model_type\":\"qwen4_moe_text\"}"));
    try t.expectEqual(Arch.qwen4_exp, try identifyConfigJson(t.allocator, "{\"text_config\":{\"model_type\":\"qwen4_moe_text\"}}"));
}

test "source: preadAllChunked stitches multi-chunk reads, handles >2 GiB sparse offsets, and rejects truncation" {
    const t = std.testing;
    const io = t.io;
    try t.expect(pread_chunk > 0 and pread_chunk <= std.math.maxInt(c_int));

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var data: [1000]u8 = undefined;
    for (&data, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    try tmp.dir.writeFile(io, .{ .sub_path = "chunked.bin", .data = &data });

    var f = try tmp.dir.openFile(io, "chunked.bin", .{});
    defer f.close(io);
    var got: [990]u8 = undefined;
    try preadAllChunked(f.handle, &got, 10, 7);
    try t.expectEqualSlices(u8, data[10..], &got);
    var long: [995]u8 = undefined;
    try expectError(error.TruncatedSafetensors, preadAllChunked(f.handle, &long, 10, 7));

    // Sparse file with bytes beyond 2 GiB verifies 64-bit off_t progression without allocating >2 GiB RAM.
    const high_off: u64 = (@as(u64, 2) << 30) + 123;
    const sentinel = "sushi-pread-beyond-2gib";
    var sf = try tmp.dir.createFile(io, "sparse.bin", .{ .read = true });
    defer sf.close(io);
    const put = std.c.pwrite(sf.handle, sentinel.ptr, sentinel.len, @intCast(high_off));
    try t.expectEqual(@as(isize, @intCast(sentinel.len)), put);
    var high_got: [sentinel.len]u8 = undefined;
    try preadAllChunked(sf.handle, &high_got, high_off, 5);
    try t.expectEqualSlices(u8, sentinel, &high_got);
}

test "source: vectorized BF16 decode, transpose, finite scan, and MXFP4 decode match scalar across edge shapes and non-finite lanes" {
    const t = std.testing;
    const alloc = t.allocator;
    var prng = std.Random.DefaultPrng.init(0xbf16_4f40);
    const rnd = prng.random();

    // 1. isBf16SliceFinite & decodeBf16ToF32 over empty, sub-vector, exact multiples, and odd tails.
    try t.expect(isBf16SliceFinite(&.{}));
    const lens = [_]usize{ 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65 };
    for (lens) |n| {
        const raw = try alloc.alloc(u16, n);
        defer alloc.free(raw);
        const want = try alloc.alloc(f32, n);
        defer alloc.free(want);
        const got = try alloc.alloc(f32, n);
        defer alloc.free(got);
        for (raw, 0..) |*w, i| {
            var bits = rnd.int(u16);
            if ((bits & 0x7F80) == 0x7F80) bits &= ~@as(u16, 0x0080);
            if (i == 0) bits = 0x8000; // -0.0
            if (i == 1 and n > 1) bits = 0x0000; // +0.0
            w.* = bits;
            want[i] = @bitCast(@as(u32, bits) << 16);
        }
        try t.expect(isBf16SliceFinite(raw));
        try decodeBf16ToF32(raw, got);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));

        // Poison last lane (tail or vector boundary) with +Inf, -Inf, and NaN.
        for ([_]u16{ 0x7F80, 0xFF80, 0x7FC1 }) |bad_w| {
            const saved = raw[n - 1];
            raw[n - 1] = bad_w;
            try t.expect(!isBf16SliceFinite(raw));
            try expectError(error.NonFiniteSourceWeight, decodeBf16ToF32(raw, got));
            raw[n - 1] = saved;
        }
    }

    // 2. publicFromBf16 over sub-vector, exact 4x4, odd tails, and multi-tile dimensions.
    const shapes = [_][2]usize{ .{ 1, 1 }, .{ 3, 5 }, .{ 4, 4 }, .{ 5, 7 }, .{ 31, 33 }, .{ 32, 32 }, .{ 37, 69 } };
    for (shapes) |sh| {
        const rows = sh[0];
        const cols = sh[1];
        const raw = try alloc.alloc(u16, rows * cols);
        defer alloc.free(raw);
        const want = try alloc.alloc(f32, rows * cols);
        defer alloc.free(want);
        const got = try alloc.alloc(f32, rows * cols);
        defer alloc.free(got);
        for (raw) |*w| {
            var bits = rnd.int(u16);
            if ((bits & 0x7F80) == 0x7F80) bits &= ~@as(u16, 0x0080);
            w.* = bits;
        }
        raw[0] = 0x8000; // -0.0 preservation
        for (0..rows) |r| for (0..cols) |c| {
            want[c * rows + r] = @bitCast(@as(u32, raw[r * cols + c]) << 16);
        };
        try publicFromBf16(raw, rows, cols, got);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));

        // Non-finite in vector interior and in tail.
        raw[rows * cols - 1] = 0x7F80;
        try expectError(error.NonFiniteSourceWeight, publicFromBf16(raw, rows, cols, got));
        raw[rows * cols - 1] = 0x3F80;
        raw[0] = 0x7FC0;
        try expectError(error.NonFiniteSourceWeight, publicFromBf16(raw, rows, cols, got));
    }

    // 3. publicFromMxfp4 over 1, 3, 4, 5, 7, 13 rows x 32/64 cols (including -0.0, scale=0, and overflow).
    for ([_]usize{ 1, 3, 4, 5, 7, 13 }) |rows| {
        for ([_]usize{ 32, 64 }) |cols| {
            const half_cols = cols / 2;
            const scale_cols = cols / 32;
            const w = try alloc.alloc(u8, rows * half_cols);
            defer alloc.free(w);
            const s = try alloc.alloc(u8, rows * scale_cols);
            defer alloc.free(s);
            const want = try alloc.alloc(f32, rows * cols);
            defer alloc.free(want);
            const got = try alloc.alloc(f32, rows * cols);
            defer alloc.free(got);
            for (w) |*b| b.* = rnd.int(u8);
            w[0] = 0x80; // low nibble +0.0, high nibble -0.0
            for (s, 0..) |*sv, idx| sv.* = if (idx == 0) 0 else @intCast(120 + (idx % 15));
            for (0..rows) |r| {
                for (0..scale_cols) |sb| {
                    const sc = try e8m0Value(s[r * scale_cols + sb]);
                    for (0..16) |bi| {
                        const byte = w[r * half_cols + sb * 16 + bi];
                        want[(sb * 32 + bi * 2) * rows + r] = e2m1Value(@truncate(byte & 0x0F)) * sc;
                        want[(sb * 32 + bi * 2 + 1) * rows + r] = e2m1Value(@truncate(byte >> 4)) * sc;
                    }
                }
            }
            try publicFromMxfp4(w, s, rows, cols, got);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));

            // Overflow: e8m0 code 254 (= 2^127) * e2m1 6.0 overflows f32 -> Inf -> NonFiniteSourceWeight.
            s[rows * scale_cols - 1] = 254;
            w[(rows - 1) * half_cols + (scale_cols - 1) * 16] = 0x07;
            try expectError(error.NonFiniteSourceWeight, publicFromMxfp4(w, s, rows, cols, got));
        }
    }
}

test "source: publicFromMxfp4Bf16 matches publicFromMxfp4 bit-exact across edge shapes, subnormals, and error paths" {
    const t = std.testing;
    const alloc = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x1054_E201);
    const rnd = prng.random();

    // Error paths: empty, non-32 in_cols, shape mismatch.
    var dummy_out: [32]u16 = undefined;
    var dummy_w: [16]u8 = @splat(0);
    var dummy_s: [1]u8 = @splat(127);
    try expectError(error.EmptyTensor, publicFromMxfp4Bf16(&dummy_w, &dummy_s, 0, 32, dummy_out[0..0]));
    try expectError(error.EmptyTensor, publicFromMxfp4Bf16(&dummy_w, &dummy_s, 1, 0, dummy_out[0..0]));
    try expectError(error.GeometryUnsupported, publicFromMxfp4Bf16(&dummy_w, &dummy_s, 1, 16, dummy_out[0..16]));
    try expectError(error.ShapeMismatch, publicFromMxfp4Bf16(dummy_w[0..15], &dummy_s, 1, 32, &dummy_out));
    try expectError(error.ShapeMismatch, publicFromMxfp4Bf16(&dummy_w, dummy_s[0..0], 1, 32, &dummy_out));
    try expectError(error.ShapeMismatch, publicFromMxfp4Bf16(&dummy_w, &dummy_s, 1, 32, dummy_out[0..31]));

    // Subnormal ±0.5 * 2^-126 = ±2^-127 (e8m0 code 1, e2m1 nibble 1/+0.5 and 9/-0.5) -> BF16 0x0040 / 0x8040.
    dummy_w[0] = 0x91; // low nibble = 1 (+0.5), high nibble = 9 (-0.5)
    dummy_s[0] = 1;
    try publicFromMxfp4Bf16(&dummy_w, &dummy_s, 1, 32, &dummy_out);
    try t.expectEqual(@as(u16, 0x0040), dummy_out[0]);
    try t.expectEqual(@as(u16, 0x8040), dummy_out[1]);

    // Scale 0xFF -> NonFiniteSourceWeight.
    dummy_s[0] = 0xFF;
    try expectError(error.NonFiniteSourceWeight, publicFromMxfp4Bf16(&dummy_w, &dummy_s, 1, 32, &dummy_out));

    // Bit-exact match against publicFromMxfp4 across sub-tile, exact 32-tile, and tail row counts.
    for ([_]usize{ 1, 3, 4, 31, 32, 33, 37 }) |rows| {
        for ([_]usize{ 32, 64 }) |cols| {
            const half_cols = cols / 2;
            const scale_cols = cols / 32;
            const w = try alloc.alloc(u8, rows * half_cols);
            defer alloc.free(w);
            const s = try alloc.alloc(u8, rows * scale_cols);
            defer alloc.free(s);
            const want_f32 = try alloc.alloc(f32, rows * cols);
            defer alloc.free(want_f32);
            const got_bf16 = try alloc.alloc(u16, rows * cols);
            defer alloc.free(got_bf16);
            for (w) |*b| b.* = rnd.int(u8);
            w[0] = 0x80; // +0.0 and -0.0
            for (s, 0..) |*sv, idx| sv.* = switch (idx % 5) {
                0 => 0,
                1 => 1, // subnormal scale 2^-126
                else => @intCast(120 + (idx % 20)),
            };
            try publicFromMxfp4(w, s, rows, cols, want_f32);
            try publicFromMxfp4Bf16(w, s, rows, cols, got_bf16);
            for (want_f32, got_bf16) |wf, gb| {
                const bits: u32 = @bitCast(wf);
                // Every finite E2M1 * E8M0 product has zero low-16 bits, so BF16 is 100% bit-exact.
                try t.expectEqual(@as(u32, 0), bits & 0xFFFF);
                try t.expectEqual(@as(u16, @truncate(bits >> 16)), gb);
            }

            // Overflow: scale 254 * 6.0 -> Inf -> NonFiniteSourceWeight.
            s[rows * scale_cols - 1] = 254;
            w[(rows - 1) * half_cols + (scale_cols - 1) * 16] = 0x07;
            try expectError(error.NonFiniteSourceWeight, publicFromMxfp4Bf16(w, s, rows, cols, got_bf16));
        }
    }
}

test "tune_host: Mistral 5 native source detection respects HF precedence" {
    const t = std.testing;
    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "params.json", .data =
        \\{"n_layers":2}
    });
    try expectError(error.UnknownSourceFormat, identifySourceDir(t.allocator, t.io, tmp.dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "params.json", .data =
        \\{"hybrid_layer_pattern":"AA","n_layers":2}
    });
    try t.expectEqual(Arch.mistral5, try identifySourceDir(t.allocator, t.io, tmp.dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    try t.expectEqual(Arch.mistral5, try identifySourceDir(t.allocator, t.io, tmp.dir));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data =
        \\{"model_type":"deepseek_v41"}
    });
    try t.expectEqual(Arch.deepseek_v41, try identifySourceDir(t.allocator, t.io, tmp.dir));
}

test "source: FP8 readLinearPublic infers partial square tile blocks and refuses zero or impossible scale shapes" {
    const t = std.testing;
    const io = t.io;
    const writeFp8 = struct {
        fn run(allocator: std.mem.Allocator, io_: std.Io, dir: std.Io.Dir, name: []const u8, out_dim: usize, in_dim: usize, s_rows: usize, s_cols: usize, codes: []const u8, scales: []const u8) !void {
            const hdr = try std.fmt.allocPrint(
                allocator,
                "{{\"{s}.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{d},{d}],\"data_offsets\":[0,{d}]}},\"{s}.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{d},{d}],\"data_offsets\":[{d},{d}]}}}}",
                .{ name, out_dim, in_dim, codes.len, name, s_rows, s_cols, codes.len, codes.len + scales.len },
            );
            defer allocator.free(hdr);
            var raw = std.ArrayList(u8).empty;
            defer raw.deinit(allocator);
            var len_buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &len_buf, hdr.len, .little);
            try raw.appendSlice(allocator, &len_buf);
            try raw.appendSlice(allocator, hdr);
            try raw.appendSlice(allocator, codes);
            try raw.appendSlice(allocator, scales);
            try dir.writeFile(io_, .{ .sub_path = "model.safetensors", .data = raw.items });
        }
    }.run;

    // 1. Partial final row tile [33, 32] with [2, 1] scales -> uniquely block = 32.
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const codes: [33 * 32]u8 = @splat(0x38); // 1.0 in E4M3
        const scales = [_]u8{ 127, 128 }; // 1.0 for rows 0..31, 2.0 for row 32
        try writeFp8(t.allocator, io, tmp.dir, "p", 33, 32, 2, 1, &codes, &scales);
        var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
        defer src.deinit();
        var got: [33 * 32]f32 = undefined;
        try src.readLinearPublic(t.allocator, "p", 33, 32, &got);
        for (0..33) |r| for (0..32) |c| {
            const want: f32 = if (r < 32) 1.0 else 2.0;
            try t.expectEqual(want, got[c * 33 + r]);
        };
    }

    // 2. Symmetric partial tile [33, 33] with [2, 2] scales -> power-of-two block = 32 (not 17).
    {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const codes: [33 * 33]u8 = @splat(0x38); // 1.0
        const scales = [_]u8{ 127, 128, 129, 130 }; // 1, 2, 4, 8
        try writeFp8(t.allocator, io, tmp.dir, "s", 33, 33, 2, 2, &codes, &scales);
        var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
        defer src.deinit();
        var got: [33 * 33]f32 = undefined;
        try src.readLinearPublic(t.allocator, "s", 33, 33, &got);
        try t.expectEqual(@as(f32, 1.0), got[31 * 33 + 31]);
        try t.expectEqual(@as(f32, 2.0), got[32 * 33 + 31]);
        try t.expectEqual(@as(f32, 4.0), got[31 * 33 + 32]);
        try t.expectEqual(@as(f32, 8.0), got[32 * 33 + 32]);
    }

    // 3. Zero scale dimensions [0, 1] / [1, 0] and impossible [3, 1] on [33, 32] return BadShape without dividing by zero.
    {
        const bad_cases = [_][4]usize{
            .{ 4, 4, 0, 1 },
            .{ 4, 4, 1, 0 },
            .{ 33, 32, 3, 1 },
        };
        for (bad_cases) |bc| {
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            const codes = try t.allocator.alloc(u8, bc[0] * bc[1]);
            defer t.allocator.free(codes);
            @memset(codes, 0x38);
            const scales = try t.allocator.alloc(u8, bc[2] * bc[3]);
            defer t.allocator.free(scales);
            @memset(scales, 127);
            try writeFp8(t.allocator, io, tmp.dir, "bad", bc[0], bc[1], bc[2], bc[3], codes, scales);
            var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
            defer src.deinit();
            const got = try t.allocator.alloc(f32, bc[0] * bc[1]);
            defer t.allocator.free(got);
            try expectError(error.BadShape, src.readLinearPublic(t.allocator, "bad", bc[0], bc[1], got));
        }
    }
}

test "source: safetensors index rejects path traversal shard names" {
    const t = std.testing;
    const io = t.io;
    const bad_names = [_][]const u8{
        "../secret.safetensors",
        "/etc/passwd",
        "sub/../escape.safetensors",
        "sub//dup.safetensors",
        "sub/./cur.safetensors",
        "sub\\\\win.safetensors",
        "",
    };
    for (bad_names) |bad| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const idx = try std.fmt.allocPrint(t.allocator, "{{\"weight_map\":{{\"w\":\"{s}\"}}}}", .{bad});
        defer t.allocator.free(idx);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });
        try expectError(error.BadSafetensorsIndex, SafetensorsSource.open(t.allocator, io, tmp.dir));
    }
}

test "source: overflowing rel_offset and dimension products fail safely" {
    const t = std.testing;
    const io = t.io;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const hdr =
        \\{"model.language_model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[1,2,2],"data_offsets":[0,8]},"model.layers.0.mlp.experts.gate_up_proj":{"dtype":"BF16","shape":[1,2,2],"data_offsets":[8,16]},"lin.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[16,24]}}
    ;
    var bytes: [8 + hdr.len + 24]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], hdr.len, .little);
    @memcpy(bytes[8..][0..hdr.len], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &bytes });

    var src = try SafetensorsSource.open(t.allocator, io, tmp.dir);
    defer src.deinit();

    const loc = src.tensors.get("lin.weight").?;
    var buf: [4]u8 = undefined;
    try expectError(error.TruncatedSafetensors, src.readRange(loc, std.math.maxInt(u64) - 1, &buf));

    const big: usize = (@as(usize, 1) << 33);
    var empty: [0]f32 = .{};
    try expectError(error.ShapeMismatch, src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .gate, 0, big, big, &empty));
    try expectError(error.ShapeMismatch, src.readExpertPublic(t.allocator, .hy_v4_flash, 0, false, .gate, 0, big, big, &empty));
    try expectError(error.ShapeMismatch, src.readLinearPublic(t.allocator, "lin", big, big, &empty));

    // Non-overflowing product matching dst_public.len == 0 still trips BadShape on out_dim * 2 overflow.
    const half_max: usize = (std.math.maxInt(usize) / 2) + 1;
    try expectError(error.BadShape, src.readExpertPublic(t.allocator, .qwen4_exp, 0, false, .gate, 0, 0, half_max, &empty));
    try expectError(error.BadShape, src.readExpertPublic(t.allocator, .hy_v4_flash, 0, false, .gate, 0, 0, half_max, &empty));

    // MXFP4 readers reject zero or non-multiple-of-32 in_dim before dividing or looking up tensors.
    var empty_bf16: [0]u16 = .{};
    try expectError(error.BadShape, src.readExpertPublicBf16(t.allocator, 0, false, .gate, 0, 0, 1, &empty_bf16));
    try expectError(error.BadShape, src.readExpertPublic(t.allocator, .deepseek_v41, 0, false, .gate, 0, 0, 1, &empty));
    var out_small: [16]u16 = undefined;
    try expectError(error.BadShape, src.readExpertPublicBf16(t.allocator, 0, false, .gate, 0, 16, 1, &out_small));
    var out_small_f32: [16]f32 = undefined;
    try expectError(error.BadShape, src.readExpertPublic(t.allocator, .deepseek_v41, 0, false, .gate, 0, 16, 1, &out_small_f32));
}
