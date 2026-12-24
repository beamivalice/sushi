//! Pure host-tier KV quantization configuration and packed-shape geometry helpers.
//!
//! Zero MLX or runtime dependencies — imports only `std` and `setting_source.zig`.
//! Re-exported by `kv_quant.zig` (KV storage config) and `expert_store.zig` (packed weight geometry)
//! so host-tier modules (`disk_format.zig`, `arch/prefix_controller.zig`, `model_settings.zig`,
//! `settings_resolve.zig`, `mtp_qmv.zig`, arch flags) never transitively pull in `mlx.zig` or
//! `expert_store.zig`.

const std = @import("std");
const setting_source = @import("setting_source.zig");

/// KV-cache storage scheme.
///   * `off`      — dense bf16.
///   * `affine`   — group-wise affine quant via `mlx_quantize`/`mlx_dequantize`.
///   * `sym_i8`   — symmetric signed int8 group-wise quant (gs=16, fp16 scales, zero bias).
pub const Scheme = enum { off, affine, sym_i8 };

/// Configuration for the cache's storage backend. Stored on `KVCache.config`
/// and switched on at every read/write boundary.
pub const KVQuantConfig = struct {
    scheme: Scheme,
    /// Affine: 4, 6 or 8. Ignored when `scheme == .off`.
    bits: u8,
    /// Affine group size — number of consecutive elements that share one
    /// scale+bias pair along the last axis. mlx-c convention is 64 for
    /// 4-, 6- and 8-bit weights; we match that.
    group_size: u32,

    pub const sym_i8_group_size: u32 = 16;

    pub const dense: KVQuantConfig = .{ .scheme = .off, .bits = 0, .group_size = 0 };
    /// What a load stores at when neither `--kv-quant` nor `model-settings.json` names a scheme.
    pub const engine_default: KVQuantConfig = symI8();

    /// Affine widths the cache stores and every packed reader serves.
    pub fn supportedBits(bits: u8) bool {
        return bits == 4 or bits == 6 or bits == 8;
    }

    pub fn affine(bits: u8) KVQuantConfig {
        std.debug.assert(supportedBits(bits));
        return .{ .scheme = .affine, .bits = bits, .group_size = 64 };
    }

    pub fn symI8() KVQuantConfig {
        return .{ .scheme = .sym_i8, .bits = 8, .group_size = sym_i8_group_size };
    }

    pub fn isQuant(self: KVQuantConfig) bool {
        return self.scheme != .off;
    }

    pub fn validWidth(self: KVQuantConfig, dim: c_int) bool {
        if (dim <= 0) return false;
        switch (self.scheme) {
            .off => return true,
            .sym_i8 => if (!std.meta.eql(self, symI8())) return false,
            .affine => if (!supportedBits(self.bits) or
                (self.group_size != 32 and self.group_size != 64 and self.group_size != 128)) return false,
        }
        return @as(u32, @intCast(dim)) % self.group_size == 0;
    }

    pub fn hasBiases(self: KVQuantConfig) bool {
        return self.scheme == .affine;
    }

    /// Number of cache tensors per layer: dense=2 (K,V), sym_i8=4 (Kq,Ks,Vq,Vs), affine=6 (+Kb,Vb).
    pub fn bufferCount(self: KVQuantConfig) usize {
        return switch (self.scheme) {
            .off => 2,
            .sym_i8 => 4,
            .affine => 6,
        };
    }

    /// The wire vocabulary shared by the per-request `kv_quant` body field and
    /// `model-settings.json`: "off"/0/16 (BF16), "4", "6", "8" (sym_i8 gs=16). Null = unrecognized.
    pub fn fromJsonValue(v: std.json.Value) ?KVQuantConfig {
        switch (v) {
            .string => |s| {
                if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "16")) return dense;
                if (std.mem.eql(u8, s, "4")) return affine(4);
                if (std.mem.eql(u8, s, "6")) return affine(6);
                if (std.mem.eql(u8, s, "8")) return symI8();
                if (std.mem.eql(u8, s, "affine8")) return affine(8);
                return null;
            },
            .integer => |i| {
                if (i == 0 or i == 16) return dense;
                if (i == 4) return affine(4);
                if (i == 6) return affine(6);
                if (i == 8) return symI8();
                return null;
            },
            .number_string => |s| {
                const i = std.fmt.parseInt(i64, s, 10) catch return null;
                if (i == 0 or i == 16) return dense;
                if (i == 4) return affine(4);
                if (i == 6) return affine(6);
                if (i == 8) return symI8();
                return null;
            },
            else => return null,
        }
    }

    /// The same vocabulary, for reporting (`/v1/models` `meta.kv_quant`).
    pub fn wireName(self: KVQuantConfig) []const u8 {
        return switch (self.scheme) {
            .off => "off",
            .sym_i8 => "8",
            .affine => switch (self.bits) {
                4 => "4",
                6 => "6",
                else => "affine8",
            },
        };
    }
};

/// uint32 words one row of `dim` values packs into; a layout that rounds is never a cache's.
/// Uses `packed_stride4`/`packed_stride8` (`D / 8`, `D / 4`, `proof/sdpa-kvq/KvQuantBitLayout.lean`)
/// and widened `i64` arithmetic so `dim * bits` cannot overflow 32-bit `c_int`.
pub fn packedWords(dim: c_int, bits: u8) c_int {
    return switch (bits) {
        4 => @divTrunc(dim, 8),
        8 => @divTrunc(dim, 4),
        else => @intCast(@divTrunc(@as(i64, dim) * @as(i64, bits), 32)),
    };
}

/// Values a packed row of `words` uint32 words holds; the inverse of `packedWords`.
/// Widens to `i64` before `* 32` so `words * 32` cannot overflow 32-bit `c_int`.
pub fn unpackedDim(words: c_int, bits: u8) c_int {
    return @intCast(@divTrunc(@as(i64, words) * 32, @as(i64, bits)));
}

/// The KV scheme a load stores at, with its provenance: `--kv-quant` > per-model setting >
/// `KVQuantConfig.engine_default`. A request's own `kv_quant` outranks all of them.
pub const KvCacheChoice = struct {
    config: KVQuantConfig,
    source: setting_source.Source,

    pub fn resolve(flag: ?KVQuantConfig, file: ?KVQuantConfig) KvCacheChoice {
        const p = setting_source.resolve(KVQuantConfig, flag, file, KVQuantConfig.engine_default);
        return .{ .config = p.value, .source = p.source };
    }

    pub fn label(self: KvCacheChoice) []const u8 {
        return switch (self.config.scheme) {
            .off => "off",
            .sym_i8 => "kv8",
            .affine => switch (self.config.bits) {
                4 => "kv4",
                6 => "kv6",
                else => "kv8",
            },
        };
    }

    pub fn sourceName(self: KvCacheChoice) []const u8 {
        return setting_source.sourceLabel(self.source, "--kv-quant");
    }
};

pub const QuantGeom = struct {
    bits: u32,
    group_size: u32,
};

/// Affine (bits, group_size) from PACKED shapes alone: a row holds `w_cols * 32`
/// packed bits over `in_dim` values and `s_cols` scale groups cover them.
/// The bit width `w_cols` U32 columns pack `in_dim` weights at, when it is one
/// this build reads.
pub fn affineBitsFromPacked(w_cols: u64, in_dim: u64) ?u32 {
    if (w_cols == 0 or in_dim == 0) return null;
    const packed_bits = std.math.mul(u64, w_cols, 32) catch return null;
    if (packed_bits % in_dim != 0) return null;
    return switch (packed_bits / in_dim) {
        2, 3, 4, 5, 6, 8 => |bits| @intCast(bits),
        else => null,
    };
}

/// The group size `s_cols` scale columns cover `in_dim` weights at.
pub fn affineGroupFromScales(s_cols: u64, in_dim: u64) ?u32 {
    if (s_cols == 0 or in_dim == 0 or in_dim % s_cols != 0) return null;
    return switch (in_dim / s_cols) {
        32, 64, 128 => |gs| @intCast(gs),
        else => null,
    };
}

pub fn affineGeomFromShapes(w_cols: u64, s_cols: u64, in_dim: u64) ?QuantGeom {
    const bits = affineBitsFromPacked(w_cols, in_dim) orelse return null;
    const gs = affineGroupFromScales(s_cols, in_dim) orelse return null;
    return .{ .bits = bits, .group_size = gs };
}

test "kv_quant: reservation accepts wire geometry and rejects stale or ragged groups" {
    const C = KVQuantConfig;
    for ([_]u8{ 4, 6, 8 }) |bits| {
        const cfg = C.fromJsonValue(.{ .integer = bits }).?;
        try std.testing.expect(cfg.validWidth(192) and cfg.validWidth(256));
        try std.testing.expect(!cfg.validWidth(191));
        try std.testing.expectEqual(if (bits == 8) C.engine_default else C.affine(bits), cfg);
    }
    var stale = C.engine_default;
    stale.group_size = 32;
    try std.testing.expect(!stale.validWidth(256));
    stale = C.affine(4);
    stale.group_size = 16;
    try std.testing.expect(!stale.validWidth(256));
}
