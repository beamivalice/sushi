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
    pub const default_affine_group_size: u32 = 64;

    pub const dense: KVQuantConfig = .{ .scheme = .off, .bits = 0, .group_size = 0 };
    /// What a load stores at when neither `--kv-quant` nor `model-settings.json` names a scheme.
    pub const engine_default: KVQuantConfig = symI8();

    /// Canonical constructor for dense (unquantized) BF16 KV storage.
    pub fn off() KVQuantConfig {
        return dense;
    }

    /// Affine widths the cache stores and every packed reader serves.
    pub fn supportedBits(bits: u8) bool {
        return bits == 4 or bits == 6 or bits == 8;
    }

    /// Affine group sizes supported by quantized KV kernels and storage.
    pub fn supportedGroupSize(group_size: u32) bool {
        return group_size == 32 or group_size == 64 or group_size == 128;
    }

    /// Canonical constructor for affine KV quantization with the default group size (64).
    pub fn affine(bits: u8) KVQuantConfig {
        return affineWithGroup(bits, default_affine_group_size);
    }

    /// Canonical constructor for affine KV quantization with an explicit supported group size.
    pub fn affineWithGroup(bits: u8, group_size: u32) KVQuantConfig {
        const cfg: KVQuantConfig = .{ .scheme = .affine, .bits = bits, .group_size = group_size };
        cfg.assertValid();
        return cfg;
    }

    /// Canonical constructor for symmetric signed int8 KV quantization (bits=8, group_size=16).
    pub fn symI8() KVQuantConfig {
        const cfg: KVQuantConfig = .{ .scheme = .sym_i8, .bits = 8, .group_size = sym_i8_group_size };
        cfg.assertValid();
        return cfg;
    }

    /// True iff `self` holds a valid scheme/bits/group_size combination.
    /// For `.off`, `bits` and `group_size` are ignored (legacy callers/manifests may carry defaults);
    /// use `isCanonical` to require zeroed `.off` fields.
    pub fn isValid(self: KVQuantConfig) bool {
        return switch (self.scheme) {
            .off => true,
            .sym_i8 => self.bits == 8 and self.group_size == sym_i8_group_size,
            .affine => supportedBits(self.bits) and supportedGroupSize(self.group_size),
        };
    }

    /// True iff `self` is valid AND `.off` carries canonical zeroed `bits`/`group_size`.
    pub fn isCanonical(self: KVQuantConfig) bool {
        return switch (self.scheme) {
            .off => self.bits == 0 and self.group_size == 0,
            .sym_i8, .affine => self.isValid(),
        };
    }

    /// Runtime validation helper for external/deserialized entry points.
    pub fn validate(self: KVQuantConfig) error{InvalidKvQuantConfig}!KVQuantConfig {
        if (!self.isValid()) return error.InvalidKvQuantConfig;
        return self;
    }

    /// Validate and normalize `.off` to canonical `{ .scheme = .off, .bits = 0, .group_size = 0 }`.
    pub fn canonicalize(self: KVQuantConfig) error{InvalidKvQuantConfig}!KVQuantConfig {
        if (!self.isValid()) return error.InvalidKvQuantConfig;
        return if (self.scheme == .off) off() else self;
    }

    /// Debug-checked contract assertion for internal entry points.
    pub fn assertValid(self: KVQuantConfig) void {
        std.debug.assert(self.isValid());
    }

    pub fn isQuant(self: KVQuantConfig) bool {
        return self.scheme != .off;
    }

    pub fn validWidth(self: KVQuantConfig, dim: c_int) bool {
        if (dim <= 0) return false;
        if (!self.isValid()) return false;
        if (self.scheme == .off) return true;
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
                if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "16")) return off();
                if (std.mem.eql(u8, s, "4")) return affine(4);
                if (std.mem.eql(u8, s, "6")) return affine(6);
                if (std.mem.eql(u8, s, "8")) return symI8();
                if (std.mem.eql(u8, s, "affine8")) return affine(8);
                return null;
            },
            .integer => |i| {
                if (i == 0 or i == 16) return off();
                if (i == 4) return affine(4);
                if (i == 6) return affine(6);
                if (i == 8) return symI8();
                return null;
            },
            .number_string => |s| {
                const i = std.fmt.parseInt(i64, s, 10) catch return null;
                if (i == 0 or i == 16) return off();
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
        if (flag) |f| f.assertValid();
        if (file) |f| f.assertValid();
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

test "kv_quant: canonical constructors and invalid-combo validation" {
    const C = KVQuantConfig;

    // Flat struct layout stays C-ABI / cross-arch compatible.
    comptime {
        std.debug.assert(@FieldType(C, "scheme") == Scheme);
        std.debug.assert(@FieldType(C, "bits") == u8);
        std.debug.assert(@FieldType(C, "group_size") == u32);
    }

    // Valid canonical constructors.
    const dense_cfg = C.off();
    try std.testing.expectEqual(C.dense, dense_cfg);
    try std.testing.expect(dense_cfg.isValid() and dense_cfg.isCanonical());
    try std.testing.expectEqual(dense_cfg, try dense_cfg.validate());
    try std.testing.expectEqual(dense_cfg, try dense_cfg.canonicalize());
    dense_cfg.assertValid();

    const sym_cfg = C.symI8();
    try std.testing.expect(sym_cfg.isValid() and sym_cfg.isCanonical());
    try std.testing.expectEqual(@as(u8, 8), sym_cfg.bits);
    try std.testing.expectEqual(C.sym_i8_group_size, sym_cfg.group_size);
    try std.testing.expectEqual(sym_cfg, try sym_cfg.validate());

    for ([_]u8{ 4, 6, 8 }) |bits| {
        const def = C.affine(bits);
        try std.testing.expectEqual(@as(u32, 64), def.group_size);
        try std.testing.expect(def.isValid() and def.isCanonical());
        for ([_]u32{ 32, 64, 128 }) |gs| {
            const cfg = C.affineWithGroup(bits, gs);
            try std.testing.expect(cfg.isValid() and cfg.isCanonical());
            try std.testing.expectEqual(cfg, try cfg.validate());
            try std.testing.expectEqual(cfg, try cfg.canonicalize());
            try std.testing.expect(cfg.validWidth(@intCast(gs * 2)));
        }
    }

    // Non-canonical `.off` with legacy non-zero bits/group_size is accepted by isValid/validate and normalized by canonicalize.
    const legacy_off: C = .{ .scheme = .off, .bits = 8, .group_size = 64 };
    try std.testing.expect(legacy_off.isValid());
    try std.testing.expect(!legacy_off.isCanonical());
    try std.testing.expectEqual(C.off(), try legacy_off.canonicalize());
    try std.testing.expect(legacy_off.validWidth(1));

    // Invalid combinations are rejected by isValid, validate, canonicalize, and validWidth.
    const invalid_cases = [_]C{
        .{ .scheme = .sym_i8, .bits = 4, .group_size = 16 },
        .{ .scheme = .sym_i8, .bits = 8, .group_size = 32 },
        .{ .scheme = .sym_i8, .bits = 8, .group_size = 64 },
        .{ .scheme = .sym_i8, .bits = 0, .group_size = 0 },
        .{ .scheme = .affine, .bits = 2, .group_size = 64 },
        .{ .scheme = .affine, .bits = 3, .group_size = 64 },
        .{ .scheme = .affine, .bits = 5, .group_size = 64 },
        .{ .scheme = .affine, .bits = 0, .group_size = 64 },
        .{ .scheme = .affine, .bits = 4, .group_size = 0 },
        .{ .scheme = .affine, .bits = 4, .group_size = 4 },
        .{ .scheme = .affine, .bits = 4, .group_size = 16 },
        .{ .scheme = .affine, .bits = 8, .group_size = 256 },
    };
    for (invalid_cases) |bad| {
        try std.testing.expect(!bad.isValid());
        try std.testing.expect(!bad.isCanonical());
        try std.testing.expect(!bad.validWidth(256));
        if (bad.validate()) |_| return error.TestUnexpectedResult else |err| try std.testing.expectEqual(error.InvalidKvQuantConfig, err);
        if (bad.canonicalize()) |_| return error.TestUnexpectedResult else |err| try std.testing.expectEqual(error.InvalidKvQuantConfig, err);
    }
}
