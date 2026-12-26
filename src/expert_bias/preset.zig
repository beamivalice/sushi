//! Pure-std `--expert-cache-bias` value types, unified dimensionless delta scale,
//! and injective prefix-cache layout keys (`-cbias3-`).
const std = @import("std");

pub const expert_cache_bias_max: f32 = 2.0;
pub const cache_bias_choices = [_][]const u8{ "off", "verylow", "low", "medium", "high", "max", "auto" };

/// Cross-model `--expert-cache-bias` preset names; unified dimensionless log-weight tolerance `delta in [0, 2.0]`.
pub const CacheBiasPreset = enum(u8) {
    off = 0,
    verylow = 1,
    low = 2,
    medium = 3,
    high = 4,
    max = 5,
    /// Starts at `medium` and adapts the target mean strictly inside `[verylow, high]` from observed decode hit rates.
    auto = 6,

    pub const choices = cache_bias_choices;

    pub fn parse(raw: []const u8) ?CacheBiasPreset {
        if (std.mem.eql(u8, raw, "off")) return .off;
        if (std.mem.eql(u8, raw, "verylow")) return .verylow;
        if (std.mem.eql(u8, raw, "low")) return .low;
        if (std.mem.eql(u8, raw, "medium")) return .medium;
        if (std.mem.eql(u8, raw, "high")) return .high;
        if (std.mem.eql(u8, raw, "max")) return .max;
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        return null;
    }

    pub fn wireName(self: CacheBiasPreset) []const u8 {
        return @tagName(self);
    }
};

/// Bounds for `--expert-cache-bias auto`: walks strictly inside `[floor, ceiling]` = `[verylow, high]` (never `max`).
pub const AutoBounds = struct {
    start: f32,
    floor: f32,
    ceiling: f32,
};

/// Preset-to-delta mapping for `--expert-cache-bias`.
/// `verylow` retains a transitional default (`0.20`) during Wave B1 so existing arch files compile until Wave B2/B3
/// replaces per-arch scales with `CacheBiasScale.unified`.
pub const CacheBiasScale = struct {
    verylow: f32 = 0.20,
    low: f32,
    medium: f32,
    high: f32,
    max: f32,

    /// Single canonical dimensionless `delta in [0, 2.0]` scale across all MoE architectures.
    pub const unified: CacheBiasScale = .{
        .verylow = 0.20,
        .low = 0.40,
        .medium = 0.70,
        .high = 1.20,
        .max = 2.00,
    };

    pub fn resolve(self: CacheBiasScale, preset: CacheBiasPreset) f32 {
        return switch (preset) {
            .off => 0,
            .verylow => self.verylow,
            .low => self.low,
            .medium => self.medium,
            .high => self.high,
            .max => self.max,
            // `auto` starts at `medium` and walks strictly inside `[verylow, high]`.
            .auto => self.medium,
        };
    }

    /// Adaptive bounds for `--expert-cache-bias auto`: starts at `medium`, floor = `verylow`, ceiling = `high` (never `max`).
    pub fn autoBounds(self: CacheBiasScale) AutoBounds {
        return .{
            .start = self.medium,
            .floor = self.verylow,
            .ceiling = self.high,
        };
    }

    pub fn isValidMonotonic(self: CacheBiasScale) bool {
        const vals = [_]f32{ self.verylow, self.low, self.medium, self.high, self.max };
        for (vals) |v| {
            if (!std.math.isFinite(v)) return false;
        }
        return self.verylow > 0.0 and
            self.verylow < self.low and
            self.low < self.medium and
            self.medium < self.high and
            self.high < self.max and
            self.max <= expert_cache_bias_max;
    }
};

/// A user-configured `--expert-cache-bias` / `expert_cache_bias`: either a named cross-model preset
/// (`off|verylow|low|medium|high|max|auto`) or an explicit raw tolerance
/// (`0..2`, stored as f64 to avoid f32->f64 JSON drift).
pub const ExpertCacheBias = union(enum) {
    preset: CacheBiasPreset,
    raw: f64,

    pub const off: ExpertCacheBias = .{ .preset = .off };

    pub fn isActive(self: ExpertCacheBias) bool {
        return switch (self) {
            .preset => |p| p != .off,
            .raw => |r| r > 0,
        };
    }

    pub fn resolve(self: ExpertCacheBias, scale: ?CacheBiasScale) f32 {
        return switch (self) {
            .preset => |p| if (p == .off) 0 else if (scale) |s| s.resolve(p) else 0,
            .raw => |r| if (std.math.isFinite(r) and r > 0) @floatCast(r) else 0,
        };
    }

    pub fn parse(raw_str: []const u8) error{InvalidCacheBias}!ExpertCacheBias {
        if (CacheBiasPreset.parse(raw_str)) |p| return .{ .preset = p };
        const value = std.fmt.parseFloat(f64, raw_str) catch return error.InvalidCacheBias;
        if (!std.math.isFinite(value) or value < 0 or value > expert_cache_bias_max) return error.InvalidCacheBias;
        if (value == 0) return .off;
        return .{ .raw = value };
    }

    pub fn fromJsonValue(v: std.json.Value) ?ExpertCacheBias {
        return switch (v) {
            .string => |s| if (CacheBiasPreset.parse(s)) |p| .{ .preset = p } else null,
            .integer => |i| blk: {
                const f: f64 = @floatFromInt(i);
                if (f < 0 or f > expert_cache_bias_max) break :blk null;
                break :blk if (i == 0) .off else .{ .raw = f };
            },
            .float => |f| if (std.math.isFinite(f) and f >= 0 and f <= expert_cache_bias_max)
                (if (f == 0) .off else .{ .raw = f })
            else
                null,
            else => null,
        };
    }

    pub fn toJsonValue(self: ExpertCacheBias) std.json.Value {
        return switch (self) {
            .preset => |p| .{ .string = p.wireName() },
            .raw => |r| if (!std.math.isFinite(r) or r <= 0)
                .{ .string = "off" }
            else if (@floor(r) == r and r <= expert_cache_bias_max)
                .{ .integer = @intFromFloat(r) }
            else
                .{ .float = r },
        };
    }

    pub fn formatLabel(self: ExpertCacheBias, buf: []u8) []const u8 {
        return switch (self) {
            .preset => |p| p.wireName(),
            .raw => |r| std.fmt.bufPrint(buf, "{d}", .{r}) catch "0",
        };
    }

    pub fn presetName(self: ExpertCacheBias) ?[]const u8 {
        return switch (self) {
            .preset => |p| p.wireName(),
            .raw => null,
        };
    }
};

/// Injective prefix-cache namespace discriminator for `--expert-cache-bias` (`-cbias3-`).
/// `.off` emits no suffix so lossless SSD/RAM prefix caches keep exact key parity.
pub const BiasLayoutKey = union(enum) {
    off,
    raw: u32,
    preset: struct {
        preset: CacheBiasPreset,
        bits: u32,
    },
    auto: u32,

    pub fn eql(self: BiasLayoutKey, other: BiasLayoutKey) bool {
        return std.meta.eql(self, other);
    }

    pub fn fromSetting(setting: ExpertCacheBias, resolved_delta: f32, enabled: bool) BiasLayoutKey {
        if (!enabled or !setting.isActive() or !std.math.isFinite(resolved_delta) or !(resolved_delta > 0.0)) {
            return .off;
        }
        const bits: u32 = @bitCast(resolved_delta);
        return switch (setting) {
            .raw => .{ .raw = bits },
            .preset => |p| switch (p) {
                .off => .off,
                .auto => .{ .auto = bits },
                else => .{ .preset = .{ .preset = p, .bits = bits } },
            },
        };
    }

    /// Builds a `BiasLayoutKey` from any config exposing `effectiveExpertCacheBias() f32` and
    /// `expertCacheBiasSetting() ExpertCacheBias` (e.g. `*const model.ModelConfig`).
    pub fn fromConfig(cfg: anytype) BiasLayoutKey {
        const eff: f32 = cfg.effectiveExpertCacheBias();
        return fromSetting(cfg.expertCacheBiasSetting(), eff, eff > 0.0);
    }

    /// Appends the `-cbias3-*` suffix to `writer` (`off` appends nothing).
    pub fn appendSuffix(self: BiasLayoutKey, writer: anytype) !void {
        switch (self) {
            .off => {},
            .raw => |bits| try writer.print("-cbias3-r{x:0>8}", .{bits}),
            .preset => |p| try writer.print("-cbias3-p{d}-{x:0>8}", .{ @backingInt(p.preset), p.bits }),
            .auto => |bits| try writer.print("-cbias3-a{x:0>8}", .{bits}),
        }
    }

    /// Formats the `-cbias3-*` suffix into `buf` (`off` returns `""`).
    pub fn formatSuffix(self: BiasLayoutKey, buf: []u8) ![]const u8 {
        return switch (self) {
            .off => "",
            .raw => |bits| try std.fmt.bufPrint(buf, "-cbias3-r{x:0>8}", .{bits}),
            .preset => |p| try std.fmt.bufPrint(buf, "-cbias3-p{d}-{x:0>8}", .{ @backingInt(p.preset), p.bits }),
            .auto => |bits| try std.fmt.bufPrint(buf, "-cbias3-a{x:0>8}", .{bits}),
        };
    }
};

test "expert_bias.preset: verylow parse, JSON round-trip, label, and autoBounds [verylow, high]" {
    const t = std.testing;
    // Canonical preset name is `verylow` (rejects `very_low` / `very-low`).
    try t.expectEqual(CacheBiasPreset.verylow, CacheBiasPreset.parse("verylow").?);
    try t.expectEqual(@as(?CacheBiasPreset, null), CacheBiasPreset.parse("very_low"));
    try t.expectEqual(@as(?CacheBiasPreset, null), CacheBiasPreset.parse("very-low"));
    try t.expectEqualStrings("verylow", CacheBiasPreset.verylow.wireName());
    try t.expectEqual(@as(usize, 7), cache_bias_choices.len);

    const parsed = try ExpertCacheBias.parse("verylow");
    try t.expect(parsed.isActive());
    try t.expectEqualStrings("verylow", parsed.presetName().?);
    var lbuf: [32]u8 = undefined;
    try t.expectEqualStrings("verylow", parsed.formatLabel(&lbuf));
    const jv = parsed.toJsonValue();
    try t.expectEqualStrings("verylow", jv.string);
    try t.expectEqual(parsed, ExpertCacheBias.fromJsonValue(jv).?);

    // Unified scale values & strict monotonicity.
    try t.expect(CacheBiasScale.unified.isValidMonotonic());
    try t.expectEqual(@as(f32, 0.20), CacheBiasScale.unified.resolve(.verylow));
    try t.expectEqual(@as(f32, 0.40), CacheBiasScale.unified.resolve(.low));
    try t.expectEqual(@as(f32, 0.70), CacheBiasScale.unified.resolve(.medium));
    try t.expectEqual(@as(f32, 1.20), CacheBiasScale.unified.resolve(.high));
    try t.expectEqual(@as(f32, 2.00), CacheBiasScale.unified.resolve(.max));
    try t.expectEqual(@as(f32, 0.70), CacheBiasScale.unified.resolve(.auto));

    // `autoBounds` MUST walk strictly inside [verylow, high] and NEVER reach `max`.
    const bounds = CacheBiasScale.unified.autoBounds();
    try t.expectEqual(@as(f32, 0.70), bounds.start);
    try t.expectEqual(@as(f32, 0.20), bounds.floor);
    try t.expectEqual(@as(f32, 1.20), bounds.ceiling);
    try t.expect(bounds.ceiling < CacheBiasScale.unified.max);

    // Non-finite programmatic `.raw` values sanitize safely to 0 / "off".
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |bad| {
        const b: ExpertCacheBias = .{ .raw = bad };
        try t.expectEqual(@as(f32, 0.0), b.resolve(CacheBiasScale.unified));
        try t.expectEqualStrings("off", b.toJsonValue().string);
    }
}

test "expert_bias.preset: BiasLayoutKey -cbias3- formatting and injectivity across all presets and raw" {
    const t = std.testing;
    const StubCfg = struct {
        setting: ExpertCacheBias,
        enabled: bool = true,

        pub fn expertCacheBiasSetting(self: @This()) ExpertCacheBias {
            return self.setting;
        }
        pub fn effectiveExpertCacheBias(self: @This()) f32 {
            if (!self.enabled) return 0;
            return self.setting.resolve(CacheBiasScale.unified);
        }
    };

    // `.off` and disabled configs emit empty suffix.
    var sbuf: [64]u8 = undefined;
    const k_off = BiasLayoutKey.fromConfig(StubCfg{ .setting = .off });
    try t.expect(k_off.eql(.off));
    try t.expectEqualStrings("", try k_off.formatSuffix(&sbuf));
    try t.expect(BiasLayoutKey.fromConfig(StubCfg{ .setting = .{ .preset = .medium }, .enabled = false }).eql(.off));

    // All active presets + same-value raw floats produce pairwise distinct keys and suffixes.
    const configs = [_]StubCfg{
        .{ .setting = .off },
        .{ .setting = .{ .preset = .verylow } },
        .{ .setting = .{ .preset = .low } },
        .{ .setting = .{ .preset = .medium } },
        .{ .setting = .{ .preset = .high } },
        .{ .setting = .{ .preset = .max } },
        .{ .setting = .{ .preset = .auto } },
        .{ .setting = .{ .raw = 0.20 } },
        .{ .setting = .{ .raw = 0.40 } },
        .{ .setting = .{ .raw = 0.70 } },
        .{ .setting = .{ .raw = 1.20 } },
        .{ .setting = .{ .raw = 2.00 } },
    };
    var keys: [configs.len]BiasLayoutKey = undefined;
    var bufs: [configs.len][64]u8 = undefined;
    var strs: [configs.len][]const u8 = undefined;
    for (configs, 0..) |cfg, i| {
        keys[i] = BiasLayoutKey.fromConfig(cfg);
        strs[i] = try keys[i].formatSuffix(&bufs[i]);
        // Also test appendSuffix matches formatSuffix byte-for-byte.
        var w = std.Io.Writer.fixed(&sbuf);
        try keys[i].appendSuffix(&w);
        try t.expectEqualStrings(strs[i], w.buffered());
    }
    for (0..configs.len) |i| {
        for (i + 1..configs.len) |j| {
            try t.expect(!keys[i].eql(keys[j]));
            try t.expect(!std.mem.eql(u8, strs[i], strs[j]));
        }
    }
    try t.expect(std.mem.startsWith(u8, strs[1], "-cbias3-p1-"));
    try t.expect(std.mem.startsWith(u8, strs[6], "-cbias3-a"));
    try t.expect(std.mem.startsWith(u8, strs[7], "-cbias3-r"));
}
