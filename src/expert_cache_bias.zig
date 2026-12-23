//! Pure-std `--expert-cache-bias` value types shared across `expert_plan.zig`,
//! `model_settings.zig`, `settings_schema.zig`, and `runtime_cells.zig`.
const std = @import("std");

pub const expert_cache_bias_max: f32 = 2;
pub const cache_bias_choices = [_][]const u8{ "off", "low", "medium", "high", "max", "auto" };

/// Cross-model `--expert-cache-bias` preset names; each arch maps them to native router score units.
pub const CacheBiasPreset = enum {
    off,
    low,
    medium,
    high,
    max,
    /// Starts at `medium` and adapts the target mean from observed decode-width cache hit rates.
    auto,

    pub const choices = cache_bias_choices;

    pub fn parse(raw: []const u8) ?CacheBiasPreset {
        if (std.mem.eql(u8, raw, "off")) return .off;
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

/// Native router-unit penalties for each named cache-bias preset on one architecture.
pub const CacheBiasScale = struct {
    low: f32,
    medium: f32,
    high: f32,
    max: f32,

    pub fn resolve(self: CacheBiasScale, preset: CacheBiasPreset) f32 {
        return switch (preset) {
            .off => 0,
            .low => self.low,
            .medium => self.medium,
            .high => self.high,
            .max => self.max,
            // `auto` starts at the medium target and walks it from live outcomes.
            .auto => self.medium,
        };
    }
};

/// A user-configured `--expert-cache-bias` / `expert_cache_bias`: either a named cross-model preset
/// (`off|low|medium|high|max|auto`) or an explicit raw router penalty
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
            .raw => |r| if (r > 0) @floatCast(r) else 0,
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
            .raw => |r| if (r <= 0)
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
