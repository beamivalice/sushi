//! Pure JSON RoPE geometry extraction (`RopeFacts`, `ropeFacts`), shared by `model_parse.zig`
//! and `model_discovery.zig` without pulling `model_discovery.zig` / `pack_state.zig` into arch units.
const std = @import("std");

pub const RopeFacts = struct {
    /// The window a YaRN factor extends from: the declared original window of a YaRN config, else its own.
    native: u32 = 0,
    window: u32 = 0,
    yarn: bool = false,
    factor: f32 = 0,

    /// The window the config serves by itself, as `ModelConfig.contextCap` derives it.
    pub fn cap(self: RopeFacts) u32 {
        if (!self.yarn or self.factor <= 0) return self.window;
        const scaled: f64 = @floor(@as(f64, @floatFromInt(self.native)) * self.factor);
        const widened: u32 = if (scaled >= @as(f64, @floatFromInt(std.math.maxInt(u32)))) std.math.maxInt(u32) else @intFromFloat(scaled);
        return if (self.window == 0) widened else @min(widened, self.window);
    }
};

fn jsonU32(obj: std.json.ObjectMap, key: []const u8) u32 {
    const v = obj.get(key) orelse return 0;
    return if (v == .integer and v.integer > 0) std.math.cast(u32, v.integer) orelse 0 else 0;
}

/// `cfg` is the text block (`text_config`, else the root).
pub fn ropeFacts(cfg: std.json.ObjectMap) RopeFacts {
    var out: RopeFacts = .{ .window = jsonU32(cfg, "max_position_embeddings") };
    out.native = out.window;
    const rp = cfg.get("rope_parameters") orelse return out;
    if (rp != .object) return out;
    const t = rp.object.get("rope_type") orelse return out;
    if (t != .string or !std.mem.eql(u8, t.string, "yarn")) return out;
    out.yarn = true;
    if (rp.object.get("factor")) |f| out.factor = switch (f) {
        .integer => |i| @floatFromInt(i),
        .float => |x| @floatCast(x),
        else => 0,
    };
    const orig = jsonU32(rp.object, "original_max_position_embeddings");
    if (orig > 0) out.native = orig;
    return out;
}
