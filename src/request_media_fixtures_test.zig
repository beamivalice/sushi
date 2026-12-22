//! The vision geometries of the served archs for the media tests: their processors, their hand-flagged towers and the
//! processor a wire parse is given.
const arch_media = @import("arch/media.zig");
const chat_mod = @import("text_chat.zig").chat;
const model_mod = @import("model.zig");

pub const vision_modes = [_]chat_mod.VisionPreproc{
    .{ .mode = arch_media.modeNamed("qwen") orelse .none, .patch = 16, .tps = 2, .merge = 2, .min_pixels = 65536, .max_pixels = 1048576 },
};

/// Hand-flagged tower configs (Flash-Next); a row is null when its arch is not in the build.
pub fn towerConfigs() [1]?model_mod.ModelConfig {
    var rows: [1]?model_mod.ModelConfig = .{
        // Qwen3.8 packs: no processor config, so the 1,003,520 px default.
        .{ .has_vision = true, .qwen_vision = true, .qv_heads = 16, .qv_hidden = 1152, .qv_intermediate = 4304, .qv_out_hidden = 2560, .qv_patch = 16, .qv_temporal_patch = 2, .qv_merge = 2 },
    };
    for (&rows) |*row| if (!arch_media.claimed(&row.*.?)) {
        row.* = null;
    };
    return rows;
}

/// The processor the wire-shape parses read images with.
pub const wire_vp: chat_mod.VisionPreproc = .{ .mode = arch_media.modeNamed("qwen") orelse .none, .patch = 16, .tps = 2, .merge = 2 };
