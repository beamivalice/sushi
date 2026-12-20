const std = @import("std");
const mlx = @import("mlx.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const arch_media = @import("arch/media.zig");
const vision_emb_cache = @import("vision_emb_cache.zig");

const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;

/// The resident image tower of a served model: exactly one patch-grid ViT of the arch that claims the config,
/// owning its own weights and GPU stream.
pub const VisionEncoder = struct {
    allocator: std.mem.Allocator,
    /// Stream the patch arrays are made for and the per-image embeddings are joined on: the tower's own when it
    /// brings one.
    s: mlx.mlx_stream,
    tower: ?arch_media.Tower = null,
    /// Per-model host-RAM LRU cache for encoded image soft-token rows (inference thread only; freed on unload).
    emb_cache: vision_emb_cache.VisionEmbCache = .{},

    pub fn init(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights) !VisionEncoder {
        const tower = try arch_media.Tower.init(allocator, config, weights);
        const budget = vision_emb_cache.defaultBudgetBytes(@import("status.zig").getTotalMemBytes());
        return .{
            .allocator = allocator,
            .s = tower.ownStream() orelse mlx.mlx_default_gpu_stream_new(),
            .tower = tower,
            .emb_cache = vision_emb_cache.VisionEmbCache.init(allocator, budget),
        };
    }

    pub fn deinit(self: *VisionEncoder) void {
        self.emb_cache.deinit();
        if (self.tower) |*t| t.deinit();
        _ = mlx.mlx_stream_free(self.s);
    }

    /// Encode one image: `patches` is the processor's pixel_values [N, feat];
    /// `grid_h/grid_w` is the full patch grid. Returns [1, N/merge², out_hidden]
    /// (DeepSeek: the whole span, delimiters included).
    pub fn forwardPatches(self: *VisionEncoder, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        if (self.tower) |*t| return t.forward(patches, grid_h, grid_w);
        return error.NoPatchGridEncoder;
    }

    /// Whether the tower writes a request's image rows into the request's own buffer (`arch/media.zig` `writesMedia`).
    pub fn writesMedia(self: *const VisionEncoder) bool {
        return if (self.tower) |*t| t.writesMedia() else false;
    }

    /// Encode one VIDEO: `patches` holds `grid_t` temporal-patch groups'
    /// pixel_values concatenated (see `vision_common.buildPixelValuesVideo`).
    /// Only some towers have a video path.
    pub fn forwardVideoPatches(self: *VisionEncoder, patches: mlx.mlx_array, grid_t: u32, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        if (self.tower) |*t| return t.forwardVideo(patches, grid_t, grid_h, grid_w);
        return error.NoVideoEncoder;
    }

    /// Whether the loaded vision tower supports video inputs.
    pub fn supportsVideo(self: *const VisionEncoder) bool {
        const t = &(self.tower orelse return false);
        return switch (t.arch) {
            inline else => |arm| @hasDecl(@TypeOf(arm), "forwardVideo"),
        };
    }
};
