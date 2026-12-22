const std = @import("std");
const mlx = @import("tensor.zig");
const model_mod = @import("model.zig");
const model_weights = @import("model_weights.zig");
const arch_media = @import("arch/media.zig");
const vision_emb_cache = @import("vision_emb_cache.zig");
const log = @import("log.zig");
const load_clock = @import("load_clock.zig");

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

    /// `--vision-dynamic` state; null for a resident tower.
    dynamic: ?Dynamic = null,

    pub const Dynamic = struct {
        config: ModelConfig,
        model_dir: []u8,
        weights: ?Weights = null,
        refs: u32 = 0,
        mu: std.Io.Mutex = .init,
    };

    pub fn initDetached(allocator: std.mem.Allocator, config: ModelConfig, model_dir: []const u8) !VisionEncoder {
        const budget = vision_emb_cache.defaultBudgetBytes(@import("status.zig").getTotalMemBytes());
        return .{
            .allocator = allocator,
            .s = mlx.engine.stream(),
            .tower = null,
            .emb_cache = vision_emb_cache.VisionEmbCache.init(allocator, budget),
            .dynamic = .{ .config = config, .model_dir = try allocator.dupe(u8, model_dir) },
        };
    }

    /// Maps the tower for one encode; a resident tower is a no-op. Refcounted: the first attach maps, later ones count.
    pub fn attach(self: *VisionEncoder) !void {
        const d = &(self.dynamic orelse return);
        const io = std.Io.Threaded.global_single_threaded.io();
        d.mu.lockUncancelable(io);
        defer d.mu.unlock(io);
        if (d.refs > 0) {
            d.refs += 1;
            return;
        }
        errdefer {
            if (d.weights) |*w| {
                w.deinit();
                d.weights = null;
            }
            if (self.tower) |*t| {
                t.deinit();
                self.tower = null;
            }
        }
        const t0 = load_clock.now();
        d.weights = try arch_media.loadTowerWeights(self.allocator, io, d.model_dir, &d.config);
        self.tower = try arch_media.Tower.init(self.allocator, d.config, &d.weights.?);
        self.s = self.tower.?.ownStream() orelse mlx.engine.stream();
        d.refs = 1;
        log.info("[vision] dynamic tower attached: {d} MB mapped in {d} ms\n", .{ d.config.vision_attach_bytes >> 20, (load_clock.now() -| t0) / std.time.ns_per_ms });
    }

    /// Drops one attach; the last one frees the tower and its weights and trims the engine pool.
    pub fn detach(self: *VisionEncoder) void {
        const d = &(self.dynamic orelse return);
        const io = std.Io.Threaded.global_single_threaded.io();
        d.mu.lockUncancelable(io);
        defer d.mu.unlock(io);
        if (d.refs == 0) return;
        d.refs -= 1;
        if (d.refs > 0) return;
        if (self.tower) |*t| {
            t.deinit();
            self.tower = null;
        }
        // Engine-owned streams are never freed; drop the detached tower's stream for the engine's.
        self.s = mlx.engine.stream();
        if (d.weights) |*w| {
            w.deinit();
            d.weights = null;
        }
        mlx.engine.trim();
        log.info("[vision] dynamic tower released\n", .{});
    }

    pub fn init(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights) !VisionEncoder {
        const tower = try arch_media.Tower.init(allocator, config, weights);
        const s = tower.ownStream() orelse mlx.engine.stream();
        const budget = vision_emb_cache.defaultBudgetBytes(@import("status.zig").getTotalMemBytes());
        return .{
            .allocator = allocator,
            .s = s,
            .tower = tower,
            .emb_cache = vision_emb_cache.VisionEmbCache.init(allocator, budget),
        };
    }

    pub fn deinit(self: *VisionEncoder) void {
        if (self.dynamic) |*d| {
            while (d.refs > 0) self.detach();
            self.allocator.free(d.model_dir);
        }
        self.emb_cache.deinit();
        if (self.tower) |*t| t.deinit();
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
        return t.supportsVideo();
    }
};
