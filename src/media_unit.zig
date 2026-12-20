//! Media, Vision, VisionQueue, and WebP compilation unit (`media.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `host.o`, `engine.o`, `engram.o`, `cooler.o`, `exl3.o`,
//! per-arch `.o` units, and `bento*.o`. Owns `src/request_media.zig`, `src/vision.zig`,
//! `src/vision_queue.zig`, `src/vision_common.zig`, and `src/webp/**`, exporting hidden
//! C-ABI `sushi_media_*` and `sushi_webp_*` symbols consumed by `host.o` and `engine.o`.
pub const sushi_unit = .media;

// What `sushi_exl3` and `module_root` read from this unit root.
pub const mlx = @import("mlx.zig");
pub const io_util = @import("io_util.zig");
pub const log = @import("log.zig");
pub const unit_split = @import("unit_split.zig");
pub const unit_call = @import("unit_call.zig");
pub const media_backend = @import("media_backend.zig");
pub const engram_backend = struct {};
pub const engine_backend = struct {};
pub const arch_registry_test = struct {};

comptime {
    @import("media_exports.zig").exportAll();
    @import("webp").exportAll();
}
