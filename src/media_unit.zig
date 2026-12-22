//! Media, Vision, and VisionQueue compilation unit (`media.o`) under `-Dunits=true`.
//!
//! Compiles in parallel with `host.o`, `engine.o`, `engram.o`, `cooler.o`, `exl3.o`,
//! per-arch `.o` units, and `bento*.o`. Owns `src/request_media.zig`, `src/vision.zig`,
//! `src/vision_queue.zig`, and `src/vision_common.zig`, exporting hidden C-ABI
//! `sushi_media_*` symbols consumed by `host.o` and `engine.o` (`webp.o` links once at root).
pub const sushi_unit = .media;

// What `sushi_trellis` and `module_root` read from this unit root.
pub const tensor = @import("tensor.zig");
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
}
