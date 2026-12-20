//! Direct local Media backend used inside `media.o`, monolithic (`-Dunits=false`), and test
//! builds. Never attached to other `-Dunits=true` units so `src/request_media.zig`,
//! `src/vision.zig`, and `src/vision_queue.zig` stay completely out of caller caches and closures.
pub const request_media = @import("request_media.zig");
pub const vision = @import("vision.zig");
pub const vision_queue = @import("vision_queue.zig");
