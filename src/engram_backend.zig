//! Direct local Engram backend used inside `engram.o`, monolithic (`-Dunits=false`), and test
//! builds. Never attached to other `-Dunits=true` units so `src/engram.zig` and
//! `src/engram_store.zig` stay completely out of caller caches and compile closures.
pub const store = @import("engram_store.zig");
pub const engram = @import("engram.zig");
