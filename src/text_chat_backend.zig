//! Direct in-process backend for `src/text_chat.zig` in monolithic (`-Dunits=false`),
//! test, and `text_chat.o` compilation roots.
//!
//! NEVER imported by caller `.o` units (`host`, `engine`, `server_api`, `media`, `engram`,
//! per-arch units, or `bento*` units) under `-Dunits=true`!
pub const fns = @import("text_chat_exports.zig").fns;
