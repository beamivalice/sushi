//! Direct local Host backend used inside `host.o`, monolithic (`-Dunits=false`), and test
//! builds. Never attached to `server_api.o` under `-Dunits=true` so `src/update.zig`,
//! `src/pack_update.zig`, and `src/loop_download.zig` (and their background threads/globals)
//! stay strictly private to `host.o`.
pub const update = @import("update.zig");
pub const pack_update = @import("pack_update.zig");
pub const loop_download = @import("loop_download.zig");
