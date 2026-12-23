//! Monolithic / owner-unit backend table for `kv_cache_io.o`.
//!
//! Imported ONLY by `kv_cache_io_unit.zig`, `kv_cache_io_exports.zig`, monolithic roots, and test roots.
//! Non-`kv_cache_io` units declare `pub const kv_cache_io_backend = struct {};` on their root so
//! none of the 21 KV implementation files enter their import closures.
pub const disk_placement = @import("disk_placement.zig");
pub const kv_disk_cache = @import("kv_disk_cache.zig");
pub const kv_disk_fs = @import("kv_disk_fs.zig");
pub const kv_disk_index = @import("kv_disk_index.zig");
pub const kv_disk_persist = @import("kv_disk_persist.zig");
pub const kv_disk_restore = @import("kv_disk_restore.zig");
pub const kv_disk_writer = @import("kv_disk_writer.zig");
pub const prefix_store = @import("prefix/store.zig");
pub const prefix_cache = @import("prefix_cache.zig");
pub const prefix_cache_evict = @import("prefix_cache_evict.zig");
pub const restore_dump = @import("restore_dump.zig");
pub const kv_offload = @import("kv_offload/mod.zig");
pub const kv_offload_store = @import("kv_offload/store.zig");
pub const kv_offload_pool = @import("kv_offload/pool.zig");
pub const kv_offload_window = @import("kv_offload/window.zig");
pub const kv_offload_io = @import("kv_offload/io_engine.zig");
