//! Process-wide `.kv_cache_io`-owned cells (`kv_cache_io.o`).
//!
//! Pure zero-tensor leaf (`std`, `shared_cell.zig`, `disk_write_stats.zig`) so client facades
//! (`prefix_cache_client.zig`, `kv_disk_client.zig`, `disk_placement_client.zig`) can inline
//! process-wide flags/stats with zero C-ABI trampoline and zero import of the 21 KV impl files.
const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const disk_write_stats = @import("disk_write_stats.zig");

pub const kv_disk_fs_delete_failures_cell = shared_cell.SharedOwned(.kv_cache_io, std.atomic.Value(u64), "kv_disk_fs_delete_failures", .init(0));
pub const kv_disk_index_cut_write_failures_cell = shared_cell.SharedOwned(.kv_cache_io, std.atomic.Value(u64), "kv_disk_index_cut_write_failures", .init(0));

/// Test seam: false makes every commit write all its chunks instead of hard-linking a donor's.
pub const KvDiskCacheSharedState = struct {
    chunk_share_override: ?bool = null,
};
pub const kv_disk_cache_state_cell = shared_cell.SharedOwned(.kv_cache_io, KvDiskCacheSharedState, "kv_disk_cache_state", .{});

/// Test-visible observability counters for parallel direct-pread DiskTier restores.
pub const ParallelRestoreStats = struct {
    waves: std.atomic.Value(u64) = .init(0),
    nocache_fds: std.atomic.Value(u64) = .init(0),
    readahead_off_fds: std.atomic.Value(u64) = .init(0),
    symlink_rejections: std.atomic.Value(u64) = .init(0),
    emfile_fallbacks: std.atomic.Value(u64) = .init(0),
};
pub const KvDiskRestoreSharedState = struct {
    parallel_restore_stats: ParallelRestoreStats = .{},
    test_force_sequential: std.atomic.Value(bool) = .init(false),
    test_force_emfile: std.atomic.Value(bool) = .init(false),
};
pub const kv_disk_restore_state_cell = shared_cell.SharedOwned(.kv_cache_io, KvDiskRestoreSharedState, "kv_disk_restore_state", .{});

/// Test seam: forces SSD-first mode off (or on); null = on, armed only where `ModelConfig.ssdFirstCapable()`.
pub const PrefixCacheSharedState = struct {
    ssd_first_override: ?bool = null,
    disk_write_through_override: ?bool = null,
    restore_move_override: ?bool = null,
};
pub const prefix_cache_state_cell = shared_cell.SharedOwned(.kv_cache_io, PrefixCacheSharedState, "prefix_cache_state", .{});

pub const DiskPlacementSharedState = struct {
    test_ssm_write_qsa_aux: bool = false,
    test_qsa_overlay_mismatch: bool = false,
};
pub const disk_placement_state_cell = shared_cell.SharedOwned(.kv_cache_io, DiskPlacementSharedState, "disk_placement_state", .{});

pub const RestoreDumpSharedState = struct {
    dump_restore_override: ?[]const u8 = null,
    dump_seq: std.atomic.Value(u64) = .init(0),
    dump_dir_cached: ?[]const u8 = null,
    dump_dir_read: bool = false,
};
pub const restore_dump_state_cell = shared_cell.SharedOwned(.kv_cache_io, RestoreDumpSharedState, "restore_dump_state", .{});

pub const cells = .{
    kv_disk_fs_delete_failures_cell,
    kv_disk_index_cut_write_failures_cell,
    kv_disk_cache_state_cell,
    kv_disk_restore_state_cell,
    prefix_cache_state_cell,
    disk_placement_state_cell,
    restore_dump_state_cell,
    disk_write_stats.state_cell,
};
