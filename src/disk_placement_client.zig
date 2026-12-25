//! Lightweight client facade for `src/disk_placement.zig` (`kv_cache_io.o`).
const std = @import("std");
const err_name = @import("err_name.zig");
const prefix_policy = @import("prefix_policy.zig");
const kv_cells = @import("kv_cache_io_cells.zig");
const split = @import("unit_split.zig");
const kv_call = @import("kv_cache_io_call.zig");

pub const FLUSH_PIECE_BYTES = prefix_policy.FLUSH_PIECE_BYTES;
pub const MAX_FLUSH_PIECES = prefix_policy.MAX_FLUSH_PIECES;
pub const DISK_FREE_RESERVE = prefix_policy.DISK_FREE_RESERVE;
pub const freeDiskRoom = prefix_policy.freeDiskRoom;
pub const diskBudgetFromFreeSpace = prefix_policy.diskBudgetFromFreeSpace;
pub const DEFAULT_DISK_CAP = prefix_policy.DEFAULT_DISK_CAP;
pub const DEFAULT_DISK_SLACK = prefix_policy.DEFAULT_DISK_SLACK;
pub const DiskBound = prefix_policy.DiskBound;
pub const DefaultDiskBudget = prefix_policy.DefaultDiskBudget;
pub const resolveDiskBudget = prefix_policy.resolveDiskBudget;
pub const allocatingDiskLine = prefix_policy.allocatingDiskLine;
pub const diskUsageLine = prefix_policy.diskUsageLine;
pub const diskOffLine = prefix_policy.diskOffLine;
pub const VolumeSpace = prefix_policy.VolumeSpace;
pub const CacheVolume = prefix_policy.CacheVolume;
pub const SpaceProbeFn = prefix_policy.SpaceProbeFn;
pub const InodeSet = prefix_policy.InodeSet;
pub const isEntryDirName = prefix_policy.isEntryDirName;
pub const isPrivateRootName = prefix_policy.isPrivateRootName;
pub const ns_name_len = prefix_policy.ns_name_len;
pub const isNamespaceName = prefix_policy.isNamespaceName;
pub const namespaceId = prefix_policy.namespaceId;
pub const namespaceOfRoot = prefix_policy.namespaceOfRoot;

pub const SharedState = kv_cells.DiskPlacementSharedState;
pub const state_cell = kv_cells.disk_placement_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

inline fn local() type {
    return @import("module_root").kv_cache_io_backend.disk_placement;
}

pub fn volumeSpace(path: []const u8) ?VolumeSpace {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_volumeSpace", .{path});
    return local().volumeSpace(path);
}

pub fn volumeSpaceNear(path: []const u8) ?VolumeSpace {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_volumeSpaceNear", .{path});
    return local().volumeSpaceNear(path);
}

pub fn kvOffloadDir(override_dir: ?[]const u8, buf: *[std.fs.max_path_bytes]u8) []const u8 {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_kvOffloadDir", .{ override_dir, buf });
    return local().kvOffloadDir(override_dir, buf);
}

pub fn cacheVolume(allocator: std.mem.Allocator) anyerror!CacheVolume {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_cacheVolume", .{allocator});
    return local().cacheVolume(allocator);
}

pub fn cacheVolumeAt(allocator: std.mem.Allocator, base: []const u8, explicit: bool) anyerror!CacheVolume {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_cacheVolumeAt", .{ allocator, base, explicit });
    return local().cacheVolumeAt(allocator, base, explicit);
}

pub fn lockRoot(io: std.Io, root_abs: []const u8) anyerror!?std.Io.File {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_lockRoot", .{ io, root_abs });
    return local().lockRoot(io, root_abs);
}

pub fn lockNamespaceGate(io: std.Io, base_abs: []const u8, fingerprint: []const u8) anyerror!std.Io.File {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_lockNamespaceGate", .{ io, base_abs, fingerprint });
    return local().lockNamespaceGate(io, base_abs, fingerprint);
}

pub fn rootIsLive(io: std.Io, root_abs: []const u8) bool {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_rootIsLive", .{ io, root_abs });
    return local().rootIsLive(io, root_abs);
}

pub fn namespaceIsLive(io: std.Io, ns_abs: []const u8) bool {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_namespaceIsLive", .{ io, ns_abs });
    return local().namespaceIsLive(io, ns_abs);
}

pub fn privateRootIsLive(io: std.Io, ns_abs: []const u8) bool {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_privateRootIsLive", .{ io, ns_abs });
    return local().privateRootIsLive(io, ns_abs);
}

pub fn tierBytes(io: std.Io, base_dir: []const u8, fingerprint: []const u8) u64 {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_tierBytes", .{ io, base_dir, fingerprint });
    return local().tierBytes(io, base_dir, fingerprint);
}

pub fn dirBytes(io: std.Io, dir_abs: []const u8, seen: *InodeSet) u64 {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_dirBytes", .{ io, dir_abs, seen });
    return local().dirBytes(io, dir_abs, seen);
}

pub fn deleteTreeAbsolute(io: std.Io, dir_abs: []const u8) void {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_deleteTreeAbsolute", .{ io, dir_abs });
    return local().deleteTreeAbsolute(io, dir_abs);
}

pub fn indexShardSet(io: std.Io, dir: std.Io.Dir) ?std.StringHashMapUnmanaged(void) {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_indexShardSet", .{ io, dir });
    return local().indexShardSet(io, dir);
}

pub fn freeShardSet(set: *std.StringHashMapUnmanaged(void)) void {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_freeShardSet", .{set});
    return local().freeShardSet(set);
}

pub fn modelFingerprint(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) anyerror![]u8 {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_modelFingerprint", .{ allocator, io, model_dir });
    return local().modelFingerprint(allocator, io, model_dir);
}

pub fn modelFingerprintWithLayout(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, layout: ?[]const u8) anyerror![]u8 {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_modelFingerprintWithLayout", .{ allocator, io, model_dir, layout });
    return local().modelFingerprintWithLayout(allocator, io, model_dir, layout);
}

pub fn modelFingerprintFor(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, layout: ?[]const u8, yarn_factor: ?u8) anyerror![]u8 {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_modelFingerprintFor", .{ allocator, io, model_dir, layout, yarn_factor });
    return local().modelFingerprintFor(allocator, io, model_dir, layout, yarn_factor);
}

pub fn defaultBaseDir(allocator: std.mem.Allocator) anyerror![]u8 {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_defaultBaseDir", .{allocator});
    return local().defaultBaseDir(allocator);
}

pub fn kvOffloadInitError(dir: []const u8, err: anyerror) anyerror {
    if (comptime split.call_kv_cache_io_extern) {
        kv_call.call("dp_kvOffloadInitError", .{ dir, err_name.format(err) }) catch |e| return e;
        return err;
    }
    return local().kvOffloadInitError(dir, err);
}

pub fn sweepBase(allocator: std.mem.Allocator, io: std.Io, base_dir: []const u8, keep_root: []const u8, sibling_budget: u64) void {
    if (comptime split.call_kv_cache_io_extern) return kv_call.call("dp_sweepBase", .{ allocator, io, base_dir, keep_root, sibling_budget });
    return local().sweepBase(allocator, io, base_dir, keep_root, sibling_budget);
}
