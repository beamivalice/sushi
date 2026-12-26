//! Lightweight client facade for `src/prefix/store.zig` (`kv_cache_io.o`).
const std = @import("std");
const split = @import("unit_split.zig");
const kv_call = @import("kv_cache_io_call.zig");

const FRAME_HEAD = 12;
pub const state_record_bytes: u64 = FRAME_HEAD + 1 + 8 + 3 * 8;

pub const Options = kv_call.PrefixStoreOptions;
pub const DirEntry = kv_call.PrefixStoreDirEntry;
pub const Stat = kv_call.PrefixStoreStat;

inline fn local() type {
    return @import("module_root").kv_cache_io_backend.prefix_store;
}

pub const Store = if (split.call_kv_cache_io_extern) StoreClient else @import("module_root").kv_cache_io_backend.prefix_store.Store;

pub const StoreClient = opaque {
    pub fn open(allocator: std.mem.Allocator, io: std.Io, root: []const u8, opts: Options) anyerror!*StoreClient {
        if (comptime split.call_kv_cache_io_extern) return @ptrCast(try kv_call.call("ps_open", .{ allocator, io, root, opts }));
        const L = local();
        return @ptrCast(try L.Store.open(allocator, io, root, .{
            .pack_limit = opts.pack_limit,
            .read_only = opts.read_only,
            .compact_min_bytes = opts.compact_min_bytes,
            .sync_journal = opts.sync_journal,
        }));
    }

    pub fn close(self: *StoreClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("ps_close", .{@as(*kv_call.PrefixStoreHandle, @ptrCast(self))});
        const impl: *local().Store = @ptrCast(@alignCast(self));
        impl.close();
    }

    pub fn iterate(self: *StoreClient, allocator: std.mem.Allocator, ns: []const u8) anyerror![]DirEntry {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("ps_list", .{ @as(*kv_call.PrefixStoreHandle, @ptrCast(self)), allocator, ns });
        const impl: *local().Store = @ptrCast(@alignCast(self));
        return @ptrCast(try impl.iterate(allocator, ns));
    }

    pub fn freeEntries(allocator: std.mem.Allocator, entries: []DirEntry) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("ps_freeEntries", .{ allocator, entries });
        for (entries) |e| allocator.free(e.name);
        allocator.free(entries);
    }

    pub fn physicalBytes(self: *StoreClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("ps_physicalBytes", .{@as(*kv_call.PrefixStoreHandle, @ptrCast(self))});
        const impl: *local().Store = @ptrCast(@alignCast(self));
        return impl.physicalBytes();
    }

    pub fn bytesBeyondEmpty(self: *StoreClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("ps_bytesBeyondEmpty", .{@as(*kv_call.PrefixStoreHandle, @ptrCast(self))});
        const impl: *local().Store = @ptrCast(@alignCast(self));
        return impl.bytesBeyondEmpty();
    }

    pub fn stat(self: *StoreClient, path: []const u8) ?Stat {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("ps_stat", .{ @as(*kv_call.PrefixStoreHandle, @ptrCast(self)), path });
        const impl: *local().Store = @ptrCast(@alignCast(self));
        const st = impl.stat(path) orelse return null;
        return .{ .size = st.size, .nlink = st.nlink, .ino = st.ino, .mtime_ns = st.mtime_ns, .is_dir = st.is_dir };
    }
};
