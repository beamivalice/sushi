//! Zero-behavior data types for SSD prefix-cache admin operations (`Namespace`,
//! `Deleted`, `ClearOutcome`, `ClearRequest`). Kept free of `engine_call.zig`
//! and `billing/static_bill.zig` so `scheduler/state.zig` and `engine_call.zig`
//! do not form a cross-domain cycle with `prefix_cache_ops.zig`.
const std = @import("std");
const disk_placement = @import("disk_placement_client.zig");
const model_registry_mod = @import("model_registry.zig");
const prefix_policy = @import("prefix_policy.zig");

pub const ns_name_len = disk_placement.ns_name_len;

pub const Namespace = struct {
    id: u64,
    bytes: u64 = 0,
    logical_bytes: u64 = 0,
    kvp_bytes: u64 = 0,
    /// Complete entries (a directory holding `meta.json`).
    entries: u32 = 0,
    /// Newest `meta.json` mtime, unix nanoseconds; 0 with no entry.
    newest_ns: i128 = 0,

    pub fn nameBuf(self: Namespace) [ns_name_len]u8 {
        var b: [ns_name_len]u8 = undefined;
        _ = std.fmt.bufPrint(&b, "{x:0>16}", .{self.id}) catch unreachable;
        return b;
    }
};

pub const Deleted = struct {
    namespaces: u32 = 0,
    bytes: u64 = 0,
    /// Namespaces another process's live tier holds the lock of.
    skipped_live: u32 = 0,
    /// Namespace-named symlinks, left alone.
    refused_links: u32 = 0,
};

pub const ClearOutcome = enum { cleared, busy, not_loaded };

pub const ClearTier = enum { all, ram, ssd };
pub const ClearRequest = struct {
    entry: *model_registry_mod.LoadedModel,
    action: enum { clear, set_cap, clear_kvp } = .clear,
    tier: ClearTier = .all,
    /// `set_cap`: the new operator ceiling; the tier re-derives its budget and evicts down to it.
    cap_bytes: u64 = 0,
    /// `set_cap`: when set, published atomically onto `entry.config.prefix_cache` on the inference thread.
    disk_ask: ?prefix_policy.DiskCacheAsk = null,
    outcome: ClearOutcome = .not_loaded,
    freed_bytes: u64 = 0,
    ram_freed_bytes: u64 = 0,
    vision_freed_bytes: u64 = 0,
    entries_removed: u32 = 0,
    shutdown: bool = false,
    done: bool = false,
    done_mu: std.Io.Mutex = .init,
    done_cond: std.Io.Condition = .init,
};
