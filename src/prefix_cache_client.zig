//! Lightweight layout-verified client facade for `src/prefix_cache.zig` (`kv_cache_io.o`).
const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const kv_quant = @import("kv_quant.zig");
const cache_stats = @import("cache_stats.zig");
const err_name = @import("err_name.zig");
const arch_handles = @import("arch/handles.zig");
const prefix_vtable = @import("arch/prefix_vtable.zig");
const prefix_policy = @import("prefix_policy.zig");
const prefix_cache_types = @import("prefix_cache_types.zig");
const kv_disk_client = @import("kv_disk_client.zig");
const kv_cells = @import("kv_cache_io_cells.zig");
const split = @import("unit_split.zig");
const kv_call = @import("kv_cache_io_call.zig");

pub const MIN_CANCELLED_COMMIT_TOKENS = prefix_cache_types.MIN_CANCELLED_COMMIT_TOKENS;
pub const MIN_TRIMMED_VICTIM_TOKENS = prefix_cache_types.MIN_TRIMMED_VICTIM_TOKENS;
pub const RING_RESTORE_MIN_TOKENS = prefix_cache_types.RING_RESTORE_MIN_TOKENS;
pub const RING_CHECKPOINT_MAX = prefix_cache_types.RING_CHECKPOINT_MAX;
pub const RING_CHECKPOINT_RAM_KEEP = prefix_cache_types.RING_CHECKPOINT_RAM_KEEP;
pub const RING_MARKS_MAX = prefix_cache_types.RING_MARKS_MAX;
pub const RING_MARK_TOKEN = prefix_cache_types.RING_MARK_TOKEN;
pub const SLOT_RING_CHECKPOINTS = prefix_cache_types.SLOT_RING_CHECKPOINTS;
pub const MissKind = prefix_cache_types.MissKind;
pub const MatchProbe = prefix_cache_types.MatchProbe;
pub const missKind = prefix_cache_types.missKind;
pub const TrimDecline = prefix_cache_types.TrimDecline;
pub const CommitStatus = prefix_cache_types.CommitStatus;
pub const DiskArm = prefix_cache_types.DiskArm;
pub const PendingRestore = prefix_cache_types.PendingRestore;
pub const LookupResult = prefix_cache_types.LookupResult;
pub const SlotRingCps = prefix_cache_types.SlotRingCps;
pub const MediaSpan = prefix_cache_types.MediaSpan;
pub const chainKey = prefix_cache_types.chainKey;
pub const crossKeyBoundary = prefix_cache_types.crossKeyBoundary;
pub const mediaShareLimit = prefix_cache_types.mediaShareLimit;
pub const MediaRule = prefix_cache_types.MediaRule;
pub const RespelledPrompt = prefix_cache_types.RespelledPrompt;
pub const diskTextLen = prefix_cache_types.diskTextLen;
pub const MediaStamp = prefix_cache_types.MediaStamp;
pub const truncatedMediaKey = prefix_cache_types.truncatedMediaKey;
pub const Entry = prefix_cache_types.Entry;
pub const Checkout = prefix_cache_types.Checkout;
pub const Recurrent = prefix_cache_types.Recurrent;
pub const RamMatch = prefix_cache_types.RamMatch;
pub const CHECKPOINT_HOT_KEPT = prefix_cache_types.CHECKPOINT_HOT_KEPT;
pub const SpecAdopt = prefix_cache_types.SpecAdopt;
pub const specAdoptPlan = prefix_cache_types.specAdoptPlan;
pub const PendingDiskFlush = prefix_cache_types.PendingDiskFlush;
pub const SpecSnap = prefix_cache_types.SpecSnap;
pub const SpecCommit = prefix_cache_types.SpecCommit;
pub const SpecTarget = prefix_cache_types.SpecTarget;
pub const EvictionReport = prefix_cache_types.EvictionReport;
pub const CommitMeta = prefix_cache_types.CommitMeta;
pub const DiskSync = prefix_cache_types.DiskSync;
pub const unlimited_entries = prefix_cache_types.unlimited_entries;
pub const RestoreKey = prefix_cache_types.RestoreKey;
pub const RestoreMatch = prefix_cache_types.RestoreMatch;

pub fn ringMarkPositions(prompt: []const u32, restored: usize, mark_id: u32, out: *[RING_MARKS_MAX]usize) []usize {
    return prefix_policy.ringMarkPositions(prompt, restored, mark_id, prefix_policy.SWA_RING_CHECKPOINT_BACKOFF, out);
}

pub const SharedState = kv_cells.PrefixCacheSharedState;
pub const state_cell = kv_cells.prefix_cache_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn ssdFirstEnabled() bool {
    return shared().ssd_first_override orelse true;
}

pub fn restoreMoveEnabled() bool {
    return shared().restore_move_override orelse true;
}

pub fn ssdFirstActive(ssd_first_capable: bool, kv_offload_active: bool, has_disk: bool, ram_enabled: bool) bool {
    return has_disk and ssdFirstEnabled() and (ssd_first_capable or kv_offload_active or !ram_enabled);
}

pub fn diskWriteThroughEnabled() bool {
    if (@import("build_options").test_seams) {
        return shared().disk_write_through_override orelse prefix_policy.diskWriteThroughEnv();
    }
    return prefix_policy.diskWriteThroughEnv();
}

pub fn lazyDiskPersistActive(has_disk: bool, ram_enabled: bool, ssd_first: bool) bool {
    return prefix_policy.lazyDiskPersistActive(has_disk, ram_enabled, ssd_first, diskWriteThroughEnabled());
}

pub fn restoreLogLine(buf: []u8, tag: []const u8, matched: usize, prompt_len: usize, tier: []const u8, restore_ms: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s} reused {d} of {d} prompt tokens from {s}, prefilling {d}; lookup and restore {d} ms", .{ tag, matched, prompt_len, tier, prompt_len - matched, restore_ms });
}

inline fn local() type {
    return @import("module_root").kv_cache_io_backend.prefix_cache;
}

pub const HotCacheGauge = struct {
    resident: std.atomic.Value(u64) = .init(0),
    reclaimable: std.atomic.Value(u64) = .init(0),
    mu: std.Io.Mutex = .init,
    digests: []prefix_cache_types.EntryDigest = &.{},
    digest_residency: u64 = 0,

    pub fn publish(self: *HotCacheGauge, allocator: std.mem.Allocator, io: std.Io, hc: ?*const HotPrefixCache) void {
        self.publishWithExtra(allocator, io, hc, 0);
    }

    pub fn publishWithExtra(self: *HotCacheGauge, allocator: std.mem.Allocator, io: std.Io, hc: ?*const HotPrefixCache, extra_resident: u64) void {
        const residency: u64 = (if (hc) |c| c.residentBytes() else 0) +| extra_resident;
        const evictable: u64 = if (hc) |c| c.evictableBytes() else 0;
        self.resident.store(residency, .monotonic);
        self.reclaimable.store(if (hc) |c| c.reclaimableBytes() else 0, .monotonic);
        const fresh_opt: ?[]prefix_cache_types.EntryDigest = if (hc) |c| (c.digestsAlloc(allocator) catch null) else &.{};
        const fresh: []prefix_cache_types.EntryDigest = fresh_opt orelse &.{};
        const digest_residency: u64 = if (fresh_opt != null) evictable else 0;
        self.mu.lockUncancelable(io);
        const old = self.digests;
        self.digests = fresh;
        self.digest_residency = digest_residency;
        self.mu.unlock(io);
        if (old.len > 0) allocator.free(old);
    }

    pub fn reclaimableFor(self: *HotCacheGauge, io: std.Io, prompt_tokens: []const u32) u64 {
        const fp = prefix_cache_types.prefixFingerprint(prompt_tokens);
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return prefix_cache_types.reclaimableFromDigests(self.digests, self.digest_residency, fp);
    }

    pub fn reset(self: *HotCacheGauge, allocator: std.mem.Allocator) void {
        const io = std.Io.Threaded.global_single_threaded.io();
        self.mu.lockUncancelable(io);
        const old = self.digests;
        self.digests = &.{};
        self.digest_residency = 0;
        self.resident.store(0, .release);
        self.reclaimable.store(0, .release);
        self.mu.unlock(io);
        if (old.len > 0) allocator.free(old);
    }
};

pub const HotPrefixCache = if (split.call_kv_cache_io_extern) HotPrefixCacheClient else @import("module_root").kv_cache_io_backend.prefix_cache.HotPrefixCache;

pub const HotPrefixCacheClient = struct {
    pub inline fn toOpaque(self: *HotPrefixCacheClient) *prefix_cache_types.HotPrefixCacheOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *prefix_cache_types.HotPrefixCacheOpaque) *HotPrefixCacheClient {
        return @ptrCast(@alignCast(p));
    }

    entries: std.ArrayList(Entry),
    max_entries: u32,
    max_kv_bytes: u64,
    ssm_checkpoint_max: u32 = 0,
    lean_points: ?prefix_vtable.LeanPoints = null,
    current_kv_bytes: u64,
    allocator: std.mem.Allocator,
    counter: u64 = 0,
    disk: ?kv_disk_client.DiskTierClient = null,
    arrays_on: ?mlx.mlx_stream = null,
    disk_dirty: bool = false,
    pending_restore: ?PendingRestore = null,
    last_restored_entry_id: u64 = 0,
    last_restored_snapshot_gen: u64 = 0,
    last_restored_shared: usize = 0,
    last_restored_disk_id: ?u64 = null,
    last_restored_held: bool = false,
    last_restored_live: bool = false,
    arch: arch_handles.PrefixCacheState = .{},
    qsa_history_required: bool = false,
    cp_thin: ssm_cache.ThinPolicy = .min_span,
    hybrid: bool = false,
    ram_enabled: bool = true,
    seats_ram_enabled: bool = false,
    seat_ram_cap: u64 = 0,
    ssd_first: bool = false,
    ssd_idle_mem: u64 = 0,
    session_floor: u32 = 1,
    pending_disk: ?PendingDiskFlush = null,
    disk_only_written_id: ?u64 = null,
    disk_only_written_seq: u64 = 0,
    lazy_disk_persist: bool = false,
    lazy_deferred_commits: u64 = 0,
    lazy_eviction_spills: u64 = 0,
    lazy_flush_writes: u64 = 0,
    deferred_evicts: std.Deque(Entry) = .empty,
    restore_pin_min_bytes: u64 = prefix_policy.RESTORE_PIN_MIN_BYTES,

    pub const CommitMeta = prefix_cache_types.CommitMeta;
    pub const DiskSync = prefix_cache_types.DiskSync;
    pub const Restored = prefix_cache_types.Restored;
    pub const EntryDigest = prefix_cache_types.EntryDigest;
    pub const DIGEST_PREFIX_TOKENS = prefix_cache_types.DIGEST_PREFIX_TOKENS;
    pub const prefixFingerprint = prefix_cache_types.prefixFingerprint;
    pub const reclaimableFromDigests = prefix_cache_types.reclaimableFromDigests;
    pub const highestCheckpointAtOrBelow = prefix_cache_types.highestCheckpointAtOrBelow;
    pub const resetSsmEntries = prefix_cache_types.resetSsmEntries;
    pub const freeEntryOwnedState = prefix_cache_types.freeEntryOwnedState;
    pub const RestoreKey = prefix_cache_types.RestoreKey;
    pub const RestoreMatch = prefix_cache_types.RestoreMatch;
    pub const RespelledPrompt = prefix_cache_types.RespelledPrompt;

    pub fn wholeTakeEligible(entry_tokens: usize, shared_tokens: usize) bool {
        return shared_tokens > 0 and shared_tokens == entry_tokens;
    }
    pub fn movable(move_enabled: bool, pending_disk: bool) bool {
        return move_enabled and !pending_disk;
    }
    pub fn upFrontTakeEligible(ssd_first: bool, has_slot: bool, move_enabled: bool, pending_disk: bool, entry_tokens: usize, shared_tokens: usize) bool {
        return ssd_first and has_slot and movable(move_enabled, pending_disk) and wholeTakeEligible(entry_tokens, shared_tokens);
    }

    pub fn init(allocator: std.mem.Allocator, max_entries: u32) HotPrefixCacheClient {
        return initWithMem(allocator, max_entries, 0);
    }

    pub fn initWithMem(allocator: std.mem.Allocator, max_entries: u32, max_kv_bytes: u64) HotPrefixCacheClient {
        return .{
            .entries = std.ArrayList(Entry).empty,
            .max_entries = max_entries,
            .ram_enabled = max_entries > 0,
            .max_kv_bytes = max_kv_bytes,
            .current_kv_bytes = 0,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *HotPrefixCacheClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_deinit", .{@as(*kv_call.HotPrefixCacheHandle, @ptrCast(self))});
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.deinit();
    }

    pub fn shouldUse(checkpoints_required: bool, has_ssm_layers: bool, enable_ssm_checkpoints: bool) bool {
        if (checkpoints_required) return enable_ssm_checkpoints;
        if (has_ssm_layers and !enable_ssm_checkpoints) return false;
        return true;
    }

    pub fn bumpCounter(self: *HotPrefixCacheClient) u64 {
        return prefix_cache_types.bumpCounter(&self.counter);
    }

    pub fn arraysStream(self: *const HotPrefixCacheClient) mlx.mlx_stream {
        return prefix_cache_types.arraysStream(self.arrays_on);
    }

    pub fn lastRestoredTier(self: *const HotPrefixCacheClient) cache_stats.Source {
        if (self.last_restored_live or self.last_restored_disk_id == null) return .hot;
        return if (self.last_restored_held) .held else .ssd;
    }

    pub fn lazyDiskPersist(self: *const HotPrefixCacheClient) bool {
        return self.lazy_disk_persist and lazyDiskPersistActive(self.disk != null, self.ram_enabled, self.ssd_first);
    }

    pub fn hasDirtyEntries(self: *const HotPrefixCacheClient) bool {
        if (self.disk == null) return false;
        if (self.disk_dirty or self.pending_disk != null or self.deferred_evicts.len > 0) return true;
        for (self.entries.items) |*e| {
            if (e.isDiskDirty() and e.checkout == null) return true;
        }
        return false;
    }

    pub fn stagedHostBytes(self: *HotPrefixCacheClient) u64 {
        const d = if (self.disk) |*dd| dd else return 0;
        return d.stagedHostBytes();
    }

    pub fn residentBytes(self: *const HotPrefixCacheClient) u64 {
        return self.current_kv_bytes;
    }

    pub fn evictableBytes(self: *const HotPrefixCacheClient) u64 {
        var checked_out: u64 = 0;
        for (self.entries.items) |*e| {
            if (e.checkout != null) checked_out +|= e.kv_bytes;
        }
        return self.current_kv_bytes -| checked_out;
    }

    pub fn logResident(self: *const HotPrefixCacheClient) void {
        prefix_cache_types.logResident(self.current_kv_bytes, self.max_kv_bytes, self.entries.items.len, self.max_entries);
    }

    pub fn clearRamEntries(self: *HotPrefixCacheClient, reason: []const u8) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_clearRamEntries", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), reason });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.clearRamEntries(reason);
    }

    pub fn detachDisk(self: *HotPrefixCacheClient) ?kv_disk_client.DiskTier {
        if (comptime split.call_kv_cache_io_extern) {
            var out: kv_disk_client.DiskTier = undefined;
            if (!kv_call.call("hc_detachDiskOut", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), @as(*kv_call.DiskTierHandle, @ptrCast(&out)) })) return null;
            return out;
        }
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        const res = impl.detachDisk() orelse return null;
        return kv_disk_client.bitReinterpret(kv_disk_client.DiskTier, res);
    }

    pub fn invalidateAll(self: *HotPrefixCacheClient, reason: []const u8) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_invalidateAll", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), reason });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.invalidateAll(reason);
    }

    pub fn restorePending(self: *const HotPrefixCacheClient) bool {
        return self.pending_restore != null;
    }

    pub fn stepRestore(self: *HotPrefixCacheClient, max_bytes: u64) anyerror!bool {
        const p = self.pending_restore.?;
        return p.callStep(max_bytes);
    }

    pub fn finishRestore(self: *HotPrefixCacheClient, target_moe_seq_offset: *usize, failed: ?anyerror) ?LookupResult {
        defer self.flushDeferredBudget();
        return self.finishRestoreHoldingBudget(target_moe_seq_offset, failed);
    }

    pub fn flushDeferredBudget(self: *HotPrefixCacheClient) void {
        if (self.disk) |*d| if (d.budget_deferred) d.enforceBudget();
    }

    pub fn finishRestoreHoldingBudget(self: *HotPrefixCacheClient, target_moe_seq_offset: *usize, failed: ?anyerror) ?LookupResult {
        const p = self.pending_restore.?;
        self.pending_restore = null;
        self.setLastRestored(.{});
        const res = p.callFinish(failed) orelse return null;
        target_moe_seq_offset.* = res.matched;
        return res;
    }

    pub fn lastRestored(self: *const HotPrefixCacheClient) Restored {
        return .{ .entry_id = self.last_restored_entry_id, .snapshot_gen = self.last_restored_snapshot_gen, .shared = self.last_restored_shared, .disk_id = self.last_restored_disk_id, .held = self.last_restored_held, .live = self.last_restored_live };
    }

    pub fn setLastRestored(self: *HotPrefixCacheClient, r: Restored) void {
        self.last_restored_entry_id = r.entry_id;
        self.last_restored_snapshot_gen = r.snapshot_gen;
        self.last_restored_shared = r.shared;
        self.last_restored_disk_id = r.disk_id;
        self.last_restored_held = r.held;
        self.last_restored_live = r.live;
    }

    pub fn clearDisk(self: *HotPrefixCacheClient) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_clearDisk", .{@as(*kv_call.HotPrefixCacheHandle, @ptrCast(self))});
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.clearDisk();
    }

    pub fn entryCount(self: *const HotPrefixCacheClient) usize {
        return self.entries.items.len;
    }

    pub fn poisonUnreadable(d: *kv_disk_client.DiskTier, idx: usize, err: anyerror, refusals_before: u64) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_poisonUnreadable", .{ @as(*kv_call.DiskTierHandle, @ptrCast(d)), idx, err_name.format(err), refusals_before });
        const dimpl: *@import("module_root").kv_cache_io_backend.kv_disk_cache.DiskTier = @ptrCast(@alignCast(d));
        local().HotPrefixCache.poisonUnreadable(dimpl, idx, err, refusals_before);
    }

    pub fn lookupImpl(
        self: *HotPrefixCacheClient,
        target_cache: *kv_cache.KVCache,
        target_moe_seq_offset: *usize,
        rec: Recurrent,
        caller_stream: mlx.mlx_stream,
        prompt_ids: []const u32,
        has_tools: bool,
        vision_key: u64,
        media_start: ?usize,
        media_chain: []const MediaSpan,
        mtp_target: ?SpecTarget,
        slot_id: ?usize,
        skip: bool,
        live_shared_ids: []const u64,
        disk_arm: DiskArm,
    ) anyerror!LookupResult {
        if (comptime split.call_kv_cache_io_extern) {
            return kv_call.call("hc_lookupImpl", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), target_cache, target_moe_seq_offset, rec, caller_stream, prompt_ids, has_tools, vision_key, media_start, media_chain, mtp_target, slot_id, skip, live_shared_ids, disk_arm });
        }
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.lookupImpl(target_cache, target_moe_seq_offset, rec, caller_stream, prompt_ids, has_tools, vision_key, media_start, media_chain, mtp_target, slot_id, skip, live_shared_ids, disk_arm);
    }

    pub fn lookupAndRestore(self: *HotPrefixCacheClient, target_cache: *kv_cache.KVCache, target_moe_seq_offset: *usize, target_ssm_entries: ?[]ssm_cache.SSMCacheEntry, s: mlx.mlx_stream, prompt_ids: []const u32, has_tools: bool, vision_key: u64, mtp_target: ?SpecTarget) anyerror!LookupResult {
        return self.lookupImpl(target_cache, target_moe_seq_offset, if (target_ssm_entries) |e| .{ .ssm = e } else .none, s, prompt_ids, has_tools, vision_key, null, &.{}, mtp_target, null, false, &.{}, .whole);
    }

    pub fn lookupAndRestoreForSlot(self: *HotPrefixCacheClient, target_cache: *kv_cache.KVCache, target_moe_seq_offset: *usize, target_ssm_entries: ?[]ssm_cache.SSMCacheEntry, s: mlx.mlx_stream, prompt_ids: []const u32, has_tools: bool, vision_key: u64, media_start: ?usize, mtp_target: ?SpecTarget, slot_id: usize) anyerror!LookupResult {
        return self.lookupImpl(target_cache, target_moe_seq_offset, if (target_ssm_entries) |e| .{ .ssm = e } else .none, s, prompt_ids, has_tools, vision_key, media_start, &.{}, mtp_target, slot_id, false, &.{}, .whole);
    }

    pub fn lookupAndRestoreWithMedia(self: *HotPrefixCacheClient, target_cache: *kv_cache.KVCache, target_moe_seq_offset: *usize, target_ssm_entries: ?[]ssm_cache.SSMCacheEntry, s: mlx.mlx_stream, prompt_ids: []const u32, has_tools: bool, vision_key: u64, media_start: ?usize, media_chain: []const MediaSpan, mtp_target: ?SpecTarget, slot_id: ?usize, skip: bool) anyerror!LookupResult {
        return self.lookupImpl(target_cache, target_moe_seq_offset, if (target_ssm_entries) |e| .{ .ssm = e } else .none, s, prompt_ids, has_tools, vision_key, media_start, media_chain, mtp_target, slot_id, skip, &.{}, .whole);
    }

    pub fn restoreEntry(self: *const HotPrefixCacheClient, prompt: []const u32, key: prefix_cache_types.RestoreKey) prefix_cache_types.RestoreMatch {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_restoreEntry", .{ @as(*const kv_call.HotPrefixCacheHandle, @ptrCast(self)), prompt, key });
        const impl: *const local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.restoreEntry(prompt, key);
    }

    pub fn reclaimableBytes(self: *const HotPrefixCacheClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_reclaimableBytes", .{@as(*const kv_call.HotPrefixCacheHandle, @ptrCast(self))});
        const impl: *const local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.reclaimableBytes();
    }

    pub fn digestsAlloc(self: *const HotPrefixCacheClient, allocator: std.mem.Allocator) anyerror![]EntryDigest {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_digestsAlloc", .{ @as(*const kv_call.HotPrefixCacheHandle, @ptrCast(self)), allocator });
        const impl: *const local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.digestsAlloc(allocator);
    }

    pub fn recordsStamp(self: *const HotPrefixCacheClient) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_recordsStamp", .{@as(*const kv_call.HotPrefixCacheHandle, @ptrCast(self))});
        const impl: *const local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.recordsStamp();
    }

    pub fn respelledPromptWithMedia(self: *const HotPrefixCacheClient, a: std.mem.Allocator, prompt: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, media: MediaRule, sp: prefix_policy.Speller) anyerror!?prefix_cache_types.RespelledPrompt {
        if (comptime split.call_kv_cache_io_extern) {
            const Wrap = struct {
                sp: *const prefix_policy.Speller,
                fn isSpecial(ctx: *const anyopaque, id: u32) callconv(.c) bool {
                    const w: *const @This() = @ptrCast(@alignCast(ctx));
                    return w.sp.is_special(w.sp.ctx, id);
                }
                fn decode(ctx: *const anyopaque, alloc: *const std.mem.Allocator, ids_ptr: [*]const u32, ids_len: usize, out: *std.ArrayList(u8)) callconv(.c) err_name.CResult {
                    const w: *const @This() = @ptrCast(@alignCast(ctx));
                    return err_name.CResult.from(w.sp.decode(w.sp.ctx, alloc.*, ids_ptr[0..ids_len], out));
                }
            };
            const wrap: Wrap = .{ .sp = &sp };
            const abi_sp: kv_call.AbiSpeller = .{
                .ctx = &wrap,
                .is_special = Wrap.isSpecial,
                .decode = Wrap.decode,
                .extra_specials = sp.extra_specials,
            };
            return kv_call.call("hc_respelledPromptWithMedia", .{ @as(*const kv_call.HotPrefixCacheHandle, @ptrCast(self)), a, prompt, has_tools, quant, media, abi_sp });
        }
        const impl: *const local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.respelledPromptWithMedia(a, prompt, has_tools, quant, media, sp);
    }

    pub fn checkoutRestored(self: *HotPrefixCacheClient, slot_id: usize, partial_ok: bool, live_shared_ids: []const u64) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_checkoutRestored", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), slot_id, partial_ok, live_shared_ids });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.checkoutRestored(slot_id, partial_ok, live_shared_ids);
    }

    pub fn donateCheckout(self: *HotPrefixCacheClient, slot_id: usize) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_donateCheckout", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), slot_id });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.donateCheckout(slot_id);
    }

    pub fn donatedBytes(self: *const HotPrefixCacheClient, slot_id: usize) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_donatedBytes", .{ @as(*const kv_call.HotPrefixCacheHandle, @ptrCast(self)), slot_id });
        const impl: *const local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.donatedBytes(slot_id);
    }

    pub fn releaseCheckout(self: *HotPrefixCacheClient, slot_id: usize, reason: []const u8) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_releaseCheckout", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), slot_id, reason });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.releaseCheckout(slot_id, reason);
    }

    pub fn releaseCheckoutMoved(self: *HotPrefixCacheClient, slot_id: usize, reason: []const u8) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_releaseCheckoutMoved", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), slot_id, reason });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.releaseCheckoutMoved(slot_id, reason);
    }

    pub fn retainNewEntry(self: *HotPrefixCacheClient, entry: Entry) anyerror!bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_retainNewEntry", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), entry });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.retainNewEntry(entry);
    }

    pub fn setBudget(self: *HotPrefixCacheClient, max_kv_bytes: u64) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_setBudget", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), max_kv_bytes });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.setBudget(max_kv_bytes);
    }

    pub fn setMaxEntries(self: *HotPrefixCacheClient, max_entries: u32) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_setMaxEntries", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), max_entries });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.setMaxEntries(max_entries);
    }

    pub fn releaseSessions(self: *HotPrefixCacheClient, want: u64, prompt: []const u32, has_tools: bool, media_limits: kv_disk_client.MediaLimits, kv: ?kv_quant.KVQuantConfig, protect_ids: []const u64, reason: []const u8) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_releaseSessions", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), want, prompt, has_tools, media_limits, kv, protect_ids, reason });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.releaseSessions(want, prompt, has_tools, media_limits, kv, protect_ids, reason);
    }

    pub fn dropLastRestored(self: *HotPrefixCacheClient) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_dropLastRestored", .{@as(*kv_call.HotPrefixCacheHandle, @ptrCast(self))});
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.dropLastRestored();
    }

    pub fn dropQsaGapEntry(slot_cache: ?*HotPrefixCacheClient) bool {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_dropQsaGapEntry", .{if (slot_cache) |p| @as(?*kv_call.HotPrefixCacheHandle, @ptrCast(p)) else null});
        const impl: ?*local().HotPrefixCache = if (slot_cache) |p| @ptrCast(@alignCast(p)) else null;
        return local().HotPrefixCache.dropQsaGapEntry(impl);
    }

    pub fn evictOldestForTokensDeferringSpill(self: *HotPrefixCacheClient, tokens: u64, protect: []const u64) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_evictOldestForTokensDeferringSpill", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), tokens, protect });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.evictOldestForTokensDeferringSpill(tokens, protect);
    }

    pub fn flushDeferredEvicts(self: *HotPrefixCacheClient, caller_stream: mlx.mlx_stream) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_flushDeferredEvicts", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), caller_stream });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.flushDeferredEvicts(caller_stream);
    }

    pub fn evictLruToAdmitProtecting(self: *HotPrefixCacheClient, seq_tokens: u64, ctx: ?*anyopaque, fits: *const fn (?*anyopaque) callconv(.c) bool, protect_ids: []const u64) EvictionReport {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_evictLruToAdmitProtecting", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), seq_tokens, ctx, fits, protect_ids });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.evictLruToAdmitProtecting(seq_tokens, ctx, fits, protect_ids);
    }

    pub fn commit(self: *HotPrefixCacheClient, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool) anyerror!CommitStatus {
        return self.commitWithMeta(source_cache, tokens, has_tools, .{});
    }

    pub fn commitWithMeta(self: *HotPrefixCacheClient, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool, meta: prefix_cache_types.CommitMeta) anyerror!CommitStatus {
        return self.commitWithMediaStateMeta(source_cache, tokens, has_tools, 0, 0, null, null, null, 0, meta);
    }

    pub fn commitWithSsm(self: *HotPrefixCacheClient, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool, ssm_cps: ?[]ssm_cache.SSMCheckpoint, mtp: ?SpecCommit) anyerror!CommitStatus {
        return self.commitWithMediaState(source_cache, tokens, has_tools, 0, 0, null, ssm_cps, mtp, 0);
    }

    pub fn commitWithState(self: *HotPrefixCacheClient, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, ssm_cps: ?[]ssm_cache.SSMCheckpoint, mtp: ?SpecCommit) anyerror!CommitStatus {
        return self.commitWithMediaState(source_cache, tokens, has_tools, vision_key, vision_key, null, ssm_cps, mtp, 0);
    }

    pub fn commitWithMediaState(self: *HotPrefixCacheClient, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]ssm_cache.SSMCheckpoint, mtp: ?SpecCommit, prompt_len: usize) anyerror!CommitStatus {
        return self.commitWithMediaStateMeta(source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, .{});
    }

    pub fn commitWithMediaStateMeta(self: *HotPrefixCacheClient, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]ssm_cache.SSMCheckpoint, mtp: ?SpecCommit, prompt_len: usize, meta: prefix_cache_types.CommitMeta) anyerror!CommitStatus {
        return self.commitWithRingMeta(source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, .{}, meta);
    }

    pub fn commitWithRing(self: *HotPrefixCacheClient, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]ssm_cache.SSMCheckpoint, mtp: ?SpecCommit, prompt_len: usize, ring_cps: SlotRingCps) anyerror!CommitStatus {
        return self.commitWithRingMeta(source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, ring_cps, .{});
    }

    pub fn commitWithRingMeta(self: *HotPrefixCacheClient, source_cache: *const kv_cache.KVCache, tokens: []const u32, has_tools: bool, vision_key: u64, cache_key: u64, media_start: ?usize, ssm_cps: ?[]ssm_cache.SSMCheckpoint, mtp: ?SpecCommit, prompt_len: usize, ring_cps: SlotRingCps, meta: prefix_cache_types.CommitMeta) anyerror!CommitStatus {
        if (comptime split.call_kv_cache_io_extern) {
            return kv_call.call("hc_commitWithRing", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, ring_cps, meta });
        }
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        return impl.commitWithRingMeta(source_cache, tokens, has_tools, vision_key, cache_key, media_start, ssm_cps, mtp, prompt_len, ring_cps, meta);
    }

    pub fn spillIdleEntries(self: *HotPrefixCacheClient, caller_stream: mlx.mlx_stream) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_spillIdleEntries", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), caller_stream });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.spillIdleEntries(caller_stream);
    }

    pub fn writeThroughHybrid(self: *HotPrefixCacheClient, kv_entries: []const kv_cache.KVCacheEntry, config: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media: MediaStamp, restored: ?kv_disk_client.RestoredRows, cps: []ssm_cache.SSMCheckpoint, live_ssm: []const ssm_cache.SSMCacheEntry, flush_bound: u64, s: mlx.mlx_stream) void {
        self.writeThroughHybridWithChain(kv_entries, config, prompt, has_tools, media, &.{}, restored, cps, live_ssm, flush_bound, s);
    }

    pub fn writeThroughHybridWithChain(self: *HotPrefixCacheClient, kv_entries: []const kv_cache.KVCacheEntry, config: kv_quant.KVQuantConfig, prompt: []const u32, has_tools: bool, media: MediaStamp, media_chain: []const MediaSpan, restored: ?kv_disk_client.RestoredRows, cps: []ssm_cache.SSMCheckpoint, live_ssm: []const ssm_cache.SSMCacheEntry, flush_bound: u64, s: mlx.mlx_stream) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_writeThroughHybrid", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), kv_entries, config, prompt, has_tools, media, media_chain, restored, cps, live_ssm, flush_bound, s });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.writeThroughHybridWithChain(kv_entries, config, prompt, has_tools, media, media_chain, restored, cps, live_ssm, flush_bound, s);
    }

    pub fn flushPendingDisk(self: *HotPrefixCacheClient, caller_stream: mlx.mlx_stream) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_flushPendingDisk", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), caller_stream });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.flushPendingDisk(caller_stream);
    }

    pub fn flushDirtyEntries(self: *HotPrefixCacheClient, caller_stream: mlx.mlx_stream, why: []const u8) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_flushDirtyEntries", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), caller_stream, why });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.flushDirtyEntries(caller_stream, why);
    }

    pub fn evictAtNoSpill(self: *HotPrefixCacheClient, lru_idx: usize, reason: []const u8) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_evictAtNoSpill", .{ @as(*kv_call.HotPrefixCacheHandle, @ptrCast(self)), lru_idx, reason });
        const impl: *local().HotPrefixCache = @ptrCast(@alignCast(self));
        impl.evictAtNoSpill(lru_idx, reason);
    }

    pub const snapshotBytes = prefix_cache_types.snapshotBytes;

    pub fn lostReason(e: *const Entry, shared_tokens: usize, restored: usize) []const u8 {
        if (shared_tokens <= restored) return "";
        const noted = e.end_note.len > 0 and !std.mem.eql(u8, e.end_note, "taken");
        return if (shared_tokens >= e.tokens.len and noted) e.end_note else "no-point";
    }

    pub fn beginCheckout(e: *Entry, slot_id: usize, kind: Checkout.Kind) void {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_beginCheckout", .{ e, slot_id, kind });
        local().HotPrefixCache.beginCheckout(e, slot_id, kind);
    }

    pub fn sheddableCheckpointBytes(e: *const Entry) u64 {
        if (comptime split.call_kv_cache_io_extern) return kv_call.call("hc_sheddableCheckpointBytes", .{e});
        const evict = @import("module_root").kv_cache_io_backend.prefix_cache_evict;
        const Ops = evict.Ops(local().HotPrefixCache, struct {
            fn f() bool {
                return false;
            }
        }.f);
        return Ops.sheddableCheckpointBytes(e);
    }
};
