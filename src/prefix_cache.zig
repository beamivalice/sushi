//! Plan 03 — hot prefix cache (Phase 1).
//!
//! Replaces the legacy single-slot `cached_prompt_ids` with a small bounded
//! LRU keyed by `(prompt_ids ++ generated_ids, has_tools)`. Each entry owns a
//! `KVCacheSnapshot` of the live cache at the moment the request finished —
//! refcount-shared handles point at the GPU buffers that filled positions
//! 0..len. On a new request we longest-prefix match across entries, restore
//! the best one back into `xfm.cache`, and let the existing
//! truncate-then-prefill path handle the diverged tail.
//!
//! Hybrid SSM/conv architectures (GatedDeltaNet) are excluded in v1: their recurrent state can't be rolled back, so
//! prefix reuse must reset on any divergence anyway. Plan 03's spec calls
//! these "hot tier only" — meaning we keep the single-slot path for them.
//! `HotPrefixCache.shouldUse(config)` returns false for those archs.

const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const log = @import("log.zig");
const prefix_vtable = @import("arch/prefix_vtable.zig");
const arch_handles = @import("arch/handles.zig");
const prefix_policy = @import("prefix_policy.zig");
const cache_stats = @import("cache_stats.zig");
const prefix_cache_types = @import("prefix_cache_types.zig");
const prefix_cache_index = @import("prefix_cache_index.zig");
const prefix_cache_evict = @import("prefix_cache_evict.zig");
const prefix_cache_commit = @import("prefix_cache_commit.zig");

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

/// `prefix_policy.ringMarkPositions` with the model's prompt-end backoff.
pub fn ringMarkPositions(prompt: []const u32, restored: usize, mark_id: u32, out: *[RING_MARKS_MAX]usize) []usize {
    return prefix_policy.ringMarkPositions(prompt, restored, mark_id, prefix_policy.SWA_RING_CHECKPOINT_BACKOFF, out);
}

pub const MediaSpan = prefix_cache_types.MediaSpan;
pub const chainKey = prefix_cache_types.chainKey;
pub const crossKeyBoundary = prefix_cache_types.crossKeyBoundary;
pub const mediaShareLimit = prefix_cache_types.mediaShareLimit;
pub const MediaRule = prefix_cache_types.MediaRule;
pub const RespelledPrompt = prefix_cache_index.RespelledPrompt;
pub const diskTextLen = prefix_cache_types.diskTextLen;
pub const MediaStamp = prefix_cache_types.MediaStamp;
pub const truncatedMediaKey = prefix_cache_types.truncatedMediaKey;
pub const Entry = prefix_cache_types.Entry;
pub const DiskSync = prefix_cache_types.DiskSync;
pub const CommitMeta = prefix_cache_types.CommitMeta;
pub const Checkout = prefix_cache_types.Checkout;
pub const Recurrent = prefix_cache_types.Recurrent;
pub const RamMatch = prefix_cache_types.RamMatch;
pub const CHECKPOINT_HOT_KEPT = prefix_cache_types.CHECKPOINT_HOT_KEPT;
pub const SpecAdopt = prefix_cache_types.SpecAdopt;
pub const specAdoptPlan = prefix_cache_types.specAdoptPlan;

const kv_cells = @import("kv_cache_io_cells.zig");
/// Test seam: forces SSD-first mode off (or on); null = on, armed only where
/// `ModelConfig.ssdFirstCapable()`.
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

/// The SSD-first predicate: arch, the mode switch, AND a disk tier.
/// Active KV-offload (`config.kv_offload_active`) stores offloaded KV pages on SSD via `.kvp` sidecars
/// (`kvp_disk_only` in `commitImpl`), so any disk-backed offloaded load runs SSD-first even when
/// `--prefix-cache-mem` is set.
pub fn ssdFirstActive(ssd_first_capable: bool, kv_offload_active: bool, has_disk: bool, ram_enabled: bool) bool {
    return has_disk and ssdFirstEnabled() and (ssd_first_capable or kv_offload_active or !ram_enabled);
}

pub fn diskWriteThroughEnabled() bool {
    if (@import("build_options").test_seams) {
        return shared().disk_write_through_override orelse prefix_policy.diskWriteThroughEnv();
    }
    return prefix_policy.diskWriteThroughEnv();
}

/// True when RAM-backed entries should persist lazily to SSD (on RAM eviction, trim, idle, unload, or shutdown)
/// rather than writing every intermediate turn eagerly on `flushPendingDisk`.
pub fn lazyDiskPersistActive(has_disk: bool, ram_enabled: bool, ssd_first: bool) bool {
    return prefix_policy.lazyDiskPersistActive(has_disk, ram_enabled, ssd_first, diskWriteThroughEnabled());
}

pub const PendingDiskFlush = prefix_cache_types.PendingDiskFlush;
pub const SpecSnap = prefix_cache_types.SpecSnap;
pub const SpecCommit = prefix_cache_types.SpecCommit;
pub const SpecTarget = prefix_cache_types.SpecTarget;
pub const EvictionReport = prefix_cache_types.EvictionReport;

/// One model's hot cache as a connection thread may know it, published by the inference thread
/// (`scheduler.publishHotCacheResidency`): never the cache, which only the inference thread touches. Each model has its
/// own (`LoadedModel.hot_gauge`), so an admission bill reads the requested model's and no other.
pub const HotCacheGauge = struct {
    resident: std.atomic.Value(u64) = .init(0),
    /// The part of `resident` an eviction can prove it will return (residency minus the largest entry).
    reclaimable: std.atomic.Value(u64) = .init(0),
    mu: std.Io.Mutex = .init,
    digests: []HotPrefixCache.EntryDigest = &.{},
    /// The residency the digests describe, published under the same lock.
    digest_residency: u64 = 0,

    /// Publishes `hc` (null: the model holds none). On digest allocation failure, clears the published digests and
    /// `digest_residency` to zero so a shrink never leaves stale larger reclaimable bytes.
    pub fn publish(self: *HotCacheGauge, allocator: std.mem.Allocator, io: std.Io, hc: ?*const HotPrefixCache) void {
        self.publishWithExtra(allocator, io, hc, 0);
    }

    /// `publish`, adding `extra_resident` bytes held by a `.seats`-backed RAM prefix tier.
    pub fn publishWithExtra(self: *HotCacheGauge, allocator: std.mem.Allocator, io: std.Io, hc: ?*const HotPrefixCache, extra_resident: u64) void {
        const residency: u64 = (if (hc) |c| c.residentBytes() else 0) +| extra_resident;
        // `digests` exclude checked-out entries, so `digest_residency` must exclude checked-out bytes too;
        // otherwise `reclaimableFor` over-credits checked-out entries as reclaimable.
        const evictable: u64 = if (hc) |c| c.evictableBytes() else 0;
        self.resident.store(residency, .monotonic);
        self.reclaimable.store(if (hc) |c| c.reclaimableBytes() else 0, .monotonic);
        const fresh_opt: ?[]HotPrefixCache.EntryDigest = if (hc) |c| (c.digestsAlloc(allocator) catch null) else &.{};
        const fresh: []HotPrefixCache.EntryDigest = fresh_opt orelse &.{};
        const digest_residency: u64 = if (fresh_opt != null) evictable else 0;
        self.mu.lockUncancelable(io);
        const old = self.digests;
        self.digests = fresh;
        self.digest_residency = digest_residency;
        self.mu.unlock(io);
        if (old.len > 0) allocator.free(old);
    }

    /// What an eviction pass can prove it will get back for this prompt.
    pub fn reclaimableFor(self: *HotCacheGauge, io: std.Io, prompt_tokens: []const u32) u64 {
        const fp = HotPrefixCache.prefixFingerprint(prompt_tokens);
        self.mu.lockUncancelable(io);
        defer self.mu.unlock(io);
        return HotPrefixCache.reclaimableFromDigests(self.digests, self.digest_residency, fp);
    }

    /// Back to nothing published (model unload, teardown). Locks `mu` so an in-flight `reclaimableFor`
    /// reader finishes before the digest slice is freed and `mu` is never overwritten while held.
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

pub const unlimited_entries = prefix_cache_types.unlimited_entries;

pub const HotPrefixCache = struct {
    pub inline fn toOpaque(self: *HotPrefixCache) *prefix_cache_types.HotPrefixCacheOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *prefix_cache_types.HotPrefixCacheOpaque) *HotPrefixCache {
        return @ptrCast(@alignCast(p));
    }

    entries: std.ArrayList(Entry),
    /// Conversations kept, oldest evicted past it; `unlimited_entries` keeps all. A served cache holds its model's
    /// `max_concurrent`, on top of `max_kv_bytes` and admission's reclaim.
    max_entries: u32,
    /// Wave 1.B: total KV bytes the cache is allowed to keep resident across
    /// all entries. 0 disables the byte budget (count cap still applies).
    /// Enforced on `commit`: evict LRU entries (in addition to the count
    /// cap) until `current_kv_bytes + new_entry_bytes <= max_kv_bytes`.
    max_kv_bytes: u64,
    /// Cap on SSM checkpoints kept per entry, mirroring `generate.zig`'s
    /// `ssm_checkpoint_max`. That one bounds a SINGLE prefill; this one bounds
    /// the replace path's merge, which concatenates the previous entry's
    /// checkpoints with this turn's. Without it an entry extended in place —
    /// every turn of an agent conversation — gains one checkpoint per turn for
    /// the life of the session. 0 = unlimited.
    ssm_checkpoint_max: u32 = 0,
    /// The arch's row sharing between an entry's checkpoints (`prefix_vtable.LeanPoints`), run on every
    /// list a commit gives an entry; null where each checkpoint holds its own rows.
    lean_points: ?prefix_vtable.LeanPoints = null,
    /// Running total of `kv_bytes` across all live entries. Updated on
    /// commit/evict/invalidate.
    current_kv_bytes: u64,
    allocator: std.mem.Allocator,
    counter: u64 = 0,
    /// SSD tier (kv_disk_cache.zig). Attached by the scheduler at model load
    /// when `--prefix-cache-disk` is non-zero and the arch is pure-attention.
    /// Lookup falls back to it when it beats the RAM match; commits mark
    /// `disk_dirty` and the scheduler flushes AFTER the response finishes so
    /// the client never waits on the SSD write.
    disk: ?kv_disk_cache.DiskTier = null,
    /// Where this cache's arrays are copied, trimmed, written and restored when the model's state is not MLX's: the
    /// stream the model's arch names as the cache is armed, which then outranks a caller's. Null is the caller's
    /// stream, or MLX's GPU stream where no caller gives one.
    arrays_on: ?mlx.mlx_stream = null,
    /// A commit landed since the last `flushPendingDisk`.
    disk_dirty: bool = false,
    /// The restore a `DiskArm.stepped` lookup left to its caller; one at a time.
    pending_restore: ?PendingRestore = null,
    /// Immutable `Entry.id` of the entry the current request restored from (0 = none); `evictLruToAdmit` refuses to evict it.
    last_restored_entry_id: u64 = 0,
    /// `Entry.snapshot_gen` at the time of that restore; checkout/drop decline if the entry's snapshot was replaced.
    last_restored_snapshot_gen: u64 = 0,
    /// The raw prefix that restore matched, before a hybrid clamp (`checkoutRestored`).
    last_restored_shared: usize = 0,
    last_restored_disk_id: ?u64 = null,
    /// The last SSD-tier restore came from a restore point the tier held in RAM (`DiskTier.held`), not a file.
    last_restored_held: bool = false,
    /// The last lookup rolled the model's live state back instead of restoring a stored point.
    last_restored_live: bool = false,
    /// What each arch keeps beside the entries (the points of a live state it can be rolled back to).
    arch: arch_handles.PrefixCacheState = .{},
    /// The arch keeps a QSA indexer history beside its SSM state.
    /// A restore that leaves the live entries without it cannot prefill —
    /// `qsaMaskFromQk` errors on every turn on that prefix — so it is a MISS.
    qsa_history_required: bool = false,
    /// Checkpoint-retention policy, mirrored once at wiring from `ModelConfig.longCtxGated()`
    /// (this struct never sees a ModelConfig). The default is the previous behaviour.
    cp_thin: ssm_cache.ThinPolicy = .min_span,
    /// Deprecated 1.x no-op kept for out-of-scope arch test compatibility; removed in 2.0.
    hybrid: bool = false,
    /// Whether completed requests retain reusable KV in RAM. The live slot still owns its
    /// working KV; false keeps reusable prefixes only on the SSD tier (or in `.seats` when
    /// `seats_ram_enabled` is true).
    ram_enabled: bool = true,
    /// True when RAM prefix retention is backed by parked model seats (`.seats`)
    /// rather than detached copies in `entries`. `ram_enabled` stays false so `entries` holds 0 copies.
    seats_ram_enabled: bool = false,
    /// Byte cap enforced over parked seats when `seats_ram_enabled` is true (0 = uncapped).
    seat_ram_cap: u64 = 0,
    /// SSD-first mode; set by the scheduler at load.
    ssd_first: bool = false,
    /// SSD-first: the RAM allowance for idle entries (the resolved `--prefix-cache-mem`).
    /// `spillIdleEntries` evicts only past it; 0 = nothing idle stays resident.
    ssd_idle_mem: u64 = 0,
    /// SSD-first: the sessions RAM keeps whatever the idle allowance, the most recently used first. One (the active
    /// session), or on a load on the ledger one for each request it runs at once: they are the ledger's parked bytes,
    /// which admission takes back in eviction order (`releaseSessions`).
    session_floor: u32 = 1,
    /// The live-cache state of the most recent commit, flushed instead of the (possibly trimmed) RAM entry.
    pending_disk: ?PendingDiskFlush = null,
    /// SSD entry id created or updated by the latest `disk_only` / RAM-declined commit flush.
    disk_only_written_id: ?u64 = null,
    /// Monotonic `counter` sequence of the commit that produced `disk_only_written_id`.
    disk_only_written_seq: u64 = 0,
    /// Lazy / on-eviction SSD persistence for RAM-backed entries (`ram_enabled and !ssd_first`).
    /// Armed at model load (`attachPrefixCache`) unless `SUSHI_PREFIX_DISK_WRITE_THROUGH=1`.
    lazy_disk_persist: bool = false,
    /// Diagnostic counters for lazy SSD persistence (inference thread only).
    lazy_deferred_commits: u64 = 0,
    lazy_eviction_spills: u64 = 0,
    lazy_flush_writes: u64 = 0,
    /// Dirty lazy entries evicted while `sch.queue_mu` was held (`evictOldestForTokensDeferringSpill`),
    /// awaiting spill + free outside the lock inside `arch_handle.turnFor` (`flushDeferredEvicts`).
    deferred_evicts: std.Deque(Entry) = .empty,
    /// Byte floor for `restoreWouldPinEntry`; a field so a test can reproduce the live shape.
    restore_pin_min_bytes: u64 = RESTORE_PIN_MIN_BYTES,

    pub const CommitMeta = prefix_cache_types.CommitMeta;
    pub const DiskSync = prefix_cache_types.DiskSync;

    pub fn init(allocator: std.mem.Allocator, max_entries: u32) HotPrefixCache {
        return initWithMem(allocator, max_entries, 0);
    }

    pub fn initWithMem(allocator: std.mem.Allocator, max_entries: u32, max_kv_bytes: u64) HotPrefixCache {
        return .{
            .entries = std.ArrayList(Entry).empty,
            .max_entries = max_entries,
            .ram_enabled = max_entries > 0,
            .max_kv_bytes = max_kv_bytes,
            .current_kv_bytes = 0,
            .allocator = allocator,
        };
    }

    pub fn deinit(self: *HotPrefixCache) void {
        // Its request's prefill ended it (`SlotPrefill.reset`): what it holds is the model's state and the tier's pins.
        std.debug.assert(self.pending_restore == null);
        for (self.entries.items) |*e| {
            freeEntryOwnedState(self.allocator, e);
        }
        self.entries.deinit(self.allocator);
        while (self.deferred_evicts.popFront()) |ev| {
            var e = ev;
            freeEntryOwnedState(self.allocator, &e);
        }
        self.deferred_evicts.deinit(self.allocator);
        if (self.pending_disk) |*p| p.deinit(self.allocator);
        self.pending_disk = null;
        self.arch.deinit(self.allocator);
        if (self.disk) |*d| d.deinit();
        self.disk = null;
    }

    pub const freeEntryOwnedState = prefix_cache_types.freeEntryOwnedState;

    /// Pure-attention archs are eligible by default. Hybrid recurrent-state
    /// archs are gated by `enable_ssm_checkpoints` (set by the scheduler
    /// when `--ssm-checkpoint-stride > 0`): with checkpoints we can rewind
    /// both KV and SSM state to a stride-aligned position; without them
    /// every divergence would force a full reset, so we keep the legacy
    /// single-slot path.
    ///
    /// `full_attention_interval > 0` marks "every Nth layer is full attention,
    /// the rest are GatedDeltaNet": the model has SSM layers, so the
    /// SSM-checkpoint gate applies.
    pub fn shouldUse(
        checkpoints_required: bool,
        has_ssm_layers: bool,
        enable_ssm_checkpoints: bool,
    ) bool {
        // An arch whose request state is a checkpoint restores nothing without them.
        if (checkpoints_required) return enable_ssm_checkpoints;
        if (has_ssm_layers and !enable_ssm_checkpoints) return false;
        return true;
    }

    pub fn bumpCounter(self: *HotPrefixCache) u64 {
        return prefix_cache_types.bumpCounter(&self.counter);
    }

    /// The stream the cache's arrays live on: the engine's on Sushi Cooler, MLX's otherwise.
    pub fn arraysStream(self: *const HotPrefixCache) mlx.mlx_stream {
        return prefix_cache_types.arraysStream(self.arrays_on);
    }

    /// Where the last lookup's restored rows came from: memory (the RAM tier or the live state) unless the SSD tier
    /// supplied them, read from SSD or from a restore point it still held in RAM.
    pub fn lastRestoredTier(self: *const HotPrefixCache) cache_stats.Source {
        if (self.last_restored_live or self.last_restored_disk_id == null) return .hot;
        return if (self.last_restored_held) .held else .ssd;
    }

    pub const capturesLiveForDisk = commit_ops.capturesLiveForDisk;

    /// True when this cache defers SSD writes for RAM-retained entries until eviction, trim, idle, unload, or shutdown.
    pub fn lazyDiskPersist(self: *const HotPrefixCache) bool {
        return self.lazy_disk_persist and lazyDiskPersistActive(self.disk != null, self.ram_enabled, self.ssd_first);
    }

    /// True if any non-checked-out RAM entry holds unpersisted changes awaiting lazy spill or idle/shutdown flush.
    pub fn hasDirtyEntries(self: *const HotPrefixCache) bool {
        if (self.disk == null) return false;
        if (self.disk_dirty or self.pending_disk != null or self.deferred_evicts.len > 0) return true;
        for (self.entries.items) |*e| {
            if (e.isDiskDirty() and e.checkout == null) return true;
        }
        return false;
    }

    /// Bytes the cache currently holds resident. A hint for the connection thread's admission
    /// guard; the decision that matters is made on the inference thread by `evictLruToAdmit`.
    /// Host bytes this cache's SSD writer holds for files not yet written (up to the permit,
    /// ~1 GiB), peaking at a long prefill's chunk boundary. Inference thread only.
    pub fn stagedHostBytes(self: *HotPrefixCache) u64 {
        const d = if (self.disk) |*dd| dd else return 0;
        return d.stagedHostBytes();
    }

    pub fn residentBytes(self: *const HotPrefixCache) u64 {
        return self.current_kv_bytes;
    }

    /// Bytes held by non-checked-out entries (the base `HotCacheGauge.digests` describes).
    pub fn evictableBytes(self: *const HotPrefixCache) u64 {
        var checked_out: u64 = 0;
        for (self.entries.items) |*e| {
            if (e.checkout != null) checked_out +|= e.kv_bytes;
        }
        return self.current_kv_bytes -| checked_out;
    }

    pub fn logResident(self: *const HotPrefixCache) void {
        prefix_cache_types.logResident(self.current_kv_bytes, self.max_kv_bytes, self.entries.items.len, self.max_entries);
    }

    fn dropUncheckedOutEntries(self: *HotPrefixCache) void {
        var kept: usize = 0;
        var kept_bytes: u64 = 0;
        for (self.entries.items) |*e| {
            if (e.checkout != null) {
                self.entries.items[kept] = e.*;
                kept_bytes +|= e.kv_bytes;
                kept += 1;
                continue;
            }
            freeEntryOwnedState(self.allocator, e);
        }
        self.entries.shrinkRetainingCapacity(kept);
        self.current_kv_bytes = kept_bytes;
    }

    /// Drop all RAM-resident entries while leaving `self.disk` and its on-disk entries intact.
    /// Used when disabling RAM prefix caching live (`prefix_cache_mem_gb: 0`) after verifying no
    /// dirty RAM entries remain (`!hasDirtyEntries()`), and by `POST /v1/prefix-cache/clear`.
    /// Entries currently checked out by a slot are preserved so the active request's backing state
    /// is never freed mid-flight.
    pub fn clearRamEntries(self: *HotPrefixCache, reason: []const u8) void {
        if (self.entries.items.len > 0) {
            log.info("  [hot-cache] clearing {d} RAM entries: {s}\n", .{ self.entries.items.len, reason });
            self.dropUncheckedOutEntries();
        }
        var last_kept = false;
        if (self.last_restored_entry_id != 0) {
            for (self.entries.items) |*e| {
                if (e.id == self.last_restored_entry_id) {
                    last_kept = true;
                    break;
                }
            }
        }
        if (!last_kept) {
            self.last_restored_entry_id = 0;
            self.last_restored_snapshot_gen = 0;
            self.last_restored_shared = 0;
            self.last_restored_live = false;
        }
    }

    /// Detach the SSD tier for teardown outside locks, freeing any queued disk-only flush snapshot
    /// or deferred eviction entries and clearing all disk-dirty flags on remaining RAM entries.
    pub fn detachDisk(self: *HotPrefixCache) ?kv_disk_cache.DiskTier {
        const d = self.disk orelse return null;
        self.disk = null;
        self.lazy_disk_persist = false;
        self.disk_dirty = false;
        self.disk_only_written_id = null;
        self.disk_only_written_seq = 0;
        self.last_restored_disk_id = null;
        self.last_restored_held = false;
        if (self.pending_disk) |*p| {
            p.deinit(self.allocator);
            self.pending_disk = null;
        }
        while (self.deferred_evicts.popFront()) |ev| {
            var e = ev;
            freeEntryOwnedState(self.allocator, &e);
        }
        for (self.entries.items) |*e| {
            e.disk_sync = .none;
        }
        return d;
    }

    /// Drop all entries. Called when the cache is suspect (pad-only generation, image-bearing
    /// prompt, tools toggle change). Checked-out entries are preserved, mirroring
    /// `DiskTier.invalidateAll` sparing pinned/restoring entries.
    pub fn invalidateAll(self: *HotPrefixCache, reason: []const u8) void {
        // Suspect state must die on both tiers.
        if (self.disk) |*d| d.invalidateAll();
        self.disk_dirty = false;
        self.disk_only_written_id = null;
        self.disk_only_written_seq = 0;
        if (self.pending_disk) |*p| {
            p.deinit(self.allocator);
            self.pending_disk = null;
        }
        while (self.deferred_evicts.popFront()) |ev| {
            var e = ev;
            freeEntryOwnedState(self.allocator, &e);
        }
        if (self.entries.items.len == 0) return;
        log.info("  [hot-cache] invalidating all {d} entries: {s}\n", .{ self.entries.items.len, reason });
        self.dropUncheckedOutEntries();
    }

    pub fn restorePending(self: *const HotPrefixCache) bool {
        return self.pending_restore != null;
    }

    /// One step of the pending restore's reads (`PendingRestore.step`).
    pub fn stepRestore(self: *HotPrefixCache, max_bytes: u64) !bool {
        const p = self.pending_restore.?;
        return p.callStep(max_bytes);
    }

    /// Ends the pending restore (`PendingRestore.finish`): the result a lookup that restored whole would have
    /// returned, or null, after which the caller looks up again with `DiskArm.off`.
    pub fn finishRestore(self: *HotPrefixCache, target_moe_seq_offset: *usize, failed: ?anyerror) ?LookupResult {
        defer self.flushDeferredBudget();
        return self.finishRestoreHoldingBudget(target_moe_seq_offset, failed);
    }

    pub fn flushDeferredBudget(self: *HotPrefixCache) void {
        if (self.disk) |*d| if (d.budget_deferred) d.enforceBudget();
    }

    /// The caller must flush after the sidecar has had a chance to pin its entry.
    pub fn finishRestoreHoldingBudget(self: *HotPrefixCache, target_moe_seq_offset: *usize, failed: ?anyerror) ?LookupResult {
        const p = self.pending_restore.?;
        self.pending_restore = null;
        // As the lookup that planned it left the record: other requests' commits ran since.
        self.setLastRestored(.{});
        const res = p.callFinish(failed) orelse return null;
        target_moe_seq_offset.* = res.matched;
        return res;
    }

    pub const Restored = prefix_cache_types.Restored;

    pub fn lastRestored(self: *const HotPrefixCache) Restored {
        return .{ .entry_id = self.last_restored_entry_id, .snapshot_gen = self.last_restored_snapshot_gen, .shared = self.last_restored_shared, .disk_id = self.last_restored_disk_id, .held = self.last_restored_held, .live = self.last_restored_live };
    }

    pub fn setLastRestored(self: *HotPrefixCache, r: Restored) void {
        self.last_restored_entry_id = r.entry_id;
        self.last_restored_snapshot_gen = r.snapshot_gen;
        self.last_restored_shared = r.shared;
        self.last_restored_disk_id = r.disk_id;
        self.last_restored_held = r.held;
        self.last_restored_live = r.live;
    }

    /// Empty the SSD tier only: staged writes are fenced off, the index and the files go together. The RAM tier stays.
    pub fn clearDisk(self: *HotPrefixCache) void {
        const d = &(self.disk orelse return);
        if (d.writer) |w| w.fence(null);
        d.invalidateAll();
        self.disk_dirty = false;
        self.disk_only_written_id = null;
        self.disk_only_written_seq = 0;
        if (self.pending_disk) |*p| p.deinit(self.allocator);
        self.pending_disk = null;
        while (self.deferred_evicts.popFront()) |ev| {
            var e = ev;
            freeEntryOwnedState(self.allocator, &e);
        }
        for (self.entries.items) |*e| {
            e.disk_sync = .none;
        }
        self.last_restored_disk_id = null;
        self.last_restored_held = false;
    }

    pub fn entryCount(self: *const HotPrefixCache) usize {
        return self.entries.items.len;
    }

    const evict_ops = prefix_cache_evict.Ops(HotPrefixCache, restoreMoveEnabled);
    const index_ops = prefix_cache_index.Ops(HotPrefixCache, restoreMoveEnabled);
    const commit_ops = prefix_cache_commit.Ops(HotPrefixCache, restoreMoveEnabled);

    // ── Lookup, Restore & Digests (prefix_cache_index.zig) ──
    pub const restoreSpecSnap = prefix_cache_index.restoreSpecSnap;
    pub const restoreMtp = prefix_cache_index.restoreMtp;
    pub const diskRestoreSpec = prefix_cache_index.diskRestoreSpec;
    pub const highestCheckpointAtOrBelow = prefix_cache_index.highestCheckpointAtOrBelow;
    pub const lostReason = prefix_cache_index.lostReason;
    pub const highestCoveringCheckpoint = prefix_cache_index.highestCoveringCheckpoint;
    pub const deliverableShare = prefix_cache_index.deliverableShare;
    pub const qsaHistorySource = prefix_cache_index.qsaHistorySource;
    pub const resetSsmEntries = prefix_cache_index.resetSsmEntries;
    pub const findBestRestorableMatch = index_ops.findBestRestorableMatch;
    pub const RingRestore = prefix_cache_index.RingRestore;
    pub const ringRestore = prefix_cache_index.ringRestore;
    pub const clampLen = prefix_cache_index.clampLen;
    pub const findBestMatch = index_ops.findBestMatch;
    pub const lookupAndRestore = index_ops.lookupAndRestore;
    pub const lookupAndRestoreForSlot = index_ops.lookupAndRestoreForSlot;
    pub const lookupAndRestoreWithMedia = index_ops.lookupAndRestoreWithMedia;
    pub const poisonUnreadable = prefix_cache_index.poisonUnreadable;
    pub const lookupImpl = index_ops.lookupImpl;
    pub const retainedTokens = index_ops.retainedTokens;
    pub const RestoreMatch = prefix_cache_index.RestoreMatch;
    pub const restoreEntry = index_ops.restoreEntry;
    pub const RespelledPrompt = prefix_cache_index.RespelledPrompt;
    pub const respelledPrompt = index_ops.respelledPrompt;
    pub const respelledPromptWithMedia = index_ops.respelledPromptWithMedia;
    pub const recordsStamp = index_ops.recordsStamp;
    pub const RestoreKey = prefix_cache_index.RestoreKey;
    pub const reclaimableBytes = index_ops.reclaimableBytes;
    pub const EntryDigest = prefix_cache_index.EntryDigest;
    pub const DIGEST_PREFIX_TOKENS = prefix_cache_index.DIGEST_PREFIX_TOKENS;
    pub const prefixFingerprint = prefix_cache_index.prefixFingerprint;
    pub const digestsAlloc = index_ops.digestsAlloc;
    pub const reclaimableFromDigests = prefix_cache_index.reclaimableFromDigests;
    pub const reclaimableBytesFor = index_ops.reclaimableBytesFor;

    // ── Takeover/Checkout, Trim & Eviction (prefix_cache_evict.zig) ──
    pub const liveCacheBytes = prefix_cache_evict.liveCacheBytes;
    pub const snapshotBytes = prefix_cache_evict.snapshotBytes;
    pub const specSnapBytes = prefix_cache_evict.specSnapBytes;
    pub const snapshotRowBytes = prefix_cache_evict.snapshotRowBytes;
    pub const ringedBytes = prefix_cache_evict.ringedBytes;
    pub const RingTrim = prefix_cache_evict.RingTrim;
    pub const ringTrimLen = prefix_cache_evict.ringTrimLen;
    pub const TRIM_LOG_MAX_POS = prefix_cache_evict.TRIM_LOG_MAX_POS;
    pub const appendTrimFmt = prefix_cache_evict.appendTrimFmt;
    pub const formatTrimInputs = prefix_cache_evict.formatTrimInputs;
    pub const logTrimInputs = prefix_cache_evict.logTrimInputs;
    pub const SHED_SIM_MAX = prefix_cache_evict.SHED_SIM_MAX;
    pub const trimmedCheckpointBytes = prefix_cache_evict.trimmedCheckpointBytes;
    pub const shedSurvivorBytes = prefix_cache_evict.shedSurvivorBytes;
    pub const sheddableCheckpointBytes = evict_ops.sheddableCheckpointBytes;
    pub const trimLenForBudgetPure = prefix_cache_evict.trimLenForBudgetPure;
    pub const trimBillArm = prefix_cache_evict.trimBillArm;
    pub const trimLenBillingAllLower = prefix_cache_evict.trimLenBillingAllLower;
    pub const trimLenForBudget = evict_ops.trimLenForBudget;
    pub const wholeTakeEligible = prefix_cache_evict.wholeTakeEligible;
    pub const partialTakeEligible = prefix_cache_evict.partialTakeEligible;
    pub const movable = prefix_cache_evict.movable;
    pub const upFrontTakeEligible = prefix_cache_evict.upFrontTakeEligible;
    pub const beginCheckout = prefix_cache_evict.beginCheckout;
    pub const endCheckout = prefix_cache_evict.endCheckout;
    pub const checkoutIfEligible = evict_ops.checkoutIfEligible;
    pub const checkoutRestored = evict_ops.checkoutRestored;
    pub const donateCheckout = evict_ops.donateCheckout;
    pub const keepTakenPrefix = evict_ops.keepTakenPrefix;
    pub const donatedBytes = evict_ops.donatedBytes;
    pub const releaseCheckout = evict_ops.releaseCheckout;
    pub const releaseCheckoutMoved = evict_ops.releaseCheckoutMoved;
    pub const TruncateCheckpointsError = prefix_cache_evict.TruncateCheckpointsError;
    pub const truncateCheckpointsCap = prefix_cache_evict.truncateCheckpointsCap;
    pub const checkpointListBytes = prefix_cache_evict.checkpointListBytes;
    pub const rebillCheckpoints = evict_ops.rebillCheckpoints;
    pub const retainNewEntry = evict_ops.retainNewEntry;
    pub const declineIncoming = evict_ops.declineIncoming;
    pub const shedCheckpointsToFit = evict_ops.shedCheckpointsToFit;
    pub const shedRingCheckpoints = evict_ops.shedRingCheckpoints;
    pub const setBudget = evict_ops.setBudget;
    pub const setMaxEntries = evict_ops.setMaxEntries;
    pub const setMaxEntriesProtecting = evict_ops.setMaxEntriesProtecting;
    pub const evictOneLru = evict_ops.evictOneLru;
    pub const reclaimFromLru = evict_ops.reclaimFromLru;
    pub const reclaimFromLruProtecting = evict_ops.reclaimFromLruProtecting;
    pub const victimTrimLen = prefix_cache_evict.victimTrimLen;
    pub const trimVictim = evict_ops.trimVictim;
    pub const evictForSpace = evict_ops.evictForSpace;
    pub const releaseSessions = evict_ops.releaseSessions;
    pub const evictOneLruProgress = evict_ops.evictOneLruProgress;
    pub const dropLastRestored = evict_ops.dropLastRestored;
    pub const dropQsaGapEntry = evict_ops.dropQsaGapEntry;
    pub const evictAt = evict_ops.evictAt;
    pub const evictAtNoSpill = evict_ops.evictAtNoSpill;
    pub const evictOldestForTokens = evict_ops.evictOldestForTokens;
    pub const evictOldestForTokensDeferringSpill = evict_ops.evictOldestForTokensDeferringSpill;
    pub const flushDeferredEvicts = evict_ops.flushDeferredEvicts;
    pub const SHARED_RATIO_MIN_BYTES = prefix_cache_evict.SHARED_RATIO_MIN_BYTES;
    pub const SHARED_RETURN_DIVISOR = prefix_cache_evict.SHARED_RETURN_DIVISOR;
    pub const RESTORE_PIN_MIN_BYTES = prefix_cache_evict.RESTORE_PIN_MIN_BYTES;
    pub const RESTORE_PIN_RATIO = prefix_cache_evict.RESTORE_PIN_RATIO;
    pub const restoreWouldPinEntry = prefix_cache_evict.restoreWouldPinEntry;
    pub const evictLruToAdmit = evict_ops.evictLruToAdmit;
    pub const evictLruToAdmitProtecting = evict_ops.evictLruToAdmitProtecting;
    pub const lruIndexExcluding = evict_ops.lruIndexExcluding;
    pub const lruIndexExcludingIds = evict_ops.lruIndexExcludingIds;

    // ── Commit, SSD Flush & Checkpoint Donors (prefix_cache_commit.zig) ──
    pub const commit = commit_ops.commit;
    pub const commitWithMeta = commit_ops.commitWithMeta;
    pub const commitWithSsm = commit_ops.commitWithSsm;
    pub const commitWithState = commit_ops.commitWithState;
    pub const commitWithMediaState = commit_ops.commitWithMediaState;
    pub const commitWithMediaStateMeta = commit_ops.commitWithMediaStateMeta;
    pub const commitWithRing = commit_ops.commitWithRing;
    pub const commitWithRingMeta = commit_ops.commitWithRingMeta;
    pub const commitImpl = commit_ops.commitImpl;
    pub const spillDeclinedToDisk = commit_ops.spillDeclinedToDisk;
    pub const capturePendingDisk = commit_ops.capturePendingDisk;
    pub const ringCommitOf = prefix_cache_commit.ringCommitOf;
    pub const EntrySpecs = prefix_cache_commit.EntrySpecs;
    pub const entrySpecCommits = prefix_cache_commit.entrySpecCommits;
    pub const spillIdleEntries = commit_ops.spillIdleEntries;
    pub const oldestIdleIndex = commit_ops.oldestIdleIndex;
    pub const keptFrom = commit_ops.keptFrom;
    pub const unpersistableReason = prefix_cache_commit.unpersistableReason;
    pub const writeThroughHybrid = commit_ops.writeThroughHybrid;
    pub const writeThroughHybridWithChain = commit_ops.writeThroughHybridWithChain;
    pub const flushPendingRecord = commit_ops.flushPendingRecord;
    pub const releaseRingCpsToDisk = commit_ops.releaseRingCpsToDisk;
    pub const flushPendingDisk = commit_ops.flushPendingDisk;
    pub const flushDirtyEntries = commit_ops.flushDirtyEntries;
    pub const mergeCheckpointLists = commit_ops.mergeCheckpointLists;
    pub const mergeCheckpointListsCap = commit_ops.mergeCheckpointListsCap;
    pub const mergeDiskCheckpoints = prefix_cache_commit.mergeDiskCheckpoints;
    pub const takeCpsIfQsaBank = commit_ops.takeCpsIfQsaBank;
    pub const takeCpsIfQsaBankCap = commit_ops.takeCpsIfQsaBankCap;
    pub const bestCheckpointDonor = commit_ops.bestCheckpointDonor;
    pub const donorShared = prefix_cache_commit.donorShared;
    pub const RingDonor = prefix_cache_commit.RingDonor;
    pub const bestRingDonor = commit_ops.bestRingDonor;
    pub const shareRingCpsUpTo = prefix_cache_commit.shareRingCpsUpTo;
    pub const ringStepOf = prefix_cache_commit.ringStepOf;
    pub const thinRingCps = prefix_cache_commit.thinRingCps;
    pub const mergeRingCps = prefix_cache_commit.mergeRingCps;
    pub const ownRingCps = prefix_cache_commit.ownRingCps;
    pub const ringCpsUpTo = prefix_cache_commit.ringCpsUpTo;
    pub const freeRingCps = prefix_cache_commit.freeRingCps;
    pub const ringCpsBytes = prefix_cache_commit.ringCpsBytes;
    pub const cloneCheckpointsWithBank = prefix_cache_commit.cloneCheckpointsWithBank;
    pub const TextCps = prefix_cache_commit.TextCps;
    pub const textCheckpoints = commit_ops.textCheckpoints;
    pub const cloneCheckpointsUpTo = prefix_cache_commit.cloneCheckpointsUpTo;
    pub const keepNewestCheckpointsCap = commit_ops.keepNewestCheckpointsCap;
};

/// The line every request logs once its prefix lookup is done; `sushi bench` parses it to take the restore out of the prefill time.
pub fn restoreLogLine(buf: []u8, tag: []const u8, matched: usize, prompt_len: usize, tier: []const u8, restore_ms: u64) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s} reused {d} of {d} prompt tokens from {s}, prefilling {d}; lookup and restore {d} ms", .{ tag, matched, prompt_len, tier, prompt_len - matched, restore_ms });
}

// ── Pinned domain-routing smoke test (tests/test_test_bins.sh) ──
const testing = std.testing;
test "HotPrefixCache: shouldUse gates hybrid by enable_ssm_checkpoints" {
    // Plain attention: always allowed.
    try testing.expect(HotPrefixCache.shouldUse(false, false, false));
    try testing.expect(HotPrefixCache.shouldUse(false, false, true));
    // full_attention_interval-marks-hybrid: only with checkpoints enabled.
    try testing.expect(!HotPrefixCache.shouldUse(false, true, false));
    try testing.expect(HotPrefixCache.shouldUse(false, true, true));
    // Checkpoints-required archs: only with checkpoints enabled.
    try testing.expect(!HotPrefixCache.shouldUse(true, false, false));
    try testing.expect(HotPrefixCache.shouldUse(true, false, true));
}

test "HotPrefixCache: commit insert path tracks ssm_checkpoints_cap on OOM compaction" {
    const cpu = mlx.engine.stream();
    defer _ = mlx.mlx_stream_free(cpu);

    var tokens = [_]u32{ 10, 20, 30, 40, 50, 60 };
    var cache = try kv_cache.KVCache.init(testing.allocator, 0);
    defer cache.deinit();

    var failing = testing.FailingAllocator.init(testing.allocator, .{});
    const fa = failing.allocator();
    var hc = HotPrefixCache.initWithMem(fa, 4, 0);
    hc.arrays_on = cpu;
    hc.ssm_checkpoint_max = 2;
    defer hc.deinit();
    try hc.entries.ensureTotalCapacity(fa, 1);

    const cps = try fa.alloc(ssm_cache.SSMCheckpoint, 4);
    for (cps, 0..) |*cp, i| cp.* = .{ .pos = 100 * (i + 1), .layers = &.{} };

    // Allow `tokens_owned = dupe(...)` to succeed, then fail `boundCheckpointListCapAlloc`'s
    // scratch list so `commit()` compacts `eff_cps` in place and preserves `ssm_checkpoints_cap`.
    failing.fail_index = failing.alloc_index + 1;
    const status = try hc.commitWithSsm(&cache, &tokens, false, cps, null);
    try testing.expectEqual(CommitStatus{ .ok = tokens.len }, status);
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    const e = &hc.entries.items[0];
    try testing.expectEqual(@as(usize, 2), e.ssm_checkpoints.?.len);
    try testing.expectEqual(@as(usize, 4), e.ssm_checkpoints_cap);
}

test "highestCoveringCheckpoint: skips dangling lean checkpoints with no row holder above" {
    var dummy_layer = [_]ssm_cache.SSMCacheEntrySnapshot{.{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false }};
    const dangling = [_]ssm_cache.SSMCheckpoint{
        .{ .pos = 560, .layers = &dummy_layer, .lean = true },
    };
    try testing.expect(prefix_cache_index.highestCoveringCheckpoint(&dangling, 600) == null);
    const trailing_released = [_]ssm_cache.SSMCheckpoint{
        .{ .pos = 560, .layers = &dummy_layer, .lean = true },
        .{ .pos = 680, .layers = &dummy_layer, .released = true, .lean = false },
    };
    try testing.expect(prefix_cache_index.highestCoveringCheckpoint(&trailing_released, 600) == null);
    const backed = [_]ssm_cache.SSMCheckpoint{
        .{ .pos = 560, .layers = &dummy_layer, .lean = true },
        .{ .pos = 680, .layers = &dummy_layer, .lean = false },
    };
    try testing.expectEqual(@as(usize, 560), prefix_cache_index.highestCoveringCheckpoint(&backed, 600).?.pos);
}

test "kvp budget: stepped restore hands eviction protection to the request pin" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];
    var hc = HotPrefixCache.init(testing.allocator, 1);
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "kvp-handoff", 0, 128);
    const d = &hc.disk.?;
    defer d.deinit();
    d.kvp_required = true;
    d.max_bytes = 1;
    d.kvp_live_bytes = 4096;
    try d.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = &.{},
        .kv_len = 0,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
        .kvp_bytes = 4096,
    });
    d.restoring = .{ .id = 1, .pos = 128 };
    d.enforceBudget();
    try testing.expect(d.budget_deferred);
    hc.pending_restore = .{ .ctx = d, .step = undefined, .finish = struct {
        fn finish(raw: *anyopaque, _: @import("err_name.zig").CResult, out: *LookupResult) callconv(.c) bool {
            const disk: *kv_disk_cache.DiskTier = @ptrCast(@alignCast(raw));
            disk.restoring = null;
            out.* = .{ .matched = 128, .full_match = true, .disk_restore = .{ .id = 1, .rows = 128 } };
            return true;
        }
    }.finish };
    try testing.expect(hc.restorePending());
    var offset: usize = 0;
    {
        defer hc.flushDeferredBudget();
        const hit = hc.finishRestoreHoldingBudget(&offset, null).?;
        try testing.expect(!hc.restorePending());
        try d.pinKvpEntry(hit.disk_restore.?.id);
    }
    try testing.expect(d.budget_deferred);
    try testing.expectEqual(1, d.entryCount());
    d.unpinKvpEntry(1);
    try testing.expectEqual(0, d.entryCount());
    try testing.expect(!d.budget_deferred);
}

test "HotPrefixCache: clearRamEntries preserves disk tier and detachDisk frees pending/deferred state" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(testing.io, &buf)];

    var hc = HotPrefixCache.initWithMem(testing.allocator, 2, 1 << 20);
    defer hc.deinit();
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, testing.io, base, "ram-clear-keep-disk", 0, 128);
    try hc.disk.?.entries.append(testing.allocator, .{
        .id = 7,
        .tokens = &.{},
        .kv_len = 0,
        .has_tools = false,
        .quant = .dense,
        .bytes = 0,
        .chunk_bytes = &.{},
        .ssm_positions = &.{},
        .ssm_bytes = &.{},
        .last_used = 0,
    });
    const toks = try testing.allocator.dupe(u32, &.{ 1, 2, 3 });
    try hc.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = toks,
        .has_tools = false,
        .quant_config = .dense,
        .kv_bytes = 512,
        .last_used = 1,
        .disk_sync = .{ .pending = .{} },
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    });
    hc.current_kv_bytes = 512;
    hc.last_restored_entry_id = 1;
    hc.last_restored_snapshot_gen = 4;
    hc.last_restored_shared = 3;
    hc.last_restored_live = true;

    hc.clearRamEntries("prefix_cache_mem_gb disabled");
    try testing.expectEqual(@as(usize, 0), hc.entries.items.len);
    try testing.expectEqual(@as(u64, 0), hc.current_kv_bytes);
    try testing.expectEqual(@as(u64, 0), hc.last_restored_entry_id);
    try testing.expectEqual(@as(u64, 0), hc.last_restored_snapshot_gen);
    try testing.expectEqual(@as(usize, 0), hc.last_restored_shared);
    try testing.expect(!hc.last_restored_live);
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

    // Re-populate one dirty RAM entry + deferred evict + dirty flags, then detachDisk.
    const toks2 = try testing.allocator.dupe(u32, &.{ 4, 5 });
    try hc.entries.append(testing.allocator, .{
        .id = 2,
        .tokens = toks2,
        .has_tools = false,
        .quant_config = .dense,
        .kv_bytes = 256,
        .last_used = 2,
        .disk_sync = .{ .pending = .{ .restored = .{ .id = 7, .rows = 2 }, .staged_id = 7 } },
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    });
    hc.current_kv_bytes = 256;
    const ev_toks = try testing.allocator.dupe(u32, &.{ 6, 7 });
    try hc.deferred_evicts.pushBack(testing.allocator, .{
        .id = 3,
        .tokens = ev_toks,
        .has_tools = false,
        .quant_config = .dense,
        .kv_bytes = 128,
        .last_used = 3,
        .disk_sync = .{ .pending = .{} },
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    });
    hc.disk_dirty = true;
    hc.disk_only_written_id = 7;
    hc.disk_only_written_seq = 9;
    hc.last_restored_disk_id = 7;
    hc.last_restored_held = true;
    hc.lazy_disk_persist = true;

    var detached = hc.detachDisk().?;
    defer detached.deinit();
    try testing.expect(hc.disk == null);
    try testing.expect(!hc.lazy_disk_persist);
    try testing.expect(!hc.disk_dirty);
    try testing.expectEqual(@as(?u64, null), hc.disk_only_written_id);
    try testing.expectEqual(@as(u64, 0), hc.disk_only_written_seq);
    try testing.expectEqual(@as(?u64, null), hc.last_restored_disk_id);
    try testing.expect(!hc.last_restored_held);
    try testing.expectEqual(@as(usize, 0), hc.deferred_evicts.len);
    try testing.expectEqual(prefix_cache_types.DiskSync.none, hc.entries.items[0].disk_sync);
    try testing.expect(!hc.entries.items[0].isDiskDirty());
    try testing.expectEqual(@as(?kv_disk_cache.RestoredRows, null), hc.entries.items[0].diskRestored());
    try testing.expectEqual(@as(?u64, null), hc.entries.items[0].diskWrittenId());
    try testing.expect(!hc.hasDirtyEntries());

    // Comptime guard: side-channel commit_* fields and takeCommitMeta must never return.
    comptime {
        std.debug.assert(!@hasField(HotPrefixCache, "commit_end_note"));
        std.debug.assert(!@hasField(HotPrefixCache, "commit_restored"));
        std.debug.assert(!@hasField(HotPrefixCache, "commit_media_chain"));
        std.debug.assert(!@hasField(HotPrefixCache, "commit_slot"));
        std.debug.assert(!@hasDecl(HotPrefixCache, "takeCommitMeta"));
        std.debug.assert(!@hasField(Entry, "disk_dirty"));
        std.debug.assert(!@hasField(Entry, "disk_restored"));
        std.debug.assert(!@hasField(Entry, "disk_written_id"));
        std.debug.assert(!@hasField(Entry, "spill_durable"));
    }
}

test "prefix_cache: DiskSync state transitions enforce invariants across pending, persisted, restored, and none" {
    const t = std.testing;
    const donor: kv_disk_cache.RestoredRows = .{ .id = 11, .rows = 512 };

    // 1. Clean RAM-only commit -> .none
    var s = DiskSync.forCommit(false, null);
    try t.expectEqual(DiskSync.none, s);
    try t.expect(!s.isDirty());
    try t.expect(!s.isSpillDurable());
    try t.expectEqual(@as(?kv_disk_cache.RestoredRows, null), s.restoredRows());
    try t.expectEqual(@as(?u64, null), s.writtenId());

    // 2. Clean SSD-restored commit -> .restored; trimming below donor clears it to .none
    s = DiskSync.forCommit(false, donor);
    try t.expect(!s.isDirty());
    try t.expect(!s.isSpillDurable());
    try t.expectEqual(@as(?kv_disk_cache.RestoredRows, donor), s.restoredRows());
    s.dropRestoredPast(512);
    try t.expectEqual(@as(?kv_disk_cache.RestoredRows, donor), s.restoredRows());
    s.dropRestoredPast(256);
    try t.expectEqual(DiskSync.none, s);

    // 3. Dirty commit with donor -> .pending; noteStaged keeps it pending until markClean
    s = DiskSync.forCommit(true, donor);
    try t.expect(s.isDirty());
    try t.expect(!s.isSpillDurable());
    s.noteStaged(99);
    try t.expect(s.isDirty());
    try t.expectEqual(@as(?u64, 99), s.writtenId());
    try t.expectEqual(@as(?kv_disk_cache.RestoredRows, donor), s.restoredRows());

    // Superseded idle confirm (opt_disk_id == null) preserves staged_id and transitions to .persisted
    s.markClean(null);
    try t.expect(!s.isDirty());
    try t.expect(!s.isSpillDurable());
    try t.expectEqual(@as(?u64, 99), s.writtenId());
    try t.expectEqual(@as(?kv_disk_cache.RestoredRows, donor), s.restoredRows());

    // 4. markSpillDurable & clearSpillDurable toggle durability only in .persisted;
    //    noteStaged on .persisted updates disk_id and clears stale spill_durable.
    s.markSpillDurable(105);
    try t.expect(!s.isDirty());
    try t.expect(s.isSpillDurable());
    try t.expectEqual(@as(?u64, 105), s.writtenId());
    s.noteStaged(106);
    try t.expect(!s.isDirty());
    try t.expect(!s.isSpillDurable());
    try t.expectEqual(@as(?u64, 106), s.writtenId());
    s.markSpillDurable(106);
    s.clearSpillDurable();
    try t.expect(!s.isSpillDurable());
    try t.expectEqual(@as(?u64, 106), s.writtenId());

    // 5. markPending from .persisted clears spill_durable and retains donor + staged_id
    s.markSpillDurable(106);
    s.markPending();
    try t.expect(s.isDirty());
    try t.expect(!s.isSpillDurable());
    try t.expectEqual(@as(?u64, 106), s.writtenId());
    try t.expectEqual(@as(?kv_disk_cache.RestoredRows, donor), s.restoredRows());
}

test "HotPrefixCache: clearRamEntries and invalidateAll preserve checked-out entries" {
    var hc = HotPrefixCache.initWithMem(testing.allocator, 4, 1 << 20);
    defer hc.deinit();

    const t_live = try testing.allocator.dupe(u32, &.{ 1, 2, 3 });
    try hc.entries.append(testing.allocator, .{
        .id = 1,
        .tokens = t_live,
        .has_tools = false,
        .quant_config = .dense,
        .kv_bytes = 512,
        .last_used = 1,
        .checkout = .{ .slot = 1, .kind = .whole },
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    });
    const t_idle = try testing.allocator.dupe(u32, &.{ 4, 5 });
    try hc.entries.append(testing.allocator, .{
        .id = 2,
        .tokens = t_idle,
        .has_tools = false,
        .quant_config = .dense,
        .kv_bytes = 256,
        .last_used = 2,
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    });
    hc.current_kv_bytes = 768;
    hc.last_restored_entry_id = 1;
    hc.last_restored_snapshot_gen = 9;
    hc.last_restored_live = true;

    hc.clearRamEntries("disable ram");
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u64, 1), hc.entries.items[0].id);
    try testing.expectEqual(@as(u64, 512), hc.current_kv_bytes);
    // Checked-out last-restored entry is kept, so its restore metadata remains intact.
    try testing.expectEqual(@as(u64, 1), hc.last_restored_entry_id);
    try testing.expectEqual(@as(u64, 9), hc.last_restored_snapshot_gen);
    try testing.expect(hc.last_restored_live);

    const t_idle2 = try testing.allocator.dupe(u32, &.{ 6, 7 });
    try hc.entries.append(testing.allocator, .{
        .id = 3,
        .tokens = t_idle2,
        .has_tools = false,
        .quant_config = .dense,
        .kv_bytes = 128,
        .last_used = 3,
        .snapshot = .{ .entries = &.{}, .step = 0, .allocator = testing.allocator, .config = .dense },
    });
    hc.current_kv_bytes = 640;

    hc.invalidateAll("suspect");
    try testing.expectEqual(@as(usize, 1), hc.entries.items.len);
    try testing.expectEqual(@as(u64, 1), hc.entries.items[0].id);
    try testing.expectEqual(@as(u64, 512), hc.current_kv_bytes);
}
