//! Shared types, constants, and stateless entry/checkpoint helpers for the hot prefix cache
//! (`prefix_cache_evict.zig`, `prefix_cache_index.zig`, `prefix_cache_commit.zig`, `prefix_cache.zig`,
//! `restore_dump.zig`).
//!
//! Strictly acyclic leaf (Rank 1): never imports `prefix_cache.zig`, `prefix_cache_evict.zig`,
//! `prefix_cache_index.zig`, `prefix_cache_commit.zig`, `prefix_cache_admin.zig`, `kv_disk_cache.zig`,
//! `restore_dump.zig`, or `model.zig`.

const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const kv_quant = @import("kv_quant.zig");
const kv_disk_types = @import("kv_disk_types.zig");
const prefix_cache_abi = @import("prefix_cache_abi.zig");
const disk_format = @import("disk_format.zig");
const log = @import("log.zig");
const err_name = @import("err_name.zig");
const arch_meta = @import("arch/meta.zig");
const prefix_aux_types = @import("arch/prefix_aux_types.zig");
const prefix_vtable = @import("arch/prefix_vtable.zig");
const prefix_policy = @import("prefix_policy.zig");

const KVCache = kv_cache.KVCache;
const KVCacheSnapshot = kv_cache.KVCacheSnapshot;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const SSMCheckpoint = ssm_cache.SSMCheckpoint;

pub const MIN_CANCELLED_COMMIT_TOKENS: usize = 256;

/// Shortest prefix an idle entry is trimmed down to for room. A restore under it saves about a
/// quarter of a second of prefill, and the remnant would still hold an entry slot.
pub const MIN_TRIMMED_VICTIM_TOKENS: usize = 512;

/// Shortest prefix a ring-checkpoint restore reuses; below it the request cold-prefills.
pub const RING_RESTORE_MIN_TOKENS = prefix_policy.RING_RESTORE_MIN_TOKENS;

/// Ring checkpoints one entry keeps, thinned so the lowest (a shared preamble) and the newest
/// (where the conversation goes on) stay (`thinRingCps`). One is ~16 MiB at kv8 on the ringed pack served.
pub const RING_CHECKPOINT_MAX: usize = 8;

/// Ring checkpoints a hot entry keeps in RAM when the SSD tier holds the older ones.
pub const RING_CHECKPOINT_RAM_KEEP: usize = 2;

/// Message starts one prefill takes a ring checkpoint at (`ringMarkPositions`).
pub const RING_MARKS_MAX = prefix_policy.RING_MARKS_MAX;

/// The special token that opens a message in the served chat templates: where the marks sit.
pub const RING_MARK_TOKEN = "<|im_start|>";

/// Ring checkpoints one slot holds at once: its restore, its marks and its prompt end
/// (`server.slotRingBytes` bills them).
pub const SLOT_RING_CHECKPOINTS: usize = 2 + RING_MARKS_MAX;

/// KDA-class checkpoints the RAM tier's hot entry keeps (the newest) when an SSD tier holds the rest.
pub const CHECKPOINT_HOT_KEPT: u32 = 2;

/// A count of this keeps every entry the byte budget and admission allow; a served cache's count is its model's `max_concurrent`.
pub const unlimited_entries: u32 = std.math.maxInt(u32);

pub const DIGEST_PREFIX_TOKENS: usize = MIN_CANCELLED_COMMIT_TOKENS;

comptime {
    std.debug.assert(SLOT_RING_CHECKPOINTS <= RING_CHECKPOINT_MAX);
}

/// Why a lookup that found a real raw token match still restored nothing.
pub const MissKind = enum {
    /// Nothing worth naming: no key-compatible entry, or a shared prefix under
    /// the commit floor. An ordinary cold start; stays quiet.
    cold,
    /// Entries shared a real prefix and not one of them could restore it.
    /// This is the expensive miss and it owes a line.
    no_checkpoint,
};

/// What `findBestRestorableMatch` saw before its restorability filter ran.
pub const MatchProbe = struct { candidates: usize = 0, best_raw: usize = 0 };

pub fn missKind(candidates: usize, best_raw: usize) MissKind {
    if (candidates == 0) return .cold;
    if (best_raw < MIN_CANCELLED_COMMIT_TOKENS) return .cold;
    return .no_checkpoint;
}

/// Why an oversized commit retained nothing; every variant carries a non-empty, distinct reason line.
pub const TrimDecline = enum {
    no_restorable_prefix,
    snapshot_copy_failed,
    checkpoint_list_copy_failed,
    qsa_history_slice_failed,

    pub fn reason(self: TrimDecline) []const u8 {
        return switch (self) {
            .no_restorable_prefix => "no restorable prefix fits the budget",
            .snapshot_copy_failed => "every trimmed KV copy failed",
            .checkpoint_list_copy_failed => "the trimmed checkpoint list copy failed",
            .qsa_history_slice_failed => "the QSA indexer history could not be carried onto the kept checkpoint",
        };
    }

    comptime {
        const tags = std.meta.tags(TrimDecline);
        for (tags, 0..) |a, i| {
            const ra = a.reason();
            if (ra.len == 0) @compileError("TrimDecline." ++ @tagName(a) ++ ".reason() must be non-empty");
            for (tags[i + 1 ..]) |b| {
                if (std.mem.eql(u8, ra, b.reason())) {
                    @compileError("TrimDecline." ++ @tagName(a) ++ " and ." ++ @tagName(b) ++ " must have distinct reason() strings");
                }
            }
        }
    }
};

comptime {
    _ = TrimDecline;
}

/// Outcome of a cache commit, so callers can log the truth.
pub const CommitStatus = union(enum) {
    /// Entry committed (inserted or replaced) at this many tokens — the
    /// post-trim EFFECTIVE length, never the candidate's forwarded length.
    ok: usize,
    /// Full state captured for the SSD tier; no idle RAM entry retained.
    disk_only: usize,
    /// The budget decline kept a resident entry that already covers this
    /// many tokens; the longer candidate was discarded (details logged).
    kept_resident: usize,
    /// Declined: oversized with no restorable trim under the budget, or the
    /// trim copy failed. The decline site logs the reason.
    declined,
};

/// How a lookup runs a restore from SSD.
pub const DiskArm = enum {
    /// Read whole, inside the lookup.
    whole,
    /// Planned inside the lookup and left pending (`LookupResult.pending`) where the arch's state is read in place;
    /// read whole elsewhere.
    stepped,
    /// Not consulted: the lookup that follows a pending restore which did not install.
    off,
};

/// A restore from SSD planned and not yet read, of the one request whose lookup left it pending.
pub const PendingRestore = struct {
    ctx: *anyopaque,
    /// Reads the next blocks: one whatever its size, then what fits in `max_bytes`. Writes false to `more_out` once all are read.
    step: *const fn (ctx: *anyopaque, max_bytes: u64, more_out: *bool) callconv(.c) err_name.CResult,
    /// Ends the restore and frees `ctx`. Returns true and writes `out` on success, else false.
    finish: *const fn (ctx: *anyopaque, failed: err_name.CResult, out: *LookupResult) callconv(.c) bool,

    pub fn callStep(self: PendingRestore, max_bytes: u64) anyerror!bool {
        var more: bool = false;
        try self.step(self.ctx, max_bytes, &more).unwrap();
        return more;
    }

    pub fn callFinish(self: PendingRestore, failed: ?anyerror) ?LookupResult {
        const status: err_name.CResult = if (failed) |e| .fail(e) else .success();
        var out: LookupResult = undefined;
        if (!self.finish(self.ctx, status, &out)) return null;
        return out;
    }
};

comptime {
    err_name.assertNoRawErrors(PendingRestore);
}

pub const HotPrefixCacheOpaque = prefix_cache_abi.HotPrefixCacheOpaque;
pub const EntryOpaque = prefix_cache_abi.EntryOpaque;
pub const SpecSnapOpaque = prefix_cache_abi.SpecSnapOpaque;
pub const LookupResult = prefix_cache_abi.LookupResult;

/// A ringed slot's restore points (`KVCache.ringCheckpoint`), handed to the commit that owns them from then on.
pub const SlotRingCps = struct {
    fork: ?KVCacheSnapshot = null,
    prompt_end: ?KVCacheSnapshot = null,
    marks: [RING_MARKS_MAX]KVCacheSnapshot = undefined,
    n_marks: usize = 0,

    pub fn deinit(self: *SlotRingCps) void {
        if (self.fork) |*r| r.deinit();
        if (self.prompt_end) |*r| r.deinit();
        self.dropMarks();
        self.* = .{};
    }

    fn dropMarks(self: *SlotRingCps) void {
        for (self.marks[0..self.n_marks]) |*m| m.deinit();
        self.n_marks = 0;
    }

    pub fn armMarks(self: *SlotRingCps, cache: *const KVCache, positions: []const usize) void {
        self.dropMarks();
        for (positions[0..@min(positions.len, RING_MARKS_MAX)]) |p| {
            self.marks[self.n_marks] = cache.ringMark(p) catch return;
            self.n_marks += 1;
        }
    }

    pub fn markSlice(self: *SlotRingCps) []KVCacheSnapshot {
        return self.marks[0..self.n_marks];
    }

    pub fn keepCompleteMarks(self: *SlotRingCps, cache: *const KVCache) void {
        var kept: usize = 0;
        for (self.marks[0..self.n_marks]) |*m| {
            if (cache.ringMarkComplete(m)) {
                self.marks[kept] = m.*;
                kept += 1;
            } else m.deinit();
        }
        self.n_marks = kept;
    }

    pub fn bytes(self: *const SlotRingCps) u64 {
        var total: u64 = 0;
        if (self.fork) |*c| total += ssm_cache.kvEntriesBytes(c.entries);
        if (self.prompt_end) |*c| total += ssm_cache.kvEntriesBytes(c.entries);
        for (self.marks[0..self.n_marks]) |*c| total += ssm_cache.kvEntriesBytes(c.entries);
        return total;
    }
};

/// Re-exported from `prefix_policy.zig` so the SSD tier shares the exact same media rules.
pub const MediaSpan = prefix_policy.MediaSpan;
pub const chainKey = prefix_policy.chainKey;
pub const crossKeyBoundary = prefix_policy.crossKeyBoundary;
pub const mediaShareLimit = prefix_policy.mediaShareLimit;
pub const MediaStamp = prefix_policy.MediaStamp;
pub const truncatedMediaKey = prefix_policy.truncatedMediaKey;
pub const SpecAdopt = prefix_policy.SpecAdopt;
pub const specAdoptPlan = prefix_policy.specAdoptPlan;

/// A request's media identity, as the rule the SSD tier applies to each stored record.
pub const MediaRule = struct {
    vision_key: u64 = 0,
    media_start: ?usize = null,
    chain: []const MediaSpan = &.{},

    pub fn limits(self: *const MediaRule) kv_disk_types.MediaLimits {
        return .{ .rule = .{ .ctx = self, .limitFor = limitFor } };
    }

    fn limitFor(ctx: *const anyopaque, entry_key: u64, has_entry_start: bool, entry_start: u32, out: *u32) callconv(.c) bool {
        const self: *const MediaRule = @ptrCast(@alignCast(ctx));
        const es: ?usize = if (has_entry_start) @as(usize, entry_start) else null;
        const boundary = mediaShareLimit(entry_key, es, self.vision_key, self.media_start, self.chain) orelse return false;
        out.* = std.math.cast(u32, boundary) orelse kv_disk_types.MediaLimits.UNBOUNDED;
        return true;
    }
};

/// Rows of a record the SSD tier may hold.
pub fn diskTextLen(tokens_len: usize, vision_key: u64, media_start: ?usize) usize {
    if (vision_key != 0 and media_start == null) return 0;
    return tokens_len;
}

/// Restore by move, one slot's take of an entry's KV buffers (`KVCache.adopt`).
pub const Checkout = struct {
    slot: usize,
    kind: Kind,
    donated: ?u64 = null,

    pub const Kind = union(enum) {
        whole,
        partial: usize,
    };
};

/// Tokens of an entry's head the lookup compares inline, before it walks the rest of the prefix.
pub const HEAD_PREFILTER_TOKENS = 8;

/// `Entry.head_len` of an entry whose head was never stamped (a literal in a test): the lookup reads its head fresh.
pub const HEAD_UNSET: u8 = std.math.maxInt(u8);

pub const EntryHead = struct { ids: [HEAD_PREFILTER_TOKENS]u32, len: u8 };

/// The compact head of `tokens`: the first `HEAD_PREFILTER_TOKENS` ids.
pub fn entryHead(tokens: []const u32) EntryHead {
    var head: EntryHead = .{ .ids = @splat(0), .len = 0 };
    const n = @min(tokens.len, HEAD_PREFILTER_TOKENS);
    head.len = @intCast(n);
    @memcpy(head.ids[0..n], tokens[0..n]);
    return head;
}

/// SSD-tier synchronization state of a RAM `Entry`.
/// Replaces the 4 flat fields (`spill_durable`, `disk_dirty`, `disk_restored`, `disk_written_id`)
/// so pending/dirty entries can never be marked `spill_durable`, and clearing/detaching SSD
/// resets all disk-sync state atomically to `.none`.
pub const DiskSync = union(enum) {
    /// No SSD link or pending write (clean RAM-only, or SSD detached/cleared).
    none,
    /// Clean RAM entry backed by an SSD donor (not yet re-persisted as its own entry).
    restored: kv_disk_types.RestoredRows,
    /// Unflushed RAM changes awaiting lazy/idle/eviction/shutdown spill to SSD.
    /// `restored` preserves the SSD donor for chunk linking; `staged_id` records an
    /// in-flight async background writer entry id until durability is confirmed.
    pending: PendingWrite,
    /// Snapshot persisted to the SSD tier (`disk_id` from `DiskTier`).
    /// `spill_durable` is set only after `spillOneIdleEntry` verifies whole-entry durability.
    persisted: Persisted,

    pub const PendingWrite = struct {
        restored: ?kv_disk_types.RestoredRows = null,
        staged_id: ?u64 = null,
    };

    pub const Persisted = struct {
        disk_id: u64,
        restored: ?kv_disk_types.RestoredRows = null,
        spill_durable: bool = false,
    };

    pub inline fn forCommit(dirty: bool, restored_rows: ?kv_disk_types.RestoredRows) DiskSync {
        if (dirty) return .{ .pending = .{ .restored = restored_rows } };
        if (restored_rows) |dr| return .{ .restored = dr };
        return .none;
    }

    pub inline fn isDirty(self: DiskSync) bool {
        return self == .pending;
    }

    pub inline fn isSpillDurable(self: DiskSync) bool {
        return switch (self) {
            .persisted => |p| p.spill_durable,
            else => false,
        };
    }

    pub inline fn restoredRows(self: DiskSync) ?kv_disk_types.RestoredRows {
        return switch (self) {
            .none => null,
            .restored => |dr| dr,
            .pending => |p| p.restored,
            .persisted => |p| p.restored,
        };
    }

    pub inline fn writtenId(self: DiskSync) ?u64 {
        return switch (self) {
            .none, .restored => null,
            .pending => |p| p.staged_id,
            .persisted => |p| p.disk_id,
        };
    }

    pub inline fn markPending(self: *DiskSync) void {
        switch (self.*) {
            .none => self.* = .{ .pending = .{} },
            .restored => |dr| self.* = .{ .pending = .{ .restored = dr } },
            .pending => {},
            .persisted => |p| self.* = .{ .pending = .{ .restored = p.restored, .staged_id = p.disk_id } },
        }
    }

    pub inline fn noteStaged(self: *DiskSync, disk_id: u64) void {
        switch (self.*) {
            .pending => |*p| p.staged_id = disk_id,
            .none => self.* = .{ .persisted = .{ .disk_id = disk_id } },
            .restored => |dr| self.* = .{ .persisted = .{ .disk_id = disk_id, .restored = dr } },
            .persisted => |*p| {
                p.disk_id = disk_id;
                p.spill_durable = false;
            },
        }
    }

    pub inline fn notePersisted(self: *DiskSync, disk_id: u64) void {
        self.* = .{ .persisted = .{
            .disk_id = disk_id,
            .restored = self.restoredRows(),
            .spill_durable = false,
        } };
    }

    pub inline fn markSpillDurable(self: *DiskSync, disk_id: u64) void {
        self.* = .{ .persisted = .{
            .disk_id = disk_id,
            .restored = self.restoredRows(),
            .spill_durable = true,
        } };
    }

    pub inline fn clearSpillDurable(self: *DiskSync) void {
        switch (self.*) {
            .persisted => |*p| p.spill_durable = false,
            else => {},
        }
    }

    pub inline fn markClean(self: *DiskSync, opt_disk_id: ?u64) void {
        const id = opt_disk_id orelse self.writtenId();
        const donor = self.restoredRows();
        if (id) |sid| {
            self.* = .{ .persisted = .{ .disk_id = sid, .restored = donor, .spill_durable = false } };
        } else if (donor) |dr| {
            self.* = .{ .restored = dr };
        } else {
            self.* = .none;
        }
    }

    pub inline fn dropRestoredPast(self: *DiskSync, len: usize) void {
        switch (self.*) {
            .none => {},
            .restored => |dr| if (dr.rows > len) {
                self.* = .none;
            },
            .pending => |*p| if (p.restored) |dr| if (dr.rows > len) {
                p.restored = null;
            },
            .persisted => |*p| if (p.restored) |dr| if (dr.rows > len) {
                p.restored = null;
            },
        }
    }
};

pub const Entry = struct {
    pub inline fn toOpaque(self: *Entry) *EntryOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *EntryOpaque) *Entry {
        return @ptrCast(@alignCast(p));
    }

    tokens: []u32,
    /// The first `head_len` ids of `tokens`, kept inline so the lookup's head compare never chases `tokens.ptr`.
    /// Every writer of `tokens` restamps it (`stampHead`); `HEAD_UNSET` means never stamped.
    head: [HEAD_PREFILTER_TOKENS]u32 = @splat(0),
    head_len: u8 = HEAD_UNSET,
    tokens_hash: u64 = 0,
    has_tools: bool,
    vision_key: u64 = 0,
    media_start: ?usize = null,
    cache_key: u64 = 0,
    id: u64 = 0,
    snapshot_gen: u64 = 0,
    snapshot: KVCacheSnapshot,
    last_used: u64,
    /// Number of successful RAM hits / in-place session extensions.
    hit_count: u32 = 0,
    /// SLRU protected segment: a reused prefix a one-shot scan's probationary victims cannot displace.
    /// Demoted (cleared) when the segment exceeds half the byte budget, so an entry that grows past the
    /// share returns to probationary instead of monopolizing it.
    protected: bool = false,
    quant_config: kv_quant.KVQuantConfig,
    /// SSD-tier synchronization state (replaces flat `spill_durable`, `disk_dirty`, `disk_restored`, `disk_written_id`).
    disk_sync: DiskSync = .none,
    end_note: []const u8 = "",
    kv_bytes: u64,
    ssm_checkpoints: ?[]SSMCheckpoint = null,
    ssm_checkpoints_cap: usize = 0,
    ssm_bytes: u64 = 0,
    mtp: ?SpecSnap = null,
    mtp_bytes: u64 = 0,
    ring_cps: ?[]KVCacheSnapshot = null,
    checkout: ?Checkout = null,

    pub inline fn isDiskDirty(self: *const Entry) bool {
        return self.disk_sync.isDirty();
    }

    pub inline fn isSpillDurable(self: *const Entry) bool {
        return self.disk_sync.isSpillDurable();
    }

    pub inline fn diskRestored(self: *const Entry) ?kv_disk_types.RestoredRows {
        return self.disk_sync.restoredRows();
    }

    pub inline fn diskWrittenId(self: *const Entry) ?u64 {
        return self.disk_sync.writtenId();
    }

    /// Re-read `head` from `tokens`: call after every write of `tokens`.
    pub fn stampHead(self: *Entry) void {
        const h = entryHead(self.tokens);
        self.head = h.ids;
        self.head_len = h.len;
    }
};

/// Where a hybrid restore puts its recurrent state: the slot's SSM entries, or the state an arch owns.
pub const Recurrent = prefix_vtable.Recurrent;

pub const RamMatch = prefix_cache_abi.RamMatch;

/// What the live cache held at commit time, captured before the RAM byte-budget trim.
pub const PendingDiskFlush = struct {
    snapshot: KVCacheSnapshot,
    tokens: []u32,
    tokens_hash: u64 = 0,
    has_tools: bool,
    media: MediaStamp = .{},
    media_chain: []MediaSpan = &.{},
    ssm_cps: ?[]SSMCheckpoint = null,
    ring_cps: ?[]KVCacheSnapshot = null,
    mtp: ?SpecSnap = null,
    restored: ?kv_disk_types.RestoredRows = null,
    /// RAM entry identity whose snapshot this pending record mirrors (`0` when `disk_only` or declined).
    ram_entry_id: u64 = 0,
    ram_snapshot_gen: u64 = 0,
    /// Monotonic `HotPrefixCache.counter` value assigned when this pending record was captured.
    commit_seq: u64 = 0,

    pub fn deinit(self: *PendingDiskFlush, allocator: std.mem.Allocator) void {
        self.snapshot.deinit();
        allocator.free(self.tokens);
        allocator.free(self.media_chain);
        if (self.ssm_cps) |cps| {
            for (cps) |*cp| cp.deinit(allocator);
            allocator.free(cps);
        }
        if (self.ring_cps) |cps| freeRingCps(allocator, cps);
        if (self.mtp) |*m| m.deinit();
    }
};

/// A committed speculative-side cache (MTP committed-history cache).
pub const SpecSnap = struct {
    pub inline fn toOpaqueConst(self: *const SpecSnap) *const SpecSnapOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaqueConst(p: *const SpecSnapOpaque) *const SpecSnap {
        return @ptrCast(@alignCast(p));
    }

    snapshot: KVCacheSnapshot,
    base_pos: usize,
    head_aux: ?ssm_cache.SSMCacheEntrySnapshot = null,
    head_pos_base: c_int = 0,
    head_marks: prefix_aux_types.QsaHeadMarkSet = .{},

    pub fn ofCommit(c: SpecCommit, snapshot: KVCacheSnapshot, s: mlx.mlx_stream) SpecSnap {
        const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
        defer if (owned_wide) |w| w.end();
        return .{
            .snapshot = snapshot,
            .base_pos = c.base_pos,
            .head_aux = if (c.head) |h| ssm_cache.ssmSnapshotWith(h, s, prefix_vtable.aux.ssmHooks()) else null,
            .head_pos_base = c.head_pos_base,
            .head_marks = prefix_aux_types.QsaHeadMarkSet.share(c.head_marks),
        };
    }

    pub fn deinit(self: *SpecSnap) void {
        self.snapshot.deinit();
        if (self.head_aux) |*a| ssm_cache.ssmSnapshotDeinit(a);
        self.head_aux = null;
        self.head_marks.deinit();
    }
};

/// What `commitWithState` reads to build a `SpecSnap`. `head` is set only by an in-checkpoint MTP head.
pub const SpecCommit = struct {
    cache: *const KVCache,
    base_pos: usize,
    head: ?*const SSMCacheEntry = null,
    head_pos_base: c_int = 0,
    head_marks: []const prefix_aux_types.QsaHeadMark = &.{},
};

/// Where `lookupAndRestore` puts a restored MTP history cache.
pub const SpecTarget = struct {
    cache: *KVCache,
    base_pos: *usize,
    head_arch: ?arch_meta.Tag = null,
    head_ptr: ?*prefix_vtable.TrunkOpaque = null,
};

/// What `evictLruToAdmit` gave up, and whether it was enough.
pub const EvictionReport = struct {
    entries: usize = 0,
    bytes: u64 = 0,
    accounted_bytes: u64 = 0,
    shared_stop: bool = false,
    admitted: bool = false,
};

/// Per-commit metadata passed explicitly to commit and write-through entry points.
pub const CommitMeta = struct {
    end_note: []const u8 = "",
    restored: ?kv_disk_types.RestoredRows = null,
    media_chain: []const MediaSpan = &.{},
    slot_id: ?usize = null,
};

/// The `last_restored_*` record of the lookup that just ran.
pub const Restored = struct {
    entry_id: u64 = 0,
    snapshot_gen: u64 = 0,
    shared: usize = 0,
    disk_id: ?u64 = null,
    held: bool = false,
    live: bool = false,
};

/// One resident entry, reduced to what a connection thread may know about it.
pub const EntryDigest = struct {
    fingerprint: u64,
    len: u32,
    kv_bytes: u64,
};

/// What a request shares with a retained entry besides tokens, for the entry to serve it.
pub const RestoreKey = struct {
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const MediaSpan,
    quant_config: kv_quant.KVQuantConfig,
    require_ssm_checkpoint: bool = false,
};

pub const RestoreMatch = struct { id: u64 = 0, tokens: u64 = 0 };

/// Output of `HotPrefixCache.respelledPromptWithMedia`: the spliced prompt token sequence along with
/// relocated media coordinates (`media_chain` is non-null iff the input `media.chain.len > 0`).
/// Caller owns `tokens` and `media_chain` (when non-null).
pub const RespelledPrompt = struct {
    tokens: []u32,
    media_chain: ?[]prefix_policy.MediaSpan = null,
    media_start: ?usize = null,

    pub fn deinit(self: RespelledPrompt, a: std.mem.Allocator) void {
        a.free(self.tokens);
        if (self.media_chain) |c| a.free(c);
    }
};

/// The stream the cache's arrays live on: the engine's on Sushi Cooler, MLX's otherwise.
pub fn arraysStream(arrays_on: ?mlx.mlx_stream) mlx.mlx_stream {
    return arrays_on orelse mlx.gpuStream();
}

pub fn bumpCounter(counter: *u64) u64 {
    counter.* += 1;
    return counter.*;
}

pub fn logResident(current_kv_bytes: u64, max_kv_bytes: u64, entry_count: usize, max_entries: u32) void {
    const mb = @as(f64, @floatFromInt(current_kv_bytes)) / (1024.0 * 1024.0);
    if (max_kv_bytes == 0) {
        if (max_entries == unlimited_entries) {
            log.info("  [hot-cache] resident={d:.2} MB ({d} entries)\n", .{ mb, entry_count });
        } else {
            log.info("  [hot-cache] resident={d:.2} MB ({d}/{d} entries)\n", .{ mb, entry_count, max_entries });
        }
    } else {
        const cap_mb = @as(f64, @floatFromInt(max_kv_bytes)) / (1024.0 * 1024.0);
        if (max_entries == unlimited_entries) {
            log.info("  [hot-cache] resident={d:.2} / {d:.2} MB ({d} entries)\n", .{ mb, cap_mb, entry_count });
        } else {
            log.info("  [hot-cache] resident={d:.2} / {d:.2} MB ({d}/{d} entries)\n", .{ mb, cap_mb, entry_count, max_entries });
        }
    }
}

pub fn snapshotBytes(snap: *const KVCacheSnapshot) u64 {
    var total: u64 = 0;
    for (snap.entries) |e| {
        if (!e.initialized) continue;
        total += @as(u64, mlx.mlx_array_size(e.keys.array)) * @as(u64, mlx.mlx_array_itemsize(e.keys.array));
        total += @as(u64, mlx.mlx_array_size(e.values.array)) * @as(u64, mlx.mlx_array_itemsize(e.values.array));
        if (snap.config.scheme != .off) {
            total += @as(u64, mlx.mlx_array_size(e.keys_scales.array)) * @as(u64, mlx.mlx_array_itemsize(e.keys_scales.array));
            total += @as(u64, mlx.mlx_array_size(e.values_scales.array)) * @as(u64, mlx.mlx_array_itemsize(e.values_scales.array));
            if (snap.config.hasBiases()) {
                total += @as(u64, mlx.mlx_array_size(e.keys_biases.array)) * @as(u64, mlx.mlx_array_itemsize(e.keys_biases.array));
                total += @as(u64, mlx.mlx_array_size(e.values_biases.array)) * @as(u64, mlx.mlx_array_itemsize(e.values_biases.array));
            }
        }
    }
    return total;
}

pub fn ringStepOf(cp: *const KVCacheSnapshot) usize {
    return cp.step;
}

pub fn freeRingCps(allocator: std.mem.Allocator, cps: []KVCacheSnapshot) void {
    for (cps) |*c| c.deinit();
    allocator.free(cps);
}

pub fn ringCpsBytes(cps: ?[]const KVCacheSnapshot) u64 {
    var total: u64 = 0;
    for (cps orelse return 0) |*c| total += snapshotBytes(c);
    return total;
}

/// Thin an owned ascending list to `max_len` checkpoints and by at least `need_free` bytes,
/// dropping where coverage loses least: the lowest (a shared preamble) and the newest stay
/// longest. Consumes `cps` on every path; null when none survives.
pub fn thinRingCps(allocator: std.mem.Allocator, cps: []KVCacheSnapshot, max_len: usize, need_free: u64) !?[]KVCacheSnapshot {
    if (cps.len == 0) {
        allocator.free(cps);
        return null;
    }
    errdefer freeRingCps(allocator, cps);
    const Item = struct {
        idx: usize,
        cp: KVCacheSnapshot,
        fn stepOf(it: *const @This()) usize {
            return it.cp.step;
        }
    };
    var live = try std.ArrayList(Item).initCapacity(allocator, cps.len);
    defer live.deinit(allocator);
    for (cps, 0..) |cp, idx| live.appendAssumeCapacity(.{ .idx = idx, .cp = cp });
    var freed: u64 = 0;
    while (live.items.len > 0 and (live.items.len > max_len or freed < need_free)) {
        const k = ssm_cache.spanPreservingDropIndex(Item, live.items, Item.stepOf, .min_span_recency, null);
        freed +|= snapshotBytes(&live.items[k].cp);
        _ = live.orderedRemove(k);
    }
    if (live.items.len == cps.len) return cps;
    const kept: ?[]KVCacheSnapshot = if (live.items.len == 0) null else blk: {
        const out = try allocator.alloc(KVCacheSnapshot, live.items.len);
        for (live.items, out) |it, *dst| dst.* = it.cp;
        break :blk out;
    };
    var keep_idx: usize = 0;
    for (cps, 0..) |*c, idx| {
        if (keep_idx < live.items.len and live.items[keep_idx].idx == idx) {
            keep_idx += 1;
        } else {
            c.deinit();
        }
    }
    allocator.free(cps);
    return kept;
}

/// Free everything an Entry owns: token buffer, KV snapshot, SSM checkpoint array.
pub fn freeEntryOwnedState(allocator: std.mem.Allocator, e: *Entry) void {
    allocator.free(e.tokens);
    e.snapshot.deinit();
    if (e.ssm_checkpoints) |cps| {
        for (cps) |*cp| cp.deinit(allocator);
        const full = disk_format.fullSlice(SSMCheckpoint, cps, e.ssm_checkpoints_cap);
        if (full.len > 0) allocator.free(full);
        e.ssm_checkpoints = null;
        e.ssm_checkpoints_cap = 0;
    }
    if (e.mtp) |*m| {
        m.deinit();
        e.mtp = null;
    }
    if (e.ring_cps) |r| {
        freeRingCps(allocator, r);
        e.ring_cps = null;
    }
}

/// The largest checkpoint whose `pos <= limit` (checkpoints are sorted ascending).
pub fn highestCheckpointAtOrBelow(cps: []const SSMCheckpoint, limit: usize) ?*const SSMCheckpoint {
    var lo: usize = 0;
    var hi: usize = cps.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (cps[mid].pos <= limit) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    var i = lo;
    while (i > 0) {
        i -= 1;
        const cp = &cps[i];
        if (cp.layers.len == 0 or cp.isReleased()) continue;
        return cp;
    }
    return null;
}

/// Reset every SSM entry to the uninitialized (cold) state.
pub fn resetSsmEntries(entries: []SSMCacheEntry) void {
    for (entries) |*ssm| {
        ssm_cache.ssmFreeFixed(ssm);
        _ = mlx.mlx_array_free(ssm.conv_state);
        _ = mlx.mlx_array_free(ssm.ssm_state);
        ssm.conv_state = mlx.mlx_array_new();
        ssm.ssm_state = mlx.mlx_array_new();
        ssm.initialized = false;
        if (prefix_vtable.prefixAux()) |aux| aux.ssm_free_qsa_state(ssm);
        ssm.ple_prev_valid = false;
    }
    ssm_cache.ssmDetachFromGroup(entries);
}

pub fn takeCpsIfQsaBankCap(allocator: std.mem.Allocator, qsa_history_required: bool, cps: []SSMCheckpoint, cps_cap: usize) ?[]SSMCheckpoint {
    if (!qsa_history_required) return cps;
    if (if (prefix_vtable.prefixAux()) |aux| aux.checkpoint_list_has_qsa_pooled(cps) else false) return cps;
    for (cps) |*cp| cp.deinit(allocator);
    const full = disk_format.fullSlice(SSMCheckpoint, cps, cps_cap);
    if (full.len > 0) allocator.free(full);
    log.info("  [hot-cache] dropped checkpoints: no QSA indexer bank\n", .{});
    return null;
}

/// FNV-1a over the first `DIGEST_PREFIX_TOKENS` ids; null under the restore floor.
pub fn prefixFingerprint(tokens: []const u32) ?u64 {
    if (tokens.len < DIGEST_PREFIX_TOKENS) return null;
    var h: u64 = 0xcbf29ce484222325;
    for (tokens[0..DIGEST_PREFIX_TOKENS]) |t| {
        h ^= t;
        h *%= 0x100000001b3;
    }
    return h;
}

/// The connection thread's half of the rule: residency minus the largest entry this prompt could restore from.
pub fn reclaimableFromDigests(
    digests: []const EntryDigest,
    residency: u64,
    prompt_fingerprint: ?u64,
) u64 {
    const fp = prompt_fingerprint orelse return residency;
    var pinned: u64 = 0;
    for (digests) |d| {
        if (d.fingerprint == fp) pinned = @max(pinned, d.kv_bytes);
    }
    return residency -| pinned;
}
