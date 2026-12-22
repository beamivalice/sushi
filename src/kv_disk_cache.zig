//! SSD tier for the hot prefix cache — chunked KV persistence.
//!
//! Committed KV prefixes are persisted to disk as position-chunked
//! safetensors, so previously-seen prefixes survive server restarts and RAM
//! evictions and are RESTORED instead of recomputed. Two-tier flow:
//!
//!   commit  → RAM entry (refcount snapshot, unchanged) + chunk-APPEND to
//!             disk. Only chunks not yet on disk are written — a multi-turn
//!             agent session pays one bounded partial-chunk rewrite + the new
//!             tail per turn, never a full re-serialize.
//!   lookup  → longest-prefix match across RAM entries as before; the disk
//!             index is consulted when it can beat the RAM match by at least
//!             one chunk (fresh boot, post-eviction). The entry is rebuilt
//!             into the live cache and the normal truncate-then-prefill path
//!             continues.
//!
//! Layout (one root per model fingerprint — path + config.json identity):
//!   <base>/<fingerprint>/e<id>/meta.json    commit point (written tmp+rename
//!                                           LAST; an entry without it is a
//!                                           crash leftover and is GC'd)
//!   <base>/<fingerprint>/e<id>/tokens.bin   LE u32 token ids (prompt ++ gen)
//!   <base>/<fingerprint>/e<id>/c000000.safetensors   KV positions [0, chunk_tokens)
//!   <base>/<fingerprint>/e<id>/c000001.safetensors   ...
//!
//! Chunk files hold per-layer K/V slices keyed "l{i}.k"/"l{i}.v" (plus
//! ".ks/.kb/.vs/.vb" scale/bias triples in affine mode). The final chunk may
//! be partial; a commit that extends the entry rewrites ONLY that chunk and
//! appends new ones. A chunk file holding MORE positions than meta.json
//! claims (crash between chunk write and meta rename) is sliced down at
//! restore, never trusted.
//!
//! Phase 3 — hybrid SSM archs (GatedDeltaNet):
//! the RAM tier's per-position `SSMCheckpoint`s persist beside the chunks as
//!   <base>/<fingerprint>/e<id>/s0002048.safetensors   SSM state at pos 2048
//! keyed "l{i}.conv"/"l{i}.ssm" (absent key = null state — plain-attention
//! layers in the hybrid have neither), with the per-layer `initialized` flags in the safetensors
//! metadata map ("init"). Checkpoint files are immutable once written (keyed
//! by position); extend commits append only NEW positions, bounded per entry
//! by `SSM_DISK_MAX_PER_ENTRY` (evict-lowest — the newest positions are where
//! multi-turn warm requests match). A hybrid restore rebuilds the KV prefix
//! [0, cp_pos) AND the SSM state at cp_pos (`restoreIntoHybrid`) — mirroring
//! the RAM tier's rewind-both semantics.
//!
//! Ringed sliding layers hold a window, not a prefix, so the chunks carry only the other
//! layers; each ring restore point persists as
//!   <base>/<fingerprint>/e<id>/r0000700.safetensors   ringed layers' rows below pos 700
//! and a ringed entry restores only at one of them (`restoreIntoRinged`).
//!
//! Scope: B==1 slot caches. All array work runs on the inference thread;
//! native Zig safetensors reads land directly into Cooler Metal buffers or MLX arrays.

const std = @import("std");
const shared_cell = @import("shared_cell.zig");
const mlx = @import("tensor.zig");
const trunk = @import("trunk.zig");
const prefix_arch = @import("arch/prefix_aux.zig");
const io_util = @import("io_util.zig");
const disk_writer = @import("kv_disk_writer.zig");
const write_stats = @import("disk_write_stats.zig");
const log = @import("log.zig");
const disk_placement = @import("disk_placement.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const kv_disk_types = @import("kv_disk_types.zig");
const kv_disk_restore = @import("kv_disk_restore.zig");
const kv_disk_persist = @import("kv_disk_persist.zig");
const kv_disk_index = @import("kv_disk_index.zig");
const kv_disk_helpers_test = @import("kv_disk_cache_fixtures_test.zig");

pub const MIN_DISK_ADVANTAGE_TOKENS = kv_disk_types.MIN_DISK_ADVANTAGE_TOKENS;
pub const MIN_PERSIST_TOKENS = kv_disk_types.MIN_PERSIST_TOKENS;
pub const DEFAULT_CHUNK_TOKENS = kv_disk_types.DEFAULT_CHUNK_TOKENS;
pub const DECLINE_SPILL_FLUSH_FLOOR = kv_disk_types.DECLINE_SPILL_FLUSH_FLOOR;
pub const POINT_GRID = kv_disk_types.POINT_GRID;
pub const SSM_DISK_MAX_PER_ENTRY = kv_disk_types.SSM_DISK_MAX_PER_ENTRY;
pub const SIDE_SEG_SPAN = kv_disk_types.SIDE_SEG_SPAN;
pub const SideSeg = kv_disk_types.SideSeg;
pub const SSM_DISK_MAX_PER_ENTRY_LEGACY = kv_disk_types.SSM_DISK_MAX_PER_ENTRY_LEGACY;
pub const RING_DISK_MAX_PER_ENTRY = kv_disk_types.RING_DISK_MAX_PER_ENTRY;
pub const GrownSpec = kv_disk_types.GrownSpec;
pub const IndexEntry = kv_disk_types.IndexEntry;
pub const HELD_POINTS_PER_REQUEST = kv_disk_types.HELD_POINTS_PER_REQUEST;
pub const HeldPoint = kv_disk_types.HeldPoint;
pub const PointKey = kv_disk_types.PointKey;
pub const RingFile = kv_disk_types.RingFile;
pub const RingCommit = kv_disk_persist.RingCommit;
pub const RingMatch = kv_disk_types.RingMatch;
pub const SpecMeta = kv_disk_types.SpecMeta;
pub const SpecHeadMeta = kv_disk_types.SpecHeadMeta;
pub const SpecCommit = kv_disk_persist.SpecCommit;
pub const PersistOutcome = kv_disk_types.PersistOutcome;
pub const anyInitialized = kv_disk_persist.anyInitialized;
pub const persistTargetLen = kv_disk_persist.persistTargetLen;
pub const MediaLimits = kv_disk_types.MediaLimits;
pub const RestoredRows = kv_disk_types.RestoredRows;
pub const Match = kv_disk_types.Match;
pub const HybridMatch = kv_disk_types.HybridMatch;
pub const nbytesOf = kv_disk_persist.nbytesOf;
pub const FILE_OVERHEAD_BYTES = kv_disk_types.FILE_OVERHEAD_BYTES;
pub const TENSOR_OVERHEAD_BYTES = kv_disk_types.TENSOR_OVERHEAD_BYTES;
pub const mib = kv_disk_types.mib;
pub const layerArrays = kv_disk_persist.layerArrays;
pub const rowBytes = kv_disk_persist.rowBytes;
pub const checkpointFileBytes = kv_disk_persist.checkpointFileBytes;
pub const specFileBytes = kv_disk_persist.specFileBytes;
pub const sliceAxis = kv_disk_persist.sliceAxis;

pub const DiskTier = struct {
    pub inline fn toOpaque(self: *DiskTier) *kv_disk_types.DiskTierOpaque {
        return @ptrCast(self);
    }
    pub inline fn fromOpaque(p: *kv_disk_types.DiskTierOpaque) *DiskTier {
        return @ptrCast(@alignCast(p));
    }

    allocator: std.mem.Allocator,
    io: std.Io,
    /// Where a read makes and joins its arrays when the model's state is not MLX's: the stream the model's arch names
    /// as the tier is armed. Null is MLX's CPU stream.
    arrays_on: ?mlx.mlx_stream = null,
    /// True when the loaded model requires a pooled QSA indexer bank on `qsa.safetensors`
    /// (`prefix_arch.Traits.qsa_history_required`). Blocks bank-less loop-only `qsa.safetensors` writes.
    qsa_history_required: bool = false,
    /// Absolute root for this model's entries (`<base>/<fingerprint>`). Owned.
    root: []u8,
    /// Byte budget across all entries. 0 = unbounded.
    max_bytes: u64,
    chunk_tokens: u32,
    /// Max bytes one appendCommit piece writes. Without the writer a piece is synchronous on the
    /// inference thread (a 4 GB first commit stalled the next request), so the entry persists one
    /// 512 MB piece per turn; with it, a commit runs `FLUSH_PIECE_BYTES` pieces until it is whole.
    max_flush_bytes: u64 = 512 * 1024 * 1024,
    /// SSD-first mode (mirrored from `HotPrefixCache.ssd_first`): SSM checkpoints ride outside
    /// the per-flush byte budget, beside the chunk that closes their position.
    ssd_first: bool = false,
    /// Checkpoint-retention policy for the persisted position set, mirrored from
    /// `HotPrefixCache.cp_thin`. The default is the previous behaviour (keep the highest N).
    cp_thin: trunk.ThinPolicy = .oldest,
    /// How many checkpoint positions one entry may keep on disk; the default is the previous cap.
    ssm_max_per_entry: usize = SSM_DISK_MAX_PER_ENTRY_LEGACY,
    /// Set by an arch whose restore points carry rows that grow with the prompt; null stores every point whole.
    grown: ?GrownSpec = null,
    /// The loaded arch's restore points hold its whole request state (when the trunk cache holds no rows): a
    /// commit with no KV rows persists its points over its tokens. Elsewhere such a commit persists nothing (GLM's
    /// points hold only its KDA state; its rows persist through its own record).
    points_hold_state: bool = false,
    /// True when the model's offloaded KV lives in per-entry `.kvp` sidecars (`e<id>.kvp` + `.kvi`):
    /// skips RAM-tier KV-less snapshots and requires `e.kvp_bytes > 0` before hybrid restore matches.
    kvp_required: bool = false,
    /// Bytes this commit's checkpoint files may take: nonzero only while one conversation alone outgrows
    /// the tier, when the oldest points go first (`ssmTargetPositions`). Set by each commit.
    ssm_budget: u64 = 0,
    /// Points the last `ssmTargetPositions` dropped for `ssm_budget`.
    ssm_budget_drops: usize = 0,
    /// Bytes of restore-point and row-segment files staged so far, for the write-through log line.
    point_bytes_written: u64 = 0,
    /// The grid the load's prefills checkpoint on (`model_load.ssdHoldStride`): a point off it is a prompt's end or
    /// a reply's. An arch with a budget for them (`held_cap`, Qwen under SSD-first) keeps those in RAM instead of
    /// writing them, until the process's copy is about to go or a newer point extends them. 0: no grid was named.
    hold_stride: u32 = 0,
    /// Whether the last restore point `loadSsmFile` loaded was a held one (RAM), not a file (SSD).
    last_point_held: bool = false,
    /// The entry and restore point a `PointJob` is reading, from its plan to its end: the byte budget does not evict
    /// or cut the entry, and a concurrent commit on it does not thin or prune that point.
    restoring: ?PointKey = null,
    /// `enforceBudget` or `gcToBudget` left the tier over `max_bytes` because `restoring` spared an entry:
    /// `HotPrefixCache.finishRestore` re-applies the cap as soon as the restore ends.
    budget_deferred: bool = false,
    /// The off-grid points held in RAM, oldest first, and their bytes.
    held: std.ArrayList(HeldPoint) = .empty,
    held_bytes: u64 = 0,
    /// What the held points may take, fixed at load and on the ledger's host line (`bills.heldPointsBudget`); 0
    /// writes every point through.
    held_cap: u64 = 0,
    /// What a commit may hold past `held_cap` until `settleHeld` fits it: one point (`bills.heldPointBytes`).
    held_slack: u64 = 0,
    /// Tests size the cap in points of a fixture (`heldCap`).
    held_cap_for_test: ?u64 = null,
    /// Tests fail every write of a held point (`flushHeldAt`) before it stages.
    fail_held_flush_for_test: bool = false,
    /// Rows per whole segment of a growing sidecar (`SIDE_SEG_SPAN`).
    seg_span: u32 = SIDE_SEG_SPAN,
    /// What the last `persisted` line reports: every file the commit wrote but the manifest and the token record.
    last_persist_bytes: u64 = 0,
    /// Rows below this position are what the committing request took from a stored entry (a restore or a rollback);
    /// the rows past it it computed itself. A row segment is linked from another entry only when its span ends at or
    /// before it, so a restore of the heir is its own state's bytes.
    rows_base: u32 = std.math.maxInt(u32),
    /// Where the request a commit in flight belongs to restored its rows (`appendCommitWith`); 0 for none. Below it
    /// the entry keeps its grid points and one point off the grid (`dropSuperseded`).
    landed: u32 = 0,
    /// Bytes this tier wrote, by kind. Heap-allocated: the background writer holds the pointer.
    stats: *write_stats.Stats,
    /// Background writer (heap-allocated so the mutex survives `init`'s by-value
    /// return). Null = the synchronous path.
    writer: ?*disk_writer.Writer = null,
    /// The permit `enableBackgroundWriter` arms the writer with (the scheduler sets the host's).
    writer_permit_bytes: u64 = disk_writer.DEFAULT_PERMIT_BYTES,
    /// The ceiling `max_bytes` is re-derived under before every store: the flag, or the formula / 20 GB cap;
    /// never a free-space number (`init` seeds it with `max_bytes`; the loader sets the real one).
    operator_cap: u64 = 0,
    /// The free-space probe; tests arm a fixed answer with `armTestSpace`.
    space_probe: disk_placement.SpaceProbeFn = disk_placement.volumeSpace,
    /// Monotonic timestamp (ms) of the last `space_probe` call (null = never probed).
    budget_probe_ms: ?i64 = null,
    /// `operator_cap` at the last `space_probe` call, so a cap change bypasses the TTL cache.
    budget_probe_cap: u64 = 0,
    /// `space_probe` pointer at the last probe, so swapping probes bypasses the TTL cache.
    budget_probe_fn: ?disk_placement.SpaceProbeFn = null,
    /// The volume has nothing left after `DISK_FREE_RESERVE`: no new entry persists, existing ones stay restorable.
    store_declined: bool = false,
    /// `<base>` (the parent of `root`), for the root-wide sweep. Null when the dupe failed.
    base_dir: ?[]u8 = null,
    /// Optional background startup sibling-sweep thread (`startBackgroundSiblingSweep`), joined in `deinit`.
    sibling_sweep_thread: ?std.Thread = null,
    entries: std.ArrayList(IndexEntry),
    next_id: u64,
    total_bytes: u64,
    /// Bytes of the page-offload sidecars (`<root>/kvp/e<id>.kvp` + `.kvi`) the index owns: billed beside, not in,
    /// `total_bytes`, and counted by `budgetBytes` / `diskBytes` so the byte cap evicts for them too.
    kvp_live_bytes: u64 = 0,
    /// Restores reading a sidecar in place (`pinKvpEntry`): such an entry is spared by the byte budget and a clear.
    kvp_pins: kv_disk_index.KvpPins = .{},
    counter: u64,
    /// Chunk count read by the most recent restore. Diagnostics + a
    /// red-on-revert guard that a short-prefix restore reads only the chunks
    /// covering the usable prefix, not the whole stored entry. Not persisted.
    chunks_loaded_last: u32 = 0,
    /// The entry the most recent append committed; null when it committed none.
    last_store_id: ?u64 = null,
    /// `<root>/.lock`, flocked for the tier's lifetime: one live tier owns a root.
    root_lock: ?std.Io.File = null,
    /// `root` is a private root under the shared one, which another live tier owns; removed at deinit.
    private_root: bool = false,
    /// Every file operation under `root`: the plain files or the content-addressed layer.
    fs: kv_disk_fs.Fs,

    pub const InitOptions = kv_disk_types.InitOptions;

    /// Create the tier rooted at `<base>/<fingerprint>` and scan whatever
    /// already exists there. Crash leftovers (no meta.json) are deleted. When another live tier
    /// (another process on the same pack) owns that root, this one keeps a private root under it.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        base_dir: []const u8,
        fingerprint: []const u8,
        max_bytes: u64,
        chunk_tokens: u32,
    ) !DiskTier {
        return initWith(allocator, io, base_dir, fingerprint, max_bytes, chunk_tokens, .{});
    }

    pub fn initWith(
        allocator: std.mem.Allocator,
        io: std.Io,
        base_dir: []const u8,
        fingerprint: []const u8,
        max_bytes: u64,
        chunk_tokens: u32,
        opts: InitOptions,
    ) !DiskTier {
        if (base_dir.len == 0 or !std.fs.path.isAbsolute(base_dir)) return error.BadDiskCacheDir;
        const shared_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ base_dir, fingerprint });
        var root = shared_dir;
        defer if (root.ptr != shared_dir.ptr) allocator.free(shared_dir);
        errdefer allocator.free(root);
        try io_util.makeDirPath(io, base_dir);
        _ = disk_placement.ensureCacheRootSentinel(io, base_dir);
        // The gate keeps a stale clear from deleting the namespace between this tier's mkdir and its lock.
        const gate = try disk_placement.lockNamespaceGate(io, base_dir, fingerprint);
        var lock: ?std.Io.File = null;
        errdefer if (lock) |f| f.close(io);
        errdefer if (root.ptr != shared_dir.ptr) disk_placement.deleteTreeAbsolute(io, root);
        {
            defer gate.close(io);
            try io_util.makeDirPath(io, root);
            lock = try disk_placement.lockRoot(io, shared_dir);
            if (lock == null) {
                const own = try disk_placement.ownPrivateRoot(allocator, io, shared_dir);
                root = own.root;
                lock = own.lock;
            }
        }
        if (root.ptr != shared_dir.ptr) {
            log.info("[disk-cache] {s} is in use by another sushi process: this one keeps a private SSD tier at {s}, removed at exit\n", .{ shared_dir, root });
        }
        disk_placement.reapPrivateRoots(allocator, io, shared_dir);
        var fs = try kv_disk_fs.Fs.open(allocator, io, root);
        errdefer fs.close();
        const stats = try allocator.create(write_stats.Stats);
        errdefer allocator.destroy(stats);
        stats.* = .{ .parent = &write_stats.shared().process };
        var self: DiskTier = .{
            .allocator = allocator,
            .io = io,
            .root = root,
            .stats = stats,
            .max_bytes = max_bytes,
            .operator_cap = max_bytes,
            .hold_stride = opts.hold_stride,
            .chunk_tokens = if (chunk_tokens == 0) DEFAULT_CHUNK_TOKENS else chunk_tokens,
            .entries = std.ArrayList(IndexEntry).empty,
            .next_id = 1,
            .total_bytes = 0,
            .counter = 0,
            .root_lock = lock,
            .private_root = root.ptr != shared_dir.ptr,
            .fs = fs,
        };
        self.fs.stats = stats;
        self.dropPlainRecords();
        self.scan() catch |err| {
            log.warn("[disk-cache] scan failed: {s} — starting empty\n", .{@errorName(err)});
        };
        if (!opts.defer_budget) self.enforceBudget();
        self.base_dir = allocator.dupe(u8, base_dir) catch null;
        return self;
    }

    /// Test hook: answer every free-space probe with these numbers. Every SSD-first test must call this.
    pub fn armTestSpace(self: *DiskTier, free: u64, total: u64) void {
        disk_placement.test_space = .{ .free = free, .total = total };
        self.space_probe = disk_placement.testSpaceProbe;
        self.budget_probe_ms = null;
    }


    /// Arm the background writer. A spawn failure keeps the synchronous path.
    pub fn enableBackgroundWriter(self: *DiskTier) void {
        if (self.writer != null) return;
        const w = self.allocator.create(disk_writer.Writer) catch return;
        w.* = disk_writer.Writer.init(self.allocator, io_util.local(self.io));
        w.permit_bytes = self.writer_permit_bytes;
        w.stats = self.stats;
        w.start() catch {
            self.allocator.destroy(w);
            log.warn("[disk-cache] background writer unavailable — writing synchronously\n", .{});
            return;
        };
        self.writer = w;
        self.fs.land = &w.land_mutex;
        self.max_flush_bytes = disk_placement.FLUSH_PIECE_BYTES;
        log.info("[disk-cache] background writer armed (permit {d} MB, {d} MB pieces, whole entries per commit)\n", .{
            w.permit_bytes / (1024 * 1024),
            self.max_flush_bytes / (1024 * 1024),
        });
    }

    /// Wait for every staged file to land.
    pub fn drainWriter(self: *DiskTier) void {
        if (self.writer) |w| w.drain();
    }

    /// Host bytes staged for the writer and not yet written. Zero when the writer is not armed.
    pub fn stagedHostBytes(self: *DiskTier) u64 {
        const w = self.writer orelse return 0;
        return w.pendingBytes();
    }

    /// Background write failures so far.
    pub fn writeErrors(self: *DiskTier) u64 {
        const w = self.writer orelse return 0;
        return w.writeErrorCount();
    }

    /// Frees the RAM state of every checkpoint in `cps` (ascending by position) but the newest one still
    /// held, after waiting for its file to leave the writer: staged for entry `id`, the file is the
    /// restore point from then on. A checkpoint the tier did not take, or whose write failed, is not
    /// a restore point (the failure poisons the entry on the next commit) and its state is not kept.
    pub fn settleCheckpoints(self: *DiskTier, id: ?u64, cps: []trunk.SSMCheckpoint) void {
        var newest: ?usize = null;
        for (cps, 0..) |*cp, i| {
            if (!cp.isReleased()) newest = i;
        }
        for (cps, 0..) |*cp, i| {
            if (cp.isReleased() or i == newest) continue;
            if (self.writer) |w| if (id) |entry| {
                if (std.fmt.allocPrint(self.allocator, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, entry, cp.pos })) |path| {
                    defer self.allocator.free(path);
                    w.drainPrefix(path);
                } else |_| {}
            };
            cp.release();
        }
    }


    /// Joins any background sibling-directory sweep started at attach time. Safe to call repeatedly.
    pub fn joinSiblingSweep(self: *DiskTier) void {
        if (self.sibling_sweep_thread) |t| {
            t.join();
            self.sibling_sweep_thread = null;
        }
    }

    const SiblingSweepJob = struct {
        io: std.Io,
        base: []u8,
        root: []u8,
        max_bytes: u64,

        fn run(job: *SiblingSweepJob) void {
            defer {
                std.heap.c_allocator.free(job.base);
                std.heap.c_allocator.free(job.root);
                std.heap.c_allocator.destroy(job);
            }
            disk_placement.sweepBase(std.heap.c_allocator, io_util.local(job.io), job.base, job.root, job.max_bytes);
        }
    };

    /// Runs sibling-fingerprint stray/LRU cleanup off the boot-to-ready critical path without touching
    /// `self.entries` or `self.fs`. Joined cleanly before `sweepSiblings()` or `deinit()`.
    pub fn startBackgroundSiblingSweep(self: *DiskTier) void {
        if (!self.ssd_first) return;
        const base = self.base_dir orelse return;
        self.joinSiblingSweep();
        const job = std.heap.c_allocator.create(SiblingSweepJob) catch {
            self.sweepSiblings();
            return;
        };
        const base_copy = std.heap.c_allocator.dupe(u8, base) catch {
            std.heap.c_allocator.destroy(job);
            self.sweepSiblings();
            return;
        };
        const root_copy = std.heap.c_allocator.dupe(u8, self.root) catch {
            std.heap.c_allocator.free(base_copy);
            std.heap.c_allocator.destroy(job);
            self.sweepSiblings();
            return;
        };
        job.* = .{ .io = io_util.local(self.io), .base = base_copy, .root = root_copy, .max_bytes = self.max_bytes };
        self.sibling_sweep_thread = std.Thread.spawn(.{ .stack_size = 512 * 1024 }, SiblingSweepJob.run, .{job}) catch {
            std.heap.c_allocator.free(base_copy);
            std.heap.c_allocator.free(root_copy);
            std.heap.c_allocator.destroy(job);
            self.sweepSiblings();
            return;
        };
    }

    pub fn deinit(self: *DiskTier) void {
        self.joinSiblingSweep();
        for (self.held.items) |h| self.allocator.free(h.bytes);
        self.held.deinit(self.allocator);
        if (self.grown) |g| self.allocator.free(g.divs);
        if (self.base_dir) |b| self.allocator.free(b);
        self.base_dir = null;
        if (self.writer) |w| {
            // Teardown must never block on a paused writer: lift the pause so the queue drains for real.
            w.setPaused(false);
            w.drain();
            w.deinit();
            self.fs.land = null;
            self.allocator.destroy(w);
            self.writer = null;
        }
        // Flush deferred read-only LRU hits as tiny VFS `.touch` records in ascending `last_used` order
        // so cross-restart LRU stays accurate without rewriting `meta.json` on every restore hit.
        if (!self.private_root) self.flushDirtyMetaTouches();
        for (self.entries.items) |*e| {
            self.freeIndexEntryOwned(e);
        }
        self.entries.deinit(self.allocator);
        self.fs.close();
        // Removed under its lock, so no other tier reaps it mid-delete.
        const local_io = io_util.local(self.io);
        if (self.private_root) disk_placement.deleteTreeAbsolute(local_io, self.root);
        if (self.root_lock) |f| f.close(local_io);
        self.root_lock = null;
        self.allocator.destroy(self.stats);
        self.allocator.free(self.root);
    }

    fn flushDirtyMetaTouches(self: *DiskTier) void {
        var min_dirty_used: ?u64 = null;
        for (self.entries.items) |*e| {
            if (!e.meta_dirty or e.poisoned) continue;
            min_dirty_used = if (min_dirty_used) |m| @min(m, e.last_used) else e.last_used;
        }
        const floor = min_dirty_used orelse return;
        const Item = struct { id: u64, last_used: u64 };
        var to_touch = std.ArrayList(Item).empty;
        defer to_touch.deinit(self.allocator);
        // Touch every non-poisoned entry at or above the oldest dirty entry's `last_used` in strictly
        // increasing timestamp order so a deferred touch of an earlier hit can never outrank a newer store.
        for (self.entries.items) |*e| {
            if (e.poisoned or e.last_used < floor) continue;
            to_touch.append(self.allocator, .{ .id = e.id, .last_used = e.last_used }) catch break;
            e.meta_dirty = false;
        }
        if (to_touch.items.len == 0) return;
        std.mem.sortUnstable(Item, to_touch.items, {}, struct {
            fn lt(_: void, a: Item, b: Item) bool {
                return if (a.last_used != b.last_used) a.last_used < b.last_used else a.id < b.id;
            }
        }.lt);
        const base_ns: i128 = self.fs.vfs.nowNs();
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        for (to_touch.items, 0..) |item, rank| {
            const p = std.fmt.bufPrint(&path_buf, "{s}/e{d}/meta.json", .{ self.root, item.id }) catch continue;
            self.fs.touchAt(p, base_ns + @as(i128, @intCast(rank)));
        }
    }


    /// Splits the restore points this tier writes from now on (`GrownSpec`); `divs` is copied.
    pub fn setGrownSpec(self: *DiskTier, span: u32, divs: []const u32, row_bytes: u64) !void {
        const own = try self.allocator.dupe(u32, divs);
        if (self.grown) |g| self.allocator.free(g.divs);
        self.grown = .{ .span = span, .divs = own, .row_bytes = row_bytes };
    }


    pub fn entryCount(self: *const DiskTier) usize {
        return self.entries.items.len;
    }

    const index_ops = kv_disk_index.Ops(DiskTier);
    const restore_ops = kv_disk_restore.Ops(DiskTier, prefix_arch);
    const persist_ops = kv_disk_persist.Ops(DiskTier, prefix_arch, chunkShareEnabled);

    // ── Lookup & Restore (kv_disk_restore.zig) ──
    pub const bestMatch = restore_ops.bestMatch;
    pub const bestHybridMatch = restore_ops.bestHybridMatch;
    pub const bestRingMatch = restore_ops.bestRingMatch;
    pub const ringPointsHeld = restore_ops.ringPointsHeld;
    pub const restoreIntoRinged = restore_ops.restoreIntoRinged;
    pub const loadRingFile = restore_ops.loadRingFile;
    pub const restoreInto = restore_ops.restoreInto;
    pub const restorePrefixInto = restore_ops.restorePrefixInto;
    pub const restoreIntoHybrid = restore_ops.restoreIntoHybrid;
    pub const restoreIntoKda = restore_ops.restoreIntoKda;
    pub const restoreCheckpointInto = restore_ops.restoreCheckpointInto;
    pub const restoreCheckpointIntoWithAlt = restore_ops.restoreCheckpointIntoWithAlt;
    pub const PointSink = kv_disk_restore.PointSink;
    pub const PointJob = restore_ops.PointJob;
    pub const beginPoint = restore_ops.beginPoint;
    pub const endPoint = restore_ops.endPoint;
    pub const planPoint = restore_ops.planPoint;
    pub const PointRead = restore_ops.PointRead;
    pub const metaValue = restore_ops.metaValue;
    pub const highestSsmPosAtOrBelow = index_ops.highestSsmPosAtOrBelow;
    pub const tokenRecordMatches = restore_ops.tokenRecordMatches;
    pub const restoreKvInto = restore_ops.restoreKvInto;
    pub const restoredRows = restore_ops.restoredRows;
    pub const joinGrownSegments = restore_ops.joinGrownSegments;
    pub const Reading = restore_ops.Reading;
    pub const reading = restore_ops.reading;
    pub const loadSsmFile = restore_ops.loadSsmFile;
    pub const loadSsmFileWithAlt = restore_ops.loadSsmFileWithAlt;
    pub const specStampMatches = restore_ops.specStampMatches;
    pub const loadSpecSnap = restore_ops.loadSpecSnap;
    pub const joinSegments = restore_ops.joinSegments;
    pub const getSpecArray = restore_ops.getSpecArray;

    // ── Commit & Persistence (kv_disk_persist.zig) ──
    pub const appendCommit = persist_ops.appendCommit;
    pub const CommitParams = persist_ops.CommitParams;
    pub const CommitOpts = persist_ops.CommitOpts;
    pub const appendCommitWith = persist_ops.appendCommitWith;
    pub const appendCommitBounded = persist_ops.appendCommitBounded;
    pub const appendCommitWithSpec = persist_ops.appendCommitWithSpec;
    pub const appendCommitWithRing = persist_ops.appendCommitWithRing;
    pub const appendCommitWhole = persist_ops.appendCommitWhole;
    pub const appendCommitPieces = persist_ops.appendCommitPieces;
    pub const storeProgress = persist_ops.storeProgress;
    pub const PointStorage = persist_ops.PointStorage;
    pub const pointStorage = persist_ops.pointStorage;
    pub const pointVolumeBytes = persist_ops.pointVolumeBytes;
    pub const budgetTarget = persist_ops.budgetTarget;
    pub const pointBudget = persist_ops.pointBudget;
    pub const pointFileBytes = persist_ops.pointFileBytes;
    pub const entryBytesAt = persist_ops.entryBytesAt;
    pub const appendCommitWithSpecBounded = persist_ops.appendCommitWithSpecBounded;
    pub const holdsFullPrefix = persist_ops.holdsFullPrefix;
    pub const holdsFullPrefixMedia = persist_ops.holdsFullPrefixMedia;
    pub const fullPrefixEntryId = persist_ops.fullPrefixEntryId;
    pub const fullPrefixEntryIdMedia = persist_ops.fullPrefixEntryIdMedia;
    pub const appendSsmOnly = persist_ops.appendSsmOnly;
    pub const SpecSidecarResult = persist_ops.SpecSidecarResult;
    pub const specWorkPending = persist_ops.specWorkPending;
    pub const writeSpecSidecar = persist_ops.writeSpecSidecar;
    pub const SegPrev = persist_ops.SegPrev;
    pub const SegResult = persist_ops.SegResult;
    pub const Growth = kv_disk_types.Growth;
    pub const specGrowth = kv_disk_types.specGrowth;
    pub const writeSegments = persist_ops.writeSegments;
    pub const rowsFrom = persist_ops.rowsFrom;
    pub const imageHash = persist_ops.imageHash;
    pub const linkSeg = persist_ops.linkSeg;
    pub const linkSegFile = persist_ops.linkSegFile;
    pub const deleteSegFiles = persist_ops.deleteSegFiles;
    pub const appendSpecTensors = persist_ops.appendSpecTensors;
    pub const appendSpecArray = persist_ops.appendSpecArray;
    pub const appendSpecSlice = persist_ops.appendSpecSlice;
    pub const NamedTensor = persist_ops.NamedTensor;
    pub const freeNamed = persist_ops.freeNamed;
    pub const writeChunkFile = persist_ops.writeChunkFile;
    pub const appendLayerSlices = persist_ops.appendLayerSlices;
    pub const saveNamed = persist_ops.saveNamed;
    pub const TensorViews = persist_ops.TensorViews;
    pub const tensorViews = persist_ops.tensorViews;
    pub const saveSync = persist_ops.saveSync;
    pub const appendSlice = persist_ops.appendSlice;
    pub const MetaPair = persist_ops.MetaPair;
    pub const no_meta = persist_ops.no_meta;
    pub const serializeNamed = persist_ops.serializeNamed;
    pub const encodeNamed = persist_ops.encodeNamed;
    pub const dataLen = persist_ops.dataLen;
    pub const SsmPersistResult = persist_ops.SsmPersistResult;
    pub const growable = persist_ops.growable;
    pub const pointSegments = persist_ops.pointSegments;
    pub const grownRows = persist_ops.grownRows;
    pub const sliceRows = persist_ops.sliceRows;
    pub const writeGrownSegment = persist_ops.writeGrownSegment;
    pub const growSegments = persist_ops.growSegments;
    pub const findCp = persist_ops.findCp;
    pub const ssmTargetPositions = persist_ops.ssmTargetPositions;
    pub const StoreTarget = kv_disk_types.StoreTarget;
    pub const CommitMedia = kv_disk_types.CommitMedia;
    pub const commitShares = kv_disk_types.commitShares;
    pub const commitSharesWithChain = kv_disk_types.commitSharesWithChain;
    pub const selectStoreTarget = persist_ops.selectStoreTarget;
    pub const ssmWorkPending = persist_ops.ssmWorkPending;
    pub const persistSsmCheckpoints = persist_ops.persistSsmCheckpoints;
    pub const writeSsmFile = persist_ops.writeSsmFile;
    pub const writePoint = persist_ops.writePoint;
    pub const encodePoint = persist_ops.encodePoint;
    pub const QsaHistoryResult = kv_disk_types.QsaHistoryResult;
    pub const deleteSsmFile = index_ops.deleteSsmFile;
    pub const RingSource = persist_ops.RingSource;
    pub const ringFileBytes = persist_ops.ringFileBytes;
    pub const ringRowsAt = persist_ops.ringRowsAt;
    pub const ringSources = persist_ops.ringSources;
    pub const ringSourceAt = persist_ops.ringSourceAt;
    pub const ringTargetPositions = persist_ops.ringTargetPositions;
    pub const thinRingPositions = persist_ops.thinRingPositions;
    pub const ringWorkPending = persist_ops.ringWorkPending;
    pub const ringsEqual = persist_ops.ringsEqual;
    pub const persistRings = persist_ops.persistRings;
    pub const writeRingFile = persist_ops.writeRingFile;
    pub const deleteRingFile = persist_ops.deleteRingFile;
    pub const heldCap = persist_ops.heldCap;
    pub const holdsPosition = persist_ops.holdsPosition;
    pub const heldIndex = index_ops.heldIndex;
    pub const holdPoint = persist_ops.holdPoint;
    pub const heldMatchFor = persist_ops.heldMatchFor;
    pub const heldExtendedBy = persist_ops.heldExtendedBy;
    pub const dropHeldAt = index_ops.dropHeldAt;
    pub const dropHeldOf = index_ops.dropHeldOf;
    pub const unlistPoint = index_ops.unlistPoint;
    pub const flushHeldAt = persist_ops.flushHeldAt;
    pub const settleHeld = persist_ops.settleHeld;
    pub const fitHeld = persist_ops.fitHeld;
    pub const flushHeld = persist_ops.flushHeld;
    pub const chunkShareDonor = persist_ops.chunkShareDonor;
    pub const segmentDonor = persist_ops.segmentDonor;
    pub const restoredSegmentSource = persist_ops.restoredSegmentSource;
    pub const ChunkDonor = kv_disk_types.ChunkDonor;
    pub const restoredSource = persist_ops.restoredSource;
    pub const linkInheritedChunks = persist_ops.linkInheritedChunks;
    pub const linkInheritedSegments = persist_ops.linkInheritedSegments;
    pub const unlinkSegment = persist_ops.unlinkSegment;
    pub const chunkLanded = persist_ops.chunkLanded;
    pub const unlinkChunkRange = persist_ops.unlinkChunkRange;
    pub const bequeathPoint = index_ops.bequeathPoint;
    pub const sameRowsBelow = index_ops.sameRowsBelow;
    pub const linkPointInto = index_ops.linkPointInto;

    // ── Index, Budget, GC & Scan (kv_disk_index.zig) ──
    pub const entryWritesPending = index_ops.entryWritesPending;
    pub const isRestoringEntry = index_ops.isRestoringEntry;
    pub const restoringPos = index_ops.restoringPos;
    pub const dropPlainRecords = index_ops.dropPlainRecords;
    pub const harvestWriteFailures = index_ops.harvestWriteFailures;
    pub const entryIdFromPath = index_ops.entryIdFromPath;
    pub const holdsPoint = index_ops.holdsPoint;
    pub const poisonId = index_ops.poisonId;
    pub const poisonEntry = index_ops.poisonEntry;
    pub const poisonAll = index_ops.poisonAll;
    pub const dropPoisonedEntries = index_ops.dropPoisonedEntries;
    pub const chunkOnDisk = index_ops.chunkOnDisk;
    pub const entryWholeOnDisk = index_ops.entryWholeOnDisk;
    pub const entryPoisoned = index_ops.entryPoisoned;
    pub const drainEntry = index_ops.drainEntry;
    pub const freeIndexEntryOwned = index_ops.freeIndexEntryOwned;
    pub const BUDGET_PROBE_TTL_MS = kv_disk_index.BUDGET_PROBE_TTL_MS;
    pub const BUDGET_PROBE_NEAR_CAP_BYTES = kv_disk_index.BUDGET_PROBE_NEAR_CAP_BYTES;
    pub const refreshDiskBudget = index_ops.refreshDiskBudget;
    pub const refreshDiskBudgetIfDue = index_ops.refreshDiskBudgetIfDue;
    pub const sweepSiblings = index_ops.sweepSiblings;
    pub const claimEntryId = index_ops.claimEntryId;
    pub const scanSegs = index_ops.scanSegs;
    pub const invalidateAll = index_ops.invalidateAll;
    pub const invalidateNewest = index_ops.invalidateNewest;
    pub const bump = index_ops.bump;
    pub const removeAt = index_ops.removeAt;
    pub const bytesFreedByRemoving = index_ops.bytesFreedByRemoving;
    pub const budgetBytes = index_ops.budgetBytes;
    pub const thinOffGridPoints = index_ops.thinOffGridPoints;
    pub const pointGrid = index_ops.pointGrid;
    pub const pointGridFor = index_ops.pointGridFor;
    pub const dropSuperseded = index_ops.dropSuperseded;
    pub const evictionVictim = index_ops.evictionVictim;
    pub const deleteEntryDir = index_ops.deleteEntryDir;
    pub const diskBytes = index_ops.diskBytes;
    pub const enforceBudget = index_ops.enforceBudget;
    pub const entryCutTarget = index_ops.entryCutTarget;
    pub const cutBytes = index_ops.cutBytes;
    pub const cutEntryTo = index_ops.cutEntryTo;
    pub const deleteCountFreed = index_ops.deleteCountFreed;
    pub const gcToBudget = index_ops.gcToBudget;
    pub const writeMeta = index_ops.writeMeta;
    pub const metaVersionFor = kv_disk_index.metaVersionFor;
    pub const renderMeta = index_ops.renderMeta;
    pub const scan = index_ops.scan;
    pub const billChunksOnce = index_ops.billChunksOnce;
    pub const loadEntry = index_ops.loadEntry;

    // ── Page-offload sidecar (`<root>/kvp/`; the engine in `kv_offload/` writes, the tier owns the bill) ──
    pub const kvpDirPath = index_ops.kvpDirPath;
    pub const adoptSealedKvp = index_ops.adoptSealedKvp;
    pub const openKvpBase = index_ops.openKvpBase;
    pub const closeKvpBase = index_ops.closeKvpBase;
    pub const pinKvpEntry = index_ops.pinKvpEntry;
    pub const unpinKvpEntry = index_ops.unpinKvpEntry;
    pub const isKvpPinned = index_ops.isKvpPinned;
    pub const kvpAnyPinned = index_ops.kvpAnyPinned;
    pub const dropKvpSidecar = index_ops.dropKvpSidecar;
    pub const dropUnadoptedKvp = index_ops.dropUnadoptedKvp;
    pub const KvpBase = kv_disk_index.KvpBase;
    pub const KvpPins = kv_disk_index.KvpPins;
    pub const KvpError = kv_disk_index.KvpError;

    pub const linkInheritedQsa = prefix_arch.disk.linkInheritedQsa;
    pub const loadQsaHistoryFile = prefix_arch.disk.loadQsaHistoryFile;
    pub const newestQsaCheckpoint = prefix_arch.disk.newestQsaCheckpoint;
    pub const persistQsaHistory = prefix_arch.disk.persistQsaHistory;
    pub const qsaHistoryRowsOf = prefix_arch.disk.qsaHistoryRowsOf;
    pub const writeQsaHistoryFile = prefix_arch.disk.writeQsaHistoryFile;
};

pub const nonChunkBytes = kv_disk_types.nonChunkBytes;
pub const clampAdd = kv_disk_types.clampAdd;
pub const commonPrefixLen = kv_disk_types.commonPrefixLen;

/// Test seam: false makes every commit write all its chunks instead of hard-linking a donor's.
pub const SharedState = struct {
    chunk_share_override: ?bool = null,
};
pub const state_cell = shared_cell.Shared(SharedState, "kv_disk_cache_state", .{});
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub fn chunkShareEnabled() bool {
    return shared().chunk_share_override orelse true;
}

pub const statFile = kv_disk_fs.statFile;

pub fn fileSize(io: std.Io, abs_path: []const u8) ?u64 {
    const st = statFile(io, abs_path) orelse return null;
    return st.size;
}

pub const readFileAlloc = kv_disk_fs.readFileAlloc;


// ── Shared test helper re-exports (kv_disk_helpers_test.zig) ──
pub const fillCache = kv_disk_helpers_test.fillCache;
pub const cacheValueAt = kv_disk_helpers_test.cacheValueAt;
pub const tmpRoot = kv_disk_helpers_test.tmpRoot;
pub const makeArange = kv_disk_helpers_test.makeArange;
pub const ssmArrVal = kv_disk_helpers_test.ssmArrVal;
pub const buildHybridEntries = kv_disk_helpers_test.buildHybridEntries;
pub const freeHybridEntries = kv_disk_helpers_test.freeHybridEntries;
pub const chunkShareTokens = kv_disk_helpers_test.chunkShareTokens;

pub var test_evict_tier: ?*DiskTier = null;
pub var test_evict_id: ?u64 = null;

pub fn evictingSpaceProbe(path: []const u8) ?disk_placement.VolumeSpace {
    _ = path;
    if (test_evict_tier) |t| {
        if (test_evict_id) |id| {
            test_evict_id = null;
            for (t.entries.items, 0..) |e, i| if (e.id == id) {
                t.removeAt(i);
                break;
            };
        }
    }
    return .{ .free = 1024 * 1024 * 1024 * 1024, .total = 2 * 1024 * 1024 * 1024 * 1024 };
}
