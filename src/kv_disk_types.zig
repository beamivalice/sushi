//! Pure host-tier types, constants, and stateless policy helpers shared across the SSD prefix cache
//! (`kv_disk_index.zig`, `kv_disk_restore.zig`, `kv_disk_persist.zig`, `kv_disk_cache.zig`).
//!
//! Strictly MLX-, trunk-, and arch-free so `kv_disk_index.zig` and `prefix_cache_types.zig` can
//! depend on these types without importing `kv_disk_cache.zig`.
const std = @import("std");
const disk_format = @import("disk_format.zig");
const prefix_policy = @import("prefix_policy.zig");

/// Restoring from disk only happens when it beats the best RAM match by at
/// least this many tokens — a disk read + rebuild is only worth it when it
/// replaces a meaningful amount of prefill.
pub const MIN_DISK_ADVANTAGE_TOKENS: u32 = 256;

/// Entries shorter than this are never persisted (a short prefix re-prefills
/// in well under the restore cost).
pub const MIN_PERSIST_TOKENS: u32 = 512;

pub const DEFAULT_CHUNK_TOKENS: u32 = 1024;

/// Budget floor for a decline-spill's flush: the client is already gone, so
/// the only cost is the synchronous write itself (~2-4 s at SSD speeds); the
/// tier's byte budget and LRU eviction are the real bounds. Sized to bank a
/// 122k-token hybrid candidate's KV in one spill.
pub const DECLINE_SPILL_FLUSH_FLOOR: u64 = 4 * 1024 * 1024 * 1024;

/// Tokens between the restore points every arch keeps on SSD: the absolute multiples, beside each prompt's end.
pub const POINT_GRID: u32 = 8192;

/// Max persisted SSM checkpoint positions per entry: the whole grid to 1M tokens plus the prompt-end points.
/// Thinning past it is span-preserving (`trunk.positionDropIndex`): the lowest and the newest survive.
/// The tier's byte budget, not this count, bounds what a long conversation keeps (`DiskTier.pointBudget`).
pub const SSM_DISK_MAX_PER_ENTRY: usize = 160;

/// Rows per whole segment of a growing sidecar: the MTP history's rows go to `p<j>.safetensors` files of this many,
/// written once and kept while their bytes hold, and the sidecar keeps the rows past the last one.
pub const SIDE_SEG_SPAN: u32 = 8192;
pub const SideSeg = disk_format.SideSeg;

/// Type-erased handle to `kv_disk_cache.DiskTier` across vtable and unit boundaries
/// (keeps `kv_disk_types.zig` 100% MLX/Tensor-free at Rank 2).
pub const DiskTierOpaque = opaque {};

/// The segments a commit may keep or link instead of writing: the entry's own and a donor's.
pub const SegPrev = struct {
    id: u64 = 0,
    own: []const SideSeg = &.{},
    own_inherited: u32 = 0,
    donor_id: ?u64 = null,
    donor: []const SideSeg = &.{},
};

/// The cap every arch outside the long-context gate keeps.
pub const SSM_DISK_MAX_PER_ENTRY_LEGACY: usize = 8;

/// Ring restore points one entry keeps on disk (~16 MiB each at kv8), thinned (`thinRingPositions`).
pub const RING_DISK_MAX_PER_ENTRY: usize = 8;

/// How a tier stores a restore point whose arrays grow with the prompt (compressed rows). Every `span`
/// tokens of rows go once per entry into `g<n>.safetensors`; a point's own file keeps its fixed arrays and the rows
/// past its last whole span, so a restore reads the point and the first `pos / span` segments.
pub const GrownSpec = struct {
    span: u32,
    /// Tokens per row of each snapshot layer's arrays; 0 marks a fixed layer.
    divs: []const u32,
    /// Row bytes one token adds across the growing layers.
    row_bytes: u64,
};

pub const IndexEntry = disk_format.IndexEntry;

/// The restore points off its grid a tier keeps in RAM for each conversation it serves at once, as their files'
/// bytes, instead of writing them: a prompt's end and the newer point over it
/// (`DiskTier.held_cap`; docs/engine-prefix-cache.md#held-points).
pub const HELD_POINTS_PER_REQUEST: u64 = 2;

/// One restore point kept in RAM as its file's bytes (`serializeSafetensors`), listed in entry `id`'s positions.
/// `spare`: a point a newer one of its conversation extends, kept so a regenerate of its turn, or a prompt that
/// re-renders the reply after it, restores from it; the first written when the held points pass the cap.
pub const HeldPoint = struct { id: u64, pos: u32, bytes: []u8, spare: bool = false };
pub const PointKey = struct { id: u64, pos: u32 };
pub const RingFile = disk_format.RingFile;

/// `bestRingMatch`'s result: the entry, the ring file, and the length it restores to.
pub const RingMatch = struct { idx: usize, pos: u32, at: u32 };

pub const SpecMeta = disk_format.SpecMeta;
pub const SpecHeadMeta = disk_format.SpecHeadMeta;

/// What a commit actually achieved on disk. The old bool meant "nothing more to write", and
/// every silent skip returned it too, so `spillIdleEntries` dropped RAM copies that had no
/// disk copy at all. Only one of the three outcomes is a promise.
pub const PersistOutcome = enum {
    /// The tier holds the full prefix. The only value that may license discarding the RAM copy.
    persisted,
    /// Real bytes landed but the entry is not whole yet; the next commit resumes.
    partial,
    /// Nothing was written and nothing is promised.
    skipped,

    /// "Nothing more for the caller to write", the old bool's meaning.
    pub fn nothingPending(self: PersistOutcome) bool {
        return self != .partial;
    }
};

/// What a lookup may share from each persisted entry, parallel to `DiskTier.entries`. The media
/// rule has ONE owner, `prefix_cache.crossKeyBoundary`; the tier stores the identity (v10) and
/// applies the ceilings that rule produces, so it never learns what a pixel is. An empty slice
/// leaves every entry unconstrained, which is what a text-only request wants.
pub const MediaLimits = struct {
    /// Null leaves every entry unconstrained, which is what a text-only request wants.
    rule: ?Rule = null,

    pub const UNBOUNDED: u32 = std.math.maxInt(u32);

    /// The caller's rule, closed over the request's own media chain.
    pub const Rule = struct {
        ctx: *const anyopaque,
        /// What a record holding media `(vision_key, media_start)` may share; false = nothing.
        limitFor: *const fn (ctx: *const anyopaque, vision_key: u64, has_media_start: bool, media_start: u32, out: *u32) callconv(.c) bool,
    };

    /// The tokens a record holding media `(vision_key, media_start)` may share with the request: 0 when none.
    pub fn ceilingFor(self: MediaLimits, vision_key: u64, media_start: ?u32) usize {
        const r = self.rule orelse return UNBOUNDED;
        var out: u32 = 0;
        if (!r.limitFor(r.ctx, vision_key, media_start != null, media_start orelse 0, &out)) return 0;
        return out;
    }

    /// `e`'s ceiling, or null when it may share nothing at all.
    pub fn at(self: MediaLimits, e: *const IndexEntry) ?u32 {
        const r = self.rule orelse return UNBOUNDED;
        var out: u32 = 0;
        if (!r.limitFor(r.ctx, e.vision_key, e.media_start != null, e.media_start orelse 0, &out)) return null;
        return out;
    }
};

/// A request's prefix as an SSD restore left it: rows `[0, rows)` read from entry `id`'s chunk files.
pub const RestoredRows = struct { id: u64, rows: u32 };

pub const Match = struct {
    idx: usize,
    /// Shared-prefix length clamped to kv_len — the positions a restore can
    /// actually rebuild.
    usable: u32,
};

/// `bestHybridMatch`'s result: the winning entry, its usable prefix, and the
/// restorable checkpoint position (<= usable) that won it the race.
pub const HybridMatch = struct { idx: usize, usable: u32, cp: u32 };

/// Optional startup knobs for `DiskTier.initWith`: `hold_stride` lets startup `enforceBudget()` thin off-grid points on
/// the tier's grid; `defer_budget` skips `enforceBudget()` in `initWith` when the caller configures `grown`/`hold_stride`
/// immediately after and calls `enforceBudget()` itself.
pub const InitOptions = struct {
    hold_stride: u32 = 0,
    defer_budget: bool = false,
};

/// The header allowance per file and per tensor in `DiskTier.entryBytesAt`'s estimate.
pub const FILE_OVERHEAD_BYTES: u64 = 512;
pub const TENSOR_OVERHEAD_BYTES: u64 = 128;

pub fn mib(b: u64) f64 {
    return @as(f64, @floatFromInt(b)) / (1024.0 * 1024.0);
}

/// Bytes of an entry's files that are never shared: tokens.bin, the SSM checkpoints and the spec sidecar.
pub fn nonChunkBytes(e: *const IndexEntry) u64 {
    var n: u64 = @as(u64, e.tokens.len) * 4 + e.spec_bytes;
    for (e.spec_segs[@min(e.spec_segs_inherited, e.spec_segs.len)..]) |sg| n += sg.bytes;
    for (e.qsa_segs[@min(e.qsa_segs_inherited, e.qsa_segs.len)..]) |sg| n += sg.bytes;
    for (e.ssm_bytes) |b| n += b;
    for (e.grown[@min(e.inherited_grown, e.grown.len)..]) |b| n += b;
    for (e.rings) |r| n += r.bytes;
    if (!e.inherited_qsa) n += e.qsa_history_bytes;
    return n;
}

pub fn clampAdd(base: u64, delta: i64) u64 {
    const v: i128 = @as(i128, base) + @as(i128, delta);
    return if (v < 0) 0 else @intCast(v);
}

/// Length of the longest common prefix of two token slices.
pub fn commonPrefixLen(a: []const u32, b: []const u32) usize {
    return prefix_policy.commonPrefixLen(a, b, @min(a.len, b.len));
}

pub const Growth = extern struct { axis: usize, div: u32 };

/// C-ABI callback signature for `DiskTier.{writeSegments,joinSegments}` crossing `kv_cache_io.o`.
pub const GrowthAbiFn = *const fn (key_ptr: [*]const u8, key_len: usize, ratio: u32, out: *Growth) callconv(.c) bool;

/// Wraps a Zig `fn ([]const u8, u32) ?Growth` function into a `callconv(.c)` `GrowthAbiFn`.
pub fn wrapGrowth(comptime f: fn ([]const u8, u32) ?Growth) GrowthAbiFn {
    return struct {
        fn call(key_ptr: [*]const u8, key_len: usize, ratio: u32, out: *Growth) callconv(.c) bool {
            if (f(key_ptr[0..key_len], ratio)) |g| {
                out.* = g;
                return true;
            }
            return false;
        }
    }.call;
}

pub inline fn callGrowth(f: GrowthAbiFn, key: []const u8, ratio: u32) ?Growth {
    var out: Growth = undefined;
    if (!f(key.ptr, key.len, ratio, &out)) return null;
    return out;
}

/// The MTP history's KV rows and the head's pooled bank grow; the head's ring and leftovers do not.
pub fn specGrowth(key: []const u8, ratio: u32) ?Growth {
    if (std.mem.eql(u8, key, "mh.pooled")) return .{ .axis = 1, .div = ratio };
    if (key.len < 2 or key[0] != 'm' or !std.ascii.isDigit(key[1])) return null;
    const kind = key[(std.mem.lastIndexOfScalar(u8, key, '.') orelse return null) + 1 ..];
    inline for (.{ "k", "v", "ks", "kb", "vs", "vb" }) |k| if (std.mem.eql(u8, kind, k)) return .{ .axis = 2, .div = 1 };
    return null;
}

pub const StoreTarget = struct { superseded: bool = false, extend_idx: ?usize = null, ssm_only_idx: ?usize = null };

/// A commit's media identity, as `CommitParams` carries it.
pub const CommitMedia = struct { key: u64, start: ?u32 };

/// Leading rows of `e` that are also a commit's rows: `prefix_policy.mediaShareLimit` with no
/// chain. An equal key shares everything (when starts do not disagree); any other pair only the
/// text before either side's first media row, since two same-size images render the same placeholder ids.
pub fn commitShares(e: *const IndexEntry, media: CommitMedia) u32 {
    return commitSharesWithChain(e, media, &.{});
}

/// `commitShares` with the committing request's media chain: an entry whose key is the chain's
/// first k blocks shares through block k+1's start, letting chunk and row-segment donors link
/// past earlier images when a follow-up turn appends a new one.
pub fn commitSharesWithChain(e: *const IndexEntry, media: CommitMedia, chain: []const prefix_policy.MediaSpan) u32 {
    const es: ?usize = if (e.media_start) |v| @as(usize, v) else null;
    const ms: ?usize = if (media.start) |v| @as(usize, v) else null;
    const boundary = prefix_policy.mediaShareLimit(e.vision_key, es, media.key, ms, chain) orelse return 0;
    return std.math.cast(u32, boundary) orelse MediaLimits.UNBOUNDED;
}

pub const QsaHistoryResult = struct {
    bytes: u64 = 0,
    rows: u32 = 0,
    inherited: bool = false,
    has_pooled: bool = false,
    written: u64 = 0,
    segs: []SideSeg = &.{},
    segs_inherited: u32 = 0,
};

pub const HeldMatch = enum { none, orphan, extended };

/// `shared`: the leading tokens whose rows the donor and the heir provably agree on.
pub const ChunkDonor = struct { idx: usize, id: u64, chunks: u32, shared: u32 };

pub const SegResult = struct { segs: []SideSeg = &.{}, inherited: u32 = 0, written: u64 = 0 };

/// Which axis of a tensor holds rows, the absolute token position of row 0, and the tokens one row covers.
pub const RowMap = struct { axis: u8, pos0: u64 = 0, per_row: u32 = 1 };

/// Readers of sealed page-offload sidecars, by entry id: a restore pins the entry it reads in place for as long as
/// its request lives, so the byte budget, `/v1/cache/clear` and a cut leave those files alone.
pub const KvpPins = struct {
    pub const capacity = 64;
    mu: std.Io.Mutex = .init,
    owner: std.atomic.Value(std.Thread.Id) = .init(0),
    /// Set atomically when a non-owner worker thread drops the last reader of an entry,
    /// so the owner's next entry retries any deferred budget enforcement (`DiskRestoreLedger.last_owner_retry`).
    worker_unpinned: std.atomic.Value(bool) = .init(false),
    ids: [capacity]u64 = @splat(0),
    counts: [capacity]u32 = @splat(0),
    used: usize = 0,

    fn io() std.Io {
        return std.Io.Threaded.global_single_threaded.io();
    }

    pub fn pin(self: *KvpPins, id: u64) error{TooManyKvpReaders}!void {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        for (self.ids[0..self.used], self.counts[0..self.used]) |slot, *n| {
            if (slot == id) {
                if (n.* == std.math.maxInt(u32)) return error.TooManyKvpReaders;
                n.* += 1;
                return;
            }
        }
        if (self.used == capacity) return error.TooManyKvpReaders;
        self.ids[self.used] = id;
        self.counts[self.used] = 1;
        self.used += 1;
    }

    /// Releases one reader of `id`; true when that was the last.
    pub fn unpin(self: *KvpPins, id: u64) bool {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        for (self.ids[0..self.used], 0..) |slot, i| {
            if (slot != id) continue;
            std.debug.assert(self.counts[i] > 0);
            self.counts[i] -= 1;
            if (self.counts[i] != 0) return false;
            self.used -= 1;
            self.ids[i] = self.ids[self.used];
            self.counts[i] = self.counts[self.used];
            return true;
        }
        return false;
    }

    pub fn count(self: *KvpPins, id: u64) u32 {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        for (self.ids[0..self.used], self.counts[0..self.used]) |slot, n| if (slot == id) return n;
        return 0;
    }

    pub fn any(self: *KvpPins) bool {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        return self.used != 0;
    }

    /// The pinned ids, copied out (the table moves under other threads).
    pub fn snapshot(self: *KvpPins, out: *[capacity]u64) []const u64 {
        self.mu.lockUncancelable(io());
        defer self.mu.unlock(io());
        @memcpy(out[0..self.used], self.ids[0..self.used]);
        return out[0..self.used];
    }
};

/// A restore's read-only hold on an entry's sidecar: the pin plus both files open (`O_NOFOLLOW`, `F_NOCACHE=1`,
/// `F_RDAHEAD=0`). Close it with `closeKvpBase` when the request ends.
pub const KvpBase = struct {
    entry_id: u64,
    kvp_fd: c_int,
    kvi_fd: c_int,
    kvp_bytes: u64,
    kvi_bytes: u64,
    /// The sealed entry these pages chain on (0 = none): its pages are read through it.
    base_entry_id: u64,
    base_pages: u32,
};

/// Stack-buffered path builder for one entry directory (`<root>/e<id>/...`).
pub const EntryPath = struct {
    buf: [std.fs.max_path_bytes]u8 = undefined,
    prefix_len: usize,

    pub fn init(root: []const u8, id: u64) error{NameTooLong}!EntryPath {
        var self: EntryPath = .{ .prefix_len = 0 };
        const pre = std.fmt.bufPrint(&self.buf, "{s}/e{d}/", .{ root, id }) catch return error.NameTooLong;
        self.prefix_len = pre.len;
        return self;
    }

    pub fn dirSlash(self: *const EntryPath) []const u8 {
        return self.buf[0..self.prefix_len];
    }

    pub fn dir(self: *const EntryPath) []const u8 {
        return self.buf[0 .. self.prefix_len - 1];
    }

    pub fn format(self: *EntryPath, comptime fmt: []const u8, args: anytype) error{NameTooLong}![]const u8 {
        const tail = std.fmt.bufPrint(self.buf[self.prefix_len..], fmt, args) catch return error.NameTooLong;
        return self.buf[0 .. self.prefix_len + tail.len];
    }

    pub fn file(self: *EntryPath, name: []const u8) error{NameTooLong}![]const u8 {
        if (name.len > self.buf.len - self.prefix_len) return error.NameTooLong;
        @memcpy(self.buf[self.prefix_len..][0..name.len], name);
        return self.buf[0 .. self.prefix_len + name.len];
    }

    pub fn chunk(self: *EntryPath, idx: usize) error{NameTooLong}![]const u8 {
        return self.format("c{d:0>6}.safetensors", .{idx});
    }

    pub fn ssm(self: *EntryPath, pos: usize) error{NameTooLong}![]const u8 {
        return self.format("s{d:0>7}.safetensors", .{pos});
    }

    pub fn ring(self: *EntryPath, pos: usize) error{NameTooLong}![]const u8 {
        return self.format("r{d:0>7}.safetensors", .{pos});
    }

    pub fn grown(self: *EntryPath, idx1: usize) error{NameTooLong}![]const u8 {
        return self.format("g{d:0>5}.safetensors", .{idx1});
    }

    pub fn seg(self: *EntryPath, letter: u8, idx: usize) error{NameTooLong}![]const u8 {
        return self.format("{c}{d:0>5}.safetensors", .{ letter, idx });
    }
};

test "kv_disk_types: commonPrefixLen bit-exact scalar parity across lengths, asymmetry, lane offsets, and extreme u32 values" {
    const testing = std.testing;
    const Scalar = struct {
        fn ref(a: []const u32, b: []const u32) usize {
            const n = @min(a.len, b.len);
            for (a[0..n], b[0..n], 0..) |x, y, i| {
                if (x != y) return i;
            }
            return n;
        }
    };

    const max_len: usize = 1025;
    var buf_a: [max_len]u32 = undefined;
    var buf_b: [max_len]u32 = undefined;
    const extremes = [_]u32{ 0, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFE, 0xFFFF_FFFF };
    for (0..max_len) |i| {
        const v: u32 = if (i % 11 == 0) extremes[(i / 11) % extremes.len] else @truncate((i *% 2654435761) ^ 0xA5A5_5A5A);
        buf_a[i] = v;
        buf_b[i] = v;
    }

    const lengths = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 1025 };
    for (lengths) |len| {
        const a = buf_a[0..len];
        const b = buf_b[0..len];

        // Full match (distinct and aliased).
        try testing.expectEqual(Scalar.ref(a, b), commonPrefixLen(a, b));
        try testing.expectEqual(Scalar.ref(a, a), commonPrefixLen(a, a));

        // Immediate mismatch at index 0.
        if (len > 0) {
            buf_b[0] ^= 1;
            try testing.expectEqual(@as(usize, 0), commonPrefixLen(a, b));
            buf_b[0] ^= 1;
        }

        // Mismatch at every position for <= 64, and every lane offset 0..7 in first/middle/last
        // full chunk plus the scalar tail for 1025.
        if (len <= 64) {
            for (0..len) |pos| {
                buf_b[pos] ^= 1;
                try testing.expectEqual(Scalar.ref(a, b), commonPrefixLen(a, b));
                buf_b[pos] ^= 1;
            }
        } else {
            for ([_]usize{ 0, 512, 1016 }) |base| {
                for (0..8) |lane| {
                    const pos = base + lane;
                    buf_b[pos] ^= 0x8000_0000;
                    try testing.expectEqual(Scalar.ref(a, b), commonPrefixLen(a, b));
                    buf_b[pos] ^= 0x8000_0000;
                }
            }
            buf_b[1024] ^= 1;
            try testing.expectEqual(Scalar.ref(a, b), commonPrefixLen(a, b));
            buf_b[1024] ^= 1;
        }
    }

    // Asymmetric lengths (a.len < b.len, a.len > b.len, one empty).
    const asym_pairs = [_][2]usize{
        .{ 0, 0 },  .{ 0, 1 },   .{ 1, 0 },   .{ 0, 17 },    .{ 17, 0 },
        .{ 3, 19 }, .{ 19, 3 },  .{ 7, 8 },   .{ 8, 7 },     .{ 8, 33 },
        .{ 33, 8 }, .{ 16, 65 }, .{ 65, 16 }, .{ 31, 1025 }, .{ 1025, 31 },
    };
    for (asym_pairs) |pair| {
        const a = buf_a[0..pair[0]];
        const b = buf_b[0..pair[1]];
        try testing.expectEqual(Scalar.ref(a, b), commonPrefixLen(a, b));
        const shorter = @min(pair[0], pair[1]);
        if (shorter > 0) {
            for ([_]usize{ 0, shorter / 2, shorter - 1 }) |pos| {
                buf_b[pos] ^= 1;
                try testing.expectEqual(Scalar.ref(a, b), commonPrefixLen(a, b));
                buf_b[pos] ^= 1;
            }
        }
    }

    // Extreme u32 boundary values at every lane offset 0..7 and in the scalar tail.
    const boundary_pairs = [_][2]u32{
        .{ 0, 1 },
        .{ 0, 0x8000_0000 },
        .{ 0, 0xFFFF_FFFF },
        .{ 0x7FFF_FFFF, 0x8000_0000 },
        .{ 0x7FFF_FFFF, 0xFFFF_FFFF },
        .{ 0x8000_0000, 0xFFFF_FFFF },
    };
    var ext_a: [11]u32 = undefined;
    var ext_b: [11]u32 = undefined;
    for (boundary_pairs) |bp| {
        @memset(&ext_a, bp[0]);
        @memset(&ext_b, bp[0]);
        try testing.expectEqual(ext_a.len, commonPrefixLen(&ext_a, &ext_b));
        for (0..ext_a.len) |pos| {
            ext_b[pos] = bp[1];
            try testing.expectEqual(Scalar.ref(&ext_a, &ext_b), commonPrefixLen(&ext_a, &ext_b));
            ext_b[pos] = bp[0];
        }
    }
}

test "kv_disk_types: commitShares preserves text-only hits and enforces vision boundaries" {
    const testing = std.testing;
    const makeEntry = struct {
        fn build(vision_key: u64, media_start: ?u32) IndexEntry {
            return .{
                .id = 1,
                .kv_len = 512,
                .tokens = &.{},
                .has_tools = false,
                .quant = .dense,
                .chunk_bytes = &.{},
                .ssm_positions = &.{},
                .ssm_bytes = &.{},
                .vision_key = vision_key,
                .media_start = media_start,
                .last_used = 1,
                .bytes = 0,
            };
        }
    }.build;

    const text_req: CommitMedia = .{ .key = 0, .start = null };
    const vis_a0: CommitMedia = .{ .key = 0xAAAA, .start = 0 };
    const vis_a300: CommitMedia = .{ .key = 0xAAAA, .start = 300 };
    const vis_a350: CommitMedia = .{ .key = 0xAAAA, .start = 350 };
    const vis_b300: CommitMedia = .{ .key = 0xBBBB, .start = 300 };

    // Text-only entry covers text-only prompts without bound, and vision prompts only before media_start.
    const e_text = makeEntry(0, null);
    try testing.expectEqual(MediaLimits.UNBOUNDED, commitShares(&e_text, text_req));
    try testing.expectEqual(@as(u32, 0), commitShares(&e_text, vis_a0));
    try testing.expectEqual(@as(u32, 300), commitShares(&e_text, vis_a300));

    // Vision entry starting at 0 never covers text-only or foreign vision prompts.
    const e_vis0 = makeEntry(0xAAAA, 0);
    try testing.expectEqual(@as(u32, 0), commitShares(&e_vis0, text_req));
    try testing.expectEqual(MediaLimits.UNBOUNDED, commitShares(&e_vis0, vis_a0));
    try testing.expectEqual(@as(u32, 0), commitShares(&e_vis0, vis_b300));
    try testing.expectEqual(@as(u32, 0), commitShares(&e_vis0, vis_a300));

    // Vision entry starting at 300 shares its pre-media text prefix (< 300) with text/other vision,
    // and shares past 300 only with matching key + non-disagreeing start.
    const e_vis300 = makeEntry(0xAAAA, 300);
    try testing.expectEqual(@as(u32, 300), commitShares(&e_vis300, text_req));
    try testing.expectEqual(MediaLimits.UNBOUNDED, commitShares(&e_vis300, vis_a300));
    try testing.expectEqual(@as(u32, 300), commitShares(&e_vis300, vis_a350));
    try testing.expectEqual(@as(u32, 300), commitShares(&e_vis300, vis_b300));

    // Vision entry with media_start >= prompt length (600 >= 512) still covers a 512-token text prompt.
    const e_vis600 = makeEntry(0xAAAA, 600);
    try testing.expectEqual(@as(u32, 600), commitShares(&e_vis600, text_req));

    // Vision entry lacking a media_start shares nothing with text or foreign vision.
    const e_vis_null = makeEntry(0xAAAA, null);
    try testing.expectEqual(@as(u32, 0), commitShares(&e_vis_null, text_req));
    try testing.expectEqual(@as(u32, 0), commitShares(&e_vis_null, vis_b300));
}
