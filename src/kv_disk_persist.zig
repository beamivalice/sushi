//! SSD prefix cache persistence: commit pieces, chunk/point/ring/spec serialization, held points, donor linking.
//!
//! Strictly acyclic leaf (Rank 4): depends only on lower `kv_disk_*` leaves (`kv_disk_writer.zig`,
//! `kv_disk_fs.zig`, `kv_disk_types.zig`, `kv_disk_index.zig`), taking `prefix_arch` hooks explicitly
//! from `kv_disk_cache.zig`. Never imports `kv_disk_cache.zig`, `kv_disk_restore.zig`,
//! `arch/prefix.zig`, or `model.zig`.

const std = @import("std");
const mlx = @import("tensor.zig");
const kv_quant = @import("kv_quant.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const prefix_aux_types = @import("arch/prefix_aux_types.zig");
const trunk = struct {
    pub const KVCacheEntry = kv_cache.KVCacheEntry;
    pub const KVCacheSnapshot = kv_cache.KVCacheSnapshot;
    pub const SSMCacheEntrySnapshot = ssm_cache.SSMCacheEntrySnapshot;
    pub const SSMCheckpoint = ssm_cache.SSMCheckpoint;
    pub const ThinPolicy = ssm_cache.ThinPolicy;
    pub const positionDropIndex = ssm_cache.positionDropIndex;
    pub const QsaHeadMark = prefix_aux_types.QsaHeadMark;
};
const prefix_policy = @import("prefix_policy.zig");
const io_util = @import("io_util.zig");
const write_stats = @import("disk_write_stats.zig");
const log = @import("log.zig");
const disk_placement = @import("disk_placement.zig");
const disk_format = @import("disk_format.zig");
const disk_writer = @import("kv_disk_writer.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const vt = @import("prefix_vfs_tensors.zig");
const safetensors = @import("safetensors.zig");
const types = @import("kv_disk_types.zig");
const kv_disk_index = @import("kv_disk_index.zig");

const mod = @This();

const IndexEntry = types.IndexEntry;
const HeldPoint = types.HeldPoint;
const GrownSpec = types.GrownSpec;
const PointKey = types.PointKey;
const RingFile = types.RingFile;
const SpecMeta = types.SpecMeta;
const SpecHeadMeta = types.SpecHeadMeta;
const SideSeg = types.SideSeg;
const PersistOutcome = types.PersistOutcome;
const RestoredRows = types.RestoredRows;
const MIN_DISK_ADVANTAGE_TOKENS = types.MIN_DISK_ADVANTAGE_TOKENS;
const MIN_PERSIST_TOKENS = types.MIN_PERSIST_TOKENS;
const POINT_GRID = types.POINT_GRID;
const RING_DISK_MAX_PER_ENTRY = types.RING_DISK_MAX_PER_ENTRY;
const FILE_OVERHEAD_BYTES = types.FILE_OVERHEAD_BYTES;
const TENSOR_OVERHEAD_BYTES = types.TENSOR_OVERHEAD_BYTES;
const mib = types.mib;
const nonChunkBytes = types.nonChunkBytes;
const clampAdd = types.clampAdd;
const commonPrefixLen = types.commonPrefixLen;
const specGrowth = types.specGrowth;
const StoreTarget = types.StoreTarget;
const CommitMedia = types.CommitMedia;
const commitShares = types.commitShares;
const commitSharesWithChain = types.commitSharesWithChain;
const HeldMatch = types.HeldMatch;
const ChunkDonor = types.ChunkDonor;

/// What a commit of a ringed cache adds: its sliding layers hold only a window, so the entry
/// persists restore points instead, at the persisted length off the cache's own ring and at
/// each checkpoint's `step`.
pub const RingCommit = struct {
    window: u32,
    cps: []const trunk.KVCacheSnapshot = &.{},
};

/// What `appendCommitWithSpec` reads to persist one spec snapshot — the same
/// snapshot-shaped parts the trunk flush takes, plus the base position.
pub const SpecCommit = struct {
    entries: []const trunk.KVCacheEntry,
    step: usize,
    config: kv_quant.KVQuantConfig,
    base_pos: usize,
    /// In-checkpoint MTP head: the QSA aux half, persisted alongside the KV.
    head_aux: ?*const trunk.SSMCacheEntrySnapshot = null,
    head_pos_base: c_int = 0,
    head_marks: []const trunk.QsaHeadMark = &.{},
};

/// Everything one commit persists. A struct, not twelve positional parameters: the v10 media
/// identity would otherwise grow five signatures and every call site of each.
pub const CommitParams = struct {
    kv_entries: []const trunk.KVCacheEntry,
    step: usize,
    config: kv_quant.KVQuantConfig,
    tokens: []const u32,
    has_tools: bool,
    ssm_checkpoints: ?[]const trunk.SSMCheckpoint = null,
    mtp_snap: ?SpecCommit = null,
    ring: ?RingCommit = null,
    /// The media chain the rows were computed under: its last block's key and the first
    /// placeholder position. A record may claim only the blocks it covers
    /// (`prefix_cache.truncatedMediaKey`); 0 / null is a record with no media row.
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    /// The request's media blocks (`prefix_policy.MediaSpan`): lets chunk and row-segment
    /// donors share every block this commit extends past, and narrows the stamp on a budget cut.
    media_chain: []const prefix_policy.MediaSpan = &.{},
    /// The SSD entry and rows the request's prefix was restored from: those rows are that entry's chunk bytes.
    restored: ?RestoredRows = null,
};

/// How much of the entry one call writes: by default a piece per call with the writer
/// finishing it, `whole` every piece now, `flush_bound` the write-through's one-chunk bound.
pub const CommitOpts = struct { whole: bool = false, flush_bound: ?u64 = null };

/// Where a restore point at `pos` is stored: held in RAM when the tier is unsplit and holds that stride, else on the volume.
pub const PointStorage = enum { ram_held, volume };

pub const SpecSidecarResult = struct {
    bytes: u64 = 0,
    mtp: ?SpecMeta = null,
    /// The MTP history's whole segments (owned) and how many lead as links; `written` is what this call wrote.
    segs: []SideSeg = &.{},
    segs_inherited: u32 = 0,
    written: u64 = 0,
};

pub const SegPrev = types.SegPrev;

pub const SegResult = types.SegResult;

/// One staged tensor on the way to a safetensors file. `rows` names its token rows, which the content-addressed
/// layer stores by absolute position, so a rewrite shares the row groups it keeps; plain files ignore it.
pub const NamedTensor = struct { key: []u8, arr: mlx.mlx_array, rows: ?vt.RowMap = null };

pub const TensorViews = struct {
    tensors: []vt.Tensor,
    /// Empty when no tensor has rows, else parallel to `tensors`.
    maps: []?vt.RowMap,

    pub fn deinit(self: TensorViews, allocator: std.mem.Allocator) void {
        allocator.free(self.tensors);
        allocator.free(self.maps);
    }
};

pub const MetaPair = disk_format.MetaPair;
pub const no_meta: []const MetaPair = &[_]MetaPair{};

pub const SsmPersistResult = struct {
    /// Persisted checkpoint positions, sorted ascending. Owned.
    positions: []u32,
    /// Per-file byte sizes, parallel to `positions`. Owned.
    bytes: []u64,
    /// The entry's row segments after this flush (`IndexEntry.grown`) and their span. Owned.
    grown: []u64,
    grown_span: u32,
    /// All target checkpoints made it to disk this flush (false → the
    /// per-flush byte cap deferred some; the caller keeps the entry dirty).
    complete: bool,

    pub fn deinit(self: *SsmPersistResult, allocator: std.mem.Allocator) void {
        allocator.free(self.positions);
        allocator.free(self.bytes);
        allocator.free(self.grown);
    }
};

/// Where a commit can write a ring file: `rows` below `pos` of `entries`' ringed layers.
pub const RingSource = struct { pos: u32, rows: u32, entries: []const trunk.KVCacheEntry };

const SsmPair = struct { pos: u32, bytes: u64 };

const FilteredCps = struct {
    slice: ?[]const trunk.SSMCheckpoint,
    owned: ?[]trunk.SSMCheckpoint = null,

    fn deinit(self: FilteredCps, allocator: std.mem.Allocator) void {
        if (self.owned) |o| allocator.free(o);
    }
};

/// The KV extent one commit would persist, in tokens: clamped to the token record (the cache
/// runs 1-2 positions ahead on EOS turns), from the initialized layers' offset, not `step`
/// (0 on GDN hybrids). Shared by the commit and `holdsFullPrefix`.
pub fn anyInitialized(kv_entries: []const trunk.KVCacheEntry) bool {
    for (kv_entries) |*entry| if (entry.initialized) return true;
    return false;
}

pub fn persistTargetLen(
    kv_entries: []const trunk.KVCacheEntry,
    step: usize,
    tokens_len: usize,
) usize {
    var max_off: usize = 0;
    var any = false;
    for (kv_entries) |*entry| {
        if (!entry.initialized) continue;
        any = true;
        if (!entry.ringed and entry.offset > max_off) max_off = entry.offset;
    }
    // A cache whose state lives elsewhere (a request-held state) holds no rows to persist.
    if (!any) return 0;
    return @min(@max(step, max_off), tokens_len);
}

pub fn nbytesOf(a: mlx.mlx_array) u64 {
    return @as(u64, mlx.mlx_array_size(a)) * @as(u64, mlx.mlx_array_itemsize(a));
}

/// A KV layer's buffers: keys, values and, when quantized, their scales and biases.
pub fn layerArrays(e: *const trunk.KVCacheEntry) [6]mlx.mlx_array {
    return .{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array };
}

/// Bytes per token row of a `[1, H, rows, D]` buffer; 0 for an empty one.
pub fn rowBytes(a: mlx.mlx_array) u64 {
    if (a.ctx == null) return 0;
    const sh = mlx.getShape(a);
    if (sh.len != 4 or sh[2] <= 0) return 0;
    return nbytesOf(a) / @as(u64, @intCast(sh[2]));
}

/// Structural mirror of `qwen4_qsa_state.snapshotHasLoopExtraKv` for top-level `checkpointFileBytes`
/// (which sits outside `Ops` so this Rank-4 leaf never imports `arch/prefix.zig`).
fn isLoopExtraQsaPointLayer(l: *const trunk.SSMCacheEntrySnapshot) bool {
    return !l.initialized and l.qsa_rows > 0 and l.conv_state.ctx != null and l.ssm_state.ctx != null;
}

pub fn checkpointFileBytes(cp: *const trunk.SSMCheckpoint) u64 {
    var n: u64 = FILE_OVERHEAD_BYTES + cp.released_bytes;
    for (cp.layers) |*l| {
        const skip_loop_xkv = isLoopExtraQsaPointLayer(l) and !disk_placement.shared().test_ssm_write_qsa_aux;
        if (!skip_loop_xkv) {
            if (l.conv_state.ctx != null) n += nbytesOf(l.conv_state) + TENSOR_OVERHEAD_BYTES;
            if (l.ssm_state.ctx != null) n += nbytesOf(l.ssm_state) + TENSOR_OVERHEAD_BYTES;
        }
        for ([_]mlx.mlx_array{ l.aux_state, l.qsa_pooled }) |a| {
            if (a.ctx != null) n += nbytesOf(a) + TENSOR_OVERHEAD_BYTES;
        }
    }
    return n;
}

pub fn specFileBytes(sc_opt: ?SpecCommit) u64 {
    const sc = sc_opt orelse return 0;
    var n: u64 = FILE_OVERHEAD_BYTES;
    for (sc.entries) |*e| {
        if (!e.initialized) continue;
        for (layerArrays(e)) |a| if (a.ctx != null) {
            n += rowBytes(a) * sc.step + TENSOR_OVERHEAD_BYTES;
        };
    }
    if (sc.head_aux) |h| for ([_]mlx.mlx_array{ h.aux_state, h.qsa_pooled }) |a| {
        if (a.ctx != null) n += nbytesOf(a) + TENSOR_OVERHEAD_BYTES;
    };
    return n;
}

/// Rows `[r0, r1)` of `src` along `axis`.
pub fn sliceAxis(out: *mlx.mlx_array, src: mlx.mlx_array, axis: usize, r0: c_int, r1: c_int, s: mlx.mlx_stream) !void {
    const shape = mlx.getShape(src);
    var st: [8]c_int = @splat(0);
    var sp: [8]c_int = undefined;
    const sd: [8]c_int = @splat(1);
    for (shape, 0..) |d, i| sp[i] = d;
    st[axis] = r0;
    sp[axis] = r1;
    try mlx.check(mlx.mlx_slice(out, src, &st, shape.len, &sp, shape.len, &sd, shape.len, s));
}

// ── Top-level T-independent budget & byte-accounting helpers ──

/// What an entry holds on disk so far: its flushed rows and its checkpoint and ring files.
pub fn storeProgressIn(entries: []const IndexEntry, id: u64) ?[3]usize {
    for (entries) |*e| {
        if (e.id == id) return .{ e.kv_len, e.ssm_positions.len, e.rings.len };
    }
    return null;
}

pub fn pointStorageFor(has_grown: bool, hold_stride: u32, held_cap: u64, pos: u32) PointStorage {
    return if (!has_grown and hold_stride != 0 and pos % hold_stride != 0 and held_cap > 0) .ram_held else .volume;
}

/// What `cp`'s file occupies: whole, or with a split tier its fixed arrays and the rows past its last whole span.
pub fn pointFileBytesFor(grown: ?GrownSpec, cp: *const trunk.SSMCheckpoint) u64 {
    const whole = checkpointFileBytes(cp);
    const g = grown orelse return whole;
    return whole -| g.row_bytes *| cp.pos +| g.row_bytes *| (cp.pos % g.span);
}

/// Volume bytes a restore point checkpoint will occupy on disk (0 when released or held in RAM).
pub fn pointVolumeBytesFor(grown: ?GrownSpec, hold_stride: u32, held_cap: u64, cp: *const trunk.SSMCheckpoint) u64 {
    if (cp.pos == 0 or cp.isReleased()) return 0;
    const p: u32 = @intCast(@min(cp.pos, std.math.maxInt(u32)));
    const sz = pointFileBytesFor(grown, cp);
    if (pointStorageFor(grown != null, hold_stride, held_cap, p) == .ram_held and sz <= held_cap) return 0;
    return sz;
}

/// What a record of rows [0, p) of `kv_entries` occupies with no chunk shared: its chunks, the
/// checkpoints and ring files the entry keeps at or below `p`, the token record, the manifest
/// and `extra` (its spec sidecar). Headers are an allowance, not an exact count.
pub fn entryBytesAtFor(
    chunk_tokens: u32,
    ssm_max_per_entry: usize,
    grown: ?GrownSpec,
    hold_stride: u32,
    held_cap: u64,
    kv_entries: []const trunk.KVCacheEntry,
    p: u32,
    cps: ?[]const trunk.SSMCheckpoint,
    ring_srcs: []const RingSource,
    extra: u64,
) u64 {
    var row: u64 = 0;
    var tensors: u64 = 0;
    for (kv_entries) |*e| {
        if (!e.initialized or e.ringed) continue;
        for (layerArrays(e)) |a| {
            const rb = rowBytes(a);
            if (rb == 0) continue;
            row += rb;
            tensors += 1;
        }
    }
    const chunks: u64 = if (chunk_tokens > 0) (@as(u64, p) + chunk_tokens - 1) / chunk_tokens else 0;
    var total: u64 = @as(u64, p) * (row + 4) + chunks * (FILE_OVERHEAD_BYTES + tensors * TENSOR_OVERHEAD_BYTES) + FILE_OVERHEAD_BYTES + extra;
    var cp_bytes: u64 = 0;
    var cp_count: u64 = 0;
    var top: u64 = 0;
    if (cps) |list| for (list) |*cp| {
        if (cp.pos == 0 or cp.pos > p) continue;
        const vb = pointVolumeBytesFor(grown, hold_stride, held_cap, cp);
        if (vb > 0) {
            cp_bytes += vb;
            cp_count += 1;
        }
        if (!cp.isReleased()) top = @max(top, cp.pos);
    };
    // Retention keeps at most `ssm_max_per_entry` of them.
    if (cp_count > ssm_max_per_entry) cp_bytes = cp_bytes * ssm_max_per_entry / cp_count;
    total += cp_bytes;
    if (grown) |g| {
        var arrays: u64 = 0;
        for (g.divs) |d| arrays += @intFromBool(d != 0);
        const segs = top / g.span;
        total += segs * (g.span * g.row_bytes + FILE_OVERHEAD_BYTES + 2 * arrays * TENSOR_OVERHEAD_BYTES);
    }
    for (ring_srcs) |src| {
        if (src.pos <= p) total += ringFileBytes(src);
    }
    return total;
}

/// What the checkpoint files of a record over the tier's budget may take once only its oldest points
/// go: the budget less everything but the points, when the newest point and the newest grid point
/// alone fit. Zero when the record fits whole, has no checkpoints, or its rows alone overflow.
pub fn pointBudgetFor(
    max_bytes: u64,
    chunk_tokens: u32,
    ssm_max_per_entry: usize,
    grown: ?GrownSpec,
    hold_stride: u32,
    held_cap: u64,
    kv_entries: []const trunk.KVCacheEntry,
    kv_target: u32,
    cps_opt: ?[]const trunk.SSMCheckpoint,
    ring_srcs: []const RingSource,
    spec_bytes: u64,
) u64 {
    const cps = cps_opt orelse return 0;
    if (max_bytes == 0 or cps.len == 0 or ring_srcs.len > 0) return 0;
    if (entryBytesAtFor(chunk_tokens, ssm_max_per_entry, grown, hold_stride, held_cap, kv_entries, kv_target, cps, ring_srcs, spec_bytes) <= max_bytes) return 0;
    var newest: ?*const trunk.SSMCheckpoint = null;
    var grid: ?*const trunk.SSMCheckpoint = null;
    for (cps) |*cp| {
        if (cp.pos == 0 or cp.pos > kv_target or cp.isReleased()) continue;
        if (newest == null or cp.pos > newest.?.pos) newest = cp;
        if (cp.pos % POINT_GRID == 0 and (grid == null or cp.pos > grid.?.pos)) grid = cp;
    }
    const top = newest orelse return 0;
    var kept: [2]trunk.SSMCheckpoint = undefined;
    var n: usize = 0;
    var vol_n: usize = 0;
    var pts: u64 = 0;
    for ([_]?*const trunk.SSMCheckpoint{ grid, top }) |opt| {
        const cp = opt orelse continue;
        if (n == 1 and kept[0].pos == cp.pos) continue;
        kept[n] = cp.*;
        n += 1;
        const vb = pointVolumeBytesFor(grown, hold_stride, held_cap, cp);
        if (vb > 0) {
            pts += vb;
            vol_n += 1;
        }
    }
    const with = entryBytesAtFor(chunk_tokens, ssm_max_per_entry, grown, hold_stride, held_cap, kv_entries, kv_target, kept[0..n], ring_srcs, spec_bytes);
    if (with > max_bytes) return 0;
    const billed_pts = if (vol_n > ssm_max_per_entry) pts * ssm_max_per_entry / vol_n else pts;
    return max_bytes -| (with -| billed_pts);
}

/// The longest restorable record of `kv_entries` that fits the tier's byte budget on its own:
/// `kv_target` when it fits, else the highest checkpoint or ring restore point that does (any
/// length when the cache has neither). Null when nothing of `MIN_PERSIST_TOKENS` or more fits.
pub fn budgetTargetFor(
    max_bytes: u64,
    ssm_budget: u64,
    chunk_tokens: u32,
    ssm_max_per_entry: usize,
    grown: ?GrownSpec,
    hold_stride: u32,
    held_cap: u64,
    kv_entries: []const trunk.KVCacheEntry,
    kv_target: u32,
    cps: ?[]const trunk.SSMCheckpoint,
    ring_srcs: []const RingSource,
    spec_bytes: u64,
) ?u32 {
    if (max_bytes == 0 or ssm_budget != 0) return kv_target;
    if (entryBytesAtFor(chunk_tokens, ssm_max_per_entry, grown, hold_stride, held_cap, kv_entries, kv_target, cps, ring_srcs, spec_bytes) <= max_bytes) return kv_target;
    var best: u32 = 0;
    if (ring_srcs.len > 0) {
        for (ring_srcs) |src| {
            if (src.pos < kv_target and src.pos > best and entryBytesAtFor(chunk_tokens, ssm_max_per_entry, grown, hold_stride, held_cap, kv_entries, src.pos, cps, ring_srcs, 0) <= max_bytes) best = src.pos;
        }
    } else if (cps != null and cps.?.len > 0) {
        for (cps.?) |*cp| {
            if (cp.isReleased()) continue;
            const p: u32 = @intCast(cp.pos);
            if (p > best and p < kv_target and entryBytesAtFor(chunk_tokens, ssm_max_per_entry, grown, hold_stride, held_cap, kv_entries, p, cps, ring_srcs, 0) <= max_bytes) best = p;
        }
    } else {
        var hi: u32 = kv_target;
        while (hi - best > 1) {
            const mid = best + (hi - best) / 2;
            if (entryBytesAtFor(chunk_tokens, ssm_max_per_entry, grown, hold_stride, held_cap, kv_entries, mid, cps, ring_srcs, 0) <= max_bytes) best = mid else hi = mid;
        }
    }
    return if (best >= MIN_PERSIST_TOKENS) best else null;
}

/// Entry id holding a complete, restorable copy of `tokens` across `entries`, or null.
/// Text-only view: equivalent to `fullPrefixEntryIdMedia` with `media = .{ .key = 0, .start = null }`.
pub fn fullPrefixEntryIdIn(
    entries: []const IndexEntry,
    chunk_tokens: u32,
    kv_entries: []const trunk.KVCacheEntry,
    step: usize,
    tokens: []const u32,
    has_tools: bool,
    config: kv_quant.KVQuantConfig,
) ?u64 {
    return fullPrefixEntryIdMedia(entries, chunk_tokens, kv_entries, step, tokens, has_tools, config, .{ .key = 0, .start = null });
}

/// Entry id holding a complete, restorable copy of `tokens` for the requesting turn's `media`
/// identity `(vision_key, media_start)`, or null. An entry keyed to a foreign vision image shares
/// no rows past its media boundary (`commitShares`), so it never counts as a full copy of a
/// text-only (or different-image) prompt even when the token ids match.
pub fn fullPrefixEntryIdMedia(
    entries: []const IndexEntry,
    chunk_tokens: u32,
    kv_entries: []const trunk.KVCacheEntry,
    step: usize,
    tokens: []const u32,
    has_tools: bool,
    config: kv_quant.KVQuantConfig,
    media: CommitMedia,
) ?u64 {
    _ = has_tools;
    const target = persistTargetLen(kv_entries, step, tokens.len);
    if (target == 0) return null;
    for (entries) |*e| {
        if (e.poisoned) continue;
        if (!std.meta.eql(e.quant, config)) continue;
        if (e.tokens.len < tokens.len) continue;
        if (!std.mem.eql(u32, e.tokens[0..tokens.len], tokens)) continue;
        if (commitShares(e, media) < tokens.len) continue;
        if (e.kv_len < target) continue;
        if (chunk_tokens == 0) continue;
        const want: usize = (@as(usize, e.kv_len) + chunk_tokens - 1) / chunk_tokens;
        if (e.chunk_bytes.len < want) continue;
        var whole = true;
        for (e.chunk_bytes[0..want]) |b| {
            if (b == 0) whole = false;
        }
        if (whole) return e.id;
    }
    return null;
}

// ── Top-level T-independent tensor, safetensors, chunk, spec & segment I/O helpers ──

/// Does this commit carry a spec payload the entry lacks? Mirrors
/// `ssmWorkPending`'s role for the superseded no-op decision. A present
/// spec is never "updated" at the same tokens — same tokens, same
/// committed state.
pub fn specWorkPending(e: *const IndexEntry, mtp: ?SpecCommit) bool {
    return (mtp != null and e.spec_mtp == null) or
        // v5 upgrade: an entry persisted with a KV-only MTP snap gains the head's QSA half.
        (mtp != null and mtp.?.head_aux != null and
            (e.spec_mtp == null or e.spec_mtp.?.head == null)) or
        // A sidecar written under another KV scheme is declined at restore, so it
        // must be rewritten or the entry would draft blind forever.
        (mtp != null and e.spec_mtp != null and !std.meta.eql(e.spec_mtp.?.quant, mtp.?.config));
}

/// `rows` of a tensor for its slice from row `from` on.
pub fn rowsFrom(rows: ?vt.RowMap, from: usize) ?vt.RowMap {
    var m = rows orelse return null;
    m.pos0 += @as(u64, from) * m.per_row;
    return m;
}

pub fn dataLen(tensors: []const NamedTensor) usize {
    var n: u64 = 0;
    for (tensors) |*t| n += nbytesOf(t.arr);
    return @intCast(n);
}

pub fn freeNamedAlloc(allocator: std.mem.Allocator, list: *std.ArrayList(NamedTensor)) void {
    for (list.items) |*t| {
        allocator.free(t.key);
        _ = mlx.mlx_array_free(t.arr);
    }
    list.deinit(allocator);
}

pub fn tensorViewsAlloc(allocator: std.mem.Allocator, list: []const NamedTensor) !TensorViews {
    const views = try allocator.alloc(vt.Tensor, list.len);
    errdefer allocator.free(views);
    for (list, views) |t, *v| v.* = .{ .key = t.key, .arr = t.arr };
    const mapped = for (list) |t| {
        if (t.rows != null) break true;
    } else false;
    const maps = try allocator.alloc(?vt.RowMap, if (mapped) list.len else 0);
    if (mapped) for (list, maps) |t, *m| {
        m.* = t.rows;
    };
    return .{ .tensors = views, .maps = maps };
}

pub fn serializeNamedAlloc(allocator: std.mem.Allocator, tensors: []const NamedTensor, meta: []const MetaPair, s: mlx.mlx_stream) ![]u8 {
    const views = try tensorViewsAlloc(allocator, tensors);
    defer views.deinit(allocator);
    return safetensors.serialize(allocator, views.tensors, meta, s);
}

pub fn encodeNamedAlloc(allocator: std.mem.Allocator, tensors: []const NamedTensor, meta: []const MetaPair) ![]u8 {
    const views = try tensorViewsAlloc(allocator, tensors);
    defer views.deinit(allocator);
    return safetensors.encodeMaterialized(allocator, views.tensors, meta);
}

/// Wyhash of the file image `tensors` would be saved as (no metadata).
pub fn imageHashAlloc(allocator: std.mem.Allocator, tensors: []const NamedTensor, s: mlx.mlx_stream) !u64 {
    const views = try tensorViewsAlloc(allocator, tensors);
    defer views.deinit(allocator);
    const conts = try safetensors.materialize(allocator, views.tensors, s);
    defer safetensors.freeArrays(allocator, conts);
    for (views.tensors, conts) |*v, c| v.arr = c;
    const head = try safetensors.encodeHeader(allocator, views.tensors, &.{});
    defer allocator.free(head);
    var h = std.hash.Wyhash.init(0);
    h.update(head);
    for (conts) |c| {
        const bytes = safetensors.bytesOf(c) orelse return error.DiskCacheUnreadable;
        if (bytes.len != 0) h.update(bytes);
    }
    return h.final();
}

/// The synchronous arm of `saveNamed`: writes directly into the VFS. Takes `path`.
pub fn saveSyncAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    path: []u8,
    list: []NamedTensor,
    meta: []const MetaPair,
    kind: write_stats.Kind,
    s: mlx.mlx_stream,
) !u64 {
    defer allocator.free(path);
    const views = try tensorViewsAlloc(allocator, list);
    defer views.deinit(allocator);
    return fs.saveTensorsNow(path, views.tensors, meta, views.maps, kind, s);
}

/// Write (or, with the writer, stage) one safetensors file at `path`, which it takes.
/// Returns the file's byte size.
pub fn saveNamedAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    stats: *write_stats.Stats,
    writer: ?*disk_writer.Writer,
    path: []u8,
    list: []NamedTensor,
    meta: []const MetaPair,
    kind: write_stats.Kind,
    s: mlx.mlx_stream,
) !u64 {
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    if (writer) |w| {
        const views = tensorViewsAlloc(allocator, list) catch |err| {
            allocator.free(path);
            return err;
        };
        defer views.deinit(allocator);
        return fs.stageTensors(w, path, views.tensors, meta, views.maps, kind, s);
    }
    const size = saveSyncAt(allocator, fs, path, list, meta, kind, s) catch |err| {
        stats.recordFailed(dataLen(list));
        return err;
    };
    stats.recordWritten(kind, size);
    return size;
}

pub fn appendSliceAlloc(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(NamedTensor),
    layer: usize,
    kind: []const u8,
    buf: mlx.mlx_array,
    c0: u32,
    c1: u32,
    s: mlx.mlx_stream,
) !void {
    const shape = mlx.getShape(buf);
    if (shape.len != 4) return error.DiskCacheBadShape;
    var sliced = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sliced);
    const st = [_]c_int{ 0, 0, @intCast(c0), 0 };
    const sp = [_]c_int{ shape[0], shape[1], @intCast(c1), shape[3] };
    const sd = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&sliced, buf, &st, 4, &sp, 4, &sd, 4, s));
    const key = try std.fmt.allocPrint(allocator, "l{d}.{s}", .{ layer, kind });
    errdefer allocator.free(key);
    try list.append(allocator, .{ .key = key, .arr = sliced });
}

/// One layer's K/V rows `[r0, r1)` of its own buffers, every stored kind.
pub fn appendLayerSlicesAlloc(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(NamedTensor),
    li: usize,
    entry: *const trunk.KVCacheEntry,
    config: kv_quant.KVQuantConfig,
    r0: u32,
    r1: u32,
    s: mlx.mlx_stream,
) !void {
    try appendSliceAlloc(allocator, list, li, "k", entry.keys.array, r0, r1, s);
    try appendSliceAlloc(allocator, list, li, "v", entry.values.array, r0, r1, s);
    if (config.scheme != .off) {
        try appendSliceAlloc(allocator, list, li, "ks", entry.keys_scales.array, r0, r1, s);
        try appendSliceAlloc(allocator, list, li, "vs", entry.values_scales.array, r0, r1, s);
        if (config.hasBiases()) {
            try appendSliceAlloc(allocator, list, li, "kb", entry.keys_biases.array, r0, r1, s);
            try appendSliceAlloc(allocator, list, li, "vb", entry.values_biases.array, r0, r1, s);
        }
    }
}

/// Write (or, under SSD-first, stage) one KV chunk. Returns the file's byte size.
pub fn writeChunkFileAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    stats: *write_stats.Stats,
    writer: ?*disk_writer.Writer,
    kv_entries: []const trunk.KVCacheEntry,
    config: kv_quant.KVQuantConfig,
    dir_abs: []const u8,
    chunk_idx: u32,
    c0: u32,
    c1: u32,
    s: mlx.mlx_stream,
) !u64 {
    var list = std.ArrayList(NamedTensor).empty;
    defer freeNamedAlloc(allocator, &list);

    for (kv_entries, 0..) |*entry, li| {
        // A ringed layer holds a window, never these rows: its restore points are ring files.
        if (!entry.initialized or entry.ringed) continue;
        try appendLayerSlicesAlloc(allocator, &list, li, entry, config, c0, c1, s);
    }
    for (list.items) |*t| t.rows = .{ .axis = 2, .pos0 = c0 };
    const path = try std.fmt.allocPrint(allocator, "{s}/c{d:0>6}.safetensors", .{ dir_abs, chunk_idx });
    return saveNamedAt(allocator, fs, stats, writer, path, list.items, no_meta, .kv, s);
}

/// A second handle on `arr`, keyed `{prefix}{kind}`; the list owns it.
pub fn appendSpecArrayAlloc(allocator: std.mem.Allocator, list: *std.ArrayList(NamedTensor), prefix: []const u8, kind: []const u8, arr: mlx.mlx_array) !void {
    const key = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, kind });
    errdefer allocator.free(key);
    var owned = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(owned);
    try mlx.check(mlx.mlx_array_set(&owned, arr));
    try list.append(allocator, .{ .key = key, .arr = owned });
}

pub fn appendSpecSliceAlloc(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(NamedTensor),
    prefix: []const u8,
    layer: usize,
    kind: []const u8,
    buf: mlx.mlx_array,
    limit: u32,
    s: mlx.mlx_stream,
) !void {
    const shape = mlx.getShape(buf);
    if (shape.len != 4) return error.DiskCacheBadShape;
    if (shape[2] < limit) return error.DiskCacheBadShape;
    var sliced = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(sliced);
    const st = [_]c_int{ 0, 0, 0, 0 };
    const sp = [_]c_int{ shape[0], shape[1], @intCast(limit), shape[3] };
    const sd = [_]c_int{ 1, 1, 1, 1 };
    try mlx.check(mlx.mlx_slice(&sliced, buf, &st, 4, &sp, 4, &sd, 4, s));
    const key = try std.fmt.allocPrint(allocator, "{s}{d}.{s}", .{ prefix, layer, kind });
    errdefer allocator.free(key);
    try list.append(allocator, .{ .key = key, .arr = sliced });
}

pub fn appendSpecTensorsAlloc(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(NamedTensor),
    prefix: []const u8,
    sc: SpecCommit,
    s: mlx.mlx_stream,
) !SpecMeta {
    if (sc.step == 0) return error.DiskCacheEmptyEntry;
    const limit: u32 = @intCast(sc.step);
    const quant = sc.config.scheme != .off;
    const has_biases = sc.config.hasBiases();
    const first = list.items.len;
    for (sc.entries, 0..) |*entry, li| {
        if (!entry.initialized) continue;
        try appendSpecSliceAlloc(allocator, list, prefix, li, "k", entry.keys.array, limit, s);
        try appendSpecSliceAlloc(allocator, list, prefix, li, "v", entry.values.array, limit, s);
        if (quant) {
            try appendSpecSliceAlloc(allocator, list, prefix, li, "ks", entry.keys_scales.array, limit, s);
            try appendSpecSliceAlloc(allocator, list, prefix, li, "vs", entry.values_scales.array, limit, s);
            if (has_biases) {
                try appendSpecSliceAlloc(allocator, list, prefix, li, "kb", entry.keys_biases.array, limit, s);
                try appendSpecSliceAlloc(allocator, list, prefix, li, "vb", entry.values_biases.array, limit, s);
            }
        }
    }
    for (list.items[first..]) |*t| t.rows = .{ .axis = 2, .pos0 = sc.base_pos };
    // v5 head half: the QSA raw-key history and pooled bank go in whole.
    var head: ?SpecHeadMeta = null;
    if (sc.head_aux) |a| {
        // A history that is not exactly `limit` rows is not persistable: drop the head half, keep the KV.
        const hist: c_int = if (a.qsa_rows > 0) a.qsa_rows else blk: {
            if (a.aux_state.ctx == null) break :blk 0;
            const sh = mlx.getShape(a.aux_state);
            break :blk if (sh.len >= 2) sh[1] else 0;
        };
        // `qsa_rows` reports the checkpoint position even when the raw ring is
        // gone, so a pooled-only head has no `h.aux` to write: the loader refuses
        // a head half without it, and an empty array raises inside mlx.
        const rows_ok = hist == @as(c_int, @intCast(limit)) and a.aux_state.ctx != null;
        if (rows_ok) {
            try appendSpecArrayAlloc(allocator, list, prefix, "h.aux", a.aux_state);
            if (a.qsa_pooled.ctx != null) {
                try appendSpecArrayAlloc(allocator, list, prefix, "h.pooled", a.qsa_pooled);
                list.items[list.items.len - 1].rows = .{ .axis = 1, .pos0 = @intCast(@max(sc.head_pos_base, 0)), .per_row = @intCast(@max(a.qsa_ratio, 1)) };
            }
            var hm: SpecHeadMeta = .{
                .pos_base = sc.head_pos_base,
                .ratio = a.qsa_ratio,
                .pooled = a.qsa_pooled.ctx != null,
                .rows = hist,
            };
            // v8: the leftovers a warm clamp reads, one tensor each (at most ratio-1 rows).
            for (sc.head_marks) |mk| {
                if (mk.rows.ctx == null or mk.pos > hist) continue;
                if (hm.mark_count == disk_format.HEAD_MARKS_MAX) break;
                var kind_buf: [16]u8 = undefined;
                const kind = try std.fmt.bufPrint(&kind_buf, "h.lv{d}", .{hm.mark_count});
                try appendSpecArrayAlloc(allocator, list, prefix, kind, mk.rows);
                hm.marks[hm.mark_count] = mk.pos;
                hm.mark_count += 1;
            }
            head = hm;
        }
    }
    return .{
        .base = sc.base_pos,
        .step = limit,
        .layers = @intCast(sc.entries.len),
        .quant = sc.config,
        .head = head,
    };
}

/// Hard-link segment `j` of entry `from` into entry `to`; false leaves `to` to write it.
pub fn linkSegAt(fs: *const kv_disk_fs.Fs, writer: ?*disk_writer.Writer, root: []const u8, from: u64, to: u64, letter: u8, j: u32) bool {
    var ab: [std.fs.max_path_bytes]u8 = undefined;
    var nb: [std.fs.max_path_bytes]u8 = undefined;
    const old_abs = std.fmt.bufPrint(&ab, "{s}/e{d}/{c}{d:0>5}.safetensors", .{ root, from, letter, j }) catch return false;
    const new_abs = std.fmt.bufPrint(&nb, "{s}/e{d}/{c}{d:0>5}.safetensors", .{ root, to, letter, j }) catch return false;
    if (writer) |w| {
        if (w.isPending(old_abs)) return false;
        // Fence any queued write to `new_abs` before unlinking and hard-linking over it.
        w.fence(new_abs);
    }
    fs.deleteFile(new_abs);
    fs.hardLink(old_abs, new_abs) catch return false;
    return true;
}

pub fn deleteSegFilesAt(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, writer: ?*disk_writer.Writer, dir_abs: []const u8, letter: u8, from: usize, to: usize) void {
    if (from >= to) return;
    for (from..to) |j| {
        const path = std.fmt.allocPrint(allocator, "{s}/{c}{d:0>5}.safetensors", .{ dir_abs, letter, j }) catch continue;
        defer allocator.free(path);
        if (writer) |w| w.fence(path);
        fs.deleteFile(path);
    }
}

/// Move the whole `seg_span`-row segments of `list`'s growing tensors into `{letter}{j}.safetensors`, leaving the
/// rows past them (at least one) in `list`. A segment whose file image the entry (`prev.own`) or, in a leading run,
/// the donor already holds is kept or hard-linked, so an extension writes only its new segments.
pub fn writeSegmentsAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    stats: *write_stats.Stats,
    writer: ?*disk_writer.Writer,
    root: []const u8,
    seg_span: u32,
    dir_abs: []const u8,
    letter: u8,
    list: *std.ArrayList(NamedTensor),
    rows: u32,
    growthOf: types.GrowthAbiFn,
    ratio: u32,
    prev: SegPrev,
    kind: write_stats.Kind,
    s: mlx.mlx_stream,
) !SegResult {
    return writeSegmentsImpl(allocator, fs, stats, writer, root, seg_span, dir_abs, letter, list, rows, growthOf, ratio, prev, kind, s, false, null);
}

fn writeSegmentsImpl(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    stats: *write_stats.Stats,
    writer: ?*disk_writer.Writer,
    root: []const u8,
    seg_span: u32,
    dir_abs: []const u8,
    letter: u8,
    list: *std.ArrayList(NamedTensor),
    rows: u32,
    growthOf: types.GrowthAbiFn,
    ratio: u32,
    prev: SegPrev,
    kind: write_stats.Kind,
    s: mlx.mlx_stream,
    defer_delete_tail: bool,
    mutated_existing: ?*bool,
) !SegResult {
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    const span = seg_span;
    var n: u32 = if (span > 0 and rows > 0) (rows - 1) / span else 0;
    for (list.items) |*t| {
        const g = types.callGrowth(growthOf, t.key, ratio) orelse continue;
        const sh = mlx.getShape(t.arr);
        if (g.div == 0 or g.axis >= sh.len or span % g.div != 0) {
            n = 0;
            continue;
        }
        const seg_rows: u64 = span / g.div;
        if (seg_rows == 0 or sh[g.axis] <= 0) {
            n = 0;
            continue;
        }
        // Leave at least one row of every growing tensor in the tail file so neither `qsa.safetensors`
        // nor `spec.safetensors` ever persists a 0-row tensor on off-grid boundaries.
        const max_n: u32 = @intCast(@min((@as(u64, @intCast(sh[g.axis])) - 1) / seg_rows, std.math.maxInt(u32)));
        if (n > max_n) n = max_n;
    }
    var segs = std.ArrayList(SideSeg).empty;
    errdefer segs.deinit(allocator);
    var created_end: usize = prev.own.len;
    errdefer if (created_end > prev.own.len) deleteSegFilesAt(allocator, fs, writer, dir_abs, letter, prev.own.len, created_end);
    var res: SegResult = .{};
    var leading = true;
    var j: u32 = 0;
    while (j < n) : (j += 1) {
        var part = std.ArrayList(NamedTensor).empty;
        defer freeNamedAlloc(allocator, &part);
        for (list.items) |*t| {
            const g = types.callGrowth(growthOf, t.key, ratio) orelse continue;
            const r0: c_int = @intCast(@as(u64, j) * span / g.div);
            const r1: c_int = @intCast(@as(u64, j + 1) * span / g.div);
            const key = try allocator.dupe(u8, t.key);
            errdefer allocator.free(key);
            var arr = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(arr);
            try sliceAxis(&arr, t.arr, g.axis, r0, r1, s);
            try part.append(allocator, .{ .key = key, .arr = arr, .rows = rowsFrom(t.rows, @intCast(r0)) });
        }
        const hash = try imageHashAlloc(allocator, part.items, s);
        const path = try std.fmt.allocPrint(allocator, "{s}/{c}{d:0>5}.safetensors", .{ dir_abs, letter, j });
        var path_owned: ?[]u8 = path;
        defer if (path_owned) |pp| allocator.free(pp);
        if (j < prev.own.len and prev.own[j].hash == hash and fs.size(path) == prev.own[j].bytes) {
            try segs.append(allocator, prev.own[j]);
            if (leading and j < prev.own_inherited) res.inherited += 1 else leading = false;
            continue;
        }
        if (leading and prev.donor_id != null and j < prev.donor.len and prev.donor[j].hash == hash) {
            if (linkSegAt(fs, writer, root, prev.donor_id.?, prev.id, letter, j)) {
                if (j < prev.own.len) {
                    if (mutated_existing) |m| m.* = true;
                } else {
                    created_end = @max(created_end, @as(usize, j) + 1);
                }
                try segs.append(allocator, prev.donor[j]);
                res.inherited += 1;
                continue;
            }
            // `linkSegAt` unlinks `path` before `hardLink`; if `hardLink` failed on an existing segment,
            // `prev.own[j]` is already gone even if the fallback write below fails.
            if (j < prev.own.len and fs.stat(path) == null) {
                if (mutated_existing) |m| m.* = true;
            }
        }
        leading = false;
        path_owned = null;
        // Both sync (`saveTensorsNow`) and async (`stageTensors`) replace the inode atomically,
        // protecting hard-linked donors and leaving `prev.own[j]` intact if the write fails.
        const sz = try saveNamedAt(allocator, fs, stats, writer, path, part.items, &.{}, kind, s);
        if (j < prev.own.len) {
            if (mutated_existing) |m| m.* = true;
        } else {
            created_end = @max(created_end, @as(usize, j) + 1);
        }
        res.written += sz;
        try segs.append(allocator, .{ .bytes = sz, .hash = hash });
    }
    if (!defer_delete_tail and prev.own.len > n) deleteSegFilesAt(allocator, fs, writer, dir_abs, letter, n, prev.own.len);
    if (n > 0) {
        for (list.items) |*t| {
            const g = types.callGrowth(growthOf, t.key, ratio) orelse continue;
            const from: usize = @intCast(@as(u64, n) * span / g.div);
            var tail = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(tail);
            try sliceAxis(&tail, t.arr, g.axis, @intCast(from), mlx.getShape(t.arr)[g.axis], s);
            _ = mlx.mlx_array_free(t.arr);
            t.arr = tail;
            t.rows = rowsFrom(t.rows, from);
        }
    }
    res.segs = try segs.toOwnedSlice(allocator);
    return res;
}

/// Write (or delete) the entry's ONE spec sidecar from this commit's MTP snapshot.
pub fn writeSpecSidecarAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    stats: *write_stats.Stats,
    writer: ?*disk_writer.Writer,
    root: []const u8,
    seg_span: u32,
    dir_abs: []const u8,
    mtp: ?SpecCommit,
    s: mlx.mlx_stream,
    prev: SegPrev,
) !SpecSidecarResult {
    // Best-effort by contract: the callers log the failure and keep going. The
    // latch a raise plants is process-wide, so a write we already reported must
    // drop what it set — or the next decode tick fails an unrelated request.
    const had_error = mlx.errorPending();
    errdefer mlx.dropLatchedErrorUnless(had_error);
    if (mtp == null) {
        const path = try std.fmt.allocPrint(allocator, "{s}/spec.safetensors", .{dir_abs});
        defer allocator.free(path);
        // A staged copy of the old sidecar must not land after the delete.
        if (writer) |w| w.fence(path);
        fs.deleteFile(path);
        // The entry is spec-less, as before; its segments stay spare for the next commit's to keep.
        return .{ .segs = try allocator.dupe(SideSeg, prev.own), .segs_inherited = prev.own_inherited };
    }
    var list = std.ArrayList(NamedTensor).empty;
    defer freeNamedAlloc(allocator, &list);
    var res: SpecSidecarResult = .{};
    errdefer allocator.free(res.segs);
    res.mtp = try appendSpecTensorsAlloc(allocator, &list, "m", mtp.?, s);
    const ratio: u32 = if (res.mtp) |m| if (m.head) |h| @intCast(@max(h.ratio, 1)) else 1 else 1;
    var mutated_existing = false;
    const seg = writeSegmentsImpl(allocator, fs, stats, writer, root, seg_span, dir_abs, 'p', &list, if (res.mtp) |m| m.step else 0, types.wrapGrowth(specGrowth), ratio, prev, .spec, s, true, &mutated_existing) catch |err| {
        if (mutated_existing) {
            invalidateSpecFiles(allocator, fs, writer, dir_abs, prev.own.len);
            return error.SpecSidecarInvalidated;
        }
        return err;
    };
    res.segs = seg.segs;
    res.segs_inherited = seg.inherited;
    res.written = seg.written;
    errdefer if (!mutated_existing and res.segs.len > prev.own.len) {
        deleteSegFilesAt(allocator, fs, writer, dir_abs, 'p', prev.own.len, res.segs.len);
    };
    // The file is replaced before the manifest commits; equal-shaped windows share a byte
    // size, so the load re-checks base/step from here.
    const write_res: anyerror!u64 = blk: {
        var stamp_buf: [48]u8 = undefined;
        var meta: [1]MetaPair = undefined;
        var n_meta: usize = 0;
        if (res.mtp) |sm| {
            meta[0] = .{ .key = "m.pos", .value = std.fmt.bufPrint(&stamp_buf, "{d}:{d}", .{ sm.base, sm.step }) catch |err| break :blk err };
            n_meta = 1;
        }
        const path = std.fmt.allocPrint(allocator, "{s}/spec.safetensors", .{dir_abs}) catch |err| break :blk err;
        break :blk saveNamedAt(allocator, fs, stats, writer, path, list.items, meta[0..n_meta], .spec, s);
    };
    res.bytes = write_res catch |err| {
        if (mutated_existing) {
            invalidateSpecFiles(allocator, fs, writer, dir_abs, @max(prev.own.len, res.segs.len));
            return error.SpecSidecarInvalidated;
        }
        return err;
    };
    res.written += res.bytes;
    // Delete obsolete tail segments only AFTER `spec.safetensors` succeeds so a failure above leaves `keepOldSpec` intact.
    if (prev.own.len > res.segs.len) deleteSegFilesAt(allocator, fs, writer, dir_abs, 'p', res.segs.len, prev.own.len);
    return res;
}

fn invalidateSpecFiles(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, writer: ?*disk_writer.Writer, dir_abs: []const u8, seg_count: usize) void {
    if (std.fmt.allocPrint(allocator, "{s}/spec.safetensors", .{dir_abs})) |sp| {
        defer allocator.free(sp);
        if (writer) |w| w.fence(sp);
        fs.deleteFile(sp);
    } else |_| {}
    deleteSegFilesAt(allocator, fs, writer, dir_abs, 'p', 0, seg_count);
}

// ── Top-level T-independent SSM, grown-segment & ring persistence helpers ──

/// Whether `arr` of snapshot layer `li` holds rows that grow with the prompt, `span` tokens to `divs[li]` apiece.
pub fn growable(divs: []const u32, span: u32, li: usize, arr: mlx.mlx_array) bool {
    if (arr.ctx == null or li >= divs.len or divs[li] == 0 or span % divs[li] != 0) return false;
    const sh = mlx.getShape(arr);
    return sh.len == 2 and sh[0] > 0;
}

/// Row segments a point of `cp` leans on: its whole spans, none when none of its arrays grow.
pub fn pointSegments(divs: []const u32, span: u32, cp: *const trunk.SSMCheckpoint) u32 {
    if (span == 0) return 0;
    for (cp.layers, 0..) |*l, li| {
        if (growable(divs, span, li, l.conv_state) or growable(divs, span, li, l.ssm_state)) return @intCast(cp.pos / span);
    }
    return 0;
}

/// A growing array's rows: row `i` holds tokens from `i * divs[li]`.
pub fn grownRows(divs: []const u32, li: usize) vt.RowMap {
    return .{ .axis = 0, .per_row = divs[li] };
}

pub fn sliceRows(out: *mlx.mlx_array, arr: mlx.mlx_array, from: usize, to: usize, s: mlx.mlx_stream) !void {
    const sh = mlx.getShape(arr);
    try mlx.check(mlx.mlx_slice(out, arr, &[_]c_int{ @intCast(from), 0 }, 2, &[_]c_int{ @intCast(to), sh[1] }, 2, &[_]c_int{ 1, 1 }, 2, s));
}

/// Segment `j` (1-based) of an entry: the rows of tokens ((j-1)*span, j*span] of every growing array of `cp`.
pub fn writeGrownSegmentAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    stats: *write_stats.Stats,
    writer: ?*disk_writer.Writer,
    dir_rel: []const u8,
    cp: *const trunk.SSMCheckpoint,
    divs: []const u32,
    span: u32,
    j: u32,
    s: mlx.mlx_stream,
) !u64 {
    var list = std.ArrayList(NamedTensor).empty;
    defer freeNamedAlloc(allocator, &list);
    for (cp.layers, 0..) |l, li| {
        inline for (.{ "conv", "ssm" }, .{ l.conv_state, l.ssm_state }) |name, arr| {
            if (growable(divs, span, li, arr)) {
                if (@as(usize, @intCast(mlx.getShape(arr)[0])) < @as(usize, j) * span / divs[li]) return error.DiskCacheCorruptSsm;
                const from = (@as(usize, j) - 1) * span / divs[li];
                var piece = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(piece);
                try sliceRows(&piece, arr, from, @as(usize, j) * span / divs[li], s);
                const key = try std.fmt.allocPrint(allocator, "l{d}." ++ name, .{li});
                errdefer allocator.free(key);
                try list.append(allocator, .{ .key = key, .arr = piece, .rows = rowsFrom(grownRows(divs, li), from) });
            }
        }
    }
    const path = try std.fmt.allocPrint(allocator, "{s}/g{d:0>5}.safetensors", .{ dir_rel, j });
    return saveNamedAt(allocator, fs, stats, writer, path, list.items, no_meta, .ssm, s);
}

pub fn findCp(cps: []const trunk.SSMCheckpoint, pos: u32) ?*const trunk.SSMCheckpoint {
    for (cps) |*cp| if (cp.pos == pos) return cp;
    return null;
}

fn u32Pos(p: *const u32) usize {
    return p.*;
}

/// Drop candidate for `ssmTargetPositions`: never drops `keep_pos` (the point a live `PointJob` is reading) and
/// never drops the newest point when another unprotected candidate exists. Returns null when nothing can be dropped.
fn ssmDropIndex(positions: []const u32, policy: trunk.ThinPolicy, keep_pos: ?u32) ?usize {
    if (positions.len == 0) return null;
    const kp = keep_pos orelse return trunk.positionDropIndex(positions, policy);
    const pi = std.mem.indexOfScalar(u32, positions, kp) orelse return trunk.positionDropIndex(positions, policy);
    if (positions.len <= 1) return null;
    if (policy == .oldest) {
        for (0..positions.len - 1) |i| if (i != pi) return i;
        return null;
    }
    const drop = prefix_policy.spanPreservingDropIndex(u32, positions, u32Pos, policy, pi);
    return if (drop == pi) null else drop;
}

fn filterCpsUpTo(allocator: std.mem.Allocator, cps_opt: ?[]const trunk.SSMCheckpoint, limit: u32) !FilteredCps {
    const cps = cps_opt orelse return .{ .slice = null };
    var first_over: ?usize = null;
    var has_after = false;
    for (cps, 0..) |cp, i| {
        if (cp.pos > limit) {
            if (first_over == null) first_over = i;
        } else if (first_over != null) {
            has_after = true;
        }
    }
    const cut = first_over orelse return .{ .slice = cps };
    if (!has_after) return .{ .slice = cps[0..cut] };
    var out = std.ArrayList(trunk.SSMCheckpoint).empty;
    errdefer out.deinit(allocator);
    for (cps) |cp| if (cp.pos <= limit) try out.append(allocator, cp);
    const owned = try out.toOwnedSlice(allocator);
    return .{ .slice = owned, .owned = owned };
}

fn hasUsableFullCheckpoint(cps_opt: ?[]const trunk.SSMCheckpoint, limit: u32) bool {
    const cps = cps_opt orelse return false;
    for (cps) |*cp| {
        if (!cp.lean and !cp.isReleased() and cp.pos > 0 and cp.pos <= limit) return true;
    }
    return false;
}

/// `cps` without its lean points: their rows live on a newer RAM checkpoint, so they have no file to write.
fn filterLean(allocator: std.mem.Allocator, cps_opt: ?[]const trunk.SSMCheckpoint) !FilteredCps {
    const cps = cps_opt orelse return .{ .slice = null };
    var lean: usize = 0;
    for (cps) |cp| lean += @intFromBool(cp.lean);
    if (lean == 0) return .{ .slice = cps };
    if (lean == cps.len) return .{ .slice = null };
    const owned = try allocator.alloc(trunk.SSMCheckpoint, cps.len - lean);
    var n: usize = 0;
    for (cps) |cp| if (!cp.lean) {
        owned[n] = cp;
        n += 1;
    };
    return .{ .slice = owned, .owned = owned };
}

pub fn ringFileBytes(src: RingSource) u64 {
    var n: u64 = FILE_OVERHEAD_BYTES;
    for (src.entries) |*e| {
        if (!e.initialized or !e.ringed) continue;
        for (layerArrays(e)) |a| {
            const rb = rowBytes(a);
            if (rb > 0) n += rb * src.rows + TENSOR_OVERHEAD_BYTES;
        }
    }
    return n;
}

/// Rows every ringed layer of `entries` can give a restore point at `pos`: window + backoff at
/// most, at least the window (or every row from 0). Null when one cannot, or none rings.
pub fn ringRowsAt(entries: []const trunk.KVCacheEntry, pos: usize, window: u32) ?u32 {
    const want: usize = @as(usize, window) + prefix_policy.SWA_RING_CHECKPOINT_BACKOFF;
    var rows: ?usize = null;
    for (entries) |*e| {
        if (!e.initialized or !e.ringed) continue;
        if (pos < e.base or pos > e.base + e.offset) return null;
        const n = @min(pos - e.base, want);
        if (n < @min(pos, @as(usize, window))) return null;
        rows = @min(rows orelse n, n);
    }
    return if (rows) |r| @intCast(r) else null;
}

pub fn ringSourceAt(srcs: []const RingSource, pos: u32) ?RingSource {
    for (srcs) |src| if (src.pos == pos) return src;
    return null;
}

/// The cache's own ring at the persisted length, then each checkpoint at its `step`; a
/// restore below `MIN_DISK_ADVANTAGE_TOKENS` never beats the RAM tier. Caller frees.
pub fn ringSourcesAlloc(allocator: std.mem.Allocator, kv_entries: []const trunk.KVCacheEntry, kv_target: u32, ring: RingCommit) ![]RingSource {
    var out = std.ArrayList(RingSource).empty;
    errdefer out.deinit(allocator);
    if (kv_target >= MIN_DISK_ADVANTAGE_TOKENS) {
        if (ringRowsAt(kv_entries, kv_target, ring.window)) |rows|
            try out.append(allocator, .{ .pos = kv_target, .rows = rows, .entries = kv_entries });
    }
    for (ring.cps) |*cp| {
        if (cp.step < MIN_DISK_ADVANTAGE_TOKENS or cp.step > kv_target) continue;
        const pos: u32 = @intCast(cp.step);
        if (ringSourceAt(out.items, pos) != null) continue;
        const rows = ringRowsAt(cp.entries, pos, ring.window) orelse continue;
        try out.append(allocator, .{ .pos = pos, .rows = rows, .entries = cp.entries });
    }
    return out.toOwnedSlice(allocator);
}

/// Thin ascending `positions` in place to `RING_DISK_MAX_PER_ENTRY` the way the RAM entry
/// thins its ring checkpoints: the lowest (a shared preamble) and the newest stay.
pub fn thinRingPositions(positions: []u32) []u32 {
    var n = positions.len;
    while (n > RING_DISK_MAX_PER_ENTRY) : (n -= 1) {
        const k = trunk.positionDropIndex(positions[0..n], .min_span_recency);
        for (k..n - 1) |i| positions[i] = positions[i + 1];
    }
    return positions[0..n];
}

/// The positions an entry holding `old` keeps after a commit offering `srcs`, ascending (`thinRingPositions`). Caller frees.
pub fn ringTargetPositionsAlloc(allocator: std.mem.Allocator, old: []const RingFile, srcs: []const RingSource) ![]u32 {
    var set = std.ArrayList(u32).empty;
    defer set.deinit(allocator);
    for (old) |r| try set.append(allocator, r.pos);
    for (srcs) |src| {
        if (std.mem.indexOfScalar(u32, set.items, src.pos) == null) try set.append(allocator, src.pos);
    }
    std.mem.sortUnstable(u32, set.items, {}, std.sort.asc(u32));
    return allocator.dupe(u32, thinRingPositions(set.items));
}

/// Would `srcs` add or drop a ring file of `e`? False on alloc failure (a harmless no-op).
pub fn ringWorkPendingAlloc(allocator: std.mem.Allocator, e: *const IndexEntry, srcs: []const RingSource) bool {
    if (srcs.len == 0) return false;
    const target = ringTargetPositionsAlloc(allocator, e.rings, srcs) catch return false;
    defer allocator.free(target);
    if (target.len != e.rings.len) return true;
    for (target, e.rings) |pos, r| {
        if (pos != r.pos) return true;
    }
    return false;
}

pub fn ringsEqual(a: []const RingFile, b: []const RingFile) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x.pos != y.pos) return false;
    }
    return true;
}

/// Write (or, under SSD-first, stage) the ringed layers' rows `[pos - rows, pos)` of `src`
/// as `r{pos:0>7}.safetensors`; every other layer is in the chunks.
pub fn writeRingFileAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    stats: *write_stats.Stats,
    writer: ?*disk_writer.Writer,
    dir_rel: []const u8,
    src: RingSource,
    config: kv_quant.KVQuantConfig,
    s: mlx.mlx_stream,
) !u64 {
    var list = std.ArrayList(NamedTensor).empty;
    defer freeNamedAlloc(allocator, &list);
    for (src.entries, 0..) |*entry, li| {
        if (!entry.initialized or !entry.ringed) continue;
        const hi: u32 = @intCast(src.pos - entry.base);
        try appendLayerSlicesAlloc(allocator, &list, li, entry, config, hi - src.rows, hi, s);
    }
    for (list.items) |*t| t.rows = .{ .axis = 2, .pos0 = src.pos - src.rows };
    var lc_buf: [24]u8 = undefined;
    const lc = try std.fmt.bufPrint(&lc_buf, "{d}", .{src.entries.len});
    const path = try std.fmt.allocPrint(allocator, "{s}/r{d:0>7}.safetensors", .{ dir_rel, src.pos });
    return saveNamedAt(allocator, fs, stats, writer, path, list.items, &.{.{ .key = "layers", .value = lc }}, .ring, s);
}

pub fn deleteRingFileAt(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, writer: ?*disk_writer.Writer, root: []const u8, id: u64, pos: u32) void {
    const path = std.fmt.allocPrint(allocator, "{s}/e{d}/r{d:0>7}.safetensors", .{ root, id, pos }) catch return;
    defer allocator.free(path);
    if (writer) |w| w.fence(path);
    fs.deleteFile(path);
}

/// Write the ring files `srcs` adds and return the entry's resulting set (owned).
pub fn persistRingsAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    stats: *write_stats.Stats,
    writer: ?*disk_writer.Writer,
    dir_rel: []const u8,
    config: kv_quant.KVQuantConfig,
    old: []const RingFile,
    srcs: []const RingSource,
    written_bytes: *u64,
    s: mlx.mlx_stream,
) ![]RingFile {
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    const target = try ringTargetPositionsAlloc(allocator, old, srcs);
    defer allocator.free(target);
    const out = try allocator.alloc(RingFile, target.len);
    errdefer allocator.free(out);
    for (target, out) |pos, *o| {
        o.* = for (old) |r| {
            if (r.pos == pos) break r;
        } else blk: {
            const src = ringSourceAt(srcs, pos).?;
            const bytes = try writeRingFileAt(allocator, fs, stats, writer, dir_rel, src, config, s);
            written_bytes.* += bytes;
            break :blk .{ .pos = pos, .rows = src.rows, .bytes = bytes };
        };
    }
    return out;
}

// ── Top-level T-independent held-point classification & donor-sharing helpers ──

fn hasEntryIn(entries: []const IndexEntry, id: u64) bool {
    for (entries) |*e| if (e.id == id) return true;
    return false;
}

/// Classifies a held point `h` against a commit for `(id, tokens, has_tools, config, media)`.
pub fn heldMatchForEntries(
    entries: []const IndexEntry,
    h: HeldPoint,
    id: u64,
    tokens: []const u32,
    has_tools: bool,
    config: kv_quant.KVQuantConfig,
    media: CommitMedia,
) HeldMatch {
    _ = has_tools;
    if (h.id == id) return .extended;
    const e = for (entries) |*e| {
        if (e.id == h.id) break e;
    } else return .orphan;
    if (!std.meta.eql(e.quant, config)) return .none;
    const share = commitShares(e, media);
    if (h.pos <= share and h.pos <= e.tokens.len and h.pos <= tokens.len and std.mem.eql(u32, e.tokens[0..h.pos], tokens[0..h.pos])) {
        return .extended;
    }
    return .none;
}

/// True when committing `(id, tokens, has_tools, config, media)` genuinely diverged from `h`'s
/// entry before `h.pos`, rather than being a shorter non-diverged prefix of `h`'s entry.
pub fn heldDivergedFromEntries(
    entries: []const IndexEntry,
    h: HeldPoint,
    id: u64,
    tokens: []const u32,
    has_tools: bool,
    config: kv_quant.KVQuantConfig,
    media: CommitMedia,
) bool {
    _ = has_tools;
    if (h.id == id) return false;
    const e = for (entries) |*e| {
        if (e.id == h.id) break e;
    } else return false;
    if (!std.meta.eql(e.quant, config)) return false;
    return prefix_policy.heldTipDiverged(e.tokens, tokens, h.pos, commitShares(e, media));
}

/// Entry `id`'s tokens extend held point `h`'s entry through `h.pos` (or `h` is `id`'s own).
pub fn heldExtendedByEntries(entries: []const IndexEntry, h: HeldPoint, id: u64, tokens: []const u32) bool {
    if (h.id == id) return true;
    const e = for (entries) |*e| {
        if (e.id == h.id) break e;
    } else return true; // its entry is gone: nothing restores it
    return h.pos <= e.tokens.len and h.pos <= tokens.len and std.mem.eql(u32, e.tokens[0..h.pos], tokens[0..h.pos]);
}

/// Picks the oldest spare, then the oldest non-spare, held point belonging to an already-installed entry
/// other than `exclude_id` (skipping any point protected by `restoring`).
fn pickHeldFlushVictimIn(entries: []const IndexEntry, held: []const HeldPoint, restoring: ?PointKey, exclude_id: u64) ?usize {
    for (held, 0..) |h, i| {
        if (restoring) |r| if (r.id == h.id and r.pos == h.pos) continue;
        if (h.id != exclude_id and h.spare and hasEntryIn(entries, h.id)) return i;
    }
    for (held, 0..) |h, i| {
        if (restoring) |r| if (r.id == h.id and r.pos == h.pos) continue;
        if (h.id != exclude_id and hasEntryIn(entries, h.id)) return i;
    }
    return null;
}

/// The resident entry whose leading chunk files a new entry for `tokens` may hard-link.
pub fn chunkShareDonorIn(
    entries: []const IndexEntry,
    chunk_tokens: u32,
    tokens: []const u32,
    kv_target: u32,
    has_tools: bool,
    config: kv_quant.KVQuantConfig,
    media: CommitMedia,
    chain: []const prefix_policy.MediaSpan,
    skip: ?usize,
) ?ChunkDonor {
    _ = has_tools;
    var best: ?ChunkDonor = null;
    for (entries, 0..) |*e, i| {
        if (e.poisoned or i == skip) continue; // never inherit from a dead entry
        if (!std.meta.eql(e.quant, config)) continue;
        const common: u32 = @min(@as(u32, @intCast(commonPrefixLen(e.tokens, tokens))), commitSharesWithChain(e, media, chain));
        const shared = @min(common, kv_target, e.kv_len);
        const whole: u32 = shared / chunk_tokens;
        const usable: u32 = @min(whole, @as(u32, @intCast(e.chunk_bytes.len)));
        if (usable == 0) continue;
        if (best == null or usable > best.?.chunks) best = .{ .idx = i, .id = e.id, .chunks = usable, .shared = common };
    }
    return best;
}

/// The resident entry holding the most row segments a new entry for `tokens` may link.
pub fn segmentDonorIn(
    entries: []const IndexEntry,
    g: GrownSpec,
    rows_base: u32,
    tokens: []const u32,
    kv_target: u32,
    has_tools: bool,
    config: kv_quant.KVQuantConfig,
    media: CommitMedia,
    chain: []const prefix_policy.MediaSpan,
) ?ChunkDonor {
    _ = has_tools;
    var best: ?ChunkDonor = null;
    for (entries, 0..) |*e, i| {
        if (e.poisoned or !std.meta.eql(e.quant, config) or e.grown_span != g.span) continue;
        const common: u32 = @min(@min(@as(u32, @intCast(commonPrefixLen(e.tokens, tokens))), commitSharesWithChain(e, media, chain)), rows_base);
        const usable: u32 = @min(@as(u32, @intCast(e.grown.len)), @min(common, kv_target) / g.span);
        if (usable == 0) continue;
        if (best == null or usable > best.?.chunks) best = .{ .idx = i, .id = e.id, .chunks = usable, .shared = common };
    }
    return best;
}

/// The entry a commit's rows were restored from, as a donor of the whole row segments below those rows.
pub fn restoredSegmentSourceIn(
    entries: []const IndexEntry,
    g: GrownSpec,
    rows_base: u32,
    r: RestoredRows,
    tokens: []const u32,
    kv_target: u32,
    config: kv_quant.KVQuantConfig,
) ?ChunkDonor {
    for (entries, 0..) |*e, i| {
        if (e.id != r.id) continue;
        if (e.poisoned or !std.meta.eql(e.quant, config) or e.grown_span != g.span) return null;
        const rows: u32 = @intCast(@min(@min(@min(r.rows, rows_base), kv_target), @min(e.kv_len, commonPrefixLen(e.tokens, tokens))));
        const usable: u32 = @min(rows / g.span, @as(u32, @intCast(e.grown.len)));
        if (usable == 0) return null;
        return .{ .idx = i, .id = e.id, .chunks = usable, .shared = rows };
    }
    return null;
}

/// The entry a commit's rows were restored from, as a donor of the whole chunks below those rows.
pub fn restoredSourceIn(
    entries: []const IndexEntry,
    chunk_tokens: u32,
    r: RestoredRows,
    tokens: []const u32,
    kv_target: u32,
    config: kv_quant.KVQuantConfig,
) ?ChunkDonor {
    for (entries, 0..) |*e, i| {
        if (e.id != r.id) continue;
        if (e.poisoned or !std.meta.eql(e.quant, config)) return null;
        const rows: u32 = @intCast(@min(@min(r.rows, kv_target), @min(e.kv_len, commonPrefixLen(e.tokens, tokens))));
        const whole: u32 = @min(rows / chunk_tokens, @as(u32, @intCast(e.chunk_bytes.len)));
        return .{ .idx = i, .id = e.id, .chunks = whole, .shared = rows };
    }
    return null;
}

/// Has a chunk file landed: final name, recorded size, and no write to it queued or in flight?
pub fn chunkLandedAt(fs: *const kv_disk_fs.Fs, writer: ?*disk_writer.Writer, abs_path: []const u8, want_size: u64) bool {
    const st = fs.stat(abs_path) orelse return false;
    if (st.size != want_size) return false;
    if (writer) |w| {
        if (w.isPending(abs_path)) return false;
    }
    return true;
}

pub fn unlinkChunkRangeAt(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, root: []const u8, id: u64, from: u32, to: u32) void {
    _ = unlinkChunkRangeCountFreedAt(allocator, fs, root, id, from, to);
}

pub fn unlinkChunkRangeCountFreedAt(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, root: []const u8, id: u64, from: u32, to: u32) u64 {
    var freed: u64 = 0;
    var i: u32 = from;
    while (i < to) : (i += 1) {
        const path = std.fmt.allocPrint(allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ root, id, i }) catch continue;
        defer allocator.free(path);
        const st = fs.stat(path);
        if (fs.deleteFileChecked(path)) {
            if (st) |s| if (s.nlink <= 1) {
                freed +|= s.size;
            };
        }
    }
    return freed;
}

pub fn unlinkSegmentAt(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, root: []const u8, id: u64, j: u32) void {
    const path = std.fmt.allocPrint(allocator, "{s}/e{d}/g{d:0>5}.safetensors", .{ root, id, j }) catch return;
    defer allocator.free(path);
    fs.deleteFile(path);
}

/// Hard-link the donor's landed chunk files `[from, d.chunks)` into `e<id>/`; returns how many.
pub fn linkInheritedChunksAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    writer: ?*disk_writer.Writer,
    root: []const u8,
    entries: []const IndexEntry,
    d: ChunkDonor,
    id: u64,
    from: u32,
    chunk_sizes: *std.ArrayList(u64),
) !u32 {
    const donor_cb = entries[d.idx].chunk_bytes;
    var linked: u32 = 0;
    errdefer {
        unlinkChunkRangeAt(allocator, fs, root, id, from, from + linked);
        chunk_sizes.shrinkRetainingCapacity(from);
    }
    var i: u32 = from;
    while (i < d.chunks) : (i += 1) {
        const old_abs = try std.fmt.allocPrint(allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ root, d.id, i });
        defer allocator.free(old_abs);
        if (!chunkLandedAt(fs, writer, old_abs, donor_cb[i])) break;
        const new_abs = try std.fmt.allocPrint(allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ root, id, i });
        defer allocator.free(new_abs);
        fs.hardLink(old_abs, new_abs) catch |err| {
            log.warn("  [disk-cache] chunk share: link e{d}/c{d} -> e{d} failed: {s} — writing the chunks instead\n", .{ d.id, i, id, @errorName(err) });
            return error.ChunkShareLinkFailed;
        };
        linked += 1;
        try chunk_sizes.append(allocator, donor_cb[i]);
    }
    if (linked == 0) return 0;
    var mb: f64 = 0;
    for (donor_cb[from..][0..linked]) |b| mb += @as(f64, @floatFromInt(b));
    mb /= 1024.0 * 1024.0;
    log.info("  [disk-cache] chunk share: e{d} inherits {d} chunks ({d:.1} MB) from e{d} by hard link\n", .{ id, linked, mb, d.id });
    return linked;
}

/// Hard-link the donor's landed row segments `(from, limit]` into `e<id>/`.
pub fn linkInheritedSegmentsAt(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    writer: ?*disk_writer.Writer,
    root: []const u8,
    entries: []const IndexEntry,
    g: GrownSpec,
    d: ChunkDonor,
    id: u64,
    cps: ?[]const trunk.SSMCheckpoint,
    kv_target: u32,
    from: u32,
    out: *std.ArrayList(u64),
) !void {
    const donor = &entries[d.idx];
    if (donor.grown_span != g.span) return;
    var lean: u32 = 0;
    for (cps orelse return) |*cp| {
        if (cp.isReleased() or cp.pos > kv_target) continue;
        lean = @max(lean, pointSegments(g.divs, g.span, cp));
    }
    const limit = @min(@min(lean, @as(u32, @intCast(donor.grown.len))), @min(d.shared, kv_target) / g.span);
    if (limit <= from) return;
    var linked: u32 = 0;
    errdefer {
        var j: u32 = from + 1;
        while (j <= from + linked) : (j += 1) unlinkSegmentAt(allocator, fs, root, id, j);
        out.shrinkRetainingCapacity(from);
    }
    var j: u32 = from + 1;
    while (j <= limit) : (j += 1) {
        const old_abs = try std.fmt.allocPrint(allocator, "{s}/e{d}/g{d:0>5}.safetensors", .{ root, d.id, j });
        defer allocator.free(old_abs);
        if (!chunkLandedAt(fs, writer, old_abs, donor.grown[j - 1])) break;
        const new_abs = try std.fmt.allocPrint(allocator, "{s}/e{d}/g{d:0>5}.safetensors", .{ root, id, j });
        defer allocator.free(new_abs);
        try fs.hardLink(old_abs, new_abs);
        linked += 1;
        try out.append(allocator, donor.grown[j - 1]);
    }
    if (out.items.len > from) log.info("  [disk-cache] segment share: e{d} inherits {d} row segments from e{d} by hard link\n", .{ id, out.items.len - from, d.id });
}

fn validateHooks(comptime DiskTier: type, comptime prefix_arch: type) void {
    const required_fields = .{
        "allocator",
        "io",
        "root",
        "max_bytes",
        "chunk_tokens",
        "max_flush_bytes",
        "ssd_first",
        "cp_thin",
        "ssm_max_per_entry",
        "grown",
        "points_hold_state",
        "ssm_budget",
        "ssm_budget_drops",
        "point_bytes_written",
        "hold_stride",
        "restoring",
        "held",
        "held_bytes",
        "held_cap",
        "held_slack",
        "seg_span",
        "last_persist_bytes",
        "rows_base",
        "landed",
        "stats",
        "writer",
        "store_declined",
        "entries",
        "total_bytes",
        "last_store_id",
        "qsa_history_required",
        "fs",
    };
    inline for (required_fields) |field| {
        if (!@hasField(DiskTier, field)) {
            @compileError("kv_disk_persist.Ops: DiskTier missing required field '" ++ field ++ "'");
        }
    }
    if (!@hasDecl(prefix_arch, "aux")) @compileError("kv_disk_persist.Ops: prefix_arch missing required decl 'aux'");
    if (!@hasDecl(prefix_arch, "disk")) @compileError("kv_disk_persist.Ops: prefix_arch missing required decl 'disk'");
    inline for (.{ "snapshotHasQsaHistory", "snapshotHasLoopExtraKv", "checkpointHasQsaPooled", "checkpointListHasQsaPooled" }) |hook| {
        if (!@hasDecl(prefix_arch.aux, hook)) {
            @compileError("kv_disk_persist.Ops: prefix_arch.aux missing required decl '" ++ hook ++ "'");
        }
    }
    inline for (.{ "linkInheritedQsa", "persistQsaHistory", "newestQsaCheckpoint", "qsaHistoryRowsOf" }) |hook| {
        if (!@hasDecl(prefix_arch.disk, hook)) {
            @compileError("kv_disk_persist.Ops: prefix_arch.disk missing required decl '" ++ hook ++ "'");
        }
    }
}

pub fn Ops(comptime DiskTier: type, comptime prefix_arch: type, comptime chunkShareEnabled: fn () bool) type {
    const index = kv_disk_index.Ops(DiskTier);
    return struct {
        comptime {
            validateHooks(DiskTier, prefix_arch);
        }

        // ── Re-exported top-level T-independent types, constants & pure helpers ──
        pub const CommitParams = mod.CommitParams;
        pub const CommitOpts = mod.CommitOpts;
        pub const PointStorage = mod.PointStorage;
        pub const SpecSidecarResult = mod.SpecSidecarResult;
        pub const specWorkPending = mod.specWorkPending;
        pub const SegPrev = mod.SegPrev;
        pub const SegResult = mod.SegResult;
        pub const rowsFrom = mod.rowsFrom;
        pub const NamedTensor = mod.NamedTensor;
        pub const TensorViews = mod.TensorViews;
        pub const MetaPair = mod.MetaPair;
        pub const no_meta = mod.no_meta;
        pub const dataLen = mod.dataLen;
        pub const SsmPersistResult = mod.SsmPersistResult;
        pub const growable = mod.growable;
        pub const pointSegments = mod.pointSegments;
        pub const grownRows = mod.grownRows;
        pub const sliceRows = mod.sliceRows;
        pub const findCp = mod.findCp;
        pub const RingSource = mod.RingSource;
        pub const ringFileBytes = mod.ringFileBytes;
        pub const ringRowsAt = mod.ringRowsAt;
        pub const ringSourceAt = mod.ringSourceAt;
        pub const thinRingPositions = mod.thinRingPositions;
        pub const ringsEqual = mod.ringsEqual;

        // ── Commit ──

        pub fn appendCommit(
            self: *DiskTier,
            kv_entries: []const trunk.KVCacheEntry,
            step: usize,
            config: kv_quant.KVQuantConfig,
            tokens: []const u32,
            has_tools: bool,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            s: mlx.mlx_stream,
        ) !PersistOutcome {
            return appendCommitWith(self, .{
                .kv_entries = kv_entries,
                .step = step,
                .config = config,
                .tokens = tokens,
                .has_tools = has_tools,
                .ssm_checkpoints = ssm_checkpoints,
            }, s, .{});
        }

        /// The one commit entry point; the positional wrappers above and below forward to it.
        pub fn appendCommitWith(self: *DiskTier, p: mod.CommitParams, s: mlx.mlx_stream, opts: mod.CommitOpts) !PersistOutcome {
            // The rows the request took as they stood: a stored entry's (`restored`), or a live state's rolled back
            // (`rows_base`, which a live record's write names). Take the deeper of the two so a seat that restored from SSD
            // on an earlier turn and then rolled back further in place still prunes superseded off-grid points up to `rows_base`.
            const base = if (self.rows_base != std.math.maxInt(u32)) self.rows_base else 0;
            self.landed = @max(if (p.restored) |r| r.rows else 0, base);
            defer self.landed = 0;
            if (opts.flush_bound) |bound| return appendCommitWithSpecBounded(self, p, s, bound);
            return appendCommitPieces(self, p, s, opts.whole or self.writer != null);
        }

        pub fn appendCommitBounded(
            self: *DiskTier,
            kv_entries: []const trunk.KVCacheEntry,
            step: usize,
            config: kv_quant.KVQuantConfig,
            tokens: []const u32,
            has_tools: bool,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            s: mlx.mlx_stream,
            flush_bound: u64,
        ) !PersistOutcome {
            return appendCommitWith(self, .{
                .kv_entries = kv_entries,
                .step = step,
                .config = config,
                .tokens = tokens,
                .has_tools = has_tools,
                .ssm_checkpoints = ssm_checkpoints,
            }, s, .{ .flush_bound = flush_bound });
        }

        pub fn appendCommitWithSpec(
            self: *DiskTier,
            kv_entries: []const trunk.KVCacheEntry,
            step: usize,
            config: kv_quant.KVQuantConfig,
            tokens: []const u32,
            has_tools: bool,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            mtp_snap: ?SpecCommit,
            s: mlx.mlx_stream,
        ) !PersistOutcome {
            return appendCommitWith(self, .{
                .kv_entries = kv_entries,
                .step = step,
                .config = config,
                .tokens = tokens,
                .has_tools = has_tools,
                .ssm_checkpoints = ssm_checkpoints,
                .mtp_snap = mtp_snap,
            }, s, .{});
        }

        pub fn appendCommitWithRing(
            self: *DiskTier,
            kv_entries: []const trunk.KVCacheEntry,
            step: usize,
            config: kv_quant.KVQuantConfig,
            tokens: []const u32,
            has_tools: bool,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            mtp_snap: ?SpecCommit,
            ring: ?RingCommit,
            s: mlx.mlx_stream,
        ) !PersistOutcome {
            return appendCommitWith(self, .{
                .kv_entries = kv_entries,
                .step = step,
                .config = config,
                .tokens = tokens,
                .has_tools = has_tools,
                .ssm_checkpoints = ssm_checkpoints,
                .mtp_snap = mtp_snap,
                .ring = ring,
            }, s, .{});
        }

        pub fn appendCommitWhole(
            self: *DiskTier,
            kv_entries: []const trunk.KVCacheEntry,
            step: usize,
            config: kv_quant.KVQuantConfig,
            tokens: []const u32,
            has_tools: bool,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            mtp_snap: ?SpecCommit,
            ring: ?RingCommit,
            s: mlx.mlx_stream,
        ) !PersistOutcome {
            return appendCommitWith(self, .{
                .kv_entries = kv_entries,
                .step = step,
                .config = config,
                .tokens = tokens,
                .has_tools = has_tools,
                .ssm_checkpoints = ssm_checkpoints,
                .mtp_snap = mtp_snap,
                .ring = ring,
            }, s, .{ .whole = true });
        }

        pub fn appendCommitPieces(self: *DiskTier, p: mod.CommitParams, s: mlx.mlx_stream, whole: bool) !PersistOutcome {
            var out = try appendCommitWithSpecBounded(self, p, s, self.max_flush_bytes);
            if (!whole) return out;
            const first = self.last_store_id orelse return out;
            var pieces: usize = 1;
            while (out == .partial and pieces < disk_placement.MAX_FLUSH_PIECES) : (pieces += 1) {
                if (index.entryPoisoned(self, first)) break;
                const before = storeProgress(self, first) orelse break;
                out = try appendCommitWithSpecBounded(self, p, s, self.max_flush_bytes);
                // A piece that landed nothing, or an entry the budget evicted, ends the flush.
                if (self.last_store_id != first) break;
                const after = storeProgress(self, first) orelse break;
                if (std.meta.eql(before, after)) break;
            }
            return out;
        }

        pub fn storeProgress(self: *const DiskTier, id: u64) ?[3]usize {
            return storeProgressIn(self.entries.items, id);
        }

        pub fn budgetTarget(self: *const DiskTier, kv_entries: []const trunk.KVCacheEntry, kv_target: u32, cps: ?[]const trunk.SSMCheckpoint, ring_srcs: []const mod.RingSource, spec_bytes: u64) ?u32 {
            return budgetTargetFor(self.max_bytes, self.ssm_budget, self.chunk_tokens, self.ssm_max_per_entry, self.grown, self.hold_stride, heldCap(self), kv_entries, kv_target, cps, ring_srcs, spec_bytes);
        }

        pub fn pointBudget(self: *const DiskTier, kv_entries: []const trunk.KVCacheEntry, kv_target: u32, cps_opt: ?[]const trunk.SSMCheckpoint, ring_srcs: []const mod.RingSource, spec_bytes: u64) u64 {
            return pointBudgetFor(self.max_bytes, self.chunk_tokens, self.ssm_max_per_entry, self.grown, self.hold_stride, heldCap(self), kv_entries, kv_target, cps_opt, ring_srcs, spec_bytes);
        }

        pub fn pointStorage(self: *const DiskTier, pos: u32) mod.PointStorage {
            return pointStorageFor(self.grown != null, self.hold_stride, heldCap(self), pos);
        }

        pub fn pointVolumeBytes(self: *const DiskTier, cp: *const trunk.SSMCheckpoint) u64 {
            return pointVolumeBytesFor(self.grown, self.hold_stride, heldCap(self), cp);
        }

        pub fn pointFileBytes(self: *const DiskTier, cp: *const trunk.SSMCheckpoint) u64 {
            return pointFileBytesFor(self.grown, cp);
        }

        pub fn entryBytesAt(self: *const DiskTier, kv_entries: []const trunk.KVCacheEntry, p: u32, cps: ?[]const trunk.SSMCheckpoint, ring_srcs: []const mod.RingSource, extra: u64) u64 {
            return entryBytesAtFor(self.chunk_tokens, self.ssm_max_per_entry, self.grown, self.hold_stride, heldCap(self), kv_entries, p, cps, ring_srcs, extra);
        }

        pub fn appendCommitWithSpecBounded(self: *DiskTier, p: mod.CommitParams, s: mlx.mlx_stream, flush_bound: u64) !PersistOutcome {
            const kv_entries = p.kv_entries;
            const step = p.step;
            const config = p.config;
            const all_tokens = p.tokens;
            const has_tools = p.has_tools;
            const full_cps = try filterLean(self.allocator, p.ssm_checkpoints);
            defer full_cps.deinit(self.allocator);
            var ssm_checkpoints = full_cps.slice;
            const ring = p.ring;
            var media: CommitMedia = .{ .key = p.vision_key, .start = p.media_start };
            var tokens = all_tokens;
            var mtp_snap = p.mtp_snap;
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            self.last_store_id = null;
            const waited_before: u64 = if (self.writer) |w| w.waitedNs() else 0;
            // Anything the writer lost since the last commit is attributed before the index is read.
            _ = index.harvestWriteFailures(self);
            index.dropPoisonedEntries(self);
            // If a worker thread dropped the last pin or background writes drained while enforcement was deferred,
            // retry now on the owner thread (`DiskRestoreLedger.last_owner_retry`).
            if (self.budget_deferred) {
                const worker_released = self.kvp_pins.worker_unpinned.swap(false, .acq_rel);
                const writes_drained = self.entries.items.len == 1 and !index.entryWritesPending(self, self.entries.items[0].id);
                if (worker_released or writes_drained) index.enforceBudget(self);
            }

            // An arch whose points hold its whole state persists them over its tokens with no KV rows (`points_hold_state`).
            const state_only = self.points_hold_state and !anyInitialized(kv_entries) and ssm_checkpoints != null and ssm_checkpoints.?.len > 0;
            const kv_target_u: usize = if (state_only) @min(step, tokens.len) else persistTargetLen(kv_entries, step, tokens.len);
            if (kv_target_u < MIN_PERSIST_TOKENS) return .skipped;
            var kv_target: u32 = @intCast(kv_target_u);
            var ringed = false;
            for (kv_entries) |*entry| {
                if (!entry.initialized) continue;
                if (entry.ringed) {
                    ringed = true;
                    continue;
                }
                if (entry.offset < kv_target_u) {
                    log.debug("  [disk-cache] skip: layer offset {d} < kv_len {d}\n", .{ entry.offset, kv_target_u });
                    return .skipped;
                }
                const shape = mlx.getShape(entry.keys.array);
                if (shape.len != 4 or shape[0] != 1) {
                    log.debug("  [disk-cache] skip: non-B1 cache shape\n", .{});
                    return .skipped;
                }
            }

            var ring_srcs: []const mod.RingSource = if (ringed) blk: {
                const rc = ring orelse return .skipped;
                break :blk try ringSources(self, kv_entries, kv_target, rc);
            } else &.{};
            defer self.allocator.free(ring_srcs);
            if (ringed and ring_srcs.len == 0) {
                log.debug("  [disk-cache] skip: no ring restore point at or below {d}\n", .{kv_target});
                return .skipped;
            }

            const spec_bytes = specFileBytes(mtp_snap);
            self.ssm_budget = pointBudget(self, kv_entries, kv_target, ssm_checkpoints, ring_srcs, spec_bytes);

            var target = selectStoreTargetWithQsa(self, tokens, kv_target, has_tools, config, media, ssm_checkpoints, ssm_checkpoints, mtp_snap, ring_srcs);
            if (target.superseded) return .persisted;
            if (self.ssd_first and index.refreshDiskBudgetIfDue(self)) {
                self.ssm_budget = pointBudget(self, kv_entries, kv_target, ssm_checkpoints, ring_srcs, spec_bytes);
                target = selectStoreTargetWithQsa(self, tokens, kv_target, has_tools, config, media, ssm_checkpoints, ssm_checkpoints, mtp_snap, ring_srcs);
                if (target.superseded) return .persisted;
            }
            const fit = budgetTarget(self, kv_entries, kv_target, ssm_checkpoints, ring_srcs, spec_bytes) orelse {
                log.info("  [disk-cache] skip: no restore point of {d} tokens fits the {d:.1} MB budget\n", .{ kv_target, mib(self.max_bytes) });
                return .skipped;
            };
            var filtered_cps: FilteredCps = .{ .slice = ssm_checkpoints };
            defer filtered_cps.deinit(self.allocator);
            var qsa_pooled_stripped = false;
            if (fit < kv_target) {
                log.info("  [disk-cache] {d}-token record over the {d:.1} MB budget: persisting {d} tokens\n", .{ kv_target, mib(self.max_bytes), fit });
                const had_qsa_pooled = if (ssm_checkpoints) |orig| prefix_arch.aux.checkpointListHasQsaPooled(orig) else false;
                kv_target = fit;
                tokens = all_tokens[0..fit];
                const cut_media = prefix_policy.truncatedMediaKey(p.media_chain, media.key, if (media.start) |ms| @as(usize, ms) else null, fit);
                media = .{ .key = cut_media.key, .start = cut_media.start };
                mtp_snap = null;
                filtered_cps = try filterCpsUpTo(self.allocator, ssm_checkpoints, kv_target);
                qsa_pooled_stripped = had_qsa_pooled and (filtered_cps.slice == null or !prefix_arch.aux.checkpointListHasQsaPooled(filtered_cps.slice.?));
                ssm_checkpoints = filtered_cps.slice;
                if (ringed) {
                    const srcs = try ringSources(self, kv_entries, kv_target, ring.?);
                    self.allocator.free(ring_srcs);
                    ring_srcs = srcs;
                }
                const target_qsa_cps = if (qsa_pooled_stripped) null else ssm_checkpoints;
                target = selectStoreTargetWithQsa(self, tokens, kv_target, has_tools, config, media, ssm_checkpoints, target_qsa_cps, mtp_snap, ring_srcs);
                if (target.superseded) return .persisted;
            }
            const extend_idx = target.extend_idx;
            const ssm_only_idx = target.ssm_only_idx;
            if (self.store_declined) return .skipped;
            if (state_only and !hasUsableFullCheckpoint(ssm_checkpoints, kv_target)) {
                const target_has_pos = if (ssm_only_idx) |i|
                    self.entries.items[i].ssm_positions.len > 0
                else if (extend_idx) |i|
                    self.entries.items[i].ssm_positions.len > 0
                else
                    false;
                if (!target_has_pos) return .skipped;
            }
            if (ssm_only_idx) |i| return appendSsmOnlyImpl(self, i, ssm_checkpoints, qsa_pooled_stripped, mtp_snap, ring_srcs, s);

            const sw = io_util.Stopwatch.init(io_util.local(self.io));

            const id: u64 = if (extend_idx) |i| self.entries.items[i].id else try index.claimEntryId(self);
            var committed_new = false;
            errdefer if (extend_idx == null and !committed_new) {
                index.dropHeldOf(self, id);
                index.deleteEntryDir(self, id);
            };
            const dir_rel = try std.fmt.allocPrint(self.allocator, "{s}/e{d}", .{ self.root, id });
            defer self.allocator.free(dir_rel);
            try self.fs.mkdirp(dir_rel);

            const old_kv: u32 = if (extend_idx) |i| self.entries.items[i].kv_len else 0;
            const donor = if (extend_idx == null) chunkShareDonor(self, tokens, kv_target, has_tools, config, media, p.media_chain, null) else null;
            var inherited: u32 = if (extend_idx) |i| self.entries.items[i].inherited_chunks else if (donor) |d| d.chunks else 0;
            var keep: u32 = if (extend_idx != null) old_kv / self.chunk_tokens else inherited;
            const n_chunks: u32 = @intCast((@as(u64, kv_target) + self.chunk_tokens - 1) / self.chunk_tokens);

            var chunk_sizes = std.ArrayList(u64).empty;
            errdefer chunk_sizes.deinit(self.allocator);
            if (extend_idx) |i| {
                const old_cb = self.entries.items[i].chunk_bytes;
                try chunk_sizes.appendSlice(self.allocator, old_cb[0..@min(keep, old_cb.len)]);
            } else if (donor) |d| {
                const linked = linkInheritedChunks(self, d, id, 0, &chunk_sizes) catch 0;
                if (linked == 0) chunk_sizes.clearRetainingCapacity();
                inherited = linked;
                keep = linked;
            }
            const donor_linked = inherited;
            if (extend_idx == null) if (restoredSource(self, p.restored, tokens, kv_target, config)) |src| {
                if (src.chunks > inherited) {
                    inherited += linkInheritedChunks(self, src, id, inherited, &chunk_sizes) catch 0;
                    keep = inherited;
                }
            };
            var inherited_qsa = if (extend_idx) |i| self.entries.items[i].inherited_qsa else false;
            var inherited_qsa_has_pooled = if (extend_idx) |i| self.entries.items[i].qsa_has_pooled else false;
            var qsa_own: []const SideSeg = if (extend_idx) |i| self.entries.items[i].qsa_segs else &.{};
            var qsa_own_inherited: u32 = if (extend_idx) |i| self.entries.items[i].qsa_segs_inherited else 0;
            var inherited_qsa_rows: u32 = if (extend_idx) |i| self.entries.items[i].qsa_history_rows else 0;
            var inherited_qsa_bytes: u64 = if (extend_idx) |i| self.entries.items[i].qsa_history_bytes else 0;
            var unlinked_inherited_freed: u64 = 0;
            // A real check: a rewrite must never land on a link (the sync arm truncates in place).
            if (keep < inherited) {
                unlinked_inherited_freed = unlinkChunkRangeCountFreedAt(self.allocator, &self.fs, self.root, id, keep, inherited);
                log.warn("  [disk-cache] chunk share: e{d} would rewrite an inherited chunk (keep {d} < inherited {d}) — writing from {d} instead\n", .{ id, keep, inherited, keep });
                inherited = keep;
                if (chunk_sizes.items.len > keep) chunk_sizes.shrinkRetainingCapacity(keep);
            }
            if (donor) |d| {
                if (donor_linked > 0 and prefix_arch.disk.linkInheritedQsa(self, d, id)) {
                    inherited_qsa = true;
                    inherited_qsa_rows = self.entries.items[d.idx].qsa_history_rows;
                    inherited_qsa_bytes = self.entries.items[d.idx].qsa_history_bytes;
                    inherited_qsa_has_pooled = self.entries.items[d.idx].qsa_has_pooled;
                    qsa_own = self.entries.items[d.idx].qsa_segs;
                    qsa_own_inherited = @intCast(qsa_own.len);
                }
            }

            // Own copies of `old_ssm_pos`/`old_ssm_bytes`: the commit prunes held points (`unlistPoint`), which reallocates
            // an entry's `ssm_positions`/`ssm_bytes` out from under a view.
            const old_ssm_pos = if (extend_idx) |i| try self.allocator.dupe(u32, self.entries.items[i].ssm_positions) else &[_]u32{};
            defer if (extend_idx != null) self.allocator.free(old_ssm_pos);
            const old_ssm_bytes = if (extend_idx) |i| try self.allocator.dupe(u64, self.entries.items[i].ssm_bytes) else &[_]u64{};
            defer if (extend_idx != null) self.allocator.free(old_ssm_bytes);
            var written_bytes: u64 = 0;
            var linked_grown = std.ArrayList(u64).empty;
            defer linked_grown.deinit(self.allocator);
            const seg_donor = if (extend_idx == null) segmentDonor(self, tokens, kv_target, has_tools, config, media, p.media_chain) else null;
            if (seg_donor) |d| linkInheritedSegments(self, d, id, ssm_checkpoints, kv_target, 0, &linked_grown) catch |err| {
                log.warn("  [disk-cache] segment share: e{d} writes its own row segments: {s}\n", .{ id, @errorName(err) });
            };
            if (extend_idx == null) if (restoredSegmentSource(self, p.restored, tokens, kv_target, config)) |src| {
                const have: u32 = @intCast(linked_grown.items.len);
                if (src.chunks > have) linkInheritedSegments(self, src, id, ssm_checkpoints, kv_target, have, &linked_grown) catch |err| {
                    log.warn("  [disk-cache] segment share (restored): e{d} writes its own row segments: {s}\n", .{ id, @errorName(err) });
                };
            };
            const inherited_grown: u32 = if (extend_idx) |i| self.entries.items[i].inherited_grown else @intCast(linked_grown.items.len);
            const old_grown: []const u64 = if (extend_idx) |i| self.entries.items[i].grown else linked_grown.items;
            const old_span: u32 = if (extend_idx) |i| self.entries.items[i].grown_span else if (linked_grown.items.len > 0) self.grown.?.span else 0;
            var pre_held = std.ArrayList(u32).empty;
            defer pre_held.deinit(self.allocator);
            for (self.held.items) |h| {
                if (h.id == id) try pre_held.append(self.allocator, h.pos);
            }
            var held_committed = false;
            errdefer if (!held_committed) dropNewlyHeld(self, id, pre_held.items);
            var ssm_res = persistSsmCheckpoints(self, id, dir_rel, kv_target, old_ssm_pos, old_ssm_bytes, old_grown, old_span, ssm_checkpoints, &written_bytes, s, self.max_flush_bytes / 2, tokens, has_tools, config, media) catch |err| {
                return err;
            };
            errdefer ssm_res.deinit(self.allocator);
            const old_rings: []const RingFile = if (extend_idx) |i| self.entries.items[i].rings else &.{};
            const rings = try persistRings(self, id, dir_rel, config, old_rings, ring_srcs, &written_bytes, s);
            errdefer self.allocator.free(rings);

            var chunk_i: u32 = keep;
            while (chunk_i < n_chunks) : (chunk_i += 1) {
                if (written_bytes >= flush_bound and chunk_i > keep) break;
                const c0: u32 = chunk_i * self.chunk_tokens;
                const c1: u32 = @intCast(@min(@as(u64, c0) + self.chunk_tokens, kv_target));
                const csize = try writeChunkFile(self, kv_entries, config, dir_rel, chunk_i, c0, c1, s);
                written_bytes += csize;
                try chunk_sizes.append(self.allocator, csize);
            }
            const chunks_done: u32 = chunk_i;
            const chunk_complete = chunks_done == n_chunks;
            const kv_len: u32 = if (chunk_complete) kv_target else chunks_done * self.chunk_tokens;
            const prefix_rows: u32 = if (donor) |d|
                @min(d.shared, kv_len)
            else if (extend_idx) |i|
                @min(@as(u32, @intCast(self.entries.items[i].tokens.len)), kv_len)
            else
                kv_len;
            const old_tokens_len: usize = if (extend_idx) |i| self.entries.items[i].tokens.len else 0;
            const spec_work_pending: bool = if (extend_idx) |i|
                chunk_complete and mod.specWorkPending(&self.entries.items[i], mtp_snap)
            else
                false;
            const qsa_cps = if (qsa_pooled_stripped) null else ssm_checkpoints;
            const qsa_work_pending = qsaWorkPendingFor(self, qsa_cps, inherited_qsa, inherited_qsa_rows, inherited_qsa_bytes, inherited_qsa_has_pooled, prefix_rows, false);
            if (kv_len <= old_kv and tokens.len <= old_tokens_len and !spec_work_pending and !qsa_work_pending and std.mem.eql(u32, ssm_res.positions, old_ssm_pos) and mod.ringsEqual(rings, old_rings)) {
                dropNewlyHeld(self, id, pre_held.items);
                chunk_sizes.deinit(self.allocator);
                ssm_res.deinit(self.allocator);
                self.allocator.free(rings);
                return if (chunk_complete) .persisted else .partial;
            }

            inherited_qsa_rows = @min(inherited_qsa_rows, prefix_rows);
            const side_donor = donor orelse if (extend_idx) |x| chunkShareDonor(self, tokens, kv_target, has_tools, config, media, p.media_chain, x) else null;
            const qsa_prev: mod.SegPrev = .{
                .id = id,
                .own = qsa_own,
                .own_inherited = qsa_own_inherited,
                .donor_id = if (side_donor) |d| d.id else null,
                .donor = if (side_donor) |d| self.entries.items[d.idx].qsa_segs else &.{},
            };
            const old_qsa_shared_bytes: u64 = if (extend_idx != null and !inherited_qsa and inherited_qsa_bytes > 0) blk: {
                var qbuf: [std.fs.max_path_bytes]u8 = undefined;
                const qpath = std.fmt.bufPrint(&qbuf, "{s}/qsa.safetensors", .{dir_rel}) catch break :blk 0;
                const st = self.fs.stat(qpath) orelse break :blk 0;
                break :blk if (st.nlink > 1) inherited_qsa_bytes else 0;
            } else 0;
            const qsa_res = try prefix_arch.disk.persistQsaHistory(self, dir_rel, qsa_cps, inherited_qsa, inherited_qsa_rows, inherited_qsa_bytes, inherited_qsa_has_pooled, prefix_rows, s, qsa_prev);
            errdefer self.allocator.free(qsa_res.segs);
            const qsa_unfreed: u64 = if (qsa_res.written > 0 and !qsa_res.inherited) old_qsa_shared_bytes else 0;
            written_bytes += qsa_res.written;
            const complete = chunk_complete and ssm_res.complete;

            const spec_prev: mod.SegPrev = .{
                .id = id,
                .own = if (extend_idx) |i| self.entries.items[i].spec_segs else &.{},
                .own_inherited = if (extend_idx) |i| self.entries.items[i].spec_segs_inherited else 0,
                .donor_id = if (side_donor) |d| d.id else null,
                .donor = if (side_donor) |d| self.entries.items[d.idx].spec_segs else &.{},
            };
            const spec_res: mod.SpecSidecarResult = if (!chunk_complete)
                try keepOldSpec(self.allocator, self.entries.items, extend_idx)
            else
                writeSpecSidecar(self, dir_rel, mtp_snap, s, spec_prev) catch |err| blk: {
                    if (err == error.SpecSidecarInvalidated) {
                        log.warn("  [disk-cache] spec persist failed after segment rewrite — entry drops stale spec\n", .{});
                        break :blk .{};
                    }
                    if (extend_idx != null) {
                        log.warn("  [disk-cache] spec persist failed: {s} — entry keeps its old spec\n", .{@errorName(err)});
                    } else {
                        log.warn("  [disk-cache] spec persist failed: {s} — entry keeps no spec\n", .{@errorName(err)});
                    }
                    break :blk try keepOldSpec(self.allocator, self.entries.items, extend_idx);
                };
            errdefer self.allocator.free(spec_res.segs);
            written_bytes += spec_res.written;

            const record: []const u32 = if (extend_idx) |i| blk: {
                const et = self.entries.items[i].tokens;
                break :blk if (et.len >= tokens.len) et else tokens;
            } else tokens;
            if (extend_idx == null or record.ptr == tokens.ptr) {
                const tpath = try std.fmt.allocPrint(self.allocator, "{s}/tokens.bin", .{dir_rel});
                defer self.allocator.free(tpath);
                const have: usize = if (extend_idx) |i| self.entries.items[i].tokens.len else 0;
                const from: usize = if (have * 4 <= (self.fs.size(tpath) orelse 0)) have else 0;
                errdefer self.stats.recordFailed((record.len - from) * 4);
                try self.fs.writeAt(tpath, from == 0, from * 4, std.mem.sliceAsBytes(record[from..]), record.len * 4);
                self.stats.recordWritten(.meta, (record.len - from) * 4);
            }

            // `bytes` is what this entry created on disk: inherited (linked) chunks bill 0.
            var non_chunk: u64 = @as(u64, record.len) * 4 + spec_res.bytes;
            for (spec_res.segs[spec_res.segs_inherited..]) |sg| non_chunk += sg.bytes;
            for (qsa_res.segs[qsa_res.segs_inherited..]) |sg| non_chunk += sg.bytes;
            for (ssm_res.bytes) |b| non_chunk += b;
            for (ssm_res.grown[inherited_grown..]) |b| non_chunk += b;
            for (rings) |r| non_chunk += r.bytes;
            if (!qsa_res.inherited) non_chunk += qsa_res.bytes;
            var bytes: u64 = non_chunk;
            for (chunk_sizes.items[@min(inherited, chunk_sizes.items.len)..]) |b| bytes += b;

            const new_tokens = try self.allocator.dupe(u32, record);
            var entry_installed = false;
            errdefer if (!entry_installed) self.allocator.free(new_tokens);
            const new_chunk_bytes = try chunk_sizes.toOwnedSlice(self.allocator);
            errdefer if (!entry_installed) self.allocator.free(new_chunk_bytes);

            var new_entry: IndexEntry = .{
                .id = id,
                .tokens = new_tokens,
                .tokens_hash = disk_format.hashTokens(new_tokens),
                .kv_len = kv_len,
                .has_tools = has_tools,
                .quant = config,
                .bytes = bytes,
                .chunk_bytes = new_chunk_bytes,
                .inherited_chunks = inherited,
                .ssm_positions = ssm_res.positions,
                .ssm_bytes = ssm_res.bytes,
                .grown = ssm_res.grown,
                .grown_span = ssm_res.grown_span,
                .inherited_grown = inherited_grown,
                .spec_bytes = spec_res.bytes,
                .spec_mtp = spec_res.mtp,
                .spec_segs = spec_res.segs,
                .spec_segs_inherited = spec_res.segs_inherited,
                .qsa_history_bytes = if (qsa_res.inherited) inherited_qsa_bytes else qsa_res.bytes,
                .qsa_history_rows = qsa_res.rows,
                .inherited_qsa = qsa_res.inherited,
                .qsa_has_pooled = qsa_res.has_pooled,
                .qsa_segs = qsa_res.segs,
                .qsa_segs_inherited = qsa_res.segs_inherited,
                .rings = rings,
                .vision_key = media.key,
                .media_start = media.start,
                .last_used = index.bump(self),
            };

            if (extend_idx) |i| {
                const e = &self.entries.items[i];
                const old_kvp_bytes = e.kvp_bytes;
                const keep_kvp = old_kvp_bytes > 0 and kv_len <= e.kv_len;
                if (keep_kvp) {
                    new_entry.kvp_bytes = old_kvp_bytes;
                    new_entry.kvp_base = e.kvp_base;
                }
                var delta: i64 = @as(i64, @intCast(non_chunk)) - @as(i64, @intCast(nonChunkBytes(e)));
                for (new_entry.chunk_bytes[@min(keep, new_entry.chunk_bytes.len)..]) |b| delta += @as(i64, @intCast(b));
                if (e.chunk_bytes.len > keep and keep >= e.inherited_chunks) delta -= @as(i64, @intCast(e.chunk_bytes[keep]));
                new_entry.bytes = clampAdd(e.bytes, delta);
                // meta.json is the commit point: written last, atomically. Superseded restore-point
                // and ring files are unlinked ONLY AFTER the index commit succeeds.
                try index.writeMeta(self, new_entry);
                if (old_kvp_bytes > 0 and !keep_kvp) {
                    // Entry grew past what its previous `.kvp` sidecar covered: release the old
                    // sidecar's byte bill so the subsequent `adoptSealedKvp` never double-counts
                    // `kvp_live_bytes`, and `bestHybridMatch` waits for the extended sidecar.
                    self.kvp_live_bytes -|= old_kvp_bytes;
                }
                const ssm_unfreed = deleteSupersededSsmFiles(self, id, old_ssm_pos, old_ssm_bytes, new_entry.ssm_positions);
                const ring_unfreed = deleteSupersededRingFiles(self, id, old_rings, new_entry.rings);
                self.total_bytes = clampAdd(self.total_bytes, delta + @as(i64, @intCast(ssm_unfreed + ring_unfreed + qsa_unfreed)) - @as(i64, @intCast(unlinked_inherited_freed)));
                index.freeIndexEntryOwned(self, e);
                e.* = new_entry;
                if (old_kvp_bytes > 0 and !keep_kvp) {
                    // Entry grew past its previous `.kvp` sidecar: unlink the superseded sidecar files
                    // now that `e.kvp_bytes == 0` is committed so a failed/skipped
                    // `commit_kv_offload_sidecar` never leaks unbilled orphan files on disk.
                    index.dropUnadoptedKvp(self, id);
                }
                entry_installed = true;
                held_committed = true;
            } else {
                // Reserve capacity BEFORE staging `meta.json` so `appendAssumeCapacity` cannot OOM after commit.
                try self.entries.ensureUnusedCapacity(self.allocator, 1);
                // meta.json is the commit point: written last, atomically.
                try index.writeMeta(self, new_entry);
                self.entries.appendAssumeCapacity(new_entry);
                entry_installed = true;
                held_committed = true;
                committed_new = true;
                self.total_bytes += new_entry.bytes;
            }
            self.last_store_id = id;
            settleHeld(self, s);
            index.enforceBudget(self);
            const listed: usize = for (self.entries.items) |e| {
                if (e.id == id) break e.ssm_positions.len;
            } else 0;

            self.last_persist_bytes = written_bytes;
            const wrote_mb = @as(f64, @floatFromInt(written_bytes)) / (1024.0 * 1024.0);
            const ms: u64 = sw.read() / std.time.ns_per_ms;
            const waited_ms: u64 = if (self.writer) |w| (w.waitedNs() -| waited_before) / std.time.ns_per_ms else 0;
            log.info("  [disk-cache] persisted {d}/{d} tokens (+{d} chunks, {d} ssm-cp, {d:.1} MB, {d}ms, {d}ms waiting on the writer); on SSD={d:.1} MB ({d} entries)\n", .{
                kv_len,                                                        kv_target,              chunks_done - keep, listed, wrote_mb, ms, waited_ms,
                @as(f64, @floatFromInt(self.total_bytes)) / (1024.0 * 1024.0), self.entries.items.len,
            });
            var whole = complete;
            if (whole) {
                _ = index.harvestWriteFailures(self);
                if (index.entryPoisoned(self, id)) whole = false;
            }
            if (whole) {
                log.info("  [disk-cache] e{d} complete on disk: {d} tokens, {d} chunks, {d} ssm-cp\n", .{ id, kv_len, new_entry.chunk_bytes.len, listed });
            }
            return if (whole) .persisted else .partial;
        }

        pub fn holdsFullPrefix(self: *const DiskTier, kv_entries: []const trunk.KVCacheEntry, step: usize, tokens: []const u32, has_tools: bool, config: kv_quant.KVQuantConfig) bool {
            return fullPrefixEntryId(self, kv_entries, step, tokens, has_tools, config) != null;
        }

        pub fn holdsFullPrefixMedia(self: *const DiskTier, kv_entries: []const trunk.KVCacheEntry, step: usize, tokens: []const u32, has_tools: bool, config: kv_quant.KVQuantConfig, media: CommitMedia) bool {
            return mod.fullPrefixEntryIdMedia(self.entries.items, self.chunk_tokens, kv_entries, step, tokens, has_tools, config, media) != null;
        }

        pub fn fullPrefixEntryId(self: *const DiskTier, kv_entries: []const trunk.KVCacheEntry, step: usize, tokens: []const u32, has_tools: bool, config: kv_quant.KVQuantConfig) ?u64 {
            return fullPrefixEntryIdIn(self.entries.items, self.chunk_tokens, kv_entries, step, tokens, has_tools, config);
        }

        pub fn fullPrefixEntryIdMedia(self: *const DiskTier, kv_entries: []const trunk.KVCacheEntry, step: usize, tokens: []const u32, has_tools: bool, config: kv_quant.KVQuantConfig, media: CommitMedia) ?u64 {
            return mod.fullPrefixEntryIdMedia(self.entries.items, self.chunk_tokens, kv_entries, step, tokens, has_tools, config, media);
        }

        /// Sidecar-only append: KV chunks are already fully on disk (superseded
        /// on KV) but the entry has pending SSM checkpoints (byte-capped across
        /// turns) and/or a missing spec snapshot this commit carries.
        pub fn appendSsmOnly(
            self: *DiskTier,
            idx: usize,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            mtp_snap: ?SpecCommit,
            ring_srcs: []const mod.RingSource,
            s: mlx.mlx_stream,
        ) !PersistOutcome {
            const full_cps = try filterLean(self.allocator, ssm_checkpoints);
            defer full_cps.deinit(self.allocator);
            return appendSsmOnlyImpl(self, idx, full_cps.slice, false, mtp_snap, ring_srcs, s);
        }

        fn appendSsmOnlyImpl(
            self: *DiskTier,
            idx: usize,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            qsa_pooled_stripped: bool,
            mtp_snap: ?SpecCommit,
            ring_srcs: []const mod.RingSource,
            s: mlx.mlx_stream,
        ) !PersistOutcome {
            const dir_rel = try std.fmt.allocPrint(self.allocator, "{s}/e{d}", .{ self.root, self.entries.items[idx].id });
            defer self.allocator.free(dir_rel);
            const live = &self.entries.items[idx];
            var updated = live.*;
            const e = &updated;
            const old_ssm_pos = try self.allocator.dupe(u32, live.ssm_positions);
            defer self.allocator.free(old_ssm_pos);
            const old_ssm_bytes = try self.allocator.dupe(u64, live.ssm_bytes);
            defer self.allocator.free(old_ssm_bytes);
            const had_qsa_pooled = qsa_pooled_stripped or (if (ssm_checkpoints) |orig| prefix_arch.aux.checkpointListHasQsaPooled(orig) else false);
            const filtered_cps = try filterCpsUpTo(self.allocator, ssm_checkpoints, e.kv_len);
            defer filtered_cps.deinit(self.allocator);
            const cps_clamped = filtered_cps.slice;
            const qsa_cps = if (had_qsa_pooled and (cps_clamped == null or !prefix_arch.aux.checkpointListHasQsaPooled(cps_clamped.?))) null else cps_clamped;
            var written_bytes: u64 = 0;
            const media: CommitMedia = .{ .key = e.vision_key, .start = e.media_start };
            var pre_held = std.ArrayList(u32).empty;
            defer pre_held.deinit(self.allocator);
            for (self.held.items) |h| {
                if (h.id == e.id) try pre_held.append(self.allocator, h.pos);
            }
            var held_committed = false;
            errdefer if (!held_committed) dropNewlyHeld(self, e.id, pre_held.items);
            var ssm_res = try persistSsmCheckpoints(self, e.id, dir_rel, e.kv_len, old_ssm_pos, old_ssm_bytes, e.grown, e.grown_span, cps_clamped, &written_bytes, s, self.max_flush_bytes, e.tokens, e.has_tools, e.quant, media);
            errdefer ssm_res.deinit(self.allocator);
            const rings = try persistRings(self, e.id, dir_rel, e.quant, e.rings, ring_srcs, &written_bytes, s);
            errdefer self.allocator.free(rings);
            const old_qsa_shared_bytes: u64 = if (!e.inherited_qsa and e.qsa_history_bytes > 0) blk: {
                var qbuf: [std.fs.max_path_bytes]u8 = undefined;
                const qpath = std.fmt.bufPrint(&qbuf, "{s}/qsa.safetensors", .{dir_rel}) catch break :blk 0;
                const st = self.fs.stat(qpath) orelse break :blk 0;
                break :blk if (st.nlink > 1) e.qsa_history_bytes else 0;
            } else 0;
            const qsa_res = try prefix_arch.disk.persistQsaHistory(self, dir_rel, qsa_cps, e.inherited_qsa, e.qsa_history_rows, e.qsa_history_bytes, e.qsa_has_pooled, e.kv_len, s, .{ .id = e.id, .own = e.qsa_segs, .own_inherited = e.qsa_segs_inherited });
            errdefer self.allocator.free(qsa_res.segs);
            const qsa_unfreed: u64 = if (qsa_res.written > 0 and !qsa_res.inherited) old_qsa_shared_bytes else 0;
            e.qsa_segs = qsa_res.segs;
            e.qsa_segs_inherited = qsa_res.segs_inherited;

            var spec_rewritten = false;
            errdefer if (spec_rewritten) self.allocator.free(e.spec_segs);
            if (mod.specWorkPending(e, mtp_snap)) {
                const prev: mod.SegPrev = .{ .id = e.id, .own = e.spec_segs, .own_inherited = e.spec_segs_inherited };
                if (writeSpecSidecar(self, dir_rel, mtp_snap, s, prev)) |spec_res| {
                    e.spec_bytes = spec_res.bytes;
                    e.spec_mtp = spec_res.mtp;
                    e.spec_segs = spec_res.segs;
                    e.spec_segs_inherited = spec_res.segs_inherited;
                    spec_rewritten = true;
                } else |err| {
                    if (err == error.SpecSidecarInvalidated) {
                        log.warn("  [disk-cache] spec persist failed after segment rewrite — entry drops stale spec\n", .{});
                        e.spec_bytes = 0;
                        e.spec_mtp = null;
                        e.spec_segs = &.{};
                        e.spec_segs_inherited = 0;
                        spec_rewritten = true;
                    } else {
                        log.warn("  [disk-cache] spec persist failed: {s} — entry keeps its old spec\n", .{@errorName(err)});
                    }
                }
            }

            e.ssm_positions = ssm_res.positions;
            e.ssm_positions_cap = 0;
            e.ssm_bytes = ssm_res.bytes;
            e.ssm_bytes_cap = 0;
            e.grown = ssm_res.grown;
            e.grown_cap = 0;
            e.grown_span = ssm_res.grown_span;
            e.rings = rings;
            e.rings_cap = 0;
            if (qsa_res.inherited) {
                e.inherited_qsa = true;
                e.qsa_history_rows = qsa_res.rows;
                e.qsa_has_pooled = qsa_res.has_pooled;
            } else if (qsa_res.bytes > 0) {
                e.qsa_history_bytes = qsa_res.bytes;
                e.qsa_history_rows = qsa_res.rows;
                e.inherited_qsa = false;
                e.qsa_has_pooled = qsa_res.has_pooled;
            }
            const live_now = &self.entries.items[idx];
            const delta: i64 = @as(i64, @intCast(nonChunkBytes(e))) - @as(i64, @intCast(nonChunkBytes(live_now)));
            e.bytes = clampAdd(live_now.bytes, delta);
            e.last_used = index.bump(self);
            e.meta_dirty = false;
            try index.writeMeta(self, e.*);
            const ssm_unfreed = deleteSupersededSsmFiles(self, e.id, old_ssm_pos, old_ssm_bytes, e.ssm_positions);
            const ring_unfreed = deleteSupersededRingFiles(self, e.id, live_now.rings, e.rings);
            disk_format.freeOwned(u32, self.allocator, &live_now.ssm_positions, &live_now.ssm_positions_cap);
            disk_format.freeOwned(u64, self.allocator, &live_now.ssm_bytes, &live_now.ssm_bytes_cap);
            disk_format.freeOwned(u64, self.allocator, &live_now.grown, &live_now.grown_cap);
            disk_format.freeOwned(RingFile, self.allocator, &live_now.rings, &live_now.rings_cap);
            if (spec_rewritten) self.allocator.free(live_now.spec_segs);
            self.allocator.free(live_now.qsa_segs);
            live_now.* = updated;
            held_committed = true;
            self.total_bytes = clampAdd(self.total_bytes, delta + @as(i64, @intCast(ssm_unfreed + ring_unfreed + qsa_unfreed)));
            self.last_store_id = updated.id;
            settleHeld(self, s);
            index.enforceBudget(self);
            var whole = ssm_res.complete;
            if (whole) {
                _ = index.harvestWriteFailures(self);
                if (index.entryPoisoned(self, updated.id)) whole = false;
            }
            return if (whole) .persisted else .partial;
        }

        // ── Spec, segment, chunk & tensor I/O forwarding wrappers ──

        pub fn writeSpecSidecar(self: *DiskTier, dir_abs: []const u8, mtp: ?SpecCommit, s: mlx.mlx_stream, prev: mod.SegPrev) !mod.SpecSidecarResult {
            return writeSpecSidecarAt(self.allocator, &self.fs, self.stats, self.writer, self.root, self.seg_span, dir_abs, mtp, s, prev);
        }

        pub fn writeSegments(self: *DiskTier, dir_abs: []const u8, letter: u8, list: *std.ArrayList(mod.NamedTensor), rows: u32, growthOf: types.GrowthAbiFn, ratio: u32, prev: mod.SegPrev, kind: write_stats.Kind, s: mlx.mlx_stream) !mod.SegResult {
            return writeSegmentsAt(self.allocator, &self.fs, self.stats, self.writer, self.root, self.seg_span, dir_abs, letter, list, rows, growthOf, ratio, prev, kind, s);
        }

        pub fn imageHash(self: *DiskTier, tensors: []const mod.NamedTensor, s: mlx.mlx_stream) !u64 {
            return imageHashAlloc(self.allocator, tensors, s);
        }

        pub fn linkSeg(self: *DiskTier, from: u64, to: u64, letter: u8, j: u32) bool {
            return linkSegAt(&self.fs, self.writer, self.root, from, to, letter, j);
        }

        pub fn linkSegFile(self: *DiskTier, from: u64, to: u64, letter: u8, j: u32) bool {
            return linkSeg(self, from, to, letter, j);
        }

        pub fn deleteSegFiles(self: *DiskTier, dir_abs: []const u8, letter: u8, from: usize, to: usize) void {
            deleteSegFilesAt(self.allocator, &self.fs, self.writer, dir_abs, letter, from, to);
        }

        pub fn appendSpecTensors(self: *DiskTier, list: *std.ArrayList(mod.NamedTensor), prefix: []const u8, sc: SpecCommit, s: mlx.mlx_stream) !SpecMeta {
            return appendSpecTensorsAlloc(self.allocator, list, prefix, sc, s);
        }

        pub fn appendSpecArray(self: *DiskTier, list: *std.ArrayList(mod.NamedTensor), prefix: []const u8, kind: []const u8, arr: mlx.mlx_array) !void {
            return appendSpecArrayAlloc(self.allocator, list, prefix, kind, arr);
        }

        pub fn appendSpecSlice(self: *DiskTier, list: *std.ArrayList(mod.NamedTensor), prefix: []const u8, layer: usize, kind: []const u8, buf: mlx.mlx_array, limit: u32, s: mlx.mlx_stream) !void {
            return appendSpecSliceAlloc(self.allocator, list, prefix, layer, kind, buf, limit, s);
        }

        pub fn freeNamed(self: *DiskTier, list: *std.ArrayList(mod.NamedTensor)) void {
            freeNamedAlloc(self.allocator, list);
        }

        pub fn writeChunkFile(self: *DiskTier, kv_entries: []const trunk.KVCacheEntry, config: kv_quant.KVQuantConfig, dir_abs: []const u8, chunk_idx: u32, c0: u32, c1: u32, s: mlx.mlx_stream) !u64 {
            return writeChunkFileAt(self.allocator, &self.fs, self.stats, self.writer, kv_entries, config, dir_abs, chunk_idx, c0, c1, s);
        }

        pub fn appendLayerSlices(self: *DiskTier, list: *std.ArrayList(mod.NamedTensor), li: usize, entry: *const trunk.KVCacheEntry, config: kv_quant.KVQuantConfig, r0: u32, r1: u32, s: mlx.mlx_stream) !void {
            return appendLayerSlicesAlloc(self.allocator, list, li, entry, config, r0, r1, s);
        }

        pub fn saveNamed(self: *DiskTier, path: []u8, list: []mod.NamedTensor, meta: []const mod.MetaPair, kind: write_stats.Kind, s: mlx.mlx_stream) !u64 {
            return saveNamedAt(self.allocator, &self.fs, self.stats, self.writer, path, list, meta, kind, s);
        }

        pub fn tensorViews(self: *DiskTier, list: []const mod.NamedTensor) !mod.TensorViews {
            return tensorViewsAlloc(self.allocator, list);
        }

        pub fn saveSync(self: *DiskTier, path: []u8, list: []mod.NamedTensor, meta: []const mod.MetaPair, kind: write_stats.Kind, s: mlx.mlx_stream) !u64 {
            return saveSyncAt(self.allocator, &self.fs, path, list, meta, kind, s);
        }

        pub fn appendSlice(self: *DiskTier, list: *std.ArrayList(mod.NamedTensor), layer: usize, kind: []const u8, buf: mlx.mlx_array, c0: u32, c1: u32, s: mlx.mlx_stream) !void {
            return appendSliceAlloc(self.allocator, list, layer, kind, buf, c0, c1, s);
        }

        pub fn serializeNamed(self: *DiskTier, tensors: []const mod.NamedTensor, meta: []const mod.MetaPair, s: mlx.mlx_stream) ![]u8 {
            return serializeNamedAlloc(self.allocator, tensors, meta, s);
        }

        pub fn encodeNamed(self: *DiskTier, tensors: []const mod.NamedTensor, meta: []const mod.MetaPair) ![]u8 {
            return encodeNamedAlloc(self.allocator, tensors, meta);
        }

        // ── SSM checkpoint persistence (Phase 3, hybrid archs) ──

        pub fn writeGrownSegment(self: *DiskTier, dir_rel: []const u8, cp: *const trunk.SSMCheckpoint, divs: []const u32, span: u32, j: u32, s: mlx.mlx_stream) !u64 {
            return writeGrownSegmentAt(self.allocator, &self.fs, self.stats, self.writer, dir_rel, cp, divs, span, j, s);
        }

        /// Writes the row segments `cp`'s point leans on that the entry lacks, from `cp`'s own rows; returns how many it leans on.
        pub fn growSegments(self: *DiskTier, dir_rel: []const u8, cp: *const trunk.SSMCheckpoint, divs: []const u32, span: u32, grown: *std.ArrayList(u64), s: mlx.mlx_stream) !u32 {
            const k = mod.pointSegments(divs, span, cp);
            while (grown.items.len < k) {
                const sz = try writeGrownSegment(self, dir_rel, cp, divs, span, @intCast(grown.items.len + 1), s);
                try grown.append(self.allocator, sz);
                self.point_bytes_written += sz;
            }
            return k;
        }

        fn isRamHeldTarget(self: *const DiskTier, entry_id: ?u64, old_positions: []const u32, unit: u64, p: u32) bool {
            if (pointStorage(self, p) != .ram_held) return false;
            if (entry_id) |id| if (index.heldIndex(self, id, p) != null) return true;
            return std.mem.indexOfScalar(u32, old_positions, p) == null and unit <= heldCap(self);
        }

        /// The set of checkpoint positions that SHOULD be on disk after this flush.
        pub fn ssmTargetPositions(self: *DiskTier, entry_id: ?u64, old_positions: []const u32, cps: []const trunk.SSMCheckpoint, kv_len: u32, keep_pos: ?u32) ![]u32 {
            var set = std.ArrayList(u32).empty;
            errdefer set.deinit(self.allocator);
            try set.appendSlice(self.allocator, old_positions);
            for (cps) |*cp| {
                if (cp.pos == 0 or cp.pos > kv_len or cp.isReleased()) continue;
                const p: u32 = @intCast(cp.pos);
                if (std.mem.indexOfScalar(u32, set.items, p) == null) try set.append(self.allocator, p);
            }
            std.mem.sortUnstable(u32, set.items, {}, std.sort.asc(u32));
            index.dropSuperseded(self, &set, self.landed, keep_pos);
            while (set.items.len > self.ssm_max_per_entry) {
                const drop = ssmDropIndex(set.items, self.cp_thin, keep_pos) orelse break;
                _ = set.orderedRemove(drop);
            }
            self.ssm_budget_drops = 0;
            var unit: u64 = 0;
            for (cps) |*cp| unit = @max(unit, pointFileBytes(self, cp));
            while (self.ssm_budget != 0) {
                var vol_count: u64 = 0;
                var grid_top: u32 = 0;
                for (set.items) |p| {
                    if (!isRamHeldTarget(self, entry_id, old_positions, unit, p)) vol_count += 1;
                    if (p % POINT_GRID == 0) grid_top = p;
                }
                if (vol_count == 0 or vol_count * unit <= self.ssm_budget) break;
                const newest = set.items[set.items.len - 1];
                const drop = for (set.items, 0..) |p, i| {
                    if (isRamHeldTarget(self, entry_id, old_positions, unit, p)) continue;
                    if (p != newest and p != grid_top and (keep_pos == null or p != keep_pos.?)) break i;
                } else break;
                _ = set.orderedRemove(drop);
                self.ssm_budget_drops += 1;
            }
            return set.toOwnedSlice(self.allocator);
        }

        /// Which resident entry a commit of `tokens` supersedes, extends or tops up.
        pub fn selectStoreTarget(
            self: *DiskTier,
            tokens: []const u32,
            kv_target: u32,
            has_tools: bool,
            config: kv_quant.KVQuantConfig,
            media: CommitMedia,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            mtp_snap: ?SpecCommit,
            ring_srcs: []const mod.RingSource,
        ) StoreTarget {
            return selectStoreTargetWithQsa(self, tokens, kv_target, has_tools, config, media, ssm_checkpoints, ssm_checkpoints, mtp_snap, ring_srcs);
        }

        fn selectStoreTargetWithQsa(
            self: *DiskTier,
            tokens: []const u32,
            kv_target: u32,
            has_tools: bool,
            config: kv_quant.KVQuantConfig,
            media: CommitMedia,
            ssm_checkpoints: ?[]const trunk.SSMCheckpoint,
            qsa_cps: ?[]const trunk.SSMCheckpoint,
            mtp_snap: ?SpecCommit,
            ring_srcs: []const mod.RingSource,
        ) StoreTarget {
            _ = has_tools;
            var t: StoreTarget = .{};
            for (self.entries.items, 0..) |*e, i| {
                if (e.poisoned) continue;
                if (!std.meta.eql(e.quant, config)) continue;
                const shares = commitShares(e, media);
                const kvp_immutable = e.kvp_bytes > 0 and (index.isKvpPinned(self, e.id) or index.kvpIsBase(self, e.id));
                if (e.tokens.len >= tokens.len) {
                    if (std.mem.eql(u32, e.tokens[0..tokens.len], tokens)) {
                        if (e.kv_len >= kv_target) {
                            if (shares < tokens.len) continue;
                            if (!(self.kvp_required and e.kvp_bytes == 0) and
                                !ssmWorkPending(self, e, ssm_checkpoints, kv_target) and
                                !qsaWorkPending(self, e, qsa_cps) and
                                !mod.specWorkPending(e, mtp_snap) and
                                !ringWorkPending(self, e, ring_srcs))
                            {
                                e.last_used = index.bump(self);
                                e.meta_dirty = true;
                                return .{ .superseded = true };
                            }
                            t.ssm_only_idx = i;
                            break;
                        }
                        if (shares >= e.tokens.len and !kvp_immutable) t.extend_idx = i;
                    }
                } else if (kv_target >= e.kv_len and shares >= e.tokens.len and !kvp_immutable and std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                    t.extend_idx = i;
                }
            }
            return t;
        }

        fn qsaWorkPendingFor(
            self: *const DiskTier,
            qsa_cps: ?[]const trunk.SSMCheckpoint,
            inherited: bool,
            inherited_rows: u32,
            held_bytes: u64,
            held_has_pooled: bool,
            prefix_rows: u32,
            cap_to_prefix: bool,
        ) bool {
            const cps = qsa_cps orelse return false;
            const src = prefix_arch.disk.newestQsaCheckpoint(cps) orelse return false;
            const src_has_pooled = prefix_arch.aux.checkpointHasQsaPooled(src);
            if (!src_has_pooled and (self.qsa_history_required or held_has_pooled)) return false;
            const raw_rows: u32 = @intCast(prefix_arch.disk.qsaHistoryRowsOf(src));
            const rows: u32 = if (cap_to_prefix) @min(raw_rows, prefix_rows) else raw_rows;
            if (rows == 0) return false;
            const clamped = @min(inherited_rows, prefix_rows);
            const can_keep_held = !src_has_pooled or held_has_pooled;
            if (can_keep_held and !inherited and held_bytes > 0 and rows <= clamped) return false;
            if (can_keep_held and inherited and rows <= clamped) return false;
            return true;
        }

        fn qsaWorkPending(self: *const DiskTier, e: *const IndexEntry, qsa_cps: ?[]const trunk.SSMCheckpoint) bool {
            const cps = qsa_cps orelse return false;
            if (cps.len == 0) return false;
            const had_pooled = prefix_arch.aux.checkpointListHasQsaPooled(cps);
            var clamped_end: usize = cps.len;
            while (clamped_end > 0 and cps[clamped_end - 1].pos > e.kv_len) : (clamped_end -= 1) {}
            const clamped_cps = cps[0..clamped_end];
            if (clamped_cps.len == 0) return false;
            if (had_pooled and !prefix_arch.aux.checkpointListHasQsaPooled(clamped_cps)) return false;
            return qsaWorkPendingFor(self, clamped_cps, e.inherited_qsa, e.qsa_history_rows, e.qsa_history_bytes, e.qsa_has_pooled, e.kv_len, true);
        }

        pub fn ssmWorkPending(self: *DiskTier, e: *const IndexEntry, cps_opt: ?[]const trunk.SSMCheckpoint, kv_limit: u32) bool {
            const cps = cps_opt orelse return false;
            if (cps.len == 0) return false;
            const target = ssmTargetPositions(self, e.id, e.ssm_positions, cps, kv_limit, index.restoringPos(self, e.id)) catch return false;
            defer self.allocator.free(target);
            if (target.len != e.ssm_positions.len) return true;
            for (target) |p| {
                if (std.mem.indexOfScalar(u32, e.ssm_positions, p) == null) return true;
            }
            return false;
        }

        pub fn persistSsmCheckpoints(
            self: *DiskTier,
            id: u64,
            dir_rel: []const u8,
            kv_limit: u32,
            old_positions: []const u32,
            old_bytes: []const u64,
            old_grown: []const u64,
            old_span: u32,
            cps_opt: ?[]const trunk.SSMCheckpoint,
            written_bytes: *u64,
            s: mlx.mlx_stream,
            max_spend: u64,
            tokens: []const u32,
            has_tools: bool,
            config: kv_quant.KVQuantConfig,
            media: CommitMedia,
        ) !mod.SsmPersistResult {
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            const cps: []const trunk.SSMCheckpoint = cps_opt orelse &[_]trunk.SSMCheckpoint{};
            var grown = std.ArrayList(u64).empty;
            errdefer grown.deinit(self.allocator);
            try grown.appendSlice(self.allocator, old_grown);
            const span: u32 = if (old_grown.len > 0) old_span else if (self.grown) |g| g.span else 0;
            const divs: []const u32 = if (self.grown) |g| g.divs else &.{};
            if (cps.len == 0 and old_positions.len == 0) {
                const positions = try self.allocator.alloc(u32, 0);
                errdefer self.allocator.free(positions);
                const bytes = try self.allocator.alloc(u64, 0);
                errdefer self.allocator.free(bytes);
                const kept = try grown.toOwnedSlice(self.allocator);
                return .{ .positions = positions, .bytes = bytes, .grown = kept, .grown_span = if (kept.len > 0) span else 0, .complete = true };
            }
            const target = try ssmTargetPositions(self, id, old_positions, cps, kv_limit, index.restoringPos(self, id));
            defer self.allocator.free(target);
            if (self.ssm_budget_drops > 0) {
                log.info("  [disk-cache] one conversation outgrows the {d:.1} MB budget: dropped its {d} oldest restore points (raise --prefix-cache-disk to keep them)\n", .{ mib(self.max_bytes), self.ssm_budget_drops });
            }

            var pairs = std.ArrayList(SsmPair).empty;
            defer pairs.deinit(self.allocator);
            var complete = true;

            for (target) |p| {
                if (std.mem.indexOfScalar(u32, old_positions, p)) |oi| {
                    try pairs.append(self.allocator, .{ .pos = p, .bytes = old_bytes[oi] });
                }
            }
            const pre_top: u32 = if (target.len > 0) target[target.len - 1] else 0;
            var ti = target.len;
            while (ti > 0) : (ti -= 1) {
                const p = target[ti - 1];
                if (std.mem.indexOfScalar(u32, old_positions, p) != null) continue;
                const cp = mod.findCp(cps, p) orelse continue;
                if (!self.ssd_first and self.writer == null and written_bytes.* >= max_spend) {
                    complete = false;
                    continue;
                }
                if (pointStorage(self, p) == .ram_held) {
                    if (p < pre_top and hasExtendedHeldBetween(self, id, p, pre_top, tokens, has_tools, config, media)) continue;
                    if (holdPointForCommit(self, id, dir_rel, cp, pre_top, &pairs, tokens, has_tools, config, media, s)) |_| {
                        continue;
                    } else |err| log.warn("  [disk-cache] restore point at {d} written, not held: {s}\n", .{ p, @errorName(err) });
                }
                const k = if (self.grown != null) try growSegments(self, dir_rel, cp, divs, span, &grown, s) else 0;
                const sz = try writePoint(self, dir_rel, cp, s, k, span);
                self.point_bytes_written += sz;
                written_bytes.* += sz;
                try pairs.append(self.allocator, .{ .pos = p, .bytes = sz });
            }
            for (grown.items[old_grown.len..]) |b| written_bytes.* += b;
            if (self.held.items.len > 0) {
                // Only prune held donor points below a checkpoint that is already in RAM or landed on disk.
                var safe_top: u32 = 0;
                for (pairs.items) |pr| {
                    if (pr.pos > safe_top and pointSafeForPrune(self, id, dir_rel, pr.pos)) safe_top = pr.pos;
                }
                // Preserve existing RAM-held points on `id` that `ssmTargetPositions` dropped while no safe
                // replacement has landed above them yet, so `deleteSupersededSsmFiles` cannot drop them early.
                for (old_positions, old_bytes) |op, ob| {
                    if (op >= safe_top and index.heldIndex(self, id, op) != null) {
                        const in_pairs = for (pairs.items) |pr| {
                            if (pr.pos == op) break true;
                        } else false;
                        if (!in_pairs) try pairs.append(self.allocator, .{ .pos = op, .bytes = ob });
                    }
                }
                pruneExtendedHeld(self, id, safe_top, &pairs, tokens, has_tools, config, media);
            }

            std.mem.sortUnstable(SsmPair, pairs.items, {}, struct {
                fn lt(_: void, a: SsmPair, b: SsmPair) bool {
                    return if (a.pos != b.pos) a.pos < b.pos else a.bytes < b.bytes;
                }
            }.lt);
            const positions = try self.allocator.alloc(u32, pairs.items.len);
            errdefer self.allocator.free(positions);
            const bytes = try self.allocator.alloc(u64, pairs.items.len);
            for (pairs.items, 0..) |pr, i| {
                positions[i] = pr.pos;
                bytes[i] = pr.bytes;
            }
            errdefer self.allocator.free(bytes);
            const grown_out = try grown.toOwnedSlice(self.allocator);
            return .{ .positions = positions, .bytes = bytes, .grown = grown_out, .grown_span = if (grown_out.len > 0) span else 0, .complete = complete };
        }

        pub fn writeSsmFile(self: *DiskTier, dir_rel: []const u8, cp: *const trunk.SSMCheckpoint, s: mlx.mlx_stream) !u64 {
            return writePoint(self, dir_rel, cp, s, 0, 0);
        }

        pub fn writePoint(self: *DiskTier, dir_rel: []const u8, cp: *const trunk.SSMCheckpoint, s: mlx.mlx_stream, grown_k: u32, span: u32) !u64 {
            return encodePoint(self, dir_rel, cp, s, grown_k, span, null);
        }

        /// `writePoint`, or with `held` its file's bytes into `held.*` instead of a write; returns the file's size.
        pub fn encodePoint(self: *DiskTier, dir_rel: []const u8, cp: *const trunk.SSMCheckpoint, s: mlx.mlx_stream, grown_k: u32, span: u32, held: ?*[]u8) !u64 {
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            const divs: []const u32 = if (self.grown) |g| g.divs else &.{};
            var list = std.ArrayList(mod.NamedTensor).empty;
            defer freeNamed(self, &list);
            var meta = std.ArrayList(mod.MetaPair).empty;
            defer meta.deinit(self.allocator);

            var lc_buf: [24]u8 = undefined;
            const lc = try std.fmt.bufPrint(&lc_buf, "{d}\x00", .{cp.layers.len});
            try meta.append(self.allocator, .{ .key = "layers", .value = lc[0 .. lc.len - 1] });

            var init_buf = std.ArrayList(u8).empty;
            defer init_buf.deinit(self.allocator);
            var num_buf: [16]u8 = undefined;
            for (cp.layers, 0..) |l, li| {
                if (!l.initialized) continue;
                if (init_buf.items.len > 0) try init_buf.append(self.allocator, ',');
                const ns = std.fmt.bufPrint(&num_buf, "{d}", .{li}) catch unreachable;
                try init_buf.appendSlice(self.allocator, ns);
            }
            const init_len = init_buf.items.len;
            try init_buf.append(self.allocator, 0); // NUL-terminate for the C API
            try meta.append(self.allocator, .{ .key = "init", .value = init_buf.items[0..init_len] });

            var ratio_buf: [16]u8 = undefined;
            var rows_buf: [16]u8 = undefined;
            var grown_buf: [16]u8 = undefined;
            var ratio_written = false;
            var rows_written = false;
            if (grown_k > 0) {
                const gs = try std.fmt.bufPrint(&grown_buf, "{d}", .{grown_k});
                try meta.append(self.allocator, .{ .key = "grown", .value = gs });
            }
            for (cp.layers, 0..) |l, li| {
                const qsa_hist = prefix_arch.aux.snapshotHasQsaHistory(&l);
                const skip_loop_xkv_layer = prefix_arch.aux.snapshotHasLoopExtraKv(&l) and !disk_placement.shared().test_ssm_write_qsa_aux;
                const names = .{ "conv", "ssm", "aux", "pooled" };
                const arrs = .{ l.conv_state, l.ssm_state, l.aux_state, l.qsa_pooled };
                inline for (names, arrs) |name, arr| {
                    const skip_qsa = qsa_hist and !disk_placement.shared().test_ssm_write_qsa_aux and (comptime std.mem.eql(u8, name, "pooled"));
                    const skip_loop_xkv = skip_loop_xkv_layer and (comptime std.mem.eql(u8, name, "conv") or std.mem.eql(u8, name, "ssm"));
                    const grows = mod.growable(divs, span, li, arr);
                    const cut = grown_k > 0 and grows;
                    const from: usize = if (cut) @as(usize, grown_k) * span / divs[li] else 0;
                    const total_rows: usize = if (cut) @intCast(mlx.getShape(arr)[0]) else 0;
                    if (cut and from > total_rows) return error.DiskCacheCorruptSsm;
                    if (arr.ctx != null and !skip_qsa and !skip_loop_xkv and !(cut and from == total_rows)) {
                        const key = try std.fmt.allocPrint(self.allocator, "l{d}." ++ name, .{li});
                        errdefer self.allocator.free(key);
                        var owned = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(owned);
                        if (cut) {
                            try mod.sliceRows(&owned, arr, from, @intCast(mlx.getShape(arr)[0]), s);
                        } else {
                            try mlx.check(mlx.mlx_array_set(&owned, arr));
                        }
                        try list.append(self.allocator, .{ .key = key, .arr = owned, .rows = if (grows) mod.rowsFrom(mod.grownRows(divs, li), from) else null });
                    }
                }
                if (l.ple_prev_valid) {
                    var ple: [9]u32 = undefined;
                    ple[0] = 1;
                    for (l.ple_prev, 0..) |t, i| ple[1 + i] = t;
                    const ple_arr = try mlx.newData(&ple, &[_]c_int{9}, .uint32);
                    errdefer _ = mlx.mlx_array_free(ple_arr);
                    const key = try std.fmt.allocPrint(self.allocator, "l{d}.ple", .{li});
                    errdefer self.allocator.free(key);
                    try list.append(self.allocator, .{ .key = key, .arr = ple_arr });
                }
                if (!ratio_written and (l.qsa_rows > 0 or l.aux_state.ctx != null or l.qsa_pooled.ctx != null)) {
                    const rs = try std.fmt.bufPrint(&ratio_buf, "{d}\x00", .{l.qsa_ratio});
                    try meta.append(self.allocator, .{ .key = "qsa_ratio", .value = rs[0 .. rs.len - 1] });
                    ratio_written = true;
                }
                if (!rows_written and l.qsa_rows > 0) {
                    const rs = try std.fmt.bufPrint(&rows_buf, "{d}\x00", .{l.qsa_rows});
                    try meta.append(self.allocator, .{ .key = "qsa_rows", .value = rs[0 .. rs.len - 1] });
                    rows_written = true;
                }
            }

            if (held) |out| {
                out.* = try serializeNamed(self, list.items, meta.items, s);
                return out.len;
            }
            const path = try std.fmt.allocPrint(self.allocator, "{s}/s{d:0>7}.safetensors", .{ dir_rel, cp.pos });
            return saveNamed(self, path, list.items, meta.items, .ssm, s);
        }

        // ── Ring restore points forwarding wrappers ──

        pub fn ringSources(self: *DiskTier, kv_entries: []const trunk.KVCacheEntry, kv_target: u32, ring: RingCommit) ![]mod.RingSource {
            return ringSourcesAlloc(self.allocator, kv_entries, kv_target, ring);
        }

        pub fn ringTargetPositions(self: *DiskTier, old: []const RingFile, srcs: []const mod.RingSource) ![]u32 {
            return ringTargetPositionsAlloc(self.allocator, old, srcs);
        }

        pub fn ringWorkPending(self: *DiskTier, e: *const IndexEntry, srcs: []const mod.RingSource) bool {
            return ringWorkPendingAlloc(self.allocator, e, srcs);
        }

        pub fn persistRings(self: *DiskTier, _: u64, dir_rel: []const u8, config: kv_quant.KVQuantConfig, old: []const RingFile, srcs: []const mod.RingSource, written_bytes: *u64, s: mlx.mlx_stream) ![]RingFile {
            return persistRingsAt(self.allocator, &self.fs, self.stats, self.writer, dir_rel, config, old, srcs, written_bytes, s);
        }

        fn deleteSupersededSsmFiles(self: *DiskTier, id: u64, old_positions: []const u32, old_bytes: []const u64, kept_positions: []const u32) u64 {
            var unfreed: u64 = 0;
            for (old_positions, old_bytes) |pos, b| {
                if (std.mem.indexOfScalar(u32, kept_positions, pos) == null) {
                    const out = index.deleteSsmFileOutcome(self, id, pos);
                    if (!out.deleted or out.shared_kept) unfreed +|= b;
                }
            }
            return unfreed;
        }

        fn deleteRingFileOutcome(self: *DiskTier, id: u64, pos: u32) index.DeleteFileOutcome {
            var ep = kv_disk_index.EntryPath.init(self.root, id) catch return .{ .deleted = false, .freed = 0, .shared_kept = false };
            const path = ep.ring(pos) catch return .{ .deleted = false, .freed = 0, .shared_kept = false };
            if (self.writer) |w| w.fence(path);
            const st = self.fs.stat(path);
            if (!self.fs.deleteFileChecked(path)) return .{ .deleted = false, .freed = 0, .shared_kept = false };
            if (st) |s| {
                if (s.nlink > 1) return .{ .deleted = true, .freed = 0, .shared_kept = true };
                return .{ .deleted = true, .freed = s.size, .shared_kept = false };
            }
            return .{ .deleted = true, .freed = 0, .shared_kept = false };
        }

        fn deleteSupersededRingFiles(self: *DiskTier, id: u64, old_rings: []const RingFile, kept_rings: []const RingFile) u64 {
            var unfreed: u64 = 0;
            for (old_rings) |r| {
                const kept = for (kept_rings) |k| {
                    if (k.pos == r.pos) break true;
                } else false;
                if (!kept) {
                    const out = deleteRingFileOutcome(self, id, r.pos);
                    if (!out.deleted or out.shared_kept) unfreed +|= r.bytes;
                }
            }
            return unfreed;
        }

        pub fn writeRingFile(self: *DiskTier, dir_rel: []const u8, src: mod.RingSource, config: kv_quant.KVQuantConfig, s: mlx.mlx_stream) !u64 {
            return writeRingFileAt(self.allocator, &self.fs, self.stats, self.writer, dir_rel, src, config, s);
        }

        pub fn deleteRingFile(self: *DiskTier, id: u64, pos: u32) void {
            deleteRingFileAt(self.allocator, &self.fs, self.writer, self.root, id, pos);
        }

        // ── Held restore points (docs/engine-prefix-cache.md#held-points) ──

        pub fn heldCap(self: *const DiskTier) u64 {
            if (self.writer == null) return 0;
            if (@import("build_options").test_seams) if (self.held_cap_for_test) |c| return c;
            return self.held_cap;
        }

        pub fn holdsPosition(self: *const DiskTier, pos: u32) bool {
            return self.hold_stride != 0 and pos % self.hold_stride != 0 and heldCap(self) > 0;
        }

        fn pointSafeForPrune(self: *DiskTier, id: u64, dir_rel: []const u8, pos: u32) bool {
            if (index.heldIndex(self, id, pos) != null) return true;
            const w = self.writer orelse return true;
            var buf: [std.fs.max_path_bytes]u8 = undefined;
            const path = std.fmt.bufPrint(&buf, "{s}/s{d:0>7}.safetensors", .{ dir_rel, pos }) catch return false;
            return !w.isPending(path) and self.fs.size(path) != null;
        }

        fn pruneExtendedHeld(
            self: *DiskTier,
            id: u64,
            top: u32,
            pairs: *std.ArrayList(SsmPair),
            tokens: []const u32,
            has_tools: bool,
            config: kv_quant.KVQuantConfig,
            media: CommitMedia,
        ) void {
            if (self.held.items.len == 0) return;
            var spare: ?usize = null;
            var forked_parents: prefix_policy.ForkedHeldParents = .{};
            for (self.held.items, 0..) |h, j| {
                const match = heldMatchFor(self, h, id, tokens, has_tools, config, media);
                if (h.pos < top and match == .extended) {
                    if (index.restoringPos(self, h.id) != h.pos) {
                        if (spare == null or h.pos > self.held.items[spare.?].pos or (h.pos == self.held.items[spare.?].pos and h.id == id)) spare = j;
                    }
                    if (h.id != id) forked_parents.record(h.id, h.pos);
                }
            }
            const spare_key: ?struct { id: u64, pos: u32 } = if (spare) |j| .{ .id = self.held.items[j].id, .pos = self.held.items[j].pos } else null;
            var i: usize = 0;
            while (i < self.held.items.len) {
                const h = self.held.items[i];
                if (index.restoringPos(self, h.id) == h.pos) {
                    i += 1;
                    continue;
                }
                const match = heldMatchFor(self, h, id, tokens, has_tools, config, media);
                if (match == .orphan) {
                    index.dropHeldAt(self, i);
                    continue;
                }
                if (spare_key) |k| if (h.id == k.id and h.pos == k.pos) {
                    self.held.items[i].spare = true;
                    i += 1;
                    continue;
                };
                const superseded_fork_tip = match == .none and forked_parents.isSupersededTip(h.id, h.pos) and
                    heldDivergedFor(self, h, id, tokens, has_tools, config, media);
                if ((h.pos < top and match == .extended) or superseded_fork_tip) {
                    if (h.id == id) {
                        for (pairs.items, 0..) |pr, j| if (pr.pos == h.pos) {
                            _ = pairs.orderedRemove(j);
                            break;
                        };
                    }
                    index.unlistPoint(self, h.id, h.pos);
                    index.dropHeldAt(self, i);
                    continue;
                }
                i += 1;
            }
        }

        fn dropNewlyHeld(self: *DiskTier, id: u64, pre_held: []const u32) void {
            var i: usize = 0;
            while (i < self.held.items.len) {
                const h = self.held.items[i];
                if (h.id == id and std.mem.indexOfScalar(u32, pre_held, h.pos) == null) {
                    index.dropHeldAt(self, i);
                } else {
                    i += 1;
                }
            }
        }

        fn keepOldSpec(alloc: std.mem.Allocator, entries: []const IndexEntry, extend: ?usize) !mod.SpecSidecarResult {
            const i = extend orelse return .{};
            return .{
                .bytes = entries[i].spec_bytes,
                .mtp = entries[i].spec_mtp,
                .segs = try alloc.dupe(SideSeg, entries[i].spec_segs),
                .segs_inherited = entries[i].spec_segs_inherited,
            };
        }

        fn hasExtendedHeldBetween(self: *const DiskTier, id: u64, lo: u32, hi: u32, tokens: []const u32, has_tools: bool, config: kv_quant.KVQuantConfig, media: CommitMedia) bool {
            for (self.held.items) |h| {
                if (index.restoringPos(self, h.id) == h.pos) continue;
                if (h.pos > lo and h.pos < hi and heldMatchFor(self, h, id, tokens, has_tools, config, media) == .extended) return true;
            }
            return false;
        }

        fn holdPointForCommit(
            self: *DiskTier,
            id: u64,
            dir_rel: []const u8,
            cp: *const trunk.SSMCheckpoint,
            top: u32,
            pairs: *std.ArrayList(SsmPair),
            tokens: []const u32,
            has_tools: bool,
            config: kv_quant.KVQuantConfig,
            media: CommitMedia,
            s: mlx.mlx_stream,
        ) !u64 {
            var bytes: []u8 = &.{};
            const sz = try encodePoint(self, dir_rel, cp, s, 0, 0, &bytes);
            errdefer self.allocator.free(bytes);
            const cap = heldCap(self);
            const limit = cap +| self.held_slack;
            if (sz > cap) return error.HeldPointOverCap;
            const pos: u32 = @intCast(cp.pos);
            const replaced: u64 = if (index.heldIndex(self, id, pos)) |i| self.held.items[i].bytes.len else 0;
            var reclaimable: u64 = 0;
            for (self.held.items) |h| {
                if ((h.id == id and h.pos == pos) or index.restoringPos(self, h.id) == h.pos) continue;
                const superseded = pos < top and h.pos < pos and heldMatchFor(self, h, id, tokens, has_tools, config, media) == .extended;
                const flushable = h.id != id and hasEntryIn(self.entries.items, h.id);
                if (superseded or flushable) reclaimable += h.bytes.len;
            }
            if ((self.held_bytes -| replaced -| reclaimable) +| sz > limit) return error.HeldPointOverCap;
            try self.held.ensureUnusedCapacity(self.allocator, 1);
            try pairs.ensureUnusedCapacity(self.allocator, 1);
            if (pos < top) {
                var forked_parents: prefix_policy.ForkedHeldParents = .{};
                for (self.held.items) |h| {
                    if ((h.id == id and h.pos == pos) or index.restoringPos(self, h.id) == h.pos) continue;
                    if (h.id != id and h.pos < pos and heldMatchFor(self, h, id, tokens, has_tools, config, media) == .extended) {
                        forked_parents.record(h.id, h.pos);
                    }
                }
                var i: usize = 0;
                while (i < self.held.items.len) {
                    const h = self.held.items[i];
                    if (index.restoringPos(self, h.id) == h.pos) {
                        i += 1;
                        continue;
                    }
                    const match = heldMatchFor(self, h, id, tokens, has_tools, config, media);
                    const superseded = !(h.id == id and h.pos == pos) and h.pos < pos and match == .extended;
                    const superseded_fork_tip = match == .none and forked_parents.isSupersededTip(h.id, h.pos) and
                        heldDivergedFor(self, h, id, tokens, has_tools, config, media);
                    if (superseded or superseded_fork_tip) {
                        if (h.id == id) {
                            for (pairs.items, 0..) |pr, j| if (pr.pos == h.pos) {
                                _ = pairs.orderedRemove(j);
                                break;
                            };
                        }
                        index.unlistPoint(self, h.id, h.pos);
                        index.dropHeldAt(self, i);
                        continue;
                    }
                    i += 1;
                }
            }
            while ((self.held_bytes -| replaced) +| sz > limit) {
                const victim = pickHeldFlushVictimIn(self.entries.items, self.held.items, self.restoring, id) orelse return error.HeldPointOverCap;
                flushHeldAt(self, victim, s) catch |err| {
                    log.warn("  [disk-cache] a held restore point could not be written: {s}; dropped\n", .{@errorName(err)});
                };
            }
            if (index.heldIndex(self, id, pos)) |i| index.dropHeldAt(self, i);
            self.held.appendAssumeCapacity(.{ .id = id, .pos = pos, .bytes = bytes });
            self.held_bytes += sz;
            pairs.appendAssumeCapacity(.{ .pos = pos, .bytes = sz });
            return sz;
        }

        pub fn holdPoint(self: *DiskTier, id: u64, dir_rel: []const u8, cp: *const trunk.SSMCheckpoint, s: mlx.mlx_stream) !u64 {
            var bytes: []u8 = &.{};
            const sz = try encodePoint(self, dir_rel, cp, s, 0, 0, &bytes);
            errdefer self.allocator.free(bytes);
            const pos: u32 = @intCast(cp.pos);
            const replaced: u64 = if (index.heldIndex(self, id, pos)) |i| self.held.items[i].bytes.len else 0;
            if (sz > heldCap(self) or (self.held_bytes -| replaced) +| sz > heldCap(self) +| self.held_slack) return error.HeldPointOverCap;
            try self.held.ensureUnusedCapacity(self.allocator, 1);
            if (index.heldIndex(self, id, pos)) |i| index.dropHeldAt(self, i);
            self.held.appendAssumeCapacity(.{ .id = id, .pos = pos, .bytes = bytes });
            self.held_bytes += sz;
            return sz;
        }

        pub fn heldMatchFor(self: *const DiskTier, h: HeldPoint, id: u64, tokens: []const u32, has_tools: bool, config: kv_quant.KVQuantConfig, media: CommitMedia) HeldMatch {
            return heldMatchForEntries(self.entries.items, h, id, tokens, has_tools, config, media);
        }

        pub fn heldDivergedFor(self: *const DiskTier, h: HeldPoint, id: u64, tokens: []const u32, has_tools: bool, config: kv_quant.KVQuantConfig, media: CommitMedia) bool {
            return heldDivergedFromEntries(self.entries.items, h, id, tokens, has_tools, config, media);
        }

        pub fn heldExtendedBy(self: *const DiskTier, h: HeldPoint, id: u64, tokens: []const u32) bool {
            return heldExtendedByEntries(self.entries.items, h, id, tokens);
        }

        pub fn flushHeldAt(self: *DiskTier, i: usize, s: mlx.mlx_stream) anyerror!void {
            const h = self.held.items[i];
            const sz = try writeHeldAt(self, i, s);
            log.info("  [disk-cache] wrote held restore point e{d}@{d} ({d:.1} MB) as it left RAM\n", .{ h.id, h.pos, mib(sz) });
        }

        fn writeHeldAt(self: *DiskTier, i: usize, s: mlx.mlx_stream) anyerror!u64 {
            _ = s;
            const h = self.held.orderedRemove(i);
            self.held_bytes -|= h.bytes.len;
            defer self.allocator.free(h.bytes);
            errdefer index.unlistPoint(self, h.id, h.pos);
            if (@import("build_options").test_seams and self.fail_held_flush_for_test) return error.InjectedHeldFlushFailure;
            const path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, h.id, h.pos });
            const sz = if (self.writer) |w|
                try self.fs.stageSafetensorsBytes(w, path, h.bytes, .ssm)
            else blk: {
                defer self.allocator.free(path);
                const n = self.fs.saveSafetensorsBytesNow(path, h.bytes, .ssm) catch |err| {
                    self.stats.recordFailed(h.bytes.len);
                    return err;
                };
                self.stats.recordWritten(.ssm, n);
                break :blk n;
            };
            self.point_bytes_written += sz;
            if (sz != h.bytes.len) log.warn("  [disk-cache] held point e{d}@{d} wrote {d} bytes, listed {d}\n", .{ h.id, h.pos, sz, h.bytes.len });
            return sz;
        }

        pub fn settleHeld(self: *DiskTier, s: mlx.mlx_stream) void {
            fitHeld(self, s);
        }

        pub fn fitHeld(self: *DiskTier, s: mlx.mlx_stream) void {
            while (self.held_bytes > heldCap(self)) {
                const j = for (self.held.items, 0..) |h, j| {
                    if (h.spare and index.restoringPos(self, h.id) != h.pos) break j;
                } else break;
                flushHeldAt(self, j, s) catch |err| {
                    log.warn("  [disk-cache] a held restore point could not be written: {s}; dropped\n", .{@errorName(err)});
                };
            }
            while (self.held_bytes > heldCap(self)) {
                const j = for (self.held.items, 0..) |h, j| {
                    if (index.restoringPos(self, h.id) != h.pos) break j;
                } else break;
                flushHeldAt(self, j, s) catch |err| {
                    log.warn("  [disk-cache] a held restore point could not be written: {s}; dropped\n", .{@errorName(err)});
                };
            }
        }

        pub fn flushHeld(self: *DiskTier, why: []const u8, s: mlx.mlx_stream) void {
            if (self.held.items.len == 0) return;
            var n: usize = 0;
            var bytes: u64 = 0;
            while (self.held.items.len > 0) {
                bytes += writeHeldAt(self, 0, s) catch |err| {
                    log.warn("  [disk-cache] a held restore point could not be written ({s}): {s}; dropped\n", .{ why, @errorName(err) });
                    continue;
                };
                n += 1;
            }
            log.info("  [disk-cache] wrote {d} held restore points ({d:.1} MB) on {s}\n", .{ n, mib(bytes), why });
        }

        // ── Donor sharing & hard-link forwarding wrappers ──

        pub fn chunkShareDonor(self: *DiskTier, tokens: []const u32, kv_target: u32, has_tools: bool, config: kv_quant.KVQuantConfig, media: CommitMedia, chain: []const prefix_policy.MediaSpan, skip: ?usize) ?ChunkDonor {
            if (!(self.ssd_first or self.writer != null) or !chunkShareEnabled()) return null;
            return chunkShareDonorIn(self.entries.items, self.chunk_tokens, tokens, kv_target, has_tools, config, media, chain, skip);
        }

        pub fn segmentDonor(self: *DiskTier, tokens: []const u32, kv_target: u32, has_tools: bool, config: kv_quant.KVQuantConfig, media: CommitMedia, chain: []const prefix_policy.MediaSpan) ?ChunkDonor {
            const g = self.grown orelse return null;
            if (!(self.ssd_first or self.writer != null) or !chunkShareEnabled()) return null;
            return segmentDonorIn(self.entries.items, g, self.rows_base, tokens, kv_target, has_tools, config, media, chain);
        }

        pub fn restoredSegmentSource(self: *const DiskTier, restored: ?RestoredRows, tokens: []const u32, kv_target: u32, config: kv_quant.KVQuantConfig) ?ChunkDonor {
            const g = self.grown orelse return null;
            const r = restored orelse return null;
            if (!(self.ssd_first or self.writer != null) or !chunkShareEnabled()) return null;
            return restoredSegmentSourceIn(self.entries.items, g, self.rows_base, r, tokens, kv_target, config);
        }

        pub fn restoredSource(self: *const DiskTier, restored: ?RestoredRows, tokens: []const u32, kv_target: u32, config: kv_quant.KVQuantConfig) ?ChunkDonor {
            const r = restored orelse return null;
            if (!(self.ssd_first or self.writer != null) or !chunkShareEnabled()) return null;
            return restoredSourceIn(self.entries.items, self.chunk_tokens, r, tokens, kv_target, config);
        }

        pub fn linkInheritedChunks(self: *DiskTier, d: ChunkDonor, id: u64, from: u32, chunk_sizes: *std.ArrayList(u64)) !u32 {
            return linkInheritedChunksAt(self.allocator, &self.fs, self.writer, self.root, self.entries.items, d, id, from, chunk_sizes);
        }

        pub fn linkInheritedSegments(self: *DiskTier, d: ChunkDonor, id: u64, cps: ?[]const trunk.SSMCheckpoint, kv_target: u32, from: u32, out: *std.ArrayList(u64)) !void {
            const g = self.grown orelse return;
            return linkInheritedSegmentsAt(self.allocator, &self.fs, self.writer, self.root, self.entries.items, g, d, id, cps, kv_target, from, out);
        }

        pub fn unlinkSegment(self: *DiskTier, id: u64, j: u32) void {
            unlinkSegmentAt(self.allocator, &self.fs, self.root, id, j);
        }

        pub fn chunkLanded(self: *DiskTier, abs_path: []const u8, want_size: u64) bool {
            return chunkLandedAt(&self.fs, self.writer, abs_path, want_size);
        }

        pub fn unlinkChunkRange(self: *DiskTier, id: u64, from: u32, to: u32) void {
            unlinkChunkRangeAt(self.allocator, &self.fs, self.root, id, from, to);
        }
    };
}
