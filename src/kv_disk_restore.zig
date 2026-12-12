//! SSD prefix cache lookup matching and restore paths (KV chunks, SSM/KDA points, rings, spec sidecars).
//!
//! Strictly acyclic leaf (Rank 4): depends only on `kv_disk_fs.zig`, `kv_disk_types.zig`, and `kv_disk_index.zig`,
//! taking `prefix_arch` hooks explicitly from `kv_disk_cache.zig`. Never imports `kv_disk_cache.zig`,
//! `kv_disk_persist.zig`, or `arch/prefix.zig`.

const std = @import("std");
const mlx = @import("mlx.zig");
const kv_quant = @import("kv_quant.zig");
const trunk = @import("trunk.zig");
const mlx_pages = @import("mlx_pages.zig");
const log = @import("log.zig");
const timeline = @import("timeline_trace.zig");
const disk_placement = @import("disk_placement.zig");
const vt = @import("prefix_vfs_tensors.zig");
const safetensors = @import("safetensors.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const types = @import("kv_disk_types.zig");
const kv_disk_index = @import("kv_disk_index.zig");

const mod = @This();

const KVCache = trunk.KVCache;
const IndexEntry = types.IndexEntry;
const MediaLimits = types.MediaLimits;
const Match = types.Match;
const HybridMatch = types.HybridMatch;
const RingMatch = types.RingMatch;
const SpecKind = types.SpecKind;
const SpecMeta = types.SpecMeta;
const Growth = types.Growth;
const specGrowth = types.specGrowth;
const commonPrefixLen = types.commonPrefixLen;

/// Where a point's arrays are read (`beginPoint`): for array `field` (0 a snapshot layer's `conv`, 1 its `ssm`)
/// of snapshot layer `li`, the bytes that `t` fills from the array's row `row` on, exactly its size, or null to pass
/// it over.
pub const PointSink = struct {
    ctx: *anyopaque,
    dest: *const fn (ctx: *anyopaque, li: usize, field: u1, row: usize, t: vt.Named) anyerror!?[]u8,
    /// Optional alternate snapshot layer count accepted from the point file (e.g. DSV4.1 with vs without DSpark stages).
    alt_n_layers: ?usize = null,
    /// Optional metadata callback invoked once the point file's `layers` header is validated.
    on_meta: ?*const fn (ctx: *anyopaque, file_layers: usize) anyerror!void = null,
};

/// A read's stream, and the handles a read makes without one (maps, vectors) on that stream's side until `end`. Every
/// load of the tier reads through it: a Cooler load's restore read on MLX's CPU stream crashed on a map of the other
/// side.
pub const Reading = struct {
    s: mlx.mlx_stream,
    owned_stream: bool,
    wide: ?@TypeOf(mlx.engine.widePhase()),
    scope: mlx.engine.Scope,

    pub fn end(r: Reading) void {
        if (r.wide) |w| w.end();
        r.scope.end();
        if (r.owned_stream) _ = mlx.mlx_stream_free(r.s);
    }
};

pub fn reading(arrays_on: ?mlx.mlx_stream) Reading {
    const owned = arrays_on == null;
    const s = arrays_on orelse mlx.mlx_default_cpu_stream_new();
    const wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    return .{ .s = s, .owned_stream = owned, .wide = wide, .scope = mlx.engine.enter(s) };
}

pub fn metaValue(pairs: []const vt.MetaPair, key: []const u8) ?[]const u8 {
    for (pairs) |p| if (std.mem.eql(u8, p.key, key)) return p.value;
    return null;
}

/// A point file's or a row segment's tensors handed to a `PointSink`, each at the row its array holds it from.
pub const PointRead = struct {
    sink: PointSink,
    divs: []const u32,
    span: u32,
    n_layers: usize,
    /// Validated layer count declared in the point file's header (equals `n_layers` or `sink.alt_n_layers`).
    file_layers: usize = 0,
    /// The row segments the point leans on, from its file's `grown`; null until its metadata is read.
    grown: ?u32 = null,
    /// The segment being read (1-based), 0 for the point's own file.
    segment: u32 = 0,

    pub fn meta(ctx: *anyopaque, pairs: []const vt.MetaPair) anyerror!void {
        const r: *PointRead = @ptrCast(@alignCast(ctx));
        if (r.segment > 0) return;
        const layers = metaValue(pairs, "layers") orelse return error.DiskCacheCorruptSsm;
        const recorded = std.fmt.parseInt(usize, layers, 10) catch return error.DiskCacheCorruptSsm;
        if (recorded != r.n_layers and (r.sink.alt_n_layers == null or recorded != r.sink.alt_n_layers.?)) {
            return error.DiskCacheSsmLayerMismatch;
        }
        r.file_layers = recorded;
        if (r.sink.on_meta) |cb| try cb(r.sink.ctx, recorded);
        const k = metaValue(pairs, "grown") orelse "0";
        r.grown = std.fmt.parseInt(u32, k, 10) catch return error.DiskCacheCorruptSsm;
    }

    pub fn dest(ctx: *anyopaque, t: vt.Named) anyerror!?[]u8 {
        const r: *PointRead = @ptrCast(@alignCast(ctx));
        const dot = std.mem.indexOfScalar(u8, t.key, '.') orelse return error.DiskCacheCorruptSsm;
        if (t.key[0] != 'l') return error.DiskCacheCorruptSsm;
        const li = std.fmt.parseInt(usize, t.key[1..dot], 10) catch return error.DiskCacheCorruptSsm;
        const name = t.key[dot + 1 ..];
        const field: u1 = if (std.mem.eql(u8, name, "conv")) 0 else if (std.mem.eql(u8, name, "ssm")) 1 else return error.DiskCacheCorruptSsm;
        const max_layers = if (r.file_layers > 0) r.file_layers else r.n_layers;
        if (li >= max_layers) return error.DiskCacheCorruptSsm;
        // A growing array's rows past the segments sit in the point's own file (`encodePoint`); a fixed one is whole.
        const div: u32 = if (li < r.divs.len) r.divs[li] else 0;
        const grows = div > 0 and r.span % div == 0 and t.shape.len == 2 and t.shape[0] > 0;
        const row: usize = if (r.segment > 0) blk: {
            if (!grows) return error.DiskCacheCorruptSsm;
            if (@as(u32, @intCast(t.shape[0])) != r.span / div) return error.DiskCacheCorruptSsm;
            const span_off = std.math.mul(usize, @as(usize, r.segment) - 1, r.span) catch return error.DiskCacheCorruptSsm;
            break :blk span_off / div;
        } else if (grows) blk: {
            const grown = r.grown orelse return error.DiskCacheCorruptSsm;
            if (grown == 0) break :blk 0;
            const span_off = std.math.mul(usize, @as(usize, grown), r.span) catch return error.DiskCacheCorruptSsm;
            break :blk span_off / div;
        } else 0;
        return r.sink.dest(r.sink.ctx, li, field, row, t);
    }
};

pub const LoadedSpecSnap = struct {
    snap: trunk.KVCacheSnapshot,
    base: usize,
    /// v5 in-checkpoint head half; null on every other entry.
    head_aux: ?trunk.SSMCacheEntrySnapshot = null,
    head_pos_base: c_int = 0,
    /// v8: the head's checkpoint-position leftovers. Empty on a v5..v7 sidecar, which
    /// clamps as it does today (a mid-block warm clamp declines, head starts blind).
    head_marks: trunk.QsaHeadMarkSet = .{},
};

/// False for a sidecar whose stamp is absent (written before stamps) or names other rows.
pub fn specStampMatches(loaded: *const safetensors.Loaded, prefix: []const u8, sm: SpecMeta) bool {
    var key: [8]u8 = undefined;
    var want: [48]u8 = undefined;
    const k = std.fmt.bufPrint(&key, "{s}.pos", .{prefix}) catch return false;
    const w = std.fmt.bufPrint(&want, "{d}:{d}", .{ sm.base, sm.step }) catch return false;
    const got = loaded.getMeta(k) orelse return false;
    return std.mem.eql(u8, got, w);
}

pub fn getSpecArray(loaded: *safetensors.Loaded, prefix: []const u8, kind: []const u8) ?mlx.mlx_array {
    var key_buf: [32]u8 = undefined;
    const key = std.fmt.bufPrint(&key_buf, "{s}{s}", .{ prefix, kind }) catch return null;
    return loaded.take(key);
}

// ── Top-level T-independent lookup & tensor decoding helpers ──

/// Longest usable shared prefix across persisted entries with a matching
/// (has_tools, quant) key. Same filter semantics as the RAM cache: a
/// cross-config restore would hand SDPA a wrong buffer layout.
pub fn bestMatchEntries(
    entries: []const IndexEntry,
    prompt_ids: []const u32,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
    media: MediaLimits,
) ?Match {
    _ = has_tools;
    var best_idx: ?usize = null;
    var best_usable: u32 = 0;
    for (entries, 0..) |*e, i| {
        if (e.poisoned) continue; // a failed write killed it: this is a MISS
        if (e.rings.len > 0) continue; // its chunks lack the ringed layers: `bestRingMatch`
        if (!std.meta.eql(e.quant, quant)) continue;
        const cap = media.at(e) orelse continue;
        const shared = commonPrefixLen(e.tokens, prompt_ids);
        const usable: u32 = @intCast(@min(@min(shared, e.kv_len), @as(usize, cap)));
        if (usable > best_usable) {
            best_usable = usable;
            best_idx = i;
        }
    }
    if (best_idx) |idx| return .{ .idx = idx, .usable = best_usable };
    return null;
}

/// Hybrid targets rank disk entries by their RESTORABLE position — the
/// highest SSM checkpoint at or below the usable prefix — not by the raw
/// usable length (the RAM tier's #312 lesson: a longer raw match whose
/// checkpoints sit past the divergence restores nothing, and must not
/// shadow a shorter entry with a higher restorable position). Entries
/// with no checkpoint at or below their usable prefix are skipped.
pub fn bestHybridMatchEntries(
    entries: []const IndexEntry,
    prompt_ids: []const u32,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
    limit: u32,
    media: MediaLimits,
) ?HybridMatch {
    _ = has_tools;
    var best: ?HybridMatch = null;
    for (entries, 0..) |*e, i| {
        if (e.poisoned) continue; // a failed write killed it: this is a MISS
        if (!std.meta.eql(e.quant, quant)) continue;
        const cap = media.at(e) orelse continue;
        const shared = commonPrefixLen(e.tokens, prompt_ids);
        const usable: u32 = @intCast(@min(@min(shared, e.kv_len), @min(@as(usize, limit), @as(usize, cap))));
        const cp_limit: u32 = @intCast(@min(usable, prompt_ids.len -| 1));
        const cp = kv_disk_index.highestSsmPosInSlice(e.ssm_positions, cp_limit) orelse continue;
        if (best == null or cp > best.?.cp) best = .{ .idx = i, .usable = usable, .cp = cp };
    }
    return best;
}

/// A ringed target's lookup: the entry and ring file restoring the most of `prompt_ids`
/// within `limit`. A ring file at `pos` holding `rows` serves a clamp to `at <= pos` while
/// its rows still reach a window below `at` (a full match re-forwards its last token).
pub fn bestRingMatchEntries(
    entries: []const IndexEntry,
    prompt_ids: []const u32,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
    limit: u32,
    window: u32,
    media: MediaLimits,
) ?RingMatch {
    _ = has_tools;
    var best: ?RingMatch = null;
    for (entries, 0..) |*e, i| {
        if (e.poisoned or e.rings.len == 0) continue;
        if (!std.meta.eql(e.quant, quant)) continue;
        const cap = media.at(e) orelse continue;
        const usable: u32 = @intCast(@min(@min(commonPrefixLen(e.tokens, prompt_ids), e.kv_len), @min(@as(usize, limit), @as(usize, cap))));
        if (usable == 0) continue;
        for (e.rings) |r| {
            if (r.rows == 0 or r.rows > r.pos) continue;
            const at = @min(usable, r.pos);
            const clamp: u32 = if (at == prompt_ids.len and at > 1) at - 1 else at;
            const low = r.pos - r.rows;
            if (clamp < low or clamp - low < @min(clamp, window)) continue;
            if (best == null or at > best.?.at) best = .{ .idx = i, .pos = r.pos, .at = at };
        }
    }
    return best;
}

/// Which of the ascending restore points `steps` of a cache holding `tokens` an intact entry
/// keeps a ring file for.
pub fn ringPointsHeldEntries(
    entries: []const IndexEntry,
    tokens: []const u32,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
    steps: []const usize,
    held: []bool,
    media: MediaLimits,
) void {
    _ = has_tools;
    @memset(held, false);
    for (entries) |*e| {
        if (e.poisoned or e.rings.len == 0) continue;
        if (!std.meta.eql(e.quant, quant)) continue;
        const cap = media.at(e) orelse continue;
        const common = @min(commonPrefixLen(e.tokens, tokens), @as(usize, cap));
        for (steps, held) |step, *h| {
            if (h.* or step > common or step > e.kv_len) continue;
            for (e.rings) |r| {
                if (r.pos == step) h.* = true;
            }
        }
    }
}

/// Load ring file `pos` as a checkpoint snapshot (`KVCache.ringCheckpoint`'s shape): each
/// ringed layer's rows `[pos - rows, pos)`, every other layer empty.
pub fn loadRingFileFromFs(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    root: []const u8,
    arrays_on: ?mlx.mlx_stream,
    id: u64,
    pos: u32,
    n_layers: usize,
    quant: kv_quant.KVQuantConfig,
    window: u32,
) !trunk.KVCacheSnapshot {
    const rd = reading(arrays_on);
    defer rd.end();
    const cpu = rd.s;
    const path = try std.fmt.allocPrint(allocator, "{s}/e{d}/r{d:0>7}.safetensors", .{ root, id, pos });
    defer allocator.free(path);
    if (fs.size(path) == null) return error.DiskCacheNoCheckpoint;
    var loaded = try fs.loadTensors(path, cpu);
    defer loaded.deinit();
    const layers_s = loaded.getMeta("layers") orelse return error.DiskCacheCorruptRing;
    const recorded = std.fmt.parseInt(usize, layers_s, 10) catch return error.DiskCacheCorruptRing;
    if (recorded != n_layers) return error.DiskCacheCorruptRing;

    const entries = try allocator.alloc(trunk.KVCacheEntry, n_layers);
    for (entries) |*en| en.* = trunk.newEmptyKVEntry();
    var cp: trunk.KVCacheSnapshot = .{ .entries = entries, .step = pos, .allocator = allocator, .config = quant, .swa_ring_window = window };
    errdefer cp.deinit();
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    const kinds: []const []const u8 = if (quant.scheme == .off) &.{ "k", "v" } else &.{ "k", "v", "ks", "kb", "vs", "vb" };
    var key_buf: [32]u8 = undefined;
    for (entries, 0..) |*en, li| {
        const slots = [_]*mlx_pages.InPlace{ &en.keys, &en.values, &en.keys_scales, &en.keys_biases, &en.values_scales, &en.values_biases };
        for (kinds, 0..) |kind, ki| {
            const key = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind });
            const arr = loaded.take(key) orelse {
                if (ki == 0) break; // not a ringed layer
                return error.DiskCacheCorruptRing;
            };
            slots[ki].deinit();
            slots[ki].* = mlx_pages.InPlace.adopt(arr, .ring);
            const shape = mlx.getShape(arr);
            if (shape.len != 4 or shape[2] <= 0 or shape[2] > pos) return error.DiskCacheCorruptRing;
            const rows: usize = @intCast(shape[2]);
            if (ki == 0) {
                en.initialized = true;
                en.ringed = true;
                en.offset = rows;
                en.base = pos - rows;
            } else if (rows != en.offset) return error.DiskCacheCorruptRing;
            _ = mlx.mlx_vector_array_append_value(vec, arr);
        }
    }
    if (mlx.mlx_vector_array_size(vec) == 0) return error.DiskCacheCorruptRing;
    // A CHECKED eval: lazy Load reads the file here, so corruption surfaces before install.
    try mlx.check(mlx.mlx_eval(vec));
    return cp;
}

/// Does entry `e`'s `tokens.bin` still begin with the `n` tokens its index matched? The index
/// is read once, at scan or commit; the rows a restore serves must be the ones recorded for it.
pub fn tokenRecordMatchesFs(allocator: std.mem.Allocator, fs: *const kv_disk_fs.Fs, root: []const u8, e: *const IndexEntry, n: u32) !bool {
    const path = try std.fmt.allocPrint(allocator, "{s}/e{d}/tokens.bin", .{ root, e.id });
    defer allocator.free(path);
    return fs.startsWith(path, std.mem.sliceAsBytes(e.tokens[0..n]));
}

/// The rows a restored layer's buffers hold for `limit` restored rows: on MLX the page grid of every kind's row
/// bytes, read off chunk 0 (`KVCache.heldRows`, which the cache's later grows take), so the fill and the request's
/// appends write in place. The engine of our own holds `limit`.
pub fn restoredRowsFromChunk(chunk0: *const safetensors.Loaded, li: usize, kinds: []const []const u8, limit: u32, s: mlx.mlx_stream) !u64 {
    if (mlx.engine.isStream(s)) return limit;
    var parts: [6]u64 = @splat(0);
    var key_buf: [32]u8 = undefined;
    for (kinds, 0..) |kind, ki| {
        const key = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind });
        const arr = chunk0.get(key) orelse return limit;
        const sh = mlx.getShape(arr);
        if (sh.len != 4 or sh[0] <= 0 or sh[1] <= 0 or sh[3] <= 0) return error.DiskCacheCorruptChunk;
        const elems = std.math.mul(u64, @as(u64, @intCast(sh[0])) * @as(u64, @intCast(sh[1])), @as(u64, @intCast(sh[3]))) catch return error.DiskCacheCorruptChunk;
        parts[ki] = std.math.mul(u64, elems, mlx.mlx_array_itemsize(arr)) catch return error.DiskCacheCorruptChunk;
    }
    return trunk.KVCache.heldRows(0, limit, .{ .end = limit }, parts[0..kinds.len]);
}

/// Decode one loaded KV chunk into per-layer in-place buffers and evaluate/sync it on `s`.
fn applyKvChunkToBuffers(
    loaded: *safetensors.Loaded,
    chunk_i: u32,
    c0: u64,
    need: u64,
    limit: u32,
    n_layers: usize,
    kinds: []const []const u8,
    dsts: []mlx_pages.InPlace,
    present: []bool,
    s: mlx.mlx_stream,
) !void {
    const chunk_arrays = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(chunk_arrays);

    var key_buf: [32]u8 = undefined;
    for (0..n_layers) |li| {
        const rows_held: c_int = if (chunk_i == 0) @intCast(try restoredRowsFromChunk(loaded, li, kinds, limit, s)) else 0;
        for (kinds, 0..) |kind, ki| {
            const key = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind });
            var arr = loaded.take(key) orelse {
                // A layer holds KV in every chunk or in none.
                if (ki == 0 and !present[li]) break;
                return error.DiskCacheCorruptChunk;
            };
            defer if (arr.ctx != null) {
                _ = mlx.mlx_array_free(arr);
            };
            if (ki == 0) {
                if (chunk_i == 0) present[li] = true;
                if (!present[li]) return error.DiskCacheCorruptChunk;
            }
            // Crash-tolerance: a chunk file may hold MORE positions
            // than meta.json committed to (rewrite raced a crash).
            // Slice down to the committed range; never trust the file.
            const shape = mlx.getShape(arr);
            if (shape.len != 4 or shape[0] <= 0 or shape[1] <= 0 or shape[2] <= 0 or shape[3] <= 0) return error.DiskCacheCorruptChunk;
            const have: u64 = @intCast(shape[2]);
            if (have < need) return error.DiskCacheCorruptChunk;
            if (have > need) {
                var sliced = mlx.mlx_array_new();
                const st_i = [_]c_int{ 0, 0, 0, 0 };
                const sp_i = [_]c_int{ shape[0], shape[1], @intCast(need), shape[3] };
                const sd_i = [_]c_int{ 1, 1, 1, 1 };
                const rc = mlx.mlx_slice(&sliced, arr, &st_i, 4, &sp_i, 4, &sd_i, 4, s);
                _ = mlx.mlx_array_free(arr);
                arr = .{};
                if (rc != 0) {
                    _ = mlx.mlx_array_free(sliced);
                    return mlx.check(rc);
                }
                arr = sliced;
            }
            const dst = &dsts[li * kinds.len + ki];
            const rows = mlx.getShape(arr);
            if (chunk_i == 0) {
                const made = try mlx_pages.inPlaceBuffer(&.{ rows[0], rows[1], rows_held, rows[3] }, mlx.mlx_array_dtype(arr), s);
                dst.deinit();
                dst.* = made;
            }
            const dshape = mlx.getShape(dst.array);
            if (dshape.len != 4 or dshape[0] != rows[0] or dshape[1] != rows[1] or dshape[3] != rows[3] or
                mlx.mlx_array_dtype(arr) != mlx.mlx_array_dtype(dst.array))
                return error.DiskCacheCorruptChunk;
            var updated = mlx.mlx_array_new();
            const st = [_]c_int{ 0, 0, @intCast(c0), 0 };
            const sp = [_]c_int{ rows[0], rows[1], @intCast(c0 + need), rows[3] };
            const next = dst.write(&updated, arr, &st, &sp, s) catch |err| {
                _ = mlx.mlx_array_free(updated);
                return err;
            };
            _ = mlx.mlx_array_free(dst.array);
            dst.* = next;
            _ = mlx.mlx_vector_array_append_value(chunk_arrays, updated);
        }
    }
    // A CHECKED eval: lazy Load reads the file here, so a corrupt chunk surfaces its MLX
    // error before install and the caller falls back to cold prefill.
    try mlx.check(mlx.mlx_eval(chunk_arrays));
    // An eval returns before its command buffer lets go of the filled buffers; the next write
    // into a still-held buffer copies all of it instead of donating, so drain the stream first.
    _ = mlx.mlx_synchronize(s);
}

/// Install filled in-place KV buffers into `cache`. Mirrors `KVCache.restore`: views stay empty,
/// offset/initialized set, step = limit.
fn installRestoredKv(cache: *KVCache, dsts: []mlx_pages.InPlace, present: []const bool, kinds_len: usize, limit: u32) void {
    for (cache.entries, 0..) |*dst, li| {
        trunk.resetKVEntry(dst);
        if (!present[li]) continue;
        const slots = [_]*mlx_pages.InPlace{ &dst.keys, &dst.values, &dst.keys_scales, &dst.keys_biases, &dst.values_scales, &dst.values_biases };
        for (slots[0..kinds_len], dsts[li * kinds_len ..][0..kinds_len]) |slot, *filled| {
            slot.deinit();
            slot.* = filled.*;
            filled.* = .none;
        }
        dst.offset = limit;
        dst.initialized = true;
    }
    cache.step = limit;
}

/// Rebuilds a point's growing arrays: the entry's first `k` row segments in order, then the rows the point's own
/// file kept. An array the segments do not hold is a fixed one and stays as loaded.
pub fn joinGrownSegmentsFromFs(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    root: []const u8,
    arrays_on: ?mlx.mlx_stream,
    id: u64,
    k: u32,
    layers: []trunk.SSMCacheEntrySnapshot,
) !void {
    if (k == 0) return;
    const rd = reading(arrays_on);
    defer rd.end();
    const cpu = rd.s;
    // pieces[2 * li + f]: layer li's conv (f = 0) or ssm (f = 1) rows from each segment.
    const pieces = try allocator.alloc(mlx.mlx_vector_array, 2 * layers.len);
    defer allocator.free(pieces);
    for (pieces) |*p| p.* = mlx.mlx_vector_array_new();
    defer for (pieces) |p| {
        _ = mlx.mlx_vector_array_free(p);
    };
    const expected = try allocator.alloc(bool, 2 * layers.len);
    defer allocator.free(expected);
    @memset(expected, false);
    var expected_count: usize = 0;
    var key_buf: [32]u8 = undefined;
    for (1..@as(usize, k) + 1) |j| {
        const path = try std.fmt.allocPrint(allocator, "{s}/e{d}/g{d:0>5}.safetensors", .{ root, id, j });
        defer allocator.free(path);
        if (fs.size(path) == null) return error.DiskCacheNoCheckpoint;
        var loaded = try fs.loadTensors(path, cpu);
        defer loaded.deinit();
        var matched: usize = 0;
        for (0..layers.len) |li| for ([_][]const u8{ "conv", "ssm" }, 0..) |name, f| {
            const key = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, name });
            const slot = 2 * li + f;
            if (loaded.get(key)) |piece| {
                if (j == 1) {
                    expected[slot] = true;
                    expected_count += 1;
                } else if (!expected[slot]) {
                    return error.DiskCacheCorruptSsm;
                }
                matched += 1;
                try mlx.check(mlx.mlx_vector_array_append_value(pieces[slot], piece));
            } else if (j > 1 and expected[slot]) {
                return error.DiskCacheCorruptSsm;
            }
        };
        if (expected_count == 0 or loaded.tensors.count() != matched) return error.DiskCacheCorruptSsm;
    }
    for (layers, 0..) |*l, li| for ([_]*mlx.mlx_array{ &l.conv_state, &l.ssm_state }, 0..) |dst, f| {
        const vec = pieces[2 * li + f];
        if (mlx.mlx_vector_array_size(vec) == 0) continue;
        if (dst.ctx != null and mlx.mlx_array_size(dst.*) > 0) try mlx.check(mlx.mlx_vector_array_append_value(vec, dst.*));
        var joined = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(joined);
        try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 0, cpu));
        _ = mlx.mlx_array_free(dst.*);
        dst.* = joined;
    };
}

const DecodedSsm = struct {
    cp: trunk.SSMCheckpoint,
    has_qsa_rows_meta: bool,
    grown_k: ?u32,
};

/// Decode a loaded SSM safetensors container into a transient `SSMCheckpoint` (before grown segment join & eval).
/// Accepts `alt_n_layers` when non-null (used for cross-`dspark` DSV4.1 restores where stage rings may be present/absent).
fn decodeSsmLoaded(allocator: std.mem.Allocator, loaded: *safetensors.Loaded, pos: u32, n_layers: usize, alt_n_layers: ?usize) !DecodedSsm {
    const layers_s = loaded.getMeta("layers") orelse return error.DiskCacheCorruptSsm;
    const recorded = std.fmt.parseInt(usize, layers_s, 10) catch return error.DiskCacheCorruptSsm;
    if (recorded != n_layers and (alt_n_layers == null or recorded != alt_n_layers.?)) {
        return error.DiskCacheSsmLayerMismatch;
    }
    const init_str = loaded.getMeta("init") orelse return error.DiskCacheCorruptSsm;

    const layers = try allocator.alloc(trunk.SSMCacheEntrySnapshot, recorded);
    for (layers) |*l| l.* = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    };
    var cp: trunk.SSMCheckpoint = .{ .pos = pos, .layers = layers };
    errdefer cp.deinit(allocator);

    // Absent key = null state (plain-attention layers in the hybrid have
    // neither) — that's a valid shape, not corruption.
    var key_buf: [32]u8 = undefined;
    for (layers, 0..) |*l, li| {
        if (loaded.take(try std.fmt.bufPrint(&key_buf, "l{d}.conv", .{li}))) |conv| l.conv_state = conv;
        if (loaded.take(try std.fmt.bufPrint(&key_buf, "l{d}.ssm", .{li}))) |ssm| l.ssm_state = ssm;
        if (loaded.take(try std.fmt.bufPrint(&key_buf, "l{d}.aux", .{li}))) |aux| l.aux_state = aux;
        if (loaded.take(try std.fmt.bufPrint(&key_buf, "l{d}.pooled", .{li}))) |pooled| l.qsa_pooled = pooled;
        if (loaded.get(try std.fmt.bufPrint(&key_buf, "l{d}.ple", .{li}))) |ple| {
            if (mlx.mlx_array_dtype(ple) != .uint32 or mlx.mlx_array_size(ple) != 9) return error.DiskCacheCorruptSsm;
            try mlx.check(mlx.mlx_array_eval(ple));
            const d = mlx.mlx_array_data_uint32(ple) orelse return error.DiskCacheCorruptSsm;
            l.ple_prev_valid = d[0] != 0;
            for (0..8) |i| l.ple_prev[i] = d[1 + i];
        }
    }
    if (loaded.getMeta("qsa_ratio")) |ratio_s| {
        const ratio = std.fmt.parseInt(c_int, ratio_s, 10) catch return error.DiskCacheCorruptSsm;
        if (ratio <= 0) return error.DiskCacheCorruptSsm;
        for (layers) |*l| l.qsa_ratio = ratio;
    }
    var has_qsa_rows_meta = false;
    if (loaded.getMeta("qsa_rows")) |rows_s| {
        const rows = std.fmt.parseInt(c_int, rows_s, 10) catch return error.DiskCacheCorruptSsm;
        if (rows < 0) return error.DiskCacheCorruptSsm;
        for (layers) |*l| l.qsa_rows = rows;
        has_qsa_rows_meta = true;
    }

    // `initialized=true` with both states null is a valid shape, so the
    // flags can't derive from tensor presence — they ride the metadata.
    var it = std.mem.tokenizeScalar(u8, init_str, ',');
    while (it.next()) |tok| {
        const li = std.fmt.parseInt(usize, tok, 10) catch return error.DiskCacheCorruptSsm;
        if (li >= recorded) return error.DiskCacheCorruptSsm;
        layers[li].initialized = true;
    }

    const grown_k: ?u32 = if (loaded.getMeta("grown")) |grown_s|
        std.fmt.parseInt(u32, grown_s, 10) catch return error.DiskCacheCorruptSsm
    else
        null;

    return .{ .cp = cp, .has_qsa_rows_meta = has_qsa_rows_meta, .grown_k = grown_k };
}

/// Materialize all checkpoint arrays with a checked eval so lazy safetensors load errors surface before install.
fn evalSsmLayers(layers: []const trunk.SSMCacheEntrySnapshot) !void {
    const vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(vec);
    var count: usize = 0;
    for (layers) |*l| {
        inline for (.{ l.conv_state, l.ssm_state, l.aux_state, l.qsa_pooled }) |arr| {
            if (arr.ctx != null) {
                _ = mlx.mlx_vector_array_append_value(vec, arr);
                count += 1;
            }
        }
    }
    if (count > 0) try mlx.check(mlx.mlx_eval(vec));
}

/// `tail`'s tensors with each growing one's `n` segments of entry `id` put back in front of its rows, as a new
/// `Loaded` (preserving `tail`'s metadata) the caller owns. Null when a segment is unreadable or lacks a tensor.
pub fn joinSegmentsFromFs(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    root: []const u8,
    tail: *const safetensors.Loaded,
    id: u64,
    letter: u8,
    n: usize,
    growthOf: *const fn ([]const u8, u32) ?Growth,
    ratio: u32,
    cpu: mlx.mlx_stream,
) ?safetensors.Loaded {
    const segs = allocator.alloc(safetensors.Loaded, n) catch return null;
    defer allocator.free(segs);
    var loaded_n: usize = 0;
    defer for (segs[0..loaded_n]) |*m| m.deinit();
    for (segs, 0..) |*m, j| {
        const path = std.fmt.allocPrint(allocator, "{s}/e{d}/{c}{d:0>5}.safetensors", .{ root, id, letter, j }) catch return null;
        defer allocator.free(path);
        m.* = fs.loadTensors(path, cpu) catch return null;
        loaded_n += 1;
    }
    var out = safetensors.Loaded.init(allocator);
    var ok = false;
    defer if (!ok) out.deinit();
    {
        var mit = tail.meta.iterator();
        while (mit.next()) |e| out.putMeta(e.key_ptr.*, e.value_ptr.*) catch return null;
    }
    {
        var tit = tail.tensors.iterator();
        while (tit.next()) |e| {
            const k = e.key_ptr.*;
            const val = e.value_ptr.*;
            if (val.ctx == null or growthOf(k, ratio) != null) continue;
            out.putRetained(k, val) catch return null;
        }
    }
    if (n > 0) {
        // Every growing key present in `tail` must also exist in `segs[0]`, or a corrupt segment would drop it.
        var tail_it = tail.tensors.iterator();
        while (tail_it.next()) |te| {
            if (te.value_ptr.ctx == null) continue;
            if (growthOf(te.key_ptr.*, ratio) != null and segs[0].get(te.key_ptr.*) == null) return null;
        }
        var tit = segs[0].tensors.iterator();
        while (tit.next()) |e| {
            const k = e.key_ptr.*;
            const g = growthOf(k, ratio) orelse continue;
            const vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(vec);
            for (segs) |*m| {
                const part = m.get(k) orelse return null;
                _ = mlx.mlx_vector_array_append_value(vec, part);
            }
            if (tail.get(k)) |rest| _ = mlx.mlx_vector_array_append_value(vec, rest);
            var whole = mlx.mlx_array_new();
            mlx.check(mlx.mlx_concatenate_axis(&whole, vec, @intCast(g.axis), cpu)) catch {
                _ = mlx.mlx_array_free(whole);
                return null;
            };
            out.put(k, whole) catch {
                _ = mlx.mlx_array_free(whole);
                return null;
            };
        }
    }
    ok = true;
    return out;
}

/// Load one persisted spec snapshot from `fs` for entry `e` (caller has already drained `e`).
pub fn loadSpecSnapFromFs(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    root: []const u8,
    arrays_on: ?mlx.mlx_stream,
    e: *const IndexEntry,
    which: SpecKind,
    expected_layers: usize,
    target_config: kv_quant.KVQuantConfig,
) ?LoadedSpecSnap {
    const meta = (switch (which) {
        .dflash => e.spec_dflash,
        .mtp => e.spec_mtp,
    }) orelse return null;
    if (meta.layers != expected_layers) return null;
    const step_i = std.math.cast(c_int, meta.step) orelse return null;
    if (!std.meta.eql(meta.quant, target_config)) {
        log.info("  [disk-cache] spec sidecar declined (quant mismatch)\n", .{});
        return null;
    }

    const rd = reading(arrays_on);
    defer rd.end();
    const cpu = rd.s;
    defer if (mlx.engine.isStream(cpu)) mlx.engine.trim();
    const path = std.fmt.allocPrint(allocator, "{s}/e{d}/spec.safetensors", .{ root, e.id }) catch return null;
    defer allocator.free(path);
    var loaded = fs.loadTensors(path, cpu) catch return null;
    defer loaded.deinit();
    if (which == .mtp and e.spec_segs.len > 0) {
        const ratio: u32 = if (meta.head) |h| @intCast(@max(h.ratio, 1)) else 1;
        const joined = joinSegmentsFromFs(allocator, fs, root, &loaded, e.id, 'p', e.spec_segs.len, specGrowth, ratio, cpu) orelse {
            log.info("  [disk-cache] spec sidecar declined (a segment is unreadable)\n", .{});
            return null;
        };
        loaded.deinit();
        loaded = joined;
    }

    const prefix: []const u8 = switch (which) {
        .dflash => "d",
        .mtp => "m",
    };
    if (!specStampMatches(&loaded, prefix, meta)) {
        log.info("  [disk-cache] spec sidecar declined (stamp mismatch)\n", .{});
        return null;
    }
    const kinds: []const []const u8 = if (meta.quant.scheme == .off)
        &.{ "k", "v" }
    else
        &.{ "k", "v", "ks", "kb", "vs", "vb" };

    const entries = allocator.alloc(trunk.KVCacheEntry, expected_layers) catch return null;
    for (entries) |*en| en.* = trunk.newEmptyKVEntry();
    var snap: trunk.KVCacheSnapshot = .{
        .entries = entries,
        .step = meta.step,
        .allocator = allocator,
        .config = meta.quant,
    };
    var ok = true;
    var key_buf: [32]u8 = undefined;
    outer: for (entries, 0..) |*en, li| {
        for (kinds, 0..) |kind, ki| {
            const key = std.fmt.bufPrint(&key_buf, "{s}{d}.{s}", .{ prefix, li, kind }) catch {
                ok = false;
                break :outer;
            };
            const arr = loaded.take(key) orelse {
                if (ki == 0) continue :outer; // layer absent — stays uninitialized
                ok = false; // partial layer = corrupt
                break :outer;
            };
            const sh = mlx.getShape(arr);
            if (sh.len != 4 or sh[2] < step_i) {
                _ = mlx.mlx_array_free(arr);
                ok = false;
                break :outer;
            }
            // transfer the +1 handed by _get, replacing the empty handle
            switch (ki) {
                0 => {
                    _ = mlx.mlx_array_free(en.keys.array);
                    en.keys = mlx_pages.InPlace.adopt(arr, .paged);
                },
                1 => {
                    _ = mlx.mlx_array_free(en.values.array);
                    en.values = mlx_pages.InPlace.adopt(arr, .paged);
                },
                2 => {
                    _ = mlx.mlx_array_free(en.keys_scales.array);
                    en.keys_scales = mlx_pages.InPlace.adopt(arr, .paged);
                },
                3 => {
                    _ = mlx.mlx_array_free(en.keys_biases.array);
                    en.keys_biases = mlx_pages.InPlace.adopt(arr, .paged);
                },
                4 => {
                    _ = mlx.mlx_array_free(en.values_scales.array);
                    en.values_scales = mlx_pages.InPlace.adopt(arr, .paged);
                },
                5 => {
                    _ = mlx.mlx_array_free(en.values_biases.array);
                    en.values_biases = mlx_pages.InPlace.adopt(arr, .paged);
                },
                else => unreachable,
            }
        }
        en.offset = meta.step;
        en.initialized = true;
    }
    if (!ok) {
        snap.deinit();
        return null;
    }
    // Checked eval: a corrupt file surfaces its MLX error HERE (lazy Load
    // reads data at eval), not mid-forward after the restore.
    {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        var count: usize = 0;
        for (entries) |*en| {
            if (!en.initialized) continue;
            _ = mlx.mlx_vector_array_append_value(vec, en.keys.array);
            _ = mlx.mlx_vector_array_append_value(vec, en.values.array);
            if (meta.quant.scheme != .off) {
                _ = mlx.mlx_vector_array_append_value(vec, en.keys_scales.array);
                _ = mlx.mlx_vector_array_append_value(vec, en.keys_biases.array);
                _ = mlx.mlx_vector_array_append_value(vec, en.values_scales.array);
                _ = mlx.mlx_vector_array_append_value(vec, en.values_biases.array);
            }
            count += 1;
        }
        if (count == 0) {
            snap.deinit();
            return null;
        }
        mlx.check(mlx.mlx_eval(vec)) catch {
            snap.deinit();
            return null;
        };
    }
    // v5 head half, best-effort: a pre-v5 sidecar returns none and the head declines the adoption.
    var head_aux: ?trunk.SSMCacheEntrySnapshot = null;
    var head_pos_base: c_int = 0;
    var head_marks: trunk.QsaHeadMarkSet = .{};
    if (meta.head) |hm| head: {
        const aux = getSpecArray(&loaded, prefix, "h.aux") orelse break :head;
        var snap_aux: trunk.SSMCacheEntrySnapshot = .{
            .conv_state = mlx.mlx_array_new(),
            .ssm_state = mlx.mlx_array_new(),
            .initialized = true,
            .aux_state = aux,
            .qsa_ratio = hm.ratio,
        };
        if (hm.pooled) {
            snap_aux.qsa_pooled = getSpecArray(&loaded, prefix, "h.pooled") orelse {
                trunk.ssmSnapshotDeinit(&snap_aux);
                break :head;
            };
        }
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, snap_aux.aux_state);
        if (snap_aux.qsa_pooled.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, snap_aux.qsa_pooled);
        mlx.check(mlx.mlx_eval(vec)) catch {
            trunk.ssmSnapshotDeinit(&snap_aux);
            break :head;
        };
        snap_aux.qsa_rows = hm.rows;
        head_aux = snap_aux;
        head_pos_base = hm.pos_base;
        for (hm.marks[0..hm.mark_count], 0..) |pos, mi| {
            var kind_buf: [16]u8 = undefined;
            const kind = std.fmt.bufPrint(&kind_buf, "h.lv{d}", .{mi}) catch break;
            const arr = getSpecArray(&loaded, prefix, kind) orelse break;
            const one = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(one);
            _ = mlx.mlx_vector_array_append_value(one, arr);
            mlx.check(mlx.mlx_eval(one)) catch {
                _ = mlx.mlx_array_free(arr);
                break;
            };
            head_marks.put(pos, arr);
        }
    }
    return .{ .snap = snap, .base = meta.base, .head_aux = head_aux, .head_pos_base = head_pos_base, .head_marks = head_marks };
}

fn validateHooks(comptime DiskTier: type, comptime prefix_arch: type) void {
    const required_fields = .{
        "allocator",
        "root",
        "chunk_tokens",
        "entries",
        "held",
        "fs",
        "arrays_on",
        "grown",
        "points_hold_state",
        "restoring",
        "last_point_held",
        "chunks_loaded_last",
    };
    inline for (required_fields) |field| {
        if (!@hasField(DiskTier, field)) {
            @compileError("kv_disk_restore.Ops: DiskTier missing required field '" ++ field ++ "'");
        }
    }
    if (!@hasDecl(prefix_arch, "aux")) @compileError("kv_disk_restore.Ops: prefix_arch missing required decl 'aux'");
    if (!@hasDecl(prefix_arch, "disk")) @compileError("kv_disk_restore.Ops: prefix_arch missing required decl 'disk'");
    inline for (.{ "checkpointHasQsaPooled", "checkpointQsaCoversPos", "ssmFreeQsaState", "applyQsaHistoryAt", "snapshotHasQsaHistory" }) |hook| {
        if (!@hasDecl(prefix_arch.aux, hook)) {
            @compileError("kv_disk_restore.Ops: prefix_arch.aux missing required decl '" ++ hook ++ "'");
        }
    }
    inline for (.{ "qsaHistoryRowsOf", "loadQsaHistoryFile" }) |hook| {
        if (!@hasDecl(prefix_arch.disk, hook)) {
            @compileError("kv_disk_restore.Ops: prefix_arch.disk missing required decl '" ++ hook ++ "'");
        }
    }
}

pub fn Ops(comptime DiskTier: type, comptime prefix_arch: type) type {
    const index = kv_disk_index.Ops(DiskTier);
    return struct {
        comptime {
            validateHooks(DiskTier, prefix_arch);
        }

        pub const PointRead = mod.PointRead;
        pub const metaValue = mod.metaValue;
        pub const Reading = mod.Reading;
        pub const specStampMatches = mod.specStampMatches;
        pub const getSpecArray = mod.getSpecArray;

        // ── Lookup ──

        pub fn bestMatch(self: *const DiskTier, prompt_ids: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, media: MediaLimits) ?Match {
            return bestMatchEntries(self.entries.items, prompt_ids, has_tools, quant, media);
        }

        pub fn bestHybridMatch(self: *const DiskTier, prompt_ids: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, limit: u32, media: MediaLimits) ?HybridMatch {
            return bestHybridMatchEntries(self.entries.items, prompt_ids, has_tools, quant, limit, media);
        }

        pub fn bestRingMatch(self: *const DiskTier, prompt_ids: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, limit: u32, window: u32, media: MediaLimits) ?RingMatch {
            return bestRingMatchEntries(self.entries.items, prompt_ids, has_tools, quant, limit, window, media);
        }

        pub fn ringPointsHeld(self: *const DiskTier, tokens: []const u32, has_tools: bool, quant: kv_quant.KVQuantConfig, steps: []const usize, held: []bool, media: MediaLimits) void {
            ringPointsHeldEntries(self.entries.items, tokens, has_tools, quant, steps, held, media);
        }

        /// Rebuild `entries[idx]` at `len` into a ringed cache: the chunked layers up to `len`, then
        /// ring file `pos` (>= len) under the ringed layers (`KVCache.restoreRing`), clamped to
        /// `len`. On error the cache may be half-rebuilt; the caller resets it.
        pub fn restoreIntoRinged(self: *DiskTier, cache: *KVCache, idx: usize, pos: u32, len: u32, s: mlx.mlx_stream) !void {
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            defer if (mlx.engine.isStream(s)) mlx.engine.trim();
            // Callers swallow a restore failure and prefill cold; the latch it raised must not fail that prefill.
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            if (len == 0 or len > pos) return error.DiskCacheNoCheckpoint;
            const known = for (e.rings) |r| {
                if (r.pos == pos) break true;
            } else false;
            if (!known) return error.DiskCacheNoCheckpoint;
            // Loaded FIRST, so a corrupt file fails before the cache is touched.
            var cp = try loadRingFile(self, e.id, pos, cache.entries.len, e.quant, cache.swa_ring_window);
            defer cp.deinit();
            const all_ringed = for (cp.entries) |*src| {
                if (!src.initialized) break false;
            } else true;
            try restoreKvIntoImpl(self, cache, e, len, all_ringed, s);
            for (cache.entries, cp.entries) |*dst, *src| {
                if (src.initialized and dst.initialized) return error.DiskCacheCorruptRing;
            }
            try cache.restoreRing(&cp);
            try cache.truncate(len, s);
            e.last_used = index.bump(self);
            e.meta_dirty = true;
        }

        pub fn loadRingFile(self: *DiskTier, id: u64, pos: u32, n_layers: usize, quant: kv_quant.KVQuantConfig, window: u32) !trunk.KVCacheSnapshot {
            return loadRingFileFromFs(self.allocator, &self.fs, self.root, self.arrays_on, id, pos, n_layers, quant, window);
        }

        /// Rebuild the persisted KV state of `entries[idx]` into `cache`:
        /// per-layer chunk tensors are loaded (CPU stream), concatenated along
        /// the sequence axis, and installed as the cache's storage buffers.
        /// Views are left empty — identical contract to `KVCache.restore` (the
        /// next `update`/`truncate` rebuilds them). Returns kv_len.
        pub fn restoreInto(self: *DiskTier, cache: *KVCache, idx: usize, s: mlx.mlx_stream) !u32 {
            const kv_len = self.entries.items[idx].kv_len;
            try restorePrefixInto(self, cache, idx, kv_len, s);
            return kv_len;
        }

        /// Rebuild ONLY positions [0, limit) of `entries[idx]` — `limit` must be
        /// ≤ its kv_len. A short shared prefix against a long stored entry then
        /// reads just the chunks covering `limit` instead of the whole entry.
        pub fn restorePrefixInto(self: *DiskTier, cache: *KVCache, idx: usize, limit: u32, s: mlx.mlx_stream) !void {
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            defer if (mlx.engine.isStream(s)) mlx.engine.trim();
            // Callers swallow a restore failure and prefill cold; the latch it raised must not fail that prefill.
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            // This entry's staged chunks must be on disk before the readback.
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            const tl_on = timeline.enabled();
            const t_rd = if (tl_on) timeline.nowNs() else 0;
            try restoreKvInto(self, cache, e, limit, s);
            if (tl_on) {
                const now = timeline.nowNs();
                if (now > t_rd) timeline.recordSsdSpan("ssd.kvp_read", now - t_rd, -1, e.bytes);
            }
            e.last_used = index.bump(self);
            // Deferred to a VFS `.touch` on shutdown so read-only hits perform zero disk writes.
            e.meta_dirty = true;
        }

        /// Phase 3 hybrid variant: rebuild the KV prefix covering [0, cp_pos)
        /// AND install the SSM state persisted at `cp_pos` into `ssm_entries`.
        pub fn restoreIntoHybrid(
            self: *DiskTier,
            cache: *KVCache,
            ssm_entries: []trunk.SSMCacheEntry,
            idx: usize,
            cp_pos: u32,
            s: mlx.mlx_stream,
        ) !u32 {
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            // LIFO: trim after `qsa_overlay` and `cp` deinit so temporary restore buffers return to Metal.
            defer if (mlx.engine.isStream(s)) mlx.engine.trim();
            // Callers swallow a restore failure and prefill cold; the latch it raised must not fail that prefill.
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            if (cp_pos == 0 or cp_pos > e.kv_len) return error.DiskCacheNoCheckpoint;
            if (std.mem.indexOfScalar(u32, e.ssm_positions, cp_pos) == null) return error.DiskCacheNoCheckpoint;
            // Load the checkpoint FIRST (transient, no side effects on the live
            // state) so a corrupt/missing file fails before the cache is touched.
            var cp = try loadSsmFile(self, e.id, cp_pos, ssm_entries.len);
            defer cp.deinit(self.allocator);
            const want_rows = prefix_arch.disk.qsaHistoryRowsOf(&cp);
            // The overlay is owed unless the pooled bank is on THIS checkpoint: every checkpoint
            // carries its own raw leftover, and a mid-block one (backoff 30) is not the bank's home.
            const snap_has_pooled = prefix_arch.aux.checkpointHasQsaPooled(&cp);
            var qsa_overlay: ?trunk.SSMCheckpoint = null;
            defer if (qsa_overlay) |*q| q.deinit(self.allocator);
            if ((want_rows > 0 or e.qsa_history_rows > 0) and !snap_has_pooled) {
                var hist = prefix_arch.disk.loadQsaHistoryFile(self, e.id, ssm_entries.len) catch return error.DiskCacheQsaHistoryGap;
                if (!prefix_arch.aux.checkpointQsaCoversPos(&cp, &hist, cp_pos)) {
                    hist.deinit(self.allocator);
                    return error.DiskCacheQsaHistoryGap;
                }
                qsa_overlay = hist;
            } else if (!snap_has_pooled and e.ssm_positions.len > 0) {
                const latest = e.ssm_positions[e.ssm_positions.len - 1];
                if (latest != cp_pos) {
                    // Preserve `last_point_held` for `cp_pos` across the legacy `latest` probe.
                    const target_held = self.last_point_held;
                    defer self.last_point_held = target_held;
                    if (loadSsmFile(self, e.id, latest, ssm_entries.len)) |latest_cp_val| {
                        var latest_cp = latest_cp_val;
                        if (prefix_arch.aux.checkpointHasQsaPooled(&latest_cp)) {
                            if (!prefix_arch.aux.checkpointQsaCoversPos(&cp, &latest_cp, cp_pos)) {
                                latest_cp.deinit(self.allocator);
                                return error.DiskCacheQsaHistoryGap;
                            }
                            qsa_overlay = latest_cp;
                        } else {
                            latest_cp.deinit(self.allocator);
                        }
                    } else |_| return error.DiskCacheQsaHistoryGap;
                }
            }
            if (disk_placement.test_qsa_overlay_mismatch) {
                if (qsa_overlay) |*q| q.deinit(self.allocator);
                qsa_overlay = .{ .pos = 0, .layers = try self.allocator.alloc(trunk.SSMCacheEntrySnapshot, 0) };
            }
            try restoreKvInto(self, cache, e, cp_pos, s);
            errdefer cache.truncate(0, s) catch {};
            try trunk.restoreSsmCheckpoint(ssm_entries, &cp, s);
            errdefer {
                for (ssm_entries) |*ent| {
                    _ = mlx.mlx_array_free(ent.conv_state);
                    _ = mlx.mlx_array_free(ent.ssm_state);
                    ent.conv_state = mlx.mlx_array_new();
                    ent.ssm_state = mlx.mlx_array_new();
                    ent.initialized = false;
                    prefix_arch.aux.ssmFreeQsaState(ent);
                    ent.ple_prev_valid = false;
                }
            }
            if (qsa_overlay) |*qsa_cp| {
                try prefix_arch.aux.applyQsaHistoryAt(ssm_entries, qsa_cp, cp_pos, s, true);
            }
            e.last_used = index.bump(self);
            e.meta_dirty = true;
            return cp_pos;
        }

        /// `restoreIntoHybrid` for a state with no QSA history (a KDA state): the KV prefix and the
        /// checkpoint at `cp_pos`, without reading any other checkpoint file.
        pub fn restoreIntoKda(
            self: *DiskTier,
            cache: *KVCache,
            ssm_entries: []trunk.SSMCacheEntry,
            idx: usize,
            cp_pos: u32,
            s: mlx.mlx_stream,
        ) !u32 {
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            defer if (mlx.engine.isStream(s)) mlx.engine.trim();
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            if (cp_pos == 0 or cp_pos > e.kv_len) return error.DiskCacheNoCheckpoint;
            if (std.mem.indexOfScalar(u32, e.ssm_positions, cp_pos) == null) return error.DiskCacheNoCheckpoint;
            var cp = try loadSsmFile(self, e.id, cp_pos, ssm_entries.len);
            defer cp.deinit(self.allocator);
            try restoreKvInto(self, cache, e, cp_pos, s);
            errdefer cache.truncate(0, s) catch {};
            try trunk.restoreSsmCheckpoint(ssm_entries, &cp, s);
            e.last_used = index.bump(self);
            e.meta_dirty = true;
            return cp_pos;
        }

        /// The restore point at `cp_pos` of entry `idx` as a checkpoint the caller owns, for a state that has no KV
        /// rows of its own (compressed rows): the entry's chunks are read only to prove they cover the position.
        pub fn restoreCheckpointInto(
            self: *DiskTier,
            cache: *KVCache,
            idx: usize,
            cp_pos: u32,
            n_layers: usize,
            s: mlx.mlx_stream,
        ) !trunk.SSMCheckpoint {
            return restoreCheckpointIntoWithAlt(self, cache, idx, cp_pos, n_layers, null, s);
        }

        /// Like `restoreCheckpointInto`, accepting an alternate layer count `alt_n_layers` (e.g. DSV4.1 cross-`dspark`).
        pub fn restoreCheckpointIntoWithAlt(
            self: *DiskTier,
            cache: *KVCache,
            idx: usize,
            cp_pos: u32,
            n_layers: usize,
            alt_n_layers: ?usize,
            s: mlx.mlx_stream,
        ) !trunk.SSMCheckpoint {
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            defer if (mlx.engine.isStream(s)) mlx.engine.trim();
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            if (cp_pos == 0 or cp_pos > e.kv_len) return error.DiskCacheNoCheckpoint;
            if (std.mem.indexOfScalar(u32, e.ssm_positions, cp_pos) == null) return error.DiskCacheNoCheckpoint;
            var cp = try loadSsmFileWithAlt(self, e.id, cp_pos, n_layers, alt_n_layers);
            errdefer cp.deinit(self.allocator);
            try restoreKvInto(self, cache, e, cp_pos, s);
            e.last_used = index.bump(self);
            e.meta_dirty = true;
            return cp;
        }

        /// `restoreCheckpointInto` with no array made, in three parts, for a caller that may leave between its reads.
        pub const PointJob = struct {
            tier: *DiskTier,
            id: u64,
            pos: u32,
            arena: std.heap.ArenaAllocator,
            reader: vt.Reader,
            read: mod.PointRead,
            /// What the plan queued, for the restore's debug line.
            bytes: u64 = 0,

            /// Reads the next planned blocks, at least one and then what fits in `max_bytes`; false once all are read.
            pub fn step(job: *PointJob, max_bytes: u64) !bool {
                return job.reader.step(max_bytes);
            }

            pub fn bytesLeft(job: *const PointJob) u64 {
                return job.reader.left;
            }

            pub fn deinit(job: *PointJob) void {
                const a = job.tier.allocator;
                if (job.tier.restoring) |r| if (r.id == job.id and r.pos == job.pos) {
                    job.tier.restoring = null;
                };
                job.reader.deinit();
                job.arena.deinit();
                a.destroy(job);
            }
        };

        pub fn beginPoint(self: *DiskTier, idx: usize, cp_pos: u32, n_layers: usize, sink: PointSink, s: mlx.mlx_stream) !*PointJob {
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            if (self.restoring != null) return error.RestoreBusy;
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            if (cp_pos == 0 or cp_pos > e.kv_len) return error.DiskCacheNoCheckpoint;
            if (std.mem.indexOfScalar(u32, e.ssm_positions, cp_pos) == null) return error.DiskCacheNoCheckpoint;
            const job = try self.allocator.create(PointJob);
            errdefer self.allocator.destroy(job);
            job.* = .{ .tier = self, .id = e.id, .pos = cp_pos, .arena = .init(self.allocator), .reader = self.fs.reader(), .read = undefined };
            errdefer job.arena.deinit();
            errdefer job.reader.deinit();
            try planPoint(self, job, n_layers, sink);
            job.bytes = job.reader.left;
            self.restoring = .{ .id = e.id, .pos = cp_pos };
            return job;
        }

        /// The entry's rows under the point `job` read, and its use recorded. An entry that left the tier, was poisoned or
        /// lost the point since `beginPoint` fails here: its rows can no longer be checked against its record.
        pub fn endPoint(self: *DiskTier, job: *PointJob, cache: *KVCache, s: mlx.mlx_stream) !void {
            if (job.bytesLeft() != 0) return error.RestoreIncomplete;
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            log.debug("  [disk-cache] e{d}@{d}: its point and row segments are {d} KB in {d} reads\n", .{ job.id, job.pos, job.bytes >> 10, job.reader.runs });
            // A commit since the plan may have queued a rewrite of the entry's open chunk.
            index.drainEntry(self, job.id);
            const e = for (self.entries.items) |*en| {
                if (en.id == job.id) break en;
            } else return error.DiskCacheNoCheckpoint;
            if (e.poisoned or job.pos > e.kv_len or std.mem.indexOfScalar(u32, e.ssm_positions, job.pos) == null) return error.DiskCacheNoCheckpoint;
            try restoreKvInto(self, cache, e, job.pos, s);
            e.last_used = index.bump(self);
            e.meta_dirty = true;
        }

        /// Plans the read of point `job.pos` of entry `job.id`: its own file (a held point's bytes are copied here, from
        /// RAM) and the row segments it leans on.
        pub fn planPoint(self: *DiskTier, job: *PointJob, n_layers: usize, sink: PointSink) !void {
            const aa = job.arena.allocator();
            const id = job.id;
            const pos = job.pos;
            const g = self.grown;
            // Prefer the entry's own recorded `grown_span` so entries written under a different span still decode cleanly.
            const entry_span: u32 = for (self.entries.items) |*en| {
                if (en.id == id and en.grown_span > 0) break en.grown_span;
            } else if (g) |x| x.span else 0;
            job.read = .{ .sink = sink, .divs = if (g) |x| x.divs else &.{}, .span = entry_span, .n_layers = n_layers };
            const r = &job.read;
            const into: vt.Sink = .{ .ctx = r, .dest = mod.PointRead.dest, .meta = mod.PointRead.meta };
            self.last_point_held = index.heldIndex(self, id, pos) != null;
            if (index.heldIndex(self, id, pos)) |hi| {
                _ = try vt.readBytesInto(self.held.items[hi].bytes, aa, into);
            } else {
                const path = try std.fmt.allocPrint(aa, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, id, pos });
                if (self.fs.size(path) == null) return error.DiskCacheNoCheckpoint;
                _ = try self.fs.addTensors(&job.reader, path, aa, into);
            }
            const k = r.grown orelse return error.DiskCacheCorruptSsm;
            if (k > 0 and r.span == 0) return error.DiskCacheCorruptSsm;
            for (1..@as(usize, k) + 1) |j| {
                r.segment = @intCast(j);
                const path = try std.fmt.allocPrint(aa, "{s}/e{d}/g{d:0>5}.safetensors", .{ self.root, id, j });
                if (self.fs.size(path) == null) return error.DiskCacheNoCheckpoint;
                _ = try self.fs.addTensors(&job.reader, path, aa, into);
            }
        }

        pub fn tokenRecordMatches(self: *DiskTier, e: *const IndexEntry, n: u32) !bool {
            return tokenRecordMatchesFs(self.allocator, &self.fs, self.root, e, n);
        }

        /// Shared chunk-loading body: rebuild positions [0, limit) of entry `e`
        /// into `cache`.
        pub fn restoreKvInto(self: *DiskTier, cache: *KVCache, e: *IndexEntry, limit: u32, s: mlx.mlx_stream) !void {
            return restoreKvIntoImpl(self, cache, e, limit, false, s);
        }

        fn restoreKvIntoImpl(self: *DiskTier, cache: *KVCache, e: *IndexEntry, limit: u32, allow_empty_chunks: bool, s: mlx.mlx_stream) !void {
            const quant = e.quant;
            if (!std.meta.eql(cache.config, quant)) return error.DiskCacheConfigMismatch;
            if (limit == 0 or limit > e.kv_len or self.chunk_tokens == 0) return error.DiskCacheEmptyEntry;
            if (!try tokenRecordMatches(self, e, limit)) {
                index.poisonEntry(self, e, "token record differs from the index");
                return error.DiskCacheTokenMismatch;
            }
            // When points hold the whole request state, `c*.safetensors` are empty stubs: skip reading them.
            if (self.points_hold_state) {
                self.chunks_loaded_last = 0;
                for (cache.entries) |*dst| trunk.resetKVEntry(dst);
                cache.step = limit;
                return;
            }
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            defer if (mlx.engine.isStream(s)) mlx.engine.trim();
            const n_chunks: u32 = @intCast((@as(u64, limit) + self.chunk_tokens - 1) / self.chunk_tokens);
            if (n_chunks == 0) return error.DiskCacheEmptyEntry;
            self.chunks_loaded_last = n_chunks;

            const rd = mod.reading(self.arrays_on);
            defer rd.end();
            const cpu = rd.s;

            const kinds: []const []const u8 = if (quant.scheme == .off)
                &.{ "k", "v" }
            else
                &.{ "k", "v", "ks", "kb", "vs", "vb" };

            const n_layers = cache.entries.len;
            const dsts = try self.allocator.alloc(mlx_pages.InPlace, n_layers * kinds.len);
            for (dsts) |*d| d.* = .none;
            defer {
                for (dsts) |*d| d.deinit();
                self.allocator.free(dsts);
            }
            const present = try self.allocator.alloc(bool, n_layers);
            defer self.allocator.free(present);
            @memset(present, false);

            var chunk_i: u32 = 0;
            while (chunk_i < n_chunks) : (chunk_i += 1) {
                // A chunk the index names but the disk lacks fails every later restore the same way.
                errdefer if (!index.chunkOnDisk(self, e, chunk_i)) index.poisonEntry(self, e, "chunk file missing or short");
                const c0: u64 = @as(u64, chunk_i) * self.chunk_tokens;
                const need: u64 = @min(@as(u64, self.chunk_tokens), limit - c0);

                const path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/c{d:0>6}.safetensors", .{ self.root, e.id, chunk_i });
                defer self.allocator.free(path);
                var loaded = try self.fs.loadTensors(path, cpu);
                defer loaded.deinit();
                try applyKvChunkToBuffers(&loaded, chunk_i, c0, need, limit, n_layers, kinds, dsts, present, s);
                if (chunk_i == 0 and !allow_empty_chunks and n_layers > 0) {
                    const any_present = for (present) |p| {
                        if (p) break true;
                    } else false;
                    if (!any_present) return error.DiskCacheCorruptChunk;
                }
            }

            installRestoredKv(cache, dsts, present, kinds.len, limit);
        }

        pub fn restoredRows(_: *DiskTier, chunk0: *const safetensors.Loaded, li: usize, kinds: []const []const u8, limit: u32, s: mlx.mlx_stream) !u64 {
            return restoredRowsFromChunk(chunk0, li, kinds, limit, s);
        }

        pub fn joinGrownSegments(self: *DiskTier, id: u64, k: u32, layers: []trunk.SSMCacheEntrySnapshot) !void {
            return joinGrownSegmentsFromFs(self.allocator, &self.fs, self.root, self.arrays_on, id, k, layers);
        }

        pub fn reading(self: *const DiskTier) mod.Reading {
            return mod.reading(self.arrays_on);
        }

        /// Load a persisted SSM checkpoint file into a transient `SSMCheckpoint` (caller frees via `deinit`).
        pub fn loadSsmFile(self: *DiskTier, id: u64, pos: u32, n_layers: usize) !trunk.SSMCheckpoint {
            return loadSsmFileWithAlt(self, id, pos, n_layers, null);
        }

        /// Like `loadSsmFile`, also accepting an alternate recorded layer count `alt_n_layers`.
        pub fn loadSsmFileWithAlt(self: *DiskTier, id: u64, pos: u32, n_layers: usize, alt_n_layers: ?usize) !trunk.SSMCheckpoint {
            const rd = mod.reading(self.arrays_on);
            defer rd.end();
            const cpu = rd.s;
            const path = try std.fmt.allocPrint(self.allocator, "{s}/e{d}/s{d:0>7}.safetensors", .{ self.root, id, pos });
            defer self.allocator.free(path);
            self.last_point_held = index.heldIndex(self, id, pos) != null;
            var loaded = if (index.heldIndex(self, id, pos)) |hi|
                try vt.loadBytes(self.allocator, self.held.items[hi].bytes, cpu)
            else blk: {
                if (self.fs.size(path) == null) return error.DiskCacheNoCheckpoint;
                break :blk try self.fs.loadTensors(path, cpu);
            };
            defer loaded.deinit();

            var dec = try decodeSsmLoaded(self.allocator, &loaded, pos, n_layers, alt_n_layers);
            errdefer dec.cp.deinit(self.allocator);
            if (!dec.has_qsa_rows_meta) {
                for (dec.cp.layers) |*l| {
                    if (!prefix_arch.aux.snapshotHasQsaHistory(l)) continue;
                    if (l.aux_state.ctx != null) {
                        const sh = mlx.getShape(l.aux_state);
                        if (sh.len >= 2) l.qsa_rows = sh[1];
                    }
                }
            }
            if (dec.grown_k) |k| try joinGrownSegments(self, id, k, dec.cp.layers);
            try evalSsmLayers(dec.cp.layers);
            return dec.cp;
        }

        /// Load one persisted spec snapshot as a transient `KVCacheSnapshot` the
        /// caller restores from and then deinits. Best-effort in every direction.
        pub fn loadSpecSnap(self: *DiskTier, idx: usize, which: SpecKind, expected_layers: usize, target_config: kv_quant.KVQuantConfig) ?LoadedSpecSnap {
            // Best-effort sidecar load: drop any MLX error latch this call raises so the caller's turn stays healthy.
            const had_error = mlx.errorPending();
            defer mlx.dropLatchedErrorUnless(had_error);
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            return loadSpecSnapFromFs(self.allocator, &self.fs, self.root, self.arrays_on, e, which, expected_layers, target_config);
        }

        pub fn joinSegments(
            self: *DiskTier,
            tail: *const safetensors.Loaded,
            id: u64,
            letter: u8,
            n: usize,
            growthOf: *const fn ([]const u8, u32) ?Growth,
            ratio: u32,
            cpu: mlx.mlx_stream,
        ) ?safetensors.Loaded {
            return joinSegmentsFromFs(self.allocator, &self.fs, self.root, tail, id, letter, n, growthOf, ratio, cpu);
        }
    };
}
