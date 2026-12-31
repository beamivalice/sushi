//! SSD prefix cache lookup matching and restore paths (KV chunks, SSM/KDA points, rings, spec sidecars).
//!
//! Strictly acyclic leaf (Rank 4): depends only on `kv_disk_fs.zig`, `kv_disk_types.zig`, and `kv_disk_index.zig`,
//! taking `prefix_arch` hooks explicitly from `kv_disk_cache.zig`. Never imports `kv_disk_cache.zig`,
//! `kv_disk_persist.zig`, or `arch/prefix.zig`.

const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const io_util = @import("io_util.zig");
const xxh3 = @import("xxh3.zig");
const prefix_vfs = @import("prefix/store.zig");
const mlx = @import("tensor.zig");
const kv_quant = @import("kv_quant.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const prefix_aux_types = @import("arch/prefix_aux_types.zig");
const trunk = struct {
    pub const KVCache = kv_cache.KVCache;
    pub const KVCacheEntry = kv_cache.KVCacheEntry;
    pub const KVCacheSnapshot = kv_cache.KVCacheSnapshot;
    pub const newEmptyKVEntry = kv_cache.newEmptyKVEntry;
    pub const resetKVEntry = kv_cache.resetKVEntry;
    pub const SSMCacheEntry = ssm_cache.SSMCacheEntry;
    pub const SSMCacheEntrySnapshot = ssm_cache.SSMCacheEntrySnapshot;
    pub const SSMCheckpoint = ssm_cache.SSMCheckpoint;
    pub const restoreSsmCheckpointWith = ssm_cache.restoreSsmCheckpointWith;
    pub const ssmSnapshotDeinit = ssm_cache.ssmSnapshotDeinit;
    pub const QsaHeadMarkSet = prefix_aux_types.QsaHeadMarkSet;
};
const mlx_pages = @import("tensor_pages.zig");
const log = @import("log.zig");
const timeline = @import("timeline_trace.zig");
const disk_placement = @import("disk_placement.zig");
const vt = @import("prefix_vfs_tensors.zig");
const safetensors = @import("safetensors.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const types = @import("kv_disk_types.zig");
const kv_disk_index = @import("kv_disk_index.zig");
const err_name = @import("err_name.zig");

const mod = @This();

const KVCache = trunk.KVCache;
const IndexEntry = types.IndexEntry;
const MediaLimits = types.MediaLimits;
const Match = types.Match;
const HybridMatch = types.HybridMatch;
const RingMatch = types.RingMatch;
const SpecMeta = types.SpecMeta;
const specGrowth = types.specGrowth;
const commonPrefixLen = types.commonPrefixLen;

/// Where a point's arrays are read (`beginPoint`): for array `field` (0 a snapshot layer's `conv`, 1 its `ssm`)
/// of snapshot layer `li`, the bytes that `t` fills from the array's row `row` on, exactly its size, or null to pass
/// it over.
pub const PointSink = struct {
    ctx: *anyopaque,
    dest: *const fn (ctx: *anyopaque, li: usize, field: u8, row: usize, t: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) err_name.CResult,
    /// Optional sink for unsegmented `.aux` tensors (e.g. Mistral 5 MTP handover `l0.aux`).
    aux_dest: ?*const fn (ctx: *anyopaque, li: usize, t: *const vt.Named, out_ptr: *?[*]u8, out_len: *usize) callconv(.c) err_name.CResult = null,
    /// Optional alternate snapshot layer count accepted from the point file (e.g. DSV4.1 with vs without DSpark stages).
    alt_n_layers: ?usize = null,
    /// Optional metadata callback invoked once the point file's `layers` header is validated.
    on_meta: ?*const fn (ctx: *anyopaque, file_layers: usize) callconv(.c) err_name.CResult = null,

    pub fn callDest(self: PointSink, li: usize, field: u1, row: usize, t: vt.Named) anyerror!?[]u8 {
        var out_ptr: ?[*]u8 = null;
        var out_len: usize = 0;
        try self.dest(self.ctx, li, field, row, &t, &out_ptr, &out_len).unwrap();
        return if (out_ptr) |p| p[0..out_len] else null;
    }

    pub fn callAuxDest(self: PointSink, li: usize, t: vt.Named) anyerror!?[]u8 {
        const cb = self.aux_dest orelse return error.DiskCacheCorruptSsm;
        var out_ptr: ?[*]u8 = null;
        var out_len: usize = 0;
        try cb(self.ctx, li, &t, &out_ptr, &out_len).unwrap();
        return if (out_ptr) |p| p[0..out_len] else null;
    }

    pub fn callOnMeta(self: PointSink, file_layers: usize) anyerror!void {
        if (self.on_meta) |cb| try cb(self.ctx, file_layers).unwrap();
    }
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
    const s = arrays_on orelse mlx.engine.stream();
    const wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    return .{ .s = s, .owned_stream = false, .wide = wide, .scope = mlx.engine.enter(s) };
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
        try r.sink.callOnMeta(recorded);
        const k = metaValue(pairs, "grown") orelse "0";
        r.grown = std.fmt.parseInt(u32, k, 10) catch return error.DiskCacheCorruptSsm;
    }

    pub fn dest(ctx: *anyopaque, t: vt.Named) anyerror!?[]u8 {
        const r: *PointRead = @ptrCast(@alignCast(ctx));
        const dot = std.mem.indexOfScalar(u8, t.key, '.') orelse return error.DiskCacheCorruptSsm;
        if (t.key[0] != 'l') return error.DiskCacheCorruptSsm;
        const li = std.fmt.parseInt(usize, t.key[1..dot], 10) catch return error.DiskCacheCorruptSsm;
        const name = t.key[dot + 1 ..];
        const max_layers = if (r.file_layers > 0) r.file_layers else r.n_layers;
        if (li >= max_layers) return error.DiskCacheCorruptSsm;
        if (std.mem.eql(u8, name, "aux")) {
            if (r.segment > 0) return error.DiskCacheCorruptSsm;
            return r.sink.callAuxDest(li, t);
        }
        const field: u1 = if (std.mem.eql(u8, name, "conv")) 0 else if (std.mem.eql(u8, name, "ssm")) 1 else return error.DiskCacheCorruptSsm;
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
        return r.sink.callDest(li, field, row, t);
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
fn kvKinds(quant: kv_quant.KVQuantConfig) []const []const u8 {
    return switch (quant.scheme) {
        .off => &.{ "k", "v" },
        .sym_i8 => &.{ "k", "v", "ks", "vs" },
        .affine => &.{ "k", "v", "ks", "kb", "vs", "vb" },
    };
}

fn kvSlotPtrs(en: *trunk.KVCacheEntry, quant: kv_quant.KVQuantConfig) [6]*mlx_pages.InPlace {
    return if (quant.scheme == .sym_i8)
        .{ &en.keys, &en.values, &en.keys_scales, &en.values_scales, &en.keys_biases, &en.values_biases }
    else
        .{ &en.keys, &en.values, &en.keys_scales, &en.keys_biases, &en.values_scales, &en.values_biases };
}

const KvLayerCheck = struct {
    k_dim: ?c_int = null,
    v_dim: ?c_int = null,
    k_sc_dt: ?mlx.mlx_dtype = null,
    v_sc_dt: ?mlx.mlx_dtype = null,
    row_marker: bool = false,
};

fn isRowMarkerTensor(allow_row_markers: bool, li: usize, shape0: c_int, shape1: c_int, width: c_int, dtype: mlx.mlx_dtype) bool {
    return allow_row_markers and li == 0 and dtype == .uint8 and shape0 == 1 and shape1 == 1 and width == 1;
}

/// Validates a KV chunk tensor's dtype and width, allowing the legacy DSv4.1 layer-0 `[1, 1, n, 1]` `.uint8`
/// row-marker sentinel (`dsv41_prefix.markRows`) strictly when `allow_row_markers` is set (checkpoint-only
/// restores `restoreCheckpointInto*`/`endPoint` with SSM checkpoints), uniformly across all layer-0 `kinds`,
/// with zero `li > 0` layers and zero extra/orphan tensors.
fn validateKvChunkTensorLayout(
    quant: kv_quant.KVQuantConfig,
    allow_row_markers: bool,
    li: usize,
    ki: usize,
    shape0: c_int,
    shape1: c_int,
    dtype: mlx.mlx_dtype,
    width: c_int,
    chk: *KvLayerCheck,
    marker_only_layer0: *bool,
) bool {
    if (width <= 0) return false;
    if (li > 0 and marker_only_layer0.*) return false;
    if (ki == 0 and isRowMarkerTensor(allow_row_markers, li, shape0, shape1, width, dtype)) {
        chk.row_marker = true;
        marker_only_layer0.* = true;
        return true;
    }
    if (chk.row_marker) {
        return isRowMarkerTensor(allow_row_markers, li, shape0, shape1, width, dtype);
    }
    return validateKvTensorLayout(quant, ki, dtype, width, chk);
}

/// Validates a restored KV tensor's dtype and last-axis width against `quant`.
/// Tracks unpacked head dimensions and affine scale dtypes per layer so scales/biases match.
fn validateKvTensorLayout(quant: kv_quant.KVQuantConfig, ki: usize, dtype: mlx.mlx_dtype, width: c_int, chk: *KvLayerCheck) bool {
    if (width <= 0) return false;
    switch (quant.scheme) {
        .off => return dtype == .bfloat16 or dtype == .float16 or dtype == .float32,
        .sym_i8 => {
            if (!std.meta.eql(quant, kv_quant.KVQuantConfig.symI8())) return false;
            if (ki < 2) {
                if (dtype != .uint32 or width > @divTrunc(std.math.maxInt(c_int), 32)) return false;
                const d = kv_quant.unpackedDim(width, 8);
                if (!quant.validWidth(d) or kv_quant.packedWords(d, 8) != width) return false;
                if (ki == 0) chk.k_dim = d else chk.v_dim = d;
                return true;
            }
            if (dtype != .float16) return false;
            const d = (if (ki == 2) chk.k_dim else chk.v_dim) orelse return false;
            return @rem(d, @as(c_int, @intCast(quant.group_size))) == 0 and
                width == @divExact(d, @as(c_int, @intCast(quant.group_size)));
        },
        .affine => {
            if (!kv_quant.KVQuantConfig.supportedBits(quant.bits) or quant.group_size == 0) return false;
            if (ki < 2) {
                if (dtype != .uint32 or width > @divTrunc(std.math.maxInt(c_int), 32)) return false;
                const d = kv_quant.unpackedDim(width, quant.bits);
                if (!quant.validWidth(d) or kv_quant.packedWords(d, quant.bits) != width) return false;
                if (ki == 0) chk.k_dim = d else chk.v_dim = d;
                return true;
            }
            if (dtype != .bfloat16 and dtype != .float16 and dtype != .float32) return false;
            if (ki == 2) {
                chk.k_sc_dt = dtype;
            } else if (ki == 3) {
                if (chk.k_sc_dt == null or chk.k_sc_dt.? != dtype) return false;
            } else if (ki == 4) {
                chk.v_sc_dt = dtype;
            } else if (ki == 5) {
                if (chk.v_sc_dt == null or chk.v_sc_dt.? != dtype) return false;
            }
            const d = (if (ki < 4) chk.k_dim else chk.v_dim) orelse return false;
            return @rem(d, @as(c_int, @intCast(quant.group_size))) == 0 and
                width == @divExact(d, @as(c_int, @intCast(quant.group_size)));
        },
    }
}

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
        const shared_len = commonPrefixLen(e.tokens, prompt_ids);
        const usable: u32 = @intCast(@min(@min(shared_len, e.kv_len), @as(usize, cap)));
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
    return bestHybridMatchEntriesOpt(entries, prompt_ids, has_tools, quant, limit, media, false);
}

fn bestHybridMatchEntriesOpt(
    entries: []const IndexEntry,
    prompt_ids: []const u32,
    has_tools: bool,
    quant: kv_quant.KVQuantConfig,
    limit: u32,
    media: MediaLimits,
    kvp_required: bool,
) ?HybridMatch {
    _ = has_tools;
    var best: ?HybridMatch = null;
    for (entries, 0..) |*e, i| {
        if (e.poisoned) continue; // a failed write killed it: this is a MISS
        if (kvp_required and e.kvp_bytes == 0) continue; // offloaded KV sidecar not adopted yet
        if (!std.meta.eql(e.quant, quant)) continue;
        const cap = media.at(e) orelse continue;
        const shared_len = commonPrefixLen(e.tokens, prompt_ids);
        const usable: u32 = @intCast(@min(@min(shared_len, e.kv_len), @min(@as(usize, limit), @as(usize, cap))));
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
    const kinds = kvKinds(quant);
    var key_buf: [32]u8 = undefined;
    for (entries, 0..) |*en, li| {
        const slots = kvSlotPtrs(en, quant);
        var chk: KvLayerCheck = .{};
        for (kinds, 0..) |kind, ki| {
            const key = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind });
            const arr = loaded.take(key) orelse {
                if (ki == 0) break; // not a ringed layer
                return error.DiskCacheCorruptRing;
            };
            const shape = mlx.getShape(arr);
            if (shape.len != 4 or shape[0] <= 0 or shape[1] <= 0 or shape[2] <= 0 or shape[2] > pos or
                !validateKvTensorLayout(quant, ki, mlx.mlx_array_dtype(arr), shape[3], &chk))
            {
                _ = mlx.mlx_array_free(arr);
                return error.DiskCacheCorruptRing;
            }
            slots[ki].deinit();
            slots[ki].* = mlx_pages.InPlace.adopt(arr, .ring);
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
    quant: kv_quant.KVQuantConfig,
    allow_row_markers: bool,
    kinds: []const []const u8,
    dsts: []mlx_pages.InPlace,
    present: []bool,
    s: mlx.mlx_stream,
) !void {
    const chunk_arrays = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(chunk_arrays);

    var key_buf: [32]u8 = undefined;
    var marker_only_layer0 = false;
    for (0..n_layers) |li| {
        const rows_held: c_int = if (chunk_i == 0) @intCast(try restoredRowsFromChunk(loaded, li, kinds, limit, s)) else 0;
        var chk: KvLayerCheck = .{};
        for (kinds, 0..) |kind, ki| {
            const key = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind });
            var arr = loaded.take(key) orelse {
                // A layer holds KV in every chunk or in none; reject orphan kinds (e.g. l1.v/l1.ks without l1.k).
                if (ki == 0 and !present[li]) {
                    for (kinds[1..]) |other_kind| {
                        const okey = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, other_kind });
                        if (loaded.get(okey) != null) return error.DiskCacheCorruptChunk;
                    }
                    break;
                }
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
            if (!validateKvChunkTensorLayout(quant, allow_row_markers, li, ki, shape[0], shape[1], mlx.mlx_array_dtype(arr), shape[3], &chk, &marker_only_layer0)) return error.DiskCacheCorruptChunk;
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
    // Marker-only chunks must carry ONLY layer-0's marker tensors (reject any extra/orphan keys even past n_layers).
    if (marker_only_layer0 and loaded.count() != 0) return error.DiskCacheCorruptChunk;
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
        const slots = kvSlotPtrs(dst, cache.config);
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

// ── Two-phase parallel header-prescan direct-pread KV chunk restore ──

const MAX_PARALLEL_RESTORE_WORKERS: usize = 8;
const VFS_AXIS_SHIFT: u5 = 24;
const VFS_MAX_TENSORS_MASK: u32 = (1 << 24) - 1;

const kv_cells = @import("kv_cache_io_cells.zig");
pub const ParallelRestoreStats = kv_cells.ParallelRestoreStats;
pub const SharedState = kv_cells.KvDiskRestoreSharedState;
pub const state_cell = kv_cells.kv_disk_restore_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

/// Test hook: force `restoreKvInto` onto the sequential `self.fs.loadTensors` path for parity checks.
pub fn setForceSequentialForTest(v: bool) void {
    shared().test_force_sequential.store(v, .seq_cst);
}

/// Test hook: inject a synthetic `EMFILE` on the parallel wave to verify 1-FD sequential fallback.
pub fn setForceEmfileForTest(v: bool) void {
    shared().test_force_emfile.store(v, .seq_cst);
}

pub const OpenPackError = error{
    SymlinkRejected,
    ProcessFdQuotaExceeded,
    FileNotFound,
    InputOutput,
};

/// Enforces `F_NOCACHE=1` and `F_RDAHEAD=0` on every pack FD opened for parallel direct-pread restore.
fn configureNoCacheFd(fd: std.c.fd_t) void {
    if (comptime builtin.os.tag.isDarwin()) {
        _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
        _ = std.c.fcntl(fd, std.c.F.RDAHEAD, @as(c_int, 0));
    }
    _ = shared().parallel_restore_stats.nocache_fds.fetchAdd(1, .monotonic);
    _ = shared().parallel_restore_stats.readahead_off_fds.fetchAdd(1, .monotonic);
}

/// Opens `<vdir>/packs/<pack_id>.pack` read-only with `O_NOFOLLOW`, `O_CLOEXEC`, Darwin `F_NOCACHE=1`,
/// and `F_RDAHEAD=0`. Refuses any symlink at either `packs` or `<pack_id>.pack` with `error.SymlinkRejected`.
pub fn openPackNoFollowNoCache(vdir_fd: std.c.fd_t, pack_id: u32) OpenPackError!std.c.fd_t {
    const dir_flags: std.c.O = .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true };
    const packs_fd = std.c.openat(vdir_fd, "packs", dir_flags, @as(std.c.mode_t, 0));
    if (packs_fd < 0) {
        return switch (std.posix.errno(packs_fd)) {
            .LOOP => blk: {
                _ = shared().parallel_restore_stats.symlink_rejections.fetchAdd(1, .monotonic);
                break :blk error.SymlinkRejected;
            },
            .NOTDIR => blk: {
                var st: std.c.Stat = undefined;
                if (std.c.fstatat(vdir_fd, "packs", &st, std.c.AT.SYMLINK_NOFOLLOW) == 0 and (st.mode & std.c.S.IFMT) == std.c.S.IFLNK) {
                    _ = shared().parallel_restore_stats.symlink_rejections.fetchAdd(1, .monotonic);
                    break :blk error.SymlinkRejected;
                }
                break :blk error.InputOutput;
            },
            .MFILE, .NFILE => error.ProcessFdQuotaExceeded,
            .NOENT => error.FileNotFound,
            else => error.InputOutput,
        };
    }
    defer _ = std.c.close(packs_fd);

    var name_buf: [32]u8 = undefined;
    const name = std.fmt.bufPrintSentinel(&name_buf, "{d}.pack", .{pack_id}, 0) catch return error.InputOutput;
    const file_flags: std.c.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true };
    const fd = std.c.openat(packs_fd, name.ptr, file_flags, @as(std.c.mode_t, 0));
    if (fd < 0) {
        return switch (std.posix.errno(fd)) {
            .LOOP => blk: {
                _ = shared().parallel_restore_stats.symlink_rejections.fetchAdd(1, .monotonic);
                break :blk error.SymlinkRejected;
            },
            .MFILE, .NFILE => error.ProcessFdQuotaExceeded,
            .NOENT => error.FileNotFound,
            else => error.InputOutput,
        };
    }
    configureNoCacheFd(fd);
    return fd;
}

fn preadAllFd(fd: std.c.fd_t, dst: []u8, offset: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const off = io_util.checkedOffT(offset, done) orelse return false;
        const n = std.c.pread(fd, dst[done..].ptr, dst.len - done, off);
        if (n > 0) {
            done += @intCast(n);
            continue;
        }
        if (n == 0) return false;
        if (std.posix.errno(n) == .INTR) continue;
        return false;
    }
    return true;
}

fn preadvAllFd(fd: std.c.fd_t, slices: []const []u8, offset: u64) bool {
    var iov: [64]std.posix.iovec = undefined;
    var at: u64 = offset;
    var next: usize = 0;
    var head: []u8 = if (slices.len > 0) slices[0] else &.{};
    while (true) {
        while (head.len == 0) {
            next += 1;
            if (next >= slices.len) return true;
            head = slices[next];
        }
        iov[0] = .{ .base = head.ptr, .len = @min(head.len, 1 << 30) };
        var n: usize = 1;
        var total: usize = iov[0].len;
        var j: usize = if (total == head.len) next + 1 else slices.len;
        while (j < slices.len and n < iov.len) : (j += 1) {
            const d = slices[j];
            if (d.len == 0) continue;
            if (d.len > (1 << 30) - total) break;
            iov[n] = .{ .base = d.ptr, .len = d.len };
            n += 1;
            total += d.len;
        }
        if (io_util.checkedOffT(at, total) == null) return false;
        const start_off: std.c.off_t = @intCast(at);
        const rc = std.c.preadv(fd, &iov, @intCast(n), start_off);
        if (rc < 0) {
            if (std.posix.errno(rc) == .INTR) continue;
            return false;
        }
        if (rc == 0) return false;
        var got: usize = @intCast(rc);
        at += got;
        while (got > 0) {
            if (got < head.len) {
                head = head[got..];
                break;
            }
            got -= head.len;
            next += 1;
            if (next >= slices.len) return true;
            head = slices[next];
        }
    }
}

const TensorBlockList = struct {
    code: u32 = 0,
    has_blocks: bool = false,
    blocks: std.ArrayList(u32) = .empty,
};

const ChunkPin = struct {
    pf: prefix_vfs.Store.PinnedFile,
    checked: []bool,
    parsed: safetensors.ParsedHeader,
    tensor_blocks: []TensorBlockList,
    /// Map from `l{li}.{kind}` tensor name to index in `parsed.entries` / `tensor_blocks`.
    by_key: std.StringHashMapUnmanaged(usize) = .empty,
    c0: u64,
    need: u64,
};

const SlotSpec = struct {
    present: bool = false,
    dtype: mlx.mlx_dtype = .bfloat16,
    elem_bytes: usize = 0,
    heads: usize = 0,
    dim: usize = 0,
    rows_held: usize = 0,
    row_bytes: usize = 0,
    dst_buf: []u8 = &.{},
};

const BlockOp = struct {
    pack: u32,
    off: u64,
    len: u32,
    xxh: u64,
    verified: bool,
    checked_ptr: *bool,
    dst_base: [*]u8,
    heads: usize,
    dst_head_stride: usize,
    dst_row_off: usize,
    disk_head_bytes: usize,
    keep_head_bytes: usize,

    fn before(_: void, a: BlockOp, b: BlockOp) bool {
        if (a.pack != b.pack) return a.pack < b.pack;
        if (a.off != b.off) return a.off < b.off;
        if (a.len != b.len) return a.len < b.len;
        if (a.dst_base != b.dst_base) return @intFromPtr(a.dst_base) < @intFromPtr(b.dst_base);
        return a.dst_row_off < b.dst_row_off;
    }
};

const BlockExecOutcome = enum { ok, corrupt, io_err };

fn executeBlockOp(
    fd: std.c.fd_t,
    op: BlockOp,
    vfs: *prefix_vfs.Store,
    allocator: std.mem.Allocator,
    scratch: *std.ArrayList(u8),
) BlockExecOutcome {
    if (op.len == 0) return .ok;

    // Fast path: full block (all rows kept) -> single preadv directly into disjoint per-head destination slices.
    if (op.keep_head_bytes == op.disk_head_bytes and op.keep_head_bytes > 0) {
        var stack_slices: [64][]u8 = undefined;
        var heap_slices: ?[][]u8 = null;
        defer if (heap_slices) |hs| allocator.free(hs);
        const head_slices: [][]u8 = if (op.heads <= stack_slices.len)
            stack_slices[0..op.heads]
        else blk: {
            heap_slices = allocator.alloc([]u8, op.heads) catch return .io_err;
            break :blk heap_slices.?;
        };
        for (0..op.heads) |h| {
            head_slices[h] = (op.dst_base + h * op.dst_head_stride + op.dst_row_off)[0..op.keep_head_bytes];
        }
        _ = vfs.pinned_reads.fetchAdd(1, .monotonic);
        if (!preadvAllFd(fd, head_slices, op.off)) return .corrupt;
        if (!op.verified) {
            var hasher: xxh3.Stream = .{};
            for (head_slices) |sl| hasher.update(sl);
            if (hasher.final() != op.xxh) return .corrupt;
            op.checked_ptr.* = true;
        }
        return .ok;
    }

    // Truncated / trailing block (only on final chunk when `have > need`):
    // if already verified, read only the kept prefix per head; otherwise read whole block to verify XXH3 first.
    if (op.verified) {
        if (op.keep_head_bytes == 0) return .ok;
        for (0..op.heads) |h| {
            const dst = (op.dst_base + h * op.dst_head_stride + op.dst_row_off)[0..op.keep_head_bytes];
            const src_off = std.math.add(u64, op.off, @as(u64, h) * @as(u64, op.disk_head_bytes)) catch return .corrupt;
            _ = vfs.pinned_reads.fetchAdd(1, .monotonic);
            if (!preadAllFd(fd, dst, src_off)) return .corrupt;
        }
        return .ok;
    }

    scratch.resize(allocator, op.len) catch return .io_err;
    _ = vfs.pinned_reads.fetchAdd(1, .monotonic);
    if (!preadAllFd(fd, scratch.items, op.off)) return .corrupt;
    if (xxh3.hash(scratch.items) != op.xxh) return .corrupt;
    op.checked_ptr.* = true;
    if (op.keep_head_bytes > 0) {
        for (0..op.heads) |h| {
            const src_off = h * op.disk_head_bytes;
            const dst = (op.dst_base + h * op.dst_head_stride + op.dst_row_off)[0..op.keep_head_bytes];
            @memcpy(dst, scratch.items[src_off..][0..op.keep_head_bytes]);
        }
    }
    return .ok;
}

const WaveStatus = enum { ok, symlink_rejected, corrupt, emfile, io_failed };

fn executePlannedChunkReadsSequential(
    allocator: std.mem.Allocator,
    vfs: *prefix_vfs.Store,
    per_chunk_ops: []const []const BlockOp,
    chunk_done: []std.atomic.Value(bool),
) WaveStatus {
    var cur_pack: ?u32 = null;
    var cur_fd: std.c.fd_t = -1;
    defer if (cur_fd >= 0) {
        _ = std.c.close(cur_fd);
    };
    var scratch: std.ArrayList(u8) = .empty;
    defer scratch.deinit(allocator);

    for (per_chunk_ops, 0..) |ops, ci| {
        if (chunk_done[ci].load(.acquire)) continue;
        for (ops) |op| {
            if (cur_pack == null or cur_pack.? != op.pack) {
                if (cur_fd >= 0) {
                    _ = std.c.close(cur_fd);
                    cur_fd = -1;
                    cur_pack = null;
                }
                cur_fd = openPackNoFollowNoCache(vfs.vdir.handle, op.pack) catch |err| return switch (err) {
                    error.SymlinkRejected => .symlink_rejected,
                    error.ProcessFdQuotaExceeded => .emfile,
                    error.FileNotFound, error.InputOutput => .io_failed,
                };
                cur_pack = op.pack;
            }
            switch (executeBlockOp(cur_fd, op, vfs, allocator, &scratch)) {
                .ok => {},
                .corrupt => return .corrupt,
                .io_err => return .io_failed,
            }
        }
        chunk_done[ci].store(true, .release);
    }
    return .ok;
}

fn executePlannedChunkReadsParallel(
    allocator: std.mem.Allocator,
    vfs: *prefix_vfs.Store,
    per_chunk_ops: []const []const BlockOp,
) WaveStatus {
    const n_chunks = per_chunk_ops.len;
    if (n_chunks == 0) return .ok;

    const chunk_done = allocator.alloc(std.atomic.Value(bool), n_chunks) catch return .io_failed;
    defer allocator.free(chunk_done);
    for (chunk_done) |*d| d.* = .init(false);

    const n_workers = @min(n_chunks, MAX_PARALLEL_RESTORE_WORKERS);
    if (n_workers <= 1) return executePlannedChunkReadsSequential(allocator, vfs, per_chunk_ops, chunk_done);

    const Ctx = struct {
        allocator: std.mem.Allocator,
        vfs: *prefix_vfs.Store,
        per_chunk_ops: []const []const BlockOp,
        chunk_done: []std.atomic.Value(bool),
        next_chunk: std.atomic.Value(usize) = .init(0),
        symlink_rejected: std.atomic.Value(bool) = .init(false),
        corrupt: std.atomic.Value(bool) = .init(false),
        emfile: std.atomic.Value(bool) = .init(false),
        io_failed: std.atomic.Value(bool) = .init(false),
        force_emfile: bool,

        fn shouldStop(self: *@This()) bool {
            return self.symlink_rejected.load(.acquire) or
                self.corrupt.load(.acquire) or
                self.emfile.load(.acquire) or
                self.io_failed.load(.acquire);
        }

        fn run(self: *@This()) void {
            var cur_pack: ?u32 = null;
            var cur_fd: std.c.fd_t = -1;
            defer if (cur_fd >= 0) {
                _ = std.c.close(cur_fd);
            };
            var scratch: std.ArrayList(u8) = .empty;
            defer scratch.deinit(self.allocator);

            while (!self.shouldStop()) {
                const ci = self.next_chunk.fetchAdd(1, .monotonic);
                if (ci >= self.per_chunk_ops.len) break;
                if (self.force_emfile and ci > 0) {
                    self.emfile.store(true, .release);
                    break;
                }
                const ops = self.per_chunk_ops[ci];
                var chunk_ok = true;
                for (ops) |op| {
                    if (self.shouldStop()) {
                        chunk_ok = false;
                        break;
                    }
                    if (cur_pack == null or cur_pack.? != op.pack) {
                        if (cur_fd >= 0) {
                            _ = std.c.close(cur_fd);
                            cur_fd = -1;
                            cur_pack = null;
                        }
                        cur_fd = openPackNoFollowNoCache(self.vfs.vdir.handle, op.pack) catch |err| {
                            switch (err) {
                                error.SymlinkRejected => self.symlink_rejected.store(true, .release),
                                error.ProcessFdQuotaExceeded => self.emfile.store(true, .release),
                                error.FileNotFound, error.InputOutput => self.io_failed.store(true, .release),
                            }
                            chunk_ok = false;
                            break;
                        };
                        cur_pack = op.pack;
                    }
                    switch (executeBlockOp(cur_fd, op, self.vfs, self.allocator, &scratch)) {
                        .ok => {},
                        .corrupt => {
                            self.corrupt.store(true, .release);
                            chunk_ok = false;
                            break;
                        },
                        .io_err => {
                            self.io_failed.store(true, .release);
                            chunk_ok = false;
                            break;
                        },
                    }
                }
                if (chunk_ok) self.chunk_done[ci].store(true, .release);
            }
        }
    };

    var ctx: Ctx = .{
        .allocator = allocator,
        .vfs = vfs,
        .per_chunk_ops = per_chunk_ops,
        .chunk_done = chunk_done,
        .force_emfile = shared().test_force_emfile.load(.acquire),
    };

    // Spawn up to `n_workers - 1` helper threads and participate on the calling thread;
    // every spawned thread is unconditionally joined in `defer` before return.
    var threads: [MAX_PARALLEL_RESTORE_WORKERS - 1]std.Thread = undefined;
    var spawned: usize = 0;
    {
        defer for (threads[0..spawned]) |t| t.join();
        for (0..n_workers - 1) |_| {
            threads[spawned] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
            spawned += 1;
        }
        ctx.run();
    }

    if (ctx.symlink_rejected.load(.acquire)) return .symlink_rejected;
    if (ctx.corrupt.load(.acquire)) return .corrupt;
    if (ctx.emfile.load(.acquire)) {
        _ = shared().parallel_restore_stats.emfile_fallbacks.fetchAdd(1, .monotonic);
        return executePlannedChunkReadsSequential(allocator, vfs, per_chunk_ops, chunk_done);
    }
    if (ctx.io_failed.load(.acquire)) return .io_failed;
    return .ok;
}

const ParallelRestoreOutcome = enum {
    done,
    fallback_sequential,
};

/// Two-phase parallel header-prescan direct-pread restore for multi-chunk DiskTier KV entries.
/// Phase 1 pre-scans and validates every chunk header (peak 1 open FD, zero destination allocation or cache mutation).
/// Phase 2 allocates destination buffers once (directly into Cooler Metal buffers on Cooler, or flat host staging on MLX)
/// and executes one parallel direct-`pread`/`preadv` wave across up to `min(n_chunks, 8)` workers with `O_NOFOLLOW`,
/// `F_NOCACHE=1`, and `F_RDAHEAD=0`.
fn tryParallelRestoreKv(
    allocator: std.mem.Allocator,
    vfs: *prefix_vfs.Store,
    entry_id: u64,
    chunk_tokens: u32,
    n_chunks: u32,
    limit: u32,
    allow_empty_chunks: bool,
    n_layers: usize,
    quant: kv_quant.KVQuantConfig,
    allow_row_markers: bool,
    kinds: []const []const u8,
    dsts: []mlx_pages.InPlace,
    present: []bool,
    failed_chunk: *?u32,
    s: mlx.mlx_stream,
) !ParallelRestoreOutcome {
    const gated = if (comptime build_options.test_seams) vfs.gate != null else false;
    if (n_chunks < 2 or shared().test_force_sequential.load(.acquire) or gated) return .fallback_sequential;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const pins = try aa.alloc(ChunkPin, n_chunks);
    var pinned_count: usize = 0;
    var mark_verified = false;
    defer {
        for (pins[0..pinned_count]) |*pin| {
            vfs.unpinFile(allocator, pin.pf, if (mark_verified) pin.checked else &.{});
        }
    }

    const slots = try aa.alloc(SlotSpec, n_layers * kinds.len);
    @memset(slots, .{});

    // ── Phase 1: pre-scan all chunk headers with peak 1 open FD and validate everything before allocating ──
    var key_buf: [32]u8 = undefined;
    for (0..n_chunks) |ci_usize| {
        const ci: u32 = @intCast(ci_usize);
        failed_chunk.* = ci;
        const c0: u64 = @as(u64, ci) * chunk_tokens;
        const need: u64 = @min(@as(u64, chunk_tokens), limit - c0);

        const rel = try std.fmt.allocPrint(aa, "e{d}/c{d:0>6}.safetensors", .{ entry_id, ci });
        const pf = vfs.pinFile(allocator, rel) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.TensorError,
        };
        const checked = aa.alloc(bool, pf.placed.len) catch |err| {
            vfs.unpinFile(allocator, pf, &.{});
            return err;
        };
        @memset(checked, false);
        pins[ci_usize] = .{
            .pf = pf,
            .checked = checked,
            .parsed = undefined,
            .tensor_blocks = &.{},
            .c0 = c0,
            .need = need,
        };
        pinned_count = ci_usize + 1;

        var head_idx_opt: ?usize = null;
        for (pf.placed, 0..) |pl, bi| {
            if (pl.tensor != prefix_vfs.UNTAGGED) continue;
            if (head_idx_opt != null) return error.TensorError;
            head_idx_opt = bi;
        }
        const hi = head_idx_opt orelse return error.TensorError;
        const head_pl = pf.placed[hi];

        // Peak 1 open FD during Phase 1 header pre-scan.
        const head_bytes = try aa.alloc(u8, head_pl.len);
        {
            const hfd = openPackNoFollowNoCache(vfs.vdir.handle, head_pl.pack) catch |err| switch (err) {
                error.SymlinkRejected => return error.TensorError,
                error.ProcessFdQuotaExceeded => return .fallback_sequential,
                error.FileNotFound, error.InputOutput => return error.TensorError,
            };
            defer _ = std.c.close(hfd);
            _ = vfs.pinned_reads.fetchAdd(1, .monotonic);
            if (!preadAllFd(hfd, head_bytes, head_pl.off)) return error.TensorError;
        }
        if (!head_pl.verified) {
            if (xxh3.hash(head_bytes) != head_pl.xxh) return error.TensorError;
            checked[hi] = true;
        }

        const parsed = safetensors.parseHeader(aa, head_bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.TensorError,
        };
        const tblocks = try aa.alloc(TensorBlockList, parsed.entries.len);
        @memset(tblocks, .{});
        for (pf.placed, 0..) |pl, bi| {
            if (bi == hi) continue;
            const ti = pl.tensor & VFS_MAX_TENSORS_MASK;
            const code = pl.tensor >> VFS_AXIS_SHIFT;
            if (ti >= tblocks.len) return error.TensorError;
            const tb = &tblocks[ti];
            if (tb.has_blocks and tb.code != code) return error.TensorError;
            tb.has_blocks = true;
            tb.code = code;
            try tb.blocks.append(aa, @intCast(bi));
        }

        var by_key: std.StringHashMapUnmanaged(usize) = .empty;
        try by_key.ensureTotalCapacity(aa, @intCast(parsed.entries.len));
        for (parsed.entries, 0..) |pe, ti| by_key.putAssumeCapacity(pe.key, ti);

        pins[ci_usize].parsed = parsed;
        pins[ci_usize].tensor_blocks = tblocks;
        pins[ci_usize].by_key = by_key;

        // Validate layer presence, 4D shapes, dtypes, bounds, and block layouts across all chunks.
        var marker_only_layer0 = false;
        for (0..n_layers) |li| {
            var chk: KvLayerCheck = .{};
            for (kinds, 0..) |kind, ki| {
                const key = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind });
                const ti_opt = by_key.get(key);
                if (ti_opt == null) {
                    if (ki == 0 and !present[li]) {
                        for (kinds[1..]) |other_kind| {
                            const okey = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, other_kind });
                            if (by_key.get(okey) != null) return error.DiskCacheCorruptChunk;
                        }
                        break;
                    }
                    return error.DiskCacheCorruptChunk;
                }
                if (ki == 0) {
                    if (ci == 0) present[li] = true;
                    if (!present[li]) return error.DiskCacheCorruptChunk;
                }
                const ti = ti_opt.?;
                const pe = &parsed.entries[ti];
                if (pe.shape.len != 4 or pe.shape[0] <= 0 or pe.shape[1] <= 0 or pe.shape[2] <= 0 or pe.shape[3] <= 0) {
                    return error.DiskCacheCorruptChunk;
                }
                if (!validateKvChunkTensorLayout(quant, allow_row_markers, li, ki, pe.shape[0], pe.shape[1], pe.dtype, pe.shape[3], &chk, &marker_only_layer0)) {
                    return error.DiskCacheCorruptChunk;
                }
                if (pe.shape[0] != 1) return .fallback_sequential;
                const have: u64 = @intCast(pe.shape[2]);
                if (have < need) return error.DiskCacheCorruptChunk;
                const heads: usize = @intCast(pe.shape[1]);
                const dim: usize = @intCast(pe.shape[3]);
                const eb: usize = safetensors.itemSize(pe.dtype);
                const row_bytes = std.math.mul(usize, dim, eb) catch return error.DiskCacheCorruptChunk;
                const run_unit = std.math.mul(usize, heads, row_bytes) catch return error.DiskCacheCorruptChunk;
                if (row_bytes == 0 or run_unit == 0) return error.DiskCacheCorruptChunk;

                const sl = &slots[li * kinds.len + ki];
                if (ci == 0) {
                    sl.* = .{
                        .present = true,
                        .dtype = pe.dtype,
                        .elem_bytes = eb,
                        .heads = heads,
                        .dim = dim,
                        .row_bytes = row_bytes,
                    };
                } else {
                    if (!sl.present or sl.dtype != pe.dtype or sl.heads != heads or sl.dim != dim) {
                        return error.DiskCacheCorruptChunk;
                    }
                }

                // Validate block structure for this tensor (row-mapped axis 2 or single-block fixed).
                const tb = &tblocks[ti];
                if (tb.code == 3) {
                    var at: u64 = 0;
                    var prev_group: ?u32 = null;
                    for (tb.blocks.items) |bi| {
                        const pl = pf.placed[bi];
                        if (prev_group != null and pl.group <= prev_group.?) return error.TensorError;
                        prev_group = pl.group;
                        if (pl.len == 0 or pl.len % run_unit != 0) return error.TensorError;
                        const n_rows: u64 = pl.len / run_unit;
                        if (n_rows > have - at) return error.TensorError;
                        at += n_rows;
                    }
                    if (at != have) return error.TensorError;
                } else if (tb.code == 0 and tb.blocks.items.len == 1) {
                    const pl = pf.placed[tb.blocks.items[0]];
                    if (pl.len != pe.nbytes) return error.TensorError;
                } else {
                    return .fallback_sequential;
                }
            }
        }
        // Marker-only chunks must carry ONLY layer-0's marker tensors (reject any extra/orphan keys even past n_layers).
        if (marker_only_layer0 and parsed.entries.len != kinds.len) return error.DiskCacheCorruptChunk;
        if (ci == 0 and !allow_empty_chunks and n_layers > 0) {
            const any_present = for (present) |p| {
                if (p) break true;
            } else false;
            if (!any_present) return error.DiskCacheCorruptChunk;
        }
    }
    failed_chunk.* = null;

    // ── Destination allocation (once per (layer, kind), zero intermediate chunk buffers) ──
    if (!mlx.engine.isStream(s)) return error.TensorError;
    const dst_scope = mlx.engine.enter(s);
    defer dst_scope.end();

    for (0..n_layers) |li| {
        if (!present[li]) continue;
        const rows_held: usize = std.math.cast(usize, limit) orelse return error.DiskCacheCorruptChunk;
        const rows_held_c: c_int = std.math.cast(c_int, rows_held) orelse return error.DiskCacheCorruptChunk;

        for (0..kinds.len) |ki| {
            const idx = li * kinds.len + ki;
            const sl = &slots[idx];
            sl.rows_held = rows_held;
            const head_stride = std.math.mul(usize, rows_held, sl.row_bytes) catch return error.DiskCacheCorruptChunk;
            const total_bytes = std.math.mul(usize, sl.heads, head_stride) catch return error.DiskCacheCorruptChunk;
            const shape = [_]c_int{ 1, @intCast(sl.heads), rows_held_c, @intCast(sl.dim) };
            const made = try mlx_pages.reserveBuffer(&shape, sl.dtype, s);
            dsts[idx].deinit();
            dsts[idx] = made;
            const bytes = mlx.engine.hostWritable(dsts[idx].array) catch return error.TensorError;
            if (bytes.len != total_bytes) return error.DiskCacheCorruptChunk;
            sl.dst_buf = bytes;
        }
    }

    // ── Plan per-chunk BlockOps sorted by (pack, off) ──
    const per_chunk_ops = try aa.alloc([]const BlockOp, n_chunks);
    for (pins, 0..) |*pin, ci_usize| {
        var ops: std.ArrayList(BlockOp) = .empty;
        for (0..n_layers) |li| {
            if (!present[li]) continue;
            for (kinds, 0..) |kind, ki| {
                const key = try std.fmt.bufPrint(&key_buf, "l{d}.{s}", .{ li, kind });
                const ti = pin.by_key.get(key).?;
                const pe = &pin.parsed.entries[ti];
                const tb = &pin.tensor_blocks[ti];
                const sl = &slots[li * kinds.len + ki];
                const head_stride = sl.rows_held * sl.row_bytes;
                const have: u64 = @intCast(pe.shape[2]);

                if (tb.code == 3) {
                    const run_unit = sl.heads * sl.row_bytes;
                    var at: u64 = 0;
                    for (tb.blocks.items) |bi| {
                        const pl = pin.pf.placed[bi];
                        const n_rows: u64 = pl.len / run_unit;
                        const keep_rows: u64 = if (at < pin.need) @min(n_rows, pin.need - at) else 0;
                        if (keep_rows > 0 or !pl.verified) {
                            try ops.append(aa, .{
                                .pack = pl.pack,
                                .off = pl.off,
                                .len = pl.len,
                                .xxh = pl.xxh,
                                .verified = pl.verified,
                                .checked_ptr = &pin.checked[bi],
                                .dst_base = sl.dst_buf.ptr,
                                .heads = sl.heads,
                                .dst_head_stride = head_stride,
                                .dst_row_off = @intCast((pin.c0 + at) * sl.row_bytes),
                                .disk_head_bytes = @intCast(n_rows * sl.row_bytes),
                                .keep_head_bytes = @intCast(keep_rows * sl.row_bytes),
                            });
                        }
                        at += n_rows;
                    }
                } else {
                    const bi = tb.blocks.items[0];
                    const pl = pin.pf.placed[bi];
                    try ops.append(aa, .{
                        .pack = pl.pack,
                        .off = pl.off,
                        .len = pl.len,
                        .xxh = pl.xxh,
                        .verified = pl.verified,
                        .checked_ptr = &pin.checked[bi],
                        .dst_base = sl.dst_buf.ptr,
                        .heads = sl.heads,
                        .dst_head_stride = head_stride,
                        .dst_row_off = @intCast(pin.c0 * sl.row_bytes),
                        .disk_head_bytes = @intCast(have * sl.row_bytes),
                        .keep_head_bytes = @intCast(pin.need * sl.row_bytes),
                    });
                }
            }
        }
        std.mem.sortUnstable(BlockOp, ops.items, {}, BlockOp.before);
        per_chunk_ops[ci_usize] = ops.items;
    }

    // ── Phase 2: execute one parallel direct-pread wave across up to min(n_chunks, 8) workers ──
    switch (executePlannedChunkReadsParallel(allocator, vfs, per_chunk_ops)) {
        .ok => {},
        .symlink_rejected, .corrupt => return error.TensorError,
        .emfile, .io_failed => return .fallback_sequential,
    }

    mark_verified = true;
    _ = shared().parallel_restore_stats.waves.fetchAdd(1, .monotonic);
    return .done;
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
    growthOf: types.GrowthAbiFn,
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
            if (val.ctx == null or types.callGrowth(growthOf, k, ratio) != null) continue;
            out.putRetained(k, val) catch return null;
        }
    }
    if (n > 0) {
        // Every growing key present in `tail` must also exist in `segs[0]`, or a corrupt segment would drop it.
        var tail_it = tail.tensors.iterator();
        while (tail_it.next()) |te| {
            if (te.value_ptr.ctx == null) continue;
            if (types.callGrowth(growthOf, te.key_ptr.*, ratio) != null and segs[0].get(te.key_ptr.*) == null) return null;
        }
        var tit = segs[0].tensors.iterator();
        while (tit.next()) |e| {
            const k = e.key_ptr.*;
            const g = types.callGrowth(growthOf, k, ratio) orelse continue;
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

/// Load the persisted MTP spec snapshot from `fs` for entry `e` (caller has already drained `e`).
pub fn loadSpecSnapFromFs(
    allocator: std.mem.Allocator,
    fs: *const kv_disk_fs.Fs,
    root: []const u8,
    arrays_on: ?mlx.mlx_stream,
    e: *const IndexEntry,
    expected_layers: usize,
    target_config: kv_quant.KVQuantConfig,
    allow_kv_in_kvp: bool,
) ?LoadedSpecSnap {
    const meta = e.spec_mtp orelse return null;
    if (meta.layers != expected_layers) return null;
    const step_i = std.math.cast(c_int, meta.step) orelse return null;
    if (!std.meta.eql(meta.quant, target_config)) {
        log.info("  [disk-cache] spec sidecar declined (quant mismatch)\n", .{});
        return null;
    }

    const rd = reading(arrays_on);
    defer rd.end();
    const cpu = rd.s;
    defer if (mlx.engine.isStream(cpu)) {
        mlx.engine.close();
        mlx.engine.trim();
    };
    const path = std.fmt.allocPrint(allocator, "{s}/e{d}/spec.safetensors", .{ root, e.id }) catch return null;
    defer allocator.free(path);
    var loaded = fs.loadTensors(path, cpu) catch return null;
    defer loaded.deinit();
    if (e.spec_segs.len > 0) {
        const ratio: u32 = if (meta.head) |h| @intCast(@max(h.ratio, 1)) else 1;
        const joined = joinSegmentsFromFs(allocator, fs, root, &loaded, e.id, 'p', e.spec_segs.len, types.wrapGrowth(specGrowth), ratio, cpu) orelse {
            log.info("  [disk-cache] spec sidecar declined (a segment is unreadable)\n", .{});
            return null;
        };
        loaded.deinit();
        loaded = joined;
    }

    const prefix: []const u8 = "m";
    if (!specStampMatches(&loaded, prefix, meta)) {
        log.info("  [disk-cache] spec sidecar declined (stamp mismatch)\n", .{});
        return null;
    }
    const kinds = kvKinds(meta.quant);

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
        var chk: KvLayerCheck = .{};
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
            if (sh.len != 4 or sh[0] <= 0 or sh[1] <= 0 or sh[2] < step_i or sh[3] <= 0 or
                !validateKvTensorLayout(meta.quant, ki, mlx.mlx_array_dtype(arr), sh[3], &chk))
            {
                _ = mlx.mlx_array_free(arr);
                ok = false;
                break :outer;
            }
            // transfer the +1 handed by _get, replacing the empty handle
            const slots = kvSlotPtrs(en, meta.quant);
            slots[ki].deinit();
            slots[ki].* = mlx_pages.InPlace.adopt(arr, .paged);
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
                _ = mlx.mlx_vector_array_append_value(vec, en.values_scales.array);
                if (meta.quant.hasBiases()) {
                    _ = mlx.mlx_vector_array_append_value(vec, en.keys_biases.array);
                    _ = mlx.mlx_vector_array_append_value(vec, en.values_biases.array);
                }
            }
            count += 1;
        }
        if (count == 0) {
            // Under `--kv-offload on` (`kvp_required`), an MTP head past the dense QSA threshold
            // retires its dense KV tensors to `e<id>.kvp` while keeping its QSA history & marks
            // in `spec.safetensors`; allow `count == 0` so `adoptSpecHead` + `restoreKvOffloadSidecar`
            // restore the full MTP head instead of starting blind.
            if (!(allow_kv_in_kvp and meta.head != null)) {
                snap.deinit();
                return null;
            }
        } else {
            mlx.check(mlx.mlx_eval(vec)) catch {
                snap.deinit();
                return null;
            };
        }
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
            return bestHybridMatchEntriesOpt(self.entries.items, prompt_ids, has_tools, quant, limit, media, self.kvp_required);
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
            defer if (mlx.engine.isStream(s)) {
                mlx.engine.close();
                mlx.engine.trim();
            };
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
            try restoreKvIntoImpl(self, cache, e, len, all_ringed, false, s);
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
            defer if (mlx.engine.isStream(s)) {
                mlx.engine.close();
                mlx.engine.trim();
            };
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
            defer if (mlx.engine.isStream(s)) {
                mlx.engine.close();
                mlx.engine.trim();
            };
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
            if (disk_placement.shared().test_qsa_overlay_mismatch) {
                if (qsa_overlay) |*q| {
                    q.deinit(self.allocator);
                    qsa_overlay = null;
                }
                const empty_layers = try self.allocator.alloc(trunk.SSMCacheEntrySnapshot, 0);
                qsa_overlay = .{ .pos = 0, .layers = empty_layers };
            }
            try restoreKvInto(self, cache, e, cp_pos, s);
            errdefer cache.truncate(0, s) catch {};
            try trunk.restoreSsmCheckpointWith(ssm_entries, &cp, s, prefix_arch.aux.ssmHooks());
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
            defer if (mlx.engine.isStream(s)) {
                mlx.engine.close();
                mlx.engine.trim();
            };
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
            try trunk.restoreSsmCheckpointWith(ssm_entries, &cp, s, prefix_arch.aux.ssmHooks());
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
            defer if (mlx.engine.isStream(s)) {
                mlx.engine.close();
                mlx.engine.trim();
            };
            const had_error = mlx.errorPending();
            errdefer mlx.dropLatchedErrorUnless(had_error);
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            if (cp_pos == 0 or cp_pos > e.kv_len) return error.DiskCacheNoCheckpoint;
            if (std.mem.indexOfScalar(u32, e.ssm_positions, cp_pos) == null) return error.DiskCacheNoCheckpoint;
            var cp = try loadSsmFileWithAlt(self, e.id, cp_pos, n_layers, alt_n_layers);
            errdefer cp.deinit(self.allocator);
            try restoreKvIntoImpl(self, cache, e, cp_pos, false, true, s);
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

            pub fn bytesTotal(job: *const PointJob) u64 {
                return job.bytes;
            }

            pub fn pointPos(job: *const PointJob) u32 {
                return job.pos;
            }

            pub fn entryId(job: *const PointJob) u64 {
                return job.id;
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
            try restoreKvIntoImpl(self, cache, e, job.pos, false, true, s);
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
            return restoreKvIntoImpl(self, cache, e, limit, false, false, s);
        }

        fn restoreKvIntoImpl(self: *DiskTier, cache: *KVCache, e: *IndexEntry, limit: u32, allow_empty_chunks: bool, allow_row_markers: bool, s: mlx.mlx_stream) !void {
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
            defer if (mlx.engine.isStream(s)) {
                mlx.engine.close();
                mlx.engine.trim();
            };
            const n_chunks: u32 = @intCast((@as(u64, limit) + self.chunk_tokens - 1) / self.chunk_tokens);
            if (n_chunks == 0) return error.DiskCacheEmptyEntry;
            self.chunks_loaded_last = n_chunks;

            const rd = mod.reading(self.arrays_on);
            defer rd.end();
            const cpu = rd.s;

            const kinds = kvKinds(quant);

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

            const row_markers_allowed = allow_row_markers and e.ssm_positions.len > 0;
            // Two-phase parallel header-prescan direct-pread wave for multi-chunk restores (`O_NOFOLLOW`, `F_NOCACHE=1`,
            // `F_RDAHEAD=0`, peak 1 open FD in Phase 1, up to `min(n_chunks, 8)` workers in Phase 2). Falls back cleanly
            // to sequential `self.fs.loadTensors` for single-chunk restores, unsupported layouts, or exhausted FDs.
            {
                var failed_ci: ?u32 = null;
                errdefer if (failed_ci) |ci| {
                    if (!index.chunkOnDisk(self, e, ci)) index.poisonEntry(self, e, "chunk file missing or short");
                };
                const par = try mod.tryParallelRestoreKv(
                    self.allocator,
                    self.fs.vfs,
                    e.id,
                    self.chunk_tokens,
                    n_chunks,
                    limit,
                    allow_empty_chunks,
                    n_layers,
                    quant,
                    row_markers_allowed,
                    kinds,
                    dsts,
                    present,
                    &failed_ci,
                    s,
                );
                switch (par) {
                    .done => {
                        installRestoredKv(cache, dsts, present, kinds.len, limit);
                        return;
                    },
                    .fallback_sequential => {
                        for (dsts) |*d| d.deinit();
                        @memset(present, false);
                    },
                }
            }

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
                try applyKvChunkToBuffers(&loaded, chunk_i, c0, need, limit, n_layers, quant, row_markers_allowed, kinds, dsts, present, s);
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

        /// Load the persisted MTP spec snapshot as a transient `KVCacheSnapshot` the
        /// caller restores from and then deinits. Best-effort in every direction.
        pub fn loadSpecSnap(self: *DiskTier, idx: usize, expected_layers: usize, target_config: kv_quant.KVQuantConfig) ?LoadedSpecSnap {
            // Best-effort sidecar load: drop any MLX error latch this call raises so the caller's turn stays healthy.
            const had_error = mlx.errorPending();
            defer mlx.dropLatchedErrorUnless(had_error);
            index.drainEntry(self, self.entries.items[idx].id);
            const e = &self.entries.items[idx];
            return loadSpecSnapFromFs(self.allocator, &self.fs, self.root, self.arrays_on, e, expected_layers, target_config, self.kvp_required);
        }

        pub fn joinSegments(
            self: *DiskTier,
            tail: *const safetensors.Loaded,
            id: u64,
            letter: u8,
            n: usize,
            growthOf: types.GrowthAbiFn,
            ratio: u32,
            cpu: mlx.mlx_stream,
        ) ?safetensors.Loaded {
            return joinSegmentsFromFs(self.allocator, &self.fs, self.root, tail, id, letter, n, growthOf, ratio, cpu);
        }
    };
}
