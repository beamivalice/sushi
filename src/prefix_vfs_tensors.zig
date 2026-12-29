//! Tensor files on the prefix VFS: content-addressed block codec between arrays and `prefix_vfs.zig`'s byte blocks.
//!
//! A file is a standard safetensors image stored as blocks:
//!   - a tensor with a `RowMap` is cut at absolute token positions that are multiples of `GROUP_TOKENS`; one block holds
//!     one group's rows of one tensor, head by head (`[outer, rows, inner]` gathered per outer index), so a file that
//!     grows or shifts keeps the blocks of every group it holds whole;
//!   - any other tensor is cut at `FIXED_PART` bytes;
//!   - the header block comes last, so the unchanged blocks of a rewritten file are a prefix of its block list.
//! Every segment is tagged `(tensor | axis + 1 << 24, group or part)`, so a load needs no row map: the file says how to
//! put itself back. `loadTensors` pins the file, releases the VFS lock, checks each block's XXH3 hash, and scatters block
//! bytes directly into Cooler `metal.Buffer` tensors or MLX arrays via `safetensors.zig` without reconstructing any
//! safetensors byte stream or calling `mlx_load_safetensors_reader`. Blocks are read in pack order, each run of
//! neighbours in one read straight into its destinations (`Reader`).

const std = @import("std");
const xxh3 = @import("xxh3.zig");
const mlx = @import("tensor.zig");
const prefix_vfs = @import("prefix/store.zig");
const st = @import("safetensors.zig");
const log = @import("log.zig");

const Allocator = std.mem.Allocator;
const Vfs = prefix_vfs.Store;
const Segment = prefix_vfs.Segment;

pub const MetaPair = st.MetaPair;
pub const Tensor = st.Tensor;
pub const Loaded = st.Loaded;
pub const Named = st.Named;
pub const Sink = st.Sink;
pub const bytesOf = st.bytesOf;

/// Rows are grouped by absolute token position in groups of this many tokens.
pub const GROUP_TOKENS: u64 = 256;
/// A tensor without a row map is cut into blocks of this many bytes.
pub const FIXED_PART: usize = 8 << 20;

const AXIS_SHIFT = 24;
const MAX_TENSORS: usize = 1 << AXIS_SHIFT;
const MAX_AXIS = 16;

pub const RowMap = @import("kv_disk_types.zig").RowMap;

/// The byte size of the safetensors file for `tensors` and `meta`, without reading any array back.
pub fn encodedSize(allocator: Allocator, tensors: []const Tensor, meta: []const MetaPair) !u64 {
    const head = try st.encodeHeader(allocator, tensors, meta);
    defer allocator.free(head);
    var n: u64 = head.len;
    for (tensors) |t| n += st.nbytesOf(t.arr);
    return n;
}

fn rowTag(ti: usize, axis: u8) u32 {
    return (@as(u32, axis) + 1) << AXIS_SHIFT | @as(u32, @intCast(ti));
}

fn validate(tensors: []const Tensor, row_maps: []const ?RowMap) !void {
    if (tensors.len >= MAX_TENSORS) return error.DiskCacheBadShape;
    if (row_maps.len != 0 and row_maps.len != tensors.len) return error.DiskCacheBadShape;
    if (row_maps.len == 0) return;
    for (row_maps, tensors) |m_opt, t| {
        const m = m_opt orelse continue;
        if (m.per_row == 0 or m.axis >= MAX_AXIS or m.axis >= mlx.mlx_array_ndim(t.arr)) return error.DiskCacheBadShape;
    }
}

const Cut = struct {
    group: u32,
    tensor: u32,
    from: usize,
    to: usize,

    fn lessThan(_: void, a: Cut, b: Cut) bool {
        if (a.group != b.group) return a.group < b.group;
        if (a.tensor != b.tensor) return a.tensor < b.tensor;
        return a.from < b.from;
    }
};

/// The row ranges of a tensor of `rows` rows, one per group its rows fall in, ascending.
fn cutRows(list: *std.ArrayList(Cut), allocator: Allocator, ti: usize, map: RowMap, rows: usize) !void {
    var i: usize = 0;
    while (i < rows) {
        const step = std.math.mul(u64, @intCast(i), map.per_row) catch return error.DiskCacheBadShape;
        const pos = std.math.add(u64, map.pos0, step) catch return error.DiskCacheBadShape;
        const g = pos / GROUP_TOKENS;
        if (g >= prefix_vfs.UNTAGGED) return error.DiskCacheBadShape;
        // The first row of the next group: the smallest j with pos0 + j * per_row >= (g + 1) * GROUP_TOKENS.
        const next_group = std.math.mul(u64, g + 1, GROUP_TOKENS) catch return error.DiskCacheBadShape;
        const edge = next_group - map.pos0;
        const next = std.math.divCeil(u64, edge, map.per_row) catch unreachable;
        const to: usize = @intCast(@min(next, rows));
        if (to <= i) return error.DiskCacheBadShape;
        try list.append(allocator, .{ .group = @intCast(g), .tensor = @intCast(ti), .from = i, .to = to });
        i = to;
    }
}

/// Bytes of rows `[from, to)` of a `[outer, rows, inner]` tensor, gathered outer index by outer index.
fn gather(dst: []u8, src: []const u8, outer: usize, rows: usize, inner_bytes: usize, from: usize, to: usize) void {
    const run = (to - from) * inner_bytes;
    for (0..outer) |o| @memcpy(dst[o * run ..][0..run], src[(o * rows + from) * inner_bytes ..][0..run]);
}

fn freeSegments(allocator: Allocator, list: *std.ArrayList(Segment)) void {
    for (list.items) |sg| allocator.free(sg.bytes);
    list.deinit(allocator);
}

/// One segment of a file before its bytes exist: rows `[from, to)` of a row-mapped tensor, bytes `[from, to)` of a
/// fixed one, raw bytes `[from, to)` sliced directly from a serialized safetensors buffer, or the header.
const Piece = struct {
    what: enum { rows, fixed, raw, head },
    ti: u32 = 0,
    tag: u32 = prefix_vfs.UNTAGGED,
    group: u32 = prefix_vfs.UNTAGGED,
    from: usize = 0,
    to: usize = 0,
    len: usize,
};

/// The file's segments in order: every tensor's row groups (by group, then tensor), the fixed tensors' parts, then
/// the header.
fn planPieces(allocator: Allocator, row_maps: []const ?RowMap, conts: []const mlx.mlx_array, head_len: usize) ![]Piece {
    var pieces: std.ArrayList(Piece) = .empty;
    errdefer pieces.deinit(allocator);
    var cuts: std.ArrayList(Cut) = .empty;
    defer cuts.deinit(allocator);
    for (conts, 0..) |arr, ti| {
        const m = if (row_maps.len == 0) null else row_maps[ti];
        if (m) |map| {
            const shape = mlx.getShape(arr);
            if (st.nbytesOf(arr) == 0) continue;
            try cutRows(&cuts, allocator, ti, map, @intCast(shape[map.axis]));
        }
    }
    std.mem.sortUnstable(Cut, cuts.items, {}, Cut.lessThan);
    for (cuts.items) |c| {
        const arr = conts[c.tensor];
        const map = row_maps[c.tensor].?;
        const rows: usize = @intCast(mlx.getShape(arr)[map.axis]);
        const row_bytes: usize = @intCast(st.nbytesOf(arr) / rows);
        try pieces.append(allocator, .{ .what = .rows, .ti = c.tensor, .tag = rowTag(c.tensor, map.axis), .group = c.group, .from = c.from, .to = c.to, .len = (c.to - c.from) * row_bytes });
    }
    for (conts, 0..) |arr, ti| {
        if (row_maps.len != 0 and row_maps[ti] != null) continue;
        const n: usize = @intCast(st.nbytesOf(arr));
        var off: usize = 0;
        var part: u32 = 0;
        while (off < n) : (part += 1) {
            const len = @min(FIXED_PART, n - off);
            try pieces.append(allocator, .{ .what = .fixed, .ti = @intCast(ti), .tag = @intCast(ti), .group = part, .from = off, .to = off + len, .len = len });
            off += len;
        }
    }
    try pieces.append(allocator, .{ .what = .head, .len = head_len });
    return pieces.toOwnedSlice(allocator);
}

/// The bytes of a rows or fixed piece, into `dst` (`p.len` bytes).
fn fillPiece(p: Piece, row_maps: []const ?RowMap, conts: []const mlx.mlx_array, dst: []u8) !void {
    const arr = conts[p.ti];
    const src = st.bytesOf(arr) orelse return error.DiskCacheUnreadable;
    switch (p.what) {
        .rows => {
            const map = row_maps[p.ti].?;
            const shape = mlx.getShape(arr);
            const rows: usize = @intCast(shape[map.axis]);
            var outer: usize = 1;
            for (shape[0..map.axis]) |d| outer *= @intCast(d);
            const inner_bytes: usize = @intCast(st.nbytesOf(arr) / (outer * rows));
            gather(dst, src, outer, rows, inner_bytes, p.from, p.to);
        },
        .fixed => @memcpy(dst, src[p.from..p.to]),
        .raw, .head => unreachable,
    }
}

/// A tensor file read back once and handed out in order as payloads of at most `max` bytes (a piece larger than
/// `max` is one of its own): the parts of a file held with `Vfs.holdPart`, each copied only when it is taken.
pub const Parts = struct {
    allocator: Allocator,
    head: ?[]u8,
    conts: []mlx.mlx_array = &.{},
    row_maps: []const ?RowMap = &.{},
    /// Borrowed raw safetensors image when constructed via `initFromBytes`; must outlive `Parts`.
    raw_bytes: []const u8 = &.{},
    pieces: []Piece,
    next: usize = 0,
    /// The safetensors file's size.
    size: u64,

    /// `row_maps` is empty or parallel to `tensors`, and must outlive the `Parts`.
    pub fn init(allocator: Allocator, tensors: []const Tensor, meta: []const MetaPair, row_maps: []const ?RowMap, s: mlx.mlx_stream) !Parts {
        try validate(tensors, row_maps);
        const head = try st.encodeHeader(allocator, tensors, meta);
        errdefer allocator.free(head);
        const conts = try st.materialize(allocator, tensors, s);
        errdefer st.freeArrays(allocator, conts);
        const pieces = try planPieces(allocator, row_maps, conts, head.len);
        var size: u64 = 0;
        for (pieces) |p| size += p.len;
        return .{ .allocator = allocator, .head = head, .conts = conts, .row_maps = row_maps, .pieces = pieces, .size = size };
    }

    /// Slices an already-serialized safetensors image directly into VFS-tagged fixed-tensor pieces + header block
    /// without round-tripping through MLX/Metal arrays. `bytes` must outlive `Parts`.
    pub fn initFromBytes(allocator: Allocator, bytes: []const u8) !Parts {
        if (bytes.len < 8) return error.SafetensorsCorrupt;
        const hlen = std.mem.readInt(u64, bytes[0..8], .little);
        if (hlen > st.MAX_HEADER_BYTES) return error.SafetensorsCorrupt;
        const data_start_u64 = std.math.add(u64, 8, hlen) catch return error.SafetensorsCorrupt;
        if (data_start_u64 > bytes.len) return error.SafetensorsCorrupt;
        const data_start: usize = @intCast(data_start_u64);

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const parsed = try st.parseHeader(arena.allocator(), bytes[0..data_start]);
        if (parsed.entries.len >= MAX_TENSORS) return error.DiskCacheBadShape;
        const data_len: u64 = bytes.len - data_start;

        var pieces: std.ArrayList(Piece) = .empty;
        errdefer pieces.deinit(allocator);
        var size: u64 = data_start;
        for (parsed.entries, 0..) |e, ti| {
            const data_end = std.math.add(u64, e.offset, e.nbytes) catch return error.SafetensorsCorrupt;
            if (data_end > data_len) return error.SafetensorsCorrupt;
            const base = data_start + @as(usize, @intCast(e.offset));
            var off: usize = 0;
            var part: u32 = 0;
            while (off < e.nbytes) : (part += 1) {
                const len = @min(FIXED_PART, e.nbytes - off);
                try pieces.append(allocator, .{
                    .what = .raw,
                    .ti = @intCast(ti),
                    .tag = @intCast(ti),
                    .group = part,
                    .from = base + off,
                    .to = base + off + len,
                    .len = len,
                });
                off += len;
            }
            size += e.nbytes;
        }
        try pieces.append(allocator, .{ .what = .head, .from = 0, .to = data_start, .len = data_start });
        const head = try allocator.dupe(u8, bytes[0..data_start]);
        errdefer allocator.free(head);
        const owned_pieces = try pieces.toOwnedSlice(allocator);
        return .{ .allocator = allocator, .head = head, .raw_bytes = bytes, .pieces = owned_pieces, .size = size };
    }

    pub fn deinit(self: *Parts) void {
        if (self.head) |h| self.allocator.free(h);
        if (self.conts.len > 0) st.freeArrays(self.allocator, self.conts);
        self.allocator.free(self.pieces);
    }

    pub fn done(self: *const Parts) bool {
        return self.next == self.pieces.len;
    }

    fn end(self: *const Parts, max: u64) usize {
        var n: u64 = 0;
        var i = self.next;
        while (i < self.pieces.len) : (i += 1) {
            if (n > 0 and n + self.pieces[i].len > max) break;
            n += self.pieces[i].len;
        }
        return i;
    }

    /// The byte size of the part `take(max, ...)` returns next.
    pub fn nextLen(self: *const Parts, max: u64) u64 {
        var n: u64 = 0;
        for (self.pieces[self.next..self.end(max)]) |p| n += p.len;
        return n;
    }

    /// The next part, its bytes allocated with the `Parts`' allocator.
    pub fn take(self: *Parts, max: u64, kind: prefix_vfs.Kind) !prefix_vfs.OwnedPayload {
        const a = self.allocator;
        const stop = self.end(max);
        var segs: std.ArrayList(Segment) = .empty;
        errdefer freeSegments(a, &segs);
        try segs.ensureTotalCapacity(a, stop - self.next);
        for (self.pieces[self.next..stop]) |p| {
            if (p.what == .head) {
                segs.appendAssumeCapacity(.{ .bytes = self.head.? });
                self.head = null;
                continue;
            }
            const buf = try a.alloc(u8, p.len);
            errdefer a.free(buf);
            if (p.what == .raw) {
                @memcpy(buf, self.raw_bytes[p.from..p.to]);
            } else {
                try fillPiece(p, self.row_maps, self.conts, buf);
            }
            segs.appendAssumeCapacity(.{ .bytes = buf, .tensor = p.tag, .group = p.group });
        }
        self.next = stop;
        return .{ .kind = kind, .segments = try segs.toOwnedSlice(a) };
    }
};

/// Holds an already-serialized safetensors image directly in `vfs` as tagged fixed-tensor blocks + header block.
pub fn stageSafetensorsBytes(
    vfs: *Vfs,
    path: []const u8,
    mode: prefix_vfs.HoldMode,
    bytes: []const u8,
    kind: prefix_vfs.Kind,
) !prefix_vfs.Ticket {
    var parts = try Parts.initFromBytes(vfs.allocator, bytes);
    defer parts.deinit();
    return vfs.hold(path, mode, try parts.take(std.math.maxInt(u64), kind));
}

/// Reads `tensors` back on the caller's thread and holds the file's blocks in `vfs`. The VFS steps that follow
/// (`appendBlocks`, `fillBlocks`, `journalRecord`, `publishTicket`) never touch an array. `row_maps` is empty or
/// parallel to `tensors`. The ticket's `size` is the safetensors file's size. A refused input stages nothing.
pub fn stageTensors(
    vfs: *Vfs,
    path: []const u8,
    mode: prefix_vfs.HoldMode,
    tensors: []const Tensor,
    meta: []const MetaPair,
    row_maps: []const ?RowMap,
    kind: prefix_vfs.Kind,
    s: mlx.mlx_stream,
) !prefix_vfs.Ticket {
    var parts = try Parts.init(vfs.allocator, tensors, meta, row_maps, s);
    defer parts.deinit();
    return vfs.hold(path, mode, try parts.take(std.math.maxInt(u64), kind));
}

/// `stageTensors` and the VFS publish in one call: the file is visible when it returns. Returns the file's size.
pub fn saveTensors(
    vfs: *Vfs,
    path: []const u8,
    tensors: []const Tensor,
    meta: []const MetaPair,
    row_maps: []const ?RowMap,
    kind: prefix_vfs.Kind,
    s: mlx.mlx_stream,
) !u64 {
    const ticket = try stageTensors(vfs, path, .replace, tensors, meta, row_maps, kind, s);
    return (try vfs.publish(ticket)).size;
}

const Entry = struct {
    key: []const u8,
    dtype: mlx.mlx_dtype,
    shape: []c_int,
    nbytes: usize,
    /// 0 for a fixed tensor, `axis + 1` for a row tensor.
    code: u32 = 0,
    blocks: std.ArrayList(u32) = .empty,

    fn named(self: *const Entry) Named {
        return .{ .key = self.key, .dtype = self.dtype, .shape = self.shape };
    }
};

/// Validated row-tensor geometry shared by `Decoded.tensorBytes` and `queueEntry`.
const RowLayout = struct { rows: usize, outer: usize, inner_bytes: usize, run_unit: usize };

fn rowLayout(e: *const Entry) !RowLayout {
    const axis = e.code - 1;
    if (axis >= e.shape.len or e.nbytes == 0) return error.VfsCorrupt;
    const rows: usize = @intCast(e.shape[axis]);
    var outer: usize = 1;
    for (e.shape[0..axis]) |d| outer = std.math.mul(usize, outer, @intCast(d)) catch return error.VfsCorrupt;
    const outer_rows = std.math.mul(usize, outer, rows) catch return error.VfsCorrupt;
    if (outer_rows == 0 or e.nbytes % outer_rows != 0) return error.VfsCorrupt;
    const inner_bytes = e.nbytes / outer_rows;
    const run_unit = std.math.mul(usize, outer, inner_bytes) catch return error.VfsCorrupt;
    if (inner_bytes == 0 or run_unit == 0) return error.VfsCorrupt;
    return .{ .rows = rows, .outer = outer, .inner_bytes = inner_bytes, .run_unit = run_unit };
}

/// A file's payload, parsed: the header's tensors and which blocks hold each.
const Decoded = struct {
    arena: std.heap.ArenaAllocator,
    allocator: Allocator,
    payload: prefix_vfs.OwnedPayload,
    head_idx: usize,
    entries: []Entry,
    meta: []MetaPair,

    fn deinit(self: *Decoded) void {
        self.payload.deinit(self.allocator);
        self.arena.deinit();
    }

    fn header(self: *const Decoded) []const u8 {
        return self.payload.segments[self.head_idx].bytes;
    }

    /// Entry `e`'s bytes, put back in file order; its blocks are freed as they are consumed.
    fn tensorBytes(self: *Decoded, e: *const Entry) ![]u8 {
        const a = self.allocator;
        const out = try a.alloc(u8, e.nbytes);
        errdefer a.free(out);
        const segs = self.payload.segments;
        if (e.code == 0) {
            var off: usize = 0;
            var prev: ?u32 = null;
            for (e.blocks.items) |bi| {
                const sg = segs[bi];
                if (prev != null and sg.group <= prev.?) return error.VfsCorrupt;
                prev = sg.group;
                if (sg.bytes.len > e.nbytes - off) return error.VfsCorrupt;
                @memcpy(out[off..][0..sg.bytes.len], sg.bytes);
                off += sg.bytes.len;
                a.free(sg.bytes);
                segs[bi].bytes = &.{};
            }
            if (off != e.nbytes) return error.VfsCorrupt;
            return out;
        }
        const rl = try rowLayout(e);
        var at: usize = 0;
        var prev: ?u32 = null;
        for (e.blocks.items) |bi| {
            const sg = segs[bi];
            if (prev != null and sg.group <= prev.?) return error.VfsCorrupt;
            prev = sg.group;
            if (sg.bytes.len == 0 or sg.bytes.len % rl.run_unit != 0) return error.VfsCorrupt;
            const n = sg.bytes.len / rl.run_unit;
            if (n > rl.rows - at) return error.VfsCorrupt;
            const run = n * rl.inner_bytes;
            for (0..rl.outer) |o| @memcpy(out[(o * rl.rows + at) * rl.inner_bytes ..][0..run], sg.bytes[o * run ..][0..run]);
            at += n;
            a.free(sg.bytes);
            segs[bi].bytes = &.{};
        }
        if (at != rl.rows) return error.VfsCorrupt;
        return out;
    }
};

fn decode(vfs: *Vfs, allocator: Allocator, path: []const u8) !Decoded {
    var payload = try vfs.readPayload(allocator, path);
    errdefer payload.deinit(allocator);
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const tags = try aa.alloc(u32, payload.segments.len);
    for (payload.segments, tags) |sg, *t| t.* = sg.tensor;
    const hi = try headIndex(tags);
    const lay = try parseLayout(aa, payload.segments[hi].bytes, tags, hi);
    return .{ .arena = arena, .allocator = allocator, .payload = payload, .head_idx = hi, .entries = lay.entries, .meta = lay.meta };
}

/// The one block a file's header is: the only untagged one.
fn headIndex(tags: []const u32) !usize {
    var head_idx: ?usize = null;
    for (tags, 0..) |t, i| {
        if (t != prefix_vfs.UNTAGGED) continue;
        if (head_idx != null) return error.VfsCorrupt;
        head_idx = i;
    }
    return head_idx orelse error.VfsCorrupt;
}

const Layout = struct { entries: []Entry, meta: []MetaPair };

/// The header `head` (block `hi` of a file whose blocks carry `tags`) parsed: its tensors, each with the blocks that
/// hold it, and its metadata. Allocated in `aa`.
fn parseLayout(aa: Allocator, head: []const u8, tags: []const u32, hi: usize) !Layout {
    const parsed = st.parseHeader(aa, head) catch |e| return if (e == error.OutOfMemory) e else error.VfsCorrupt;
    const entries = try aa.alloc(Entry, parsed.entries.len);
    for (parsed.entries, entries) |pe, *e| {
        e.* = .{ .key = pe.key, .dtype = pe.dtype, .shape = pe.shape, .nbytes = pe.nbytes };
    }
    for (tags, 0..) |tag, i| {
        if (i == hi) continue;
        const ti = tag & (MAX_TENSORS - 1);
        const code = tag >> AXIS_SHIFT;
        if (ti >= entries.len) return error.VfsCorrupt;
        const e = &entries[ti];
        if (e.blocks.items.len != 0 and e.code != code) return error.VfsCorrupt;
        e.code = code;
        try e.blocks.append(aa, @intCast(i));
    }
    return .{ .entries = entries, .meta = parsed.meta };
}

/// Loads `path` directly from its VFS blocks into Cooler Metal buffers (when `s` is Cooler's stream) or evaluated MLX
/// arrays, checking each block's XXH3 hash with no layer lock held. A block whose checksum fails, or a file that does
/// not parse, raises `error.TensorError`.
pub fn loadTensors(vfs: *Vfs, path: []const u8, s: mlx.mlx_stream) !Loaded {
    const src = Source.open(vfs, path) catch |e| return loadError(path, e);
    defer src.close();
    return loadPinned(src, s) catch |e| loadError(path, e);
}

fn loadPinned(src: *Source, s: mlx.mlx_stream) !Loaded {
    const scope = if (mlx.engine.isStream(s)) mlx.engine.enter(s) else null;
    defer if (scope) |sc| sc.end();
    var loaded = Loaded.init(src.vfs.allocator);
    errdefer loaded.deinit();
    const BlockFill = struct {
        src: *Source,
        e: *const Entry,
        fn run(ctx: @This(), dst: []u8) anyerror!void {
            var items: std.ArrayList(Item) = .empty;
            defer items.deinit(ctx.src.vfs.allocator);
            var dsts: std.ArrayList([]u8) = .empty;
            defer dsts.deinit(ctx.src.vfs.allocator);
            try queueEntry(&items, ctx.src.vfs.allocator, ctx.src, ctx.e, dst);
            std.mem.sortUnstable(Item, items.items, {}, Item.before);
            var at: usize = 0;
            var bad: usize = 0;
            while (at < items.items.len) at = try readRunOf(ctx.src.vfs, &dsts, items.items, at, std.math.maxInt(u64), &bad);
        }
    };
    for (src.entries) |*e| {
        const arr = try st.makeArrayFilled(src.vfs.allocator, e.dtype, e.shape, e.nbytes, s, BlockFill{ .src = src, .e = e }, BlockFill.run);
        errdefer _ = mlx.mlx_array_free(arr);
        try loaded.put(e.key, arr);
    }
    for (src.meta) |m| try loaded.putMeta(m.key, m.value);
    return loaded;
}

/// Loads an in-memory safetensors image directly into Cooler Metal buffers or MLX arrays. A buffer that does not parse
/// raises `error.TensorError`.
pub fn loadBytes(allocator: Allocator, bytes: []const u8, s: mlx.mlx_stream) !Loaded {
    return st.loadBytes(allocator, bytes, s) catch |e| switch (e) {
        error.OutOfMemory => e,
        else => error.TensorError,
    };
}

/// The pinned file `path`'s tensors read into the bytes `sink` names, each block checked as `loadTensors` checks it, and
/// no array made; its metadata, in `aa`. A file that does not parse or a block that fails raises `error.TensorError`.
pub fn readInto(vfs: *Vfs, path: []const u8, aa: Allocator, sink: Sink) ![]const MetaPair {
    return readIntoOr(vfs, path, aa, sink) catch |e| loadError(path, e);
}

fn readIntoOr(vfs: *Vfs, path: []const u8, aa: Allocator, sink: Sink) ![]const MetaPair {
    var r = Reader.init(vfs);
    defer r.deinit();
    const meta = try r.addOr(path, aa, sink);
    while (try r.stepOr(std.math.maxInt(u64))) {}
    return meta;
}

/// One block's read: `outer` runs of `run` bytes, one after another in pack `pack` from `off`, each landing `stride`
/// bytes past the last from `base` (a row block's heads; a fixed block is one run).
const Item = struct {
    pack: u32,
    off: u64,
    base: [*]u8,
    run: usize,
    outer: usize,
    stride: usize,
    xxh: u64,
    /// Where a matched hash is recorded; null for a block this process already read whole or wrote.
    checked: ?*bool,
    src: *const Source,

    fn bytes(it: Item) u64 {
        return @as(u64, it.run) * it.outer;
    }

    fn before(_: void, a: Item, b: Item) bool {
        if (a.pack != b.pack) return a.pack < b.pack;
        if (a.off != b.off) return a.off < b.off;
        return @intFromPtr(a.base) < @intFromPtr(b.base);
    }
};

/// Queues the reads of entry `e`'s blocks, which put its bytes into `out` in file order (a row tensor's runs back at
/// each outer index).
fn queueEntry(items: *std.ArrayList(Item), allocator: Allocator, src: *Source, e: *const Entry, out: []u8) !void {
    if (out.len != e.nbytes) return error.VfsCorrupt;
    const placed = src.pf.placed;
    try items.ensureUnusedCapacity(allocator, e.blocks.items.len);
    var prev: ?u32 = null;
    if (e.code == 0) {
        var off: usize = 0;
        for (e.blocks.items) |bi| {
            const pl = placed[bi];
            if (prev != null and pl.group <= prev.?) return error.VfsCorrupt;
            prev = pl.group;
            if (pl.len > e.nbytes - off) return error.VfsCorrupt;
            if (pl.len > 0) items.appendAssumeCapacity(.{ .pack = pl.pack, .off = pl.off, .base = out[off..].ptr, .run = pl.len, .outer = 1, .stride = 0, .xxh = pl.xxh, .checked = if (pl.verified) null else &src.checked[bi], .src = src });
            off += pl.len;
        }
        if (off != e.nbytes) return error.VfsCorrupt;
        return;
    }
    const rl = try rowLayout(e);
    var at: usize = 0;
    for (e.blocks.items) |bi| {
        const pl = placed[bi];
        if (prev != null and pl.group <= prev.?) return error.VfsCorrupt;
        prev = pl.group;
        if (pl.len == 0 or pl.len % rl.run_unit != 0) return error.VfsCorrupt;
        const n = pl.len / rl.run_unit;
        if (n > rl.rows - at) return error.VfsCorrupt;
        items.appendAssumeCapacity(.{ .pack = pl.pack, .off = pl.off, .base = out[at * rl.inner_bytes ..].ptr, .run = n * rl.inner_bytes, .outer = rl.outer, .stride = rl.rows * rl.inner_bytes, .xxh = pl.xxh, .checked = if (pl.verified) null else &src.checked[bi], .src = src });
        at += n;
    }
    if (at != rl.rows) return error.VfsCorrupt;
}

/// Reads the blocks of `items` (sorted by `Item.before`) from `at` on that sit one after another in their pack, in one
/// `Vfs.readRun`, and checks each against its hash: the first block whatever its size, then those that fit in
/// `max_bytes`. Returns the index after the last block read; on an error `bad` is the block it is about. The blocks'
/// destinations are disjoint: a block is hashed where it landed, after the whole run is read.
fn readRunOf(vfs: *Vfs, dsts: *std.ArrayList([]u8), items: []const Item, at: usize, max_bytes: u64, bad: *usize) !usize {
    dsts.clearRetainingCapacity();
    bad.* = at;
    const first = items[at];
    var end = first.off;
    var bytes: u64 = 0;
    var j = at;
    while (j < items.len) : (j += 1) {
        const it = items[j];
        if (it.pack != first.pack or it.off != end) break;
        if (j > at and it.bytes() > max_bytes -| bytes) break;
        try dsts.ensureUnusedCapacity(vfs.allocator, it.outer);
        for (0..it.outer) |o| dsts.appendAssumeCapacity((it.base + o * it.stride)[0..it.run]);
        end = std.math.add(u64, end, it.bytes()) catch {
            bad.* = j;
            return error.VfsCorrupt;
        };
        bytes += it.bytes();
    }
    try vfs.readRun(first.pack, first.off, dsts.items);
    for (items[at..j], at..) |it, i| {
        const checked = it.checked orelse continue;
        var h: xxh3.Stream = .{};
        for (0..it.outer) |o| h.update((it.base + o * it.stride)[0..it.run]);
        if (h.final() != it.xxh) {
            bad.* = i;
            return error.VfsCorrupt;
        }
        checked.* = true;
    }
    return j;
}

/// Tensor files read into the bytes their sinks name with no array made, every block of every file in pack order: a run
/// of blocks that sit one after another on the volume is one read, straight into its destinations, which the sinks
/// keep disjoint. `add` pins a file and reads its header alone; `step` then reads a bounded part, so a caller may leave
/// between two steps and come back. The files stay pinned until `deinit`.
pub const Reader = struct {
    vfs: *Vfs,
    sources: std.ArrayList(*Source) = .empty,
    items: std.ArrayList(Item) = .empty,
    dsts: std.ArrayList([]u8) = .empty,
    at: usize = 0,
    sorted: bool = false,
    /// Bytes still to read.
    left: u64 = 0,
    /// Runs read so far: a run is one read call unless it passes what one call takes (`Vfs.readRun`).
    runs: u64 = 0,
    /// The file of the block a step failed on.
    failed: ?[]const u8 = null,

    pub fn init(vfs: *Vfs) Reader {
        return .{ .vfs = vfs };
    }

    /// Unpins the files; the blocks whose hash matched are trusted from here on.
    pub fn deinit(self: *Reader) void {
        const a = self.vfs.allocator;
        for (self.sources.items) |src| src.close();
        self.sources.deinit(a);
        self.items.deinit(a);
        self.dsts.deinit(a);
    }

    /// Pins the file `path` and queues the read of each tensor `sink` takes; its metadata, in `aa`. Before the first
    /// `step`. A file that does not parse raises `error.TensorError`.
    pub fn add(self: *Reader, path: []const u8, aa: Allocator, sink: Sink) ![]const MetaPair {
        return self.addOr(path, aa, sink) catch |e| loadError(path, e);
    }

    fn addOr(self: *Reader, path: []const u8, aa: Allocator, sink: Sink) ![]const MetaPair {
        std.debug.assert(self.at == 0);
        const a = self.vfs.allocator;
        try self.sources.ensureUnusedCapacity(a, 1);
        const src = try Source.open(self.vfs, path);
        errdefer src.close();
        const from = self.items.items.len;
        // A file that fails half queued leaves none of its reads or pins behind.
        errdefer self.items.shrinkRetainingCapacity(from);
        try sink.begin(src.meta);
        for (src.entries) |*e| if (try sink.take(e.named(), e.nbytes)) |out| try queueEntry(&self.items, a, src, e, out);
        const meta = try aa.alloc(MetaPair, src.meta.len);
        for (src.meta, meta) |m, *d| d.* = .{ .key = try aa.dupe(u8, m.key), .value = try aa.dupe(u8, m.value) };
        self.sources.appendAssumeCapacity(src);
        for (self.items.items[from..]) |it| self.left += it.bytes();
        self.sorted = false;
        return meta;
    }

    const MAX_PARALLEL_READERS: usize = 8;
    const MAX_RESTORE_WORKERS_CAP: usize = 32;
    const MAX_PARALLEL_RUN_BYTES: u64 = 8 << 20;
    const STAGE_ALIGN: usize = 16384;
    const STAGE_MIN_BYTES: u64 = 64 * 1024;
    /// Per-worker aligned staging buffer cap (2 MiB = 128 × 16 KiB DMA window, bounding 32 workers to <= 64 MiB).
    pub const MAX_STAGE_BYTES: u64 = 2 << 20;
    const WORKER_DST_CAP: usize = 256;

    const PlannedRun = struct {
        pack: u32,
        off: u64,
        start: usize,
        end: usize,
        bytes: u64,
        multi_slice: bool,
    };

    /// Returns the 16 KiB-aligned staging buffer size for a multi-slice run of `bytes` (`0` below 64 KiB, capped at `MAX_STAGE_BYTES`).
    pub fn stageLenFor(bytes: u64) usize {
        if (bytes < STAGE_MIN_BYTES) return 0;
        const capped: usize = @intCast(@min(bytes +| (STAGE_ALIGN * 2), MAX_STAGE_BYTES));
        return std.mem.alignForward(usize, capped, STAGE_ALIGN);
    }

    /// Parses `SUSHI_RESTORE_WORKERS` into `[1, 32]` (default `8` when unset, empty, or invalid;
    /// `<= 1` and negative values/underflow clamp to `1`; positive overflow clamps to `32`).
    pub fn parseRestoreWorkers(raw: ?[]const u8) usize {
        const slice = raw orelse return MAX_PARALLEL_READERS;
        const s = std.mem.trim(u8, slice, " \t\r\n");
        if (s.len == 0) return MAX_PARALLEL_READERS;
        if (std.fmt.parseInt(i64, s, 10)) |v| {
            if (v <= 1) return 1;
            return @min(@as(usize, @intCast(v)), MAX_RESTORE_WORKERS_CAP);
        } else |err| switch (err) {
            error.Overflow => return if (s[0] == '-') 1 else MAX_RESTORE_WORKERS_CAP,
            error.InvalidCharacter => return MAX_PARALLEL_READERS,
        }
    }

    fn restoreWorkerCount() usize {
        const raw: ?[]const u8 = if (std.c.getenv("SUSHI_RESTORE_WORKERS")) |p| std.mem.sliceTo(p, 0) else null;
        return parseRestoreWorkers(raw);
    }

    fn executeRunRange(vfs: *Vfs, items: []const Item, run: PlannedRun, stage: []u8, bad_out: *usize) !void {
        var stack_dsts: [WORKER_DST_CAP][]u8 = undefined;
        var heap_dsts: ?[][]u8 = null;
        defer if (heap_dsts) |hd| std.heap.c_allocator.free(hd);

        var n_dsts: usize = 0;
        for (items[run.start..run.end]) |it| {
            n_dsts = std.math.add(usize, n_dsts, it.outer) catch {
                bad_out.* = run.start;
                return error.VfsCorrupt;
            };
        }
        const dsts: [][]u8 = if (n_dsts <= stack_dsts.len)
            stack_dsts[0..n_dsts]
        else blk: {
            heap_dsts = try std.heap.c_allocator.alloc([]u8, n_dsts);
            break :blk heap_dsts.?;
        };

        var di: usize = 0;
        for (items[run.start..run.end]) |it| {
            for (0..it.outer) |o| {
                dsts[di] = (it.base + o * it.stride)[0..it.run];
                di += 1;
            }
        }
        bad_out.* = run.start;
        if (stage.len > 0) {
            try vfs.readRunStaged(run.pack, run.off, dsts, stage);
        } else {
            try vfs.readRun(run.pack, run.off, dsts);
        }
        for (items[run.start..run.end], run.start..) |it, i| {
            const checked = it.checked orelse continue;
            var h: xxh3.Stream = .{};
            for (0..it.outer) |o| h.update((it.base + o * it.stride)[0..it.run]);
            if (h.final() != it.xxh) {
                bad_out.* = i;
                return error.VfsCorrupt;
            }
            checked.* = true;
        }
    }

    /// Reads the next blocks in pack order: one whatever its size, then those that fit in `max_bytes`. False once
    /// every queued block is read. A block that fails its hash raises `error.TensorError`.
    pub fn step(self: *Reader, max_bytes: u64) !bool {
        return self.stepOr(max_bytes) catch |e| loadError(self.failed orelse "a planned read", e);
    }

    /// Like `step`, with an explicit worker count (clamped to `1..32`) for deterministic testing without env mutation.
    pub fn stepWithWorkers(self: *Reader, max_bytes: u64, max_workers: usize) !bool {
        const clamped = @max(@as(usize, 1), @min(max_workers, MAX_RESTORE_WORKERS_CAP));
        return self.stepOrWithWorkers(max_bytes, clamped) catch |e| loadError(self.failed orelse "a planned read", e);
    }

    fn stepOr(self: *Reader, max_bytes: u64) !bool {
        return self.stepOrWithWorkers(max_bytes, restoreWorkerCount());
    }

    fn stepOrWithWorkers(self: *Reader, max_bytes: u64, max_workers: usize) !bool {
        const items = self.items.items;
        if (!self.sorted) {
            std.mem.sortUnstable(Item, items, {}, Item.before);
            self.sorted = true;
        }
        // When single-threaded or only a tiny slice remains, keep the zero-spawn sequential path.
        if (max_workers <= 1 or self.at + 1 >= items.len) {
            var budget = max_bytes;
            var took = false;
            while (self.at < items.len) {
                if (took and items[self.at].bytes() > budget) break;
                var bad: usize = self.at;
                const end = readRunOf(self.vfs, &self.dsts, items, self.at, budget, &bad) catch |e| {
                    self.failed = items[bad].src.path;
                    return e;
                };
                self.runs += 1;
                var read: u64 = 0;
                for (items[self.at..end]) |it| read += it.bytes();
                self.at = end;
                self.left -= read;
                budget -|= read;
                took = true;
            }
            return self.at < items.len;
        }

        // Plan contiguous pack runs inside `max_bytes`, capped at `MAX_PARALLEL_RUN_BYTES` and `WORKER_DST_CAP`
        // slices each so even a single giant contiguous restore fans out cleanly across NVMe queues.
        var runs: std.ArrayList(PlannedRun) = .empty;
        defer runs.deinit(self.vfs.allocator);
        var budget = max_bytes;
        var scan = self.at;
        var total_bytes: u64 = 0;
        var took = false;
        while (scan < items.len) {
            if (took and items[scan].bytes() > budget) break;
            const first = items[scan];
            var end_off = first.off;
            var run_bytes: u64 = 0;
            var run_dsts: usize = 0;
            var j = scan;
            while (j < items.len) : (j += 1) {
                const it = items[j];
                if (it.pack != first.pack or it.off != end_off) break;
                const ib = it.bytes();
                if (j > scan) {
                    if (ib > budget -| run_bytes) break;
                    if (ib > MAX_PARALLEL_RUN_BYTES -| run_bytes) break;
                    if (it.outer > WORKER_DST_CAP -| run_dsts) break;
                }
                end_off = std.math.add(u64, end_off, ib) catch {
                    self.failed = items[j].src.path;
                    return error.VfsCorrupt;
                };
                run_bytes += ib;
                run_dsts +|= it.outer;
            }
            try runs.append(self.vfs.allocator, .{
                .pack = first.pack,
                .off = first.off,
                .start = scan,
                .end = j,
                .bytes = run_bytes,
                .multi_slice = run_dsts > 1,
            });
            scan = j;
            total_bytes += run_bytes;
            budget -|= run_bytes;
            took = true;
        }

        if (runs.items.len <= 1) {
            if (runs.items.len == 1) {
                var bad: usize = runs.items[0].start;
                const stage_len = if (runs.items[0].multi_slice) stageLenFor(runs.items[0].bytes) else 0;
                const stage: []u8 = if (stage_len > 0) std.heap.page_allocator.alloc(u8, stage_len) catch &.{} else &.{};
                defer if (stage.len > 0) std.heap.page_allocator.free(stage);
                executeRunRange(self.vfs, items, runs.items[0], stage, &bad) catch |e| {
                    self.failed = items[bad].src.path;
                    return e;
                };
                self.runs += 1;
                self.at = scan;
                self.left -= total_bytes;
            }
            return self.at < items.len;
        }

        const n_workers = @min(runs.items.len, @min(max_workers, MAX_RESTORE_WORKERS_CAP));
        var max_run_bytes: u64 = 0;
        for (runs.items) |r| if (r.multi_slice) {
            max_run_bytes = @max(max_run_bytes, r.bytes);
        };
        const worker_stage_len: usize = stageLenFor(max_run_bytes);
        const Ctx = struct {
            vfs: *Vfs,
            items: []const Item,
            runs: []const PlannedRun,
            stage_len: usize,
            next: std.atomic.Value(usize) = .init(0),
            failed: std.atomic.Value(bool) = .init(false),
            err_mutex: std.atomic.Value(bool) = .init(false),
            first_err: ?anyerror = null,
            first_bad: usize = 0,

            fn recordError(c: *@This(), bad: usize, err: anyerror) void {
                c.failed.store(true, .release);
                while (c.err_mutex.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
                    std.atomic.spinLoopHint();
                }
                defer c.err_mutex.store(false, .release);
                if (c.first_err == null or bad < c.first_bad) {
                    c.first_err = err;
                    c.first_bad = bad;
                }
            }

            fn worker(c: *@This()) void {
                const stage: []u8 = if (c.stage_len > 0) std.heap.page_allocator.alloc(u8, c.stage_len) catch &.{} else &.{};
                defer if (stage.len > 0) std.heap.page_allocator.free(stage);
                while (!c.failed.load(.acquire)) {
                    const idx = c.next.fetchAdd(1, .monotonic);
                    if (idx >= c.runs.len) break;
                    var bad: usize = c.runs[idx].start;
                    executeRunRange(c.vfs, c.items, c.runs[idx], stage, &bad) catch |e| {
                        c.recordError(bad, e);
                        return;
                    };
                }
            }
        };

        var ctx: Ctx = .{ .vfs = self.vfs, .items = items, .runs = runs.items, .stage_len = worker_stage_len };
        var threads: [MAX_RESTORE_WORKERS_CAP - 1]std.Thread = undefined;
        var spawned: usize = 0;
        {
            defer for (threads[0..spawned]) |t| t.join();
            for (0..n_workers - 1) |_| {
                threads[spawned] = std.Thread.spawn(.{}, Ctx.worker, .{&ctx}) catch break;
                spawned += 1;
            }
            ctx.worker();
        }
        if (ctx.first_err) |e| {
            self.failed = items[ctx.first_bad].src.path;
            return e;
        }
        self.runs += runs.items.len;
        self.at = scan;
        self.left -= total_bytes;
        return self.at < items.len;
    }
};

/// `readInto` for a tensor file held in memory as its safetensors bytes.
pub fn readBytesInto(bytes: []const u8, aa: Allocator, sink: Sink) ![]const MetaPair {
    return st.readBytesInto(bytes, aa, sink) catch |e| switch (e) {
        error.OutOfMemory => e,
        else => error.TensorError,
    };
}

/// A pinned VFS file's parsed header and block list, held across reads with no layer lock held.
const Source = struct {
    vfs: *Vfs,
    arena: std.heap.ArenaAllocator,
    path: []const u8,
    pf: Vfs.PinnedFile,
    checked: []bool,
    head: []u8,
    entries: []Entry,
    meta: []MetaPair = &.{},

    fn open(vfs: *Vfs, path: []const u8) !*Source {
        const a = vfs.allocator;
        const pf = try vfs.pinFile(a, path);
        var pinned = true;
        errdefer if (pinned) vfs.unpinFile(a, pf, &.{});
        const self = try a.create(Source);
        errdefer a.destroy(self);
        self.* = .{ .vfs = vfs, .arena = .init(a), .path = &.{}, .pf = pf, .checked = &.{}, .head = &.{}, .entries = &.{} };
        errdefer self.arena.deinit();
        const aa = self.arena.allocator();
        self.path = try aa.dupe(u8, path);
        self.checked = try aa.alloc(bool, pf.placed.len);
        @memset(self.checked, false);
        const tags = try aa.alloc(u32, pf.placed.len);
        for (pf.placed, tags) |pl, *t| t.* = pl.tensor;
        const hi = try headIndex(tags);
        self.head = try aa.alloc(u8, pf.placed[hi].len);
        try readChecked(vfs, pf.placed[hi], self.head, &self.checked[hi]);
        const lay = try parseLayout(aa, self.head, tags, hi);
        self.entries = lay.entries;
        self.meta = lay.meta;
        pinned = false;
        return self;
    }

    fn close(self: *Source) void {
        const a = self.vfs.allocator;
        self.vfs.unpinFile(a, self.pf, self.checked);
        self.arena.deinit();
        a.destroy(self);
    }
};

/// Extent `pl` read whole into `dst`, checked against its hash unless this process already has.
fn readChecked(vfs: *Vfs, pl: Vfs.Placed, dst: []u8, checked: *bool) !void {
    if (dst.len != pl.len) return error.VfsCorrupt;
    try vfs.readPlaced(pl, 0, dst);
    if (pl.verified) return;
    if (xxh3.hash(dst) != pl.xxh) return error.VfsCorrupt;
    checked.* = true;
}

fn loadError(path: []const u8, err: anyerror) anyerror {
    return switch (err) {
        error.VfsCorrupt, error.SafetensorsCorrupt => blk: {
            log.warn("  [prefix-vfs] {s}: {s}\n", .{ path, @errorName(err) });
            break :blk error.TensorError;
        },
        else => err,
    };
}

/// The safetensors file's exact bytes, rebuilt from the blocks.
pub fn regenerate(vfs: *Vfs, allocator: Allocator, path: []const u8) ![]u8 {
    var dec = try decode(vfs, allocator, path);
    defer dec.deinit();
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, dec.header());
    for (dec.entries) |*e| {
        const bytes = try dec.tensorBytes(e);
        defer allocator.free(bytes);
        try out.appendSlice(allocator, bytes);
    }
    return out.toOwnedSlice(allocator);
}
