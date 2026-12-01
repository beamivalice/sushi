//! Hy4-Flash KV/latent row-store and sliding-ring storage, restore points, verify marks, rollback, and reservation.
//!
//! Tier-1 leaf of the `src/hy4flash/` model split: imports only Tier-0 `hy4_weights.zig` plus existing lower leaves;
//! disjoint from `hy4_moe.zig` and never imports `hy4_model`, `hy4_joined`, `hy4_warm`, `hy4_plan`, `hy4_prefix`,
//! `hy4_dfly`, `hy4_sched`, or other architecture folders.
const std = @import("std");
const plan = @import("../tensor/plan/plan_api.zig");
const fixed_ring = plan.fixed_ring;
const mlx = @import("../mlx.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const mlx_pages = @import("../mlx_pages.zig");
const kv_quant = @import("../kv_quant.zig");
const row_store = @import("../row_store.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const fwd = @import("hy4_forward.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_latent = @import("hy4_latent.zig");
const hy4_attn = @import("hy4_attn.zig");
const hy4_weights = @import("hy4_weights.zig");

const Arr = mlx.mlx_array;
const max_layers = hy4_config.max_layers;
const Layer = hy4_weights.Layer;

/// A sparse layer's store grows by this fraction of its rows (`row_store`): the slack the state bill counts.
pub const rows_grow_div: usize = 16;

/// The most arrays a layer's state holds (`stateArrays`).
pub const max_state_arrays = 4 + 2 * row_store.max_parts + 1;

/// The arrays a restore point keeps of each layer, in this order; an absent one is null.
pub const point_fields = .{ "c", "k_pe", "c_scales", "c_biases", "pooled", "open" };
pub const point_arrays = 6;

/// Points a running request keeps for the live record (`hy4_prefix.Live`): its newest, each a ring set and open
/// groups (`hy4_ledger.pointBytes`).
pub const live_point_cap = 4;

/// The `Points` slots: the running request's points and the live record's (`prefix_controller.default_live_point_cap`).
pub const point_slots = live_point_cap + prefix_controller.default_live_point_cap;

/// The state blocks a mark copies, and their places in `point_fields`.
const mark_fields = .{ "c", "k_pe", "c_scales", "c_biases", "open_buf" };
const mark_slots = .{ 0, 1, 2, 3, 5 };

/// One layer's request state. A sliding layer's ring holds its latent rows (BF16, or affine-quantized codes, scales and
/// biases at the 8-bit width) and rotated rope rows (BF16) from position `base` on, the last `window - 1`, which no later
/// row reads past. A sparse layer keeps every row in `rows`, grown in place (`row_store`), the pooled key of each closed
/// group in `pooled`, and the token keys of its open group (fewer than `ratio`) in `open`.
pub const LayerState = struct {
    c: ?Arr = null,
    c_scales: ?Arr = null,
    c_biases: ?Arr = null,
    k_pe: ?Arr = null,
    base: c_int = 0,
    /// A sparse layer's rows as one store's parts: the latent's codes, scales and biases then the rope rows at the
    /// 8-bit width; the latent then the rope rows at BF16 (`sparseKeys`).
    rows: ?row_store.Store = null,
    pooled: ?row_store.Store = null,
    /// The open group: a view of its first rows in `open_buf`, the layer's fixed block of `ratio - 1` token keys, written
    /// in place each forward (docs/bill_redesign.md part 8).
    open: ?Arr = null,
    open_buf: ?Arr = null,
    /// A sliding layer's rows are a ring of `window` rows, position `pos` at row `pos % window`; `ring` counts the
    /// positions written. A window handed to the spans in ring order (a decode row, which reads every row) is
    /// `unordered`.
    ring: c_int = 0,
    unordered: bool = false,
};

pub const Picks = struct { rows: Arr, keep: Arr };

/// A point within the running state (`point`): its position and the `Points` slot that holds its small state, in
/// `mark`'s form (`held`, `open`, `hidden`). The rows below `pos` are the stores' own, which only grow past it until
/// a rollback below it or a reset. `take` is the slot's take when the point was made: a point whose slot went to a
/// later take (a reset, a release) stands no more.
/// `disk_id`: the SSD tier entry the point was written to (`hy4_prefix`); whether the tier still holds it there is
/// the tier's to say (`DiskTier.holdsPoint`).
pub const Point = struct {
    pos: usize,
    slot: u8,
    take: u32,
    hidden: bool = false,
    held: [max_layers]u8 = @splat(0),
    open: [max_layers]u8 = @splat(0),
    disk_id: ?u64 = null,
};

/// A verify block's mark: the state before the block, its small state copied into the model's mark blocks
/// (`mark_fixed`), whole, so a mark asks for nothing and its bytes do not follow the position. `rollbackTo` returns
/// to it; `dropMark` lets it go. `held`: which of a layer's blocks it copied (bit `i` for `point_fields[i]`);
/// `open`: each sparse layer's open rows.
pub const Mark = struct {
    pos: usize,
    epoch: u64,
    hidden: bool,
    span: usize = 0,
    held: [max_layers]u8 = @splat(0),
    open: [max_layers]u8 = @splat(0),
};

/// What a rollback writes back: a point's copies, or a mark's blocks with each open group's rows (`open_rows`), whose
/// whole block goes back. With `ring_span`, only the ring slots overwritten since `pos` are written back.
pub const Back = struct {
    pos: usize,
    arrays: []const [point_arrays]?Arr,
    hidden: ?Arr,
    open_rows: ?[]const u8 = null,
    ring_span: bool = false,
};

/// Immutable model configuration and weights view needed by KV/point/restore operations.
pub const KvEnv = struct {
    gpa: std.mem.Allocator,
    config: hy4_config.Config,
    s: mlx.mlx_stream,
    layers: *const [max_layers]Layer,
    head_mix: fwd.Mix,
    keep_hidden: bool,
    token_map: []const u32,

    pub fn engramId(self: KvEnv, id: u32) u32 {
        const image = self.config.image_id;
        return if (image != 0 and id == image) self.config.engram.pad_id else id;
    }

    pub fn compressed(self: KvEnv, id: u32) u32 {
        return if (id < self.token_map.len) self.token_map[id] else id;
    }

    pub fn historyId(self: KvEnv, id: u32) u32 {
        return self.compressed(self.engramId(id));
    }

    pub fn journals(self: KvEnv, t: c_int) bool {
        return self.keep_hidden and t >= 2 and t <= fwd.verify_rows_max;
    }
};

/// Mutable pointer view of a `Request`'s KV/point/mark/handover fields.
pub const ReqMut = struct {
    gpa: ?std.mem.Allocator,
    state: *[max_layers]LayerState,
    history: *std.ArrayList(u32),
    pos: *usize,
    kv: *kv_quant.KVQuantConfig,
    last_hidden: *?Arr,
    hidden_fixed: *?Arr,
    last_picks: *[max_layers]?Picks,
    picks_fixed: *[max_layers][2]?Arr,
    rows_streams: *?Arr,
    key_journal: *[max_layers]?Arr,
    picks_rows: *[max_layers][2]?Arr,
    picks_cut: *[max_layers]u8,
    picks_held: *[max_layers]u8,
    journal_pos: *usize,
    journal_rows: *usize,
    live_points: *std.ArrayList(Point),
    reach: *usize,
    version: *u64,
    epoch: *u64,
    mark_fixed: *[max_layers][point_arrays]?Arr,
    mark_hidden: *?Arr,
    marked: *bool,
    point_fixed: *[point_slots][max_layers][point_arrays]?Arr,
    point_hidden: *[point_slots]?Arr,
    point_take: *[point_slots]u32,
    point_takes: *u32,

    pub fn dropHidden(self: ReqMut) void {
        if (self.last_hidden.*) |h| _ = mlx.mlx_array_free(h);
        self.last_hidden.* = null;
    }

    pub fn dropPicks(self: ReqMut) void {
        self.picks_held.* = @splat(0);
        self.journal_rows.* = 0;
        for (self.last_picks) |*pk| if (pk.*) |p| {
            _ = mlx.mlx_array_free(p.rows);
            _ = mlx.mlx_array_free(p.keep);
            pk.* = null;
        };
    }

    pub fn releasePoint(self: ReqMut, p: *const Point) void {
        if (self.point_take[p.slot] == p.take) self.point_take[p.slot] = 0;
    }

    pub fn holdsPoint(self: ReqMut, p: *const Point) bool {
        return self.point_take[p.slot] == p.take;
    }

    pub fn dropLive(self: ReqMut) void {
        for (self.live_points.items) |*p| self.releasePoint(p);
        self.live_points.clearRetainingCapacity();
    }

    pub fn asConst(self: ReqMut) ReqConst {
        return .{
            .state = self.state,
            .history = self.history.items,
            .pos = self.pos.*,
            .kv = self.kv.*,
            .rows_streams = self.rows_streams.*,
            .key_journal = self.key_journal,
            .picks_rows = self.picks_rows,
            .picks_held = self.picks_held,
            .journal_pos = self.journal_pos.*,
            .journal_rows = self.journal_rows.*,
            .marked = self.marked.*,
            .epoch = self.epoch.*,
            .point_fixed = self.point_fixed,
            .point_hidden = self.point_hidden,
            .point_take = self.point_take,
        };
    }
};

/// Read-only view of a `Request`'s KV/point/mark fields.
pub const ReqConst = struct {
    state: *const [max_layers]LayerState,
    history: []const u32,
    pos: usize,
    kv: kv_quant.KVQuantConfig,
    rows_streams: ?Arr,
    key_journal: *const [max_layers]?Arr,
    picks_rows: *const [max_layers][2]?Arr,
    picks_held: *const [max_layers]u8,
    journal_pos: usize,
    journal_rows: usize,
    marked: bool,
    epoch: u64,
    point_fixed: *const [point_slots][max_layers][point_arrays]?Arr,
    point_hidden: *const [point_slots]?Arr,
    point_take: *const [point_slots]u32,

    pub fn holdsPoint(self: ReqConst, p: *const Point) bool {
        return self.point_take[p.slot] == p.take;
    }
};

/// Picks a sole slot from a 2-slot logits ring (`blocks`), preferring `turn_ptr.*` and falling back to `turn_ptr.* ^ 1`
/// when `turn_ptr.*` is still referenced by a caller view. Advances `turn_ptr.*` past the chosen slot.
pub fn pickSolePair(blocks: *[2]?Arr, turn_ptr: *u1, s: mlx.mlx_stream) !u1 {
    return fixed_ring.pickSolePair(blocks, turn_ptr, s, plan.planned()) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Hy4LogitsBlocksHeld,
        else => e,
    };
}

/// A copy of `src` in a buffer of its own, or null: what a point keeps, so the state it was taken from is still the
/// sole holder of its blocks and writes them in place.
pub fn copyOf(src: ?Arr, s: mlx.mlx_stream) !?Arr {
    const a = src orelse return null;
    var c = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(c);
    // The engine's `mlx_copy` is a share of the buffer; its own copy is `copyOwned`.
    try mlx.check(if (mlx.engine.isOurs(a)) mlx.engine.copyOwned(&c, a) else mlx.mlx_copy(&c, a, s));
    return c;
}

/// An empty store whose parts are `rows`' columns and dtypes.
fn storeOf(rows: []const Arr) row_store.Store {
    var parts: [row_store.max_parts]row_store.Part = undefined;
    for (rows, parts[0..rows.len]) |x, *pt| pt.* = .{ .cols = @intCast(mlx.getShape(x)[1]), .dtype = mlx.mlx_array_dtype(x) };
    return row_store.Store.init(parts[0..rows.len], rows_grow_div);
}

/// `dst` made a new handle on `src`, or null; the old one freed.
pub fn shareInto(dst: *?Arr, src: ?Arr) !void {
    if (dst.*) |old| _ = mlx.mlx_array_free(old);
    dst.* = null;
    const a = src orelse return;
    var h = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_array_set(&h, a));
    dst.* = h;
}

/// The first `n` rows of `buf`, a view.
pub fn headRows(buf: Arr, n: usize, s: mlx.mlx_stream) !Arr {
    const cols = mlx.getShape(buf)[1];
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, buf, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(n), cols }, 2, &[_]c_int{ 1, 1 }, 2, s));
    return out;
}

/// `rows` (one array a part) appended to `store`, made on the first append with the parts' columns and dtypes.
pub fn appendRows(store: *?row_store.Store, rows: []const Arr, s: mlx.mlx_stream) !void {
    if (store.* == null) store.* = storeOf(rows);
    try store.*.?.append(rows, s);
}

/// Pools the groups the new token keys `keys` [T, d] close, after the open group's: their pooled keys join
/// `st.pooled`, and the rows of the group still open stay in `st.open`. Pooling is per group, so this equals pooling
/// every token key so far.
pub fn poolClosed(o: *Ops, st: *LayerState, keys: Arr, w: fwd.Indexer, g: fwd.IndexerGeometry) !void {
    const all = if (st.open) |open| try o.concat(&.{ open, keys }, 0) else keys;
    const n = mlx.getShape(all)[0];
    const closed = @divTrunc(n, g.ratio) * g.ratio;
    if (closed > 0) try appendRows(&st.pooled, &.{try fwd.pool(o, try o.slice(all, 0, 0, closed), w, g)}, o.s);
    // The rows of the group still open go into the layer's open block, in place: the forward keeps nothing of its own.
    if (st.open) |open| _ = mlx.mlx_array_free(open);
    st.open = null;
    if (closed == n) return;
    const cols = mlx.getShape(all)[1];
    try fixed_ring.writeFixed(&st.open_buf, try o.slice(all, 0, closed, n), &.{ g.ratio - 1, cols }, o.s);
    st.open = try headRows(st.open_buf.?, @intCast(n - closed), o.s);
}

/// Every array layer state `st` holds, in `out`: its ring, its stores' buffers and its open group.
pub fn stateArrays(st: *const LayerState, out: *[max_state_arrays]Arr) []const Arr {
    var n: usize = 0;
    // The open group's block, not its view: the block is what the layer holds.
    inline for (.{ "c", "c_scales", "c_biases", "k_pe", "open_buf" }) |f| if (@field(st, f)) |a| {
        out[n] = a;
        n += 1;
    };
    for ([_]?row_store.Store{ st.rows, st.pooled }) |maybe| if (maybe) |r| for (r.bufs[0..r.n]) |b| if (b.array.ctx != null) {
        out[n] = b.array;
        n += 1;
    };
    return out[0..n];
}

/// Frees layer state `st`: its ring, its stores and its open group.
pub fn freeLayer(st: *LayerState) void {
    inline for (.{ "c", "c_scales", "c_biases", "k_pe", "open", "open_buf" }) |f| if (@field(st, f)) |a| {
        _ = mlx.mlx_array_free(a);
    };
    if (st.rows) |*r| r.deinit();
    if (st.pooled) |*r| r.deinit();
    st.* = .{};
}

pub fn freeMixed(m: ?fwd.Mixed) void {
    if (m) |v| inline for (.{ v.post, v.x }) |a| {
        _ = mlx.mlx_array_free(a);
    };
}

pub fn freeArrays(arrays: [][point_arrays]?Arr) void {
    for (arrays) |*row| for (row) |*a| if (a.*) |x| {
        _ = mlx.mlx_array_free(x);
        a.* = null;
    };
}

/// Rows `start..end` of `ck`.
pub fn keysTo(o: *Ops, ck: hy4_attn.Keys, start: c_int, end: c_int) !hy4_attn.Keys {
    return .{ .c = try o.slice(ck.c, 0, start, end), .k_pe = try o.slice(ck.k_pe, 0, start, end) };
}

/// The keys a chunk's wide spans read in the matrix-unit core, held by `keep`: a sliding layer's window rows (`win`,
/// the ring's rows then the chunk's own) or a sparse layer's rows to the chunk's end, the latent at the dequantize's
/// width (BF16 as stored, or kv8 read to BF16 once for every span).
pub fn coreKeys(s: mlx.mlx_stream, kv: kv_quant.KVQuantConfig, keep: *Ops, L: *const Layer, st: *const LayerState, win: *const LayerState) !hy4_attn.Keys {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const keys: LayerState = if (L.indexer == null) win.* else sparseKeys(kv, st);
    const rows: c_int = if (L.indexer == null) mlx.getShape(win.k_pe.?)[0] else @intCast(st.rows.?.used);
    const c = try o.slice(keys.c.?, 0, 0, rows);
    const pe = try o.slice(keys.k_pe.?, 0, 0, rows);
    if (kv.scheme == .off) return .{ .c = try keep.own(try o.result(c)), .k_pe = try keep.own(try o.result(pe)) };
    const sc = try o.slice(keys.c_scales.?, 0, 0, rows);
    const bi = try o.slice(keys.c_biases.?, 0, 0, rows);
    const wide = if (hy4_latent.rangeApplies(o.s, c, sc, bi, kv.group_size, kv.bits))
        try o.own(try hy4_latent.rangeBf16(o.s, c, sc, bi, kv.group_size))
    else
        try o.own(try kv_quant.dequantizeAffine(o.s, c, sc, bi, kv.group_size, kv.bits));
    return .{ .c = try keep.own(try o.result(wide)), .k_pe = try keep.own(try o.result(pe)) };
}

/// Appends the new rows' latent `c` [T, latent] at the request's width (BF16, or affine-quantized in groups along the
/// row: each row's codes, scales and biases its own, so rows append independently) and rope rows `k_pe` [T, rope]
/// (BF16) to a sparse layer's store: only the new rows are written.
pub fn appendLatent(kv: kv_quant.KVQuantConfig, o: *Ops, st: *LayerState, c: Arr, k_pe: Arr) !void {
    const rows = try o.cast(c, .bfloat16);
    const pe = try o.cast(k_pe, .bfloat16);
    if (kv.scheme == .off) return appendRows(&st.rows, &.{ rows, pe }, o.s);
    if (hy4_latent.appendApplies(o.s, rows, pe, kv.group_size, kv.bits, 0)) {
        const n: usize = @intCast(mlx.getShape(rows)[0]);
        const width = mlx.getShape(rows)[1];
        const rope = mlx.getShape(pe)[1];
        if (st.rows == null) st.rows = row_store.Store.init(&.{
            .{ .cols = @intCast(kv_quant.packedWords(width, kv.bits)), .dtype = .uint32 },
            .{ .cols = @intCast(@divExact(width, @as(c_int, @intCast(kv.group_size)))), .dtype = .bfloat16 },
            .{ .cols = @intCast(@divExact(width, @as(c_int, @intCast(kv.group_size)))), .dtype = .bfloat16 },
            .{ .cols = @intCast(rope), .dtype = .bfloat16 },
        }, rows_grow_div);
        const r = &st.rows.?;
        try r.reserveAppend(n, o.s);
        try hy4_latent.append(o.s, rows, pe, &.{ r.buf(0), r.buf(1), r.buf(2), r.buf(3) }, @intCast(r.used), 0);
        r.used += n;
        return;
    }
    var q = try kv_quant.quantizeAffine(o.s, rows, kv.group_size, kv.bits);
    defer q.deinit();
    try appendRows(&st.rows, &.{ q.q, q.scales, q.biases, pe }, o.s);
}

/// A sparse layer's store as the arrays the spans read (`latentRange`, `latentAt`, the rope rows), its buffers
/// borrowed: the first `rows.used` rows of each are the layer's.
pub fn sparseKeys(kv: kv_quant.KVQuantConfig, st: *const LayerState) LayerState {
    const r = &st.rows.?;
    if (kv.scheme == .off) return .{ .c = r.buf(0), .k_pe = r.buf(1) };
    return .{ .c = r.buf(0), .c_scales = r.buf(1), .c_biases = r.buf(2), .k_pe = r.buf(3) };
}

/// The new rows `c` and `k_pe` at the stored width (as `appendLatent` stores them), owned by `keep`.
pub fn freshRows(kv: kv_quant.KVQuantConfig, o: *Ops, keep: *Ops, c: Arr, k_pe: Arr) !LayerState {
    var out: LayerState = .{};
    const rows = try o.cast(c, .bfloat16);
    out.k_pe = try keep.own(try o.result(try o.cast(k_pe, .bfloat16)));
    if (kv.scheme == .off) {
        out.c = try keep.own(try o.result(rows));
        return out;
    }
    var q = try kv_quant.quantizeAffine(o.s, rows, kv.group_size, kv.bits);
    defer q.deinit();
    out.c = try keep.own(try o.result(q.q));
    out.c_scales = try keep.own(try o.result(q.scales));
    out.c_biases = try keep.own(try o.result(q.biases));
    return out;
}

/// The keys a chunk at `p0` reads: the ring's rows for positions `max(0, p0 - window + 1)..p0` in position order,
/// then the chunk's own `fresh` rows; `base` is the first one's position. Owned by `keep`.
pub fn windowKeys(s: mlx.mlx_stream, window: usize, keep: *Ops, st: *const LayerState, fresh: *const LayerState, p0: c_int) !LayerState {
    const w: c_int = @intCast(window);
    const held = @min(p0, w - 1);
    var out: LayerState = .{ .base = p0 - held };
    inline for (.{ "c", "c_scales", "c_biases", "k_pe" }) |f| if (@field(fresh, f)) |new| {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        var parts: [3]Arr = undefined;
        var np: usize = 0;
        var pos = p0 - held;
        while (pos < p0) {
            const slot = @mod(pos, w);
            const run = @min(p0 - pos, w - slot);
            parts[np] = try o.slice(@field(st, f).?, 0, slot, slot + run);
            np += 1;
            pos += run;
        }
        parts[np] = new;
        np += 1;
        @field(out, f) = try keep.own(try o.result(if (np == 1) new else try o.concat(parts[0..np], 0)));
    };
    return out;
}

/// Writes the last `window` of a forward's `t` new rows at `p0` into the ring, each at its position's row, in
/// place (the ring's handle is its only reference here).
pub fn writeRing(s: mlx.mlx_stream, window: usize, st: *LayerState, fresh: *const LayerState, p0: c_int, t: c_int) !void {
    const w: c_int = @intCast(window);
    const k = @min(t, w);
    inline for (.{ "c", "c_scales", "c_biases", "k_pe" }) |f| if (@field(fresh, f)) |new| {
        const cols = mlx.getShape(new)[1];
        if (@field(st, f) == null) @field(st, f) = (try mlx_pages.ringBuffer(&.{ w, cols }, mlx.mlx_array_dtype(new), s)).array;
        var i = t - k;
        while (i < t) {
            const slot = @mod(p0 + i, w);
            const run = @min(t - i, w - slot);
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const rows = try o.slice(new, 0, i, i + run);
            const next = blk: {
                var up = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(up);
                break :blk try mlx_pages.InPlace.adopt(@field(st, f).?, .ring).write(&up, rows, &.{ slot, 0 }, &.{ slot + run, cols }, s);
            };
            _ = mlx.mlx_array_free(@field(st, f).?);
            @field(st, f) = next.array;
            // The ring holds the write from here: one that fails to land is still the ring's to release.
            try next.landed(s);
            i += run;
        }
    };
    st.ring = p0 + t;
}

pub fn writeRingLatent(s: mlx.mlx_stream, window: usize, kv: kv_quant.KVQuantConfig, st: *LayerState, c: Arr, k_pe: Arr, p0: c_int, t: c_int) !void {
    const w: c_int = @intCast(window);
    const width = mlx.getShape(c)[1];
    const rope = mlx.getShape(k_pe)[1];
    const words = kv_quant.packedWords(width, kv.bits);
    const groups = @divExact(width, @as(c_int, @intCast(kv.group_size)));
    if (st.c == null) st.c = (try mlx_pages.ringBuffer(&.{ w, words }, .uint32, s)).array;
    if (st.c_scales == null) st.c_scales = (try mlx_pages.ringBuffer(&.{ w, groups }, .bfloat16, s)).array;
    if (st.c_biases == null) st.c_biases = (try mlx_pages.ringBuffer(&.{ w, groups }, .bfloat16, s)).array;
    if (st.k_pe == null) st.k_pe = (try mlx_pages.ringBuffer(&.{ w, rope }, .bfloat16, s)).array;
    try hy4_latent.append(s, c, k_pe, &.{ st.c.?, st.c_scales.?, st.c_biases.?, st.k_pe.? }, p0, w);
    st.ring = p0 + t;
}

/// The latent rows `start..end` in f32.
pub fn latentRange(kv: kv_quant.KVQuantConfig, o: *Ops, st: *LayerState, start: c_int, end: c_int) !Arr {
    const c = try o.slice(st.c.?, 0, start, end);
    if (kv.scheme == .off) return o.cast(c, .float32);
    const sc = try o.slice(st.c_scales.?, 0, start, end);
    const bi = try o.slice(st.c_biases.?, 0, start, end);
    if (hy4_latent.rangeApplies(o.s, c, sc, bi, kv.group_size, kv.bits))
        return o.own(try hy4_latent.range(o.s, c, sc, bi, kv.group_size));
    return o.cast(try o.own(try kv_quant.dequantizeAffine(o.s, c, sc, bi, kv.group_size, kv.bits)), .float32);
}

/// The latent rows at `idx` (flat) in f32: gathered at the stored width, then widened.
pub fn latentAt(kv: kv_quant.KVQuantConfig, o: *Ops, st: *LayerState, idx: Arr) !Arr {
    if (kv.scheme != .off and hy4_latent.gatherApplies(o.s, st.c.?, st.c_scales.?, st.c_biases.?, idx, kv.group_size, kv.bits))
        return o.own(try hy4_latent.gather(o.s, st.c.?, st.c_scales.?, st.c_biases.?, idx, kv.group_size));
    const c = try o.take(st.c.?, idx, 0);
    if (kv.scheme == .off) return o.cast(c, .float32);
    return o.cast(try o.own(try kv_quant.dequantizeAffine(o.s, c, try o.take(st.c_scales.?, idx, 0), try o.take(st.c_biases.?, idx, 0), kv.group_size, kv.bits)), .float32);
}

/// Keeps the last of `rows` [T, width] and `keep` [T, width] as layer `l`'s `last_picks`.
pub fn keepPicks(s: mlx.mlx_stream, req_: ReqMut, o: *Ops, l: usize, rows: Arr, keep: Arr, cut: c_int, journal: bool) !void {
    const t = mlx.getShape(rows)[0];
    const width = mlx.getShape(rows)[1];
    if (journal) {
        try fixed_ring.writeFixed(&req_.picks_rows[l][0], rows, &.{ fwd.verify_rows_max, width }, s);
        try fixed_ring.writeFixed(&req_.picks_rows[l][1], keep, &.{ fwd.verify_rows_max, width }, s);
        req_.picks_cut[l] = @intCast(cut);
        req_.picks_held[l] = @intCast(t);
    }
    const r = try o.contiguous(try o.reshape(try o.slice(rows, 0, t - 1, t), &.{width}));
    const k = try o.contiguous(try o.slice(keep, 0, t - 1, t));
    try setPicks(s, req_, l, r, k);
}

/// Layer `l`'s `last_picks` replaced by `r` and `k`.
pub fn setPicks(s: mlx.mlx_stream, req_: ReqMut, l: usize, r: Arr, k: Arr) !void {
    if (req_.last_picks[l]) |old| {
        _ = mlx.mlx_array_free(old.rows);
        _ = mlx.mlx_array_free(old.keep);
    }
    req_.last_picks[l] = null;
    const pf = &req_.picks_fixed[l];
    try fixed_ring.writeFixed(&pf[0], r, mlx.getShape(r), s);
    try fixed_ring.writeFixed(&pf[1], k, mlx.getShape(k), s);
    var kept: [2]?Arr = .{ null, null };
    errdefer for (kept) |h| if (h) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (&kept, pf) |*h, b| try shareInto(h, b);
    req_.last_picks[l] = .{ .rows = kept[0].?, .keep = kept[1].? };
}

/// The last row of the streams `hs` [T, hc, D] collapsed by the head's mix (`fwd.head`), as `last_hidden`.
pub fn keepHidden(env: KvEnv, req_: ReqMut, hs: Arr) !void {
    const c = env.config;
    var o: Ops = .{ .s = env.s };
    defer o.deinit();
    const t = mlx.getShape(hs)[0];
    if (env.journals(t)) {
        try fixed_ring.writeFixed(req_.rows_streams, hs, &.{ fwd.verify_rows_max, @intCast(c.hc_mult), @intCast(c.dim) }, env.s);
        req_.journal_pos.* = req_.pos.*;
        req_.journal_rows.* = @intCast(t);
    }
    try keepHiddenRow(env, req_, &o, try o.slice(hs, 0, t - 1, t));
}

pub fn keepHiddenRow(env: KvEnv, req_: ReqMut, o: *Ops, row: Arr) !void {
    const c = env.config;
    const h = try o.contiguous(try fwd.head(o, row, env.head_mix, @intCast(c.hc_mult), c.hc_eps, c.eps));
    if (req_.last_hidden.*) |old| _ = mlx.mlx_array_free(old);
    req_.last_hidden.* = null;
    try fixed_ring.writeFixed(req_.hidden_fixed, h, mlx.getShape(h), env.s);
    try shareInto(req_.last_hidden, req_.hidden_fixed.*);
}

pub fn appendHistory(env: KvEnv, req_: ReqMut, ids: []const u32) !void {
    const gpa = req_.gpa orelse env.gpa;
    try req_.history.ensureUnusedCapacity(gpa, ids.len);
    for (ids) |id| req_.history.appendAssumeCapacity(env.historyId(id));
}

/// Populates `last_hidden` and (past the indexer threshold) `last_picks` directly from the dry state's reserved
/// handover blocks without running a 42-layer forward. Only inside a dry recording.
pub fn dryHandover(env: KvEnv, req_: ReqMut) !void {
    if (!mlx.engine.dryOn()) return error.Hy4DryStateNotDry;
    try shareInto(req_.last_hidden, req_.hidden_fixed.*);
    const thr: usize = @as(usize, env.config.indexer.group_topk) * env.config.indexer.group;
    if (req_.pos.* > thr) {
        for (0..env.config.layers) |l| if (env.layers[l].indexer != null) {
            var kept: [2]?Arr = .{ null, null };
            errdefer for (kept) |h| if (h) |a| {
                _ = mlx.mlx_array_free(a);
            };
            for (&kept, req_.picks_fixed[l]) |*h, b| try shareInto(h, b);
            req_.last_picks[l] = .{ .rows = kept[0].?, .keep = kept[1].? };
        };
    }
}

/// Whether any sparse layer's row/pooled store holds more capacity than a request of `reach` tokens bills.
pub fn storesExceed(env: KvEnv, req_: ReqConst, reach: usize) bool {
    const g: usize = env.config.indexer.group;
    for (req_.state[0..env.config.layers], 0..) |*st, l| {
        if (env.layers[l].indexer == null) continue;
        if (st.rows) |r| {
            if (!r.fitsBill(row_store.capBound(reach, rows_grow_div), env.s)) return true;
        }
        if (st.pooled) |p| {
            if (p.cap > 0 and (reach / g == 0 or !p.fitsBill(row_store.capBound(reach / g, rows_grow_div), env.s))) return true;
        }
    }
    return false;
}

/// Blocks for a copy of the small state (`mark_fields`), each its state block's shape, where `blocks` lacks one.
pub fn smallBlocks(env: KvEnv, req_: ReqMut, blocks: *[max_layers][point_arrays]?Arr) !void {
    for (req_.state[0..env.config.layers], blocks[0..env.config.layers]) |*st, *slots| inline for (mark_fields, mark_slots) |f, i| {
        if (@field(st, f)) |b| if (slots[i] == null) {
            slots[i] = (try mlx_pages.ringBuffer(mlx.getShape(b), mlx.mlx_array_dtype(b), env.s)).array;
        };
    };
}

/// Reserves all layer stores, rings, point blocks, handover blocks, and mark blocks for `reach` rows.
/// Caller handles per-request logits blocks when bound and not parked.
pub fn reserveStoresAndBlocks(env: KvEnv, req_: ReqMut, reach: usize) !void {
    if (reach < req_.pos.*) return error.Hy4ReachBelowState;
    req_.reach.* = reach;
    // The state is its owner's, billed with the request, never the plan's: it passes a closed pool.
    const owned = mlx.engine.widePhase();
    defer owned.end();
    const c = env.config;
    const g: usize = c.indexer.group;
    const w: c_int = @intCast(c.window);
    const latent: c_int = @intCast(c.kv_lora);
    const rope: c_int = @intCast(c.rope_dim);
    const dense = req_.kv.*.scheme == .off;
    const words: c_int = @intCast(kv_quant.packedWords(latent, req_.kv.*.bits));
    // A BF16 store has no groups: its width names none.
    const groups: c_int = if (dense) 0 else @divExact(latent, @as(c_int, @intCast(req_.kv.*.group_size)));
    for (req_.state[0..c.layers], 0..) |*st, l| {
        if (env.layers[l].indexer != null) {
            if (st.rows == null) st.rows = row_store.Store.init(if (dense) &.{ .{ .cols = @intCast(latent), .dtype = .bfloat16 }, .{ .cols = @intCast(rope), .dtype = .bfloat16 } } else &.{
                .{ .cols = @intCast(words), .dtype = .uint32 },
                .{ .cols = @intCast(groups), .dtype = .bfloat16 },
                .{ .cols = @intCast(groups), .dtype = .bfloat16 },
                .{ .cols = @intCast(rope), .dtype = .bfloat16 },
            }, rows_grow_div);
            const r_rows = &st.rows.?;
            if (r_rows.cap == 0 or r_rows.cap < reach or !r_rows.fitsBill(row_store.capBound(reach, rows_grow_div), env.s))
                try r_rows.reserveRows(reach, env.s);
            if (reach / g > 0) {
                if (st.pooled == null) st.pooled = row_store.Store.init(&.{.{ .cols = c.indexer.head_dim, .dtype = .float32 }}, rows_grow_div);
                const p_rows = &st.pooled.?;
                const p_need = reach / g;
                if (p_rows.cap < p_need or !p_rows.fitsBill(row_store.capBound(p_need, rows_grow_div), env.s))
                    try p_rows.reserveRows(p_need, env.s);
            } else if (st.pooled) |*p| {
                // A reach that closes no group holds no pooled keys, as its bill does.
                p.deinit();
                st.pooled = null;
            }
            if (g > 1 and st.open_buf == null) st.open_buf = (try mlx_pages.ringBuffer(&.{ @intCast(g - 1), @intCast(c.indexer.head_dim) }, .float32, env.s)).array;
            continue;
        }
        const ring = [_]struct { []const u8, c_int, mlx.mlx_dtype }{
            .{ "c", if (dense) latent else words, if (dense) .bfloat16 else .uint32 },
            .{ "c_scales", groups, .bfloat16 },
            .{ "c_biases", groups, .bfloat16 },
            .{ "k_pe", rope, .bfloat16 },
        };
        inline for (.{ "c", "c_scales", "c_biases", "k_pe" }, 0..) |f, i| {
            if (@field(st, f) == null and !(dense and (i == 1 or i == 2))) @field(st, f) = (try mlx_pages.ringBuffer(&.{ w, ring[i][1] }, ring[i][2], env.s)).array;
        }
    }
    for (req_.point_fixed) |*slot| try smallBlocks(env, req_, slot);
    if (!env.keep_hidden) return;
    if (req_.hidden_fixed.* == null) req_.hidden_fixed.* = (try mlx_pages.ringBuffer(&.{ 1, @intCast(c.dim) }, .float32, env.s)).array;
    for (req_.point_hidden) |*h| if (h.* == null) {
        h.* = (try mlx_pages.ringBuffer(&.{ 1, @intCast(c.dim) }, .float32, env.s)).array;
    };
    // A selection past the threshold reads `group_topk` groups of `ratio` rows (`hy4_index.pick`): its picks' blocks.
    const width: c_int = @intCast(c.indexer.group_topk * g);
    for (req_.picks_fixed[0..c.layers], 0..) |*pf, l| if (env.layers[l].indexer != null and pf[0] == null) {
        pf[0] = (try mlx_pages.ringBuffer(&.{width}, .uint32, env.s)).array;
        pf[1] = (try mlx_pages.ringBuffer(&.{ 1, width }, .bool_, env.s)).array;
    };
    if (req_.rows_streams.* == null) req_.rows_streams.* = (try mlx_pages.ringBuffer(&.{ fwd.verify_rows_max, @intCast(c.hc_mult), @intCast(c.dim) }, .float32, env.s)).array;
    for (0..c.layers) |l| if (env.layers[l].indexer != null) {
        if (req_.key_journal[l] == null) req_.key_journal[l] = (try mlx_pages.ringBuffer(&.{ fwd.verify_rows_max, @intCast(c.indexer.head_dim) }, .float32, env.s)).array;
        if (req_.picks_rows[l][0] == null) {
            req_.picks_rows[l][0] = (try mlx_pages.ringBuffer(&.{ fwd.verify_rows_max, width }, .uint32, env.s)).array;
            req_.picks_rows[l][1] = (try mlx_pages.ringBuffer(&.{ fwd.verify_rows_max, width }, .bool_, env.s)).array;
        }
    };
    // A drafting request's round marks the state before its verify (`mark`).
    try smallBlocks(env, req_, req_.mark_fixed);
    if (req_.mark_hidden.* == null) req_.mark_hidden.* = (try mlx_pages.ringBuffer(&.{ 1, @intCast(c.dim) }, .float32, env.s)).array;
}

/// Keeps the state where it stands as a live point, the oldest let go past `live_point_cap`.
pub fn keepLivePoint(env: KvEnv, req_: ReqMut) !void {
    if (req_.live_points.items.len == live_point_cap) {
        const old = req_.live_points.orderedRemove(0);
        req_.releasePoint(&old);
    }
    try req_.live_points.ensureUnusedCapacity(req_.gpa orelse env.gpa, 1);
    req_.live_points.appendAssumeCapacity(try point(env, req_));
}

/// The state where it stands as a point: its small state copied into a free `Points` slot, in place, the rows its
/// stores' own. Every slot held is `Hy4PointsFull`: the caps that fill them let one go first.
pub fn point(env: KvEnv, req_: ReqMut) !Point {
    const slot = try freeSlot(env, req_.asConst());
    req_.point_takes.* +%= 1;
    if (req_.point_takes.* == 0) req_.point_takes.* = 1;
    var p: Point = .{ .pos = req_.pos.*, .slot = slot, .take = req_.point_takes.* };
    p.hidden = try copySmall(env, req_, &req_.point_fixed[slot], &req_.point_hidden[slot], &p.held, &p.open);
    req_.point_take[slot] = p.take;
    return p;
}

/// A free slot no stored point still reads: a stored point taken over a live one shares its slot's blocks
/// (`pointArrays`) past the live point's release, and a write into them would copy them on the pool.
fn freeSlot(env: KvEnv, req_: ReqConst) !u8 {
    next: for (req_.point_take, 0..) |take, i| {
        if (take != 0) continue;
        for (req_.point_fixed[i][0..env.config.layers]) |blocks| for (blocks) |b| if (b) |x| if (!try mlx.engine.sole(x)) continue :next;
        if (req_.point_hidden[i]) |h| if (!try mlx.engine.sole(h)) continue :next;
        return @intCast(i);
    }
    return error.Hy4PointsFull;
}

/// The small state copied into `blocks` and `hidden_block`, whole and in place: each sliding layer's ring, each sparse
/// layer's open block (its rows a count in `open`) and the handover. `held`: which of a layer's blocks hold a copy
/// (bit `i` for `point_fields[i]`). Whether the handover was copied.
pub fn copySmall(env: KvEnv, req_: ReqMut, blocks: *[max_layers][point_arrays]?Arr, hidden_block: *?Arr, held: *[max_layers]u8, open: *[max_layers]u8) !bool {
    const n = env.config.layers;
    for (req_.state[0..n], blocks[0..n], 0..) |*st, *slots, l| inline for (mark_fields, mark_slots) |f, i| {
        // A closed group's block holds no row of the state.
        const src = if (i == 5) (if (st.open != null) st.open_buf else null) else @field(st, f);
        if (src) |b| {
            try fixed_ring.writeFixed(&slots[i], b, mlx.getShape(b), env.s);
            held[l] |= 1 << i;
        }
        if (i == 5) if (st.open) |o| {
            open[l] = @intCast(mlx.getShape(o)[0]);
        };
    };
    const h = req_.last_hidden.* orelse return false;
    try fixed_ring.writeFixed(hidden_block, h, mlx.getShape(h), env.s);
    return true;
}

/// Copies only the `span` ring slots starting at `pos % window` for each sliding layer (plus each sparse layer's
/// open block and handover) into `blocks` and `hidden_block`: 64x-256x less memory traffic than `copySmall` for
/// bounded verify blocks (`markSpan`), with zero host-ring allocations (safe under a sealed Cooler engine).
pub fn copySmallSpan(env: KvEnv, req_: ReqMut, blocks: *[max_layers][point_arrays]?Arr, hidden_block: *?Arr, held: *[max_layers]u8, open: *[max_layers]u8, pos: usize, span: usize) !bool {
    const n = env.config.layers;
    const w: usize = env.config.window;
    for (req_.state[0..n], blocks[0..n], 0..) |*st, *slots, l| {
        if (env.layers[l].indexer != null) {
            if (st.open != null) {
                if (st.open_buf) |b| {
                    try fixed_ring.writeFixed(&slots[5], b, mlx.getShape(b), env.s);
                    held[l] |= 1 << 5;
                }
                open[l] = @intCast(mlx.getShape(st.open.?)[0]);
            }
            continue;
        }
        inline for (.{ "c", "k_pe", "c_scales", "c_biases" }, .{ 0, 1, 2, 3 }) |f, idx| if (@field(st, f)) |src| {
            const sh = mlx.getShape(src);
            const dt = mlx.mlx_array_dtype(src);
            const cols = sh[1];
            if (slots[idx]) |b| if (mlx.mlx_array_dtype(b) != dt or !std.mem.eql(c_int, mlx.getShape(b), sh)) {
                _ = mlx.mlx_array_free(b);
                slots[idx] = null;
            };
            if (slots[idx] == null) slots[idx] = (try mlx_pages.ringBuffer(sh, dt, env.s)).array;
            var at = pos;
            const end = pos + span;
            while (at < end) {
                const slot: c_int = @intCast(at % w);
                const run: c_int = @intCast(@min(end - at, w - at % w));
                var o: Ops = .{ .s = env.s };
                defer o.deinit();
                const rows_s = try o.slice(src, 0, slot, slot + run);
                const next = blk: {
                    var up = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(up);
                    break :blk try mlx_pages.InPlace.adopt(slots[idx].?, .ring).write(&up, rows_s, &.{ slot, 0 }, &.{ slot + run, cols }, env.s);
                };
                _ = mlx.mlx_array_free(slots[idx].?);
                slots[idx] = next.array;
                try next.landed(env.s);
                at += @intCast(run);
            }
            held[l] |= @as(u8, 1) << @intCast(idx);
        };
    }
    const h = req_.last_hidden.* orelse return false;
    try fixed_ring.writeFixed(hidden_block, h, mlx.getShape(h), env.s);
    return true;
}

/// The blocks of `blocks` that `held` names, in `point_fields`' layout: what a rollback writes back.
pub fn heldBlocks(layers_n: usize, blocks: *const [max_layers][point_arrays]?Arr, held: *const [max_layers]u8) [max_layers][point_arrays]?Arr {
    var out: [max_layers][point_arrays]?Arr = @splat(@splat(null));
    for (out[0..layers_n], blocks[0..layers_n], held[0..layers_n]) |*row, slots, h| {
        for (row, slots, 0..) |*a, s, i| a.* = if (h & (@as(u8, 1) << @intCast(i)) != 0) s else null;
    }
    return out;
}

/// The point `p`'s small state in `capturePoint`'s layout, new handles on its slot's blocks: a sliding layer's ring
/// and a sparse layer's open group (the head of its block). The caller frees them; the rows' slots stay empty.
pub fn pointArrays(env: KvEnv, req_: ReqConst, p: *const Point, out: [][point_arrays]?Arr) !void {
    if (out.len != env.config.layers or !req_.holdsPoint(p)) return error.Hy4PointMismatch;
    for (out) |*row| row.* = @splat(null);
    errdefer freeArrays(out);
    const blocks = heldBlocks(env.config.layers, &req_.point_fixed[p.slot], &p.held);
    for (out, blocks[0..out.len], p.open[0..out.len]) |*row, src, open| {
        for (0..4) |i| try shareInto(&row[i], src[i]);
        if (src[5]) |b| if (open > 0) {
            row[5] = try headRows(b, open, env.s);
        };
    }
}

/// Validates and performs the in-place state rollback described by `p`.
/// Caller handles `errdefer reset()` if rollback fails after mutation begins (indicated by `mutated.* = true`).
pub fn rollbackFrom(env: KvEnv, req_: ReqMut, p: Back, for_rows: usize, mutated: *bool) !void {
    const n = env.config.layers;
    const g: usize = env.config.indexer.group;
    if (p.arrays.len != n or p.pos > req_.pos.* or for_rows < p.pos or req_.history.items.len != req_.pos.*) return error.Hy4PointMismatch;
    for (req_.state[0..n], 0..) |*st, l| if (env.layers[l].indexer != null) {
        if (p.pos > 0 and (st.rows == null or st.rows.?.used < p.pos)) return error.Hy4PointMismatch;
        if (p.pos / g > 0 and (st.pooled == null or st.pooled.?.used < p.pos / g)) return error.Hy4PointMismatch;
    };
    mutated.* = true;
    req_.version.* += 1;
    for (req_.state[0..n], p.arrays, 0..) |*st, row, l| {
        if (env.layers[l].indexer != null) {
            if (st.rows) |*r| try r.truncate(p.pos);
            if (st.pooled) |*r| try r.truncate(p.pos / g);
            if (p.open_rows) |rows| try openBlockFrom(env.s, st, row[5], rows[l]) else try openFrom(env.config, env.s, st, row[5]);
            continue;
        }
        if (p.ring_span) {
            try restoreRing(env, req_, st, row, p.pos);
        } else {
            // The point's rings written back over the state's own, in place: the point keeps its copy.
            inline for (.{ "c", "k_pe", "c_scales", "c_biases" }, 0..) |f, i| if (row[i]) |src| try fixed_ring.writeFixed(&@field(st, f), src, mlx.getShape(src), env.s);
            st.ring = @intCast(p.pos);
        }
    }
    req_.history.shrinkRetainingCapacity(p.pos);
    req_.pos.* = p.pos;
    req_.dropPicks();
    if (req_.last_hidden.*) |h| _ = mlx.mlx_array_free(h);
    req_.last_hidden.* = null;
    if (p.hidden) |h| {
        try fixed_ring.writeFixed(req_.hidden_fixed, h, mlx.getShape(h), env.s);
        try shareInto(req_.last_hidden, req_.hidden_fixed.*);
    }
    var i: usize = 0;
    while (i < req_.live_points.items.len) {
        if (req_.live_points.items[i].pos > p.pos) {
            const q = req_.live_points.orderedRemove(i);
            req_.releasePoint(&q);
        } else i += 1;
    }
    // A reserved request keeps its reservation (`reserveFor`): the stores are cut back only past it.
    const keep = @max(for_rows, req_.reach.*);
    const rows_billed = if (keep > 0) row_store.capBound(keep, rows_grow_div) else 0;
    const pooled_billed = if (keep / g > 0) row_store.capBound(keep / g, rows_grow_div) else 0;
    var need_trim = false;
    for (req_.state[0..n], 0..) |*st, l| if (env.layers[l].indexer != null) {
        if (st.rows) |r| if (!r.fitsBill(rows_billed, env.s)) {
            need_trim = true;
            break;
        };
        if (st.pooled) |r| if (!r.fitsBill(pooled_billed, env.s)) {
            need_trim = true;
            break;
        };
    };
    if (need_trim) {
        // The stores are the request's own, cut to its bill: the cut passes a closed pool, as `reserveFor` does.
        const owned = mlx.engine.widePhase();
        defer owned.end();
        const cap = mlx.engine.uncapped();
        defer mlx.engine.capped(cap);
        for (req_.state[0..n], 0..) |*st, l| if (env.layers[l].indexer != null) {
            if (st.rows) |*r| if (!r.fitsBill(rows_billed, env.s)) try r.trim(env.s);
            if (st.pooled) |*r| if (!r.fitsBill(pooled_billed, env.s)) try r.trim(env.s);
        };
    }
}

/// The request's state as a stored restore point, `out[l]` for layer `l` (`point_fields`): the small state
/// (`captureFixed`) and views of every row (`captureRows`). The views hold the stores' buffers: the caller drops them
/// before the next forward appends, or that append copies every store.
pub fn capturePoint(env: KvEnv, req_: ReqConst, out: [][point_arrays]?Arr) !void {
    try captureFixed(env, req_, out);
    errdefer freeArrays(out);
    try captureRows(env, req_, out, req_.pos);
}

/// The small state as copies, `out[l]` for layer `l` (`point_fields`, the rows' slots empty): a sliding layer's ring,
/// a sparse layer's open group. The state stays the sole holder of its blocks, so its next write is in place.
pub fn captureFixed(env: KvEnv, req_: ReqConst, out: [][point_arrays]?Arr) !void {
    const n = env.config.layers;
    if (out.len != n) return error.Hy4PointMismatch;
    for (out) |*row| row.* = @splat(null);
    errdefer freeArrays(out);
    for (req_.state[0..n], out) |*st, *row| {
        inline for (.{ "c", "k_pe", "c_scales", "c_biases", "open" }, .{ 0, 1, 2, 3, 5 }) |f, i| row[i] = try copyOf(@field(st, f), env.s);
    }
}

/// A sparse layer's open group made `src`'s rows (or none), written into its open block in place.
pub fn openFrom(config: hy4_config.Config, s: mlx.mlx_stream, st: *LayerState, src: ?Arr) !void {
    if (st.open) |o| _ = mlx.mlx_array_free(o);
    st.open = null;
    const rows = src orelse return;
    if (rows.ctx == null) return error.Hy4PointMismatch;
    const sh = mlx.getShape(rows);
    const g: c_int = @intCast(config.indexer.group);
    if (sh.len != 2 or g <= 1 or sh[0] < 0 or sh[0] > g - 1 or sh[1] < 0) return error.Hy4PointMismatch;
    try fixed_ring.writeFixed(&st.open_buf, rows, &.{ g - 1, sh[1] }, s);
    if (sh[0] > 0) st.open = try headRows(st.open_buf.?, @intCast(sh[0]), s);
}

/// A sparse layer's open block made `src`, whole, its open group its first `rows` (none at 0), in place.
pub fn openBlockFrom(s: mlx.mlx_stream, st: *LayerState, src: ?Arr, rows: usize) !void {
    if (st.open) |o| _ = mlx.mlx_array_free(o);
    st.open = null;
    const block = src orelse return;
    if (block.ctx == null) return error.Hy4PointMismatch;
    const sh = mlx.getShape(block);
    if (sh.len != 2 or sh[0] < 0 or sh[1] < 0 or rows > @as(usize, @intCast(sh[0]))) return error.Hy4PointMismatch;
    try fixed_ring.writeFixed(&st.open_buf, block, sh, s);
    if (rows > 0) st.open = try headRows(st.open_buf.?, rows, s);
}

/// Views of each sparse layer's rows for positions `0..pos` into `out`'s rows' slots (`point_fields`): the latent
/// and rope rows and the pooled keys of the closed groups. The stores' rows below `pos` must be the point's own.
pub fn captureRows(env: KvEnv, req_: ReqConst, out: [][point_arrays]?Arr, pos: usize) !void {
    const g: usize = env.config.indexer.group;
    for (req_.state[0..env.config.layers], out) |*st, *row| {
        if (st.rows) |r| {
            if (r.used < pos) return error.Hy4PointMismatch;
            const keys = sparseKeys(req_.kv, st);
            if (pos > 0) inline for (.{ "c", "k_pe", "c_scales", "c_biases" }, 0..) |f, i| if (@field(keys, f)) |b| {
                row[i] = try headRows(b, pos, env.s);
            };
        }
        if (st.pooled) |r| {
            if (r.used < pos / g) return error.Hy4PointMismatch;
            if (pos / g > 0) row[4] = try headRows(r.buf(0), pos / g, env.s);
        }
    }
}

/// The bytes of the state block that holds point array `field` (`point_fields`) of layer `l`, from its row `row` on,
/// for `t`'s rows: its dtype and columns the block's, its rows within the block (a ring or an open block whole).
pub fn restoreDest(env: KvEnv, req_: ReqMut, l: usize, field: usize, row: usize, dtype: mlx.mlx_dtype, shape: []const c_int) ![]u8 {
    if (l >= env.config.layers or shape.len != 2) return error.Hy4PointMismatch;
    const st = &req_.state[l];
    const sparse = env.layers[l].indexer != null;
    const block: ?Arr = if (sparse) switch (field) {
        0, 1, 2, 3 => blk: {
            const keys = sparseKeys(req_.kv.*, st);
            break :blk switch (field) {
                0 => keys.c,
                1 => keys.k_pe,
                2 => keys.c_scales,
                else => keys.c_biases,
            };
        },
        4 => if (st.pooled) |p| p.buf(0) else null,
        5 => st.open_buf,
        else => null,
    } else switch (field) {
        0 => st.c,
        1 => st.k_pe,
        2 => st.c_scales,
        3 => st.c_biases,
        else => null,
    };
    const b = block orelse return error.Hy4PointMismatch;
    const bs = mlx.getShape(b);
    if (shape[0] < 0 or bs.len != 2 or bs[0] <= 0 or bs[1] != shape[1] or mlx.mlx_array_dtype(b) != dtype) return error.Hy4PointMismatch;
    const n: usize = @intCast(shape[0]);
    const cap: usize = @intCast(bs[0]);
    const whole = !sparse or field == 5;
    const end = std.math.add(usize, row, n) catch return error.Hy4PointMismatch;
    if ((whole and row != 0) or (!sparse and n != cap) or end > cap) return error.Hy4PointMismatch;
    const bytes = try mlx.engine.hostWritable(b);
    const row_bytes = bytes.len / cap;
    return bytes[row * row_bytes ..][0 .. n * row_bytes];
}

/// The state stands at the point `restoreDest` wrote, `pos` rows over the first `pos` of `ids`; `rows[l][i]`: the
/// rows written into point array `i` of layer `l`, which must be all the point holds at the state's width.
pub fn restoreEnd(env: KvEnv, req_: ReqMut, pos: usize, ids: []const u32, rows: []const [point_arrays]usize) !void {
    const n = env.config.layers;
    if (ids.len < pos or rows.len != n) return error.Hy4PointMismatch;
    const g: usize = env.config.indexer.group;
    const scaled = req_.kv.*.scheme != .off;
    for (req_.state[0..n], rows, 0..) |*st, got, l| {
        if (env.layers[l].indexer != null) {
            const want = [point_arrays]usize{ pos, pos, if (scaled) pos else 0, if (scaled) pos else 0, pos / g, pos % g };
            if (!std.mem.eql(usize, &want, &got)) return error.Hy4PointMismatch;
            if (st.rows == null or pos > st.rows.?.cap) return error.Hy4PointMismatch;
            st.rows.?.used = pos;
            if (pos / g > 0) {
                if (st.pooled == null or pos / g > st.pooled.?.cap) return error.Hy4PointMismatch;
                st.pooled.?.used = pos / g;
            } else if (st.pooled) |*p| p.used = 0;
            if (pos % g > 0) st.open = try headRows(st.open_buf orelse return error.Hy4PointMismatch, pos % g, env.s);
            continue;
        }
        const w = env.config.window;
        const want = [point_arrays]usize{ w, w, if (scaled) w else 0, if (scaled) w else 0, 0, 0 };
        if (!std.mem.eql(usize, &want, &got)) return error.Hy4PointMismatch;
        st.ring = @intCast(pos);
    }
    req_.pos.* = pos;
    try appendHistory(env, req_, ids[0..pos]);
}

pub fn mark(env: KvEnv, req_: ReqMut) !Mark {
    if (req_.marked.*) return error.Hy4MarkHeld;
    var mk: Mark = .{ .pos = req_.pos.*, .epoch = req_.epoch.*, .hidden = false };
    mk.hidden = try copySmall(env, req_, req_.mark_fixed, req_.mark_hidden, &mk.held, &mk.open);
    req_.marked.* = true;
    return mk;
}

/// Bounded verify-block mark: copies only the `max_rows` ring slots starting at `pos % window` that a verify of at
/// most `max_rows` rows can overwrite (falling back to full `mark()` when `max_rows == 0` or `>= window`).
pub fn markSpan(env: KvEnv, req_: ReqMut, max_rows: usize) !Mark {
    if (req_.marked.*) return error.Hy4MarkHeld;
    if (max_rows == 0 or max_rows >= env.config.window) return mark(env, req_);
    var mk: Mark = .{ .pos = req_.pos.*, .epoch = req_.epoch.*, .hidden = false, .span = max_rows };
    mk.hidden = try copySmallSpan(env, req_, req_.mark_fixed, req_.mark_hidden, &mk.held, &mk.open, req_.pos.*, max_rows);
    req_.marked.* = true;
    return mk;
}

pub fn dropMark(req_: ReqMut, mk: *Mark) void {
    if (mk.epoch == req_.epoch.*) req_.marked.* = false;
}

/// Whether `keepRows` can keep `keep` rows of the verify past `mk`: the verify journaled them and nothing ran
/// since.
pub fn keepRowsApplies(env: KvEnv, req_: ReqConst, mk: *const Mark, keep: usize) bool {
    const t = req_.pos -| mk.pos;
    const g: usize = env.config.indexer.group;
    if (!req_.marked or mk.epoch != req_.epoch or !env.keep_hidden or req_.rows_streams == null) return false;
    if (mk.span > 0 and (req_.pos < mk.pos or t > mk.span)) return false;
    if (keep < 1 or keep >= t or t > @as(usize, @intCast(fwd.verify_rows_max)) or t - keep >= env.config.window) return false;
    if (req_.journal_rows != t or req_.journal_pos != mk.pos or req_.history.len != req_.pos) return false;
    for (req_.state[0..env.config.layers], 0..) |*st, l| if (env.layers[l].indexer != null) {
        const rows = st.rows orelse return false;
        if (rows.used != req_.pos or (req_.pos / g > 0 and (st.pooled == null or st.pooled.?.used != req_.pos / g))) return false;
        if (@as(usize, mk.open[l]) != mk.pos % g or req_.key_journal[l] == null or req_.picks_held[l] > 0 and req_.picks_rows[l][0] == null) return false;
    };
    return true;
}

/// The state as a replay of the first `keep` rows past `mk` would leave it, without running them.
/// Caller handles `errdefer reset()` on error after check succeeds.
pub fn keepRows(env: KvEnv, req_: ReqMut, mk: *const Mark, keep: usize) !void {
    const owned = mlx.engine.widePhase();
    defer owned.end();
    req_.version.* += 1;
    const n = env.config.layers;
    const pk = mk.pos + keep;
    const arrays = heldBlocks(n, req_.mark_fixed, &mk.held);
    for (req_.state[0..n], arrays[0..n], 0..) |*st, row, l| {
        if (env.layers[l].indexer != null) try keepSparse(env, req_, st, row, l, mk, keep) else try restoreRing(env, req_, st, row, pk);
    }
    req_.history.shrinkRetainingCapacity(pk);
    req_.pos.* = pk;
    try keepHandover(env, req_, keep);
    var i: usize = 0;
    while (i < req_.live_points.items.len) {
        if (req_.live_points.items[i].pos > pk) {
            const q = req_.live_points.orderedRemove(i);
            req_.releasePoint(&q);
        } else i += 1;
    }
}

/// A sparse layer's rows, pooled keys and open group cut to `keep` rows past the mark.
fn keepSparse(env: KvEnv, req_: ReqMut, st: *LayerState, row: [point_arrays]?Arr, l: usize, mk: *const Mark, keep: usize) !void {
    const g: usize = env.config.indexer.group;
    const pk = mk.pos + keep;
    try st.rows.?.truncate(pk);
    if (st.pooled) |*r| try r.truncate(pk / g);
    const open0: usize = mk.open[l];
    const rows = pk % g;
    const same_group = pk / g == req_.pos.* / g;
    if (st.open) |o| _ = mlx.mlx_array_free(o);
    st.open = null;
    if (rows == 0) return;
    if (!same_group) {
        const first = pk / g * g - (mk.pos - open0);
        var o: Ops = .{ .s = env.s };
        defer o.deinit();
        var parts: [2]Arr = undefined;
        var np: usize = 0;
        if (first < open0) {
            parts[np] = try o.slice(row[5].?, 0, @intCast(first), @intCast(open0));
            np += 1;
        }
        parts[np] = try o.slice(req_.key_journal[l].?, 0, @intCast(if (first > open0) first - open0 else 0), @intCast(keep));
        np += 1;
        const value = if (np == 1) parts[0] else try o.concat(parts[0..np], 0);
        try fixed_ring.writeFixed(&st.open_buf, value, &.{ @as(c_int, @intCast(g)) - 1, mlx.getShape(value)[1] }, env.s);
    }
    st.open = try headRows(st.open_buf.?, rows, env.s);
}

/// The sliding ring's slots past `pk` written back from the mark's copy.
fn restoreRing(env: KvEnv, req_: ReqMut, st: *LayerState, row: [point_arrays]?Arr, pk: usize) !void {
    const w: usize = env.config.window;
    inline for (.{ "c", "k_pe", "c_scales", "c_biases" }, 0..) |f, i| if (row[i]) |src| if (@field(st, f) != null) {
        const cols = mlx.getShape(src)[1];
        var at = pk;
        while (at < req_.pos.*) {
            const slot: c_int = @intCast(at % w);
            const run: c_int = @intCast(@min(req_.pos.* - at, w - at % w));
            var o: Ops = .{ .s = env.s };
            defer o.deinit();
            const rows = try o.slice(src, 0, slot, slot + run);
            const next = blk: {
                var up = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(up);
                break :blk try mlx_pages.InPlace.adopt(@field(st, f).?, .ring).write(&up, rows, &.{ slot, 0 }, &.{ slot + run, cols }, env.s);
            };
            _ = mlx.mlx_array_free(@field(st, f).?);
            @field(st, f) = next.array;
            try next.landed(env.s);
            at += @intCast(run);
        }
    };
    st.ring = @intCast(pk);
}

/// Row keep-1's hidden state and picks as the drafter's handover, run through the one-row head as the replay's last
/// row is.
fn keepHandover(env: KvEnv, req_: ReqMut, keep: usize) !void {
    var o: Ops = .{ .s = env.s };
    defer o.deinit();
    if (req_.last_hidden.*) |h| _ = mlx.mlx_array_free(h);
    req_.last_hidden.* = null;
    const c = env.config;
    const h = try o.contiguous(try fwd.head(&o, try o.slice(req_.rows_streams.*.?, 0, @intCast(keep - 1), @intCast(keep)), env.head_mix, @intCast(c.hc_mult), c.hc_eps, c.eps));
    try fixed_ring.writeFixed(req_.hidden_fixed, h, mlx.getShape(h), env.s);
    try shareInto(req_.last_hidden, req_.hidden_fixed.*);
    for (0..env.config.layers) |l| {
        if (env.layers[l].indexer == null) continue;
        if (req_.last_picks[l]) |old| {
            _ = mlx.mlx_array_free(old.rows);
            _ = mlx.mlx_array_free(old.keep);
        }
        req_.last_picks[l] = null;
        const cut: usize = req_.picks_cut[l];
        if (req_.picks_held[l] == 0 or keep - 1 < cut) continue;
        const j: c_int = @intCast(keep - 1 - cut);
        const width = mlx.getShape(req_.picks_rows[l][0].?)[1];
        const last = try o.scalar(@floatFromInt(req_.pos.* - 1), .float32);
        const r = try o.contiguous(try o.cast(try o.binary(.min, try o.cast(try o.reshape(try o.slice(req_.picks_rows[l][0].?, 0, j, j + 1), &.{width}), .float32), last), .uint32));
        const k = try o.contiguous(try o.slice(req_.picks_rows[l][1].?, 0, j, j + 1));
        try setPicks(env.s, req_, l, r, k);
    }
}

/// Releases any store or ring buffer that is no longer solely owned before `restoreBegin` reserves anew.
pub fn dropSharedBlocks(layers_n: usize, req_: ReqMut) !void {
    for (req_.state[0..layers_n]) |*st| {
        inline for (.{ "rows", "pooled" }) |f| if (@field(st, f)) |*r| {
            for (r.bufs[0..r.n]) |b| if (b.array.ctx != null and !try mlx.engine.sole(b.array)) {
                r.deinit();
                break;
            };
        };
        inline for (.{ "c", "c_scales", "c_biases", "k_pe", "open_buf" }) |f| if (@field(st, f)) |b| if (!try mlx.engine.sole(b)) {
            _ = mlx.mlx_array_free(b);
            @field(st, f) = null;
        };
    }
}

/// Installs `from` arrays into the already-reserved request state at `pos` (without modifying history).
pub fn fillRestoredArrays(env: KvEnv, req_: ReqMut, from: []const [point_arrays]?Arr, pos: usize) !void {
    const n = env.config.layers;
    for (req_.state[0..n], from, 0..) |*st, row, l| {
        if (env.layers[l].indexer != null) {
            if (row[0]) |c| {
                const parts: []const Arr = if (row[2] != null) &.{ c, row[2].?, row[3].?, row[1].? } else &.{ c, row[1].? };
                try st.rows.?.append(parts, env.s);
            }
            if (row[4]) |pooled| try st.pooled.?.append(&.{pooled}, env.s);
            try openFrom(env.config, env.s, st, row[5]);
            continue;
        }
        inline for (point_fields, 0..) |f, i| if (comptime i < 4) if (row[i]) |src| {
            try fixed_ring.writeFixed(&@field(st, f), src, mlx.getShape(src), env.s);
        };
        st.ring = @intCast(pos);
    }
    req_.pos.* = pos;
}

/// The state emptied in place, as `reset` leaves it for every reader, its blocks, slots and reservation kept: the
/// next state is written into them.
pub fn empty(layers_n: usize, req_: ReqMut) void {
    req_.version.* += 1;
    req_.epoch.* += 1;
    req_.dropLive();
    req_.point_take.* = @splat(0);
    for (req_.state[0..layers_n]) |*st| {
        if (st.rows) |*r| r.used = 0;
        if (st.pooled) |*r| r.used = 0;
        if (st.open) |o| _ = mlx.mlx_array_free(o);
        st.open = null;
        st.ring = 0;
    }
    req_.history.clearRetainingCapacity();
    req_.pos.* = 0;
    req_.dropHidden();
    req_.dropPicks();
    req_.marked.* = false;
}
