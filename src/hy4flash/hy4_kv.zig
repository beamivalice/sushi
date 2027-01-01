//! Hy4-Flash KV/latent row-store and sliding-ring storage, restore points, verify marks, rollback, and reservation.
//!
//! Tier-1 leaf of the `src/hy4flash/` model split: imports only Tier-0 `hy4_weights.zig` plus existing lower leaves;
//! disjoint from `hy4_moe.zig` and never imports `hy4_model`, `hy4_joined`, `hy4_warm`, `hy4_plan`, `hy4_prefix`,
//! `hy4_dfly`, `hy4_sched`, or other architecture folders.
const std = @import("std");
const plan = @import("../tensor/plan/plan_api.zig");
const fixed_ring = @import("../tensor/plan/plan_host.zig").fixed_ring;
const api = @import("../tensor/api.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const tensor_pages = @import("../tensor_pages.zig");
const kv_quant = @import("../kv_quant.zig");
const row_store = @import("../row_store.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const fwd = @import("hy4_forward_call.zig").fwd;
const hy4_config = @import("hy4_config.zig");
const hy4_latent = @import("hy4_forward_call.zig").latent;
const hy4_attn = @import("hy4_forward_call.zig").attn;
const hy4_weights = @import("hy4_forward_call.zig").weights;

const Arr = api.Arr;
const max_layers = hy4_config.max_layers;
const Layer = hy4_weights.Layer;

/// A sparse layer's store grows by this fraction of its rows (`row_store`): the slack the state bill counts.
pub const rows_grow_div: usize = 16;
pub const initial_decode_slack: usize = 512;
pub const incremental_step: usize = 4096;

pub fn initialReserveGoal(prompt_len: usize, end_bound: usize) usize {
    return @min(end_bound, prompt_len +| initial_decode_slack);
}

pub fn incrementalReserveGoal(current_pos: usize, add_rows: usize, end_bound: usize, current_cap: usize) usize {
    const need = current_pos +| add_rows;
    if (need == 0) return 0;
    const target = need +| initial_decode_slack;
    const goal = if (target <= incremental_step)
        std.math.ceilPowerOfTwo(usize, @max(target, @min(current_cap *| 2, incremental_step))) catch unreachable
    else
        std.mem.alignBackward(usize, target +| (incremental_step - 1), incremental_step);
    const stepped = @max(need, goal);
    return if (end_bound >= need) @min(end_bound, stepped) else stepped;
}

pub fn minSparseRowCap(req_: ReqConst, n_layers: usize, layers: *const [max_layers]Layer) usize {
    var cap: usize = std.math.maxInt(usize);
    for (req_.state[0..n_layers], layers[0..n_layers]) |*st, *layer| {
        if (layer.indexer == null) continue;
        const sp = st.asSparseConst() orelse return 0;
        cap = @min(cap, (sp.rows orelse return 0).cap);
    }
    return if (cap == std.math.maxInt(usize)) 0 else cap;
}

/// Exact `sym_i8_gs16` group size matching `src/kernels/dsv41/dsv41_pack_sym_i8.metal`.
pub const sym_i8_group_size: u32 = hy4_latent.group_size;

/// The most arrays a layer's state holds (`stateArrays`).
pub const max_state_arrays = 3 + 2 * row_store.max_parts + 1;

/// The arrays a restore point keeps of each layer, in this order; an absent one is null.
/// `sym_i8_gs16` uses 2 latent planes (`c`: uint8 codes [..., 512], `c_scales`: float16 scales [..., 32])
/// plus BF16 `k_pe` [..., 64]; zero bias plane.
pub const point_fields = .{ "c", "k_pe", "c_scales", "pooled", "open" };
pub const point_arrays = 5;

/// Points a running request keeps for the live record (`hy4_prefix.Live`): its newest, each a ring set and open
/// groups (`hy4_ledger.pointBytes`).
pub const live_point_cap = 4;

/// The `Points` slots: the running request's points and the live record's (`prefix_controller.default_live_point_cap`).
pub const point_slots = live_point_cap + prefix_controller.default_live_point_cap;

/// A sliding layer's ring buffers (`window` rows, position `pos` at `pos % window`), or a borrowed/temporary
/// plane view (`sparseKeys`, `freshRows`, `windowKeys`). `ring` counts the positions written; a window handed
/// to spans in ring order (a decode row reading every row) is `unordered`.
pub const SlidingRing = struct {
    c: ?Arr = null,
    c_scales: ?Arr = null,
    k_pe: ?Arr = null,
    base: c_int = 0,
    ring: c_int = 0,
    unordered: bool = false,
};

/// A sparse layer's growing stores (`rows` for latent+rope, `pooled` for closed groups) and its fixed
/// `ratio - 1` open-group block (`open_buf`, with `open` a prefix view of its active rows).
pub const SparseStore = struct {
    /// A sparse layer's rows as one store's parts: `(c_codes: u8, c_scales: f16, k_pe: bf16)` at the 8-bit width;
    /// `(c: bf16, k_pe: bf16)` at BF16 (`sparseKeys`).
    rows: ?row_store.Store = null,
    pooled: ?row_store.Store = null,
    /// The open group: a view of its first rows in `open_buf`, the layer's fixed block of `ratio - 1` token keys, written
    /// in place each forward (docs/bill_redesign.md part 8).
    open: ?Arr = null,
    open_buf: ?Arr = null,
};

/// One layer's request state: strictly `.empty`, `.sliding` (`SlidingRing`), or `.sparse` (`SparseStore`) so
/// sliding and sparse fields can never crosstalk or alias.
pub const LayerState = union(enum) {
    empty,
    sliding: SlidingRing,
    sparse: SparseStore,

    pub inline fn ensureSliding(self: *LayerState) *SlidingRing {
        switch (self.*) {
            .empty => self.* = .{ .sliding = .{} },
            .sliding => {},
            .sparse => unreachable,
        }
        return &self.sliding;
    }

    pub inline fn ensureSparse(self: *LayerState) *SparseStore {
        switch (self.*) {
            .empty => self.* = .{ .sparse = .{} },
            .sparse => {},
            .sliding => unreachable,
        }
        return &self.sparse;
    }

    pub inline fn asSliding(self: *LayerState) ?*SlidingRing {
        return switch (self.*) {
            .sliding => |*s| s,
            else => null,
        };
    }

    pub inline fn asSlidingConst(self: *const LayerState) ?*const SlidingRing {
        return switch (self.*) {
            .sliding => |*s| s,
            else => null,
        };
    }

    pub inline fn asSparse(self: *LayerState) ?*SparseStore {
        return switch (self.*) {
            .sparse => |*s| s,
            else => null,
        };
    }

    pub inline fn asSparseConst(self: *const LayerState) ?*const SparseStore {
        return switch (self.*) {
            .sparse => |*s| s,
            else => null,
        };
    }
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

/// A verify mark saves whole rings or a bounded span in `mark_fixed`. Bit i of `held` names a copied
/// `point_fields[i]`. A bounded mark can keep an open group's prefix in place, recording only its length.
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
    s: api.Stream,
    layers: *const [max_layers]Layer,
    head_mix: fwd.Mix,
    keep_hidden: bool,
    token_map: []const u32,
    /// Per-model journal ring row capacity (`64` on resident single-node NAX GPU with DFly2.1; `8` otherwise).
    journal_rows_cap: c_int = fwd.verify_rows_max,

    pub fn journalRowsCap(self: KvEnv) usize {
        return @intCast(@max(self.journal_rows_cap, fwd.verify_rows_max));
    }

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
        return self.keep_hidden and t >= 2 and t <= @max(self.journal_rows_cap, fwd.verify_rows_max);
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
        if (self.last_hidden.*) |h| api.free(h);
        self.last_hidden.* = null;
    }

    pub fn dropPicks(self: ReqMut) void {
        self.picks_held.* = @splat(0);
        self.journal_rows.* = 0;
        for (self.last_picks) |*pk| if (pk.*) |p| {
            api.free(p.rows);
            api.free(p.keep);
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
pub fn pickSolePair(blocks: *[2]?Arr, turn_ptr: *u1, s: api.Stream) !u1 {
    return fixed_ring.pickSolePair(blocks, turn_ptr, s, plan.planned()) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Hy4LogitsBlocksHeld,
        else => e,
    };
}

/// A copy of `src` in a buffer of its own, or null: what a point keeps, so the state it was taken from is still the
/// sole holder of its blocks and writes them in place.
pub fn copyOf(src: ?Arr, _: api.Stream) !?Arr {
    const a = src orelse return null;
    return try api.copyOwned(a);
}

/// An empty store whose parts are `rows`' columns and dtypes.
fn storeOf(rows: []const Arr) row_store.Store {
    var parts: [row_store.max_parts]row_store.Part = undefined;
    for (rows, parts[0..rows.len]) |x, *pt| pt.* = .{ .cols = @intCast(api.getShape(x)[1]), .dtype = api.dtype(x) };
    return row_store.Store.init(parts[0..rows.len], rows_grow_div);
}

/// `dst` made a new handle on `src`, or null; the old one freed.
pub fn shareInto(dst: *?Arr, src: ?Arr) !void {
    if (dst.*) |old| api.free(old);
    dst.* = null;
    const a = src orelse return;
    dst.* = try api.retain(a);
}

/// The first `n` rows of `buf`, a view.
pub fn headRows(buf: Arr, n: usize, _: api.Stream) !Arr {
    const cols = api.getShape(buf)[1];
    return api.slice(buf, &.{ 0, 0 }, &.{ @intCast(n), cols }, &.{ 1, 1 });
}

/// `rows` (one array a part) appended to `store`, made on the first append with the parts' columns and dtypes.
pub fn appendRows(store: *?row_store.Store, rows: []const Arr, s: api.Stream) !void {
    if (store.* == null) store.* = storeOf(rows);
    try store.*.?.append(rows, s);
}

/// Pools the groups the new token keys `keys` [T, d] close, after the open group's: their pooled keys join
/// `sp.pooled`, and the rows of the group still open stay in `sp.open`. Pooling is per group, so this equals pooling
/// every token key so far.
pub fn poolClosed(o: *Ops, st: *LayerState, keys: Arr, w: fwd.Indexer, g: fwd.IndexerGeometry, journal: ?*?Arr, journal_cap: c_int) !void {
    const sp = st.ensureSparse();
    const prior = if (sp.open) |open| api.getShape(open)[0] else 0;
    // Before a closure only the incoming rows need writing. Drop the prefix
    // view first so the fixed owner remains sole during the update.
    const end = prior + api.getShape(keys)[0];
    if (prior > 0 and end < g.ratio and sp.open_buf != null and api.isStream(o.s)) {
        const block = sp.open_buf.?;
        const cols = api.getShape(keys)[1];
        if (api.dtype(block) == api.dtype(keys) and std.mem.eql(c_int, api.getShape(block), &.{ g.ratio - 1, cols })) {
            api.free(sp.open.?);
            sp.open = null;
            if (api.engine.arenaActive() and !try api.engine.sole(block)) return error.FixedBlocksHeld;
            const next = blk: {
                var up = api.empty();
                errdefer api.free(up);
                break :blk try tensor_pages.InPlace.adopt(block, .ring).write(&up, keys, &.{ prior, 0 }, &.{ end, cols }, o.s);
            };
            api.free(block);
            sp.open_buf = next.array;
            try next.landed(o.s);
            sp.open = try headRows(next.array, @intCast(end), o.s);
            return;
        }
    }
    const all = if (sp.open) |open| try o.own(try api.concat(&.{ open, keys }, 0)) else keys;
    const n = api.getShape(all)[0];
    const closed = @divTrunc(n, g.ratio) * g.ratio;
    if (closed > 0) {
        // keepSparse reads the journal only when acceptance rolls back across a group boundary.
        if (journal) |buf| {
            if (needsKeyJournal(@intCast(prior), @intCast(n - prior), @intCast(g.ratio)))
                try fixed_ring.writeFixed(buf, keys, &.{ @max(journal_cap, fwd.verify_rows_max), api.getShape(keys)[1] }, o.s);
        }
        try appendRows(&sp.pooled, &.{try fwd.pool(o, try o.slice(all, 0, 0, closed), w, g)}, o.s);
    }
    // The rows of the group still open go into the layer's open block, in place: the forward keeps nothing of its own.
    if (sp.open) |open| api.free(open);
    sp.open = null;
    if (closed == n) return;
    const cols = api.getShape(all)[1];
    try fixed_ring.writeFixed(&sp.open_buf, try o.slice(all, 0, closed, n), &.{ g.ratio - 1, cols }, o.s);
    sp.open = try headRows(sp.open_buf.?, @intCast(n - closed), o.s);
}

/// Every array layer state `st` holds, in `out`: its ring, its stores' buffers and its open group.
pub fn stateArrays(st: *const LayerState, out: *[max_state_arrays]Arr) []const Arr {
    var n: usize = 0;
    // The open group's block, not its view: the block is what the layer holds.
    switch (st.*) {
        .empty => {},
        .sliding => |sl| {
            inline for (.{ "c", "c_scales", "k_pe" }) |f| if (@field(sl, f)) |a| {
                out[n] = a;
                n += 1;
            };
        },
        .sparse => |sp| {
            if (sp.open_buf) |a| {
                out[n] = a;
                n += 1;
            }
            for ([_]?row_store.Store{ sp.rows, sp.pooled }) |maybe| if (maybe) |r| for (r.bufs[0..r.n]) |b| if (b.array.ctx != null) {
                out[n] = b.array;
                n += 1;
            };
        },
    }
    return out[0..n];
}

/// Frees layer state `st`: its ring, its stores and its open group.
pub fn freeLayer(st: *LayerState) void {
    switch (st.*) {
        .empty => {},
        .sliding => |sl| {
            inline for (.{ "c", "c_scales", "k_pe" }) |f| if (@field(sl, f)) |a| {
                api.free(a);
            };
        },
        .sparse => |*sp| {
            inline for (.{ "open", "open_buf" }) |f| if (@field(sp, f)) |a| {
                api.free(a);
            };
            if (sp.rows) |*r| r.deinit();
            if (sp.pooled) |*r| r.deinit();
        },
    }
    st.* = .empty;
}

pub fn freeMixed(m: ?fwd.Mixed) void {
    if (m) |v| inline for (.{ v.post, v.x }) |a| {
        api.free(a);
    };
}

pub fn freeArrays(arrays: [][point_arrays]?Arr) void {
    for (arrays) |*row| for (row) |*a| if (a.*) |x| {
        api.free(x);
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
pub fn coreKeys(s: api.Stream, kv: kv_quant.KVQuantConfig, keep: *Ops, L: *const Layer, st: *const LayerState, win: *const SlidingRing) !hy4_attn.Keys {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const keys: SlidingRing = if (L.indexer == null) win.* else sparseKeys(kv, st);
    const rows: c_int = if (L.indexer == null) api.getShape(win.k_pe.?)[0] else @intCast(st.sparse.rows.?.used);
    const c = try o.slice(keys.c.?, 0, 0, rows);
    const pe = try o.slice(keys.k_pe.?, 0, 0, rows);
    if (kv.scheme == .off) return .{ .c = try keep.own(try o.result(c)), .k_pe = try keep.own(try o.result(pe)) };
    const sc = try o.slice(keys.c_scales.?, 0, 0, rows);
    const wide = try o.own(try hy4_latent.rangeBf16(o.s, c, sc, sym_i8_group_size));
    return .{ .c = try keep.own(try o.result(wide)), .k_pe = try keep.own(try o.result(pe)) };
}

/// Appends the new rows' latent `c` [T, latent] at the request's width (BF16, or `sym_i8_gs16` codes uint8 + f16 scales,
/// zero bias) and rope rows `k_pe` [T, rope] (BF16) to a sparse layer's store: only the new rows are written.
pub fn appendLatent(kv: kv_quant.KVQuantConfig, o: *Ops, st: *LayerState, c: Arr, k_pe: Arr) !void {
    const sp = st.ensureSparse();
    const rows = try o.cast(c, .bfloat16);
    const pe = try o.cast(k_pe, .bfloat16);
    if (kv.scheme == .off) return appendRows(&sp.rows, &.{ rows, pe }, o.s);
    if (hy4_latent.appendApplies(o.s, rows, pe, sym_i8_group_size, 8, 0)) {
        const n: usize = @intCast(api.getShape(rows)[0]);
        const width = api.getShape(rows)[1];
        const rope = api.getShape(pe)[1];
        if (sp.rows == null) sp.rows = row_store.Store.init(&.{
            .{ .cols = @intCast(width), .dtype = .uint8 },
            .{ .cols = @intCast(@divExact(width, @as(c_int, @intCast(sym_i8_group_size)))), .dtype = .float16 },
            .{ .cols = @intCast(rope), .dtype = .bfloat16 },
        }, rows_grow_div);
        const r = &sp.rows.?;
        try r.reserveAppend(n, o.s);
        try hy4_latent.append(o.s, rows, pe, &.{ r.buf(0), r.buf(1), r.buf(2) }, @intCast(r.used), 0);
        r.used += n;
        return;
    }
    var q = try hy4_latent.packSymI8(o.s, rows, sym_i8_group_size);
    defer q.deinit();
    try appendRows(&sp.rows, &.{ q.codes, q.scales, pe }, o.s);
}

/// A sparse layer's store as the arrays the spans read (`latentRange`, `latentAt`, the rope rows), its buffers
/// borrowed: the first `rows.used` rows of each are the layer's.
pub fn sparseKeys(kv: kv_quant.KVQuantConfig, st: *const LayerState) SlidingRing {
    const r = &st.sparse.rows.?;
    if (kv.scheme == .off) return .{ .c = r.buf(0), .k_pe = r.buf(1) };
    return .{ .c = r.buf(0), .c_scales = r.buf(1), .k_pe = r.buf(2) };
}

/// The new rows `c` and `k_pe` at the stored width (as `appendLatent` stores them), owned by `keep`.
pub fn freshRows(kv: kv_quant.KVQuantConfig, o: *Ops, keep: *Ops, c: Arr, k_pe: Arr) !SlidingRing {
    var out: SlidingRing = .{};
    const rows = try o.cast(c, .bfloat16);
    out.k_pe = try keep.own(try o.result(try o.cast(k_pe, .bfloat16)));
    if (kv.scheme == .off) {
        out.c = try keep.own(try o.result(rows));
        return out;
    }
    var q = try hy4_latent.packSymI8(o.s, rows, sym_i8_group_size);
    defer q.deinit();
    out.c = try keep.own(try o.result(q.codes));
    out.c_scales = try keep.own(try o.result(q.scales));
    return out;
}

/// The keys a chunk at `p0` reads: the ring's rows for positions `max(0, p0 - window + 1)..p0` in position order,
/// then the chunk's own `fresh` rows; `base` is the first one's position. Owned by `keep`.
pub fn windowKeys(s: api.Stream, window: usize, keep: *Ops, st: *const LayerState, fresh: *const SlidingRing, p0: c_int) !SlidingRing {
    const w: c_int = @intCast(window);
    const held = @min(p0, w - 1);
    var out: SlidingRing = .{ .base = p0 - held };
    inline for (.{ "c", "c_scales", "k_pe" }) |f| if (@field(fresh, f)) |new| {
        var o: Ops = .{ .s = s };
        defer o.deinit();
        var parts: [3]Arr = undefined;
        var np: usize = 0;
        var pos = p0 - held;
        while (pos < p0) {
            const slot = @mod(pos, w);
            const run = @min(p0 - pos, w - slot);
            parts[np] = try o.slice(@field(st.sliding, f).?, 0, slot, slot + run);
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
pub fn writeRing(s: api.Stream, window: usize, st: *LayerState, fresh: *const SlidingRing, p0: c_int, t: c_int) !void {
    const sl = st.ensureSliding();
    const w: c_int = @intCast(window);
    const k = @min(t, w);
    inline for (.{ "c", "c_scales", "k_pe" }) |f| if (@field(fresh, f)) |new| {
        const cols = api.getShape(new)[1];
        if (@field(sl, f) == null) {
            if (api.isStream(s) and api.engine.arenaActive()) {
                api.engine.setRefusal("hy4_kv.writeRing: lazy ring buffer allocation refused during an active arena execution");
                return error.FixedBlocksHeld;
            }
            @field(sl, f) = (try tensor_pages.ringBuffer(&.{ w, cols }, api.dtype(new), s)).array;
        }
        if (api.isStream(s) and api.engine.arenaActive()) {
            const cur = @field(sl, f).?;
            if (!api.engine.isOurs(cur) or !(try api.engine.sole(cur))) {
                api.engine.setRefusal("hy4_kv.writeRing: ring buffer held by another live view during an active arena execution");
                return error.FixedBlocksHeld;
            }
        }
        var i = t - k;
        while (i < t) {
            const slot = @mod(p0 + i, w);
            const run = @min(t - i, w - slot);
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const rows = try o.slice(new, 0, i, i + run);
            const next = blk: {
                var up = api.empty();
                errdefer api.free(up);
                break :blk try tensor_pages.InPlace.adopt(@field(sl, f).?, .ring).write(&up, rows, &.{ slot, 0 }, &.{ slot + run, cols }, s);
            };
            api.free(@field(sl, f).?);
            @field(sl, f) = next.array;
            // The ring holds the write from here: one that fails to land is still the ring's to release.
            try next.landed(s);
            i += run;
        }
    };
    sl.ring = p0 + t;
}

pub fn writeRingLatent(s: api.Stream, window: usize, _: kv_quant.KVQuantConfig, st: *LayerState, c: Arr, k_pe: Arr, p0: c_int, t: c_int) !void {
    const sl = st.ensureSliding();
    const w: c_int = @intCast(window);
    const width = api.getShape(c)[1];
    const rope = api.getShape(k_pe)[1];
    const groups = @divExact(width, @as(c_int, @intCast(sym_i8_group_size)));
    if ((sl.c == null or sl.c_scales == null or sl.k_pe == null) and api.isStream(s) and api.engine.arenaActive()) {
        api.engine.setRefusal("hy4_kv.writeRingLatent: lazy ring buffer allocation refused during an active arena execution");
        return error.FixedBlocksHeld;
    }
    if (sl.c == null) sl.c = (try tensor_pages.ringBuffer(&.{ w, width }, .uint8, s)).array;
    if (sl.c_scales == null) sl.c_scales = (try tensor_pages.ringBuffer(&.{ w, groups }, .float16, s)).array;
    if (sl.k_pe == null) sl.k_pe = (try tensor_pages.ringBuffer(&.{ w, rope }, .bfloat16, s)).array;
    try hy4_latent.append(s, c, k_pe, &.{ sl.c.?, sl.c_scales.?, sl.k_pe.? }, p0, w);
    sl.ring = p0 + t;
}

/// The latent rows `start..end` in f32.
pub fn latentRange(kv: kv_quant.KVQuantConfig, o: *Ops, ring: *const SlidingRing, start: c_int, end: c_int) !Arr {
    const c = try o.slice(ring.c.?, 0, start, end);
    if (kv.scheme == .off) return o.cast(c, .float32);
    const sc = try o.slice(ring.c_scales.?, 0, start, end);
    return o.own(try hy4_latent.range(o.s, c, sc, sym_i8_group_size));
}

/// The latent rows at `idx` (flat) in f32: gathered at the stored width, then widened.
pub fn latentAt(kv: kv_quant.KVQuantConfig, o: *Ops, ring: *const SlidingRing, idx: Arr) !Arr {
    if (kv.scheme != .off) return o.own(try hy4_latent.gather(o.s, ring.c.?, ring.c_scales.?, idx, sym_i8_group_size));
    const c = try o.take(ring.c.?, idx, 0);
    return o.cast(c, .float32);
}

fn writeFixedRowsAt(block: *?Arr, src: Arr, dst_start: c_int, cap_rows: c_int, cols: c_int, s: api.Stream) !void {
    if (dst_start == 0) {
        return fixed_ring.writeFixed(block, src, &.{ cap_rows, cols }, s);
    }
    const rows_n = api.getShape(src)[0];
    if (rows_n <= 0) return;
    if (dst_start < 0 or dst_start + rows_n > cap_rows) return error.TensorShape;
    try fixed_ring.ensureShape(block, &.{ cap_rows, cols }, api.dtype(src), s);
    const cur = block.*.?;
    if (api.isStream(s) and api.engine.arenaActive() and !try api.engine.sole(cur)) return error.FixedBlocksHeld;
    const next = blk: {
        var up = api.empty();
        errdefer api.free(up);
        break :blk try tensor_pages.InPlace.adopt(cur, .ring).write(&up, src, &.{ dst_start, 0 }, &.{ dst_start + rows_n, cols }, s);
    };
    api.free(cur);
    block.* = next.array;
    try next.landed(s);
}

/// Journals one attention span's sparse picks (`rows` / `keep` starting at verify row `r0 + cut`) into
/// `req_.picks_rows[l]` (`[journal_cap, width]`), and on the final span (`is_last`) updates `last_picks`.
pub fn keepPicksSpan(env: KvEnv, req_: ReqMut, o: *Ops, l: usize, rows: Arr, keep: Arr, r0: c_int, cut: c_int, is_last: bool, journal: bool) !void {
    const t = api.getShape(rows)[0];
    const width = api.getShape(rows)[1];
    if (journal and t > 0) {
        const dst_start = r0 + cut;
        const cap = @max(env.journal_rows_cap, fwd.verify_rows_max);
        try writeFixedRowsAt(&req_.picks_rows[l][0], rows, dst_start, cap, width, env.s);
        try writeFixedRowsAt(&req_.picks_rows[l][1], keep, dst_start, cap, width, env.s);
        if (req_.picks_held[l] == 0) req_.picks_cut[l] = @intCast(dst_start);
        req_.picks_held[l] = @intCast(dst_start + t);
    }
    if (is_last) {
        const r = try o.contiguous(try o.reshape(try o.slice(rows, 0, t - 1, t), &.{width}));
        const k = try o.contiguous(try o.slice(keep, 0, t - 1, t));
        try setPicks(env.s, req_, l, r, k);
    }
}

/// Keeps the last of `rows` [T, width] and `keep` [T, width] as layer `l`'s `last_picks` (single-span).
pub fn keepPicks(env: KvEnv, req_: ReqMut, o: *Ops, l: usize, rows: Arr, keep: Arr, cut: c_int, journal: bool) !void {
    if (journal) req_.picks_held[l] = 0;
    try keepPicksSpan(env, req_, o, l, rows, keep, 0, cut, true, journal);
}

/// Layer `l`'s `last_picks` replaced by `r` and `k`.
pub fn setPicks(s: api.Stream, req_: ReqMut, l: usize, r: Arr, k: Arr) !void {
    if (req_.last_picks[l]) |old| {
        api.free(old.rows);
        api.free(old.keep);
    }
    req_.last_picks[l] = null;
    const pf = &req_.picks_fixed[l];
    try fixed_ring.writeFixed(&pf[0], r, api.getShape(r), s);
    try fixed_ring.writeFixed(&pf[1], k, api.getShape(k), s);
    var kept: [2]?Arr = .{ null, null };
    errdefer for (kept) |h| if (h) |a| {
        api.free(a);
    };
    for (&kept, pf) |*h, b| try shareInto(h, b);
    req_.last_picks[l] = .{ .rows = kept[0].?, .keep = kept[1].? };
}

/// The last row of the streams `hs` [T, hc, D] collapsed by the head's mix (`fwd.head`), as `last_hidden`.
pub fn keepHidden(env: KvEnv, req_: ReqMut, hs: Arr) !void {
    const c = env.config;
    var o: Ops = .{ .s = env.s };
    defer o.deinit();
    const t = api.getShape(hs)[0];
    if (env.journals(t)) {
        const cap = @max(env.journal_rows_cap, fwd.verify_rows_max);
        try fixed_ring.writeFixed(req_.rows_streams, hs, &.{ cap, @intCast(c.hc_mult), @intCast(c.dim) }, env.s);
        req_.journal_pos.* = req_.pos.*;
        req_.journal_rows.* = @intCast(t);
    }
    try keepHiddenRow(env, req_, &o, try o.slice(hs, 0, t - 1, t));
}

pub fn keepHiddenRow(env: KvEnv, req_: ReqMut, o: *Ops, row: Arr) !void {
    const c = env.config;
    const h = try o.contiguous(try fwd.head(o, row, env.head_mix, @intCast(c.hc_mult), c.hc_eps, c.eps));
    if (req_.last_hidden.*) |old| api.free(old);
    req_.last_hidden.* = null;
    try fixed_ring.writeFixed(req_.hidden_fixed, h, api.getShape(h), env.s);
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
    if (!api.engine.dryOn()) return error.Hy4DryStateNotDry;
    try shareInto(req_.last_hidden, req_.hidden_fixed.*);
    const thr: usize = @as(usize, env.config.indexer.group_topk) * env.config.indexer.group;
    if (req_.pos.* > thr) {
        for (0..env.config.layers) |l| if (env.layers[l].indexer != null) {
            var kept: [2]?Arr = .{ null, null };
            errdefer for (kept) |h| if (h) |a| {
                api.free(a);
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
        const sp = st.asSparseConst() orelse continue;
        if (sp.rows) |r| {
            if (!r.fitsBill(row_store.capBound(reach, rows_grow_div), env.s)) return true;
        }
        if (sp.pooled) |p| {
            if (p.cap > 0 and (reach / g == 0 or !p.fitsBill(row_store.capBound(reach / g, rows_grow_div), env.s))) return true;
        }
    }
    return false;
}

const FixedBuffers = struct {
    pub fn like(b: Arr, s: api.Stream) !Arr {
        return ring(api.getShape(b), api.dtype(b), s);
    }

    pub fn ring(shape: []const c_int, dtype: api.Dtype, s: api.Stream) !Arr {
        return (try tensor_pages.ringBuffer(shape, dtype, s)).array;
    }
};

/// Blocks for a copy of the small state (`c`, `k_pe`, `c_scales`, `open_buf`), each its state block's shape, where `blocks` lacks one.
fn smallBlocks(comptime Buffers: type, env: KvEnv, req_: ReqMut, blocks: *[max_layers][point_arrays]?Arr) !void {
    for (req_.state[0..env.config.layers], blocks[0..env.config.layers]) |*st, *slots| switch (st.*) {
        .empty => {},
        .sliding => |sl| inline for (.{ "c", "k_pe", "c_scales" }, .{ 0, 1, 2 }) |f, i| {
            if (@field(sl, f)) |b| if (slots[i] == null) {
                slots[i] = try Buffers.like(b, env.s);
            };
        },
        .sparse => |sp| if (sp.open_buf) |b| if (slots[4] == null) {
            slots[4] = try Buffers.like(b, env.s);
        },
    };
}

/// Reserves all layer stores, rings, point blocks, handover blocks, and mark blocks for `reach` rows.
/// Caller handles per-request logits blocks when bound and not parked.
pub fn reserveStoresAndBlocks(env: KvEnv, req_: ReqMut, reach: usize) !void {
    if (reach < req_.pos.*) return error.Hy4ReachBelowState;
    req_.reach.* = reach;
    // The state is its owner's, billed with the request, never the plan's: it passes a closed pool.
    const owned = api.engine.widePhase();
    defer owned.end();
    const c = env.config;
    const g: usize = c.indexer.group;
    const w: c_int = @intCast(c.window);
    const latent: c_int = @intCast(c.kv_lora);
    const rope: c_int = @intCast(c.rope_dim);
    const dense = req_.kv.*.scheme == .off;
    // A BF16 store has no groups: its width names none.
    const groups: c_int = if (dense) 0 else @divExact(latent, @as(c_int, @intCast(sym_i8_group_size)));
    for (req_.state[0..c.layers], 0..) |*st, l| {
        if (env.layers[l].indexer != null) {
            const sp = st.ensureSparse();
            if (sp.rows == null) sp.rows = row_store.Store.init(if (dense) &.{ .{ .cols = @intCast(latent), .dtype = .bfloat16 }, .{ .cols = @intCast(rope), .dtype = .bfloat16 } } else &.{
                .{ .cols = @intCast(latent), .dtype = .uint8 },
                .{ .cols = @intCast(groups), .dtype = .float16 },
                .{ .cols = @intCast(rope), .dtype = .bfloat16 },
            }, rows_grow_div);
            const r_rows = &sp.rows.?;
            if (r_rows.cap == 0 or r_rows.cap < reach or !r_rows.fitsBill(row_store.capBound(reach, rows_grow_div), env.s))
                try r_rows.reserveRows(reach, env.s);
            if (reach / g > 0) {
                if (sp.pooled == null) sp.pooled = row_store.Store.init(&.{.{ .cols = c.indexer.head_dim, .dtype = .float32 }}, rows_grow_div);
                const p_rows = &sp.pooled.?;
                const p_need = reach / g;
                if (p_rows.cap < p_need or !p_rows.fitsBill(row_store.capBound(p_need, rows_grow_div), env.s))
                    try p_rows.reserveRows(p_need, env.s);
            } else if (sp.pooled) |*p| {
                // A reach that closes no group holds no pooled keys, as its bill does.
                p.deinit();
                sp.pooled = null;
            }
            if (g > 1 and sp.open_buf == null) sp.open_buf = (try tensor_pages.ringBuffer(&.{ @intCast(g - 1), @intCast(c.indexer.head_dim) }, .float32, env.s)).array;
            continue;
        }
        const sl = st.ensureSliding();
        const ring = [_]struct { []const u8, c_int, api.Dtype }{
            .{ "c", latent, if (dense) .bfloat16 else .uint8 },
            .{ "c_scales", groups, .float16 },
            .{ "k_pe", rope, .bfloat16 },
        };
        inline for (.{ "c", "c_scales", "k_pe" }, 0..) |f, i| {
            if (@field(sl, f) == null and !(dense and i == 1)) @field(sl, f) = (try tensor_pages.ringBuffer(&.{ w, ring[i][1] }, ring[i][2], env.s)).array;
        }
    }
    try reserveFixed(FixedBuffers, env, req_);
}

/// Refill every hole left by parking while the caller's wide phase is still open.
pub fn reserveFixed(comptime Buffers: type, env: KvEnv, req_: ReqMut) !void {
    const c = env.config;
    const g: usize = c.indexer.group;
    for (req_.point_fixed) |*slot| try smallBlocks(Buffers, env, req_, slot);
    if (!env.keep_hidden) return;
    if (req_.hidden_fixed.* == null) req_.hidden_fixed.* = try Buffers.ring(&.{ 1, @intCast(c.dim) }, .float32, env.s);
    for (req_.point_hidden) |*h| if (h.* == null) {
        h.* = try Buffers.ring(&.{ 1, @intCast(c.dim) }, .float32, env.s);
    };
    // A selection past the threshold reads `group_topk` groups of `ratio` rows (`hy4_index.pick`): its picks' blocks.
    const width: c_int = @intCast(c.indexer.group_topk * g);
    for (req_.picks_fixed[0..c.layers], 0..) |*pf, l| if (env.layers[l].indexer != null) {
        if (pf[0] == null) pf[0] = try Buffers.ring(&.{width}, .uint32, env.s);
        if (pf[1] == null) pf[1] = try Buffers.ring(&.{ 1, width }, .bool_, env.s);
    };
    const jcap = @max(env.journal_rows_cap, fwd.verify_rows_max);
    if (req_.rows_streams.* == null) req_.rows_streams.* = try Buffers.ring(&.{ jcap, @intCast(c.hc_mult), @intCast(c.dim) }, .float32, env.s);
    for (0..c.layers) |l| if (env.layers[l].indexer != null) {
        if (req_.key_journal[l] == null) req_.key_journal[l] = try Buffers.ring(&.{ jcap, @intCast(c.indexer.head_dim) }, .float32, env.s);
        if (req_.picks_rows[l][0] == null) req_.picks_rows[l][0] = try Buffers.ring(&.{ jcap, width }, .uint32, env.s);
        if (req_.picks_rows[l][1] == null) req_.picks_rows[l][1] = try Buffers.ring(&.{ jcap, width }, .bool_, env.s);
    };
    // A drafting request's round marks the state before its verify (`mark`).
    try smallBlocks(Buffers, env, req_, req_.mark_fixed);
    if (req_.mark_hidden.* == null) req_.mark_hidden.* = try Buffers.ring(&.{ 1, @intCast(c.dim) }, .float32, env.s);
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

/// Records a live point at `pos` from per-layer small-state snapshots (`arrays[l][0..3]` sliding rings,
/// `arrays[l][4]` sparse open rows) and optional 1-row `hidden` handover (`hy4_macro.zig` interior points).
pub fn keepLivePointFrom(
    env: KvEnv,
    req_: ReqMut,
    pos: usize,
    arrays: []const [point_arrays]?Arr,
    hidden: ?Arr,
) !void {
    const n = env.config.layers;
    if (arrays.len != n) return error.Hy4PointMismatch;
    if (req_.live_points.items.len == live_point_cap) {
        const old = req_.live_points.orderedRemove(0);
        req_.releasePoint(&old);
    }
    try req_.live_points.ensureUnusedCapacity(req_.gpa orelse env.gpa, 1);
    const slot = try freeSlot(env, req_.asConst());
    req_.point_takes.* +%= 1;
    if (req_.point_takes.* == 0) req_.point_takes.* = 1;
    var p: Point = .{ .pos = pos, .slot = slot, .take = req_.point_takes.* };
    const g: c_int = @intCast(env.config.indexer.group);
    const blocks = &req_.point_fixed[slot];
    for (arrays, blocks[0..n], 0..) |row, *dst_slots, l| {
        if (env.layers[l].indexer != null) {
            if (row[4]) |open_arr| {
                const sh = api.getShape(open_arr);
                if (sh.len != 2 or g <= 1 or sh[0] < 0 or sh[0] > g - 1 or sh[1] < 0) return error.Hy4PointMismatch;
                if (sh[0] > 0) {
                    try fixed_ring.writeFixed(&dst_slots[4], open_arr, &.{ g - 1, sh[1] }, env.s);
                    p.open[l] = @intCast(sh[0]);
                    p.held[l] |= 1 << 4;
                }
            }
            continue;
        }
        for (0..3) |i| if (row[i]) |src| {
            try fixed_ring.writeFixed(&dst_slots[i], src, api.getShape(src), env.s);
            p.held[l] |= @as(u8, 1) << @intCast(i);
        };
    }
    if (hidden) |h| {
        try fixed_ring.writeFixed(&req_.point_hidden[slot], h, api.getShape(h), env.s);
        p.hidden = true;
    }
    req_.point_take[slot] = p.take;
    req_.live_points.appendAssumeCapacity(p);
}

/// Captures one layer's small state (`sl.c`/`k_pe`/`c_scales` for sliding; `sp.open` for sparse) as
/// owned copies so the layer's rings/open_buf remain sole across subsequent macro prefill sub-chunks.
pub fn captureLayerSmall(env: KvEnv, st: *const LayerState, out: *[point_arrays]?Arr) !void {
    out.* = @splat(null);
    errdefer {
        for (out) |*a| if (a.*) |x| {
            api.free(x);
            a.* = null;
        };
    }
    switch (st.*) {
        .empty => {},
        .sliding => |sl| inline for (.{ "c", "k_pe", "c_scales" }, .{ 0, 1, 2 }) |f, i| {
            out[i] = try copyOf(@field(sl, f), env.s);
        },
        .sparse => |sp| {
            out[4] = try copyOf(sp.open, env.s);
        },
    }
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
    for (0..point_slots) |i| {
        if (try pointAvailable(req_, i, env.config.layers)) return @intCast(i);
    }
    return error.Hy4PointsFull;
}

pub fn pointAvailable(req_: ReqConst, i: usize, layers: usize) !bool {
    if (req_.point_take[i] != 0) return false;
    for (req_.point_fixed[i][0..layers]) |blocks| for (blocks) |b| if (b) |x| {
        if (x.ctx != null and !try api.engine.sole(x)) return false;
    };
    if (req_.point_hidden[i]) |h| if (h.ctx != null and !try api.engine.sole(h)) return false;
    return true;
}

/// The small state copied into `blocks` and `hidden_block`, whole and in place: each sliding layer's ring, each sparse
/// layer's open block (its rows a count in `open`) and the handover. `held`: which of a layer's blocks hold a copy
/// (bit `i` for `point_fields[i]`). Whether the handover was copied.
pub fn copySmall(env: KvEnv, req_: ReqMut, blocks: *[max_layers][point_arrays]?Arr, hidden_block: *?Arr, held: *[max_layers]u8, open: *[max_layers]u8) !bool {
    return copySmallSpan(env, req_, blocks, hidden_block, held, open, 0, env.config.window);
}

/// A full window saves an independent point. A bounded mark needs only the slots the verify can overwrite.
pub fn copySmallSpan(env: KvEnv, req_: ReqMut, blocks: *[max_layers][point_arrays]?Arr, hidden_block: *?Arr, held: *[max_layers]u8, open: *[max_layers]u8, pos: usize, span: usize) !bool {
    const n = env.config.layers;
    const w: usize = env.config.window;
    for (req_.state[0..n], blocks[0..n], 0..) |*st, *slots, l| {
        if (env.layers[l].indexer != null) {
            const sp = st.asSparseConst() orelse continue;
            if (sp.open) |o| {
                open[l] = @intCast(api.getShape(o)[0]);
                // Only a tail past the boundary overwrites the old prefix in open_buf.
                if (span == w or saveOpen(open[l], span, env.config.indexer.group)) {
                    const b = sp.open_buf orelse return error.Hy4PointMismatch;
                    try fixed_ring.writeFixed(&slots[4], b, api.getShape(b), env.s);
                    held[l] |= 1 << 4;
                }
            }
            continue;
        }
        const sl = st.asSlidingConst() orelse continue;
        const planes = [3]?Arr{ sl.c, sl.k_pe, sl.c_scales };
        for (planes, 0..) |plane, i| if (plane) |src| {
            try fixed_ring.ensureShape(&slots[i], api.getShape(src), api.dtype(src), env.s);
            held[l] |= @as(u8, 1) << @intCast(i);
        };
        try copySpan(env.s, planes, .{ &slots[0], &slots[1], &slots[2] }, w, pos, span);
    }
    const h = req_.last_hidden.* orelse return false;
    try fixed_ring.writeFixed(hidden_block, h, api.getShape(h), env.s);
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
        for (0..3) |i| try shareInto(&row[i], src[i]);
        if (src[4]) |b| if (open > 0) {
            row[4] = try headRows(b, open, env.s);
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
        const sp = st.asSparseConst();
        if (p.pos > 0 and (sp == null or sp.?.rows == null or sp.?.rows.?.used < p.pos)) return error.Hy4PointMismatch;
        if (p.pos / g > 0 and (sp == null or sp.?.pooled == null or sp.?.pooled.?.used < p.pos / g)) return error.Hy4PointMismatch;
    };
    mutated.* = true;
    req_.version.* += 1;
    for (req_.state[0..n], p.arrays, 0..) |*st, row, l| {
        if (env.layers[l].indexer != null) {
            if (st.asSparse()) |sp| {
                if (sp.rows) |*r| try r.truncate(p.pos);
                if (sp.pooled) |*r| try r.truncate(p.pos / g);
            }
            if (p.ring_span and row[4] == null and p.open_rows != null and p.open_rows.?[l] > 0) {
                const sp = st.asSparse() orelse return error.Hy4PointMismatch;
                const prefix = try headRows(sp.open_buf orelse return error.Hy4PointMismatch, p.open_rows.?[l], env.s);
                if (sp.open) |old| api.free(old);
                sp.open = prefix;
            } else if (p.open_rows) |rows| try openBlockFrom(env.s, st, row[4], rows[l]) else try openFrom(env.config, env.s, st, row[4]);
            continue;
        }
        if (p.ring_span) {
            try restoreRing(env, req_, st, row, p.pos);
        } else {
            const sl = st.ensureSliding();
            // The point's rings written back over the state's own, in place: the point keeps its copy.
            inline for (.{ "c", "k_pe", "c_scales" }, 0..) |f, i| if (row[i]) |src| try fixed_ring.writeFixed(&@field(sl, f), src, api.getShape(src), env.s);
            sl.ring = @intCast(p.pos);
        }
    }
    req_.history.shrinkRetainingCapacity(p.pos);
    req_.pos.* = p.pos;
    req_.dropPicks();
    if (req_.last_hidden.*) |h| api.free(h);
    req_.last_hidden.* = null;
    if (p.hidden) |h| {
        try fixed_ring.writeFixed(req_.hidden_fixed, h, api.getShape(h), env.s);
        try shareInto(req_.last_hidden, req_.hidden_fixed.*);
    }
    var i: usize = 0;
    while (i < req_.live_points.items.len) {
        if (req_.live_points.items[i].pos > p.pos) {
            const q = req_.live_points.orderedRemove(i);
            req_.releasePoint(&q);
        } else i += 1;
    }
    // A prefix rewind replaces the old request's reach. Verify replay passes its full reserve.
    if (for_rows > 0) req_.reach.* = @min(req_.reach.*, for_rows);
    const keep = @max(for_rows, req_.reach.*);
    if (keep > 0 and !storesExceed(env, req_.asConst(), keep)) return;
    const owned = api.engine.widePhase();
    defer owned.end();
    const cap = api.engine.uncapped();
    defer api.engine.capped(cap);
    var trimmed = false;
    try trimStores(env, req_, keep, &trimmed);
}

/// Live points own fixed snapshots and offsets into the retained prefix, never the spare rows.
pub fn trimStores(env: KvEnv, req_: ReqMut, keep: usize, trimmed: *bool) !void {
    const pooled = keep / env.config.indexer.group;
    const rows_billed = if (keep > 0) row_store.capBound(keep, rows_grow_div) else 0;
    const pooled_billed = row_store.capBound(pooled, rows_grow_div);
    for (req_.state[0..env.config.layers]) |*st| {
        const sp = st.asSparse() orelse continue;
        if (sp.rows) |*rows| if (!rows.fitsBill(rows_billed, env.s)) {
            // Resize via `reserveRows` (async on Cooler) instead of `Store.trim`'s per-plane `mlx_array_eval`
            // so parking one seat never stalls active decoders on other seats; `parkState` drains once idle.
            if (keep > 0) try rows.reserveRows(keep, env.s) else try rows.trim(env.s);
            trimmed.* = true;
        };
        if (sp.pooled) |*rows| {
            if (pooled == 0) {
                if (rows.cap > 0) trimmed.* = true;
                rows.deinit();
                sp.pooled = null;
            } else if (!rows.fitsBill(pooled_billed, env.s)) {
                try rows.reserveRows(pooled, env.s);
                trimmed.* = true;
            }
        }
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
    for (req_.state[0..n], out) |*st, *row| switch (st.*) {
        .empty => {},
        .sliding => |sl| inline for (.{ "c", "k_pe", "c_scales" }, .{ 0, 1, 2 }) |f, i| {
            row[i] = try copyOf(@field(sl, f), env.s);
        },
        .sparse => |sp| {
            row[4] = try copyOf(sp.open, env.s);
        },
    };
}

/// A sparse layer's open group made `src`'s rows (or none), written into its open block in place.
pub fn openFrom(config: hy4_config.Config, s: api.Stream, st: *LayerState, src: ?Arr) !void {
    if (st.asSparse()) |sp| {
        if (sp.open) |o| api.free(o);
        sp.open = null;
    }
    const rows = src orelse return;
    if (rows.ctx == null) return error.Hy4PointMismatch;
    const sh = api.getShape(rows);
    const g: c_int = @intCast(config.indexer.group);
    if (sh.len != 2 or g <= 1 or sh[0] < 0 or sh[0] > g - 1 or sh[1] < 0) return error.Hy4PointMismatch;
    const sp = st.ensureSparse();
    try fixed_ring.writeFixed(&sp.open_buf, rows, &.{ g - 1, sh[1] }, s);
    if (sh[0] > 0) sp.open = try headRows(sp.open_buf.?, @intCast(sh[0]), s);
}

/// A sparse layer's open block made `src`, whole, its open group its first `rows` (none at 0), in place.
pub fn openBlockFrom(s: api.Stream, st: *LayerState, src: ?Arr, rows: usize) !void {
    if (st.asSparse()) |sp| {
        if (sp.open) |o| api.free(o);
        sp.open = null;
    }
    const block = src orelse return;
    if (block.ctx == null) return error.Hy4PointMismatch;
    const sh = api.getShape(block);
    if (sh.len != 2 or sh[0] < 0 or sh[1] < 0 or rows > @as(usize, @intCast(sh[0]))) return error.Hy4PointMismatch;
    const sp = st.ensureSparse();
    try fixed_ring.writeFixed(&sp.open_buf, block, sh, s);
    if (rows > 0) sp.open = try headRows(sp.open_buf.?, rows, s);
}

/// Views of each sparse layer's rows for positions `0..pos` into `out`'s rows' slots (`point_fields`): the latent
/// and rope rows and the pooled keys of the closed groups. The stores' rows below `pos` must be the point's own.
pub fn captureRows(env: KvEnv, req_: ReqConst, out: [][point_arrays]?Arr, pos: usize) !void {
    const g: usize = env.config.indexer.group;
    for (req_.state[0..env.config.layers], out) |*st, *row| {
        const sp = st.asSparseConst() orelse continue;
        if (sp.rows) |r| {
            if (r.used < pos) return error.Hy4PointMismatch;
            const keys = sparseKeys(req_.kv, st);
            if (pos > 0) inline for (.{ "c", "k_pe", "c_scales" }, 0..) |f, i| if (@field(keys, f)) |b| {
                row[i] = try headRows(b, pos, env.s);
            };
        }
        if (sp.pooled) |r| {
            if (r.used < pos / g) return error.Hy4PointMismatch;
            if (pos / g > 0) row[3] = try headRows(r.buf(0), pos / g, env.s);
        }
    }
}

/// The bytes of the state block that holds point array `field` (`point_fields`) of layer `l`, from its row `row` on,
/// for `t`'s rows: its dtype and columns the block's, its rows within the block (a ring or an open block whole).
pub fn restoreDest(env: KvEnv, req_: ReqMut, l: usize, field: usize, row: usize, dtype: api.Dtype, shape: []const c_int) ![]u8 {
    if (l >= env.config.layers or shape.len != 2) return error.Hy4PointMismatch;
    const st = &req_.state[l];
    const sparse = env.layers[l].indexer != null;
    const block: ?Arr = if (sparse) blk_sp: {
        const sp = st.asSparseConst() orelse break :blk_sp null;
        break :blk_sp switch (field) {
            0, 1, 2 => if (sp.rows != null) blk: {
                const keys = sparseKeys(req_.kv.*, st);
                break :blk switch (field) {
                    0 => keys.c,
                    1 => keys.k_pe,
                    else => keys.c_scales,
                };
            } else null,
            3 => if (sp.pooled) |p| p.buf(0) else null,
            4 => sp.open_buf,
            else => null,
        };
    } else blk_sl: {
        const sl = st.asSlidingConst() orelse break :blk_sl null;
        break :blk_sl switch (field) {
            0 => sl.c,
            1 => sl.k_pe,
            2 => sl.c_scales,
            else => null,
        };
    };
    const b = block orelse return error.Hy4PointMismatch;
    const bs = api.getShape(b);
    if (shape[0] < 0 or bs.len != 2 or bs[0] <= 0 or bs[1] != shape[1] or api.dtype(b) != dtype) return error.Hy4PointMismatch;
    const n: usize = @intCast(shape[0]);
    const cap: usize = @intCast(bs[0]);
    const whole = !sparse or field == 4;
    const end = std.math.add(usize, row, n) catch return error.Hy4PointMismatch;
    if ((whole and row != 0) or (!sparse and n != cap) or end > cap) return error.Hy4PointMismatch;
    const bytes = try api.engine.hostWritable(b);
    const row_bytes = bytes.len / cap;
    return bytes[row * row_bytes ..][0 .. n * row_bytes];
}

/// The state stands at the point `restoreDest` wrote, `pos` rows over the first `pos` of `ids`; `rows[l][i]`: the
/// rows written into point array `i` of layer `l`, which must be all the point holds at the state's width.
pub fn restoreEnd(env: KvEnv, req_: ReqMut, pos: usize, ids: []const u32, rows: []const [point_arrays]usize) !void {
    const n = env.config.layers;
    if (n > max_layers or ids.len < pos or rows.len != n) return error.Hy4PointMismatch;
    const g: usize = env.config.indexer.group;
    const scaled = req_.kv.*.scheme != .off;
    const w = env.config.window;

    // Pass 1: pure read-only validation of every layer, buffer, and bound before any mutation.
    for (req_.state[0..n], rows, 0..) |*st, got, l| {
        if (env.layers[l].indexer != null) {
            if (g == 0) return error.Hy4PointMismatch;
            const want = [point_arrays]usize{ pos, pos, if (scaled) pos else 0, pos / g, pos % g };
            if (!std.mem.eql(usize, &want, &got)) return error.Hy4PointMismatch;
            const sp = st.asSparseConst() orelse return error.Hy4PointMismatch;
            if (sp.rows == null or pos > sp.rows.?.cap) return error.Hy4PointMismatch;
            if (pos / g > 0 and (sp.pooled == null or pos / g > sp.pooled.?.cap)) return error.Hy4PointMismatch;
            if (pos % g > 0) {
                const ob = sp.open_buf orelse return error.Hy4PointMismatch;
                if (ob.ctx == null) return error.Hy4PointMismatch;
                const osh = api.getShape(ob);
                if (osh.len != 2 or osh[0] < 0 or pos % g > @as(usize, @intCast(osh[0]))) return error.Hy4PointMismatch;
            }
            continue;
        }
        const want = [point_arrays]usize{ w, w, if (scaled) w else 0, 0, 0 };
        if (!std.mem.eql(usize, &want, &got)) return error.Hy4PointMismatch;
        const sl = st.asSlidingConst() orelse return error.Hy4PointMismatch;
        if (sl.c == null or sl.c.?.ctx == null or sl.k_pe == null or sl.k_pe.?.ctx == null) return error.Hy4PointMismatch;
        if (scaled and (sl.c_scales == null or sl.c_scales.?.ctx == null)) return error.Hy4PointMismatch;
        if (pos > std.math.maxInt(@TypeOf(sl.ring))) return error.Hy4PointMismatch;
    }

    // Pass 2: fallible allocations (history capacity and open-group views) with rollback on error.
    const hist_gpa = req_.gpa orelse env.gpa;
    try req_.history.ensureUnusedCapacity(hist_gpa, pos);
    var next_open: [max_layers]?Arr = @splat(null);
    errdefer for (next_open[0..n]) |o| if (o) |a| api.free(a);
    for (req_.state[0..n], 0..) |*st, l| {
        if (env.layers[l].indexer != null and pos % g > 0) {
            next_open[l] = try headRows(st.sparse.open_buf.?, pos % g, env.s);
        }
    }

    // Pass 3: infallible commit.
    for (req_.state[0..n], 0..) |*st, l| {
        if (env.layers[l].indexer != null) {
            const sp = &st.sparse;
            sp.rows.?.used = pos;
            if (pos / g > 0) {
                sp.pooled.?.used = pos / g;
            } else if (sp.pooled) |*p| {
                p.used = 0;
            }
            if (sp.open) |o| api.free(o);
            sp.open = next_open[l];
            continue;
        }
        st.sliding.ring = @intCast(pos);
    }
    req_.pos.* = pos;
    for (ids[0..pos]) |id| req_.history.appendAssumeCapacity(env.historyId(id));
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
    if (keep < 1 or keep >= t or t > env.journalRowsCap() or t - keep >= env.config.window) return false;
    if (req_.journal_rows != t or req_.journal_pos != mk.pos or req_.history.len != req_.pos) return false;
    for (req_.state[0..env.config.layers], 0..) |*st, l| if (env.layers[l].indexer != null) {
        const sp = st.asSparseConst() orelse return false;
        const rows = sp.rows orelse return false;
        if (rows.used != req_.pos or (req_.pos / g > 0 and (sp.pooled == null or sp.pooled.?.used != req_.pos / g))) return false;
        if (@as(usize, mk.open[l]) != mk.pos % g or req_.key_journal[l] == null or req_.picks_held[l] > 0 and req_.picks_rows[l][0] == null) return false;
    };
    return true;
}

/// The state as a replay of the first `keep` rows past `mk` would leave it, without running them.
/// Caller handles `errdefer reset()` on error after check succeeds.
pub fn keepRows(env: KvEnv, req_: ReqMut, mk: *const Mark, keep: usize) !void {
    const owned = api.engine.widePhase();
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
    const sp = st.ensureSparse();
    const g: usize = env.config.indexer.group;
    const pk = mk.pos + keep;
    try sp.rows.?.truncate(pk);
    if (sp.pooled) |*r| try r.truncate(pk / g);
    const open0: usize = mk.open[l];
    const rows = pk % g;
    const same_group = pk / g == req_.pos.* / g;
    if (sp.open) |o| api.free(o);
    sp.open = null;
    if (rows == 0) return;
    if (!same_group) {
        const first = pk / g * g - (mk.pos - open0);
        var o: Ops = .{ .s = env.s };
        defer o.deinit();
        const suffix = try o.slice(req_.key_journal[l].?, 0, @intCast(first -| open0), @intCast(keep));
        const value = if (first < open0) blk: {
            // On exact closure the old prefix is still in place. Release its
            // view before writing the reconstructed group back to the owner.
            const prefix = try headRows(row[4] orelse sp.open_buf orelse return error.Hy4PointMismatch, open0, env.s);
            defer api.free(prefix);
            break :blk try o.own(try api.concat(&.{ prefix, suffix }, 0));
        } else suffix;
        try fixed_ring.writeFixed(&sp.open_buf, value, &.{ @as(c_int, @intCast(g)) - 1, api.getShape(value)[1] }, env.s);
    }
    sp.open = try headRows(sp.open_buf.?, rows, env.s);
}

/// The sliding ring's slots past `pk` written back from the mark's copy.
fn restoreRing(env: KvEnv, req_: ReqMut, st: *LayerState, row: [point_arrays]?Arr, pk: usize) !void {
    const sl = st.ensureSliding();
    try copySpan(env.s, row[0..3].*, .{ &sl.c, &sl.k_pe, &sl.c_scales }, env.config.window, pk, req_.pos.* - pk);
    sl.ring = @intCast(pk);
}

pub fn saveOpen(open: usize, span: usize, group: usize) bool {
    return open != 0 and open + span > group;
}

// keepSparse needs new keys only for a nonempty partial group before the last closure.
pub fn needsKeyJournal(open: usize, t: usize, group: usize) bool {
    return group > 1 and (open + t) / group * group > open + 1;
}

// Point order is codes, rope, scales. The kernel takes codes, scales, rope and wraps both rings.
noinline fn copySpan(s: api.Stream, srcs: [3]?Arr, dsts: [3]*?Arr, w: usize, pos: usize, span: usize) !void {
    if (span == 0) return;
    const count: c_int = @intCast(@min(w, span));
    fused: {
        if (comptime @import("build_options").host_tier) break :fused;
        var src: [3]Arr = undefined;
        var dst: [3]Arr = undefined;
        for ([_]usize{ 0, 2, 1 }, 0..) |i, j| {
            src[j] = srcs[i] orelse break :fused;
            dst[j] = dsts[i].* orelse break :fused;
            if (api.dtype(src[j]) != api.dtype(dst[j]) or !std.mem.eql(c_int, api.getShape(src[j]), api.getShape(dst[j]))) break :fused;
        }
        if (!hy4_latent.copyRingApplies(s, src[0], src[1], src[2], count) or api.getShape(src[0])[0] != w) break :fused;
        for (dst) |d| if (!try api.engine.sole(d)) break :fused;
        const slot: c_int = @intCast(pos % w);
        // Outside the forward arena, capture and restore need four host i32s for copyRing's offsets.
        const metadata = api.engine.widePhase();
        defer metadata.end();
        return hy4_latent.copyRing(s, src, dst, count, slot, slot, @intCast(w), @intCast(w));
    }
    for (srcs, dsts) |plane, dest| {
        const src = plane orelse continue;
        if (span == w) {
            try fixed_ring.writeFixed(dest, src, api.getShape(src), s);
            continue;
        }
        if (dest.* == null) continue;
        const cols = api.getShape(src)[1];
        var at = pos;
        const end = pos + span;
        while (at < end) {
            const slot: c_int = @intCast(at % w);
            const run: c_int = @intCast(@min(end - at, w - at % w));
            var o: Ops = .{ .s = s };
            defer o.deinit();
            const rows = try o.slice(src, 0, slot, slot + run);
            const next = blk: {
                var up = api.empty();
                errdefer api.free(up);
                break :blk try tensor_pages.InPlace.adopt(dest.*.?, .ring).write(&up, rows, &.{ slot, 0 }, &.{ slot + run, cols }, s);
            };
            api.free(dest.*.?);
            dest.* = next.array;
            try next.landed(s);
            at += @intCast(run);
        }
    }
}

/// Row keep-1's hidden state and picks as the drafter's handover, run through the one-row head as the replay's last
/// row is.
fn keepHandover(env: KvEnv, req_: ReqMut, keep: usize) !void {
    var o: Ops = .{ .s = env.s };
    defer o.deinit();
    if (req_.last_hidden.*) |h| api.free(h);
    req_.last_hidden.* = null;
    const c = env.config;
    const h = try o.contiguous(try fwd.head(&o, try o.slice(req_.rows_streams.*.?, 0, @intCast(keep - 1), @intCast(keep)), env.head_mix, @intCast(c.hc_mult), c.hc_eps, c.eps));
    try fixed_ring.writeFixed(req_.hidden_fixed, h, api.getShape(h), env.s);
    try shareInto(req_.last_hidden, req_.hidden_fixed.*);
    for (0..env.config.layers) |l| {
        if (env.layers[l].indexer == null) continue;
        if (req_.last_picks[l]) |old| {
            api.free(old.rows);
            api.free(old.keep);
        }
        req_.last_picks[l] = null;
        const cut: usize = req_.picks_cut[l];
        if (req_.picks_held[l] == 0 or keep - 1 < cut or keep - 1 >= req_.picks_held[l]) continue;
        const j: c_int = @intCast(keep - 1);
        const width = api.getShape(req_.picks_rows[l][0].?)[1];
        const last = try o.scalar(@floatFromInt(req_.pos.* - 1), .float32);
        const r = try o.contiguous(try o.cast(try o.binary(.min, try o.cast(try o.reshape(try o.slice(req_.picks_rows[l][0].?, 0, j, j + 1), &.{width}), .float32), last), .uint32));
        const k = try o.contiguous(try o.slice(req_.picks_rows[l][1].?, 0, j, j + 1));
        try setPicks(env.s, req_, l, r, k);
    }
}

/// Releases any store or ring buffer that is no longer solely owned before `restoreBegin` reserves anew.
pub fn dropSharedBlocks(layers_n: usize, req_: ReqMut) !void {
    for (req_.state[0..layers_n]) |*st| switch (st.*) {
        .empty => {},
        .sliding => |*sl| {
            inline for (.{ "c", "c_scales", "k_pe" }) |f| if (@field(sl, f)) |b| if (!try api.engine.sole(b)) {
                api.free(b);
                @field(sl, f) = null;
            };
        },
        .sparse => |*sp| {
            inline for (.{ "rows", "pooled" }) |f| if (@field(sp, f)) |*r| {
                for (r.bufs[0..r.n]) |b| if (b.array.ctx != null and !try api.engine.sole(b.array)) {
                    r.deinit();
                    break;
                };
            };
            if (sp.open_buf) |b| if (!try api.engine.sole(b)) {
                api.free(b);
                sp.open_buf = null;
            };
        },
    };
}

/// Installs `from` arrays into the already-reserved request state at `pos` (without modifying history).
pub fn fillRestoredArrays(env: KvEnv, req_: ReqMut, from: []const [point_arrays]?Arr, pos: usize) !void {
    const n = env.config.layers;
    for (req_.state[0..n], from, 0..) |*st, row, l| {
        if (env.layers[l].indexer != null) {
            const sp = st.ensureSparse();
            if (row[0]) |c| {
                const parts: []const Arr = if (row[2] != null) &.{ c, row[2].?, row[1].? } else &.{ c, row[1].? };
                try sp.rows.?.append(parts, env.s);
            }
            if (row[3]) |pooled| try sp.pooled.?.append(&.{pooled}, env.s);
            try openFrom(env.config, env.s, st, row[4]);
            continue;
        }
        const sl = st.ensureSliding();
        inline for (point_fields, 0..) |f, i| if (comptime i < 3) if (row[i]) |src| {
            try fixed_ring.writeFixed(&@field(sl, f), src, api.getShape(src), env.s);
        };
        sl.ring = @intCast(pos);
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
    for (req_.state[0..layers_n]) |*st| switch (st.*) {
        .empty => {},
        .sliding => |*sl| sl.ring = 0,
        .sparse => |*sp| {
            if (sp.rows) |*r| r.used = 0;
            if (sp.pooled) |*r| r.used = 0;
            if (sp.open) |o| api.free(o);
            sp.open = null;
        },
    };
    req_.history.clearRetainingCapacity();
    req_.pos.* = 0;
    req_.dropHidden();
    req_.dropPicks();
    req_.marked.* = false;
}

test "hy4_kv: LayerState tagged union separates sliding and sparse state and preserves point_fields order" {
    const testing = std.testing;
    comptime {
        std.debug.assert(@typeInfo(LayerState) == .@"union");
        std.debug.assert(@typeInfo(LayerState).@"union".field_names.len == 3);
        std.debug.assert(point_arrays == 5);
        std.debug.assert(std.mem.eql(u8, point_fields[0], "c"));
        std.debug.assert(std.mem.eql(u8, point_fields[1], "k_pe"));
        std.debug.assert(std.mem.eql(u8, point_fields[2], "c_scales"));
        std.debug.assert(std.mem.eql(u8, point_fields[3], "pooled"));
        std.debug.assert(std.mem.eql(u8, point_fields[4], "open"));
    }
    var st: LayerState = .empty;
    try testing.expect(st.asSliding() == null);
    try testing.expect(st.asSparse() == null);
    var out: [max_state_arrays]Arr = undefined;
    try testing.expectEqual(@as(usize, 0), stateArrays(&st, &out).len);

    const sl = st.ensureSliding();
    sl.ring = 7;
    try testing.expect(st.asSparse() == null);
    try testing.expectEqual(@as(c_int, 7), st.asSlidingConst().?.ring);
    freeLayer(&st);
    try testing.expect(st == .empty);

    const sp = st.ensureSparse();
    try testing.expect(sp.rows == null);
    try testing.expect(st.asSliding() == null);
    try testing.expect(st.asSparseConst() != null);
    freeLayer(&st);
    try testing.expect(st == .empty);
}

test "hy4_kv: 17..64-row multi-span keepPicksSpan, poolClosed, markSpan, and keepRows rollback across span, straddle, and group boundaries" {
    const testing = std.testing;
    const s = api.stream();
    if (!api.isStream(s) or !api.streamIsGpu(s)) return error.SkipZigTest;
    const wide = api.engine.widePhase();
    defer wide.end();

    const hc: usize = 2;
    const dim: usize = 4;
    const lat: usize = 16;
    const rope: usize = 4;
    const g: usize = 4;
    const group_topk: usize = 2;
    const width: usize = group_topk * g; // 8
    const win: usize = 128;
    const idx_d: usize = 4;

    var cfg: hy4_config.Config = .{};
    cfg.layers = 2; // layer 0 = sparse, layer 1 = sliding
    cfg.kinds[0] = .sparse;
    cfg.kinds[1] = .sliding;
    cfg.dim = dim;
    cfg.hc_mult = hc;
    cfg.hc_eps = 1e-6;
    cfg.eps = 1e-6;
    cfg.kv_lora = lat;
    cfg.rope_dim = rope;
    cfg.window = win;
    cfg.indexer = .{ .heads = 1, .head_dim = idx_d, .group = g, .group_topk = group_topk };

    // Identity pooling & head-mix weights so pooled keys and head collapse stay deterministic and finite.
    var eye_idx: [idx_d * idx_d]f32 = @splat(0);
    for (0..idx_d) |i| eye_idx[i * idx_d + i] = 1.0;
    const ones_idx: [idx_d]f32 = @splat(1.0);
    const zeros_ape: [g * idx_d]f32 = @splat(0.0);
    const w_kv = try api.newData(&eye_idx, &.{ idx_d, idx_d }, .float32);
    defer api.free(w_kv);
    const w_kg = try api.newData(&eye_idx, &.{ idx_d, idx_d }, .float32);
    defer api.free(w_kg);
    const w_ape = try api.newData(&zeros_ape, &.{ g, idx_d }, .float32);
    defer api.free(w_ape);
    const w_kn = try api.newData(&ones_idx, &.{idx_d}, .float32);
    defer api.free(w_kn);

    var layers: [max_layers]Layer = undefined;
    layers[0].indexer = .{
        .query = api.none,
        .head_weight = api.none,
        .token_key = api.none,
        .token_key_norm = api.none,
        .key_value = w_kv,
        .key_gate = w_kg,
        .ape = w_ape,
        .key_norm = w_kn,
    };
    layers[1].indexer = null;

    const zeros_fn: [hc * hc * dim]f32 = @splat(0.0);
    const zeros_base: [hc]f32 = @splat(0.0);
    const ones_scale: [hc]f32 = @splat(1.0);
    const mix_fn = try api.newData(&zeros_fn, &.{ hc, hc * dim }, .float32);
    defer api.free(mix_fn);
    const mix_base = try api.newData(&zeros_base, &.{hc}, .float32);
    defer api.free(mix_base);
    const mix_scale = try api.newData(&ones_scale, &.{hc}, .float32);
    defer api.free(mix_scale);

    const env: KvEnv = .{
        .gpa = testing.allocator,
        .config = cfg,
        .s = s,
        .layers = &layers,
        .head_mix = .{ .fn_ = mix_fn, .base = mix_base, .scale = mix_scale },
        .keep_hidden = true,
        .token_map = &.{},
        .journal_rows_cap = hy4_config.burst_verify_rows_max,
    };
    const ig: fwd.IndexerGeometry = .{ .heads = 1, .dim = idx_d, .rope = 2, .ratio = g, .group_topk = group_topk, .theta = 10000.0, .eps = 1e-6 };

    const Harness = struct {
        state: [max_layers]LayerState = @splat(.empty),
        history: std.ArrayList(u32) = .empty,
        pos: usize = 0,
        kv: kv_quant.KVQuantConfig = .dense,
        last_hidden: ?Arr = null,
        hidden_fixed: ?Arr = null,
        last_picks: [max_layers]?Picks = @splat(null),
        picks_fixed: [max_layers][2]?Arr = @splat(.{ null, null }),
        rows_streams: ?Arr = null,
        key_journal: [max_layers]?Arr = @splat(null),
        picks_rows: [max_layers][2]?Arr = @splat(.{ null, null }),
        picks_cut: [max_layers]u8 = @splat(0),
        picks_held: [max_layers]u8 = @splat(0),
        journal_pos: usize = 0,
        journal_rows: usize = 0,
        live_points: std.ArrayList(Point) = .empty,
        reach: usize = 0,
        version: u64 = 0,
        epoch: u64 = 1,
        mark_fixed: [max_layers][point_arrays]?Arr = @splat(@splat(null)),
        mark_hidden: ?Arr = null,
        marked: bool = false,
        point_fixed: [point_slots][max_layers][point_arrays]?Arr = @splat(@splat(@splat(null))),
        point_hidden: [point_slots]?Arr = @splat(null),
        point_take: [point_slots]u32 = @splat(0),
        point_takes: u32 = 0,

        fn reqMut(self: *@This()) ReqMut {
            return .{
                .gpa = testing.allocator,
                .state = &self.state,
                .history = &self.history,
                .pos = &self.pos,
                .kv = &self.kv,
                .last_hidden = &self.last_hidden,
                .hidden_fixed = &self.hidden_fixed,
                .last_picks = &self.last_picks,
                .picks_fixed = &self.picks_fixed,
                .rows_streams = &self.rows_streams,
                .key_journal = &self.key_journal,
                .picks_rows = &self.picks_rows,
                .picks_cut = &self.picks_cut,
                .picks_held = &self.picks_held,
                .journal_pos = &self.journal_pos,
                .journal_rows = &self.journal_rows,
                .live_points = &self.live_points,
                .reach = &self.reach,
                .version = &self.version,
                .epoch = &self.epoch,
                .mark_fixed = &self.mark_fixed,
                .mark_hidden = &self.mark_hidden,
                .marked = &self.marked,
                .point_fixed = &self.point_fixed,
                .point_hidden = &self.point_hidden,
                .point_take = &self.point_take,
                .point_takes = &self.point_takes,
            };
        }

        fn deinit(self: *@This()) void {
            for (&self.state) |*st| freeLayer(st);
            self.history.deinit(testing.allocator);
            self.live_points.deinit(testing.allocator);
            fixed_ring.freeOne(&self.last_hidden);
            fixed_ring.freeOne(&self.hidden_fixed);
            for (&self.last_picks) |*pk| if (pk.*) |p| {
                api.free(p.rows);
                api.free(p.keep);
                pk.* = null;
            };
            for (&self.picks_fixed) |*pf| fixed_ring.freeSlice(pf);
            fixed_ring.freeOne(&self.rows_streams);
            fixed_ring.freeSlice(&self.key_journal);
            for (&self.picks_rows) |*pr| fixed_ring.freeSlice(pr);
            freeArrays(&self.mark_fixed);
            fixed_ring.freeOne(&self.mark_hidden);
            for (&self.point_fixed) |*slot| freeArrays(slot);
            fixed_ring.freeSlice(&self.point_hidden);
        }
    };

    const runCase = struct {
        fn exec(
            env_in: KvEnv,
            ig_in: fwd.IndexerGeometry,
            w_idx: fwd.Indexer,
            p0: usize,
            verify_t: usize,
            span1_cut: usize,
            keep: usize,
        ) !void {
            var h: Harness = .{};
            defer h.deinit();
            const rm = h.reqMut();
            try reserveStoresAndBlocks(env_in, rm, p0 + verify_t + 8);

            // Seed pre-verify state `0..p0` with distinct row tags in sparse keys, sliding ring, and history.
            {
                var o: Ops = .{ .s = env_in.s };
                defer o.deinit();
                const c0 = try o.zeros(&.{ @intCast(p0), lat }, .bfloat16);
                const k0 = try o.zeros(&.{ @intCast(p0), rope }, .bfloat16);
                try appendLatent(h.kv, &o, &h.state[0], c0, k0);
                var pre_keys = try testing.allocator.alloc(f32, p0 * idx_d);
                defer testing.allocator.free(pre_keys);
                for (0..p0) |r| for (0..idx_d) |d| {
                    pre_keys[r * idx_d + d] = @floatFromInt(100 + r * 10 + d);
                };
                const pk_arr = try o.own(try api.newData(pre_keys.ptr, &.{ @intCast(p0), idx_d }, .float32));
                try poolClosed(&o, &h.state[0], pk_arr, w_idx, ig_in, null, env_in.journal_rows_cap);

                // Sliding layer 1: write distinct BF16 sentinel (`1.0`..`p0`) into ring slots `0..p0`.
                var sl_kpe = try testing.allocator.alloc(f32, p0 * rope);
                defer testing.allocator.free(sl_kpe);
                for (0..p0) |r| for (0..rope) |d| {
                    sl_kpe[r * rope + d] = @floatFromInt(r + 1);
                };
                const sl_kpe_bf = try o.cast(try o.own(try api.newData(sl_kpe.ptr, &.{ @intCast(p0), rope }, .float32)), .bfloat16);
                var fr0: SlidingRing = .{ .c = c0, .k_pe = sl_kpe_bf };
                try writeRing(env_in.s, win, &h.state[1], &fr0, 0, @intCast(p0));

                const pre_ids = try testing.allocator.alloc(u32, p0);
                defer testing.allocator.free(pre_ids);
                @memset(pre_ids, 1);
                try appendHistory(env_in, rm, pre_ids);
                h.pos = p0;
                const h_init = try o.zeros(&.{ 1, hc, dim }, .float32);
                try keepHidden(env_in, rm, h_init);
            }

            // Mark bounded span `verify_t` (up to 64 rows), then simulate a multi-span verify forward.
            var mk = try markSpan(env_in, rm, verify_t);
            defer dropMark(rm, &mk);

            h.picks_held = @splat(0);
            h.picks_cut = @splat(0);
            {
                var o: Ops = .{ .s = env_in.s };
                defer o.deinit();
                const cv = try o.zeros(&.{ @intCast(verify_t), lat }, .bfloat16);
                const kv_r = try o.zeros(&.{ @intCast(verify_t), rope }, .bfloat16);
                try appendLatent(h.kv, &o, &h.state[0], cv, kv_r);

                var ver_keys = try testing.allocator.alloc(f32, verify_t * idx_d);
                defer testing.allocator.free(ver_keys);
                for (0..verify_t) |r| for (0..idx_d) |d| {
                    ver_keys[r * idx_d + d] = @floatFromInt(100 + (p0 + r) * 10 + d);
                };
                const vk_arr = try o.own(try api.newData(ver_keys.ptr, &.{ @intCast(verify_t), idx_d }, .float32));
                try poolClosed(&o, &h.state[0], vk_arr, w_idx, ig_in, &h.key_journal[0], env_in.journal_rows_cap);

                // Sliding layer 1: overwrite ring slots `[p0 .. p0 + verify_t)` with distinct exact-BF16 verify markers (`100 + r`).
                var sl_v = try testing.allocator.alloc(f32, verify_t * rope);
                defer testing.allocator.free(sl_v);
                for (0..verify_t) |r| for (0..rope) |d| {
                    sl_v[r * rope + d] = @floatFromInt(100 + r);
                };
                const sl_v_bf = try o.cast(try o.own(try api.newData(sl_v.ptr, &.{ @intCast(verify_t), rope }, .float32)), .bfloat16);
                var frv: SlidingRing = .{ .c = cv, .k_pe = sl_v_bf };
                try writeRing(env_in.s, win, &h.state[1], &frv, @intCast(p0), @intCast(verify_t));

                // Multi-span sparse picks (`gathered_span = 32`): Span 1 = [span1_cut..32), Span 2 = [32..verify_t).
                const span1_end: usize = @min(32, verify_t);
                const span1_rows = span1_end - span1_cut;
                var p1_ids = try testing.allocator.alloc(u32, span1_rows * width);
                defer testing.allocator.free(p1_ids);
                var p1_keep = try testing.allocator.alloc(bool, span1_rows * width);
                defer testing.allocator.free(p1_keep);
                for (0..span1_rows) |ri| for (0..width) |wi| {
                    const row_idx = span1_cut + ri;
                    p1_ids[ri * width + wi] = @intCast(row_idx);
                    p1_keep[ri * width + wi] = ((row_idx + wi) % 2 == 0);
                };
                const r1_arr = try o.own(try api.newData(p1_ids.ptr, &.{ @intCast(span1_rows), width }, .uint32));
                const k1_arr = try o.own(try api.newData(p1_keep.ptr, &.{ @intCast(span1_rows), width }, .bool_));
                try keepPicksSpan(env_in, rm, &o, 0, r1_arr, k1_arr, 0, @intCast(span1_cut), verify_t <= 32, true);

                if (verify_t > 32) {
                    const span2_rows = verify_t - 32;
                    var p2_ids = try testing.allocator.alloc(u32, span2_rows * width);
                    defer testing.allocator.free(p2_ids);
                    var p2_keep = try testing.allocator.alloc(bool, span2_rows * width);
                    defer testing.allocator.free(p2_keep);
                    for (0..span2_rows) |ri| for (0..width) |wi| {
                        const row_idx = 32 + ri;
                        p2_ids[ri * width + wi] = @intCast(row_idx);
                        p2_keep[ri * width + wi] = ((row_idx + wi) % 2 == 0);
                    };
                    const r2_arr = try o.own(try api.newData(p2_ids.ptr, &.{ @intCast(span2_rows), width }, .uint32));
                    const k2_arr = try o.own(try api.newData(p2_keep.ptr, &.{ @intCast(span2_rows), width }, .bool_));
                    try keepPicksSpan(env_in, rm, &o, 0, r2_arr, k2_arr, 32, 0, true, true);
                }

                // Hidden streams: row `r` filled with `(r + 1)` so `keepHandover` collapses to exact row `keep - 1`.
                var hs_data = try testing.allocator.alloc(f32, verify_t * hc * dim);
                defer testing.allocator.free(hs_data);
                for (0..verify_t) |r| for (0..hc * dim) |c_i| {
                    hs_data[r * hc * dim + c_i] = @floatFromInt(r + 1);
                };
                const hs_arr = try o.own(try api.newData(hs_data.ptr, &.{ @intCast(verify_t), hc, dim }, .float32));
                try keepHidden(env_in, rm, hs_arr);

                const ver_ids = try testing.allocator.alloc(u32, verify_t);
                defer testing.allocator.free(ver_ids);
                @memset(ver_ids, 2);
                try appendHistory(env_in, rm, ver_ids);
                h.pos = p0 + verify_t;
            }

            try testing.expectEqual(@as(u8, @intCast(span1_cut)), h.picks_cut[0]);
            try testing.expectEqual(@as(u8, @intCast(verify_t)), h.picks_held[0]);
            try testing.expect(keepRowsApplies(env_in, rm.asConst(), &mk, keep));
            try testing.expect(!keepRowsApplies(env_in, rm.asConst(), &mk, 0));
            try testing.expect(!keepRowsApplies(env_in, rm.asConst(), &mk, verify_t));

            // Execute O(1) rollback to `keep`.
            try keepRows(env_in, rm, &mk, keep);

            const pk = p0 + keep;
            try testing.expectEqual(pk, h.pos);
            try testing.expectEqual(pk, h.history.items.len);
            try testing.expectEqual(pk, h.state[0].sparse.rows.?.used);
            try testing.expectEqual(pk / g, h.state[0].sparse.pooled.?.used);

            // Verify reconstructed open group rows match exact logical positions `[pk - pk%g .. pk)`.
            const open_rem = pk % g;
            if (open_rem == 0) {
                try testing.expect(h.state[0].sparse.open == null);
            } else {
                const open_arr = h.state[0].sparse.open orelse return error.TestUnexpectedResult;
                try api.eval(open_arr);
                const got_open = try api.hostResult(f32, open_arr, null);
                try testing.expectEqual(open_rem * idx_d, got_open.len);
                const grp_start = pk - open_rem;
                for (0..open_rem) |r| for (0..idx_d) |d| {
                    const want: f32 = @floatFromInt(100 + (grp_start + r) * 10 + d);
                    try testing.expectApproxEqAbs(want, got_open[r * idx_d + d], 1e-4);
                };
            }

            // Verify handover picks for row `keep - 1` across span & straddle boundaries.
            if (keep - 1 < span1_cut) {
                try testing.expect(h.last_picks[0] == null);
            } else {
                const lp = h.last_picks[0] orelse return error.TestUnexpectedResult;
                try api.evalAll(&.{ lp.rows, lp.keep });
                const got_r = try api.hostResult(u32, lp.rows, null);
                const got_k = try api.hostResult(bool, lp.keep, null);
                try testing.expectEqual(width, got_r.len);
                try testing.expectEqual(width, got_k.len);
                const expect_id: u32 = @intCast(@min(keep - 1, pk - 1));
                for (0..width) |wi| {
                    try testing.expectEqual(expect_id, got_r[wi]);
                    try testing.expectEqual(((keep - 1 + wi) % 2 == 0), got_k[wi]);
                }
            }

            // Verify sliding ring slots `[p0 .. pk)` retain verify values (`100 + r`) and `[pk .. p0 + verify_t)`
            // restored cleanly to pre-verify values (0 for unwritten slots past p0, `slot+1` if wrapped).
            try testing.expectEqual(@as(c_int, @intCast(pk)), h.state[1].sliding.ring);
            {
                var o: Ops = .{ .s = env_in.s };
                defer o.deinit();
                const kpe_f32 = try o.cast(h.state[1].sliding.k_pe.?, .float32);
                try api.eval(kpe_f32);
                const got_sl = try api.hostResult(f32, kpe_f32, null);
                // Check first accepted verify row (`p0`) and last accepted verify row (`pk - 1`).
                const acc_first_slot = p0 % win;
                const acc_last_slot = (pk - 1) % win;
                try testing.expectApproxEqAbs(@as(f32, 100.0), got_sl[acc_first_slot * rope], 1e-4);
                try testing.expectApproxEqAbs(@as(f32, @floatFromInt(100 + keep - 1)), got_sl[acc_last_slot * rope], 1e-4);
                // Check rejected verify rows `[pk .. p0 + verify_t)` were restored to pre-verify value (0.0 for p0+verify_t < win).
                const rej_slot = pk % win;
                try testing.expectApproxEqAbs(@as(f32, 0.0), got_sl[rej_slot * rope], 1e-4);
            }
        }
    }.exec;

    // Case A: 64-row multi-span (32 + 32) from p0=17 (open0=1): test keep=1 (first<open0 prefix+suffix),
    // keep=3 (exact group closure), keep=32 (span-1 end), keep=33 (span-2 start!), keep=63 (same_group=true).
    for ([_]usize{ 1, 3, 32, 33, 63 }) |keep| {
        try runCase(env, ig, layers[0].indexer.?, 17, 64, 0, keep);
    }
    // Case B: 40-row straddled multi-span (Span 1 cut=10 -> [10..32], Span 2 -> [32..40]):
    // keep=10 (< cut -> null last_picks), keep=11 (== cut -> Span 1 row 0), keep=33 (Span 2 row 0).
    for ([_]usize{ 10, 11, 33 }) |keep| {
        try runCase(env, ig, layers[0].indexer.?, 18, 40, 10, keep);
    }

    // Case C: writeFixedRowsAt rejects OOB dst_start + rows_n > cap_rows.
    {
        var blk: ?Arr = null;
        defer fixed_ring.freeOne(&blk);
        const src = try api.zeros(&.{ 10, width }, .uint32);
        defer api.free(src);
        try @import("../test_expect.zig").expectError(error.TensorShape, writeFixedRowsAt(&blk, src, 60, 64, width, s));
    }
}
