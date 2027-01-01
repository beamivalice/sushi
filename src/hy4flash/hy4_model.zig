//! Hy4-Flash's model coordinator: `Model` and `Request` lifecycle, seats/lending, single-stream forward pass,
//! and layer-front orchestration delegating downward to the acyclic leaves `hy4_weights.zig`, `hy4_kv.zig`,
//! and `hy4_moe.zig`.
//!
//! Tier-2 coordinator of the `src/hy4flash/` model split: imports Tier-0 (`hy4_weights`) and Tier-1 (`hy4_kv`,
//! `hy4_moe`) leaves; never imports Tier-3 orchestrators (`hy4_joined`, `hy4_warm`), `hy4_dfly`, or other
//! architecture folders.
const std = @import("std");
const plan = @import("../tensor/plan/plan_api.zig");
const fixed_ring = @import("../tensor/plan/plan_host.zig").fixed_ring;
const api = @import("../tensor/api.zig");
const log = @import("../log.zig");
const pool_class = @import("../tensor/pool_class.zig");
const ssm_cache = @import("../ssm_cache.zig");
const model_weights = @import("../model_weights.zig");
const engram_mod = @import("../engram_types.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const tensor_pages = @import("../tensor_pages.zig");
const expert_stream = @import("../expert_stream_types.zig");
const kv_quant = @import("../kv_quant.zig");
const row_store = @import("../row_store.zig");
const arch_seats = @import("../arch/prefix_controller.zig");
const fwd = @import("hy4_forward_call.zig").fwd;
const hy4_config = @import("hy4_config.zig");
const hy4_latent = @import("hy4_forward_call.zig").latent;
const hy4_attn = @import("hy4_forward_call.zig").attn;
const hy4_chain = @import("hy4_forward_call.zig").chain;
const hy4_front = @import("hy4_forward_call.zig").front;
const hy4_stq = @import("hy4_forward_call.zig").stq;
const hy4_weights = @import("hy4_forward_call.zig").weights;
const hy4_kv = @import("hy4_kv.zig");
const hy4_moe = @import("hy4_forward_call.zig").moe;
const trellis = @import("sushi_trellis");
const tp_mod = @import("../tp_types.zig");
const tp_kit = @import("../arch/tp_kit.zig");

const Flight = tp_mod.flight.AsyncFlight(Ops);

const PendingFfnMeta = struct {
    mid: Arr = api.none,
    post: Arr = api.none,
    norm_w: Arr = api.none,
    norm_eps: f32 = 0,
    next: ?fwd.NextMix = null,

    pub fn deinit(self: *PendingFfnMeta) void {
        if (self.mid.ctx != null) {
            api.free(self.mid);
            self.mid = api.none;
        }
        if (self.post.ctx != null) {
            api.free(self.post);
            self.post = api.none;
        }
    }
};

const PendingFfn = tp_mod.flight.PendingFlight(Ops, PendingFfnMeta);

/// Constant TP wide-prefill host-ring reclaim interval in layers.
/// Strictly monotonic in `rows` (zero sawtooth across sub-chunk widths, so `hy4_plan.regionAt`
/// always bounds every `r <= chunk` without `WideFull`), dividing 42 layers into 6 balanced
/// 7-layer segments (5 reclaims instead of 20; ~336 MiB/replica at T=4096, ~378 MiB at T=4616).
pub const tp_reclaim_stride: usize = 7;

/// Computes reusable off-arena Metal free-pool keep cap for wide Hy4.1-Flash prefill via
/// `tp_kit.poolKeepForPrefill` so dead one-shot buffers are evicted without thrashing layer scratch.
pub fn prefillPoolKeepBytesFor(
    base_keep: u64,
    total_rows: usize,
    c: hy4_config.Config,
    two_mb: bool,
    pool_limit: ?u64,
) u64 {
    const row_bytes: u64 = @as(u64, c.dim) * 24 +
        @as(u64, c.top_k) * (@as(u64, c.kv_lora) * 12 + @as(u64, c.moe_inter) * 4);
    const max_keep: u64 = if (two_mb) (4096 << 20) else (3072 << 20);
    return tp_kit.poolKeepForPrefill(.{
        .base_keep = base_keep,
        .total_rows = total_rows,
        .row_bytes = row_bytes,
        .extra_bytes = 64 << 20,
        .max_keep = max_keep,
        .two_mb = two_mb,
        .pool_limit = pool_limit,
    });
}

const Arr = api.Arr;
const max_layers = hy4_config.max_layers;
const none: Arr = .{ .ctx = null };
const Layer = hy4_weights.Layer;
const EngramW = hy4_weights.EngramW;
const LayerState = hy4_kv.LayerState;
const SlidingRing = hy4_kv.SlidingRing;
const Picks = hy4_kv.Picks;
const Point = hy4_kv.Point;
const Mark = hy4_kv.Mark;
const Back = hy4_kv.Back;
const Pinned = hy4_moe.Pinned;
const StreamScratch = hy4_moe.StreamScratch;

/// Rows of a chunk one attention span takes: a span's scores and gathered rows are freed before the next.
pub const attn_span: c_int = 256;
/// Rows a span takes where each row gathers its own recalled keys (a sparse layer past its selection threshold):
/// 2,048 latent rows a row on the release, widened, so a narrower span.
pub const gathered_span: c_int = 32;
/// The widest chunk a forward takes, in spans at the gathered span.
const max_spans = hy4_config.widest_chunk / gathered_span;

pub const Verify = struct { mark: ?Mark = null, ids: [hy4_config.burst_verify_rows_max]u32, n: usize };

pub const Request = struct {
    gpa: ?std.mem.Allocator = null,
    model: ?*Model = null,
    state: [max_layers]LayerState = @splat(.empty),
    history: std.ArrayList(u32) = .empty,
    pos: usize = 0,
    /// Borrowed from the slot, not the KV state: survives cold reset and stays with the slot across seat swaps.
    mrope_ctx: ?@import("../mrope.zig").PositionContext = null,
    mrope_table: ?Arr = null,
    kv: kv_quant.KVQuantConfig = .engine_default,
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
    /// Joined ticks have no ForwardCtx. Keep their admission bound separate from allocated reach.
    end_bound: usize = 0,
    version: u64 = 0,
    epoch: u64 = 0,
    mark_fixed: [max_layers][hy4_kv.point_arrays]?Arr = @splat(@splat(null)),
    mark_hidden: ?Arr = null,
    marked: bool = false,
    point_fixed: [hy4_kv.point_slots][max_layers][hy4_kv.point_arrays]?Arr = @splat(@splat(@splat(null))),
    point_hidden: [hy4_kv.point_slots]?Arr = @splat(null),
    point_take: [hy4_kv.point_slots]u32 = @splat(0),
    point_takes: u32 = 0,
    rows_base: usize = 0,
    pending_turn: arch_seats.Turn = .{},
    verify: ?Verify = null,
    logits_fixed: [2]?Arr = .{ null, null },
    logits_turn: u1 = 0,
    /// The seat whose conversation it runs, or parks (`Model.seats`); null for a request no seat was free for and for
    /// the model's own.
    seat: ?u8 = null,
    /// True once rank 0 has broadcast a TP leader RPC referencing `@intFromPtr(self)`.
    tp_led: bool = false,

    pub fn init(gpa: std.mem.Allocator, _: usize) !Request {
        return .{ .gpa = gpa };
    }

    pub fn ensureMropeTable(self: *Request) !void {
        const ctx = self.mrope_ctx orelse return;
        if (self.mrope_table != null) return;
        if (ctx.total == 0 or ctx.total > std.math.maxInt(c_int) or ctx.pos.len != 3 * ctx.total) return error.InvalidHy4Input;
        // Billed request state, like the KV stores; never allocate inside the forward arena.
        const owned = api.engine.widePhase();
        defer owned.end();
        self.mrope_table = try api.newData(ctx.pos.ptr, &.{ 3, @intCast(ctx.total) }, .int32);
    }

    pub fn clearMrope(self: *Request) void {
        if (self.mrope_table) |a| api.free(a);
        self.mrope_table = null;
        self.mrope_ctx = null;
    }

    fn swapMrope(self: *Request, other: *Request) void {
        std.mem.swap(@TypeOf(self.mrope_ctx), &self.mrope_ctx, &other.mrope_ctx);
        std.mem.swap(?Arr, &self.mrope_table, &other.mrope_table);
    }

    pub fn rotary(self: *const Request) @import("hy4_forward_types.zig").Rotary {
        return .{ .table = self.mrope_table, .delta = if (self.mrope_ctx) |ctx| ctx.delta else 0 };
    }

    pub fn ropePosition(self: *const Request, physical: usize) c_int {
        return if (self.mrope_ctx) |ctx| ctx.axisPosition(0, physical) else @intCast(physical);
    }

    pub fn kvMut(self: *Request) hy4_kv.ReqMut {
        return .{
            .gpa = self.gpa,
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

    pub fn kvConst(self: *const Request) hy4_kv.ReqConst {
        return .{
            .state = &self.state,
            .history = self.history.items,
            .pos = self.pos,
            .kv = self.kv,
            .rows_streams = self.rows_streams,
            .key_journal = &self.key_journal,
            .picks_rows = &self.picks_rows,
            .picks_held = &self.picks_held,
            .journal_pos = self.journal_pos,
            .journal_rows = self.journal_rows,
            .marked = self.marked,
            .epoch = self.epoch,
            .point_fixed = &self.point_fixed,
            .point_hidden = &self.point_hidden,
            .point_take = &self.point_take,
        };
    }

    pub fn needsReserve(self: *const Request, need: usize) bool {
        return self.needsReserveFor(self.model orelse return true, need);
    }

    fn smallBlocksMissing(blocks: *const [max_layers][hy4_kv.point_arrays]?Arr, m: *const Model, scaled: bool) bool {
        const g = m.config.indexer.group;
        for (blocks[0..m.config.layers], 0..) |slots, l| {
            if (m.layers[l].indexer != null) {
                if (g > 1 and slots[4] == null) return true;
            } else {
                if (slots[0] == null or slots[1] == null or (scaled and slots[2] == null)) return true;
            }
        }
        return false;
    }

    fn needsReserveFor(self: *const Request, m: *const Model, need: usize) bool {
        const g = m.config.indexer.group;
        const scaled = self.kv.scheme != .off;
        if (m.keep_hidden) {
            if (self.hidden_fixed == null or self.rows_streams == null or self.mark_hidden == null) return true;
            for (self.point_hidden) |h| if (h == null) return true;
            if (smallBlocksMissing(&self.mark_fixed, m, scaled)) return true;
        }
        for (self.state[0..m.config.layers], 0..) |*st, l| {
            if (m.layers[l].indexer != null) {
                const sp = st.asSparseConst() orelse return true;
                if (sp.rows == null or sp.rows.?.cap < need or (g > 1 and sp.open_buf == null)) return true;
                if (need / g > 0 and (sp.pooled == null or sp.pooled.?.cap < need / g)) return true;
                if (m.keep_hidden) {
                    if (self.key_journal[l] == null) return true;
                    for (0..2) |i| if (self.picks_fixed[l][i] == null or self.picks_rows[l][i] == null) return true;
                }
            } else {
                const sl = st.asSlidingConst() orelse return true;
                if (sl.c == null or sl.k_pe == null or (scaled and sl.c_scales == null)) return true;
            }
        }
        for (&self.point_fixed) |*slot| if (smallBlocksMissing(slot, m, scaled)) return true;
        return false;
    }

    pub fn reserveGoal(self: *const Request, m: *const Model, add_rows: usize, end_bound: usize) usize {
        const cap = hy4_kv.minSparseRowCap(self.kvConst(), m.config.layers, &m.layers);
        const goal = hy4_kv.incrementalReserveGoal(self.pos, add_rows, end_bound, cap);
        // When triggered only by a missing fixed block on an already-sized store, avoid shrinking it.
        if (self.reach > goal and cap >= self.reach and (end_bound == 0 or self.reach <= end_bound)) return self.reach;
        return goal;
    }

    pub fn deinit(self: *Request) void {
        if (self.tp_led) {
            self.tp_led = false;
            @import("../tp_types.zig").leader.dropReq(@import("../tp_types.zig").TpReqId.fromPtr(self));
        }
        self.clearMrope();
        // A request that goes while it holds a seat leaves the conversation there; a seat's own parked request holds
        // none (a flush lends it, which leaves `model` set).
        if (self.seat) |i| if (self.model) |m| if (i < m.seats.len and m.seats[i].holder == self) m.parkSeat(self);
        self.reset();
        if (self.gpa) |gpa| {
            self.history.deinit(gpa);
            self.live_points.deinit(gpa);
        }
        if (self.model) |m| {
            if (m.bound == self) m.bound = null;
        }
        self.model = null;
    }

    pub fn reset(self: *Request) void {
        self.verify = null;
        self.version += 1;
        self.epoch += 1;
        self.dropLive();
        for (&self.state) |*st| hy4_kv.freeLayer(st);
        arch_seats.clearSeatTokens(&self.history, self.gpa);
        self.pos = 0;
        self.reach = 0;
        self.end_bound = 0;
        self.rows_base = 0;
        if (self.last_hidden) |h| api.free(h);
        self.last_hidden = null;
        if (self.hidden_fixed) |h| api.free(h);
        self.hidden_fixed = null;
        self.marked = false;
        self.point_take = @splat(0);
        _ = self.releaseWorkspace(null);
        self.freeLogits();
        if (self.model) |m| {
            if (m.bound == self) m.bound = null;
        }
    }

    /// A reset drops all owners. A parked request can still back live points and shared checkpoints.
    fn releaseWorkspace(self: *Request, parked_layers: ?usize) bool {
        std.debug.assert(self.verify == null and !self.marked);
        var freed = false;
        for (self.last_picks) |pk| if (pk != null) {
            freed = true;
            break;
        };
        self.dropPicks();
        for (&self.picks_fixed, &self.picks_rows, &self.key_journal) |*fixed, *rows, *journal| {
            for (fixed) |*b| releaseOwner(b, &freed);
            for (rows) |*b| releaseOwner(b, &freed);
            releaseOwner(journal, &freed);
        }
        releaseOwner(&self.rows_streams, &freed);
        for (&self.mark_fixed) |*row| for (row) |*b| releaseOwner(b, &freed);
        releaseOwner(&self.mark_hidden, &freed);
        for (&self.point_fixed, &self.point_hidden, 0..) |*slot, *hidden, i| {
            if (parked_layers) |layers| {
                if (!(hy4_kv.pointAvailable(self.kvConst(), i, layers) catch false)) continue;
            }
            for (slot) |*row| for (row) |*b| releaseOwner(b, &freed);
            releaseOwner(hidden, &freed);
        }
        return freed;
    }

    fn releaseOwner(owner: *?Arr, freed: *bool) void {
        const a = owner.* orelse return;
        api.free(a);
        owner.* = null;
        freed.* = true;
    }

    pub fn freeLogits(self: *Request) void {
        for (&self.logits_fixed) |*b| if (b.*) |a| {
            api.free(a);
            b.* = null;
        };
        self.logits_turn = 0;
    }

    pub fn position(self: *const Request) usize {
        return self.pos;
    }

    pub fn countHeld(self: *const Request, gpa: std.mem.Allocator, seen: *std.AutoHashMapUnmanaged(usize, void), bytes: *u64, layers: usize) !void {
        const helper = struct {
            fn take(g: std.mem.Allocator, s: *std.AutoHashMapUnmanaged(usize, void), total: *u64, a: Arr) !void {
                if (a.ctx == null) return;
                const store = if (api.engine.isOurs(a)) api.engine.storeKey(a) else @intFromPtr(a.ctx);
                const fresh = !(try s.getOrPut(g, store)).found_existing;
                if (fresh) total.* +|= pool_class.poolBytes(@intCast(ssm_cache.arrayBytes(a)));
            }
            fn addPoint(g: std.mem.Allocator, s: *std.AutoHashMapUnmanaged(usize, void), total: *u64, arrays: []const [hy4_kv.point_arrays]?Arr) !void {
                for (arrays) |row| for (row) |maybe| if (maybe) |a| try take(g, s, total, a);
            }
        };
        var arrays: [hy4_kv.max_state_arrays]Arr = undefined;
        for (self.state[0..layers]) |*st| for (hy4_kv.stateArrays(st, &arrays)) |a| try helper.take(gpa, seen, bytes, a);
        if (self.mrope_table) |a| try helper.take(gpa, seen, bytes, a);
        if (self.last_hidden) |h| try helper.take(gpa, seen, bytes, h);
        if (self.hidden_fixed) |h| try helper.take(gpa, seen, bytes, h);
        for (self.last_picks[0..layers]) |pk| if (pk) |p| {
            try helper.take(gpa, seen, bytes, p.rows);
            try helper.take(gpa, seen, bytes, p.keep);
        };
        for (self.picks_fixed[0..layers]) |pf| for (pf) |b| if (b) |a| try helper.take(gpa, seen, bytes, a);
        for (self.picks_rows[0..layers]) |pf| for (pf) |b| if (b) |a| try helper.take(gpa, seen, bytes, a);
        for (self.key_journal[0..layers]) |b| if (b) |a| try helper.take(gpa, seen, bytes, a);
        if (self.rows_streams) |h| try helper.take(gpa, seen, bytes, h);
        try helper.addPoint(gpa, seen, bytes, self.mark_fixed[0..layers]);
        if (self.mark_hidden) |h| try helper.take(gpa, seen, bytes, h);
        for (self.logits_fixed) |b| if (b) |a| try helper.take(gpa, seen, bytes, a);
        for (&self.point_fixed, self.point_hidden) |*slot, hidden| {
            try helper.addPoint(gpa, seen, bytes, slot[0..layers]);
            if (hidden) |h| try helper.take(gpa, seen, bytes, h);
        }
    }

    pub fn residentBytes(self: *const Request) u64 {
        const gpa = self.gpa orelse return 0;
        const layers: usize = if (self.model) |m| m.config.layers else max_layers;
        var seen: std.AutoHashMapUnmanaged(usize, void) = .empty;
        defer seen.deinit(gpa);
        var bytes: u64 = 0;
        self.countHeld(gpa, &seen, &bytes, layers) catch |err| log.err("[hy4-prefix] the request's held bytes are short: {s}\n", .{@errorName(err)});
        return bytes;
    }

    pub fn dropHidden(self: *Request) void {
        if (self.last_hidden) |h| api.free(h);
        self.last_hidden = null;
    }

    pub fn dropPicks(self: *Request) void {
        self.picks_held = @splat(0);
        self.journal_rows = 0;
        for (&self.last_picks) |*pk| if (pk.*) |p| {
            api.free(p.rows);
            api.free(p.keep);
            pk.* = null;
        };
    }

    pub fn dropLive(self: *Request) void {
        for (self.live_points.items) |*p| self.releasePoint(p);
        self.live_points.clearRetainingCapacity();
    }

    pub fn releasePoint(self: *Request, p: *const Point) void {
        if (self.point_take[p.slot] == p.take) self.point_take[p.slot] = 0;
    }

    pub fn holdsPoint(self: *const Request, p: *const Point) bool {
        return self.point_take[p.slot] == p.take;
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    config: hy4_config.Config,
    s: api.Stream,
    layers: [max_layers]Layer = undefined,
    /// The embedding [vocab, D] (BF16), or `none` when an STQ pack stores it as a trellis bank, read by 128-id block
    /// (`embed_gpu`, or `embed_gather` off the GPU).
    embed: Arr,
    embed_gather: ?hy4_stq.EmbedGather = null,
    /// A trellis embedding read on the GPU from its bank (`sushi_trellis.stq_embed`), where the trellis decode kernel runs.
    embed_gpu: ?trellis.stq_embed.Gather = null,
    /// The head [vocab, D] (BF16, widened per block for the f32 readout), or `none` when it is a trellis bank.
    lm_head: Arr,
    lm_head_stq: ?hy4_stq.Bank = null,
    final_norm: Arr,
    /// An STQ pack's stamps (`hy4_stq.Quant`); empty for a BF16 checkpoint.
    quant: hy4_stq.Quant = .{},
    /// The arrays an STQ load made: the banks' views, `kv_b` decoded, the expert banks' ragged storage.
    stq_owned: std.ArrayList(Arr) = .empty,
    stq_experts: [max_layers]?trellis.Ragged = @splat(null),
    /// The bytes held beside the pack's tensors: the banks decoded at load (`kv_b`) and the embedding gather's copy.
    stq_decoded_bytes: u64 = 0,
    head_mix: fwd.Mix,
    hash: ?engram_mod.Hash = null,
    /// The Engram token map, as compressed ids; an id at or past its length hashes as itself (llama.cpp).
    token_map: []u32 = &.{},
    engram_store: []EngramW = &.{},
    engram_pool: ?*engram_mod.ReadPool = null,
    engram_host_bytes: u64 = 0,
    /// Carried async Engram prefetch for the next chunk (`ctx.ahead_ids`), joined/freed on adoption,
    /// mismatch, reset, seat transition, error, or model deinit before `engram_pool` is destroyed.
    engram_ahead: ?*engram_mod.Prefetch = null,
    engram_ahead_used: u64 = 0,
    /// Transient borrowed slice of next-chunk token ids scoped by `arch.forward` from `ctx.ahead_ids`.
    pending_ahead_ids: []const i32 = &.{},
    own: Request = .{},
    bound: ?*Request = null,
    own_lent: bool = false,
    serves_requests: bool = false,
    /// The conversations a served load keeps live between their turns, fixed at load (`setSeats`): each the request a
    /// finished turn left, whole, which the next turn's request takes over (`takeSeat`). The cache keeps each seat's
    /// record (`hy4_prefix.Lives`).
    seats: []Seat = &.{},
    /// Counts each take and park of a seat (`Seat.used`).
    seat_clock: u64 = 0,
    /// The routed experts' stream when they stay on SSD (a streamed load's): the layer's banks are its slots for the
    /// picks of each forward. Null when every bank is resident in the pack's tensors.
    experts: ?*expert_stream.Engine = null,
    /// Set before `init` resolves the layers: the routed banks are not in the pack's tensors.
    streamed: bool = false,
    /// A served load's model (`Sources.served`): the host arrays the EXL3 kernels cached are its handle's to drop.
    served: bool = false,
    /// Set by a drafter (`hy4_dfly`): each forward keeps its last row's hidden state, the head's collapse of the
    /// streams before the final norm (`last_hidden`, [1, D] f32), the DFly2.1 handover.
    keep_hidden: bool = false,
    /// Every expert of one layer held in the stream's slots (`pin`): that layer's picks run as one group, no SSD read.
    pinned: ?Pinned = null,
    /// A calibration tap, called only when set: the default path makes no call of its.
    tap: ?*const fwd.Tap = null,
    /// Rows an attention span takes (`attn_span`; a test narrows it to cross span edges on the tiny).
    span_rows: c_int = attn_span,
    /// Set only inside `warmJoined`: the grouped sliding attention is taken at any depth. Its kernels follow the ring and
    /// the width, never the position, so shallow requests make the ones a past-the-window tick would.
    warm_grouped: bool = false,
    /// A load on the static bill: its planned roots (`hy4_plan`); null while every forward runs on the pool.
    plans: ?*@import("hy4_plan.zig").Plans = null,
    /// The plans recorded before the warm (`hy4_plan.record`, D98), with no arena yet: `plans` once the warm's end makes
    /// it.
    recorded: ?*@import("hy4_plan.zig").Plans = null,
    /// The logits a planned forward hands its caller (D19): two blocks of a verify block's rows, written in turn, so the
    /// generator may hold one forward's logits while the next is made. Made with the plans.
    logits_fixed: [2]?Arr = .{ null, null },
    /// The rows the logits blocks hold: a verify block's, or a joined tick's where the load joins wider ones.
    logits_rows: c_int = fwd.verify_rows_max,
    /// Active solo verify / journal row capacity (`64` on resident single-node NAX GPU with DFly2.1; `8` otherwise).
    verify_rows_cap: u32 = hy4_config.verify_rows_max,
    /// A planned load's forward input (`idsInput`): [1, `ids_rows`] u32, written in place by the host. Made with the
    /// plans.
    ids_fixed: ?Arr = null,
    logits_turn: u1 = 0,
    /// Last MoE routed output array retained across layers during prefill so the next layer waits only for
    /// that pass before launching background SSD fills while its own attention/trunk run on GPU.
    last_moe_acc: ?Arr = null,
    /// Lead in layers ahead of `l` for speculative SSD expert prefetch (`0` = off, set when `--ssd-prefetch > 0`).
    prefetch_lead_rows: u8 = 0,
    prefetch_n: u8 = 12,
    prefetch_m: u8 = 1,
    /// Cached host copy of each MoE layer's router bias (`[E]` f32) for zero-readback prefetch ranking,
    /// packed `[2*E]` cache-bias uploads, and `bias_auto` gap calibration.
    router_bias_host: [max_layers]?[]f32 = @splat(null),
    /// Per-layer robust `q05` anchor `b0` of `router_bias_host[l]` (one-time at init, ~0 bytes).
    router_bias_b0: [max_layers]f32 = @splat(0),
    /// Reusable host scratch buffers for `moeStqStreamed` (picks, occurrences, slots, group mapping, masks, penalty).
    stream_scratch: StreamScratch = .{},
    /// Temporary `[in, in]` BF16 identity matrix reused across layers during `initWith` for `decodeDense`; always freed before init returns.
    decode_eye: ?Arr = null,
    decode_eye_dim: usize = 0,
    /// The one-byte array a stored point's absent arrays share (`hy4_prefix.pack`), made at load.
    placeholder: ?Arr = null,
    /// Optional override for `lmHead`'s `lm_head_nax` flag (null = false, preserving solo 1-row bits).
    /// Callers may opt unseeded non-greedy joined ticks (`> 8` rows) into `lm_head_nax = true` via `pushRowsLmHeadNax`.
    rows_lm_head_nax: ?bool = null,
    /// Active TP shard geometry when distributed (`size > 1`), else null.
    tp_shard: ?@import("hy4_forward_types.zig").TpShard = null,
    /// Global-to-local routed expert map `[E]` int32 (`e - expert_lo` in-range, `local_experts` sentinel outside).
    tp_expert_map: ?Arr = null,

    pub const Seat = arch_seats.Seat(Request);

    pub fn hasLmHead(self: *const Model) bool {
        return self.lm_head_stq != null or self.lm_head.ctx != null;
    }

    pub fn isFollower(self: *const Model) bool {
        return if (self.tp_shard) |sh| sh.isFollower() else false;
    }

    pub fn loadCtx(self: *Model) hy4_weights.LoadCtx {
        return .{
            .gpa = self.gpa,
            .config = self.config,
            .s = self.s,
            .quant = self.quant,
            .streamed = self.streamed,
            .stq_owned = &self.stq_owned,
            .stq_experts = &self.stq_experts,
            .stq_decoded_bytes = &self.stq_decoded_bytes,
            .decode_eye = &self.decode_eye,
            .decode_eye_dim = &self.decode_eye_dim,
            .tp_shard = self.tp_shard,
        };
    }

    pub fn journalRowsCap(self: *const Model) c_int {
        return @intCast(@max(self.verify_rows_cap, hy4_config.verify_rows_max));
    }

    pub fn kvEnv(self: *const Model) hy4_kv.KvEnv {
        return .{
            .gpa = self.gpa,
            .config = self.config,
            .s = self.s,
            .layers = &self.layers,
            .head_mix = self.head_mix,
            .keep_hidden = self.keep_hidden,
            .token_map = self.token_map,
            .journal_rows_cap = self.journalRowsCap(),
        };
    }

    pub fn moeCtx(self: *Model) hy4_moe.MoeCtx {
        return .{
            .gpa = self.gpa,
            .config = self.config,
            .s = self.s,
            .layers = &self.layers,
            .experts = self.experts,
            .stq_experts = &self.stq_experts,
            .quant = self.quant,
            .pinned = if (self.pinned) |*p| p else null,
            .stream_scratch = &self.stream_scratch,
            .last_moe_acc = &self.last_moe_acc,
            .router_bias_host = &self.router_bias_host,
            .router_bias_b0 = &self.router_bias_b0,
            .prefetch_lead_rows = self.prefetch_lead_rows,
            .prefetch_n = self.prefetch_n,
            .prefetch_m = self.prefetch_m,
            .tap = self.tap,
            .tp_expert_map = self.tp_expert_map,
            .tp_expert_lo = if (self.tp_shard) |sh| sh.expert_lo else 0,
            .tp_expert_hi = if (self.tp_shard) |sh| sh.expert_hi else 0,
        };
    }

    /// Fixes the load's seats: `n` conversations stay live between their turns (a served load: its `max_concurrent`,
    /// which is never past `arch_seats.max`). Seats fixed before are refitted when none is held or parks anything.
    pub fn setSeats(self: *Model, n: usize) !void {
        for (self.seats) |*seat| if (seat.holder != null or seat.req.pos > 0) return error.Hy4SeatsInUse;
        const seats = try self.gpa.alloc(Seat, @min(n, arch_seats.max));
        for (self.seats) |*seat| seat.req.deinit();
        self.gpa.free(self.seats);
        for (seats, 0..) |*seat, i| seat.* = .{ .req = .{ .gpa = self.gpa, .seat = @intCast(i) } };
        self.seats = seats;
    }

    /// `r`, a slot's request before its first forward, runs seat `i`'s conversation from here: it takes what the seat
    /// parks and gives it back at its end (`parkSeat`).
    pub fn takeSeat(self: *Model, r: *Request, i: usize) void {
        self.dropAhead();
        arch_seats.swapTake(Request, Model, Arr, self.seats, &self.seat_clock, self.bound, self, r, i);
        r.end_bound = 0;
        r.swapMrope(&self.seats[i].req);
    }

    pub fn trimReserve(self: *Model, r: *Request) void {
        _ = self.trimReserveChanged(r);
    }

    fn trimReserveChanged(self: *Model, r: *Request) bool {
        if (r.pos == 0 or r.verify != null or r.marked) return false;
        r.reach = @min(r.reach, r.pos);
        const had = api.prefix_compat.errorPending();
        defer api.prefix_compat.dropLatchedErrorUnless(had);
        const cap = api.engine.uncapped();
        defer api.engine.capped(cap);
        const owned = api.engine.widePhase();
        defer owned.end();
        var trimmed = false;
        hy4_kv.trimStores(self.kvEnv(), r.kvMut(), r.pos, &trimmed) catch |e|
            log.warn("[hy4-prefix] could not trim parked stores: {s}\n", .{@errorName(e)});
        return r.releaseWorkspace(self.config.layers) or trimmed;
    }

    pub fn parkSeat(self: *Model, r: *Request) void {
        _ = self.parkSeatTrimmed(r);
    }

    /// Leave the conversation on its seat. The scheduler drains freed buffers once other seats are idle.
    pub fn parkSeatTrimmed(self: *Model, r: *Request) bool {
        self.dropAhead();
        const seat_idx = r.seat orelse return false;
        var trimmed = false;
        std.debug.assert(self.seats[seat_idx].holder == r);
        // Under TP, Rank 1 drops per-request state on `dropReq`, so never park KV state across turns on Rank 0 seats.
        if (self.tp_shard != null) {
            if (r.verify) |*v| {
                if (v.mark) |*mk| {
                    const lent = self.lend(r);
                    defer lent.end();
                    self.dropMark(mk);
                }
                r.verify = null;
            }
            r.marked = false;
            r.reset();
        } else if (r.verify != null or r.marked) {
            if (r.verify) |*v| {
                if (v.mark) |*mk| {
                    const lent = self.lend(r);
                    defer lent.end();
                    self.dropMark(mk);
                }
                r.verify = null;
            }
            r.marked = false;
            r.reset();
        } else if (r.pos == 0) {
            r.reset();
        } else {
            trimmed = self.trimReserveChanged(r);
        }
        arch_seats.swapPark(Request, Arr, self.seats, &self.seat_clock, &self.bound, r);
        r.swapMrope(&self.seats[seat_idx].req);
        return trimmed;
    }

    /// True when `r` is the parked backing `Request` of one of `self.seats` (not a live slot request holding it).
    pub fn isParkedSeat(self: *const Model, r: *const Request) bool {
        return arch_seats.isParked(Request, self.seats, r);
    }

    /// Frees what seat `i` parks; a held seat's state is its request's, and stays.
    pub fn dropSeat(self: *Model, i: usize) void {
        self.dropAhead();
        arch_seats.drop(Request, self.seats, i);
    }

    /// Cancels and joins any carried next-chunk Engram lookahead prefetch before pools or tables can be freed.
    pub fn dropAhead(self: *Model) void {
        if (self.engram_ahead) |pf| pf.finish();
        self.engram_ahead = null;
    }

    /// Whether the state the model runs keeps a live record (`hy4_prefix.Lives`): a load's own always, a served
    /// request's when it holds a seat.
    pub fn keepsRecord(self: *const Model) bool {
        return arch_seats.keepsRecord(Request, self.serves_requests, self.bound);
    }

    pub const Lent = arch_seats.Lent(Request);

    pub fn bind(self: *Model, r: *Request) void {
        r.model = self;
        self.bound = r;
        self.own_lent = false;
    }

    pub fn unbind(self: *Model, was: ?*Request) void {
        self.bound = was;
        self.own_lent = false;
    }

    pub fn lend(self: *Model, r: *Request) Lent {
        r.model = self;
        return Lent.lend(&self.bound, &self.own_lent, &self.serves_requests, r);
    }

    pub fn lendOwn(self: *Model) Lent {
        return Lent.lendOwn(&self.bound, &self.own_lent, &self.serves_requests);
    }

    pub fn lendFor(self: *Model, r: ?*Request) ?Lent {
        return self.lend(r orelse return null);
    }

    pub fn enterForward(self: *Model, r: ?*Request) Lent {
        const was = Lent.capture(&self.bound, &self.own_lent, &self.serves_requests);
        if (r) |req_ptr| self.bind(req_ptr) else if (self.serves_requests and self.bound == null) self.own_lent = true;
        return was;
    }

    pub fn checkLent(self: *const Model) !void {
        if (!arch_seats.isLent(self.serves_requests, self.bound != null, self.own_lent)) return error.Hy4StateNotLent;
    }

    pub fn req(self: *Model) *Request {
        return self.bound orelse &self.own;
    }

    pub fn reqConst(self: *const Model) *const Request {
        return self.bound orelse &self.own;
    }

    pub fn liveReq(self: *Model) !*Request {
        try self.checkLent();
        return self.req();
    }

    pub fn liveReqConst(self: *const Model) !*const Request {
        try self.checkLent();
        return self.reqConst();
    }

    /// Holds every routed expert of `layer` in the stream's slots until `unpin`, so a layer-at-a-time run reads each
    /// layer's experts once (`prepared.remapped` is indexed by expert id). The layer's cache must hold them all.
    pub fn pin(self: *Model, layer: u16) !void {
        const engine = self.experts orelse return error.Hy4PinNeedsStreamedExperts;
        self.unpin();
        const ids = try self.gpa.alloc(u16, self.config.experts);
        defer self.gpa.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i);
        const prepared = try engine.prepareHost(layer, ids);
        self.pinned = .{ .layer = layer, .prepared = prepared };
    }

    pub fn unpin(self: *Model) void {
        if (self.pinned) |*p| p.prepared.deinit();
        self.pinned = null;
    }

    /// Resolves every tensor the forward reads from `weights` (the release's names; the arrays stay owned by
    /// `weights`, which must outlive the model). A tensor the geometry needs and the pack lacks is refused by name.
    pub fn init(gpa: std.mem.Allocator, config: hy4_config.Config, weights: *model_weights.Weights, s: api.Stream) !*Model {
        return initWith(gpa, config, weights, s, .{});
    }

    /// What a streamed load reads from SSD: the routed experts through `experts` (which the caller keeps alive), and
    /// each Engram table the pack's tensors lack, by row from the checkpoint at `dir`.
    /// `served`: a served load, whose handle drops the EXL3 module's host arrays with the last model of its side
    /// (`arch/handle`); a model made directly drops them with itself.
    pub const Sources = struct {
        experts: ?*expert_stream.Engine = null,
        dir: ?[]const u8 = null,
        quant: hy4_stq.Quant = .{},
        served: bool = false,
        engram_cache_rows: ?u64 = null,
        engram_source: @import("../engram_store_types.zig").Source = .default,
        tp_shard: ?@import("hy4_forward_types.zig").TpShard = null,
    };

    pub fn initWith(gpa: std.mem.Allocator, config: hy4_config.Config, weights: *model_weights.Weights, s: api.Stream, src: Sources) !*Model {
        // Hy4-Flash runs strictly on Sushi Cooler's Metal stream (`api.isStream(s)`): non-Cooler streams are refused.
        if (!api.isStream(s)) return error.Hy4StreamNotCooler;
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.* = .{
            .gpa = gpa,
            .config = config,
            .s = s,
            .embed = none,
            .lm_head = none,
            .final_norm = try hy4_weights.get(weights, "model.norm.weight", .{}),
            .head_mix = .{
                .fn_ = try hy4_weights.get(weights, "model.hc_head.hc_head_fn", .{}),
                .base = try hy4_weights.get(weights, "model.hc_head.hc_head_base", .{}),
                .scale = try hy4_weights.get(weights, "model.hc_head.hc_head_scale", .{}),
            },
            .experts = src.experts,
            .streamed = src.experts != null,
            .quant = src.quant,
            .served = src.served,
            .serves_requests = src.served,
            .own = .{ .gpa = gpa },
            .tp_shard = src.tp_shard,
        };
        errdefer {
            if (m.tp_expert_map) |a| api.free(a);
            m.tp_expert_map = null;
            hy4_weights.freeStq(m.gpa, m.served, m.quant, &m.embed_gather, &m.stq_experts, &m.stq_owned);
            m.stream_scratch.deinit(m.gpa);
        }
        if (src.quant.synthetic) std.log.warn("hy_v4_flash: this pack's codes are synthetic (random): the format is real, the weights are not", .{});
        const lctx = m.loadCtx();
        // A trellis embedding is gathered by 128-id block: on the GPU from its bank, else from the gather's own host
        // copy at its stored bytes, the pack's tensors dropped.
        if (api.streamIsGpu(s)) {
            if (try hy4_weights.bankOf(lctx, weights, "model.embed_tokens")) |b| m.embed_gpu = .{ .bank = b };
        }
        if (m.embed_gpu == null) {
            if (try hy4_weights.gatherOf(lctx, weights, "model.embed_tokens")) |g| {
                m.embed_gather = g;
                m.stq_decoded_bytes += g.bytes();
            } else m.embed = try hy4_weights.get(weights, "model.embed_tokens.weight", .{});
        }
        if (!m.isFollower()) {
            m.lm_head_stq = try hy4_weights.bankOf(lctx, weights, "lm_head");
            if (m.lm_head_stq == null) m.lm_head = try hy4_weights.get(weights, "lm_head.weight", .{});
        }
        if (src.tp_shard) |sh| if (config.dense_layers < config.layers and config.experts > 0) {
            const host_map = try gpa.alloc(i32, config.experts);
            defer gpa.free(host_map);
            const sentinel: i32 = @intCast(sh.localExperts());
            for (0..config.experts) |e| {
                host_map[e] = if (e >= sh.expert_lo and e < sh.expert_hi) @intCast(e - sh.expert_lo) else sentinel;
            }
            const scope = api.enter(s);
            defer scope.end();
            m.tp_expert_map = try api.newData(host_map.ptr, &.{@intCast(config.experts)}, .int32);
        };
        errdefer hy4_weights.freeEngram(m.gpa, &m.engram_pool, &m.token_map, &m.engram_store);
        defer m.freeDecodeEye();
        for (0..config.layers) |l| m.layers[l] = try hy4_weights.resolveLayer(lctx, weights, l);
        if (config.engram.n > 0) try hy4_weights.initEngram(.{
            .gpa = m.gpa,
            .config = m.config,
            .layers = &m.layers,
            .hash = &m.hash,
            .token_map = &m.token_map,
            .engram_store = &m.engram_store,
            .engram_pool = &m.engram_pool,
            .engram_cache_rows = src.engram_cache_rows,
            .engram_source = src.engram_source,
            .engram_host_bytes = &m.engram_host_bytes,
        }, weights, src.dir);
        if (api.streamIsGpu(s)) {
            try @import("hy4_forward_call.zig").hc.probeIdentity(s, config.hc_mult, config.dim);
            if (config.hc_mult == 4 and api.engine.side(.{s}) == .engine) try @import("hy4_forward_call.zig").hc.probeForms(s, @intCast(config.dim));
        }
        if (api.streamIsGpu(s)) try @import("hy4_forward_call.zig").index.probeTopk(s);
        {
            const host = api.enter(s);
            defer host.end();
            m.placeholder = try api.newData(&[_]u8{0}, &.{1}, .uint8);
        }
        return m;
    }

    pub fn freeDecodeEye(self: *Model) void {
        hy4_weights.freeDecodeEye(&self.decode_eye, &self.decode_eye_dim);
    }

    pub fn initPrefetchBias(self: *Model) !void {
        try hy4_weights.initPrefetchBias(self.gpa, self.s, self.config, &self.layers, &self.router_bias_host);
        const expert_bias_math = @import("../expert_bias/math.zig");
        var max_e: usize = 0;
        for (self.router_bias_host[0..self.config.layers]) |opt_b| {
            if (opt_b) |b| max_e = @max(max_e, b.len);
        }
        if (max_e == 0) return;
        const scratch = try self.gpa.alloc(f32, max_e);
        defer self.gpa.free(scratch);
        for (0..self.config.layers) |l| {
            if (self.router_bias_host[l]) |b| {
                self.router_bias_b0[l] = expert_bias_math.biasAnchorQ05(b, scratch);
            } else {
                self.router_bias_b0[l] = 0;
            }
        }
    }

    pub fn deinit(self: *Model) void {
        self.dropAhead();
        self.freeDecodeEye();
        hy4_weights.freePrefetchBias(self.gpa, &self.router_bias_host);
        if (self.recorded) |p| {
            p.deinit(self.gpa);
            self.recorded = null;
        }
        if (self.plans) |p| {
            p.deinit(self.gpa);
            self.plans = null;
        }
        self.freeLogitsBlocks();
        if (self.ids_fixed) |a| api.free(a);
        self.ids_fixed = null;
        fixed_ring.freeOne(&self.last_moe_acc);
        self.unpin();
        self.own.deinit();
        for (self.seats) |*seat| {
            seat.req.deinit();
            // A request that outlives the model frees what it holds itself, and parks on nothing.
            if (seat.holder) |r| {
                r.seat = null;
                r.model = null;
            }
        }
        self.gpa.free(self.seats);
        if (self.placeholder) |a| api.free(a);
        if (self.tp_expert_map) |a| api.free(a);
        self.tp_expert_map = null;
        hy4_weights.freeEngram(self.gpa, &self.engram_pool, &self.token_map, &self.engram_store);
        hy4_weights.freeStq(self.gpa, self.served, self.quant, &self.embed_gather, &self.stq_experts, &self.stq_owned);
        self.stream_scratch.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    pub fn lin(self: *Model, w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !fwd.Lin {
        return hy4_weights.lin(self.loadCtx(), w, fmt, args);
    }

    pub fn denseOf(self: *Model, w: *model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
        return hy4_weights.denseOf(self.loadCtx(), w, fmt, args);
    }

    /// Drops the request's state: the next `forward` starts at position 0.
    pub fn reset(self: *Model) void {
        if (!api.engine.dryOn() and plan.current().mode == .off) self.dropAhead();
        fixed_ring.freeOne(&self.last_moe_acc);
        const r = self.req();
        const was_bound = self.bound;
        r.reset();
        if (was_bound == r) self.bound = r;
    }

    pub fn dropHidden(self: *Model) void {
        self.req().dropHidden();
    }

    /// Whether `req_` holds a valid DFly2.1 handover from its last forward (`last_hidden`, plus every sparse layer's
    /// `last_picks` past the indexer threshold). False after a `keep_hidden=false` plain step.
    pub fn hasHandover(self: *const Model, req_: *const Request) bool {
        if (req_.last_hidden == null) return false;
        const thr: usize = @as(usize, self.config.indexer.group_topk) * self.config.indexer.group;
        if (req_.pos > thr) {
            for (0..self.config.layers) |l| if (self.layers[l].indexer != null and req_.last_picks[l] == null) return false;
        }
        return true;
    }

    pub const RowsLmHeadNax = arch_seats.ScopedOptBool;

    /// Scoped override of `lmHead`'s `lm_head_nax` flag until `end()`.
    pub fn pushRowsLmHeadNax(self: *Model, v: ?bool) RowsLmHeadNax {
        return arch_seats.ScopedOptBool.push(&self.rows_lm_head_nax, v);
    }

    /// DFly flattens the draft slots before calling the head, so only the total row count is known here.
    pub fn lmHead(self: *Model, o: *Ops, x: Arr) !Arr {
        const prev_phase = beginPass(.mtp_draft, 0, @intCast(api.getShape(x)[0]));
        defer _ = api.engine.setPassPhase(prev_phase);
        return self.projectLogits(o, x);
    }

    fn projectLogits(self: *Model, o: *Ops, x: Arr) !Arr {
        if (self.lm_head_stq) |b| return hy4_stq.applyWith(o, x, b, self.rows_lm_head_nax orelse false);
        return fwd.linearF32(o, x, self.lm_head);
    }

    /// The key rows sparse layer `l`'s last row read, which DFly2.1 shares, in f32: past the indexer's threshold its
    /// selection (`last_picks`, with `keep` [1, width] the picks it reads), else every row `0..pos` (`keep` null).
    pub fn sharedRows(self: *Model, o: *Ops, l: usize) !struct { c: Arr, k_pe: Arr, keep: ?Arr } {
        const req_ = self.req();
        if (self.layers[l].indexer == null) return error.Hy4DflyTargetNotSparse;
        const n: c_int = @intCast(req_.pos);
        const sp = req_.state[l].asSparseConst() orelse return error.Hy4DflyNoContext;
        if (n == 0 or sp.rows == null) return error.Hy4DflyNoContext;
        const keys = hy4_kv.sparseKeys(req_.kv, &req_.state[l]);
        if (req_.last_picks[l]) |pk| return .{ .c = try hy4_kv.latentAt(req_.kv, o, &keys, pk.rows), .k_pe = try o.cast(try o.take(keys.k_pe.?, pk.rows, 0), .float32), .keep = pk.keep };
        return .{ .c = try hy4_kv.latentRange(req_.kv, o, &keys, 0, n), .k_pe = try o.cast(try o.slice(keys.k_pe.?, 0, 0, n), .float32), .keep = null };
    }

    pub fn beginPass(kind: api.engine.PassPhase.Kind, slots: usize, rows: usize) api.engine.PassPhase {
        const n: u16 = @intCast(@min(rows, std.math.maxInt(u16)));
        return api.engine.setPassPhase(.{
            .kind = kind,
            .active_slots = @intCast(slots),
            .total_rows = n,
            .verify_rows = if (kind == .mtp_verify) n else 0,
        });
    }

    /// Extends the request by the rows `ids` and gives their logits [T, vocab] in f32 (the head widened, llama.cpp).
    /// The caller frees the result.
    pub fn forward(self: *Model, ids: []const u32) !Arr {
        return self.forwardReadout(ids, .all);
    }

    /// Which rows a forward reads out through the head: every row [T, vocab], the last [1, vocab], none (a prefill
    /// chunk before the tail, which only extends the state; the result is then an empty array), or the last row's
    /// post-final-norm hidden [1, hidden] in place of its logits (a caller that skips the head, `skip_lm_head`).
    pub const Readout = enum { all, last, none, hidden_last };

    /// `forward` reading out `readout`'s rows: the layer-at-a-time pieces in order, one window.
    pub fn forwardReadout(self: *Model, ids: []const u32, readout: Readout) !Arr {
        return self.forwardSpliced(ids, null, readout);
    }

    /// A served forward (`hy4_plan.run`): `forwardSpliced`, and inside a plan, with the logits blocks made, the logits
    /// (or the hidden row a caller that skips the head reads) written into this forward's block (D19), the caller handed
    /// a view of it and nothing of the forward's own. A caller holds at most one view across the next forward: one still
    /// held when its block is written again makes the write copy, an ask no plan recorded, and that forward misses.
    pub fn forwardServed(self: *Model, ids: []const u32, image: ?VisionRows, readout: Readout) !Arr {
        // The blocks hold `verify_rows_max` rows: a round that reads out more (a forced `SUSHI_HY4_DFLY2_ROWS`, or a
        // drafter of more drafts) has nowhere to write its logits on a load that plans.
        if (self.logits_fixed[0] != null and readout == .all and ids.len > self.logits_rows and plan.planned()) {
            @import("../log.zig").err("[plan] a round of {d} rows reads out more than the {d} rows the planned load's logits blocks hold\n", .{ ids.len, self.logits_rows });
            return error.Hy4ReadoutPastBlock;
        }
        const logits = try self.forwardSpliced(ids, image, readout);
        if (!plan.planned() or self.logits_fixed[0] == null or readout == .none or logits.ctx == null) return logits;
        defer api.free(logits);
        const blocks: *[2]?Arr = if (self.bound) |r| &r.logits_fixed else &self.logits_fixed;
        const turn_ptr: *u1 = if (self.bound) |r| &r.logits_turn else &self.logits_turn;
        const turn = try hy4_kv.pickSolePair(blocks, turn_ptr, self.s);
        const block = &blocks[turn];
        try fixed_ring.writeFixed(block, logits, &.{ self.logits_rows, @intCast(self.config.vocab) }, self.s);
        return api.slice(block.*.?, &.{ 0, 0 }, api.getShape(logits), &.{ 1, 1 });
    }

    /// The logits blocks (D19), made anew. Skipped on TP followers without a local LM head.
    pub fn makeLogitsBlocks(self: *Model) !void {
        self.freeLogitsBlocks();
        if (!self.hasLmHead()) return;
        try fixed_ring.ensureShapeSlice(&self.logits_fixed, &.{ self.logits_rows, @intCast(self.config.vocab) }, .float32, self.s);
        self.logits_turn = 0;
    }

    pub fn freeLogitsBlocks(self: *Model) void {
        fixed_ring.freeSlice(&self.logits_fixed);
    }

    /// The request's logits pair, made where it has none: every block is `logits_rows` x vocab, whichever path writes it.
    pub fn makeRequestLogits(self: *Model, r: *Request) !void {
        if (!self.hasLmHead()) return;
        if (r.logits_fixed[0] != null and r.logits_fixed[1] != null) return;
        const owned = api.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&r.logits_fixed, &.{ self.logits_rows, @intCast(self.config.vocab) }, .float32, self.s);
    }

    /// The forward input's block (`ids_fixed`), made with the plans.
    pub fn makeIdsBlock(self: *Model) !void {
        try fixed_ring.ensureShape(&self.ids_fixed, &.{ 1, ids_rows }, .uint32, self.s);
    }

    /// The rows a planned load's forward input holds (`ids_fixed`): the widest prefill chunk a load runs.
    pub const ids_rows: c_int = @import("../billing/policy.zig").PREFILL_CHUNK_LADDER[0];

    /// `ids` [1, n] written into the input block, in place, and handed back as a view of its first `n`: a planned load's
    /// forward input asks for no buffer of its own. A wider input is refused by name.
    pub fn idsInput(self: *Model, ids: []const i32) !Arr {
        if (ids.len > ids_rows) return error.Hy4IdsPastBlock;
        const block = self.ids_fixed orelse return error.Hy4IdsBlockMissing;
        return fixed_ring.idsInputU32(block, ids, self.s);
    }

    /// A prompt's image rows [rows, D] (any leading shape) and how many of them earlier chunks consumed.
    pub const VisionRows = struct { rows: Arr, offset: usize = 0 };

    /// Whether a forward of `ids` takes rows of `image` in place of embeddings: an image id with no row left behind it
    /// (a text prompt's, or one the model emitted) is a plain token, and a forward of none is the text forward.
    pub fn splicesImage(self: *const Model, ids: []const u32, image: ?VisionRows) bool {
        const vr = image orelse return false;
        const n_img = api.size(vr.rows) / self.config.dim;
        return vr.offset < n_img and std.mem.indexOfScalar(u32, ids, self.config.image_id) != null;
    }

    pub fn forwardSpliced(self: *Model, ids: []const u32, image: ?VisionRows, readout: Readout) !Arr {
        const prev_phase = beginPass(if (ids.len == 1) .decode else if (self.req().verify != null) .mtp_verify else .prefill, 1, ids.len);
        defer _ = api.engine.setPassPhase(prev_phase);
        const req_ = self.req();
        const t: c_int = @intCast(ids.len);
        const p0: c_int = @intCast(req_.pos);
        if (self.kvEnv().journals(t)) {
            req_.picks_held = @splat(0);
            req_.picks_cut = @splat(0);
        }
        // A layer's rows are appended as it runs, so a forward that fails leaves no dangling ahead prefetch.
        errdefer self.dropAhead();
        // Short passes need one compressed id, one live flag and two hash layouts per row.
        const words = 2 + 2 * hy4_config.max_engram * hy4_config.max_engram_primes;
        var scratch: [hy4_config.verify_rows_max * words]u32 = undefined;
        var fixed = std.heap.FixedBufferAllocator.init(std.mem.asBytes(&scratch));
        const temp = if (ids.len <= hy4_config.verify_rows_max) fixed.allocator() else self.gpa;
        var pf_ids: ?[]u32 = null;
        defer if (pf_ids) |b| temp.free(b);
        const rows = try self.engramRowsAfterWithPf(temp, req_.history.items, ids, &pf_ids);
        defer if (rows) |r| r.deinit(temp);
        const allow_ahead = image == null and self.tap == null and self.tp_shard == null and !tp_mod.on() and req_.verify == null;
        const engram_pf = if (pf_ids) |p|
            self.adoptOrStartEngramPrefetch(req_.pos, p, ids.len, allow_ahead)
        else blk: {
            if (!api.engine.dryOn() and plan.current().mode == .off and ids.len > fwd.verify_rows_max) self.dropAhead();
            break :blk null;
        };
        defer if (engram_pf) |pf| pf.finish();
        const ahead_ids = if (allow_ahead) self.pending_ahead_ids else &.{};
        var ahead_started = false;
        const engram_mods: usize = if (self.hash) |h| h.n_layers else 0;
        var engram_consumed: usize = 0;
        if (ahead_ids.len > 0 and engram_mods > 0 and (engram_pf == null or engram_pf.?.finished())) {
            self.startAheadEngramForCurrent(req_.pos, req_.history.items, ids, ahead_ids);
            ahead_started = true;
        }
        var hs = try self.embedStreamsWith(ids, image);
        errdefer if (hs.ctx != null) {
            api.free(hs);
        };
        // A layer's rows are appended as it runs, so a forward that fails past its first layer leaves rows no position names.
        errdefer self.reset();
        defer fixed_ring.freeOne(&self.last_moe_acc);
        // A layer's write-back may run the next layer's attention mix (`Passed.next`), which that layer then reads.
        var ahead: ?fwd.Mixed = null;
        defer hy4_kv.freeMixed(ahead);
        // The selection DFly2.1 shares is this forward's last row's, or none below the threshold.
        req_.dropPicks();
        if (!self.keep_hidden) self.dropHidden();
        // Streamed MoE submits around slot reads. Only split live resident passes, leaving dry recording intact.
        const kick = t <= fwd.verify_rows_max and !self.streamed and api.streamIsGpu(self.s) and !api.engine.dryOn();
        if (self.canTwoMicrobatchPrefill(ids.len)) {
            return self.forwardTwoMicrobatch(ids, &hs, rows, engram_pf, readout);
        }
        // Under TP wide prefill, each layer's 2x `tp.sum` allocates `[T, D]` BF16 in the wide host ring; reclaim every
        // `tp_reclaim_stride` layers (matching `core.evalPoint` in both dry planning and live arena execution) so
        // host-ring usage stays strictly monotonic and bounded while eliminating ~75% of GPU-idle sync bubbles.
        const tp_reclaim = self.tp_shard != null and t > @as(c_int, @intCast(trellis.kernels.DECODE_ROWS_MAX));
        const trim_off_arena = t >= 64 and !api.engine.arenaActive() and !api.engine.dryOn();
        const keep_cap = if (trim_off_arena) prefillPoolKeepBytesFor(
            api.engine.offledgerPoolKeepBytes(),
            ids.len,
            self.config,
            false,
            api.core_mod.poolLimit(),
        ) else 0;
        for (0..self.config.layers) |l| {
            const next = try self.passLayerAhead(l, hs, ahead, rows, t, p0 + t, p0, engram_pf);
            hy4_kv.freeMixed(ahead);
            ahead = next.next;
            api.free(hs);
            hs = next.hs;
            if (self.layers[l].engram != null) engram_consumed += 1;
            if (!ahead_started and ahead_ids.len > 0 and engram_mods > 0 and
                ((engram_pf != null and engram_pf.?.finished()) or engram_consumed == engram_mods))
            {
                self.startAheadEngramForCurrent(req_.pos, req_.history.items, ids, ahead_ids);
                ahead_started = true;
            }
            if (tp_reclaim and (l + 1) % tp_reclaim_stride == 0 and l + 1 < self.config.layers) {
                if (ahead) |a| {
                    try api.evalAll(&.{ hs, a.post, a.x });
                } else {
                    try api.evalAll(&.{hs});
                }
            }
            if (trim_off_arena) api.engine.trimFreeAbove(keep_cap);
            if (kick and residentKick(l, self.config.layers, t)) try api.engine.submit();
        }
        if (self.keep_hidden) try hy4_kv.keepHidden(self.kvEnv(), req_.kvMut(), hs);
        fixed_ring.freeOne(&self.last_moe_acc);
        if (readout == .none and !api.engine.dryOn()) if (self.experts) |eng| if (eng.pendingReaders() > 0) {
            try api.eval(hs);
            eng.drainPendingReaders();
        };
        const logits = try self.readoutStreams(hs, readout);
        errdefer if (logits.ctx != null) {
            api.free(logits);
        };
        try self.submitState(if (logits.ctx != null) logits else hs);
        api.free(hs);
        hs = api.none;
        try hy4_kv.appendHistory(self.kvEnv(), req_.kvMut(), ids);
        req_.pos += ids.len;
        return logits;
    }

    /// True when a wide TP prefill can run 2-microbatch GPU||RDMA ping-pong (`T >= 256`, resident STQ MoE,
    /// no calibration tap, no verify block). Evaluates identically in dry recording and live execution.
    pub fn canTwoMicrobatchPrefill(self: *const Model, total_rows: usize) bool {
        if (self.tp_shard == null or !tp_mod.on()) return false;
        if (self.tap != null or self.reqConst().verify != null) return false;
        if (!api.streamIsGpu(self.s) or !api.isStream(self.s)) return false;
        if (!tp_mod.flight.shouldTwoMicrobatch(total_rows, tp_mod.flight.default_two_microbatch_min_rows)) return false;
        for (0..self.config.layers) |l| {
            if (self.layers[l].ffn == .moe) {
                if (self.quant.expert == null) return false;
                if (self.stq_experts[l] == null) {
                    const eng = self.experts orelse return false;
                    if (eng.residentRoute(@intCast(l)) == null) return false;
                }
            }
        }
        return true;
    }

    fn nextMixFor(self: *const Model, l: usize, has_rows: bool) ?fwd.NextMix {
        const ahead = l + 1 < self.config.layers and (self.layers[l + 1].engram == null or !has_rows);
        if (!ahead) return null;
        const c = self.config;
        return .{
            .mix = self.layers[l + 1].mix_attn,
            .n = @intCast(c.hc_mult),
            .magnitude = c.hc_magnitude,
            .eps = c.hc_eps,
            .norm_eps = c.eps,
            .norm_w = self.layers[l + 1].input_norm,
        };
    }

    fn landPendingFfn(self: *Model, pend: *PendingFfn, hs_out: *Arr, ahead_out: *?fwd.Mixed) !void {
        if (!pend.isActive()) return;
        const exact = api.engine.exactF32();
        defer exact.end();
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const landed = try pend.land(&o);
        var meta = landed.meta;
        defer meta.deinit();
        const fin = try fwd.finishSingleBack(&o, landed.arr, meta.norm_w, meta.norm_eps, .{
            .h = meta.mid,
            .post = meta.post,
            .next = meta.next,
        });
        const new_hs = if (fin.expanded)
            try o.result(try o.contiguous(fin.y))
        else
            try o.result(try fwd.expand(&o, meta.mid, meta.post, fin.y));
        errdefer api.free(new_hs);
        const new_ahead: ?fwd.Mixed = if (fin.next) |nx| blk: {
            const post = try o.result(nx.post);
            errdefer api.free(post);
            break :blk .{ .post = post, .x = try o.result(nx.x) };
        } else null;
        if (hs_out.ctx != null) api.free(hs_out.*);
        hs_out.* = new_hs;
        hy4_kv.freeMixed(ahead_out.*);
        ahead_out.* = new_ahead;
    }

    fn ffnLocalBf16(self: *Model, l: usize, o: *Ops, fx: Arr) !Arr {
        const c = self.config;
        const g: fwd.MoeGeometry = .{
            .top_k = @intCast(c.top_k),
            .inter = @intCast(c.moe_inter),
            .scale = c.route_scale,
            .swiglu_limit = c.swiglu_limit,
            .eps = c.eps,
        };
        return switch (self.layers[l].ffn) {
            .dense => |d| fwd.swigluLocalBf16(o, fx, d.sw),
            .moe => |m| blk: {
                if (self.stq_experts[l]) |*rb| {
                    break :blk fwd.moeStqLocalBf16(o, fx, m, g, self.quant.expert.?, rb, self.tp_expert_map, true);
                }
                const rr = self.experts.?.residentRoute(@intCast(l)).?;
                break :blk fwd.moeStqLocalBf16(o, fx, m, g, self.quant.expert.?, rr.bank, rr.map, true);
            },
        };
    }

    /// 2-microbatch GPU||RDMA ping-pong for wide single-request TP prefill (`T >= 256`).
    /// Splits `[0..t_a)` and `[t_a..T)` via `twoMicrobatchSplit`, overlapping 83/84 Attention and
    /// FFN AllReduces behind the peer microbatch's GPU compute while preserving exact sequential
    /// sparse/sliding KV writes, RoPE positions, Engram slices, and fused `expandNormMixNorm` ahead.
    fn forwardTwoMicrobatch(
        self: *Model,
        ids: []const u32,
        hs_in: *Arr,
        rows: ?EngramRows,
        engram_pf: ?*engram_mod.Prefetch,
        readout: Readout,
    ) !Arr {
        const req_ = self.req();
        const c = self.config;
        const hc: c_int = @intCast(c.hc_mult);
        const t: c_int = @intCast(ids.len);
        const p0: c_int = @intCast(req_.pos);
        const t_a_u = tp_mod.flight.twoMicrobatchSplit(ids.len);
        const t_a: c_int = @intCast(t_a_u);
        const t_b: c_int = t - t_a;
        const p0_a: c_int = p0;
        const p0_b: c_int = p0 + t_a;

        // Slice `hs_in.*` into zero-copy row-contiguous microbatches and release the parent handle
        // via `hs_in.* = api.none` so `forwardSpliced`'s `errdefer` never double-frees on error.
        var hs_a: Arr = api.none;
        var hs_b: Arr = api.none;
        defer if (hs_a.ctx != null) api.free(hs_a);
        defer if (hs_b.ctx != null) api.free(hs_b);
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            hs_a = try o.result(try o.contiguous(try o.slice(hs_in.*, 0, 0, t_a)));
            hs_b = try o.result(try o.contiguous(try o.slice(hs_in.*, 0, t_a, t)));
        }
        api.free(hs_in.*);
        hs_in.* = api.none;

        var ahead_a: ?fwd.Mixed = null;
        defer hy4_kv.freeMixed(ahead_a);
        var ahead_b: ?fwd.Mixed = null;
        defer hy4_kv.freeMixed(ahead_b);
        var pend_ffn_a: PendingFfn = .{};
        defer pend_ffn_a.deinit();
        var pend_ffn_b: PendingFfn = .{};
        defer pend_ffn_b.deinit();

        const trim_off_arena = !api.engine.arenaActive() and !api.engine.dryOn();
        const keep_cap = if (trim_off_arena) prefillPoolKeepBytesFor(
            api.engine.offledgerPoolKeepBytes(),
            ids.len,
            c,
            true,
            api.core_mod.poolLimit(),
        ) else 0;
        const has_rows = rows != null;

        for (0..c.layers) |l| {
            const L = &self.layers[l];
            const ffn_norm_w: Arr = switch (L.ffn) {
                .dense => |d| d.post_norm,
                .moe => |m| m.combine,
            };
            const next_mix = self.nextMixFor(l, has_rows);

            // Gather full chunk Engram table once per Engram layer so `engram_pf` is consumed intact
            // (runs while `pend_ffn_b` from layer l-1 is in flight on RDMA).
            var engram_table: Arr = api.none;
            defer if (engram_table.ctx != null) api.free(engram_table);
            if (L.engram) |e| if (rows) |r| {
                var oe: Ops = .{ .s = self.s };
                defer oe.deinit();
                const cols: c_int = @intCast(self.hash.?.cols());
                const n_ids: usize = @intCast(t * cols);
                const mine = r.ids[e.module * n_ids ..][0..n_ids];
                const gathered = if (e.disk) |*d|
                    try oe.own(try self.gatherDiskEngramAt(d, @intCast(p0), e.module, 0, mine, engram_pf))
                else
                    try oe.take(e.table, try oe.own(try api.newData(mine.ptr, &.{t * cols}, .uint32)), 0);
                engram_table = try oe.result(try oe.reshape(gathered, &.{ t, cols, @intCast(c.engram.head_dim) }));
            };

            // 1. Microbatch A: land prev FFN_A -> run Attention A local (overlaps with prev FFN_B) -> launch attn_ar_a.
            try self.landPendingFfn(&pend_ffn_a, &hs_a, &ahead_a);
            var attn_a: AttnLocal = blk: {
                var oe: Ops = .{ .s = self.s };
                defer oe.deinit();
                const eslice: ?EngramSlice = if (engram_table.ctx != null) .{
                    .table_rows = try oe.slice(engram_table, 0, 0, t_a),
                    .live = rows.?.live[0..t_a_u],
                } else null;
                break :blk try self.layerAttnPhase(l, hs_a, ahead_a, null, t_a, p0_a + t_a, p0_a, null, null, @intCast(p0), 0, .async_tp_local, eslice, false);
            };
            defer attn_a.deinit();
            hy4_kv.freeMixed(ahead_a);
            ahead_a = null;
            api.free(hs_a);
            hs_a = api.none;
            var attn_ar_a: ?Flight = try Flight.startSum(.{ .s = self.s }, attn_a.y);
            defer if (attn_ar_a) |*f| f.deinit();
            api.free(attn_a.y);
            attn_a.y = api.none;

            // 2. Microbatch B: land prev FFN_B -> run Attention B local (overlaps with attn_ar_a) -> launch attn_ar_b.
            try self.landPendingFfn(&pend_ffn_b, &hs_b, &ahead_b);
            var attn_b: AttnLocal = blk: {
                var oe: Ops = .{ .s = self.s };
                defer oe.deinit();
                const eslice: ?EngramSlice = if (engram_table.ctx != null) .{
                    .table_rows = try oe.slice(engram_table, 0, t_a, t),
                    .live = rows.?.live[t_a_u..ids.len],
                } else null;
                break :blk try self.layerAttnPhase(l, hs_b, ahead_b, null, t_b, p0_b + t_b, p0_b, null, null, @intCast(p0), 0, .async_tp_local, eslice, true);
            };
            defer attn_b.deinit();
            hy4_kv.freeMixed(ahead_b);
            ahead_b = null;
            api.free(hs_b);
            hs_b = api.none;
            if (engram_table.ctx != null) {
                api.free(engram_table);
                engram_table = api.none;
            }
            var attn_ar_b: ?Flight = try Flight.startSum(.{ .s = self.s }, attn_b.y);
            defer if (attn_ar_b) |*f| f.deinit();
            api.free(attn_b.y);
            attn_b.y = api.none;

            // 3. Microbatch A: land attn_ar_a -> Phase 3 + FFN A local (overlaps with attn_ar_b) -> launch pend_ffn_a.
            {
                const exact = api.engine.exactF32();
                defer exact.end();
                var oa: Ops = .{ .s = self.s };
                defer oa.deinit();
                const y_attn_a = try attn_ar_a.?.land(&oa);
                attn_ar_a = null;
                const em_a = try fwd.expandNormMixNorm(&oa, attn_a.h, attn_a.post_a, y_attn_a, L.attn.post_norm, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm);
                attn_a.deinit();
                const ffn_a = try self.ffnLocalBf16(l, &oa, em_a.mixed.x);
                var meta_a: PendingFfnMeta = .{
                    .mid = try oa.result(em_a.m),
                    .norm_w = ffn_norm_w,
                    .norm_eps = c.eps,
                    .next = next_mix,
                };
                {
                    errdefer meta_a.deinit();
                    meta_a.post = try oa.result(em_a.mixed.post);
                }
                // `PendingFfn.start` owns `meta_a` and invokes `meta_a.deinit()` on error.
                pend_ffn_a = try PendingFfn.start(.{ .s = self.s }, ffn_a, meta_a);
            }

            // 4. Microbatch B: land attn_ar_b -> Phase 3 + FFN B local (overlaps with pend_ffn_a) -> launch pend_ffn_b.
            {
                const exact = api.engine.exactF32();
                defer exact.end();
                var ob: Ops = .{ .s = self.s };
                defer ob.deinit();
                const y_attn_b = try attn_ar_b.?.land(&ob);
                attn_ar_b = null;
                const em_b = try fwd.expandNormMixNorm(&ob, attn_b.h, attn_b.post_a, y_attn_b, L.attn.post_norm, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm);
                attn_b.deinit();
                const ffn_b = try self.ffnLocalBf16(l, &ob, em_b.mixed.x);
                var meta_b: PendingFfnMeta = .{
                    .mid = try ob.result(em_b.m),
                    .norm_w = ffn_norm_w,
                    .norm_eps = c.eps,
                    .next = next_mix,
                };
                {
                    errdefer meta_b.deinit();
                    meta_b.post = try ob.result(em_b.mixed.post);
                }
                // `PendingFfn.start` owns `meta_b` and invokes `meta_b.deinit()` on error.
                pend_ffn_b = try PendingFfn.start(.{ .s = self.s }, ffn_b, meta_b);
            }

            // Periodic host-ring reclaim every `tp_reclaim_stride` layers: drain both in-flight FFN
            // collectives first so ZERO host-ring buffers remain live when `evalAll` resets `host_top`.
            if ((l + 1) % tp_reclaim_stride == 0 and l + 1 < c.layers) {
                try self.landPendingFfn(&pend_ffn_a, &hs_a, &ahead_a);
                try self.landPendingFfn(&pend_ffn_b, &hs_b, &ahead_b);
                var eval_buf: [6]Arr = undefined;
                var en: usize = 0;
                eval_buf[en] = hs_a;
                en += 1;
                eval_buf[en] = hs_b;
                en += 1;
                if (ahead_a) |a| {
                    eval_buf[en] = a.post;
                    en += 1;
                    eval_buf[en] = a.x;
                    en += 1;
                }
                if (ahead_b) |b| {
                    eval_buf[en] = b.post;
                    en += 1;
                    eval_buf[en] = b.x;
                    en += 1;
                }
                try api.evalAll(eval_buf[0..en]);
            }
            if (trim_off_arena) api.engine.trimFreeAbove(keep_cap);
        }

        // Drain final layer's in-flight FFN collectives before readout.
        try self.landPendingFfn(&pend_ffn_a, &hs_a, &ahead_a);
        try self.landPendingFfn(&pend_ffn_b, &hs_b, &ahead_b);

        if (self.keep_hidden) try hy4_kv.keepHidden(self.kvEnv(), req_.kvMut(), hs_b);
        fixed_ring.freeOne(&self.last_moe_acc);
        if (readout == .none and !api.engine.dryOn()) if (self.experts) |eng| if (eng.pendingReaders() > 0) {
            try api.eval(hs_b);
            eng.drainPendingReaders();
        };

        const logits = if (readout == .all) blk: {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const hs_full = try o.concat(&.{ hs_a, hs_b }, 0);
            break :blk try self.readoutStreams(hs_full, .all);
        } else try self.readoutStreams(hs_b, readout);
        errdefer if (logits.ctx != null) {
            api.free(logits);
        };
        try self.submitState(if (logits.ctx != null) logits else hs_b);
        api.free(hs_a);
        hs_a = api.none;
        api.free(hs_b);
        hs_b = api.none;
        try hy4_kv.appendHistory(self.kvEnv(), req_.kvMut(), ids);
        req_.pos += ids.len;
        if (!api.engine.dryOn()) tp_mod.logOverlapStats(ids.len);
        return logits;
    }

    /// Computes the exact post-current-chunk `historyId` tail (`<= max_ngram - 1` tokens) needed by
    /// `engram.Hash.rows` to hash `ahead_ids` against the post-chunk context without allocating or
    /// mutating `req_.history` before the current chunk completes.
    pub fn postChunkHistoryTail(
        env: hy4_kv.KvEnv,
        pre_hist: []const u32,
        cur_ids: []const u32,
        buf: *[engram_mod.max_ngram]u32,
    ) []const u32 {
        const max_tail: usize = engram_mod.max_ngram - 1;
        const total = pre_hist.len +| cur_ids.len;
        const take = @min(total, max_tail);
        const cur_take = @min(cur_ids.len, take);
        const pre_take = take - cur_take;
        if (pre_take > 0) @memcpy(buf[0..pre_take], pre_hist[pre_hist.len - pre_take ..]);
        const cur_start = cur_ids.len - cur_take;
        for (cur_ids[cur_start..], 0..) |id, i| buf[pre_take + i] = env.historyId(id);
        return buf[0..take];
    }

    fn collectDiskEngramTables(self: *const Model, tables_buf: *[16]*const engram_mod.Table) ?usize {
        const hash = self.hash orelse return null;
        const mods = hash.n_layers;
        if (mods == 0 or mods > tables_buf.len) return null;
        var found: usize = 0;
        for (self.layers[0..self.config.layers]) |*L| if (L.engram) |e| {
            const d = if (e.disk) |*tbl| tbl else return null;
            if (e.module >= mods) return null;
            tables_buf[e.module] = d;
            found += 1;
        };
        if (found != mods) return null;
        return mods;
    }

    fn allEngramCached(tables: []const *const engram_mod.Table, pf_ids: []const u32, total: usize, cols: usize) bool {
        const max_cache_rows: usize = @intCast(trellis.project_rows.NAX_ROWS_MAX);
        if (total > max_cache_rows or cols > engram_mod.MAX_COLS) return false;
        const mods = tables.len;
        var mine_buf: [max_cache_rows * engram_mod.MAX_COLS]u32 = undefined;
        for (0..mods) |mi| {
            const cache = tables[mi].cache orelse return false;
            const mine = mine_buf[0 .. total * cols];
            for (0..total) |t| @memcpy(mine[t * cols ..][0..cols], pf_ids[(t * mods + mi) * cols ..][0..cols]);
            if (!cache.hasAll(mine)) return false;
        }
        return true;
    }

    /// Live Engram host RAM (`RowCache` + packed resident `ScaleBuf`) for static-ledger headroom reconciliation.
    pub fn liveEngramHostBytes(self: *const Model) u64 {
        var total: u64 = 0;
        for (self.engram_store) |*e| {
            if (e.disk) |*d| {
                if (d.cache) |cache| {
                    total +|= engram_mod.RowCache.bytesFor(cache.keys.len, cache.wl, cache.sl);
                }
                total +|= d.residentScaleBytes();
            }
        }
        return total;
    }

    /// Adopts a carried multi-span layer-major Engram prefetch matching `(at, pf_ids, eff_span)`, or drops
    /// any stale carried prefetch and launches a fresh priority layer-major prefetch across all `K` chunks.
    pub fn adoptOrStartEngramPrefetchMacro(
        self: *Model,
        at: usize,
        pf_ids: []const u32,
        total: usize,
        span: usize,
    ) ?*engram_mod.Prefetch {
        if (total == 0 or span == 0 or api.engine.dryOn() or plan.current().mode != .off) return null;
        if (self.tap != null or self.tp_shard != null or tp_mod.on()) {
            self.dropAhead();
            return null;
        }
        const eff_span = @min(total, span);
        if (self.engram_ahead) |pf| if (!pf.isSharded() and pf.matchesSpan(at, pf_ids, eff_span)) {
            self.engram_ahead = null;
            self.engram_ahead_used += 1;
            return pf;
        };
        self.dropAhead();
        var tables_buf: [16]*const engram_mod.Table = undefined;
        const mods = self.collectDiskEngramTables(&tables_buf) orelse return null;
        const cols = self.hash.?.cols();
        if (allEngramCached(tables_buf[0..mods], pf_ids, total, cols)) return null;
        const spec = [_]engram_mod.Prefetch.Spec{.{ .at = at, .len = total, .ids = pf_ids }};
        return engram_mod.Prefetch.startLayerMajor(self.engram_pool, self.gpa, tables_buf[0..mods], &spec, cols, eff_span, true) catch null;
    }

    pub fn startEngramPrefetch(self: *Model, pf_ids: []const u32, total: usize) ?*engram_mod.Prefetch {
        return self.startEngramPrefetchAt(0, pf_ids, total);
    }

    pub fn startEngramPrefetchAt(self: *Model, at: usize, pf_ids: []const u32, total: usize) ?*engram_mod.Prefetch {
        if (total == 0 or api.engine.dryOn() or plan.current().mode != .off) return null;
        var tables_buf: [16]*const engram_mod.Table = undefined;
        const mods = self.collectDiskEngramTables(&tables_buf) orelse return null;
        const cols = self.hash.?.cols();
        if (allEngramCached(tables_buf[0..mods], pf_ids, total, cols)) return null;
        const spec = [_]engram_mod.Prefetch.Spec{.{ .at = at, .len = total, .ids = pf_ids }};
        // Priority jumps ahead of any queued normal-priority `engram_ahead` job on `engram_pool`
        // and enables parallel NVMe fan-out (`imminent = true`) for Table 0 / narrow decode ticks.
        return engram_mod.Prefetch.startPriority(self.engram_pool, self.gpa, tables_buf[0..mods], &spec, cols, total) catch null;
    }

    /// Adopts carried `self.engram_ahead` when it matches `(at, pf_ids)` with a compatible span width
    /// (`>= total` for single-span solo consumption). On non-match, wide chunks (`> verify_rows_max`)
    /// or non-ahead modes (`tap`/`tp`) cancel and free the stale carried prefetch cleanly, while
    /// narrow interleaved solo decode/verify ticks (`<= verify_rows_max`) preserve `engram_ahead`
    /// untouched (avoiding a blocking `pf.finish()` stall and keeping concurrent prefill lookahead
    /// alive) and launch their own priority prefetch ahead of it on `engram_pool`.
    pub fn adoptOrStartEngramPrefetch(self: *Model, at: usize, pf_ids: []const u32, total: usize, allow_adopt: bool) ?*engram_mod.Prefetch {
        if (total == 0 or api.engine.dryOn() or plan.current().mode != .off) return null;
        const ahead_ok = self.tap == null and self.tp_shard == null and !tp_mod.on();
        if (allow_adopt and ahead_ok) {
            if (self.engram_ahead) |pf| if (!pf.isSharded() and pf.spanLen() >= total and pf.matches(at, pf_ids)) {
                self.engram_ahead = null;
                self.engram_ahead_used += 1;
                return pf;
            };
        }
        if (!ahead_ok or total > fwd.verify_rows_max) self.dropAhead();
        return self.startEngramPrefetchAt(at, pf_ids, total);
    }

    fn startAheadEngramForCurrent(self: *Model, cur_pos: usize, pre_hist: []const u32, cur_ids: []const u32, ahead_ids: []const i32) void {
        var tail_buf: [engram_mod.max_ngram]u32 = undefined;
        const post_hist = postChunkHistoryTail(self.kvEnv(), pre_hist, cur_ids, &tail_buf);
        self.startAheadEngramAt(cur_pos + cur_ids.len, post_hist, ahead_ids, ahead_ids.len, false);
    }

    /// Launches async background Engram prefetch on `self.engram_pool` for `ahead_ids` starting at
    /// `next_pos` after `post_hist` (post-current-chunk compressed history). Strict no-op with zero I/O
    /// when `engram_pool == null`, RAM-backed Engram, dry/planning mode, tap, TP, verify, or invalid ids.
    pub fn startAheadEngramAt(
        self: *Model,
        next_pos: usize,
        post_hist: []const u32,
        ahead_ids: []const i32,
        span: usize,
        layer_major: bool,
    ) void {
        if (ahead_ids.len == 0 or span == 0) return;
        const pool = self.engram_pool orelse return;
        if (api.engine.dryOn() or plan.current().mode != .off) return;
        if (self.tap != null or self.tp_shard != null or tp_mod.on()) return;
        if (self.reqConst().verify != null) return;
        var tables_buf: [16]*const engram_mod.Table = undefined;
        const mods = self.collectDiskEngramTables(&tables_buf) orelse return;
        const hash = self.hash.?;
        const cols = hash.cols();
        const env = self.kvEnv();
        const comp = self.gpa.alloc(u32, ahead_ids.len) catch return;
        defer self.gpa.free(comp);
        for (ahead_ids, comp) |raw_id, *dst| {
            if (raw_id < 0) return;
            dst.* = env.historyId(@intCast(raw_id));
        }
        const total_words = std.math.mul(usize, std.math.mul(usize, ahead_ids.len, mods) catch return, cols) catch return;
        const pf_ids = self.gpa.alloc(u32, total_words) catch return;
        defer self.gpa.free(pf_ids);
        hash.rows(post_hist, comp, pf_ids);
        self.dropAhead();
        if (allEngramCached(tables_buf[0..mods], pf_ids, ahead_ids.len, cols)) return;
        const spec = [_]engram_mod.Prefetch.Spec{.{ .at = next_pos, .len = ahead_ids.len, .ids = pf_ids }};
        const eff_span = @min(ahead_ids.len, span);
        self.engram_ahead = if (layer_major)
            engram_mod.Prefetch.startLayerMajor(pool, self.gpa, tables_buf[0..mods], &spec, cols, eff_span, false) catch null
        else
            engram_mod.Prefetch.startWithPool(pool, self.gpa, tables_buf[0..mods], &spec, cols, eff_span) catch null;
    }

    /// Submits the state arrays that are still graphs (a ring's write after the spans, the pooled keys and open group no
    /// span read), in one batch with the forward's `logits` when it reads any: a graph keeps the chunk's inputs alive
    /// until something reads it, and the state is billed as its arrays alone (`hy4_ledger.stateBytes`). A submit, not a
    /// wait: the caller's read of the logits is the forward's one.
    pub fn submitState(self: *Model, logits: ?Arr) !void {
        const req_ = self.req();
        var pending: [1 + max_layers * hy4_kv.max_state_arrays]Arr = undefined;
        var n: usize = 0;
        if (logits) |l| {
            pending[n] = l;
            n += 1;
        }
        var arrays: [hy4_kv.max_state_arrays]Arr = undefined;
        for (req_.state[0..self.config.layers]) |*st| for (hy4_kv.stateArrays(st, &arrays)) |arr| {
            if (!api.isAvailable(arr)) {
                pending[n] = arr;
                n += 1;
            }
        };
        if (n > 0) try api.asyncEval(pending[0..n]);
    }

    /// A token id as Engram's history holds it.
    pub fn historyId(self: *const Model, id: u32) u32 {
        return self.kvEnv().historyId(id);
    }

    /// The `hc` f32 streams of `ids` before layer 0, [T, hc, D]: each the token's embedding. The caller frees them.
    pub fn embedStreams(self: *Model, ids: []const u32) !Arr {
        return self.embedStreamsWith(ids, null);
    }

    /// `embedStreams` with the image ids' rows taken from `image` [rows, D], one a row in order; it must hold one for
    /// each image id.
    pub fn embedStreamsWith(self: *Model, ids: []const u32, vision: ?VisionRows) !Arr {
        const c = self.config;
        const t: c_int = @intCast(ids.len);
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const e = if (self.embed_gpu) |g| try o.own(try g.rows(self.gpa, self.s, ids)) else if (self.embed_gather) |g| blk: {
            const rows = try self.gpa.alloc(f32, ids.len * c.dim);
            defer self.gpa.free(rows);
            try g.rows(self.gpa, ids, rows);
            // newData copies the host slice before returning.
            break :blk try o.own(try api.newData(rows.ptr, &.{ t, @intCast(c.dim) }, .float32));
        } else try o.cast(try o.take(self.embed, try o.own(try api.newData(ids.ptr, &.{t}, .uint32)), 0), .float32);
        const n_img: usize = if (vision) |vr| api.size(vr.rows) / c.dim else 0;
        const spliced = if (self.splicesImage(ids, vision)) blk: {
            const vr = vision.?;
            const total_elems = api.size(vr.rows);
            if (total_elems % c.dim != 0) return error.Hy4ImageRowsShort;
            const pick = try self.gpa.alloc(u32, ids.len);
            defer self.gpa.free(pick);
            var chunk_img_count: usize = 0;
            for (ids, pick, 0..) |id, *d, i| {
                if (id == c.image_id) {
                    d.* = @intCast(ids.len + chunk_img_count);
                    chunk_img_count += 1;
                } else d.* = @intCast(i);
            }
            const end = std.math.add(usize, vr.offset, chunk_img_count) catch return error.Hy4ImageRowsShort;
            if (end > n_img) return error.Hy4ImageRowsShort;
            const sel = try o.own(try api.newData(pick.ptr, &.{t}, .uint32));
            const img_all = try o.reshape(vr.rows, &.{ @intCast(n_img), @intCast(c.dim) });
            const img = try o.slice(img_all, 0, @intCast(vr.offset), @intCast(end));
            break :blk try o.take(try o.concat(&.{ e, try o.cast(img, .float32) }, 0), sel, 0);
        } else e;
        const hc: c_int = @intCast(c.hc_mult);
        // Copied once here: layer 0's mix, its norm and its write-back each read the streams row-contiguous.
        return o.result(try o.contiguous(try o.broadcast(try o.reshape(spliced, &.{ t, 1, @intCast(c.dim) }), &.{ t, hc, @intCast(c.dim) })));
    }

    /// The head over the streams `hs` [T, hc, D]: `.all` gives [T, vocab] f32, `.last` [1, vocab], `.none` an empty
    /// array. Reads neither the position nor the history. A tap reads the head's input on every row, whatever is read
    /// out: the rows the head takes when it serves. The caller frees the result.
    pub fn readoutStreams(self: *Model, hs: Arr, readout: Readout) !Arr {
        const exact = api.engine.exactF32();
        defer exact.end();
        const c = self.config;
        const t = api.getShape(hs)[0];
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const head_in = struct {
            fn rows(m: *Model, ops: *Ops, x: Arr) !Arr {
                return fwd.headNorm(ops, x, m.head_mix, @intCast(m.config.hc_mult), m.config.hc_eps, m.config.eps, m.final_norm);
            }
        }.rows;
        const eff_readout: Readout = if (!self.hasLmHead() and readout != .hidden_last) .none else readout;
        const all = if (self.tap != null or eff_readout == .all) try head_in(self, &o, hs) else null;
        if (self.tap) |tp| try tp.input(tp.ctx, c.layers, .head_in, all.?);
        return switch (eff_readout) {
            .none => api.none,
            .all => o.result(try self.projectLogits(&o, all.?)),
            // The read row on its own, as with no tap: a product over one row need not round as one over T.
            .last => o.result(try self.projectLogits(&o, try head_in(self, &o, try o.slice(hs, 0, t - 1, t)))),
            .hidden_last => o.result(try head_in(self, &o, try o.slice(hs, 0, t - 1, t))),
        };
    }

    /// Frees layer `l`'s request state (its latent rows, ring, pooled keys and open group): a layer-at-a-time run drops
    /// a window's state once the window has run the layer.
    pub fn releaseLayer(self: *Model, l: usize) void {
        hy4_kv.freeLayer(&self.req().state[l]);
    }

    /// `ids` is `[modules][T*cols]`: each module's table rows, position-major.
    pub const EngramRows = struct {
        ids: []u32,
        live: []f32,

        pub fn deinit(self: EngramRows, gpa: std.mem.Allocator) void {
            gpa.free(self.ids);
            gpa.free(self.live);
        }
    };

    /// The Engram table rows of each of the raw `ids`' positions' hash heads after `history` (`historyId`s), per module,
    /// and which positions are live (not a pad id, which an image id reads as). Reads nothing of the request's own
    /// history.
    pub fn engramRowsAfter(self: *Model, history: []const u32, ids: []const u32) !?EngramRows {
        return self.engramRowsAfterWithPf(self.gpa, history, ids, null);
    }

    pub fn engramRowsAfterWithPf(self: *Model, temp: std.mem.Allocator, history: []const u32, ids: []const u32, pf_ids_out: ?*?[]u32) !?EngramRows {
        const hash = self.hash orelse return null;
        const env = self.kvEnv();
        const cols = hash.cols();
        const mods = hash.n_layers;
        const comp = try temp.alloc(u32, ids.len);
        defer temp.free(comp);
        for (ids, comp) |id, *dst| dst.* = env.historyId(id);
        const mixed = try temp.alloc(u32, ids.len * mods * cols);
        var keep_mixed = false;
        defer if (!keep_mixed) temp.free(mixed);
        hash.rows(history, comp, mixed);
        const out = try temp.alloc(u32, ids.len * mods * cols);
        errdefer temp.free(out);
        for (0..ids.len) |i| for (0..mods) |m| {
            @memcpy(out[(m * ids.len + i) * cols ..][0..cols], mixed[(i * mods + m) * cols ..][0..cols]);
        };
        const live = try temp.alloc(f32, ids.len);
        for (ids, live) |id, *dst| dst.* = if (env.engramId(id) == self.config.engram.pad_id) 0 else 1;
        if (pf_ids_out) |dst| {
            dst.* = mixed;
            keep_mixed = true;
        }
        return .{ .ids = out, .live = live };
    }

    /// Rows `r0..r1` of the chunk's gated attention (`fwd.attendGated`), over the keys they read: a sliding row its
    /// window, a sparse row every key up to the selection threshold and its recalled groups' rows past it (`pooled` is
    /// then the layer's pooled keys). `in` holds the chunk's gate rows.
    fn attendSpan(self: *Model, o: *Ops, l: usize, x: Arr, p: fwd.Projected, in: fwd.SpanIn, pooled: ?Arr, win: *const SlidingRing, fresh: *const SlidingRing, fused: bool, direct_layer: bool, core_keys: ?hy4_attn.Keys, r0: c_int, r1: c_int, n: c_int, p0: c_int, tap: ?fwd.At) !Arr {
        const L = &self.layers[l];
        const req_ = self.req();
        const st = &req_.state[l];
        const kv = req_.kv;
        const env = self.kvEnv();
        const rows = r1 - r0;
        const at = p0 + r0;
        const last = p0 + r1; // keys past the span's last row are never read
        if (fused) {
            // Solo always owns the entire block. At depth zero verify has no previous ring to bind.
            const cache = if (L.indexer != null) hy4_kv.sparseKeys(kv, st) else if (p0 == 0 and rows > 1) fresh.* else win.*;
            var keys: hy4_chain.DirectKeys = .{
                .mode = .range,
                .n = n,
                .p0_mod = -1, // absolute end position across the direct-attention ABI
                .window = if (L.indexer == null) @intCast(self.config.window) else 0,
                .c = cache.c.?,
                .pe = cache.k_pe.?,
                .scales = cache.c_scales,
                .c_fresh = fresh.c,
                .pe_fresh = fresh.k_pe,
                .scales_fresh = fresh.c_scales,
                .group_size = kv.group_size,
            };
            var mask: ?Arr = null;
            if (pooled) |all| {
                const ig = self.indexerGeometry();
                const cut = @max(0, ig.group_topk * ig.ratio - p0);
                const sel = if (in.hw_pre) |hw_all| blk_hw: {
                    const q_rows = try fwd.linearF32(o, try o.slice(p.q_resid, 0, cut, rows), L.indexer.?.query);
                    break :blk_hw try fwd.recalledFromProjected(o, q_rows, try o.slice(hw_all, 0, cut, rows), all, ig, p0 + cut, n);
                } else try fwd.recalledAt(o, try o.slice(x, 0, cut, rows), try o.slice(p.q_resid, 0, cut, rows), all, L.indexer.?, ig, p0 + cut, n);
                if (self.keep_hidden) try hy4_kv.keepPicks(env, req_.kvMut(), o, l, sel.rows, sel.keep, cut, env.journals(rows));
                keys.rows = sel.rows;
                mask = sel.keep;
            }
            var solo = in;
            solo.q_raw = p.q_raw;
            return fwd.attendDirectGated(o, solo, p.q, keys, mask, L.attn, L.geometry, null);
        }
        const q_split = p.q_raw != null and api.getShape(p.q)[2] == L.geometry.rope;
        const qs = try o.slice(p.q, if (q_split) 0 else 1, r0, r1);
        const sin: fwd.SpanIn = .{ .gate = try o.slice(in.gate, 0, r0, r1), .kv_b32 = in.kv_b32, .whole = in.whole, .o_left = in.o_left, .dst = if (in.dst) |d| .{ .block = d.block, .row = r0, .suh = d.suh } else null, .index = in.index, .hw_pre = in.hw_pre, .rows_as = in.rows_as, .q_raw = if (p.q_raw) |r| try o.slice(r, 1, r0, r1) else null, .hold = in.hold };
        if (core_keys) |ck| if (rows > fwd.verify_rows_max) return self.attendSpanCore(o, l, x, p, sin, qs, pooled, ck, win.base, r0, r1, n, p0, tap);
        if (L.indexer) |iw| {
            const ig = self.indexerGeometry();
            var keys = hy4_kv.sparseKeys(kv, st);
            const thr = ig.group_topk * ig.ratio;
            const all = pooled orelse return fwd.attendGatedCausal(o, sin, qs, try hy4_kv.latentRange(kv, o, &keys, 0, last), try o.slice(keys.k_pe.?, 0, 0, last), L.attn, L.geometry, at, 0, tap);
            if (last <= thr) return fwd.attendGatedCausal(o, sin, qs, try hy4_kv.latentRange(kv, o, &keys, 0, last), try o.slice(keys.k_pe.?, 0, 0, last), L.attn, L.geometry, at, 0, tap);
            if (at < thr) {
                const cut = thr - at;
                const sel = if (sin.hw_pre) |hw_all| blk_hw: {
                    const q_rows = try fwd.linearF32(o, try o.slice(p.q_resid, 0, r0 + cut, r1), iw.query);
                    break :blk_hw try fwd.recalledFromProjected(o, q_rows, try o.slice(hw_all, 0, r0 + cut, r1), all, ig, thr, n);
                } else try fwd.recalledAt(o, try o.slice(x, 0, r0 + cut, r1), try o.slice(p.q_resid, 0, r0 + cut, r1), all, iw, ig, thr, n);
                const do_journal = env.journals(n - p0);
                if (self.keep_hidden and (last == n or do_journal)) try hy4_kv.keepPicksSpan(env, req_.kvMut(), o, l, sel.rows, sel.keep, r0, cut, last == n, do_journal);
                const flat = try o.reshape(sel.rows, &.{(rows - cut) * fwd.selectedWidth(sel.rows)});
                return fwd.attendStraddleGated(o, sin, qs, cut, try hy4_kv.latentRange(kv, o, &keys, 0, thr), try o.slice(keys.k_pe.?, 0, 0, thr), at, try hy4_kv.latentAt(kv, o, &keys, flat), try o.take(keys.k_pe.?, flat, 0), sel.keep, L.attn, L.geometry, tap);
            }
            const sel = if (sin.index != null and r0 >= sin.index.?.r0)
                try fwd.recalledPrepared(o, sin.index.?, r0, r1, api.getShape(all)[0], ig, at, n)
            else if (sin.hw_pre) |hw_all| blk_hw: {
                const q_rows = try fwd.linearF32(o, try o.slice(p.q_resid, 0, r0, r1), iw.query);
                break :blk_hw try fwd.recalledFromProjected(o, q_rows, try o.slice(hw_all, 0, r0, r1), all, ig, at, n);
            } else try fwd.recalledAt(o, try o.slice(x, 0, r0, r1), try o.slice(p.q_resid, 0, r0, r1), all, iw, ig, at, n);
            const do_journal = env.journals(n - p0);
            if (self.keep_hidden and (last == n or do_journal)) try hy4_kv.keepPicksSpan(env, req_.kvMut(), o, l, sel.rows, sel.keep, r0, 0, last == n, do_journal);
            if (direct_layer) {
                const dk: hy4_chain.DirectKeys = .{
                    .c = keys.c.?,
                    .pe = keys.k_pe.?,
                    .scales = keys.c_scales,
                    .rows = sel.rows,
                    .mode = .picks,
                    .n = fwd.selectedWidth(sel.rows),
                    .group_size = kv.group_size,
                };
                if (hy4_chain.steelDirectKeysValid(o.s, dk, L.geometry.latent, L.geometry.rope, rows)) {
                    return fwd.attendDirectGated(o, sin, qs, dk, sel.keep, L.attn, L.geometry, tap);
                }
            }
            var qs_fb = qs;
            var sin_fb = sin;
            if (q_split) {
                const prefix = try o.slice(sin.q_raw.?, 2, 0, L.geometry.nope);
                qs_fb = try o.concat(&.{ prefix, try o.transpose(qs, &.{ 1, 0, 2 }) }, 2);
                if (rows > 1) sin_fb.q_raw = null;
            }
            const flat = try o.reshape(sel.rows, &.{rows * fwd.selectedWidth(sel.rows)});
            return fwd.attendRowsGated(o, sin_fb, qs_fb, try hy4_kv.latentAt(kv, o, &keys, flat), try o.take(keys.k_pe.?, flat, 0), sel.keep, L.attn, L.geometry, tap);
        }
        const w: c_int = @intCast(self.config.window);
        if (direct_layer) {
            const dk: hy4_chain.DirectKeys = if (rows == 1) .{
                .c = win.c.?,
                .pe = win.k_pe.?,
                .scales = win.c_scales,
                .mode = .range,
                .n = w,
                .group_size = kv.group_size,
            } else .{
                .c = win.c.?,
                .pe = win.k_pe.?,
                .scales = win.c_scales,
                .c_fresh = fresh.c,
                .pe_fresh = fresh.k_pe,
                .scales_fresh = fresh.c_scales,
                .mode = .ring,
                .n = w,
                .p0_mod = @mod(at, w),
                .window = w,
                .group_size = kv.group_size,
            };
            if (hy4_chain.steelDirectKeysValid(o.s, dk, L.geometry.latent, L.geometry.rope, rows)) {
                return fwd.attendDirectGated(o, sin, qs, dk, null, L.attn, L.geometry, tap);
            }
        }
        var qs_fb = qs;
        var sin_fb = sin;
        if (q_split) {
            const prefix = try o.slice(sin.q_raw.?, 2, 0, L.geometry.nope);
            qs_fb = try o.concat(&.{ prefix, try o.transpose(qs, &.{ 1, 0, 2 }) }, 2);
            if (rows > 1) sin_fb.q_raw = null;
        }
        if (win.unordered) {
            // A decode row reads every row the ring holds, in ring order: the keys carry their positions already.
            const k = @min(n, w);
            const keys_c = try hy4_kv.latentRange(kv, o, win, 0, k);
            const keys_pe = try o.slice(win.k_pe.?, 0, 0, k);
            if (n > w) return fwd.attendGatedFull(o, sin_fb, qs_fb, keys_c, keys_pe, L.attn, L.geometry, k - 1, tap);
            return fwd.attendGatedCausal(o, sin_fb, qs_fb, keys_c, keys_pe, L.attn, L.geometry, k - 1, 0, tap);
        }
        const s0: c_int = @max(0, at - w + 1);
        const c_win = try hy4_kv.latentRange(kv, o, win, s0 - win.base, last - win.base);
        const pe_win = try o.slice(win.k_pe.?, 0, s0 - win.base, last - win.base);
        if (fwd.isVerifyBlock(rows)) return fwd.attendGatedRing(o, sin_fb, qs_fb, c_win, pe_win, L.attn, L.geometry, at - s0, w, at, tap);
        return fwd.attendGatedCausal(o, sin_fb, qs_fb, c_win, pe_win, L.attn, L.geometry, at - s0, w, tap);
    }

    /// `attendSpan`'s rows in the matrix-unit core (`hy4_attn`) over `ck`, the chunk's keys at the dequantize's width
    /// (`coreKeys`, whose first row is position `base` on a sliding layer): the same keys each row reads in the chain, and
    /// on a sparse layer past its selection the picks read from the layer's rows where they lie.
    fn attendSpanCore(self: *Model, o: *Ops, l: usize, x: Arr, p: fwd.Projected, sin: fwd.SpanIn, qs: Arr, pooled: ?Arr, ck: hy4_attn.Keys, base: c_int, r0: c_int, r1: c_int, n: c_int, p0: c_int, tap: ?fwd.At) !Arr {
        const L = &self.layers[l];
        const req_ = self.req();
        const at = p0 + r0;
        const last = p0 + r1; // keys past the span's last row are never read
        if (L.indexer) |iw| {
            const ig = self.indexerGeometry();
            const thr = ig.group_topk * ig.ratio;
            const all = pooled orelse return fwd.attendCoreGated(o, sin, qs, .{ .range = .{ .keys = try hy4_kv.keysTo(o, ck, 0, last), .p0 = at, .window = 0 } }, L.attn, L.geometry, tap);
            if (last <= thr) return fwd.attendCoreGated(o, sin, qs, .{ .range = .{ .keys = try hy4_kv.keysTo(o, ck, 0, last), .p0 = at, .window = 0 } }, L.attn, L.geometry, tap);
            const env = self.kvEnv();
            const do_journal = env.journals(n - p0);
            if (at < thr) {
                const cut = thr - at;
                const sel = try fwd.recalledAt(o, try o.slice(x, 0, r0 + cut, r1), try o.slice(p.q_resid, 0, r0 + cut, r1), all, iw, ig, thr, n);
                if (self.keep_hidden and (last == n or do_journal)) try hy4_kv.keepPicksSpan(env, req_.kvMut(), o, l, sel.rows, sel.keep, r0, cut, last == n, do_journal);
                return fwd.attendCoreGated(o, sin, qs, .{ .straddle = .{ .cut = cut, .range = .{ .keys = try hy4_kv.keysTo(o, ck, 0, thr), .p0 = at, .window = 0 }, .picks = .{ .keys = ck, .rows = sel.rows, .keep = sel.keep } } }, L.attn, L.geometry, tap);
            }
            const sel = if (sin.index != null and r0 >= sin.index.?.r0)
                try fwd.recalledPrepared(o, sin.index.?, r0, r1, api.getShape(all)[0], ig, at, n)
            else
                try fwd.recalledAt(o, try o.slice(x, 0, r0, r1), try o.slice(p.q_resid, 0, r0, r1), all, iw, ig, at, n);
            if (self.keep_hidden and (last == n or do_journal)) try hy4_kv.keepPicksSpan(env, req_.kvMut(), o, l, sel.rows, sel.keep, r0, 0, last == n, do_journal);
            return fwd.attendCoreGated(o, sin, qs, .{ .picks = .{ .keys = ck, .rows = sel.rows, .keep = sel.keep } }, L.attn, L.geometry, tap);
        }
        const w: c_int = @intCast(self.config.window);
        const s0: c_int = @max(0, at - w + 1);
        return fwd.attendCoreGated(o, sin, qs, .{ .range = .{ .keys = try hy4_kv.keysTo(o, ck, s0 - base, last - base), .p0 = at - s0, .window = w } }, L.attn, L.geometry, tap);
    }

    /// The state of a request `n` rows deep, reserved for `reach`, as a dry recording leaves it, made without the forwards
    /// that would reach it (docs/bill_redesign.md, "State is dry too"). Only inside a dry recording: its stores hold no bytes.
    pub fn dryState(self: *Model, n: usize, reach: usize) !void {
        if (!api.engine.dryOn()) return error.Hy4DryStateNotDry;
        self.reset();
        errdefer self.reset();
        try self.reserveFor(@max(n, reach));
        const req_ = self.req();
        const g = self.config.indexer.group;
        for (req_.state[0..self.config.layers], 0..) |*st, l| {
            if (self.layers[l].indexer == null) {
                st.ensureSliding().ring = @intCast(n);
                continue;
            }
            const sp = st.ensureSparse();
            sp.rows.?.used = n;
            if (sp.pooled) |*p| p.used = n / g;
            if (n % g > 0) sp.open = try hy4_kv.headRows(sp.open_buf.?, n % g, self.s);
        }
        try req_.history.appendNTimes(req_.gpa orelse self.gpa, self.historyId(0), n);
        req_.pos = n;
    }

    pub fn dryHandover(self: *Model) !void {
        return hy4_kv.dryHandover(self.kvEnv(), self.req().kvMut());
    }

    pub fn storesExceed(self: *const Model, reach: usize) bool {
        return hy4_kv.storesExceed(self.kvEnv(), self.reqConst().kvConst(), reach);
    }

    pub fn forwardReserveGoal(self: *Model, r: *Request, end_tokens: usize, add_rows: usize) usize {
        if (end_tokens > 0) r.end_bound = end_tokens;
        const bound = if (end_tokens > 0) end_tokens else r.end_bound;
        if (self.plans == null and bound == 0) return 0;
        if (!r.needsReserveFor(self, r.pos +| add_rows)) return 0;
        return r.reserveGoal(self, add_rows, bound);
    }

    pub fn reserveFor(self: *Model, reach: usize) !void {
        const req_ = self.req();
        try hy4_kv.reserveStoresAndBlocks(self.kvEnv(), req_.kvMut(), reach);
        if (self.bound != null and !self.isParkedSeat(req_) and (self.plans != null or self.logits_fixed[0] != null)) {
            try self.makeRequestLogits(req_);
        }
    }

    pub fn keepLivePoint(self: *Model) !void {
        const req_ = try self.liveReq();
        return hy4_kv.keepLivePoint(self.kvEnv(), req_.kvMut());
    }

    pub fn dropLive(self: *Model) void {
        self.req().dropLive();
    }

    pub fn releasePoint(self: *Model, p: *const Point) void {
        self.req().releasePoint(p);
    }

    pub fn holdsPoint(self: *const Model, p: *const Point) bool {
        return self.reqConst().holdsPoint(p);
    }

    pub fn point(self: *Model) !Point {
        const req_ = try self.liveReq();
        return hy4_kv.point(self.kvEnv(), req_.kvMut());
    }

    pub fn pointArrays(self: *const Model, p: *const Point, out: [][hy4_kv.point_arrays]?Arr) !void {
        const req_ = try self.liveReqConst();
        return hy4_kv.pointArrays(self.kvEnv(), req_.kvConst(), p, out);
    }

    pub fn rollbackPoint(self: *Model, p: *const Point, for_rows: usize) !void {
        const req_ = try self.liveReq();
        if (!req_.holdsPoint(p)) return error.Hy4PointMismatch;
        const n = self.config.layers;
        const arrays = hy4_kv.heldBlocks(n, &req_.point_fixed[p.slot], &p.held);
        return self.rollbackFrom(.{ .pos = p.pos, .arrays = arrays[0..n], .hidden = if (p.hidden) req_.point_hidden[p.slot] else null, .open_rows = p.open[0..n] }, for_rows);
    }

    pub fn rollbackFrom(self: *Model, p: Back, for_rows: usize) !void {
        var mutated = false;
        errdefer if (mutated) self.reset();
        try hy4_kv.rollbackFrom(self.kvEnv(), self.req().kvMut(), p, for_rows, &mutated);
    }

    pub fn capturePoint(self: *const Model, out: [][hy4_kv.point_arrays]?Arr) !void {
        const req_ = try self.liveReqConst();
        return hy4_kv.capturePoint(self.kvEnv(), req_.kvConst(), out);
    }

    pub fn captureFixed(self: *const Model, out: [][hy4_kv.point_arrays]?Arr) !void {
        const req_ = try self.liveReqConst();
        return hy4_kv.captureFixed(self.kvEnv(), req_.kvConst(), out);
    }

    pub fn captureRows(self: *const Model, out: [][hy4_kv.point_arrays]?Arr, pos: usize) !void {
        const req_ = try self.liveReqConst();
        return hy4_kv.captureRows(self.kvEnv(), req_.kvConst(), out, pos);
    }

    pub fn restorePoint(self: *Model, from: []const [hy4_kv.point_arrays]?Arr, pos: usize, ids: []const u32) !void {
        if (ids.len < pos) return error.Hy4PointMismatch;
        try self.restoreArrays(from, pos);
        errdefer self.reset();
        try hy4_kv.appendHistory(self.kvEnv(), self.req().kvMut(), ids[0..pos]);
    }

    pub fn restoreBegin(self: *Model, kv: kv_quant.KVQuantConfig, pos: usize) !void {
        const req_ = try self.liveReq();
        if (!api.isStream(self.s)) return error.Hy4RestoreOffEngine;
        const reach = req_.reach;
        if (std.meta.eql(kv, req_.kv)) hy4_kv.empty(self.config.layers, req_.kvMut()) else self.reset();
        errdefer self.reset();
        req_.kv = kv;
        try hy4_kv.dropSharedBlocks(self.config.layers, req_.kvMut());
        try self.reserveFor(@max(pos, reach));
    }

    pub fn restoreDest(self: *Model, l: usize, field: usize, row: usize, dtype: api.Dtype, shape: []const c_int) ![]u8 {
        const req_ = try self.liveReq();
        return hy4_kv.restoreDest(self.kvEnv(), req_.kvMut(), l, field, row, dtype, shape);
    }

    pub fn restoreEnd(self: *Model, pos: usize, ids: []const u32, rows: []const [hy4_kv.point_arrays]usize) !void {
        const req_ = try self.liveReq();
        errdefer self.reset();
        return hy4_kv.restoreEnd(self.kvEnv(), req_.kvMut(), pos, ids, rows);
    }

    pub fn mark(self: *Model) !Mark {
        return hy4_kv.mark(self.kvEnv(), self.req().kvMut());
    }

    pub fn markSpan(self: *Model, max_rows: usize) !Mark {
        const prev_phase = beginPass(.mtp_verify, 1, max_rows);
        defer _ = api.engine.setPassPhase(prev_phase);
        return hy4_kv.markSpan(self.kvEnv(), self.req().kvMut(), max_rows);
    }

    pub fn dropMark(self: *Model, mk: *Mark) void {
        hy4_kv.dropMark(self.req().kvMut(), mk);
    }

    /// The state at `mk`, then the rows `replay` (the verdict's pending token and accepted drafts) run again from it
    /// (`hy4_plan.run`, on the arena where the load planned the replay): the request as a serial run of those rows
    /// leaves it, the rows, rings, open groups and Engram history. The mark stays valid for another rollback.
    pub fn rollbackTo(self: *Model, mk: *const Mark, replay: []const u32) !void {
        const prev_phase = beginPass(.mtp_verify, 1, self.req().pos -| mk.pos);
        defer _ = api.engine.setPassPhase(prev_phase);
        const req_ = self.req();
        if (!req_.marked or mk.epoch != req_.epoch) return error.Hy4PointMismatch;
        if (mk.span > 0 and (req_.pos < mk.pos or req_.pos - mk.pos > mk.span)) return error.Hy4PointMismatch;
        const n = self.config.layers;
        const arrays = hy4_kv.heldBlocks(n, &req_.mark_fixed, &mk.held);
        // A verify's rollback stays inside its request, whose reservation stands (`reach`): nothing to trim.
        try self.rollbackFrom(.{ .pos = mk.pos, .arrays = arrays[0..n], .hidden = if (mk.hidden) req_.mark_hidden else null, .open_rows = mk.open[0..n], .ring_span = mk.span > 0 }, @max(req_.pos, req_.reach));
        if (replay.len > 0) api.free(try @import("hy4_plan.zig").run(self, replay, null, .none));
    }

    pub fn keepRowsApplies(self: *const Model, mk: *const Mark, keep: usize) bool {
        return hy4_kv.keepRowsApplies(self.kvEnv(), self.reqConst().kvConst(), mk, keep);
    }

    pub fn keepRows(self: *Model, mk: *const Mark, keep: usize) !void {
        const prev_phase = beginPass(.mtp_verify, 1, self.req().pos -| mk.pos);
        defer _ = api.engine.setPassPhase(prev_phase);
        const req_ = self.req();
        if (!self.keepRowsApplies(mk, keep)) return error.Hy4PointMismatch;
        errdefer self.reset();
        return hy4_kv.keepRows(self.kvEnv(), req_.kvMut(), mk, keep);
    }

    /// Infers the KV quantization scheme of a point snapshot across all layers:
    /// under `sym_i8_gs16` at `pos == 0`, sparse layers (such as layer 0 on Hy4.1-Flash) have
    /// null arrays while sliding layers retain their `c_scales` ring (`row[2] != null`).
    pub fn snapshotKvQuant(from: []const [hy4_kv.point_arrays]?Arr, fallback: kv_quant.KVQuantConfig) kv_quant.KVQuantConfig {
        var has_dense = false;
        for (from) |row| {
            if (row[2] != null) return kv_quant.KVQuantConfig.symI8();
            if (row[0] != null) has_dense = true;
        }
        return if (has_dense) .dense else fallback;
    }

    fn restoreArrays(self: *Model, from: []const [hy4_kv.point_arrays]?Arr, pos: usize) !void {
        const req_ = try self.liveReq();
        const n = self.config.layers;
        if (from.len != n) return error.Hy4PointMismatch;
        // The latent's width is the point's: scales are kept only at the 8-bit width.
        const kv = snapshotKvQuant(from, req_.kv);
        const reach = req_.reach;
        if (std.meta.eql(kv, req_.kv)) hy4_kv.empty(n, req_.kvMut()) else self.reset();
        errdefer self.reset();
        req_.kv = kv;
        try self.reserveFor(@max(pos, reach));
        try hy4_kv.fillRestoredArrays(self.kvEnv(), req_.kvMut(), from, pos);
    }

    /// The rows a chunk's spans run at past its closed `groups` (`loop_span`): the widest halving of `span_rows` whose
    /// indexer scores stay under 32 MB, else `span`.
    fn spanWidth(self: *const Model, span: c_int, groups: c_int, p0: c_int) c_int {
        var ws = self.span_rows;
        while (ws > span and @as(i64, ws) * @as(i64, groups) * 4 > 32 * 1024 * 1024) ws = @divTrunc(ws, 2);
        const ig = self.indexerGeometry();
        const thr = ig.group_topk * ig.ratio;
        if (ws > span and @rem(ws, span) == 0 and (p0 >= thr or @rem(thr - p0, ws) == 0)) return ws;
        return span;
    }

    pub fn indexerGeometry(self: *const Model) fwd.IndexerGeometry {
        const c = self.config;
        return .{
            .rotary = self.reqConst().rotary(),
            .heads = @intCast(c.indexer.heads),
            .dim = @intCast(c.indexer.head_dim),
            .rope = @intCast(c.rope_dim),
            .ratio = @intCast(c.indexer.group),
            .group_topk = @intCast(c.indexer.group_topk),
            .theta = @floatCast(c.sparse_rope.theta),
            .eps = c.eps,
        };
    }

    /// One layer over the streams `hs` [T, n, D] of the new rows `p0..n` (`t` of them, their Engram `rows`); the result
    /// is a new array the caller owns.
    pub fn passLayer(self: *Model, l: usize, hs: Arr, rows: ?EngramRows, t: c_int, n: c_int, p0: c_int) !Arr {
        return (try self.passLayerWith(l, hs, null, rows, t, n, p0, false, null)).hs;
    }

    /// A layer's streams out, and the next layer's attention mix of them when the layer's last launch ran it.
    pub const Passed = struct { hs: Arr, next: ?fwd.Mixed };

    /// `passLayer` reading `pre`, layer `l`'s attention mix of `hs` when the layer before ran it, and running layer
    /// `l + 1`'s in its write-back where it can (no Engram delta comes between). The caller frees both results.
    fn passLayerAhead(self: *Model, l: usize, hs: Arr, pre: ?fwd.Mixed, rows: ?EngramRows, t: c_int, n: c_int, p0: c_int, engram_pf: ?*engram_mod.Prefetch) !Passed {
        const ahead = l + 1 < self.config.layers and (self.layers[l + 1].engram == null or rows == null);
        return self.passLayerWith(l, hs, pre, rows, t, n, p0, ahead, engram_pf);
    }

    fn passLayerWith(self: *Model, l: usize, hs: Arr, pre: ?fwd.Mixed, rows: ?EngramRows, t: c_int, n: c_int, p0: c_int, ahead: bool, engram_pf: ?*engram_mod.Prefetch) !Passed {
        const exact = api.engine.exactF32();
        defer exact.end();
        const front = try self.layerFrontWith(l, hs, pre, rows, t, n, p0, null, engram_pf);
        defer front.deinit();
        return self.finishLayer(l, front, ahead);
    }

    pub fn finishLayer(self: *Model, l: usize, front: Front, ahead: bool) !Passed {
        const c = self.config;
        const next: ?fwd.NextMix = if (ahead) .{ .mix = self.layers[l + 1].mix_attn, .n = @intCast(c.hc_mult), .magnitude = c.hc_magnitude, .eps = c.hc_eps, .norm_eps = c.eps, .norm_w = self.layers[l + 1].input_norm } else null;
        const fy = try hy4_moe.ffnFor(self.moeCtx(), l, front.x, .{ .h = front.mid, .post = front.post, .next = next });
        if (fy.expanded) return .{ .hs = fy.y, .next = fy.next };
        defer api.free(fy.y);
        return .{ .hs = try self.layerBack(front, fy.y), .next = null };
    }

    /// What a layer's FFN and write-back read of one piece: the streams after the attention, the FFN mix's post weights
    /// and the FFN input.
    pub const Front = struct {
        mid: Arr,
        post: Arr,
        x: Arr,

        pub fn deinit(self: Front) void {
            inline for (.{ self.mid, self.post, self.x }) |a| api.free(a);
        }
    };

    /// `passLayer`'s phases 0 to 3: Engram, the attention and the FFN's mix and norm. A layer-major run takes the FFN of
    /// several pieces together (`ffnBatch`) between this and `layerBack`.
    pub fn layerFront(self: *Model, l: usize, hs: Arr, rows: ?EngramRows, t: c_int, n: c_int, p0: c_int) !Front {
        return self.layerFrontWith(l, hs, null, rows, t, n, p0, null, null);
    }

    pub fn gatherDiskEngramAt(self: *Model, d: *const engram_mod.Table, at: usize, module: usize, chunk_idx: usize, mine: []const u32, pf: ?*engram_mod.Prefetch) !Arr {
        if (api.engine.dryOn()) return d.dequantDry(self.gpa, mine.len, self.s);
        if (pf) |p| {
            if (p.take(at, module, chunk_idx)) |raw| {
                defer raw.deinit(self.gpa);
                return d.dequant(raw, mine.len, self.s);
            } else |e| if (e == error.EngramReadTimeout) return e;
        }
        if (try d.tryReadCached(self.gpa, mine)) |raw| {
            defer raw.deinit(self.gpa);
            return d.dequant(raw, mine.len, self.s);
        }
        return d.gather(self.gpa, mine, self.s);
    }

    pub fn engramDeltaWith(self: *Model, l: usize, hs: Arr, rows: ?EngramRows, t: c_int, pf: ?*engram_mod.Prefetch) !Arr {
        const e = self.layers[l].engram orelse return hs;
        const r = rows orelse return hs;
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const cols: c_int = @intCast(self.hash.?.cols());
        const n_ids: usize = @intCast(t * cols);
        const mine = r.ids[e.module * n_ids ..][0..n_ids];
        const gathered = if (e.disk) |*d|
            try o.own(try self.gatherDiskEngramAt(d, 0, e.module, 0, mine, pf))
        else
            try o.take(e.table, try o.own(try api.newData(mine.ptr, &.{t * cols}, .uint32)), 0);
        const table_rows = try o.reshape(gathered, &.{ t, cols, @intCast(self.config.engram.head_dim) });
        const live = try o.own(try api.newData(r.live.ptr, &.{t}, .float32));
        return o.result(try fwd.engramAdd(&o, hs, table_rows, live, e.tensors, null));
    }

    pub const PackedAttn = struct {
        y: Arr = api.none,
        unnormed: bool = false,

        pub fn deinit(self: *PackedAttn) void {
            if (self.y.ctx != null) {
                api.free(self.y);
                self.y = api.none;
            }
        }
    };

    pub const FrontIn = struct {
        h: Arr,
        post_a: Arr,
        x: Arr,
        x_bf: ?Arr,
        p: fwd.Projected,
        gate: Arr,
        keys: ?Arr,
        gated: ?*Arr = null,
    };

    const AttnMode = enum { sync, async_tp_local, packed_wide };

    const EngramSlice = struct {
        table_rows: Arr,
        live: []const f32,
    };

    const AttnLocal = struct {
        h: Arr = api.none,
        post_a: Arr = api.none,
        y: Arr = api.none,
        fuse_o_norm: bool = false,
        o_left: fwd.OLeft = .normed,
        joined_done: bool = false,

        fn deinit(self: *AttnLocal) void {
            if (self.h.ctx != null) {
                api.free(self.h);
                self.h = api.none;
            }
            if (self.post_a.ctx != null) {
                api.free(self.post_a);
                self.post_a = api.none;
            }
            if (self.y.ctx != null) {
                api.free(self.y);
                self.y = api.none;
            }
        }
    };

    /// `layerFront` with `pre`, the attention mix and norm of `hs` the layer before ran (no Engram delta between).
    pub fn layerFrontWith(self: *Model, l: usize, hs: Arr, pre: ?fwd.Mixed, rows: ?EngramRows, t: c_int, n: c_int, p0: c_int, joined: ?FrontIn, engram_pf: ?*engram_mod.Prefetch) !Front {
        return self.layerFrontWithChunk(l, hs, pre, rows, t, n, p0, joined, engram_pf, @intCast(p0), 0, true);
    }

    /// Runs Phases 1 and 2 (attention + `W_o`) for one segment of a packed wide prefill, returning only
    /// `[t, D]` `y` (`unnormed == true` when `post_proj_norm` is deferred for one whole-batch `expandNormMixNorm`,
    /// false when already post-normed to f32). Avoids per-request `[t, HC, D]` expansion and 3-way front concats.
    pub fn layerAttnPacked(self: *Model, l: usize, hs: Arr, pre: fwd.Mixed, t: c_int, n: c_int, p0: c_int) !PackedAttn {
        var attn = try self.layerAttnPhase(l, hs, pre, null, t, n, p0, null, null, @intCast(p0), 0, .packed_wide, null, true);
        defer attn.deinit();
        const y = attn.y;
        attn.y = api.none;
        return .{ .y = y, .unnormed = attn.fuse_o_norm };
    }

    /// `layerFrontWith` with explicit Engram prefetch grid position `pf_at`, multi-span chunk index
    /// `pf_chunk`, and `save_picks` control (for layer-major macro prefill sub-chunks).
    pub fn layerFrontWithChunk(self: *Model, l: usize, hs: Arr, pre: ?fwd.Mixed, rows: ?EngramRows, t: c_int, n: c_int, p0: c_int, joined: ?FrontIn, engram_pf: ?*engram_mod.Prefetch, pf_at: usize, pf_chunk: usize, save_picks: bool) !Front {
        var attn = try self.layerAttnPhase(l, hs, pre, rows, t, n, p0, joined, engram_pf, pf_at, pf_chunk, .sync, null, save_picks);
        defer attn.deinit();
        if (attn.joined_done) return .{ .mid = none, .post = none, .x = none };
        const exact = api.engine.exactF32();
        defer exact.end();
        const at: ?fwd.At = if (self.tap) |tp| .{ .tap = tp, .layer = l } else null;
        const c = self.config;
        const L = &self.layers[l];
        const hc: c_int = @intCast(c.hc_mult);
        // Phase 3: the attention write-back, the FFN mix and norm.
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const em = if (attn.fuse_o_norm)
            try fwd.expandNormMixNorm(&o, attn.h, attn.post_a, attn.y, L.attn.post_norm, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm)
        else
            try fwd.expandWhole(&o, attn.h, attn.post_a, attn.y, attn.o_left, L.attn, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm);
        try fwd.At.input(at, .ffn_in, em.mixed.x);
        var front: Front = .{ .mid = api.none, .post = api.none, .x = api.none };
        errdefer front.deinit();
        try api.set(&front.mid, em.m);
        try api.set(&front.post, em.mixed.post);
        try api.set(&front.x, em.mixed.x);
        return front;
    }

    fn layerAttnPhase(
        self: *Model,
        l: usize,
        hs: Arr,
        pre: ?fwd.Mixed,
        rows: ?EngramRows,
        t: c_int,
        n: c_int,
        p0: c_int,
        joined: ?FrontIn,
        engram_pf: ?*engram_mod.Prefetch,
        pf_at: usize,
        pf_chunk: usize,
        mode: AttnMode,
        engram_slice: ?EngramSlice,
        save_picks: bool,
    ) !AttnLocal {
        const keep_was = self.keep_hidden;
        if (!save_picks) self.keep_hidden = false;
        defer self.keep_hidden = keep_was;
        // The head, the router, the mixes, the indexer, Engram and the attention's f32 products are held to f32.
        const exact = api.engine.exactF32();
        defer exact.end();
        const at: ?fwd.At = if (self.tap) |tp| .{ .tap = tp, .layer = l } else null;
        const c = self.config;
        const L = &self.layers[l];
        const req_ = self.req();
        const st = &req_.state[l];
        const kv = req_.kv;
        const env = self.kvEnv();
        const hc: c_int = @intCast(c.hc_mult);
        var keep: Ops = .{ .s = self.s };
        defer keep.deinit();
        // Phase 1/2 temporaries (projections, window/core keys, gate, prepared index) that die once the spans and
        // ring write finish, before W_o and Phase 3 allocate `y`, `mid`, `post_f`, `fx`.
        var attn_held: Ops = .{ .s = self.s };
        defer attn_held.deinit();
        // Phase 1: Engram, the attention mix and norm, the projections; the state appends.
        req_.version += 1;
        var h: Arr = undefined;
        var post_a: Arr = undefined;
        var x: Arr = undefined;
        var x_bf: ?Arr = null;
        var p: fwd.Projected = undefined;
        var pooled: ?Arr = null;
        var hw_pre: ?Arr = null;
        // A sliding layer's new rows at the stored width, written to its ring once the spans have read the window.
        var fresh: SlidingRing = .{};
        var ring_c: ?Arr = null;
        var ring_pe: ?Arr = null;
        var ring_written = false;
        // Phase 0: Engram's delta into the streams, in a scope of its own.
        var with_engram = hs;
        if (joined == null) if (L.engram) |e| {
            if (engram_slice) |es| {
                var o: Ops = .{ .s = self.s };
                defer o.deinit();
                const live = try o.own(try api.newData(es.live.ptr, &.{t}, .float32));
                with_engram = try keep.own(try o.result(try fwd.engramAdd(&o, hs, es.table_rows, live, e.tensors, at)));
            } else if (rows) |r| {
                var o: Ops = .{ .s = self.s };
                defer o.deinit();
                const cols: c_int = @intCast(self.hash.?.cols());
                const n_ids: usize = @intCast(t * cols);
                const mine = r.ids[e.module * n_ids ..][0..n_ids];
                const gathered = if (e.disk) |*d|
                    try o.own(try self.gatherDiskEngramAt(d, pf_at, e.module, pf_chunk, mine, engram_pf))
                else
                    try o.take(e.table, try o.own(try api.newData(mine.ptr, &.{t * cols}, .uint32)), 0);
                const table_rows = try o.reshape(gathered, &.{ t, cols, @intCast(c.engram.head_dim) });
                const live = try o.own(try api.newData(r.live.ptr, &.{t}, .float32));
                with_engram = try keep.own(try o.result(try fwd.engramAdd(&o, hs, table_rows, live, e.tensors, at)));
            }
        };
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const hh = if (joined) |j| j.h else with_engram;
            var xx: Arr = undefined;
            var a_post: Arr = undefined;
            var share_bf = false;
            var xx_bf: Arr = undefined;
            var pp: fwd.Projected = undefined;
            var keys_row: ?Arr = null;
            if (joined) |j| {
                xx = j.x;
                a_post = j.post_a;
                share_bf = j.x_bf != null;
                xx_bf = j.x_bf orelse xx;
                pp = j.p;
                keys_row = j.keys;
            } else {
                const a = pre orelse try fwd.mixNorm(&o, hh, L.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.input_norm);
                xx = a.x;
                a_post = a.post;
                share_bf = t > 1 and at == null and fwd.linearInputDtype(L.attn.q_a) == .bfloat16 and
                    fwd.linearInputDtype(L.attn.kv_a) == .bfloat16 and fwd.linearInputDtype(L.attn.gate) == .bfloat16;
                xx_bf = if (share_bf) try o.cast(xx, .bfloat16) else xx;
                // The latent only goes to the cache (BF16), unless a tap reads it as the norm gives it.
                const q_dt: api.Dtype = if (t > 1 and at == null and L.indexer == null and fwd.linearInputDtype(L.attn.q_b) == .bfloat16) .bfloat16 else .float32;
                var into_dst: ?hy4_front.Into = null;
                if (at == null and api.isStream(self.s)) {
                    if (kv.scheme == .off) {
                        if (L.indexer != null) {
                            const sp = st.ensureSparse();
                            if (sp.rows == null) sp.rows = row_store.Store.init(&.{
                                .{ .cols = @intCast(L.geometry.latent), .dtype = .bfloat16 },
                                .{ .cols = @intCast(L.geometry.rope), .dtype = .bfloat16 },
                            }, hy4_kv.rows_grow_div);
                            const r = &sp.rows.?;
                            try r.reserveAppend(@intCast(t), o.s);
                            into_dst = .{ .c_dst = r.buf(0), .k_dst = r.buf(1), .start_row = @intCast(r.used), .ring_len = 0 };
                        } else if (t == 1) {
                            const sl = st.ensureSliding();
                            const w_len: c_int = @intCast(c.window);
                            if ((sl.c == null or sl.k_pe == null) and api.isStream(self.s) and api.engine.arenaActive()) {
                                api.engine.setRefusal("hy4_model: lazy ring buffer allocation refused during an active arena execution");
                                return error.FixedBlocksHeld;
                            }
                            if (sl.c == null) sl.c = (try tensor_pages.ringBuffer(&.{ w_len, L.geometry.latent }, .bfloat16, self.s)).array;
                            if (sl.k_pe == null) sl.k_pe = (try tensor_pages.ringBuffer(&.{ w_len, L.geometry.rope }, .bfloat16, self.s)).array;
                            into_dst = .{ .c_dst = sl.c.?, .k_dst = sl.k_pe.?, .start_row = p0, .ring_len = w_len };
                        }
                    } else if (kv.scheme == .sym_i8 and kv.group_size == 16 and @rem(L.geometry.latent, 16) == 0) {
                        const groups = @divExact(L.geometry.latent, @as(c_int, @intCast(kv.group_size)));
                        if (L.indexer != null) {
                            const sp = st.ensureSparse();
                            if (sp.rows == null) sp.rows = row_store.Store.init(&.{
                                .{ .cols = @intCast(L.geometry.latent), .dtype = .uint8 },
                                .{ .cols = @intCast(groups), .dtype = .float16 },
                                .{ .cols = @intCast(L.geometry.rope), .dtype = .bfloat16 },
                            }, hy4_kv.rows_grow_div);
                            const r = &sp.rows.?;
                            try r.reserveAppend(@intCast(t), o.s);
                            into_dst = .{ .c_dst = r.buf(0), .s_dst = r.buf(1), .k_dst = r.buf(2), .start_row = @intCast(r.used), .ring_len = 0 };
                        } else if (t == 1) {
                            const sl = st.ensureSliding();
                            const w_len: c_int = @intCast(c.window);
                            if ((sl.c == null or sl.c_scales == null or sl.k_pe == null) and api.isStream(self.s) and api.engine.arenaActive()) {
                                api.engine.setRefusal("hy4_model: lazy sym_i8_gs16 ring buffer allocation refused during an active arena execution");
                                return error.FixedBlocksHeld;
                            }
                            if (sl.c == null) sl.c = (try tensor_pages.ringBuffer(&.{ w_len, L.geometry.latent }, .uint8, self.s)).array;
                            if (sl.c_scales == null) sl.c_scales = (try tensor_pages.ringBuffer(&.{ w_len, groups }, .float16, self.s)).array;
                            if (sl.k_pe == null) sl.k_pe = (try tensor_pages.ringBuffer(&.{ w_len, L.geometry.rope }, .bfloat16, self.s)).array;
                            into_dst = .{ .c_dst = sl.c.?, .s_dst = sl.c_scales.?, .k_dst = sl.k_pe.?, .start_row = p0, .ring_len = w_len };
                        } else if (t <= hy4_latent.append_rows_max) {
                            const fc = try attn_held.slot();
                            const fs = try attn_held.slot();
                            const fk = try attn_held.slot();
                            try api.check(api.engine.freshArray(fc, &.{ t, L.geometry.latent }, .uint8));
                            try api.check(api.engine.freshArray(fs, &.{ t, groups }, .float16));
                            try api.check(api.engine.freshArray(fk, &.{ t, L.geometry.rope }, .bfloat16));
                            fresh.c = fc.*;
                            fresh.c_scales = fs.*;
                            fresh.k_pe = fk.*;
                            into_dst = .{ .c_dst = fresh.c.?, .s_dst = fresh.c_scales.?, .k_dst = fresh.k_pe.?, .start_row = 0, .ring_len = 0 };
                        }
                    }
                }
                var geometry = L.geometry;
                geometry.rotary = req_.rotary();
                pp = try fwd.projectAsQInto(&o, xx_bf, L.attn, geometry, p0, if (at == null) .bfloat16 else .float32, q_dt, into_dst);
            }
            try fwd.At.input(at, .attn_in, xx);
            try fwd.At.input(at, .q_lora, pp.q_resid);
            if (!pp.stored_into) try fwd.At.input(at, .kv_latent, pp.c);
            if (L.indexer != null) {
                if (pp.stored_into) {
                    st.sparse.rows.?.used += @intCast(t);
                } else {
                    try hy4_kv.appendLatent(kv, &o, st, pp.c, pp.k_pe);
                }
            } else if (pp.stored_into) {
                if (t == 1) {
                    st.sliding.ring = p0 + t;
                    ring_written = true;
                }
            } else {
                const w: c_int = @intCast(c.window);
                const c_bf = try o.cast(pp.c, .bfloat16);
                const pe_bf = try o.cast(pp.k_pe, .bfloat16);
                if (t == 1 and kv.scheme != .off and hy4_latent.appendApplies(o.s, c_bf, pe_bf, kv.group_size, kv.bits, w)) {
                    try hy4_kv.writeRingLatent(self.s, c.window, kv, st, c_bf, pe_bf, p0, t);
                    ring_written = true;
                } else {
                    fresh = try hy4_kv.freshRows(kv, &o, &attn_held, c_bf, pe_bf);
                    if (kv.scheme != .off and hy4_latent.appendApplies(o.s, c_bf, pe_bf, kv.group_size, kv.bits, w)) {
                        ring_c = try attn_held.own(try o.result(c_bf));
                        ring_pe = try attn_held.own(try o.result(pe_bf));
                    }
                }
            }
            if (L.indexer) |iw| {
                const ig = self.indexerGeometry();
                const need_recall = n > ig.group_topk * ig.ratio;
                const keys = if (keys_row) |kr|
                    kr
                else if (need_recall and t <= 4 and fwd.horizFrontOn()) blk_th: {
                    const th = try fwd.tokenKeysAndHeadWeights(&o, xx, iw, ig);
                    hw_pre = try attn_held.own(try o.result(th.hw));
                    break :blk_th th.keys;
                } else try fwd.tokenKeys(&o, xx, iw, ig);
                try hy4_kv.poolClosed(&o, st, keys, iw, ig, if (env.journals(t)) &req_.key_journal[l] else null, env.journal_rows_cap);
                if (need_recall) pooled = try attn_held.slice(st.sparse.pooled.?.buf(0), 0, 0, @intCast(st.sparse.pooled.?.used));
            }
            if (joined) |j| {
                h = j.h;
                post_a = j.post_a;
                x = j.x;
                x_bf = j.x_bf;
                p = j.p;
            } else {
                h = try keep.own(try o.result(hh));
                post_a = try keep.own(try o.result(a_post));
                x = try attn_held.own(try o.result(xx));
                if (share_bf) x_bf = try attn_held.own(try o.result(xx_bf));
                p = .{ .q = try attn_held.own(try o.result(pp.q)), .c = undefined, .k_pe = undefined, .q_resid = try attn_held.own(try o.result(pp.q_resid)), .q_raw = if (pp.q_raw) |r| try attn_held.own(try o.result(r)) else null };
            }
        }
        const g = L.geometry;
        const sinks = L.attn.sinks;
        const win_w: c_int = @intCast(c.window);
        const thr_d: c_int = if (L.indexer != null) blk_thr: {
            const ig_d = self.indexerGeometry();
            break :blk_thr ig_d.group_topk * ig_d.ratio;
        } else 0;
        const direct_n = if (L.indexer != null) thr_d else win_w;
        const direct_fits = t <= self.span_rows and
            fwd.directAttnFits(self.s, L.attn, L.geometry, direct_n, t, kv.scheme == .off, kv.bits, kv.group_size);
        const fused_fits = joined == null and at == null and t >= 1 and t <= fwd.verify_rows_max and t <= self.span_rows and
            api.isStream(self.s) and fwd.absorbServes(self.s, L.attn.kv_b, g, t) and g.latent == 512 and g.rope == 64 and g.nope == 192 and
            (L.indexer != null or c.window == 512) and
            (api.dtype(sinks) == .float32 or api.dtype(sinks) == .bfloat16) and std.mem.eql(c_int, api.getShape(sinks), &.{g.heads});
        const route = soloAttnRoute(kv, L.indexer != null, t, p0, n, win_w, thr_d, direct_fits, fused_fits);
        const fused = route == .fused_short;
        const direct_sliding = route == .direct_sliding;
        const direct_layer = route != .fallback;
        // A shorter span or unsupported sink still needs full head-major queries after a split KV8 write.
        if (!direct_layer and joined == null and p.q_raw != null and api.getShape(p.q)[2] == g.rope) {
            const prefix = try attn_held.slice(p.q_raw.?, 2, 0, g.nope);
            p.q = try attn_held.concat(&.{ prefix, try attn_held.transpose(p.q, &.{ 1, 0, 2 }) }, 2);
            if (t > 1) p.q_raw = null;
        }
        // The window a sliding layer's spans read: a decode row writes its row into the ring and reads the ring as it
        // stands; a fused or direct verify block reads `st` + `fresh` in place without `windowKeys`; otherwise a
        // chunk reads the ring's last `window - 1` rows in position order before its own rows, and writes its last
        // `window` rows after the spans.
        var win: SlidingRing = .{};
        if (L.indexer == null) {
            if (t == 1) {
                if (!ring_written) try hy4_kv.writeRing(self.s, c.window, st, &fresh, p0, t);
                win = st.sliding;
                win.unordered = true;
            } else if (fused or direct_sliding) {
                win = if (st.asSlidingConst()) |sl| sl.* else .{};
                win.unordered = true;
            } else win = try hy4_kv.windowKeys(self.s, c.window, &attn_held, st, &fresh, p0);
        }
        // The keys a wide span's matrix-unit core reads, at the dequantize's width, made once for the chunk's spans.
        const core_keys: ?hy4_attn.Keys = if (!direct_layer and fwd.coreServes(self.s, L.attn, L.geometry, t)) try hy4_kv.coreKeys(self.s, kv, &attn_held, L, st, &win) else null;
        // Phase 2: attention a span of rows at a time, each in a scope of its own over only the keys it reads. The gate
        // and the spans' gated rows are held until W_o has read them; W_kvb is widened once for every span.
        const span = if (pooled != null) @min(self.span_rows, gathered_span) else self.span_rows;
        const loop_span: c_int = blk: {
            if (pooled == null or core_keys == null or !api.isStream(self.s) or self.span_rows <= span) break :blk span;
            break :blk self.spanWidth(span, api.getShape(pooled.?)[0], p0);
        };
        var held: Ops = .{ .s = self.s };
        defer held.deinit();
        var in: fwd.SpanIn = undefined;
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            in.gate = if (joined) |j| j.gate else try attn_held.own(try o.result(try fwd.linearSpans(&o, x_bf orelse x, L.attn.gate, span)));
            in.kv_b32 = if (t > 1 and !fwd.absorbServes(self.s, L.attn.kv_b, L.geometry, t) and !((core_keys != null or direct_layer) and fwd.coreAbsorbServes(self.s, L.attn.kv_b, L.geometry, t))) try attn_held.own(try o.result(try o.cast(L.attn.kv_b, .float32))) else null;
            in.whole = (mode == .sync or mode == .packed_wide) and t <= span;
            in.index = null;
            in.hw_pre = hw_pre;
            in.hold = if (joined) |j| j.gated else null;
            if (L.indexer) |iw| if (pooled) |all| if (!in.whole) {
                const ig = self.indexerGeometry();
                const thr = ig.group_topk * ig.ratio;
                const sel_r0: c_int = @max(0, thr - p0);
                const idx_r0: c_int = if (sel_r0 == 0) 0 else @divTrunc(sel_r0 + span - 1, span) * span;
                if (idx_r0 < t) if (try fwd.indexPrepare(&o, x, p.q_resid, all, iw, ig, p0, idx_r0, span)) |prep| {
                    in.index = .{
                        .r0 = prep.r0,
                        .qt = try attn_held.own(try o.result(prep.qt)),
                        .hw = try attn_held.own(try o.result(prep.hw)),
                        .k_rot = try attn_held.own(try o.result(prep.k_rot)),
                    };
                };
            };
        }
        // W_o's rows (or its partials) go to the iHC mix's launch, which norms them (no tap reads the attention's output).
        var o_left: fwd.OLeft = .normed;
        in.o_left = null;
        if (at == null and in.whole) {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            if (tp_mod.on()) {
                if (api.streamIsGpu(self.s)) in.o_left = &o_left;
            } else if (mode == .sync and fwd.oPartsReady(&o, h, L.mix_ffn, L.attn)) {
                in.o_left = &o_left;
            }
        }
        var spans: [max_spans]Arr = undefined;
        var count: usize = 0;
        // On the engine, a chunk of several spans writes each span's gated rows into one block of the chunk's rows at
        // their offset, made before the spans: nothing holds every span's rows and their join at once (D76). MLX's
        // stream joins them, where a write would copy the block.
        const multi_span = t > span;
        const placed = multi_span and api.isStream(self.s);
        const fuse_o_norm = api.streamIsGpu(self.s) and !in.whole and at == null;
        // INT8 preparation needs raw BF16 gated rows. Span-side rotation would bypass INT8 dispatch.
        const rem_o = @rem(t, span);
        const prep_o = placed and at == null and fuse_o_norm and L.attn.o.stq != null and
            (rem_o == 0 or (@rem(span, trellis.kernels.gemmWindowRows()) == 0 and trellis.trunk.gemmRows(@intCast(rem_o), false))) and
            @rem(L.geometry.heads * L.geometry.v, 128) == 0 and trellis.trunk.gemmRows(@intCast(t), false) and
            !trellis.stq_bank.bankInt8Serves(L.attn.o.stq.?);
        var rows_block: ?Arr = null;
        defer if (rows_block) |b| {
            api.free(b);
        };
        if (placed) {
            var b = api.none;
            errdefer api.free(b);
            try api.check(api.engine.freshArray(&b, &.{ t, L.geometry.heads * L.geometry.v }, if (prep_o) .float16 else fwd.linearInputDtype(L.attn.o)));
            rows_block = b;
        }
        in.dst = if (rows_block != null and at == null) .{ .block = rows_block.?, .row = 0, .suh = if (prep_o) L.attn.o.stq.?.suh else null } else null;
        var r0: c_int = 0;
        while (r0 < t) {
            if (count == max_spans) return error.Hy4ChunkTooWide;
            const rem = t - r0;
            const step: c_int = if (rem >= loop_span) loop_span else if (loop_span > span and rem >= span) @divTrunc(rem, span) * span else @min(rem, span);
            const r1 = r0 + step;
            in.rows_as = if (step > span) span else null;
            var so: Ops = .{ .s = self.s };
            defer so.deinit();
            const rows_out = try self.attendSpan(&so, l, x, p, in, pooled, &win, &fresh, fused, direct_layer, core_keys, r0, r1, n, p0, at);
            const span_r0 = r0;
            r0 = r1;
            count += 1;
            if (rows_out.ctx == null) continue;
            const b = rows_block orelse {
                spans[count - 1] = try held.own(try so.result(rows_out));
                continue;
            };
            const next = blk: {
                var up = api.none;
                errdefer api.free(up);
                break :blk try tensor_pages.InPlace.adopt(b, .ring).write(&up, rows_out, &.{ span_r0, 0 }, &.{ r1, L.geometry.heads * L.geometry.v }, self.s);
            };
            api.free(b);
            rows_block = next.array;
            if (in.dst) |*dst| dst.block = next.array;
            try next.landed(self.s);
        }
        if (L.indexer == null and t > 1) {
            if (ring_c != null) {
                try hy4_kv.writeRingLatent(self.s, c.window, kv, st, ring_c.?, ring_pe.?, p0, t);
            } else if (fresh.c != null and fresh.c_scales != null and fresh.k_pe != null and
                hy4_latent.copyRingApplies(self.s, fresh.c.?, fresh.c_scales.?, fresh.k_pe.?, @min(t, @as(c_int, @intCast(c.window)))))
            {
                const sl = st.ensureSliding();
                const w_len: c_int = @intCast(c.window);
                const k = @min(t, w_len);
                const s0 = t - k;
                const d0 = @mod(p0 + s0, w_len);
                if ((sl.c == null or sl.c_scales == null or sl.k_pe == null) and api.isStream(self.s) and api.engine.arenaActive()) {
                    api.engine.setRefusal("hy4_model: lazy copyRing buffer allocation refused during an active arena execution");
                    return error.FixedBlocksHeld;
                }
                if (sl.c == null) sl.c = (try tensor_pages.ringBuffer(&.{ w_len, api.getShape(fresh.c.?)[1] }, .uint8, self.s)).array;
                if (sl.c_scales == null) sl.c_scales = (try tensor_pages.ringBuffer(&.{ w_len, api.getShape(fresh.c_scales.?)[1] }, .float16, self.s)).array;
                if (sl.k_pe == null) sl.k_pe = (try tensor_pages.ringBuffer(&.{ w_len, api.getShape(fresh.k_pe.?)[1] }, .bfloat16, self.s)).array;
                try hy4_latent.copyRing(
                    self.s,
                    .{ fresh.c.?, fresh.c_scales.?, fresh.k_pe.? },
                    .{ sl.c.?, sl.c_scales.?, sl.k_pe.? },
                    k,
                    s0,
                    d0,
                    0,
                    w_len,
                );
                sl.ring = p0 + t;
            } else {
                try hy4_kv.writeRing(self.s, c.window, st, &fresh, p0, t);
            }
        }
        attn_held.deinit();
        attn_held.count = 0;
        if (joined) |j| if (j.gated) |slot| {
            try api.set(slot, spans[0]);
            held.deinit();
            held.count = 0;
            return .{ .joined_done = true };
        };
        // W_o and its norm once over the chunk's gated rows, each row as its span's own launch gives it.
        var y: Arr = undefined;
        {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            // The chunk's only span ran W_o and its norm itself (`SpanIn.whole`).
            y = if (in.whole) try keep.own(try o.result(spans[0])) else blk: {
                const gated = if (rows_block) |b| b else if (count == 1) spans[0] else try o.concat(spans[0..count], 0);
                var raw_y = if (prep_o)
                    try hy4_stq.applyPreparedStored(&o, gated, L.attn.o.stq.?)
                else if (fuse_o_norm)
                    try fwd.linearSpans(&o, gated, L.attn.o, span)
                else
                    try fwd.output(&o, gated, L.attn, L.geometry, span);
                if (mode == .async_tp_local) {
                    raw_y = try o.cast(raw_y, .bfloat16);
                } else if (tp_mod.on() and fuse_o_norm) {
                    raw_y = try tp_mod.sum(&o, try o.cast(raw_y, .bfloat16));
                }
                break :blk try keep.own(try o.result(raw_y));
            };
        }
        held.deinit();
        held.count = 0;
        if (rows_block) |b| api.free(b);
        rows_block = null;
        var out: AttnLocal = .{ .fuse_o_norm = fuse_o_norm, .o_left = o_left };
        errdefer out.deinit();
        try api.set(&out.h, h);
        try api.set(&out.post_a, post_a);
        try api.set(&out.y, y);
        return out;
    }

    /// Phase 4: layer `l`'s FFN over the FFN input `x` of one piece. The caller frees the result.
    pub fn ffnOne(self: *Model, l: usize, x: Arr) !Arr {
        return hy4_moe.ffnOne(self.moeCtx(), l, x);
    }

    pub fn ffnBatched(self: *const Model, l: usize) bool {
        return hy4_moe.ffnBatched(if (self.pinned) |*p| p else null, &self.layers, &self.stq_experts, self.quant, self.s, l);
    }

    pub fn ffnBatch(self: *Model, l: usize, x: []const Arr, fy: []Arr) !void {
        return hy4_moe.ffnBatch(self.moeCtx(), l, x, fy);
    }

    /// Phase 5: the FFN write-back; a new array the caller owns.
    pub fn layerBack(self: *Model, front: Front, fy: Arr) !Arr {
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        return o.result(try fwd.expand(&o, front.mid, front.post, fy));
    }

    /// The wide mix's grants latched before the model's forward is recorded dry (docs/bill_redesign.md, D15), which a
    /// recording that meets a pipeline with no grant refuses by name: dry forwards of one row to a verify block's most
    /// find each wide pipeline the forward launches (`hy4_hc.Census`), then each launches once on zeros. Served launches
    /// latch their own grants as they run. The state is left empty.
    pub fn probeWide(self: *Model) !void {
        const core = @import("../tensor/core.zig");
        const hy4_hc = @import("hy4_forward_call.zig").hc;
        const own = self.lendOwn();
        defer own.end();
        hy4_hc.beginCensus();
        var done = false;
        defer if (!done) hy4_hc.abortCensus();
        {
            defer hy4_hc.stopCensus();
            const ids: [hy4_hc.rows_max]u32 = @splat(0);
            for (1..hy4_hc.rows_max + 1) |rows| {
                self.reset();
                defer self.reset();
                var rec = plan.Recorder.begin(self.gpa);
                defer rec.deinit();
                var driver: plan.Driver = .{ .gpa = self.gpa };
                defer driver.deinit();
                try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
                const ro: Readout = if (self.hasLmHead()) .all else .none;
                const lg = self.forwardReadout(ids[0..rows], ro) catch |e| {
                    core.endRecording() catch {};
                    return e;
                };
                if (lg.ctx != null) api.free(lg);
                try core.endRecording();
            }
            // Also census plain, `.expand` (f32), and `.expand_norm` (bf16 & f32) across every
            // layer's actual weights/dtypes/eps so joined, fallback, and TP dry recordings never
            // hit `Hy4HcWideUnprobed` when solo forwards only exercise one form.
            {
                var rec = plan.Recorder.begin(self.gpa);
                defer rec.deinit();
                var driver: plan.Driver = .{ .gpa = self.gpa };
                defer driver.deinit();
                try core.beginRecording(.{ .dry = .{ .driver = &driver } }, &rec);
                self.censusExpandWideForms() catch |e| {
                    core.endRecording() catch {};
                    return e;
                };
                try core.endRecording();
            }
        }
        try hy4_hc.probeAndEndCensus(self.s);
        done = true;
    }

    fn censusExpandWideForms(self: *Model) !void {
        if (!api.isStream(self.s) or self.config.layers == 0) return;
        const c = &self.config;
        const hc: c_int = @intCast(c.hc_mult);
        const d: c_int = @intCast(c.dim);
        for (0..c.layers) |l| {
            const L = &self.layers[l];
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const h = try o.zeros(&.{ 1, hc, d }, .float32);
            const post = try o.zeros(&.{ 1, hc }, .float32);
            const y_f32 = try o.zeros(&.{ 1, d }, .float32);
            const y_bf16 = try o.zeros(&.{ 1, d }, .bfloat16);
            _ = try fwd.mixNorm(&o, h, L.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.input_norm);
            _ = try fwd.expand(&o, h, post, y_f32);
            _ = try fwd.expandWhole(&o, h, post, y_f32, .normed, L.attn, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm);
            _ = try fwd.expandNormMixNorm(&o, h, post, y_bf16, L.attn.post_norm, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm);
            _ = try fwd.expandNormMixNorm(&o, h, post, y_f32, L.attn.post_norm, L.geometry.eps, L.mix_ffn, hc, c.hc_magnitude, c.hc_eps, c.eps, L.post_norm);
            if (l + 1 < c.layers) {
                const next = &self.layers[l + 1];
                const ffn_norm_w: Arr = switch (L.ffn) {
                    .dense => |dn| dn.post_norm,
                    .moe => |m| m.combine,
                };
                _ = try fwd.expandWhole(&o, h, post, y_f32, .normed, L.attn, c.eps, next.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, next.input_norm);
                _ = try fwd.expandNormMixNorm(&o, h, post, y_bf16, ffn_norm_w, c.eps, next.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, next.input_norm);
                _ = try fwd.expandNormMixNorm(&o, h, post, y_f32, ffn_norm_w, c.eps, next.mix_attn, hc, c.hc_magnitude, c.hc_eps, c.eps, next.input_norm);
            }
        }
    }
};

/// Solo attention dispatch selection:
/// - Past `window` (sliding) or `thr` (sparse), both BF16 and KV8 use `steelDirect*` (`simdgroup_float8x8` AMX
///   with 32x/64x cross-head KV reuse in TG SRAM and `fast::exp` `sinkSoftmax*Single`).
/// - Below `window`/`thr` on KV8 (`soloCacheFits`), short-context solo stays on `singleLatent` (`hy4_joined_msl`)
///   so short KV8 prefixes avoid f32 dequantize/gather and `NPART`-bucket PSO proliferation.
pub const SoloAttnRoute = enum {
    direct_sliding,
    direct_sparse,
    fused_short,
    fallback,
};

pub fn soloAttnRoute(
    kv: kv_quant.KVQuantConfig,
    is_sparse: bool,
    t: c_int,
    p0: c_int,
    n: c_int,
    win_w: c_int,
    thr_d: c_int,
    direct_fits: bool,
    fused_fits: bool,
) SoloAttnRoute {
    if (direct_fits) {
        if (!is_sparse and (if (t == 1) n > win_w else p0 >= win_w)) return .direct_sliding;
        if (is_sparse and p0 >= thr_d) return .direct_sparse;
    }
    if (fused_fits and soloCacheFits(kv)) return .fused_short;
    return .fallback;
}

// BF16 keeps the reference score and probability reductions. Short-context KV8 online attention
// stays below window/thr only; full-window sliding and sparse-pick solo KV8 use `steelDirect_kv8`.
fn soloCacheFits(kv: kv_quant.KVQuantConfig) bool {
    return kv.scheme == .sym_i8 and kv.bits == 8 and kv.group_size == 16;
}

fn residentKick(layer: usize, layers: usize, rows: c_int) bool {
    // Keep the last layer and readout in the same submission via submitState.
    return layer + 1 < layers and (layer == 3 or (rows > 1 and layer == 21));
}

comptime {
    if (soloCacheFits(.dense) or !soloCacheFits(.engine_default))
        @compileError("solo online attention requires the default KV8 cache and must preserve BF16 reductions");
    var reclaims: usize = 0;
    for (0..42) |l| {
        if ((l + 1) % tp_reclaim_stride == 0 and l + 1 < 42) reclaims += 1;
        const expected = switch (l) {
            3, 21 => true,
            else => false,
        };
        if (residentKick(l, 42, 1) != (l == 3)) @compileError("decode must submit once after layer three");
        if (residentKick(l, 42, 2) != expected) @compileError("unexpected resident submission boundary");
        if (residentKick(l, l + 1, 1) or residentKick(l, l + 1, 2)) @compileError("resident readout must share the final layer submission");
    }
    if (reclaims != 5) @compileError("tp_reclaim_stride must yield 5 balanced reclaims on 42 layers");
    const host_4k: u64 = tp_reclaim_stride * 4096 * 3072 * 4;
    if (host_4k != (336 << 20)) @compileError("tp_reclaim_stride host-ring estimate mismatch at T=4096");
    var cfg: hy4_config.Config = undefined;
    cfg.dim = 3072;
    cfg.top_k = 16;
    cfg.kv_lora = 512;
    cfg.moe_inter = 2048;
    if (prefillPoolKeepBytesFor(0, 4616, cfg, true, 180 << 30) != 0)
        @compileError("prefillPoolKeepBytesFor must honor base_keep == 0 opt-out");
    if (prefillPoolKeepBytesFor(256 << 20, 4616, cfg, true, 1536 << 20) != (512 << 20))
        @compileError("prefillPoolKeepBytesFor must clamp auto-scaling to pool_limit / 3");
}
