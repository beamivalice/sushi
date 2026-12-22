//! Step-5-Preview Cooler-only model wrapper, weight loader (BF16 + STQ pair_major, resident + streamed),
//! per-request state, seats, live restore points, joined decode ticks, and multimodal splice.
const std = @import("std");
const api = @import("../tensor/api.zig");
const core = @import("../tensor/core.zig");
const tp_mod = @import("../tp_types.zig");
const log = @import("../log.zig");
const mlx_pages = @import("../tensor_pages.zig");
const Ops = @import("../tensor_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const owned_weights = @import("../owned_weights.zig");
const kv_quant = @import("../kv_quant.zig");
const expert_stream = @import("../expert_stream_types.zig");
const expert_quant = @import("../expert_quant.zig");
const arch_seats = @import("../arch/prefix_controller.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const plan_host = @import("../tensor/plan/plan_host.zig");
const fixed_ring = plan_host.fixed_ring;
pub const plan = @import("step5_plan.zig");
const exl3 = @import("sushi_trellis");
const step5_config = @import("step5_config.zig");
const step5_index = @import("step5_index.zig");
const step5_rope = @import("step5_rope.zig");
const step5_store = @import("step5_store.zig");
const step5_stq = @import("step5_stq.zig");
const step5_embed = @import("step5_embed.zig");
const step5_vision = @import("step5_vision.zig");
const step5_bill = @import("step5_bill.zig");
const fwd = @import("step5_forward.zig");
const Arr = api.Arr;

const max_layers = step5_config.max_layers;
const none: Arr = .{ .ctx = null };

pub const rows_grow_div: usize = step5_store.rows_grow_div;
pub const point_arrays: usize = 9;
pub const point_fields = .{ "k", "v", "k_scales", "k_biases", "v_scales", "v_biases", "summary", "pending_k", "pending_z" };
pub const point_slots: usize = step5_bill.point_slots;
pub const live_point_cap: usize = step5_bill.live_point_cap;

fn ci(v: usize) c_int {
    return @intCast(v);
}

// ── Reusable Stream Scratch ──────────────────────────────────────────────────────────────────────

const StreamScratch = struct {
    in_use: bool = false,
    picks: std.ArrayList(u32) = .empty,
    occurrences: std.ArrayList(u16) = .empty,
    slots: std.ArrayList(u32) = .empty,
    groups: std.ArrayList(u32) = .empty,
    mask_v: std.ArrayList(f32) = .empty,
    penalty: std.ArrayList(f32) = .empty,

    fn ensure(comptime T: type, list: *std.ArrayList(T), gpa: std.mem.Allocator, n: usize) ![]T {
        list.clearRetainingCapacity();
        try list.ensureTotalCapacity(gpa, n);
        list.items.len = n;
        return list.items;
    }

    fn deinit(self: *StreamScratch, gpa: std.mem.Allocator) void {
        self.picks.deinit(gpa);
        self.occurrences.deinit(gpa);
        self.slots.deinit(gpa);
        self.groups.deinit(gpa);
        self.mask_v.deinit(gpa);
        self.penalty.deinit(gpa);
    }
};

// ── Request State ────────────────────────────────────────────────────────────────────────────────

/// Per-request KV & DSA summary cache state across all layers, plus live restore points and logits blocks.
pub const Request = struct {
    gpa: ?std.mem.Allocator = null,
    model: ?*Model = null,
    config: step5_config.Config = .{},
    kv: kv_quant.KVQuantConfig = .dense,
    state: [max_layers]step5_store.LayerState = undefined,
    num_layers: usize = 0,
    pos: usize = 0,
    reach: usize = 0,
    version: u64 = 0,
    epoch: u64 = 1,
    live_points: std.ArrayList(Model.Point) = .empty,
    point_fixed: [point_slots][max_layers][point_arrays]?Arr = @splat(@splat(@splat(null))),
    point_take: [point_slots]u64 = @splat(0),
    point_takes: u64 = 0,
    mark_fixed: [max_layers][point_arrays]?Arr = @splat(@splat(null)),
    marked: bool = false,
    rows_base: usize = 0,
    pending_turn: arch_seats.Turn = .{},
    logits_fixed: [2]?Arr = .{ null, null },
    logits_turn: u1 = 0,
    seat: ?u8 = null,
    /// Open speculative verify round's pre-verify mark and verified token block (`step5_drafter`).
    verify: ?@import("step5_state.zig").Verify = null,
    /// Per-request MTP-3 sliding-window KV & tail hidden state (`num_layers == 0` when MTP is off).
    mtp_state: @import("step5_mtp.zig").MtpRequestState = .{},
    /// Un-normed FP32 target hidden handover (`[1, H]` F32, before `model.norm`), backed by `hidden_fixed`.
    last_hidden: ?Arr = null,
    hidden_fixed: ?Arr = null,
    /// Multi-row un-normed FP32 target hidden ring (`[verify_rows_max, H]` F32) for `takeVerifyHiddens`.
    verify_hiddens_fixed: ?Arr = null,
    verify_hiddens_len: usize = 0,

    /// Slot-request constructor matching `arch/arch_state.zig` (`RequestType(t).init(allocator, n)`).
    pub fn init(gpa: std.mem.Allocator, _: usize) !Request {
        return .{ .gpa = gpa };
    }

    /// Standalone constructor with explicit geometry and KV width (Wave 1 / oracle tests).
    pub fn initConfig(cfg: step5_config.Config, kv: kv_quant.KVQuantConfig) Request {
        var req_: Request = .{
            .config = cfg,
            .kv = kv,
            .num_layers = cfg.num_hidden_layers,
            .pos = 0,
        };
        req_.initStates();
        return req_;
    }

    /// Served constructor with allocator for live points.
    pub fn initServed(gpa: std.mem.Allocator, cfg: step5_config.Config, kv: kv_quant.KVQuantConfig) Request {
        var req_ = Request.initConfig(cfg, kv);
        req_.gpa = gpa;
        return req_;
    }

    /// Initializes `self` in place without returning a ~0.4 MiB `Request` temporary on the caller's stack.
    pub fn initServedInPlace(self: *Request, gpa: std.mem.Allocator, cfg: step5_config.Config, kv: kv_quant.KVQuantConfig) void {
        self.* = .{
            .gpa = gpa,
            .config = cfg,
            .kv = kv,
            .num_layers = cfg.num_hidden_layers,
            .pos = 0,
        };
        self.initStates();
    }

    pub fn ensureInit(self: *Request, cfg: step5_config.Config) void {
        if (self.num_layers == 0 and cfg.num_hidden_layers > 0) {
            self.config = cfg;
            self.num_layers = cfg.num_hidden_layers;
            self.initStates();
        }
    }

    fn initStates(self: *Request) void {
        const sc = self.config.sparse_config;
        for (0..self.num_layers) |l| {
            if (self.config.isSlidingLayer(l)) {
                self.state[l] = .{ .sliding = step5_store.SlidingState.init(
                    self.config.sliding_window,
                    self.config.num_attention_groups,
                    self.config.head_dim,
                    self.kv,
                ) };
            } else {
                const is_sparse = self.config.isSparseLayer(l);
                self.state[l] = .{ .dsa = step5_store.DsaState.init(
                    self.config.num_attention_groups,
                    self.config.head_dim,
                    if (is_sparse) sc.proxy_dim else 0,
                    if (is_sparse) sc.region_block_size else 8,
                    self.kv,
                ) };
            }
        }
    }

    pub fn freeLogits(self: *Request) void {
        fixed_ring.freeSlice(&self.logits_fixed);
        self.logits_turn = 0;
    }

    pub fn freeHidden(self: *Request) void {
        fixed_ring.freeOne(&self.last_hidden);
        fixed_ring.freeOne(&self.hidden_fixed);
        fixed_ring.freeOne(&self.verify_hiddens_fixed);
        self.verify_hiddens_len = 0;
    }

    pub fn reset(self: *Request) void {
        self.version += 1;
        self.epoch += 1;
        self.dropLive();
        for (&self.point_fixed) |*slot| Model.freeArrays(slot[0..self.num_layers]);
        self.point_take = @splat(0);
        Model.freeArrays(self.mark_fixed[0..self.num_layers]);
        self.marked = false;
        self.freeLogits();
        self.freeHidden();
        self.verify = null;
        self.mtp_state.reset();
        for (0..self.num_layers) |l| self.state[l].deinit();
        self.pos = 0;
        self.reach = 0;
        self.rows_base = 0;
        self.initStates();
    }

    pub fn empty(self: *Request) void {
        self.version += 1;
        self.epoch += 1;
        self.dropLive();
        self.point_take = @splat(0);
        self.marked = false;
        fixed_ring.freeOne(&self.last_hidden);
        self.verify_hiddens_len = 0;
        self.verify = null;
        self.mtp_state.empty();
        for (0..self.num_layers) |l| self.state[l].empty();
        self.pos = 0;
    }

    fn detachOffload(self: *Request) void {
        for (self.state[0..self.num_layers]) |*layer| {
            if (layer.* == .dsa) layer.dsa.detachOffload();
        }
    }

    pub fn deinit(self: *Request) void {
        // A request that goes while it holds a seat leaves the conversation there; a seat's own parked request holds
        // none (a flush lends it, which leaves `model` set).
        if (self.seat) |i| if (self.model) |m| if (i < m.seats.len and m.seats[i].holder == self) m.parkSeat(self);
        self.dropLive();
        if (self.gpa) |a| self.live_points.deinit(a);
        for (&self.point_fixed) |*slot| Model.freeArrays(slot[0..self.num_layers]);
        Model.freeArrays(self.mark_fixed[0..self.num_layers]);
        self.freeLogits();
        self.freeHidden();
        self.verify = null;
        self.mtp_state.deinit();
        for (0..self.num_layers) |l| self.state[l].deinit();
        self.num_layers = 0;
        self.pos = 0;
        if (self.model) |m| {
            if (m.bound == self) m.bound = null;
            self.model = null;
        }
    }

    pub fn position(self: *const Request) usize {
        return self.pos;
    }

    pub fn residentBytes(self: *const Request) u64 {
        return @import("step5_prefix.zig").requestHeldBytes(self);
    }

    pub fn dropLive(self: *Request) void {
        for (self.live_points.items) |*p| self.releasePoint(p);
        self.live_points.clearRetainingCapacity();
    }

    pub fn releasePoint(self: *Request, p: *const Model.Point) void {
        if (p.slot < point_slots and self.point_take[p.slot] == p.take) self.point_take[p.slot] = 0;
    }

    pub fn holdsPoint(self: *const Request, p: *const Model.Point) bool {
        return p.slot < point_slots and p.take != 0 and self.point_take[p.slot] == p.take;
    }

    pub fn needsReserve(self: *const Request, need: usize) bool {
        for (self.state[0..self.num_layers]) |*st| {
            switch (st.*) {
                .sliding => |*sl| {
                    if (!sl.kv_cfg.isQuant()) {
                        if (sl.k_bf16 == null or sl.v_bf16 == null) return true;
                    } else {
                        if (sl.k_q == null or sl.k_s == null or sl.k_b == null or
                            sl.v_q == null or sl.v_s == null or sl.v_b == null) return true;
                    }
                },
                .dsa => |*d| {
                    if (need > 0) {
                        if (d.kv_bf16) |kv| if (kv.cap < need) return true;
                        if (d.k_qstore) |ks| if (ks.cap < need) return true;
                        if (d.v_qstore) |vs| if (vs.cap < need) return true;
                    }
                    if (d.proxy_dim > 0 and d.region_size > 0) {
                        if (need / d.region_size > d.summary.cap) return true;
                        if (d.region_size > 1 and (d.pending_k_buf == null or d.pending_z_buf == null)) return true;
                    }
                },
            }
        }
        if (self.model) |m| {
            if (m.keep_hidden or m.mtp_layers > 0) {
                if (self.hidden_fixed == null or self.verify_hiddens_fixed == null) return true;
                if (m.mtp_layers > 0 and (self.mtp_state.num_layers != m.mtp_layers or !std.meta.eql(self.mtp_state.kv_cfg, self.kv) or self.mtp_state.tail_h[0] == null)) return true;
            }
        }
        return false;
    }

    pub fn truncate(self: *Request, new_pos: usize) !void {
        if (new_pos > self.pos) return error.Step5TruncatePastPos;
        if (new_pos == 0) {
            self.reset();
            return;
        }
        // Validate all layers before mutating any layer so failure leaves the request intact.
        for (0..self.num_layers) |l| {
            switch (self.state[l]) {
                .sliding => return error.Step5CannotTruncateSlidingRing,
                .dsa => |*d| {
                    if (new_pos > d.pos) return error.Step5TruncatePastPos;
                    if (d.proxy_dim > 0 and d.region_size > 0 and
                        new_pos / d.region_size < d.pos / d.region_size and
                        new_pos % d.region_size != 0)
                        return error.Step5TruncateMidRegion;
                },
            }
        }
        for (0..self.num_layers) |l| {
            switch (self.state[l]) {
                .dsa => |*d| try d.truncate(new_pos),
                .sliding => unreachable,
            }
        }
        self.pos = new_pos;
    }
};

// ── Forward Options & Model ──────────────────────────────────────────────────────────────────────

pub const ForwardOpts = struct {
    all_logits: bool = false,
    tap: ?*const fwd.Tap = null,
    debug: ?[]fwd.LayerDebug = null,
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    config: step5_config.Config,
    s: api.Stream,
    embed: Arr = none,
    embed_gpu: ?step5_embed.Gather = null,
    embed_gather: ?step5_stq.EmbedGather = null,
    final_norm: Arr = none,
    lm_head: fwd.Lin = .{},
    layers: [max_layers]fwd.Layer = undefined,
    stq_experts: [max_layers]?exl3.Ragged = @splat(null),
    vision: ?step5_vision.Tower = null,
    owned_arrays: std.ArrayList(Arr) = .empty,
    experts: ?*expert_stream.Engine = null,
    streamed: bool = false,
    quant: step5_stq.Quant = .{},
    serves_requests: bool = false,
    plans: ?*@import("step5_plan.zig").Set = null,
    recorded: ?*@import("step5_plan.zig").Set = null,
    placeholder: ?Arr = null,
    tap: ?*const fwd.Tap = null,
    pinned: ?Pinned = null,
    own: Request = .{},
    // restoreEnd runs while lent, the scheduler sidecar hook runs after unbinding.
    restored_offload_slot: ?u8 = null,
    bound: ?*Request = null,
    own_lent: bool = false,
    seats: []Seat = &.{},
    seat_clock: u64 = 0,
    logits_fixed: [2]?Arr = .{ null, null },
    logits_turn: u1 = 0,
    logits_rows: c_int = fwd.verify_rows_max,
    ids_fixed: ?Arr = null,
    rows_lm_head_nax: ?bool = null,
    last_moe_acc: ?Arr = null,
    stream_scratch: StreamScratch = .{},
    prefetch_lead_rows: u8 = 0,
    prefetch_n: u8 = 12,
    prefetch_m: u8 = 1,
    router_bias_host: [max_layers]?[]f32 = @splat(null),
    /// When true, capture un-normed FP32 residual before `model.norm` into `Request.{hidden_fixed,verify_hiddens_fixed}`.
    keep_hidden: bool = false,
    /// Number of loaded MTP layers (`0..=3`) for pre-allocating `Request.mtp_state` in `reserveFor`.
    mtp_layers: usize = 0,
    /// Prompt-tail hidden capture state for MTP priming across multi-row prefill (`arch.forward` / `step5_drafter`).
    prime_tail_want: usize = 0,
    prime_tail_buf: ?[]f32 = null,
    prime_tail_rows: usize = 0,

    pub const Sources = struct {
        experts: ?*expert_stream.Engine = null,
        dir: ?[]const u8 = null,
        quant: step5_stq.Quant = .{},
        served: bool = false,
    };

    pub const Pinned = struct {
        layer: u16,
        prepared: expert_stream.Prepared,
    };

    pub const Readout = enum { all, last, none, hidden_last };

    pub const VisionRows = struct {
        rows: Arr,
        offset: usize = 0,
    };

    pub const Seg = struct {
        request: *Request,
        id: u32,
    };

    pub const Group = struct {
        request: *Request,
        ids: []const u32,
    };

    pub const Point = struct {
        pos: usize,
        slot: u8,
        take: u64,
        held: [max_layers]u16 = @splat(0),
        pending: [max_layers]u8 = @splat(0),
        disk_id: ?u64 = null,
    };

    pub const Mark = struct {
        pos: usize,
        epoch: u64,
        held: [max_layers]u16 = @splat(0),
        pending: [max_layers]u8 = @splat(0),
    };

    pub const Seat = arch_seats.Seat(Request);
    pub const Lent = arch_seats.Lent(Request);

    // ── Seats & Request Binding ──────────────────────────────────────────────────────────────────

    pub fn setSeats(self: *Model, n: usize) !void {
        for (self.seats) |*seat| if (seat.holder != null or seat.req.pos > 0) return error.Step5SeatsInUse;
        const seats = try self.gpa.alloc(Seat, @min(n, arch_seats.max));
        for (self.seats) |*seat| seat.req.deinit();
        self.gpa.free(self.seats);
        for (seats, 0..) |*seat, i| {
            seat.* = .{};
            seat.req.initServedInPlace(self.gpa, self.config, self.own.kv);
            seat.req.seat = @intCast(i);
        }
        self.seats = seats;
    }

    pub fn takeSeat(self: *Model, r: *Request, i: usize) void {
        r.ensureInit(self.config);
        arch_seats.swapTake(Request, Model, Arr, self.seats, &self.seat_clock, self.bound, self, r, i);
    }

    pub fn parkSeat(self: *Model, r: *Request) void {
        const seat_idx = r.seat orelse return;
        std.debug.assert(self.seats[seat_idx].holder == r);
        if (r.marked or r.pos == 0) {
            r.marked = false;
            r.reset();
        }
        arch_seats.swapPark(Request, Arr, self.seats, &self.seat_clock, &self.bound, r);
    }

    pub fn isParkedSeat(self: *const Model, r: *const Request) bool {
        return arch_seats.isParked(Request, self.seats, r);
    }

    pub fn dropSeat(self: *Model, i: usize) void {
        arch_seats.drop(Request, self.seats, i);
    }

    pub fn keepsRecord(self: *const Model) bool {
        return arch_seats.keepsRecord(Request, self.serves_requests, self.bound);
    }

    pub fn bind(self: *Model, r: *Request) void {
        r.ensureInit(self.config);
        r.model = self;
        self.bound = r;
        self.own_lent = false;
    }

    pub fn unbind(self: *Model, was: ?*Request) void {
        self.bound = was;
        self.own_lent = false;
    }

    pub fn lend(self: *Model, r: *Request) Lent {
        r.ensureInit(self.config);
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
        return if (r) |req_| self.lend(req_) else self.lendOwn();
    }

    pub fn checkLent(self: *const Model) !void {
        if (!arch_seats.isLent(self.serves_requests, self.bound != null, self.own_lent)) return error.Step5NoBoundRequest;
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

    // ── Pinning (Layer-Major Capture) ────────────────────────────────────────────────────────────

    pub fn pin(self: *Model, layer: u16) !void {
        self.unpin();
        const engine = self.experts orelse return;
        if (!self.config.isMoeLayer(layer)) return;
        const e_num = self.config.moe_num_experts;
        const ids = try self.gpa.alloc(u16, e_num);
        defer self.gpa.free(ids);
        for (ids, 0..) |*d, i| d.* = @intCast(i);
        self.pinned = .{ .layer = layer, .prepared = try engine.prepareHost(layer, ids) };
    }

    pub fn unpin(self: *Model) void {
        if (self.pinned) |*p| {
            p.prepared.deinit();
            self.pinned = null;
        }
    }

    pub fn probeWide(_: *Model) !void {}

    // ── Construction & Teardown ──────────────────────────────────────────────────────────────────

    /// Wave 1 compatible constructor (standalone BF16/STQ tests).
    pub fn init(gpa: std.mem.Allocator, cfg: step5_config.Config, w: *model_weights.Weights, s: api.Stream) !*Model {
        return initWith(gpa, cfg, w, s, .{});
    }

    pub fn initWith(gpa: std.mem.Allocator, cfg: step5_config.Config, w: *model_weights.Weights, s: api.Stream, src: Sources) !*Model {
        const m = try gpa.create(Model);
        m.* = .{
            .gpa = gpa,
            .config = cfg,
            .s = s,
            .experts = src.experts,
            .streamed = src.experts != null,
            .quant = src.quant,
            .serves_requests = src.served,
            .own = Request.initServed(gpa, cfg, .dense),
        };
        errdefer m.deinit();

        if (src.quant.synthetic) {
            log.warn("step5_vl: this pack's codes are synthetic (random): the format is real, the weights are not\n", .{});
        }
        if (m.quant.expert != null) try step5_stq.validateExpertLimits(&cfg);

        const on_gpu = api.streamIsGpu(s);
        if (on_gpu) try step5_index.probeTopkChecked(s);

        // Reject pack-order routed expert tensors early by name on any MoE layer.
        for (0..cfg.num_hidden_layers) |l| if (cfg.isMoeLayer(l)) {
            var chk: [128]u8 = undefined;
            const pack_name = std.fmt.bufPrint(&chk, "model.layers.{d}.mlp.switch_mlp.gate_proj.g0.trellis", .{l}) catch continue;
            if (w.get(pack_name) != null) {
                log.err("step5_vl: pack-order expert tensor {s} refused (Step-5 is pair_major .trellis_pm only)\n", .{pack_name});
                return error.Step5PackOrderRefused;
            }
        };

        // Embedding: STQ trellis bank (GPU gather on GPU streams, host LRU EmbedGather on CPU) or dense BF16.
        if (try m.loadStq(w, "model.embed_tokens", .{})) |eb| {
            if (on_gpu) {
                m.embed_gpu = .{ .bank = eb };
            } else {
                m.embed_gather = try step5_stq.EmbedGather.of(gpa, eb);
            }
        } else {
            m.embed = try getReq(w, "model.embed_tokens.weight", .{});
        }
        m.final_norm = try getReq(w, "model.norm.weight", .{});
        m.lm_head = try m.lin(w, "lm_head", .{});

        const RopeCacheKey = struct {
            span: u32,
            theta_bits: u64,
            has_scaling: bool,
            factor_bits: u64,
            low_bits: u64,
            high_bits: u64,
            orig: u32,
        };
        var rope_cache: std.AutoHashMapUnmanaged(RopeCacheKey, Arr) = .empty;
        defer rope_cache.deinit(gpa);

        for (0..cfg.num_hidden_layers) |l| {
            const pfx = "model.layers.{d}.";
            var q_lin = try m.lin(w, pfx ++ "self_attn.q_proj", .{l});
            var k_lin = try m.lin(w, pfx ++ "self_attn.k_proj", .{l});
            var v_lin = try m.lin(w, pfx ++ "self_attn.v_proj", .{l});

            // Pack [q_proj, k_proj, v_proj] along axis 0 for fused QKV GEMM on GPU when all 3 are dense BF16,
            // replacing q/k/v.w with zero-copy slices of `qkv_packed` and dropping the originals from `w`
            // so zero bytes are double-billed. Similarly pack [k_proj, v_proj] when `q` is STQ and `k`/`v` are BF16.
            var qkv_packed: ?Arr = null;
            var kv_packed: ?Arr = null;
            if (on_gpu and q_lin.stq == null and k_lin.stq == null and v_lin.stq == null and
                api.dtype(q_lin.w) == .bfloat16 and api.dtype(k_lin.w) == .bfloat16 and api.dtype(v_lin.w) == .bfloat16)
            {
                const q_rows = api.getShape(q_lin.w)[0];
                const k_rows = api.getShape(k_lin.w)[0];
                const v_rows = api.getShape(v_lin.w)[0];
                const cols = api.getShape(q_lin.w)[1];
                const packed_qkv = try m.packRowsOwned(&.{ q_lin.w, k_lin.w, v_lin.w }, s);
                q_lin.w = try m.sliceRowsOwned(packed_qkv, 0, q_rows, cols, s);
                k_lin.w = try m.sliceRowsOwned(packed_qkv, q_rows, q_rows + k_rows, cols, s);
                v_lin.w = try m.sliceRowsOwned(packed_qkv, q_rows + k_rows, q_rows + k_rows + v_rows, cols, s);
                dropWeight(w, pfx ++ "self_attn.q_proj.weight", .{l});
                dropWeight(w, pfx ++ "self_attn.k_proj.weight", .{l});
                dropWeight(w, pfx ++ "self_attn.v_proj.weight", .{l});
                qkv_packed = packed_qkv;
            } else if (on_gpu and q_lin.stq != null and k_lin.stq == null and v_lin.stq == null and
                api.dtype(k_lin.w) == .bfloat16 and api.dtype(v_lin.w) == .bfloat16)
            {
                const k_rows = api.getShape(k_lin.w)[0];
                const v_rows = api.getShape(v_lin.w)[0];
                const cols = api.getShape(k_lin.w)[1];
                const packed_kv = try m.packRowsOwned(&.{ k_lin.w, v_lin.w }, s);
                k_lin.w = try m.sliceRowsOwned(packed_kv, 0, k_rows, cols, s);
                v_lin.w = try m.sliceRowsOwned(packed_kv, k_rows, k_rows + v_rows, cols, s);
                dropWeight(w, pfx ++ "self_attn.k_proj.weight", .{l});
                dropWeight(w, pfx ++ "self_attn.v_proj.weight", .{l});
                kv_packed = packed_kv;
            }

            const rot_span = cfg.rotarySpan(l);
            const theta = cfg.ropeTheta(l);
            const sc_opt = cfg.ropeScalingFor(l);
            const attn_key: RopeCacheKey = .{
                .span = rot_span,
                .theta_bits = @bitCast(theta),
                .has_scaling = sc_opt != null,
                .factor_bits = @bitCast(if (sc_opt) |sc| sc.factor else 1.0),
                .low_bits = @bitCast(if (sc_opt) |sc| sc.low_freq_factor else 1.0),
                .high_bits = @bitCast(if (sc_opt) |sc| sc.high_freq_factor else 1.0),
                .orig = if (sc_opt) |sc| sc.original_max_position_embeddings else 0,
            };
            const attn_inv = rope_cache.get(attn_key) orelse blk: {
                const rs: ?step5_rope.RopeScaling = if (sc_opt) |sc| .{
                    .factor = sc.factor,
                    .low_freq_factor = sc.low_freq_factor,
                    .high_freq_factor = sc.high_freq_factor,
                    .original_max_position_embeddings = @floatFromInt(sc.original_max_position_embeddings),
                } else null;
                try m.owned_arrays.ensureUnusedCapacity(gpa, 1);
                try rope_cache.ensureUnusedCapacity(gpa, 1);
                const inv = try step5_rope.buildInvFreqArray(gpa, rot_span, theta, rs);
                m.owned_arrays.appendAssumeCapacity(inv);
                rope_cache.putAssumeCapacity(attn_key, inv);
                break :blk inv;
            };

            var indexer: ?fwd.Indexer = null;
            var idx_inv: ?Arr = null;
            if (cfg.isSparseLayer(l)) {
                var idx_w = try getReq(w, pfx ++ "self_attn.sparse_indexer_w.weight", .{l});
                var idx: fwd.Indexer = .{
                    .q = .{ .w = try getReq(w, pfx ++ "self_attn.sparse_indexer_q.weight", .{l}) },
                    .q_norm = try getReq(w, pfx ++ "self_attn.sparse_indexer_q_norm.weight", .{l}),
                    .k = .{ .w = try getReq(w, pfx ++ "self_attn.sparse_indexer_k.weight", .{l}) },
                    .k_norm_w = try getReq(w, pfx ++ "self_attn.sparse_indexer_k_norm.weight", .{l}),
                    .k_norm_b = try getReq(w, pfx ++ "self_attn.sparse_indexer_k_norm.bias", .{l}),
                    .z = .{ .w = try getReq(w, pfx ++ "self_attn.sparse_indexer_z.weight", .{l}) },
                    .w = idx_w,
                };
                if (api.dtype(idx_w) == .float32) {
                    const wb = try m.cacheBf16Owned(idx_w, s);
                    dropWeight(w, pfx ++ "self_attn.sparse_indexer_w.weight", .{l});
                    idx_w = wb;
                    idx.w = wb;
                }
                idx.w_bf16 = idx_w;
                indexer = idx;
                const idx_span = cfg.sparse_config.rope_dim;
                const idx_key: RopeCacheKey = .{
                    .span = idx_span,
                    .theta_bits = attn_key.theta_bits,
                    .has_scaling = attn_key.has_scaling,
                    .factor_bits = attn_key.factor_bits,
                    .low_bits = attn_key.low_bits,
                    .high_bits = attn_key.high_bits,
                    .orig = attn_key.orig,
                };
                idx_inv = rope_cache.get(idx_key) orelse blk: {
                    const rs: ?step5_rope.RopeScaling = if (sc_opt) |sc| .{
                        .factor = sc.factor,
                        .low_freq_factor = sc.low_freq_factor,
                        .high_freq_factor = sc.high_freq_factor,
                        .original_max_position_embeddings = @floatFromInt(sc.original_max_position_embeddings),
                    } else null;
                    try m.owned_arrays.ensureUnusedCapacity(gpa, 1);
                    try rope_cache.ensureUnusedCapacity(gpa, 1);
                    const inv = try step5_rope.buildInvFreqArray(gpa, idx_span, theta, rs);
                    m.owned_arrays.appendAssumeCapacity(inv);
                    rope_cache.putAssumeCapacity(idx_key, inv);
                    break :blk inv;
                };
            }

            const ffn: fwd.Ffn = if (cfg.isMoeLayer(l)) blk: {
                const need_bf16_experts = !m.streamed and m.quant.expert == null;
                if (m.quant.expert != null and !m.streamed) {
                    m.stq_experts[l] = try step5_stq.loadExperts(w, l, s, gpa) orelse {
                        log.err("step5_vl: pack stamps expert_quant and layer {d} has no pair_major expert group\n", .{l});
                        return error.Step5ExpertLayout;
                    };
                }
                break :blk .{ .moe = .{
                    .gate = try getReq(w, pfx ++ "moe.gate.weight", .{l}),
                    .router_bias = if (cfg.use_moe_router_bias) try getReq(w, pfx ++ "moe.router_bias", .{l}) else getOpt(w, pfx ++ "moe.router_bias", .{l}),
                    .gate_proj = if (need_bf16_experts) try getReq(w, pfx ++ "moe.gate_proj.weight", .{l}) else none,
                    .up_proj = if (need_bf16_experts) try getReq(w, pfx ++ "moe.up_proj.weight", .{l}) else none,
                    .down_proj = if (need_bf16_experts) try getReq(w, pfx ++ "moe.down_proj.weight", .{l}) else none,
                    .share = .{
                        .gate = try m.lin(w, pfx ++ "share_expert.gate_proj", .{l}),
                        .up = try m.lin(w, pfx ++ "share_expert.up_proj", .{l}),
                        .down = try m.lin(w, pfx ++ "share_expert.down_proj", .{l}),
                    },
                } };
            } else .{ .dense = .{
                .gate = try m.lin(w, pfx ++ "mlp.gate_proj", .{l}),
                .up = try m.lin(w, pfx ++ "mlp.up_proj", .{l}),
                .down = try m.lin(w, pfx ++ "mlp.down_proj", .{l}),
            } };

            const attn: fwd.Attn = .{
                .qkv = qkv_packed,
                .kv_packed = kv_packed,
                .q = q_lin,
                .k = k_lin,
                .v = v_lin,
                .o = try m.lin(w, pfx ++ "self_attn.o_proj", .{l}),
                .g = if (cfg.use_head_wise_attn_gate) .{ .w = try getReq(w, pfx ++ "self_attn.g_proj.weight", .{l}) } else null,
                .q_norm = try getReq(w, pfx ++ "self_attn.q_norm.weight", .{l}),
                .k_norm = try getReq(w, pfx ++ "self_attn.k_norm.weight", .{l}),
                .indexer = indexer,
            };
            m.layers[l] = .{
                .idx = l,
                .input_norm = try getReq(w, pfx ++ "input_layernorm.weight", .{l}),
                .post_norm = try getReq(w, pfx ++ "post_attention_layernorm.weight", .{l}),
                .attn = attn,
                .attn_inv_freq = attn_inv,
                .idx_inv_freq = idx_inv,
                .ffn = ffn,
            };
        }

        if (!src.served) if (cfg.vision_config) |vc| {
            if (w.get("vision_model.conv1.weight") != null) {
                m.vision = try step5_vision.Tower.init(gpa, vc, w);
            }
        };
        {
            const owned_scope = api.engine.widePhase();
            defer owned_scope.end();
            const z = [_]u8{0};
            m.placeholder = try api.newData(&z, &.{1}, .uint8);
        }
        return m;
    }

    pub fn deinit(self: *Model) void {
        self.unpin();
        self.dropLastMoeAcc();
        self.freeLogitsBlocks();
        if (self.ids_fixed) |a| {
            api.free(a);
            self.ids_fixed = null;
        }
        if (self.placeholder) |a| {
            api.free(a);
            self.placeholder = null;
        }
        if (self.recorded) |p| {
            p.destroy(self.gpa);
            self.recorded = null;
        }
        if (self.plans) |p| {
            p.destroy(self.gpa);
            self.plans = null;
        }
        for (self.seats) |*seat| {
            seat.req.deinit();
            // A request that outlives the model frees what it holds itself, and parks on nothing.
            if (seat.holder) |r| {
                r.detachOffload();
                r.seat = null;
                r.model = null;
            }
        }
        if (self.bound) |r| {
            if (r != &self.own) {
                r.detachOffload();
                r.model = null;
            }
            self.bound = null;
        }
        if (self.seats.len > 0) self.gpa.free(self.seats);
        self.seats = &.{};
        self.clearPrimeTail();
        self.own.deinit();
        for (&self.stq_experts) |*rb| if (rb.*) |*b| {
            b.deinit();
            rb.* = null;
        };
        if (self.embed_gather) |*g| {
            g.deinit(self.gpa);
            self.embed_gather = null;
        }
        self.freePrefetchBias();
        if (self.vision) |*v| v.deinit();
        self.vision = null;
        for (self.owned_arrays.items) |a| api.free(a);
        self.owned_arrays.deinit(self.gpa);
        self.stream_scratch.deinit(self.gpa);
        self.gpa.destroy(self);
    }

    pub fn initPrefetchBias(self: *Model) !void {
        var sources: [max_layers]expert_stream.BiasSource = @splat(.skip);
        for (0..self.config.num_hidden_layers) |l| {
            switch (self.layers[l].ffn) {
                .moe => |moe| sources[l] = if (moe.router_bias) |rb| .{ .tensor = rb } else .{ .zeros = self.config.moe_num_experts },
                .dense => {},
            }
        }
        try expert_stream.initPrefetchBiases(self.gpa, self.s, sources[0..self.config.num_hidden_layers], self.router_bias_host[0..self.config.num_hidden_layers]);
    }

    fn freePrefetchBias(self: *Model) void {
        expert_stream.freePrefetchBiases(self.gpa, &self.router_bias_host);
    }

    fn packRowsOwned(self: *Model, parts: []const Arr, s: api.Stream) !Arr {
        if (try owned_weights.stack(parts, .rows)) |stacked| {
            errdefer api.free(stacked);
            try self.owned_arrays.append(self.gpa, stacked);
            return stacked;
        }
        const owned_scope = api.engine.widePhase();
        defer owned_scope.end();
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const cat = try o.result(try o.contiguous(try o.concat(parts, 0)));
        errdefer api.free(cat);
        try api.eval(cat);
        try self.owned_arrays.append(self.gpa, cat);
        return cat;
    }

    fn sliceRowsOwned(self: *Model, src: Arr, start_row: c_int, stop_row: c_int, cols: c_int, _: api.Stream) !Arr {
        const view = try api.slice(src, &.{ start_row, 0 }, &.{ stop_row, cols }, &.{ 1, 1 });
        errdefer api.free(view);
        try api.eval(view);
        try self.owned_arrays.append(self.gpa, view);
        return view;
    }

    fn cacheBf16Owned(self: *Model, src: Arr, s: api.Stream) !Arr {
        const n = api.size(src);
        if (n * 2 >= model_weights.importFloor(api.engine.ownWeights())) {
            const raw = (try api.data(f32, src))[0..n];
            var region: ?*model_weights.MappedRegion = try model_weights.ownedRegion(n * 2);
            errdefer if (region) |r| model_weights.destroyRegion(r);
            const dst = std.mem.bytesAsSlice(u16, region.?.ptr[0 .. n * 2]);
            f32SliceToBf16Rne(dst, raw);
            const wrapped = try model_weights.wrapOwned(&region, api.getShape(src), .bfloat16);
            errdefer api.free(wrapped);
            try self.owned_arrays.append(self.gpa, wrapped);
            return wrapped;
        }
        const owned_scope = api.engine.widePhase();
        defer owned_scope.end();
        var o: Ops = .{ .s = s };
        defer o.deinit();
        const cast = try o.result(try o.contiguous(try o.cast(src, .bfloat16)));
        errdefer api.free(cast);
        try api.eval(cast);
        try self.owned_arrays.append(self.gpa, cast);
        return cast;
    }

    fn loadStq(self: *Model, w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !?step5_stq.Bank {
        var buf: [160]u8 = undefined;
        const base = std.fmt.bufPrint(&buf, fmt, args) catch return error.Step5WeightName;
        return step5_stq.load(w, base, self.quant.trunk, &self.owned_arrays, self.gpa, self.s);
    }

    pub fn lin(self: *Model, w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !fwd.Lin {
        if (try self.loadStq(w, fmt, args)) |b| return .{ .stq = b };
        return fwd.Lin.dense(try getReq(w, fmt ++ ".weight", args));
    }

    fn dropLastMoeAcc(self: *Model) void {
        if (self.last_moe_acc) |a| {
            api.free(a);
            self.last_moe_acc = null;
        }
    }

    pub fn reset(self: *Model) void {
        self.dropLastMoeAcc();
        self.req().reset();
    }

    pub fn empty(self: *Model) void {
        self.dropLastMoeAcc();
        self.req().empty();
    }

    pub fn newRequest(self: *const Model, kv: kv_quant.KVQuantConfig) Request {
        return Request.initConfig(self.config, kv);
    }

    // ── Logits & Input Fixed Blocks (D19 / D97) ──────────────────────────────────────────────────

    pub const RowsLmHeadNax = arch_seats.ScopedOptBool;

    pub fn pushRowsLmHeadNax(self: *Model, v: ?bool) RowsLmHeadNax {
        return arch_seats.ScopedOptBool.push(&self.rows_lm_head_nax, v);
    }

    pub fn makeLogitsBlocks(self: *Model) !void {
        try fixed_ring.ensureShapeSlice(&self.logits_fixed, &.{ self.logits_rows, ci(self.config.vocab_size) }, .float32, self.s);
        self.logits_turn = 0;
    }

    pub fn freeLogitsBlocks(self: *Model) void {
        fixed_ring.freeSlice(&self.logits_fixed);
    }

    /// Rows held by each request's double-buffered logits block (`verify_rows_max` when MTP/keep_hidden is active,
    /// `1` otherwise), decoupled from `logits_rows` (sample arena) and from 32-row joined ticks.
    pub fn requestLogitsRows(self: *const Model) c_int {
        return if (self.keep_hidden or self.mtp_layers > 0) fwd.verify_rows_max else 1;
    }

    pub fn makeRequestLogits(self: *Model, r: *Request) !void {
        if (self.keep_hidden or self.mtp_layers > 0) try self.makeHiddenBlocks(r);
        const want_rows = self.requestLogitsRows();
        if (r.logits_fixed[0]) |b0| if (r.logits_fixed[1] != null and api.getShape(b0)[0] >= want_rows) return;
        const owned = api.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShapeSlice(&r.logits_fixed, &.{ want_rows, ci(self.config.vocab_size) }, .float32, self.s);
    }

    pub fn makeHiddenBlocks(self: *Model, r: *Request) !void {
        if (r.hidden_fixed != null and r.verify_hiddens_fixed != null) return;
        const owned = api.engine.widePhase();
        defer owned.end();
        try fixed_ring.ensureShape(&r.hidden_fixed, &.{ 1, ci(self.config.hidden_size) }, .float32, self.s);
        try fixed_ring.ensureShape(&r.verify_hiddens_fixed, &.{ fwd.verify_rows_max, ci(self.config.hidden_size) }, .float32, self.s);
    }

    pub fn ensureMtpState(self: *Model, r: *Request, num_layers: usize) !*@import("step5_mtp.zig").MtpRequestState {
        const mtp = @import("step5_mtp.zig");
        const want = @min(num_layers, mtp.max_layers);
        if (r.mtp_state.num_layers != want or !std.meta.eql(r.mtp_state.kv_cfg, r.kv)) {
            r.mtp_state.deinit();
            r.mtp_state = mtp.MtpRequestState.init(self.config, want, r.kv);
        }
        if (want > 0 and r.mtp_state.tail_h[0] == null) {
            try r.mtp_state.reserve(self.s);
        }
        return &r.mtp_state;
    }

    fn saveLastHidden(self: *Model, r: *Request, hs: Arr) !void {
        const h_dim = ci(self.config.hidden_size);
        const rows = api.getShape(hs)[0];
        const last = if (rows == 1)
            try api.retain(hs)
        else
            try api.slice(hs, &.{ rows - 1, 0 }, &.{ rows, h_dim }, &.{ 1, 1 });
        defer api.free(last);
        // Release prior share BEFORE in-place write so `r.hidden_fixed` is sole on Cooler's closed pool.
        fixed_ring.freeOne(&r.last_hidden);
        try writeFixed(&r.hidden_fixed, last, &.{ 1, h_dim }, self.s);
        r.last_hidden = try api.retain(r.hidden_fixed.?);
    }

    fn saveVerifyHiddens(self: *Model, r: *Request, hs: Arr, rows: usize) !void {
        const h_dim = ci(self.config.hidden_size);
        try writeFixed(&r.verify_hiddens_fixed, hs, &.{ fwd.verify_rows_max, h_dim }, self.s);
        r.verify_hiddens_len = rows;
    }

    pub fn dropHidden(self: *Model) void {
        const r = self.req();
        fixed_ring.freeOne(&r.last_hidden);
        r.verify_hiddens_len = 0;
    }

    pub fn clearPrimeTail(self: *Model) void {
        if (self.prime_tail_buf) |b| {
            self.gpa.free(b);
            self.prime_tail_buf = null;
        }
        self.prime_tail_want = 0;
        self.prime_tail_rows = 0;
    }

    fn savePrimeTail(self: *Model, hs: Arr, tail_n: usize) !void {
        const rows: usize = @intCast(api.getShape(hs)[0]);
        const h_dim: usize = self.config.hidden_size;
        const take_n = @min(rows, tail_n);
        if (take_n == 0) return;
        try api.eval(hs);
        const src = (try api.data(f32, hs))[(rows - take_n) * h_dim .. rows * h_dim];
        if (self.prime_tail_buf) |old| self.gpa.free(old);
        self.prime_tail_buf = null;
        self.prime_tail_rows = 0;
        const dst = try self.gpa.alloc(f32, take_n * h_dim);
        @memcpy(dst, src);
        self.prime_tail_buf = dst;
        self.prime_tail_rows = take_n;
    }

    pub fn hasHandover(self: *const Model, r: *const Request) bool {
        return self.keep_hidden and r.last_hidden != null;
    }

    pub fn takeVerifyHiddens(self: *const Model, r: *Request, keep: usize) ?Arr {
        const len = r.verify_hiddens_len;
        r.verify_hiddens_len = 0;
        const buf = r.verify_hiddens_fixed orelse return null;
        if (keep == 0 or keep > len) return null;
        return api.slice(buf, &.{ 0, 0 }, &.{ ci(keep), ci(self.config.hidden_size) }, &.{ 1, 1 }) catch null;
    }

    pub const ids_rows: c_int = @import("../billing/policy.zig").PREFILL_CHUNK_LADDER[0];

    pub fn makeIdsBlock(self: *Model) !void {
        try fixed_ring.ensureShape(&self.ids_fixed, &.{ 1, ids_rows }, .uint32, self.s);
    }

    pub fn idsInput(self: *Model, ids: []const i32) !Arr {
        if (ids.len > ids_rows) return error.Step5IdsPastBlock;
        const block = self.ids_fixed orelse return error.Step5IdsBlockMissing;
        return fixed_ring.idsInputU32(block, ids, self.s);
    }

    // ── Embedding & Splice ───────────────────────────────────────────────────────────────────────

    pub fn splicesImage(self: *const Model, ids: []const u32, image: ?VisionRows) bool {
        const vr = image orelse return false;
        const n_img = api.size(vr.rows) / self.config.hidden_size;
        return vr.offset < n_img and std.mem.indexOfScalar(u32, ids, self.config.image_token_id) != null;
    }

    /// Embeds token ids to FP32 `[ids.len, hidden]` residual rows (caller owns).
    pub fn embedRows(self: *Model, ids: []const u32) !Arr {
        return self.embedRowsWith(ids, null);
    }

    fn embedTextRows(self: *const Model, o: *Ops, ids: []const u32) !Arr {
        if (self.embed_gpu) |g| return o.own(try g.rows(self.gpa, o.s, ids));
        if (self.embed_gather) |g| {
            const out = try self.gpa.alloc(f32, ids.len * g.dim);
            defer self.gpa.free(out);
            try g.rows(self.gpa, ids, out);
            const arr = try o.own(try api.newData(out.ptr, &.{ ci(ids.len), ci(g.dim) }, .float32));
            try api.eval(arr);
            return arr;
        }
        const id_arr = try o.own(try api.newData(ids.ptr, &.{ci(ids.len)}, .uint32));
        return o.cast(try o.take(self.embed, id_arr, 0), .float32);
    }

    /// Embeds `ids` with optional `VisionRows` spliced at `image_token_id`, returning FP32 `[ids.len, hidden]` (caller owns).
    pub fn embedRowsWith(self: *Model, ids: []const u32, image: ?VisionRows) !Arr {
        if (ids.len == 0) return error.Step5EmptyInput;
        const splicing = self.splicesImage(ids, image);
        var safe_ids: []const u32 = ids;
        var safe_buf: ?[]u32 = null;
        defer if (safe_buf) |b| self.gpa.free(b);
        var img_count: usize = 0;
        if (splicing) {
            const b = try self.gpa.alloc(u32, ids.len);
            safe_buf = b;
            for (ids, b) |id, *dst| {
                if (id == self.config.image_token_id) {
                    dst.* = 0;
                    img_count += 1;
                } else dst.* = id;
            }
            safe_ids = b;
            const vr = image.?;
            const total_elems = api.size(vr.rows);
            if (total_elems % self.config.hidden_size != 0) return error.Step5ImageSpliceMismatch;
            const n_img = total_elems / self.config.hidden_size;
            const end = std.math.add(usize, vr.offset, img_count) catch return error.Step5ImageSpliceMismatch;
            if (end > n_img) return error.Step5ImageSpliceMismatch;
        }

        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const text_f32 = try self.embedTextRows(&o, safe_ids);

        if (!splicing or img_count == 0) return o.result(text_f32);

        const vr = image.?;
        const flat_img = try o.reshape(vr.rows, &.{ @intCast(api.size(vr.rows) / self.config.hidden_size), ci(self.config.hidden_size) });
        const img_slice = try o.cast(try o.slice(flat_img, 0, ci(vr.offset), ci(vr.offset + img_count)), .float32);
        const combined = try o.concat(&.{ text_f32, img_slice }, 0);
        const gather_idx = try self.gpa.alloc(u32, ids.len);
        defer self.gpa.free(gather_idx);
        var img_cursor: usize = 0;
        for (ids, gather_idx, 0..) |id, *dst, ti| {
            if (id == self.config.image_token_id) {
                dst.* = @intCast(ids.len + img_cursor);
                img_cursor += 1;
            } else dst.* = @intCast(ti);
        }
        const idx_arr = try o.own(try api.newData(gather_idx.ptr, &.{ci(ids.len)}, .uint32));
        return o.result(try o.take(combined, idx_arr, 0));
    }

    // ── Per-Layer Pass & MoE Dispatch (BF16 / STQ × Resident / Streamed) ─────────────────────────

    /// Runs layer `l` on `self.req()` at position `pos`, returning `[T, hidden]` FP32 (caller owns).
    pub fn passLayer(self: *Model, l: usize, hs: Arr, pos: usize) !Arr {
        var lo: Ops = .{ .s = self.s };
        defer lo.deinit();
        const req_ = self.req();
        const layer = &self.layers[l];
        const at: ?fwd.At = if (self.tap) |tp| .{ .tap = tp, .layer = l } else null;
        const attn_in = try fwd.preAttn(&lo, &self.config, layer, hs, at);
        const attn_out = try fwd.forwardAttn(&lo, self.gpa, &self.config, layer, attn_in, &req_.state[l], pos, at, null);
        const mid = try fwd.postAttn(&lo, &self.config, layer, hs, attn_out, at);
        const ffn_out = try self.runFfn(&lo, l, mid.ffn_in, at);
        const out = try lo.binary(.add, mid.residual_mid, ffn_out);
        return lo.result(out);
    }

    /// Releases layer `l`'s state (used by `step5_layer_major.zig` immediately after finishing a layer).
    pub fn releaseLayer(self: *Model, l: usize) void {
        if (l < self.config.num_hidden_layers) self.req().state[l].deinit();
    }

    /// Final RMSNorm + `lm_head` according to `mode`, tapping `.head_in` when `self.tap != null`. Caller owns result.
    pub fn readout(self: *Model, hs: Arr, mode: Readout) !Arr {
        if (mode == .none) {
            if (self.tap) |tp| {
                var o: Ops = .{ .s = self.s };
                defer o.deinit();
                const normed = try fwd.rmsNorm(&o, hs, self.final_norm, self.config.rms_norm_eps, true, .bfloat16);
                try fwd.At.input(.{ .tap = tp, .layer = self.config.num_hidden_layers }, .head_in, normed);
            }
            return none;
        }
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const at: ?fwd.At = if (self.tap) |tp| .{ .tap = tp, .layer = self.config.num_hidden_layers } else null;
        const all_logits = mode == .all;
        const hidden_last = mode == .hidden_last;
        const out = try fwd.forwardHeadWith(&o, &self.config, hs, self.final_norm, self.lm_head, all_logits, hidden_last, self.rows_lm_head_nax orelse false, at);
        return o.result(out);
    }

    fn runFfn(self: *Model, o: *Ops, l: usize, ffn_in: Arr, at: ?fwd.At) !Arr {
        const exact = api.engine.exactF32();
        defer exact.end();
        const layer = &self.layers[l];
        return switch (layer.ffn) {
            .dense => |mlp| blk: {
                const mlp_out = try fwd.forwardDenseMlp(o, ffn_in, mlp, self.config.swigluLimit(l), at);
                break :blk try o.cast(mlp_out, .float32);
            },
            .moe => |moe| try self.runMoe(o, l, moe, ffn_in, at),
        };
    }

    fn runMoe(self: *Model, o: *Ops, l: usize, moe: fwd.Moe, ffn_in: Arr, at: ?fwd.At) !Arr {
        if (self.stq_experts[l]) |*rb| return self.moeStqRouted(o, l, moe, ffn_in, rb, null, at);
        const engine = self.experts orelse return self.moeBf16Resident(o, l, moe, ffn_in, at);
        if (self.quant.expert != null) {
            if (engine.residentRoute(@intCast(l))) |rr| return self.moeStqRouted(o, l, moe, ffn_in, rr.bank, rr.map, at);
            return self.moeStqStreamed(o, l, moe, ffn_in, engine, at);
        }
        return self.moeBf16Streamed(o, l, moe, ffn_in, engine, at);
    }

    fn moeBf16Resident(self: *Model, o: *Ops, l: usize, moe: fwd.Moe, ffn_in: Arr, at: ?fwd.At) !Arr {
        const e_num = self.config.moe_num_experts;
        const top_k = self.config.moe_top_k;
        const limit = self.config.swigluLimit(l);
        const routed = try fwd.routeLayer(o, self.gpa, &self.config, moe, ffn_in, null, null);
        const ids_host = try fwd.hostPicks(self.gpa, o, routed.picks, @intCast(e_num));
        defer self.gpa.free(ids_host);
        if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, ids_host, routed.weights);
        const moe_out = try fwd.forwardBf16Banks(o, self.gpa, ffn_in, ids_host, routed.weights, moe.gate_proj, moe.up_proj, moe.down_proj, top_k, limit, .bfloat16, at);
        const shared_out = try fwd.forwardShared(o, &self.config, l, moe, ffn_in, at);
        return o.binary(.add, try o.cast(moe_out, .float32), try o.cast(shared_out, .float32));
    }

    fn moeBf16Streamed(self: *Model, o: *Ops, l: usize, moe: fwd.Moe, ffn_in: Arr, engine: *expert_stream.Engine, at: ?fwd.At) !Arr {
        const e_num = self.config.moe_num_experts;
        const top_k = self.config.moe_top_k;
        const limit = self.config.swigluLimit(l);
        const rows_in: usize = @intCast(api.getShape(ffn_in)[0]);
        const pen = if (rows_in <= exl3.kernels.DECODE_ROWS_MAX) try self.cachePenalty(o, engine, l) else null;
        const routed = try fwd.routeLayer(o, self.gpa, &self.config, moe, ffn_in, pen, null);
        const ids_host = try fwd.hostPicks(self.gpa, o, routed.picks, @intCast(e_num));
        defer self.gpa.free(ids_host);
        if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, ids_host, routed.weights);

        // Pinned all-experts layer (layer-major capture).
        if (self.pinned) |*p| if (p.layer == l) {
            const slot_ids = try self.gpa.alloc(u32, ids_host.len);
            defer self.gpa.free(slot_ids);
            for (ids_host, slot_ids) |e, *d| d.* = p.prepared.remapped[e];
            const moe_out = try fwd.forwardBf16Banks(
                o,
                self.gpa,
                ffn_in,
                slot_ids,
                routed.weights,
                p.prepared.quantOperand(.gate_w),
                p.prepared.quantOperand(.up_w),
                p.prepared.quantOperand(.down_w),
                top_k,
                limit,
                .bfloat16,
                at,
            );
            const shared_out = try fwd.forwardShared(o, &self.config, l, moe, ffn_in, at);
            return o.binary(.add, try o.cast(moe_out, .float32), try o.cast(shared_out, .float32));
        };

        const slots_cap = engine.slotsPerLayer();
        const has_union = !engine.geometry.union_within_cache;
        const t = api.getShape(ffn_in)[0];
        const h = api.getShape(ffn_in)[1];

        // When a union workspace is available, or all picks fit within cache slots in one group, run in a single pass.
        if (has_union or ids_host.len <= slots_cap) {
            const occurrences = try self.gpa.alloc(u16, ids_host.len);
            defer self.gpa.free(occurrences);
            const slot_ids = try self.gpa.alloc(u32, ids_host.len);
            defer self.gpa.free(slot_ids);
            for (ids_host, occurrences) |v, *d| d.* = @intCast(v);
            var prepared = try prepareRoute(engine, @intCast(l), occurrences, @min(ids_host.len, e_num));
            defer prepared.deinit();
            for (prepared.remapped, slot_ids) |v, *d| d.* = v;
            const moe_out = try fwd.forwardBf16Banks(
                o,
                self.gpa,
                ffn_in,
                slot_ids,
                routed.weights,
                prepared.quantOperand(.gate_w),
                prepared.quantOperand(.up_w),
                prepared.quantOperand(.down_w),
                top_k,
                limit,
                .bfloat16,
                at,
            );
            const shared_out = try fwd.forwardShared(o, &self.config, l, moe, ffn_in, at);
            return o.binary(.add, try o.cast(moe_out, .float32), try o.cast(shared_out, .float32));
        }

        // Cache-only multi-group batching (`union_within_cache == true`): partition distinct experts into cache-sized groups.
        const groups = try expertGroups(self.gpa, ids_host, slots_cap);
        defer self.gpa.free(groups);
        const max_g = mostGroups(ids_host.len, e_num, slots_cap);
        const real_g = groupCount(groups);
        const n_groups: u32 = if (max_g > 1)
            if (plan_api.choose(@src(), bool, real_g > 1)) @intCast(plan_api.bound(real_g, max_g)) else 1
        else
            1;
        const occurrences = try self.gpa.alloc(u16, ids_host.len);
        defer self.gpa.free(occurrences);
        const slot_ids = try self.gpa.alloc(u32, ids_host.len);
        defer self.gpa.free(slot_ids);
        const mask_v = try self.gpa.alloc(f32, ids_host.len);
        defer self.gpa.free(mask_v);

        var sum = try fwd.placedZeros(o.s, t, h);
        var handed = false;
        errdefer if (!handed) api.free(sum);
        var gi: u32 = 0;
        while (gi < n_groups) : (gi += 1) {
            var first: u16 = 0;
            for (ids_host, groups) |v, gv| if (gv == gi) {
                first = @intCast(v);
                break;
            };
            for (ids_host, groups, occurrences, mask_v) |v, gv, *d, *mv| {
                d.* = if (gv == gi) @intCast(v) else first;
                mv.* = if (gv == gi) 1 else 0;
            }
            var prepared = try prepareRoute(engine, @intCast(l), occurrences, @min(ids_host.len, slots_cap));
            defer prepared.deinit();
            for (prepared.remapped, slot_ids) |v, *d| d.* = v;
            {
                var go: Ops = .{ .s = o.s };
                defer go.deinit();
                const mask = try go.own(try api.newData(mask_v.ptr, &.{ t, ci(top_k) }, .float32));
                const w = try go.binary(.mul, routed.weights, mask);
                const part = try fwd.forwardBf16Banks(
                    &go,
                    self.gpa,
                    ffn_in,
                    slot_ids,
                    w,
                    prepared.quantOperand(.gate_w),
                    prepared.quantOperand(.up_w),
                    prepared.quantOperand(.down_w),
                    top_k,
                    limit,
                    .float32,
                    at,
                );
                const val = try go.binary(.add, sum, part);
                try fwd.landRowsAsync(o.s, &sum, val);
            }
            if (gi + 1 < n_groups and api.isStream(o.s)) try api.eval(sum);
        }
        handed = true;
        const acc = try o.own(sum);
        const shared_out = try fwd.forwardShared(o, &self.config, l, moe, ffn_in, at);
        return o.binary(.add, try o.cast(try o.cast(acc, .bfloat16), .float32), try o.cast(shared_out, .float32));
    }

    fn moeStqRouted(self: *Model, o: *Ops, l: usize, moe: fwd.Moe, ffn_in: Arr, rb: *const exl3.Ragged, slot_map: ?Arr, at: ?fwd.At) !Arr {
        const routed = try fwd.routeLayer(o, self.gpa, &self.config, moe, ffn_in, null, slot_map);
        if (at) |a| {
            const host = try fwd.hostPicks(self.gpa, o, routed.picks, @intCast(self.config.moe_num_experts));
            defer self.gpa.free(host);
            try a.tap.routes(a.tap.ctx, a.layer, host, routed.weights);
        }
        const slots = routed.slots orelse routed.picks;
        const limit = self.config.swigluLimit(l);
        const moe_out = try o.own(try step5_stq.routedAs(o.s, self.quant.expert.?, limit, rb, ffn_in, slots, routed.weights, .bfloat16));
        const shared_out = try fwd.forwardShared(o, &self.config, l, moe, ffn_in, at);
        return o.binary(.add, try o.cast(moe_out, .float32), try o.cast(shared_out, .float32));
    }

    fn cachePenalty(self: *Model, o: *Ops, engine: *expert_stream.Engine, l: usize) !?Arr {
        if (!(engine.cache_bias > 0)) return null;
        const experts = self.config.moe_num_experts;
        const host = try StreamScratch.ensure(f32, &self.stream_scratch.penalty, self.gpa, experts);
        if (!try engine.cachePenaltyHost(@intCast(l), host)) return null;
        return try o.own(try api.newData(host.ptr, &.{ci(experts)}, .float32));
    }

    /// Whether streamed STQ wide prefill retains `last_moe_acc` across the layer boundary (`l -> l+1`).
    /// Active in BOTH dry planning and live execution so `step5_plan.regionAt` measures the exact live cross-layer overlap.
    pub fn prefillSplitKeepAccLive(use_split: bool, rows: c_int, on_engine: bool, has_drop: bool, warm_cache_only: bool) bool {
        return use_split and rows >= 512 and on_engine and !has_drop and !warm_cache_only;
    }

    pub fn prefillSplitAsync(use_split: bool, rows: c_int, on_engine: bool, dry: bool, has_drop: bool, warm_cache_only: bool) bool {
        return !dry and prefillSplitKeepAccLive(use_split, rows, on_engine, has_drop, warm_cache_only);
    }

    fn moeStqStreamed(self: *Model, o: *Ops, l: usize, moe: fwd.Moe, ffn_in: Arr, engine: *expert_stream.Engine, at: ?fwd.At) !Arr {
        std.debug.assert(!self.stream_scratch.in_use);
        self.stream_scratch.in_use = true;
        defer self.stream_scratch.in_use = false;
        const dry = api.engine.dryOn();
        const rows_in: usize = @intCast(api.getShape(ffn_in)[0]);
        const limit = self.config.swigluLimit(l);

        const pred_layer: ?usize = blk: {
            if (at != null or self.prefetch_lead_rows == 0 or rows_in == 0 or rows_in > exl3.kernels.DECODE_ROWS_MAX) break :blk null;
            const target = l + self.prefetch_lead_rows;
            if (target >= self.config.num_hidden_layers or self.layers[target].ffn != .moe) break :blk null;
            if (!dry and !engine.canPrefetch(@intCast(target))) break :blk null;
            break :blk target;
        };
        if (api.isStream(o.s) and !dry and rows_in <= exl3.kernels.DECODE_ROWS_MAX and engine.cache_bias > 0 and self.prefetch_lead_rows > 0 and engine.prefetchPending(@intCast(l))) try api.engine.submit();
        const pen = if (rows_in <= exl3.kernels.DECODE_ROWS_MAX) try self.cachePenalty(o, engine, l) else null;
        const routed = try fwd.routeLayer(o, self.gpa, &self.config, moe, ffn_in, pen, null);
        const picks_c = if (api.dtype(routed.picks) == .uint32) try o.contiguous(routed.picks) else try o.contiguous(try o.cast(routed.picks, .uint32));
        // Predict layer `l + prefetch_lead_rows` router logits in pass 1 alongside `routeLayer(l)` so reading them
        // after `prepareRoute(l)` needs zero GPU wait and overlaps background SSD prefetch with GPU `routed(l) + Attn(l+1)`.
        const pred_logits: ?Arr = if (pred_layer) |pl| blk: {
            const pg = self.layers[pl].ffn.moe.gate;
            break :blk try o.contiguous(try fwd.mmByRow(o, try o.cast(ffn_in, .float32), try o.transpose(try o.cast(pg, .float32), &.{ 1, 0 })));
        } else null;
        if (api.isStream(o.s) and !dry) try api.engine.submit();

        const shape = api.getShape(routed.weights);
        const dec = self.quant.expert.?;
        const is_wide = shape[0] > exl3.kernels.DECODE_ROWS_MAX;
        const use_split = at == null and is_wide and engine.grouped_union.len == expert_quant.component_count;
        const shared_opt: ?Arr = if (at == null) try fwd.forwardShared(o, &self.config, l, moe, ffn_in, null) else null;
        if (api.isStream(o.s) and !dry) try api.engine.submit();

        const keep_acc_live = prefillSplitKeepAccLive(use_split, shape[0], api.isStream(o.s), engine.geometry.drop != null, engine.warm_cache_only);
        const pre_async = prefillSplitAsync(use_split, shape[0], api.isStream(o.s), dry, engine.geometry.drop != null, engine.warm_cache_only);
        if (keep_acc_live) {
            if (self.last_moe_acc) |prev| {
                self.last_moe_acc = null;
                defer api.free(prev);
                if (pre_async) try api.engine.waitWritten(prev);
            } else if (pre_async and engine.pendingReaders() > 0) {
                try api.synchronize(o.s);
            }
            if (pre_async) {
                engine.drainPendingReaders();
                try engine.startPrefillSplit(@intCast(l));
            }
        }
        errdefer if (pre_async) engine.cancelPrefillSplit();

        const e_num: u32 = @intCast(self.config.moe_num_experts);
        const host = if (is_wide)
            try fwd.hostPicksInto(self.gpa, &self.stream_scratch.picks, o, picks_c, e_num)
        else
            try fwd.hostPicksAsyncInto(self.gpa, &self.stream_scratch.picks, o, picks_c, e_num);
        if (at) |a| try a.tap.routes(a.tap.ctx, a.layer, host, routed.weights);

        const occurrences = try StreamScratch.ensure(u16, &self.stream_scratch.occurrences, self.gpa, host.len);
        const slots = try StreamScratch.ensure(u32, &self.stream_scratch.slots, self.gpa, host.len);

        if (use_split) {
            for (host, occurrences) |v, *d| d.* = @intCast(v);
            var prepared = if (dry)
                try engine.prepareDrySplit(@intCast(l), occurrences)
            else if (pre_async)
                try engine.finishPrefillSplit(occurrences)
            else
                try engine.prepareHostWide(@intCast(l), occurrences);
            defer prepared.deinit();
            const rb = prepared.ragged orelse return error.Step5ExpertLayout;
            for (prepared.remapped, slots) |v, *d| d.* = v;
            var ko: Ops = .{ .s = o.s };
            defer ko.deinit();
            const pk = try ko.own(try api.newData(slots.ptr, &.{ shape[0], shape[1] }, .uint32));
            const acc = try o.own(try step5_stq.routedAs(ko.s, dec, limit, rb, ffn_in, pk, routed.weights, .bfloat16));
            if (keep_acc_live and l + 1 < self.config.num_hidden_layers) {
                const keep_acc = try api.retain(acc);
                errdefer api.free(keep_acc);
                if (pre_async) try api.engine.submit();
                self.dropLastMoeAcc();
                self.last_moe_acc = keep_acc;
            }
            return o.binary(.add, try o.cast(acc, .float32), try o.cast(shared_opt.?, .float32));
        }

        const pools = engine.layerPools(@intCast(l));
        const batches = try planStqBatches(self.gpa, &self.stream_scratch, pools, host);
        const max_groups = batches.max_groups;
        const groups = batches.groups;
        const real_groups = groupCount(groups);
        const n_groups: u32 = if (!is_wide and max_groups > 1)
            if (plan_api.choose(@src(), bool, real_groups > 1)) @intCast(plan_api.bound(real_groups, max_groups)) else 1
        else
            @intCast(plan_api.bound(real_groups, max_groups));

        if (max_groups == 1 and at == null) {
            for (host, occurrences) |v, *d| d.* = @intCast(v);
            var prepared = try prepareRoute(engine, @intCast(l), occurrences, @min(host.len, pools.minSlots()));
            defer prepared.deinit();
            const rb = prepared.ragged orelse return error.Step5ExpertLayout;
            for (prepared.remapped, slots) |v, *d| d.* = v;
            var go: Ops = .{ .s = o.s };
            defer go.deinit();
            const pk = try go.own(try api.newData(slots.ptr, &.{ shape[0], shape[1] }, .uint32));
            const acc = try o.own(try step5_stq.routedAs(o.s, dec, limit, rb, ffn_in, pk, routed.weights, .bfloat16));
            const fin = try o.binary(.add, try o.cast(acc, .float32), try o.cast(shared_opt.?, .float32));
            if (pred_logits) |pl_arr| {
                if (api.isStream(o.s) and !dry) try api.engine.submit();
                issueStep5Prefetch(self, engine, pred_layer.?, pl_arr, self.config.moe_top_k);
            }
            return fin;
        }

        const mask_v = try StreamScratch.ensure(f32, &self.stream_scratch.mask_v, self.gpa, host.len);
        var sum = try fwd.placedZeros(o.s, shape[0], api.getShape(ffn_in)[1]);
        var handed = false;
        errdefer if (!handed) api.free(sum);
        if (api.isStream(o.s) and !dry) try api.engine.submit();
        var gi: u32 = 0;
        while (gi < n_groups) : (gi += 1) {
            var first: u16 = 0;
            for (host, groups) |v, gv| if (gv == gi) {
                first = @intCast(v);
                break;
            };
            for (host, groups, occurrences, mask_v) |v, gv, *d, *mv| {
                d.* = if (gv == gi) @intCast(v) else first;
                mv.* = if (gv == gi) 1 else 0;
            }
            var prepared = try prepareRoute(engine, @intCast(l), occurrences, @min(host.len, pools.minSlots()));
            defer prepared.deinit();
            const rb = prepared.ragged orelse return error.Step5ExpertLayout;
            const skip_slot: ?u32 = if (is_wide) @intCast(rb.experts) else null;
            for (prepared.remapped, groups, slots) |v, gv, *d| d.* = if (gv == gi) v else (skip_slot orelse v);
            {
                var go: Ops = .{ .s = o.s };
                defer go.deinit();
                const pk = try go.own(try api.newData(slots.ptr, &.{ shape[0], shape[1] }, .uint32));
                const mask = try go.own(try api.newData(mask_v.ptr, &.{ shape[0], shape[1] }, .float32));
                const w = try go.binary(.mul, routed.weights, mask);
                var ko: Ops = .{ .s = o.s };
                defer ko.deinit();
                const part = try ko.own(try step5_stq.routed(ko.s, dec, limit, rb, ffn_in, pk, w));
                const val = try ko.binary(.add, sum, part);
                try fwd.landRowsAsync(ko.s, &sum, val);
            }
            if (gi + 1 < n_groups and api.isStream(o.s)) try api.eval(sum);
        }
        handed = true;
        const acc = try o.own(sum);
        const sh_out = shared_opt orelse try fwd.forwardShared(o, &self.config, l, moe, ffn_in, at);
        const fin = try o.binary(.add, try o.cast(try o.cast(acc, .bfloat16), .float32), try o.cast(sh_out, .float32));
        if (pred_logits) |pl_arr| {
            if (api.isStream(o.s) and !dry) try api.engine.submit();
            issueStep5Prefetch(self, engine, pred_layer.?, pl_arr, self.config.moe_top_k);
        }
        return fin;
    }

    // ── Served Forward & Joined Decode Ticks ─────────────────────────────────────────────────────

    pub fn forwardReadout(self: *Model, ids: []const u32, mode: Readout) !Arr {
        return self.forwardSplicedServed(ids, null, mode);
    }

    pub fn forwardServed(self: *Model, ids: []const u32, image: ?VisionRows, mode: Readout) !Arr {
        const target_rows: c_int = if (self.bound != null) self.requestLogitsRows() else self.logits_rows;
        if (self.logits_fixed[0] != null and mode == .all and ids.len > @as(usize, @intCast(target_rows)) and plan_api.planned()) {
            @import("../log.zig").err("[plan] a round of {d} rows reads out more than the {d} rows the planned load's logits blocks hold\n", .{ ids.len, target_rows });
            return error.Step5ReadoutPastBlock;
        }
        const logits = try self.forwardSplicedServed(ids, image, mode);
        if (!plan_api.planned() or self.logits_fixed[0] == null or mode == .none) return logits;
        defer api.free(logits);
        const blocks: *[2]?Arr = if (self.bound) |r| &r.logits_fixed else &self.logits_fixed;
        const turn_ptr: *u1 = if (self.bound) |r| &r.logits_turn else &self.logits_turn;
        const turn = try pickSolePair(blocks, turn_ptr, self.s);
        const block = &blocks[turn];
        try writeFixed(block, logits, &.{ target_rows, ci(self.config.vocab_size) }, self.s);
        return api.slice(block.*.?, &.{ 0, 0 }, api.getShape(logits), &.{ 1, 1 });
    }

    pub fn forwardSplicedServed(self: *Model, ids: []const u32, image: ?VisionRows, mode: Readout) !Arr {
        const req_ = self.req();
        const p0 = req_.pos;
        var hs = try self.embedRowsWith(ids, image);
        errdefer api.free(hs);
        errdefer self.reset();
        defer self.dropLastMoeAcc();
        req_.version += 1;
        for (0..self.config.num_hidden_layers) |l| {
            const next = try self.passLayer(l, hs, p0);
            api.free(hs);
            hs = next;
        }
        self.dropLastMoeAcc();
        if (self.keep_hidden) {
            try self.saveLastHidden(req_, hs);
            if (ids.len <= @as(usize, @intCast(fwd.verify_rows_max))) {
                try self.saveVerifyHiddens(req_, hs, ids.len);
            } else {
                req_.verify_hiddens_len = 0;
                if (self.prime_tail_want > 0 and mode != .all and !req_.marked and req_.verify == null and !api.engine.dryOn()) {
                    try self.savePrimeTail(hs, @min(ids.len, self.prime_tail_want));
                }
            }
            if (mode != .all and !req_.marked and req_.verify == null and self.prime_tail_want == 0 and req_.mtp_state.committed_pos > 0) {
                req_.mtp_state.empty();
            }
        } else {
            self.dropHidden();
            if (req_.mtp_state.committed_pos > 0) req_.mtp_state.empty();
        }
        if (mode == .none and !api.engine.dryOn()) if (self.experts) |eng| if (eng.pendingReaders() > 0) {
            try api.eval(hs);
            eng.drainPendingReaders();
        };
        const logits = try self.readout(hs, mode);
        errdefer if (mode != .none) api.free(logits);
        api.free(hs);
        hs = none;
        try self.submitState(if (mode == .none) null else logits);
        req_.pos = p0 + ids.len;
        return logits;
    }

    /// Joined single-token decode across `segs[0..N]` concurrent requests (`1 <= N <= joinedRowsMax()`).
    pub fn extendRows(self: *Model, segs: []const Seg) !Arr {
        const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
        const n = segs.len;
        if (n == 0 or n > @as(usize, @intCast(fwd.joinedRowsMax()))) return error.Step5RowsWidth;
        for (segs, 0..) |sg, i| for (segs[0..i]) |other| {
            if (other.request == sg.request) return error.Step5RowsSameRequest;
        };
        errdefer for (segs) |sg| sg.request.reset();

        var ids_buf: [max_rows]u32 = undefined;
        var pos_buf: [max_rows]c_int = undefined;
        var state_ptrs: [max_rows]*step5_store.LayerState = undefined;
        for (segs, 0..) |sg, i| {
            ids_buf[i] = sg.id;
            pos_buf[i] = @intCast(sg.request.pos);
            sg.request.version += 1;
        }

        var hs = try self.embedRows(ids_buf[0..n]);
        errdefer api.free(hs);
        defer self.dropLastMoeAcc();

        for (0..self.config.num_hidden_layers) |l| {
            var lo: Ops = .{ .s = self.s };
            defer lo.deinit();
            for (segs, 0..) |sg, i| state_ptrs[i] = &sg.request.state[l];
            const layer = &self.layers[l];
            const attn_in = try fwd.preAttn(&lo, &self.config, layer, hs, null);
            const attn_out = try fwd.forwardAttnJoined(&lo, self.gpa, &self.config, layer, attn_in, state_ptrs[0..n], pos_buf[0..n]);
            const mid = try fwd.postAttn(&lo, &self.config, layer, hs, attn_out, null);
            const ffn_out = try self.runFfn(&lo, l, mid.ffn_in, null);
            const next = try lo.result(try lo.binary(.add, mid.residual_mid, ffn_out));
            api.free(hs);
            hs = next;
        }
        self.dropLastMoeAcc();
        if (self.keep_hidden) {
            const h_dim = ci(self.config.hidden_size);
            for (segs, 0..) |sg, i| {
                const row = try api.slice(hs, &.{ ci(i), 0 }, &.{ ci(i + 1), h_dim }, &.{ 1, 1 });
                defer api.free(row);
                try self.saveLastHidden(sg.request, row);
                sg.request.verify_hiddens_len = 0;
                if (sg.request.mtp_state.committed_pos > 0) sg.request.mtp_state.empty();
            }
        }
        const logits = try self.readout(hs, .all);
        errdefer api.free(logits);
        api.free(hs);
        hs = none;
        try self.submitStates(segs, logits);
        for (segs) |sg| sg.request.pos += 1;
        return logits;
    }

    /// Joined variable-width decode/verify across `groups[0..N]` concurrent requests (`sum(ids.len) <= joinedRowsMax()`).
    pub fn extendGroups(self: *Model, groups: []const Group) !Arr {
        const max_rows: usize = @intCast(exl3.project_rows.NAX_ROWS_MAX);
        const n = groups.len;
        if (n == 0 or n > max_rows) return error.Step5RowsWidth;
        var total_rows: usize = 0;
        var ids_buf: [max_rows]u32 = undefined;
        var pos_buf: [max_rows]c_int = undefined;
        var row_lens: [max_rows]u16 = undefined;
        for (groups, 0..) |g, i| {
            if (g.ids.len == 0 or g.ids.len > @as(usize, @intCast(fwd.verify_rows_max))) return error.Step5RowsWidth;
            if (total_rows + g.ids.len > @as(usize, @intCast(fwd.joinedRowsMax()))) return error.Step5RowsWidth;
            for (groups[0..i]) |other| {
                if (other.request == g.request) return error.Step5RowsSameRequest;
            }
            row_lens[i] = @intCast(g.ids.len);
            for (g.ids, 0..) |id, j| {
                ids_buf[total_rows + j] = id;
                pos_buf[total_rows + j] = @intCast(g.request.pos + j);
            }
            total_rows += g.ids.len;
        }
        errdefer for (groups) |g| g.request.reset();
        for (groups) |g| g.request.version += 1;

        var hs = try self.embedRows(ids_buf[0..total_rows]);
        errdefer api.free(hs);
        defer self.dropLastMoeAcc();

        var state_ptrs: [max_rows]*step5_store.LayerState = undefined;
        for (0..self.config.num_hidden_layers) |l| {
            var lo: Ops = .{ .s = self.s };
            defer lo.deinit();
            for (groups, 0..) |g, i| state_ptrs[i] = &g.request.state[l];
            const layer = &self.layers[l];
            const attn_in = try fwd.preAttn(&lo, &self.config, layer, hs, null);
            const attn_out = try fwd.forwardAttnJoinedGroups(&lo, self.gpa, &self.config, layer, attn_in, state_ptrs[0..n], row_lens[0..n], pos_buf[0..total_rows]);
            const mid = try fwd.postAttn(&lo, &self.config, layer, hs, attn_out, null);
            const ffn_out = try self.runFfn(&lo, l, mid.ffn_in, null);
            const next = try lo.result(try lo.binary(.add, mid.residual_mid, ffn_out));
            api.free(hs);
            hs = next;
        }
        self.dropLastMoeAcc();
        if (self.keep_hidden) {
            const h_dim = ci(self.config.hidden_size);
            var r0: usize = 0;
            for (groups) |g| {
                const w = g.ids.len;
                const span = try api.slice(hs, &.{ ci(r0), 0 }, &.{ ci(r0 + w), h_dim }, &.{ 1, 1 });
                defer api.free(span);
                try self.saveLastHidden(g.request, span);
                try self.saveVerifyHiddens(g.request, span, w);
                if (g.request.verify == null and g.request.mtp_state.committed_pos > 0) g.request.mtp_state.empty();
                r0 += w;
            }
        }
        const logits = try self.readout(hs, .all);
        errdefer api.free(logits);
        api.free(hs);
        hs = none;
        try self.submitGroupStates(groups, logits);
        for (groups) |g| g.request.pos += g.ids.len;
        return logits;
    }

    // ── Wave 1 Oracle-Compatible Entry Points ────────────────────────────────────────────────────

    pub fn forwardLayer(
        self: *const Model,
        o: *Ops,
        req_: *Request,
        layer_idx: usize,
        residual: Arr,
        pos: usize,
        opts: ForwardOpts,
    ) !Arr {
        const at: ?fwd.At = if (opts.tap) |tp| .{ .tap = tp, .layer = layer_idx } else null;
        const dbg: ?*fwd.LayerDebug = if (opts.debug) |ds| (if (layer_idx < ds.len) &ds[layer_idx] else null) else null;
        return fwd.forwardLayer(o, self.gpa, &self.config, &self.layers[layer_idx], residual, &req_.state[layer_idx], pos, at, dbg);
    }

    pub fn forward(self: *const Model, o: *Ops, req_: *Request, ids: []const u32, opts: ForwardOpts) !Arr {
        if (ids.len == 0) return error.Step5EmptyInput;
        const embeds = try self.embedTextRows(o, ids);
        return self.forwardEmbeds(o, req_, embeds, opts);
    }

    pub fn forwardSpliced(
        self: *const Model,
        o: *Ops,
        req_: *Request,
        ids: []const u32,
        image_embeds: Arr,
        opts: ForwardOpts,
    ) !Arr {
        if (ids.len == 0) return error.Step5EmptyInput;
        const img_id = self.config.image_token_id;
        const safe_ids = try self.gpa.alloc(u32, ids.len);
        defer self.gpa.free(safe_ids);
        var img_count: usize = 0;
        for (ids, safe_ids) |id, *dst| {
            if (id == img_id) {
                dst.* = 0;
                img_count += 1;
            } else dst.* = id;
        }
        const img_sh = api.getShape(image_embeds);
        if (img_sh.len != 2 or @as(usize, @intCast(img_sh[0])) != img_count or @as(usize, @intCast(img_sh[1])) != self.config.hidden_size) {
            return error.Step5ImageSpliceMismatch;
        }
        const text_embeds = try self.embedTextRows(o, safe_ids);
        if (img_count == 0) return self.forwardEmbeds(o, req_, text_embeds, opts);

        const img_cast = try o.cast(image_embeds, api.dtype(text_embeds));
        const combined = try o.concat(&.{ text_embeds, img_cast }, 0);
        const gather_idx = try self.gpa.alloc(u32, ids.len);
        defer self.gpa.free(gather_idx);
        var img_cursor: usize = 0;
        for (ids, gather_idx, 0..) |id, *dst, ti| {
            if (id == img_id) {
                dst.* = @intCast(ids.len + img_cursor);
                img_cursor += 1;
            } else dst.* = @intCast(ti);
        }
        const idx_arr = try o.own(try api.newData(gather_idx.ptr, &.{ci(ids.len)}, .uint32));
        const spliced = try o.take(combined, idx_arr, 0);
        return self.forwardEmbeds(o, req_, spliced, opts);
    }

    pub fn forwardEmbeds(self: *const Model, o: *Ops, req_: *Request, embeds: Arr, opts: ForwardOpts) !Arr {
        const sh = api.getShape(embeds);
        if (sh.len != 2 or sh[0] <= 0 or @as(usize, @intCast(sh[1])) != self.config.hidden_size) return error.Step5EmbedShape;
        const t: usize = @intCast(sh[0]);
        const pos = req_.pos;

        var residual = try o.cast(embeds, .float32);
        for (0..self.config.num_hidden_layers) |l| {
            var lo: Ops = .{ .s = o.s };
            defer lo.deinit();
            var local_dbg: fwd.LayerDebug = .{};
            const want_dbg = if (opts.debug) |ds| l < ds.len else false;
            const at: ?fwd.At = if (opts.tap) |tp| .{ .tap = tp, .layer = l } else null;
            const next = try fwd.forwardLayer(
                &lo,
                self.gpa,
                &self.config,
                &self.layers[l],
                residual,
                &req_.state[l],
                pos,
                at,
                if (want_dbg) &local_dbg else null,
            );
            residual = try o.own(try lo.result(next));
            if (want_dbg) {
                const dst = &opts.debug.?[l];
                dst.* = .{
                    .attn_out = if (local_dbg.attn_out) |a| try o.own(try lo.result(a)) else null,
                    .mlp_out = if (local_dbg.mlp_out) |a| try o.own(try lo.result(a)) else null,
                    .layer_out = residual,
                    .router_ids = if (local_dbg.router_ids) |a| try o.own(try lo.result(a)) else null,
                    .router_weights = if (local_dbg.router_weights) |a| try o.own(try lo.result(a)) else null,
                    .summary_fp8 = if (local_dbg.summary_fp8) |a| try o.own(try lo.result(a)) else null,
                    .topk_regions = if (local_dbg.topk_regions) |a| try o.own(try lo.result(a)) else null,
                };
            }
        }
        req_.pos = pos + t;

        const head_at: ?fwd.At = if (opts.tap) |tp| .{ .tap = tp, .layer = self.config.num_hidden_layers } else null;
        return fwd.forwardHead(o, &self.config, residual, self.final_norm, self.lm_head, opts.all_logits, head_at);
    }

    pub fn encodeImages(self: *const Model, o: *Ops, pixel_values: Arr, stages: ?*step5_vision.Stages) !Arr {
        const tower = &(self.vision orelse return error.Step5NoVisionTower);
        return tower.encodeImages(o, pixel_values, stages);
    }

    pub fn getMultimodalEmbeddings(
        self: *const Model,
        o: *Ops,
        overview_pixels: Arr,
        crop_pixels: ?Arr,
        num_patches: ?[]const u32,
    ) !Arr {
        const tower = &(self.vision orelse return error.Step5NoVisionTower);
        return tower.getMultimodalEmbeddings(o, overview_pixels, crop_pixels, num_patches);
    }

    // ── D97 State Reservation, Dry State, Live Points, Prefix Capture & Restore ────────────────────

    pub fn reserveFor(self: *Model, reach: usize) !void {
        const req_ = self.req();
        if (reach < req_.pos) return error.Step5ReachBelowState;
        if (req_.kv.isQuant() and self.config.head_dim % 64 != 0) return error.Step5KvWidthUnsupported;
        req_.reach = reach;
        const owned = api.engine.widePhase();
        defer owned.end();
        for (req_.state[0..self.config.num_hidden_layers]) |*st| try st.reserveFor(reach, self.s);
        for (&req_.point_fixed) |*slot| try self.smallBlocks(slot);
        if (self.keep_hidden or self.mtp_layers > 0) {
            try self.smallBlocks(&req_.mark_fixed);
            try self.makeHiddenBlocks(req_);
            if (self.mtp_layers > 0) _ = try self.ensureMtpState(req_, self.mtp_layers);
        }
        if (self.bound != null and !self.isParkedSeat(req_) and (self.plans != null or self.logits_fixed[0] != null)) {
            try self.makeRequestLogits(req_);
        }
    }

    pub fn dryState(self: *Model, n: usize, reach: usize) !void {
        if (!api.engine.dryOn()) return error.Step5DryStateNotDry;
        self.reset();
        errdefer self.reset();
        try self.reserveFor(@max(n, reach));
        const req_ = self.req();
        const rsize: usize = if (self.config.sparse_config.enabled) self.config.sparse_config.region_block_size else 8;
        for (req_.state[0..self.config.num_hidden_layers]) |*st| {
            switch (st.*) {
                .sliding => |*sl| sl.pos = n,
                .dsa => |*d| {
                    d.pos = n;
                    if (d.kv_bf16) |*kv| kv.used = n;
                    if (d.k_qstore) |*kv| kv.used = n;
                    if (d.v_qstore) |*kv| kv.used = n;
                    if (d.proxy_dim > 0 and rsize > 0) {
                        d.summary.used = n / rsize;
                        d.pending_len = n % rsize;
                    }
                },
            }
        }
        req_.pos = n;
    }

    pub fn dryHandover(self: *Model) !void {
        if (!api.engine.dryOn()) return error.Step5DryStateNotDry;
        const r = self.req();
        try self.makeHiddenBlocks(r);
        fixed_ring.freeOne(&r.last_hidden);
        r.last_hidden = try api.retain(r.hidden_fixed.?);
    }

    pub fn storesExceed(self: *const Model, reach: usize) bool {
        const req_ = self.reqConst();
        for (req_.state[0..self.config.num_hidden_layers]) |*st| {
            if (st.storesExceed(reach, self.s)) return true;
        }
        return false;
    }

    fn smallBlocks(self: *Model, blocks: *[max_layers][point_arrays]?Arr) !void {
        const req_ = self.req();
        for (req_.state[0..self.config.num_hidden_layers], blocks[0..self.config.num_hidden_layers]) |*st, *slots| {
            switch (st.*) {
                .sliding => |*sl| {
                    const srcs = slidingBlocks(sl);
                    for (0..6) |i| if (srcs[i]) |b| if (slots[i] == null) {
                        slots[i] = (try mlx_pages.ringBuffer(api.getShape(b), api.dtype(b), self.s)).array;
                    };
                },
                .dsa => |*d| {
                    if (d.pending_k_buf) |b| if (slots[7] == null) {
                        slots[7] = (try mlx_pages.ringBuffer(api.getShape(b), api.dtype(b), self.s)).array;
                    };
                    if (d.pending_z_buf) |b| if (slots[8] == null) {
                        slots[8] = (try mlx_pages.ringBuffer(api.getShape(b), api.dtype(b), self.s)).array;
                    };
                },
            }
        }
    }

    pub fn keepLivePoint(self: *Model) !void {
        const req_ = try self.liveReq();
        if (req_.live_points.items.len == live_point_cap) {
            const old = req_.live_points.orderedRemove(0);
            req_.releasePoint(&old);
        }
        try req_.live_points.ensureUnusedCapacity(req_.gpa orelse self.gpa, 1);
        req_.live_points.appendAssumeCapacity(try self.point());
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

    pub fn freeArrays(arrays: [][point_arrays]?Arr) void {
        for (arrays) |*row| for (row) |*a| if (a.*) |x| {
            api.free(x);
            a.* = null;
        };
    }

    pub fn point(self: *Model) !Point {
        const req_ = try self.liveReq();
        const slot = try self.freeSlot();
        req_.point_takes +%= 1;
        if (req_.point_takes == 0) req_.point_takes = 1;
        var p: Point = .{ .pos = req_.pos, .slot = slot, .take = req_.point_takes };
        try self.copySmall(&req_.point_fixed[slot], &p.held, &p.pending);
        req_.point_take[slot] = p.take;
        return p;
    }

    fn freeSlot(self: *const Model) !u8 {
        const req_ = self.reqConst();
        next: for (req_.point_take, 0..) |take, i| {
            if (take != 0) continue;
            for (req_.point_fixed[i][0..self.config.num_hidden_layers]) |blocks| for (blocks) |b| if (b) |x| if (!try api.engine.sole(x)) continue :next;
            return @intCast(i);
        }
        return error.Step5PointsFull;
    }

    fn copySmall(self: *Model, blocks: *[max_layers][point_arrays]?Arr, held: *[max_layers]u16, pending: *[max_layers]u8) !void {
        const req_ = self.req();
        const n = self.config.num_hidden_layers;
        for (req_.state[0..n], blocks[0..n], 0..) |*st, *slots, l| {
            held[l] = 0;
            pending[l] = 0;
            switch (st.*) {
                .sliding => |*sl| {
                    const srcs = slidingBlocks(sl);
                    for (0..6) |i| if (srcs[i]) |b| {
                        try writeFixed(&slots[i], b, api.getShape(b), self.s);
                        held[l] |= @as(u16, 1) << @intCast(i);
                    };
                },
                .dsa => |*d| {
                    if (d.pending_len > 0) {
                        if (d.pending_k_buf) |bk| {
                            try writeFixed(&slots[7], bk, api.getShape(bk), self.s);
                            held[l] |= 1 << 7;
                        }
                        if (d.pending_z_buf) |bz| {
                            try writeFixed(&slots[8], bz, api.getShape(bz), self.s);
                            held[l] |= 1 << 8;
                        }
                        pending[l] = @intCast(d.pending_len);
                    }
                },
            }
        }
    }

    fn heldBlocks(self: *const Model, blocks: *const [max_layers][point_arrays]?Arr, held: *const [max_layers]u16) [max_layers][point_arrays]?Arr {
        var out: [max_layers][point_arrays]?Arr = @splat(@splat(null));
        for (out[0..self.config.num_hidden_layers], blocks[0..self.config.num_hidden_layers], held[0..self.config.num_hidden_layers]) |*row, slots, h| {
            for (row, slots, 0..) |*a, s, i| a.* = if (h & (@as(u16, 1) << @intCast(i)) != 0) s else null;
        }
        return out;
    }

    pub fn pointArrays(self: *const Model, p: *const Point, out: [][point_arrays]?Arr) !void {
        const req_ = try self.liveReqConst();
        const n = self.config.num_hidden_layers;
        if (out.len != n or !req_.holdsPoint(p)) return error.Step5PointMismatch;
        for (out) |*row| row.* = @splat(null);
        errdefer freeArrays(out);
        const blocks = self.heldBlocks(&req_.point_fixed[p.slot], &p.held);
        for (out, blocks[0..n], p.pending[0..n]) |*row, src, pend| {
            for (0..6) |i| try shareInto(&row[i], src[i]);
            if (pend > 0) {
                if (src[7]) |bk| row[7] = try step5_store.headRows(bk, pend, self.s);
                if (src[8]) |bz| row[8] = try step5_store.headRows(bz, pend, self.s);
            }
        }
    }

    pub fn rollbackPoint(self: *Model, p: *const Point, for_rows: usize) !void {
        const req_ = try self.liveReq();
        if (!req_.holdsPoint(p)) return error.Step5PointMismatch;
        const n = self.config.num_hidden_layers;
        const arrays = self.heldBlocks(&req_.point_fixed[p.slot], &p.held);
        try self.rollbackFrom(p.pos, arrays[0..n], p.pending[0..n], for_rows);
        self.dropHidden();
        req_.mtp_state.empty();
    }

    fn rollbackFrom(self: *Model, pos: usize, arrays: []const [point_arrays]?Arr, pending_rows: []const u8, for_rows: usize) !void {
        const req_ = self.req();
        const n = self.config.num_hidden_layers;
        if (arrays.len != n or pos > req_.pos or for_rows < pos) return error.Step5PointMismatch;
        for (req_.state[0..n], arrays, pending_rows) |*st, row, pend| switch (st.*) {
            .sliding => {},
            .dsa => |*d| {
                if (pos > 0 and d.pos < pos) return error.Step5PointMismatch;
                if (d.proxy_dim > 0 and d.region_size > 0) {
                    const want_pend = pos % d.region_size;
                    if (pend != want_pend) return error.Step5PointMismatch;
                    if (want_pend > 0 and (row[7] == null or row[8] == null)) return error.Step5PointMismatch;
                }
            },
        };
        errdefer self.reset();
        req_.version += 1;
        for (req_.state[0..n], arrays, pending_rows) |*st, row, pend| {
            switch (st.*) {
                .sliding => |*sl| {
                    const dsts = slidingBlockPtrs(sl);
                    for (0..6) |i| if (row[i]) |src| try writeFixed(dsts[i], src, api.getShape(src), self.s);
                    sl.pos = pos;
                },
                .dsa => |*d| {
                    try d.truncateForRollback(pos);
                    try d.setPendingFromBlock(row[7], row[8], pend, self.s);
                },
            }
        }
        req_.pos = pos;
        var i: usize = 0;
        while (i < req_.live_points.items.len) {
            if (req_.live_points.items[i].pos > pos) {
                const q = req_.live_points.orderedRemove(i);
                req_.releasePoint(&q);
            } else i += 1;
        }
        const keep = @max(for_rows, req_.reach);
        var need_trim = false;
        for (req_.state[0..n]) |*st| if (st.storesExceed(keep, self.s)) {
            need_trim = true;
            break;
        };
        if (need_trim) {
            const owned = api.engine.widePhase();
            defer owned.end();
            const cap = api.engine.uncapped();
            defer api.engine.capped(cap);
            for (req_.state[0..n]) |*st| try st.trimTo(keep, self.s);
        }
    }

    pub fn capturePoint(self: *const Model, out: [][point_arrays]?Arr) !void {
        const req_ = try self.liveReqConst();
        try self.captureFixed(out);
        errdefer freeArrays(out);
        try self.captureRows(out, req_.pos);
    }

    pub fn captureFixed(self: *const Model, out: [][point_arrays]?Arr) !void {
        const req_ = try self.liveReqConst();
        const n = self.config.num_hidden_layers;
        if (out.len != n) return error.Step5PointMismatch;
        for (out) |*row| row.* = @splat(null);
        errdefer freeArrays(out);
        for (req_.state[0..n], out) |*st, *row| {
            switch (st.*) {
                .sliding => |*sl| {
                    const srcs = slidingBlocks(sl);
                    for (0..6) |i| row[i] = try copyOf(srcs[i], self.s);
                },
                .dsa => |*d| {
                    if (d.pending_len > 0) {
                        if (d.pending_k_buf) |pkb| {
                            const v = try step5_store.headRows(pkb, d.pending_len, self.s);
                            defer api.free(v);
                            row[7] = try copyOf(v, self.s);
                        }
                        if (d.pending_z_buf) |pzb| {
                            const v = try step5_store.headRows(pzb, d.pending_len, self.s);
                            defer api.free(v);
                            row[8] = try copyOf(v, self.s);
                        }
                    }
                },
            }
        }
    }

    pub fn captureRows(self: *const Model, out: [][point_arrays]?Arr, pos: usize) !void {
        const req_ = try self.liveReqConst();
        const n = self.config.num_hidden_layers;
        for (req_.state[0..n], out) |*st, *row| {
            switch (st.*) {
                .sliding => {},
                .dsa => |*d| {
                    if (pos > 0) {
                        if (d.pos < pos) return error.Step5PointMismatch;
                        if (d.kv_bf16) |kv| {
                            row[0] = try step5_store.headRows(kv.buf(0), pos, self.s);
                            row[1] = try step5_store.headRows(kv.buf(1), pos, self.s);
                        } else if (d.k_qstore != null and d.v_qstore != null) {
                            const ks = d.k_qstore.?;
                            const vs = d.v_qstore.?;
                            row[0] = try step5_store.headRows(ks.buf(0), pos, self.s);
                            row[1] = try step5_store.headRows(vs.buf(0), pos, self.s);
                            row[2] = try step5_store.headRows(ks.buf(1), pos, self.s);
                            row[3] = try step5_store.headRows(ks.buf(2), pos, self.s);
                            row[4] = try step5_store.headRows(vs.buf(1), pos, self.s);
                            row[5] = try step5_store.headRows(vs.buf(2), pos, self.s);
                        }
                    }
                    if (d.proxy_dim > 0 and d.region_size > 0) {
                        const n_reg = pos / d.region_size;
                        if (d.summary.used < n_reg) return error.Step5PointMismatch;
                        if (n_reg > 0) row[6] = try step5_store.headRows(d.summary.buf(0), n_reg, self.s);
                    }
                },
            }
        }
    }

    pub fn restorePoint(self: *Model, from: []const [point_arrays]?Arr, pos: usize, ids: []const u32) !void {
        if (ids.len < pos) return error.Step5PointMismatch;
        const req_ = try self.liveReq();
        const n = self.config.num_hidden_layers;
        if (from.len != n) return error.Step5PointMismatch;
        const kv = inferPointKv(&self.config, from);
        const reach = req_.reach;
        if (std.meta.eql(kv, req_.kv)) {
            self.empty();
        } else {
            self.reset();
            req_.kv = kv;
            req_.initStates();
        }
        errdefer self.reset();
        try self.reserveFor(@max(pos, reach));
        for (req_.state[0..n], from) |*st, row| {
            switch (st.*) {
                .sliding => |*sl| {
                    const dsts = slidingBlockPtrs(sl);
                    for (0..6) |i| if (row[i]) |src| try writeFixed(dsts[i], src, api.getShape(src), self.s);
                    sl.pos = pos;
                },
                .dsa => |*d| {
                    if (pos > 0) {
                        if (d.kv_bf16) |*kvb| {
                            if (row[0] == null or row[1] == null) return error.Step5PointMismatch;
                            const s0 = api.getShape(row[0].?);
                            const s1 = api.getShape(row[1].?);
                            if (s0.len != 2 or s1.len != 2 or s0[0] != ci(pos) or s1[0] != ci(pos)) return error.Step5PointMismatch;
                            try kvb.append(&.{ row[0].?, row[1].? }, self.s);
                        } else {
                            if (row[0] == null or row[1] == null or row[2] == null or row[3] == null or row[4] == null or row[5] == null) return error.Step5PointMismatch;
                            for (0..6) |fi| {
                                const sh = api.getShape(row[fi].?);
                                if (sh.len != 2 or sh[0] != ci(pos)) return error.Step5PointMismatch;
                            }
                            try d.k_qstore.?.append(&.{ row[0].?, row[2].?, row[3].? }, self.s);
                            try d.v_qstore.?.append(&.{ row[1].?, row[4].?, row[5].? }, self.s);
                        }
                    }
                    if (d.proxy_dim > 0 and d.region_size > 0) {
                        const want_reg = pos / d.region_size;
                        const want_pend = pos % d.region_size;
                        if (want_reg > 0) {
                            const sum_arr = row[6] orelse return error.Step5PointMismatch;
                            const ssh = api.getShape(sum_arr);
                            if (ssh.len != 2 or ssh[0] != ci(want_reg) or ssh[1] != ci(d.proxy_dim) or api.dtype(sum_arr) != .uint8)
                                return error.Step5PointMismatch;
                            try d.summary.append(&.{sum_arr}, self.s);
                        } else if (row[6] != null) {
                            return error.Step5PointMismatch;
                        }
                        if (want_pend > 0) {
                            const pk = row[7] orelse return error.Step5PointMismatch;
                            const pz = row[8] orelse return error.Step5PointMismatch;
                            const ksh = api.getShape(pk);
                            const zsh = api.getShape(pz);
                            if (ksh.len != 2 or zsh.len != 2 or ksh[0] != ci(want_pend) or zsh[0] != ci(want_pend) or
                                ksh[1] != ci(d.proxy_dim) or zsh[1] != ci(d.proxy_dim))
                                return error.Step5PointMismatch;
                            try d.setPendingFromBlock(pk, pz, want_pend, self.s);
                        } else {
                            if (row[7] != null or row[8] != null) return error.Step5PointMismatch;
                            try d.setPendingFromBlock(null, null, 0, self.s);
                        }
                    } else {
                        if (row[6] != null or row[7] != null or row[8] != null) return error.Step5PointMismatch;
                    }
                    d.pos = pos;
                },
            }
        }
        req_.pos = pos;
    }

    pub fn restoreBegin(self: *Model, kv: kv_quant.KVQuantConfig, pos: usize) !void {
        const req_ = try self.liveReq();
        if (!api.isStream(self.s)) return error.Step5RestoreOffEngine;
        const reach = req_.reach;
        if (std.meta.eql(kv, req_.kv)) self.empty() else {
            self.reset();
            req_.kv = kv;
            req_.initStates();
        }
        errdefer self.reset();
        self.restored_offload_slot = null;
        if (@import("step5_offload.zig").runtimeForModel(self)) |rt| {
            const slot = req_.seat orelse 0;
            if (slot >= rt.max_slots) return error.InvalidSlot;
            if (rt.slot_active[slot]) _ = try rt.endRequest(slot, null);
            try @import("arch.zig").attachRequestOffload(req_, rt, slot);
        }
        for (req_.state[0..self.config.num_hidden_layers]) |*st| try st.dropNonSole();
        try self.reserveFor(@max(pos, reach));
    }

    pub fn restoreDest(self: *Model, l: usize, field: usize, row: usize, dtype: api.Dtype, shape: []const c_int) ![]u8 {
        const req_ = try self.liveReq();
        if (l >= self.config.num_hidden_layers or shape.len != 2) return error.Step5PointMismatch;
        const st = &req_.state[l];
        const block: ?Arr = switch (st.*) {
            .sliding => |*sl| if (field < 6) slidingBlocks(sl)[field] else null,
            .dsa => |*d| switch (field) {
                0 => if (d.kv_bf16) |kv| kv.buf(0) else if (d.k_qstore) |ks| ks.buf(0) else null,
                1 => if (d.kv_bf16) |kv| kv.buf(1) else if (d.v_qstore) |vs| vs.buf(0) else null,
                2 => if (d.k_qstore) |ks| ks.buf(1) else null,
                3 => if (d.k_qstore) |ks| ks.buf(2) else null,
                4 => if (d.v_qstore) |vs| vs.buf(1) else null,
                5 => if (d.v_qstore) |vs| vs.buf(2) else null,
                6 => if (d.summary.cap > 0) d.summary.buf(0) else null,
                7 => d.pending_k_buf,
                8 => d.pending_z_buf,
                else => null,
            },
        };
        const b = block orelse return error.Step5PointMismatch;
        const bs = api.getShape(b);
        if (shape[0] < 0 or bs.len != 2 or bs[0] <= 0 or bs[1] != shape[1] or api.dtype(b) != dtype) return error.Step5PointMismatch;
        const n: usize = @intCast(shape[0]);
        const cap: usize = @intCast(bs[0]);
        const is_sliding = st.* == .sliding;
        const whole = is_sliding or field == 7 or field == 8;
        const end = std.math.add(usize, row, n) catch return error.Step5PointMismatch;
        if ((whole and row != 0) or (is_sliding and n != cap) or end > cap) return error.Step5PointMismatch;
        const bytes = try api.engine.hostWritable(b);
        const row_bytes = bytes.len / cap;
        return bytes[row * row_bytes ..][0 .. n * row_bytes];
    }

    pub fn restoreEnd(self: *Model, pos: usize, ids: []const u32, rows: []const [point_arrays]usize) !void {
        const req_ = try self.liveReq();
        errdefer self.reset();
        const n = self.config.num_hidden_layers;
        if (ids.len < pos or rows.len != n) return error.Step5PointMismatch;
        const scaled = req_.kv.isQuant();
        for (req_.state[0..n], rows) |*st, got| {
            switch (st.*) {
                .sliding => |*sl| {
                    const w = sl.window;
                    const want = [point_arrays]usize{ w, w, if (scaled) w else 0, if (scaled) w else 0, if (scaled) w else 0, if (scaled) w else 0, 0, 0, 0 };
                    if (!std.mem.eql(usize, &want, &got)) return error.Step5PointMismatch;
                    sl.pos = pos;
                },
                .dsa => |*d| {
                    const has_sparse = d.proxy_dim > 0 and d.region_size > 0;
                    const n_reg = if (has_sparse) pos / d.region_size else 0;
                    const pend = if (has_sparse and d.region_size > 1) pos % d.region_size else 0;
                    const resident = if (d.offload == null) pos else 0;
                    const aux = if (scaled) resident else 0;
                    const want = [point_arrays]usize{
                        resident, resident, aux,  aux, aux, aux,
                        n_reg,    pend,     pend,
                    };
                    if (!std.mem.eql(usize, &want, &got)) return error.Step5PointMismatch;
                    if (d.kv_bf16) |*kv| {
                        if (pos > kv.cap) return error.Step5PointMismatch;
                        kv.used = pos;
                    }
                    if (d.k_qstore) |*ks| {
                        if (pos > ks.cap) return error.Step5PointMismatch;
                        ks.used = pos;
                    }
                    if (d.v_qstore) |*vs| {
                        if (pos > vs.cap) return error.Step5PointMismatch;
                        vs.used = pos;
                    }
                    if (n_reg > 0) {
                        if (n_reg > d.summary.cap) return error.Step5PointMismatch;
                        d.summary.used = n_reg;
                    } else d.summary.used = 0;
                    d.pending_len = pend;
                    if (pend > 0 and (d.pending_k_buf == null or d.pending_z_buf == null)) return error.Step5PointMismatch;
                    d.pos = pos;
                },
            }
        }
        if (@import("step5_offload.zig").runtimeForModel(self) != null) self.restored_offload_slot = req_.seat orelse 0;
        req_.pos = pos;
    }

    // ── Mark / Rollback (ubenchMark & speculative verify) ────────────────────────────────────────

    pub fn mark(self: *Model) !Mark {
        const req_ = self.req();
        if (req_.marked) return error.Step5MarkHeld;
        var mk: Mark = .{ .pos = req_.pos, .epoch = req_.epoch };
        try self.copySmall(&req_.mark_fixed, &mk.held, &mk.pending);
        req_.marked = true;
        return mk;
    }

    pub fn markSpan(self: *Model, span: usize) !Mark {
        _ = span;
        return self.mark();
    }

    pub fn dropMark(self: *Model, mk: *Mark) void {
        const req_ = self.req();
        if (mk.epoch == req_.epoch) req_.marked = false;
    }

    /// Step-5 sliding rings and 8-token DSA regions roll back bit-for-bit via `rollbackTo` replay.
    pub fn keepRowsApplies(_: *const Model, _: *const Mark, _: usize) bool {
        return false;
    }

    pub fn keepRows(_: *Model, _: *const Mark, _: usize) !void {
        return error.SpecDecodeUnsupported;
    }

    pub fn rollbackTo(self: *Model, mk: *const Mark, replay: []const u32) !void {
        const req_ = self.req();
        if (!req_.marked or mk.epoch != req_.epoch) return error.Step5PointMismatch;
        const n = self.config.num_hidden_layers;
        const arrays = self.heldBlocks(&req_.mark_fixed, &mk.held);
        try self.rollbackFrom(mk.pos, arrays[0..n], mk.pending[0..n], req_.pos);
        if (replay.len > 0) {
            api.free(try @import("step5_plan.zig").run(self, replay, null, .none));
        } else {
            self.dropHidden();
            req_.mtp_state.empty();
        }
    }

    /// True when a Cooler D97 planned load (`plans != null or recorded != null`) can dry-discover Metal PSOs
    /// under `core.dry_makes = true` instead of executing real GPU forwards.
    pub fn canDryWarm(self: *const Model) bool {
        return plan_api.dryWarmEligibleNow(api.isStream(self.s), self.plans != null or self.recorded != null, tp_mod.on());
    }

    fn runDryStage(self: *Model, stage: *plan_api.DryStage, ctx: anytype, comptime body: anytype) !void {
        const Wrap = struct { m: *Model, inner: @TypeOf(ctx) };
        _ = try stage.run(Wrap{ .m = self, .inner = ctx }, struct {
            fn run(w: Wrap) !void {
                defer w.m.dropLastMoeAcc();
                try body(w.inner);
            }
        }.run);
    }

    const WarmJoinedCtx = struct { m: *Model, rows: usize, kv: kv_quant.KVQuantConfig };
    const WarmMtpCtx = struct { m: *Model, d: *const @import("step5_mtp.zig").Drafter, kv: kv_quant.KVQuantConfig };
    const WarmGroupsDraftCtx = struct { m: *Model, d: *const @import("step5_mtp.zig").Drafter, rows: usize, kv: kv_quant.KVQuantConfig };

    /// Runs all Step-5 arch warmup stages (`warmKernels`, `warmJoined`, and when present MTP `warmKernels` +
    /// `warmJoinedGroups`): dry under `core.dry_makes = true` with per-stage `plan.DryStage` branch exploration on
    /// unsealed D97 Cooler loads, and on the real GPU otherwise.
    pub fn warmAll(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig, drafter: ?*const @import("step5_mtp.zig").Drafter) !void {
        if (self.canDryWarm()) {
            if (self.plans) |p| try p.host.releaseAliasLease();
            const dry_guard = plan_api.DryMakesGuard.begin();
            defer dry_guard.end();
            var stage = plan_api.DryStage.init(self.gpa);
            defer stage.deinit();
            const made0 = core.pipelineCount();
            const t0 = @import("../load_clock.zig").now();
            try self.runDryStage(&stage, self, struct {
                fn run(m: *Model) !void {
                    try m.warmKernelsBody();
                }
            }.run);
            try self.runDryStage(&stage, WarmJoinedCtx{ .m = self, .rows = rows, .kv = kv }, struct {
                fn run(c: WarmJoinedCtx) !void {
                    try c.m.warmJoinedBody(c.rows, c.kv);
                }
            }.run);
            if (drafter) |d| {
                try self.runDryStage(&stage, WarmMtpCtx{ .m = self, .d = d, .kv = kv }, struct {
                    fn run(c: WarmMtpCtx) !void {
                        try c.d.warmKernelsBody(c.m, c.kv);
                    }
                }.run);
                try self.runDryStage(&stage, WarmJoinedCtx{ .m = self, .rows = rows, .kv = kv }, struct {
                    fn run(c: WarmJoinedCtx) !void {
                        try c.m.warmJoinedGroupsExtendBody(c.rows, c.kv);
                    }
                }.run);
                try self.runDryStage(&stage, WarmGroupsDraftCtx{ .m = self, .d = d, .rows = rows, .kv = kv }, struct {
                    fn run(c: WarmGroupsDraftCtx) !void {
                        try c.m.warmJoinedGroupsDraftBody(c.rows, c.kv, c.d);
                    }
                }.run);
            }
            const ms = (@import("../load_clock.zig").now() - t0) / std.time.ns_per_ms;
            log.info("[step5-warm] dry arch warm: {d} pipelines in {d} ms\n", .{ core.pipelineCount() - made0, ms });
            return;
        }
        try self.warmKernelsBody();
        try self.warmJoinedBody(rows, kv);
        if (drafter) |d| {
            try d.warmKernelsBody(self, kv);
            try self.warmJoinedGroupsExtendBody(rows, kv);
            try self.warmJoinedGroupsDraftBody(rows, kv, d);
        }
    }

    /// Standalone dry PSO discovery wrapper for `Drafter.warmKernels` when invoked directly on an unsealed D97 load.
    pub fn warmMtpDry(self: *Model, d: *const @import("step5_mtp.zig").Drafter, kv: kv_quant.KVQuantConfig) !void {
        if (self.plans) |p| try p.host.releaseAliasLease();
        _ = try plan_api.runDryPasses(self.gpa, WarmMtpCtx{ .m = self, .d = d, .kv = kv }, struct {
            fn run(c: WarmMtpCtx) !void {
                defer c.m.dropLastMoeAcc();
                try c.d.warmKernelsBody(c.m, c.kv);
            }
        }.run);
    }

    fn seedWarmReq(self: *Model, req_: *Request) !void {
        const lent = self.lend(req_);
        defer lent.end();
        if (core.dryOn()) {
            const min_reach: usize = @max(self.config.sliding_window + 1, 512);
            const reach: usize = if (self.config.max_position_embeddings > 0)
                @min(self.config.max_position_embeddings, min_reach)
            else
                min_reach;
            try self.dryState(1, reach);
            if (self.keep_hidden) try self.dryHandover();
            return;
        }
        if (self.experts) |e| e.beginForward();
        defer if (self.experts) |e| e.finishForward(1);
        const logits = try self.forwardReadout(&.{0}, .last);
        api.free(logits);
    }

    fn warmGroupRun(self: *Model, groups: []const Group, total_w: usize) !void {
        const dry = core.dryOn();
        for ([_]bool{ false, true }) |nax| {
            if (nax and (total_w <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) or !exl3.kernels.gemmNaxOn())) continue;
            const push = self.pushRowsLmHeadNax(if (nax) true else null);
            defer push.end();
            const scope = try exl3.linear.GemmScope.begin();
            defer scope.end();
            if (!dry) if (self.experts) |e| e.beginForward();
            defer if (!dry) if (self.experts) |e| e.finishForward(total_w);
            const out = try self.extendGroups(groups);
            defer api.free(out);
            try api.eval(out);
        }
    }

    pub fn warmJoinedGroups(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig, drafter: ?*const @import("step5_mtp.zig").Drafter) !void {
        if (self.canDryWarm()) {
            if (self.plans) |p| try p.host.releaseAliasLease();
            const dry_guard = plan_api.DryMakesGuard.begin();
            defer dry_guard.end();
            var stage = plan_api.DryStage.init(self.gpa);
            defer stage.deinit();
            try self.runDryStage(&stage, WarmJoinedCtx{ .m = self, .rows = rows, .kv = kv }, struct {
                fn run(c: WarmJoinedCtx) !void {
                    try c.m.warmJoinedGroupsExtendBody(c.rows, c.kv);
                }
            }.run);
            if (drafter) |d| {
                try self.runDryStage(&stage, WarmGroupsDraftCtx{ .m = self, .d = d, .rows = rows, .kv = kv }, struct {
                    fn run(c: WarmGroupsDraftCtx) !void {
                        try c.m.warmJoinedGroupsDraftBody(c.rows, c.kv, c.d);
                    }
                }.run);
            }
            return;
        }
        try self.warmJoinedGroupsExtendBody(rows, kv);
        if (drafter) |d| try self.warmJoinedGroupsDraftBody(rows, kv, d);
    }

    fn warmJoinedGroupsExtendBody(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
        const mtp = @import("step5_mtp.zig");
        const cap = @min(rows, @as(usize, @intCast(fwd.joinedRowsMax())));
        if (cap < 4) return;
        const n_slots: usize = @min(cap / 2, mtp.max_batch_slots);
        const reqs = try self.gpa.alloc(Request, n_slots);
        defer self.gpa.free(reqs);
        var made: usize = 0;
        defer for (reqs[0..made]) |*r| r.deinit();
        for (0..n_slots) |i| {
            reqs[i].initServedInPlace(self.gpa, self.config, kv);
            made = i + 1;
            try self.seedWarmReq(&reqs[i]);
        }
        const ids_pool = [_]u32{ 0, 0, 0, 0 };
        var groups: [fwd.max_joined_slots]Group = undefined;
        // 1. Uniform 2/3/4-row groups at max slots (`16x2=32`, `10x3=30`, `8x4=32` on NAX) + exact-NAX `4x4=16` boundary.
        for ([_]usize{ 2, 3, 4 }) |w| {
            const ns = @min(n_slots, cap / w);
            if (ns < 2) continue;
            for (0..ns) |i| groups[i] = .{ .request = &reqs[i], .ids = ids_pool[0..w] };
            try self.warmGroupRun(groups[0..ns], ns * w);
            if (w == 4 and cap > fwd.max_joined_slots) {
                const ns16 = @min(n_slots, fwd.max_joined_slots / w);
                if (ns16 >= 2 and ns16 != ns) {
                    for (0..ns16) |i| groups[i] = .{ .request = &reqs[i], .ids = ids_pool[0..w] };
                    try self.warmGroupRun(groups[0..ns16], ns16 * w);
                }
            }
        }
        // 2. Every total width `17..=cap` so `projectRowsI8`'s `ROWS` function constant compiles zero late PSOs.
        if (cap > fwd.max_joined_slots) {
            const v_max: usize = @intCast(fwd.verify_rows_max);
            for (fwd.max_joined_slots + 1..cap + 1) |total_rows| {
                const k: usize = @max(2, (total_rows + v_max - 1) / v_max);
                if (k > n_slots) continue;
                var rem = total_rows;
                for (0..k) |i| {
                    if (reqs[i].pos + v_max > self.config.max_position_embeddings) {
                        reqs[i].empty();
                        try self.seedWarmReq(&reqs[i]);
                    }
                    const slots_left = k - i;
                    const w = @min(v_max, (rem + slots_left - 1) / slots_left);
                    groups[i] = .{ .request = &reqs[i], .ids = ids_pool[0..w] };
                    rem -= w;
                }
                try self.warmGroupRun(groups[0..k], total_rows);
            }
        }
    }

    fn warmJoinedGroupsDraftBody(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig, d: *const @import("step5_mtp.zig").Drafter) !void {
        const mtp = @import("step5_mtp.zig");
        const cap = @min(rows, @as(usize, @intCast(fwd.joinedRowsMax())));
        if (cap < 4) return;
        const n_slots: usize = @min(cap / 2, mtp.max_batch_slots);
        if (n_slots < 2) return;
        // Warm batched MTP drafting (`draftBatch`) across every valid slot count (2..=n_slots) in uniform warm,
        // mixed (`has_tail` false + true), and uniform cold states, plus exact `17..=24` mixed `(cold, half)`
        // totals so `eh_proj` / `shared_head` row-32 INT8 PSOs compile before seal.
        var o: Ops = .{ .s = self.s };
        defer o.deinit();
        const hist_len: usize = 4;
        var hist_ids: [hist_len]u32 = undefined;
        for (&hist_ids, 0..) |*id, i| id.* = @intCast(i % self.config.vocab_size);
        const h_hist = try o.zeros(&.{ ci(hist_len), ci(self.config.hidden_size) }, .float32);
        const h_hist_half = try o.zeros(&.{ 2, ci(self.config.hidden_size) }, .float32);
        const h_last = try o.zeros(&.{ 1, ci(self.config.hidden_size) }, .float32);

        var mtp_states: [mtp.max_batch_slots]mtp.MtpRequestState = undefined;
        var mtp_made: usize = 0;
        defer for (mtp_states[0..mtp_made]) |*ms| ms.deinit();
        for (0..n_slots) |i| {
            mtp_states[i] = d.newState(self.config, kv);
            mtp_made = i + 1;
            try mtp_states[i].reserve(self.s);
            try mtp_states[i].syncCommitted(d, self, &hist_ids, h_hist);
        }

        var ptrs: [mtp.max_batch_slots]*mtp.MtpRequestState = undefined;
        var t1s: [mtp.max_batch_slots]u32 = undefined;
        var h_targets: [mtp.max_batch_slots]Arr = undefined;
        for (0..n_slots) |i| {
            ptrs[i] = &mtp_states[i];
            t1s[i] = @intCast(i % self.config.vocab_size);
            h_targets[i] = h_last;
        }
        var batch_out: [mtp.max_batch_slots]mtp.Draft = undefined;

        for (0..3) |mode| {
            if (mode == 1) {
                mtp_states[0].empty();
            } else if (mode == 2) {
                for (1..n_slots) |i| mtp_states[i].empty();
            }
            for (2..n_slots + 1) |ns| {
                const n_use = plan.groupDraftWidth(d.num_layers, cap, ns);
                if (n_use == 0 or ns * (n_use + 1) > 64) continue;
                const scope = try exl3.linear.GemmScope.begin();
                defer scope.end();
                try d.draftBatch(self, ptrs[0..ns], t1s[0..ns], h_targets[0..ns], n_use, batch_out[0..ns]);
                for (batch_out[0..ns]) |*b| b.deinit();
            }
        }

        // Cover every `17..=24` (`k=2`, `ns=8`) and `17..=20` (`k=1`, `ns=10`) row total in `draftBatch`.
        if (cap > fwd.max_joined_slots and d.num_layers >= 2) {
            const ns3 = @min(n_slots, cap / @as(usize, @intCast(fwd.verify_rows_max)));
            const n_use3 = if (ns3 >= 2) plan.groupDraftWidth(d.num_layers, cap, ns3) else 0;
            if (n_use3 >= 3 and ns3 * 3 > fwd.max_joined_slots) {
                for (fwd.max_joined_slots + 1..ns3 * 3 + 1) |total_rows| {
                    const deficit = ns3 * 3 - total_rows;
                    const cold = deficit / 2;
                    const half = deficit % 2;
                    for (0..ns3) |i| {
                        mtp_states[i].empty();
                        if (i >= cold + half) {
                            try mtp_states[i].syncCommitted(d, self, &hist_ids, h_hist);
                        } else if (i >= cold) {
                            try mtp_states[i].syncCommitted(d, self, hist_ids[0..2], h_hist_half);
                        }
                    }
                    const scope = try exl3.linear.GemmScope.begin();
                    defer scope.end();
                    try d.draftBatch(self, ptrs[0..ns3], t1s[0..ns3], h_targets[0..ns3], n_use3, batch_out[0..ns3]);
                    for (batch_out[0..ns3]) |*b| b.deinit();
                }
            }
            const ns2 = @min(n_slots, cap / 3);
            const n_use2 = if (ns2 >= 2) plan.groupDraftWidth(d.num_layers, cap, ns2) else 0;
            if (n_use2 >= 2 and ns2 * 2 > fwd.max_joined_slots) {
                for (fwd.max_joined_slots + 1..ns2 * 2 + 1) |total_rows| {
                    const cold = ns2 * 2 - total_rows;
                    for (0..ns2) |i| {
                        mtp_states[i].empty();
                        if (i >= cold) try mtp_states[i].syncCommitted(d, self, &hist_ids, h_hist);
                    }
                    const scope = try exl3.linear.GemmScope.begin();
                    defer scope.end();
                    try d.draftBatch(self, ptrs[0..ns2], t1s[0..ns2], h_targets[0..ns2], n_use2, batch_out[0..ns2]);
                    for (batch_out[0..ns2]) |*b| b.deinit();
                }
            }
        }
    }

    // ── Kernel & Joined-Row Warmup ───────────────────────────────────────────────────────────────

    pub fn warmJoined(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
        if (self.canDryWarm()) {
            if (self.plans) |p| try p.host.releaseAliasLease();
            _ = try plan_api.runDryPasses(self.gpa, WarmJoinedCtx{ .m = self, .rows = rows, .kv = kv }, struct {
                fn run(c: WarmJoinedCtx) !void {
                    defer c.m.dropLastMoeAcc();
                    try c.m.warmJoinedBody(c.rows, c.kv);
                }
            }.run);
            return;
        }
        try self.warmJoinedBody(rows, kv);
    }

    fn warmJoinedBody(self: *Model, rows: usize, kv: kv_quant.KVQuantConfig) !void {
        const cap = @min(@min(rows, @as(usize, @intCast(fwd.joinedRowsMax()))), fwd.max_joined_slots);
        if (cap < 2) return;
        const dry = core.dryOn();
        const reqs = try self.gpa.alloc(Request, cap);
        defer self.gpa.free(reqs);
        var made: usize = 0;
        defer for (reqs[0..made]) |*r| r.deinit();
        for (0..cap) |i| {
            reqs[i].initServedInPlace(self.gpa, self.config, kv);
            made = i + 1;
            try self.seedWarmReq(&reqs[i]);
        }
        var segs: [fwd.max_joined_slots]Seg = undefined;
        var w: usize = 2;
        while (w <= cap) : (w += 1) {
            for (0..w) |i| segs[i] = .{ .request = &reqs[i], .id = 0 };
            for ([_]bool{ false, true }) |nax| {
                if (nax and (w <= @as(usize, @intCast(exl3.project_rows.PROJECT_ROWS_MAX)) or !exl3.kernels.gemmNaxOn())) continue;
                const push = self.pushRowsLmHeadNax(if (nax) true else null);
                defer push.end();
                const scope = try exl3.linear.GemmScope.begin();
                defer scope.end();
                if (!dry) if (self.experts) |e| e.beginForward();
                defer if (!dry) if (self.experts) |e| e.finishForward(w);
                const out = try self.extendRows(segs[0..w]);
                defer api.free(out);
                try api.eval(out);
            }
        }
    }

    pub fn warmKernels(self: *Model) !void {
        if (self.canDryWarm()) {
            if (self.plans) |p| try p.host.releaseAliasLease();
            _ = try plan_api.runDryPasses(self.gpa, self, struct {
                fn run(m: *Model) !void {
                    defer m.dropLastMoeAcc();
                    try m.warmKernelsBody();
                }
            }.run);
            return;
        }
        try self.warmKernelsBody();
    }

    fn warmKernelsBody(self: *Model) !void {
        if (self.embed_gpu) |g| {
            var ids: [step5_embed.group_blocks]u32 = undefined;
            for (&ids, 0..) |*id, b| id.* = @intCast((b * 128) % self.config.vocab_size);
            var n: usize = 1;
            while (n <= ids.len) : (n *= 2) {
                const e = try g.rows(self.gpa, self.s, ids[0..n]);
                defer api.free(e);
                try api.eval(e);
            }
            var many: [ids.len + 1]u32 = undefined;
            for (&many, 0..) |*id, b| id.* = @intCast(((b * 7 % many.len) * 128) % self.config.vocab_size);
            const e = try g.rows(self.gpa, self.s, &many);
            defer api.free(e);
            try api.eval(e);
            // Single-token fused Hadamard gather (`sushi_trellis_stq_embed_row_from_id` + index math).
            const id0 = try api.newData(&[_]u32{0}, &.{1}, .uint32);
            defer api.free(id0);
            const r0 = try g.rowFromId(self.s, id0);
            defer api.free(r0);
            try api.eval(r0);
        }
        // Image prompt splice gather pipeline (matches `step5_encode_plan.makeMedia`: BF16 `[1, N, H]` at non-zero offset).
        if (self.config.vision_config != null) {
            var o: Ops = .{ .s = self.s };
            defer o.deinit();
            const rows = try o.zeros(&.{ 1, 2, ci(self.config.hidden_size) }, .bfloat16);
            const emb = try self.embedRowsWith(&.{ 0, self.config.image_token_id }, .{ .rows = rows, .offset = 1 });
            defer api.free(emb);
            try api.eval(emb);
        }
        // Sort/argpartition block variants for routed STQ slots & large contexts.
        var size: c_int = 16;
        while (size <= 16384) : (size *= 2) {
            const range = try api.arange(0, @floatFromInt(size), 1, .float32);
            defer api.free(range);
            const ids = try api.astype(range, .uint32);
            defer api.free(ids);
            const by = try api.argsortAxis(ids, 0);
            defer api.free(by);
            try api.eval(by);
        }
    }

    // ── Async Submit Helpers ─────────────────────────────────────────────────────────────────────

    fn settlePending(req_: *const Request, num_layers: usize, any: *bool) !void {
        var arrays: [max_state_arrays]Arr = undefined;
        for (req_.state[0..num_layers]) |*st| for (stateArrays(st, &arrays)) |arr| {
            if (!api.isAvailable(arr)) {
                _ = try api.core_mod.ready(arr);
                any.* = true;
            }
        };
    }

    fn submitState(self: *Model, logits: ?Arr) !void {
        var any = false;
        if (logits) |l| {
            _ = try api.core_mod.ready(l);
            any = true;
        }
        try settlePending(self.req(), self.config.num_hidden_layers, &any);
        if (any) try api.core_mod.submit();
    }

    fn submitStates(self: *Model, segs: []const Seg, logits: ?Arr) !void {
        var any = false;
        if (logits) |l| {
            _ = try api.core_mod.ready(l);
            any = true;
        }
        for (segs) |sg| try settlePending(sg.request, self.config.num_hidden_layers, &any);
        if (any) try api.core_mod.submit();
    }

    fn submitGroupStates(self: *Model, groups: []const Group, logits: ?Arr) !void {
        var any = false;
        if (logits) |l| {
            _ = try api.core_mod.ready(l);
            any = true;
        }
        for (groups) |g| try settlePending(g.request, self.config.num_hidden_layers, &any);
        if (any) try api.core_mod.submit();
    }
};

// ── Shared Static Helpers ────────────────────────────────────────────────────────────────────────

pub fn writeFixed(buf: *?Arr, value: Arr, full: []const c_int, s: api.Stream) !void {
    return fixed_ring.writeFixed(buf, value, full, s);
}

pub fn pickSolePair(blocks: *[2]?Arr, turn_ptr: *u1, s: api.Stream) !u1 {
    return fixed_ring.pickSolePair(blocks, turn_ptr, s, plan_api.planned()) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Step5LogitsBlocksHeld,
        else => e,
    };
}

/// Writes rows `[start, stop)` of `joined` (`[total_rows, vocab]`) into `req`'s next sole logits ring block
/// and returns a `[1, stop - start, vocab]` view.
pub fn writeGroupBlock(req: *Request, joined: Arr, start: c_int, stop: c_int, rows: c_int, s: api.Stream) !Arr {
    return fixed_ring.writeGroupBlock(&req.logits_fixed, &req.logits_turn, joined, start, stop, rows, s) catch |e| switch (e) {
        error.FixedBlocksHeld => error.Step5LogitsBlocksHeld,
        else => e,
    };
}

pub const max_state_arrays: usize = 12;

pub fn stateArrays(st: *const step5_store.LayerState, buf: *[max_state_arrays]Arr) []Arr {
    var n: usize = 0;
    switch (st.*) {
        .sliding => |*sl| {
            for (slidingBlocks(sl)) |opt| if (opt) |a| {
                buf[n] = a;
                n += 1;
            };
        },
        .dsa => |*d| {
            if (d.kv_bf16) |kv| for (kv.bufs[0..kv.n]) |b| if (b.array.ctx != null) {
                buf[n] = b.array;
                n += 1;
            };
            if (d.k_qstore) |ks| for (ks.bufs[0..ks.n]) |b| if (b.array.ctx != null) {
                buf[n] = b.array;
                n += 1;
            };
            if (d.v_qstore) |vs| for (vs.bufs[0..vs.n]) |b| if (b.array.ctx != null) {
                buf[n] = b.array;
                n += 1;
            };
            if (d.summary_init and d.summary.cap > 0 and d.summary.bufs[0].array.ctx != null) {
                buf[n] = d.summary.bufs[0].array;
                n += 1;
            }
            if (d.pending_k_buf) |a| {
                buf[n] = a;
                n += 1;
            }
            if (d.pending_z_buf) |a| {
                buf[n] = a;
                n += 1;
            }
        },
    }
    return buf[0..n];
}

fn slidingBlocks(sl: *const step5_store.SlidingState) [6]?Arr {
    if (!sl.kv_cfg.isQuant()) return .{ sl.k_bf16, sl.v_bf16, null, null, null, null };
    return .{ sl.k_q, sl.v_q, sl.k_s, sl.k_b, sl.v_s, sl.v_b };
}

fn slidingBlockPtrs(sl: *step5_store.SlidingState) [6]*?Arr {
    if (!sl.kv_cfg.isQuant()) return .{ &sl.k_bf16, &sl.v_bf16, &sl.k_s, &sl.k_b, &sl.v_s, &sl.v_b };
    return .{ &sl.k_q, &sl.v_q, &sl.k_s, &sl.k_b, &sl.v_s, &sl.v_b };
}

fn inferPointKv(cfg: *const step5_config.Config, from: []const [point_arrays]?Arr) kv_quant.KVQuantConfig {
    if (from.len == 0 or from[0][2] == null) return .dense;
    const q = from[0][0] orelse return .engine_default;
    const cols: usize = @intCast(api.getShape(q)[1]);
    const full_elems = @as(usize, cfg.num_attention_groups) * cfg.head_dim;
    if (full_elems == 0) return .engine_default;
    const bits: u8 = @intCast((cols * 32) / full_elems);
    return switch (bits) {
        4, 6, 8 => kv_quant.KVQuantConfig.affine(bits),
        else => .engine_default,
    };
}

fn shareInto(dst: *?Arr, src: ?Arr) !void {
    const a = src orelse return;
    dst.* = try api.retain(a);
}

fn copyOf(src: ?Arr, _: api.Stream) !?Arr {
    const a = src orelse return null;
    if (a.ctx == null) return null;
    return try api.copyOwned(a);
}

fn prepareRoute(engine: *expert_stream.Engine, layer: u16, occurrences: []const u16, distinct: usize) !expert_stream.Prepared {
    if (plan_api.current().mode != .dry) return engine.prepareHost(layer, occurrences);
    const workspace = engine.routeMayOverflow(layer, distinct) and plan_api.choose(@src(), bool, false);
    return engine.prepareDry(layer, occurrences, workspace);
}

fn mostGroups(picks: usize, experts: usize, slots: u16) u32 {
    return @intCast(@max(1, (@min(picks, experts) + slots - 1) / slots));
}

fn expertGroups(gpa: std.mem.Allocator, picks: []const u32, slots: u16) ![]u32 {
    const out = try gpa.alloc(u32, picks.len);
    errdefer gpa.free(out);
    var seen = std.AutoHashMap(u32, u32).init(gpa);
    defer seen.deinit();
    for (picks, out) |p, *d| {
        const e = try seen.getOrPut(p);
        if (!e.found_existing) e.value_ptr.* = seen.count() - 1;
        d.* = e.value_ptr.* / slots;
    }
    return out;
}

fn groupCount(groups: []const u32) u32 {
    var n: u32 = 0;
    for (groups) |g| n = @max(n, g + 1);
    return n;
}

const StqBatches = struct {
    max_groups: u32,
    groups: []u32,
};

fn mostGroupsForPools(picks: usize, pools: expert_stream.Engine.LayerPools) u32 {
    var most: u32 = 1;
    for (0..pools.groupCount()) |g| {
        const cap = @max(@as(u32, 1), pools.slotsOf(g));
        const bound = @min(picks, @as(usize, pools.keptOf(g)));
        if (bound == 0) continue;
        most = @max(most, @as(u32, @intCast((bound + cap - 1) / cap)));
    }
    return most;
}

fn planStqBatches(gpa: std.mem.Allocator, scratch: *StreamScratch, pools: expert_stream.Engine.LayerPools, picks: []const u32) !StqBatches {
    const groups = try StreamScratch.ensure(u32, &scratch.groups, gpa, picks.len);
    const max_g = mostGroupsForPools(picks.len, pools);
    var seen_in_group: [expert_quant.rate_group_limit]u32 = @splat(0);
    var seen = std.AutoHashMap(u32, u32).init(gpa);
    defer seen.deinit();
    for (picks, groups) |p, *d| {
        const entry = try seen.getOrPut(p);
        if (!entry.found_existing) {
            const rg = pools.groupOf(@intCast(p));
            const cap = @max(@as(u32, 1), pools.slotsOf(rg));
            const rank = seen_in_group[rg];
            seen_in_group[rg] = rank + 1;
            entry.value_ptr.* = rank / cap;
        }
        d.* = entry.value_ptr.*;
    }
    return .{ .max_groups = max_g, .groups = groups };
}

fn getReq(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) !Arr {
    var buf: [160]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return error.Step5WeightName;
    return w.get(name) orelse {
        log.err("step5_vl: the pack has no tensor {s}\n", .{name});
        return error.Step5TensorMissing;
    };
}

fn getOpt(w: *const model_weights.Weights, comptime fmt: []const u8, args: anytype) ?Arr {
    var buf: [160]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return null;
    return w.get(name);
}

fn dropWeight(w: *model_weights.Weights, comptime fmt: []const u8, args: anytype) void {
    var buf: [160]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, fmt, args) catch return;
    w.drop(name);
}

fn f32ToBf16Rne(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7f80_0000) == 0x7f80_0000) {
        const low = bits & 0x007f_ffff;
        return @truncate((bits >> 16) | (if (low != 0) @as(u32, 0x0040) else 0));
    }
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

/// Vectorized round-to-nearest-even f32 -> bf16 conversion (`@Vector(8, u32)` -> `@Vector(8, u16)`),
/// bit-for-bit identical to `f32ToBf16Rne` for all finite, subnormal, tie-to-even, Inf, and NaN inputs.
pub fn f32SliceToBf16Rne(dst: []align(1) u16, src: []const f32) void {
    std.debug.assert(dst.len == src.len);
    const U32 = @Vector(8, u32);
    const U16 = @Vector(8, u16);
    const Shift = @Vector(8, u5);
    const exp_mask: U32 = @splat(0x7f80_0000);
    const mant_mask: U32 = @splat(0x007f_ffff);
    const qnan_bit: U32 = @splat(0x0040);
    const zero: U32 = @splat(0);
    const one: U32 = @splat(1);
    const round_bias: U32 = @splat(0x7fff);
    const shift16: Shift = @splat(16);

    var i: usize = 0;
    while (i + 8 <= src.len) : (i += 8) {
        const bits: U32 = @bitCast(src[i..][0..8].*);
        const hi = bits >> shift16;
        const is_special = (bits & exp_mask) == exp_mask;
        const has_mant = (bits & mant_mask) != zero;
        const special_out = hi | @select(u32, has_mant, qnan_bit, zero);
        const lsb = hi & one;
        const normal_out = (bits +% (round_bias +% lsb)) >> shift16;
        const out16: U16 = @truncate(@select(u32, is_special, special_out, normal_out));
        dst[i..][0..8].* = @as([8]u16, out16);
    }
    while (i < src.len) : (i += 1) {
        dst[i] = f32ToBf16Rne(src[i]);
    }
}

/// Ranks speculative next-layer router picks by `sigmoid(logit) + router_bias + cache_penalty`, descending;
/// ignores NaN scores and fills unfilled slots with `maxInt(u16)` / `-inf` (skipped by `Engine.rankedWanted`).
pub fn rankStep5Picks(logits: []const f32, bias: []const f32, penalty: ?[]const f32, out: []u16, best: []f32) void {
    expert_stream.rankPicks(.sigmoid, logits, bias, penalty, out, best);
}

fn issueStep5Prefetch(self: *const Model, engine: *expert_stream.Engine, pred_layer: usize, pred_logits: Arr, top_k: usize) void {
    const bias = self.router_bias_host[pred_layer] orelse return;
    engine.issueRankedPrefetch(.sigmoid, self.s, pred_layer, pred_logits, bias, top_k, self.prefetch_n, self.prefetch_m);
}
