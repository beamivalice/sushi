//! deepseek_v41 routed experts over the shared expert cache: the checkpoint's own e2m1 experts are read
//! from their shards into slabs and gathered as MLX `mxfp4`, one layer at a time.
const std = @import("std");
const mlx = @import("../tensor.zig");
const expert_plan = @import("../expert_plan.zig");
const stream = @import("../expert_stream.zig");
const expert_cache = @import("../expert_stream/cache.zig");
const expert_metrics = @import("../expert_stream/metrics.zig");
const cfg_mod = @import("dsv41_config.zig");
const model = @import("dsv41_model.zig");
const w_mod = @import("dsv41_weights.zig");
const moe_mod = @import("dsv41_moe.zig");
const sc_mod = @import("dsv41_scope.zig");
const log = @import("../log.zig");

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const Config = cfg_mod.Config;
const exl3 = @import("sushi_trellis");
const plan_api = @import("../tensor/plan/plan_api.zig");

pub fn geometry(cfg: *const Config) expert_plan.Geometry {
    return .{
        .layers = @intCast(cfg.layers),
        .experts = @intCast(cfg.experts),
        .hidden = @intCast(cfg.dim),
        .intermediate = @intCast(cfg.moe_inter),
        .first_moe_layer = 0,
    };
}

/// Bytes of one routed expert as the checkpoint stores it.
pub fn expertBytes(cfg: *const Config) !u64 {
    return expert_plan.mxfp4ExpertBytes(@intCast(cfg.dim), @intCast(cfg.moe_inter));
}

/// The caller owns the engine, which must be built with `layout = .mxfp4_w123` on the model's GPU stream.
/// One inference thread uses a stream at a time.
pub const Stream = struct {
    engine: *stream.Engine,
    cfg: *const Config,
    act: mlx.mlx_dtype,
    /// The slabs of the layer in flight, between `lease` and `release`.
    held: ?stream.Prepared = null,
    /// Every expert of one layer, resident until `unpin`: its leases read no SSD.
    pinned: ?Pinned = null,
    pinned_leases: u64 = 0,

    const Pinned = struct { layer: usize, prepared: stream.Prepared };

    /// Reads all of `layer`'s experts once; a layer-major batch runs every window against them.
    pub fn pin(self: *Stream, layer: usize) !void {
        self.unpin();
        const gpa = self.engine.allocator;
        const all = try gpa.alloc(u16, self.cfg.experts);
        defer gpa.free(all);
        for (all, 0..) |*id, i| id.* = @intCast(i);
        self.pinned = .{ .layer = layer, .prepared = try self.engine.prepareHost(@intCast(layer), all) };
    }

    pub fn unpin(self: *Stream) void {
        if (self.pinned) |*p| p.prepared.deinit();
        self.pinned = null;
    }

    pub fn deinit(self: *Stream) void {
        self.release();
        self.unpin();
    }

    pub fn hook(self: *Stream) w_mod.Experts.Hook {
        return .{ .ctx = self, .apply = applyOpaque, .lease = leaseOpaque, .release = releaseOpaque };
    }

    fn applyOpaque(ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, wts: A, _: A, _: A, shared: ?w_mod.SharedOp) anyerror!A {
        const self: *Stream = @ptrCast(@alignCast(ctx));
        const y = try self.apply(sc, layer, x, idx, wts);
        return if (shared) |op| sc.add(y, try sc.astype(try w_mod.sharedOpValue(op, sc, x), .float32)) else y;
    }

    fn leaseOpaque(ctx: *anyopaque, sc: *Scope, layer: usize, idx: A) anyerror!w_mod.Experts.Lease {
        const self: *Stream = @ptrCast(@alignCast(ctx));
        return self.lease(sc, layer, idx);
    }

    fn releaseOpaque(ctx: *anyopaque) void {
        const self: *Stream = @ptrCast(@alignCast(ctx));
        self.release();
    }

    /// Router ids reach the slabs as slot ids; the banks are views of the slabs until `release`.
    pub fn lease(self: *Stream, sc: *Scope, layer: usize, idx: A) !w_mod.Experts.Lease {
        if (!mlx.streamIsGpu(sc.s)) return error.Dsv41StreamRequiresGpu;
        std.debug.assert(self.held == null);
        const gpa = self.engine.allocator;
        const idx32 = try sc.astype(idx, .int32);
        const ids = try sc_mod.hostResultI32(idx32, @intCast(self.cfg.experts));
        const host = try gpa.alloc(u16, ids.len);
        defer gpa.free(host);
        for (host, ids) |*h, id| {
            if (id < 0 or id >= self.cfg.experts) return error.ExpertOutOfRange;
            h.* = @intCast(id);
        }
        const pin_hit = if (self.pinned) |*p| p.layer == layer else false;
        var fresh: ?stream.Prepared = null;
        if (!pin_hit) {
            if (plan_api.current().mode == .dry) {
                const may_ws = !self.engine.plan.resident and self.engine.layers[layer].slabs.len > 0 and self.engine.layers[layer].slabs[0].count < host.len and self.engine.union_slabs.len == self.engine.store.componentCount();
                const use_ws = may_ws and plan_api.choose(@src(), bool, false);
                fresh = try self.engine.prepareDry(@intCast(layer), host, use_ws);
            } else {
                fresh = try self.engine.prepareHost(@intCast(layer), host);
            }
        }
        errdefer if (fresh) |*p| {
            _ = mlx.mlx_synchronize(sc.s);
            p.deinit();
        };
        const prepared: *const stream.Prepared = if (fresh) |*p| p else &self.pinned.?.prepared;
        const slots = try gpa.alloc(i32, host.len);
        defer gpa.free(slots);
        if (pin_hit) {
            // `remapped` of a pinned layer is indexed by expert id.
            for (slots, host) |*s, id| s.* = prepared.remapped[id];
            self.pinned_leases += 1;
        } else for (slots, prepared.remapped) |*s, r| s.* = r;
        const local = try sc.ints(slots, mlx.getShape(idx));
        const C = stream.quant.Component;
        const bank = struct {
            fn of(p: *const stream.Prepared, w: C, s: C) w_mod.Bank {
                return .{ .w = p.quantOperand(w), .s = p.quantOperand(s) };
            }
        }.of;
        const banks = w_mod.BankSet{
            .gate = bank(prepared, .gate_w, .gate_s),
            .up = bank(prepared, .up_w, .up_s),
            .down = bank(prepared, .down_w, .down_s),
        };
        self.held = fresh;
        return .{ .banks = banks, .local = local };
    }

    pub fn release(self: *Stream) void {
        if (self.held) |*p| p.deinit();
        self.held = null;
    }

    /// The routed sum over the leased slabs: scores and the reduction stay the resident path's.
    pub fn apply(self: *Stream, sc: *Scope, layer: usize, x: A, idx: A, wts: A) !A {
        const lease_ = try self.lease(sc, layer, idx);
        defer self.release();
        errdefer _ = mlx.mlx_synchronize(sc.s);
        const out = try w_mod.routedSum(sc, self.cfg, self.act, x, lease_.banks, lease_.local, wts);
        // Every slab reader completes before another layer can refill the union.
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }
};

/// `n` elements of `list`'s storage, grown when short and never shrunk; the contents are undefined.
pub fn scratch(comptime T: type, list: *std.ArrayList(T), gpa: std.mem.Allocator, n: usize) ![]T {
    list.clearRetainingCapacity();
    try list.ensureTotalCapacity(gpa, n);
    list.items.len = n;
    return list.items;
}

/// Per-group overflow counts for a dry ranged split bank (`Ragged.initSplit`): gives every spillable rate group
/// (`kept[g] > slots[g]`) its exact upper-bound spill `kept[g] -| slots[g]` so `sum(slots[g] + overflow[g]) ==
/// sum(max(slots[g], kept[g])) <= PREFILL_MAX_EXPERTS` for models up to `PREFILL_MAX_EXPERTS` experts (e.g. 384-expert
/// DeepSeek-V4.1), matching live `Engine.prepareSplit` pool-for-pool without starving trailing rate groups.
/// If a model ever exceeds `max_experts`, reserves 1 spill slot per spillable group first before distributing the rest.
pub fn drySplitOverflow(
    kept: []const u32,
    slots: []const u32,
    max_experts: u32,
    out: *[stream.quant.rate_group_limit]u32,
) []const u32 {
    const count = kept.len;
    std.debug.assert(count == slots.len and count <= stream.quant.rate_group_limit);
    out.* = @splat(0);
    var cache_total: u32 = 0;
    var want: [stream.quant.rate_group_limit]u32 = @splat(0);
    var want_total: u64 = 0;
    for (0..count) |g| {
        cache_total +|= slots[g];
        want[g] = kept[g] -| slots[g];
        want_total += want[g];
    }
    var room: u32 = max_experts -| cache_total;
    if (want_total <= room) {
        @memcpy(out[0..count], want[0..count]);
        return out[0..count];
    }
    for (0..count) |g| {
        if (want[g] > 0 and room > 0) {
            out[g] = 1;
            room -= 1;
        }
    }
    for (0..count) |g| {
        const extra = @min(want[g] -| out[g], room);
        out[g] += extra;
        room -= extra;
    }
    return out[0..count];
}

/// The routed experts of an STQ pack (`expert_quant`) over the shared expert cache, built with `layout = .trellis_k4`:
/// each layer's rate groups are slot pools, and the picks run on the grouped trellis chain with the clamped SwiGLU.
pub const StqStream = struct {
    engine: *stream.Engine,
    cfg: *const Config,
    mode_banks: ?[]const exl3.Ragged = null,
    settles: u64 = 0,
    /// A wide chunk starts each rate group's GEMMs as its experts land (`Engine.fillStaged`); false reads the whole fill
    /// first (the byte-identity test's reference).
    overlap: bool = true,
    /// Test only: a pause after a rate group's GEMMs are started, before the next group's fill, long enough for a GPU
    /// handed more than that group's work to read a slab still being filled.
    stall_ns: u64 = 0,
    /// Test only: stage the fill on the engine too, which the engine refuses.
    stage_on_engine: bool = false,
    /// Wide routes read in MLX's order, the whole fill behind one lazy chain: none on a load whose chain is the engine's.
    mlx_order_routes: u64 = 0,
    /// Dispatches a ranged route had encoded and not handed over when one of its reads began: GPU work that waited
    /// for the SSD.
    held_at_read: u64 = 0,
    /// A settle/apply's picks as expert ids, and the slots they resolved to: kept between calls.
    picks: std.ArrayList(u16) = .empty,
    slots: std.ArrayList(i32) = .empty,
    /// The flat positions of a settle's picks that left the slot the queued chain read.
    bad: std.ArrayList(u32) = .empty,
    /// `EV-ZMSC` active single-request lookup verify state (`SUSHI_EV_ZMSC=0` disables).
    verify_active: bool = false,
    verify_rows: usize = 1,
    verify_exact_rows: usize = 1,
    verify_row_surv: [cfg_mod.ring_slack]f32 = ([1]f32{1.0} ++ @as([cfg_mod.ring_slack - 1]f32, @splat(0.0))),
    ev_zmsc_clamped_rounds: u64 = 0,
    ev_zmsc_clamped_layers: u64 = 0,

    pub fn fromOpaque(op: *@import("dsv41_types.zig").StqStreamOpaque) *StqStream {
        return @ptrCast(@alignCast(op));
    }

    pub fn deinit(self: *StqStream) void {
        self.picks.deinit(self.engine.allocator);
        self.slots.deinit(self.engine.allocator);
        self.bad.deinit(self.engine.allocator);
    }

    var ev_zmsc_cache: std.atomic.Value(u8) = .init(0);
    const ev_zmsc_surv: f32 = 0.22;
    const ev_zmsc_miss: usize = 2;

    pub fn evZmscOn() bool {
        const cached = ev_zmsc_cache.load(.monotonic);
        if (cached != 0) return cached == 2;
        const on = blk: {
            const raw = std.c.getenv("SUSHI_EV_ZMSC") orelse break :blk true;
            const s = std.mem.trim(u8, std.mem.span(raw), " \t\r\n");
            break :blk !(std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false"));
        };
        ev_zmsc_cache.store(if (on) 2 else 1, .monotonic);
        return on;
    }

    pub fn beginVerifyRows(self: *StqStream, rows: usize, surv: []const f32) void {
        if (!evZmscOn() or rows <= 1 or rows > cfg_mod.ring_slack) {
            self.verify_active = false;
            self.verify_rows = rows;
            self.verify_exact_rows = rows;
            return;
        }
        self.verify_active = true;
        self.verify_rows = rows;
        self.verify_exact_rows = rows;
        self.verify_row_surv = ([1]f32{1.0} ++ @as([cfg_mod.ring_slack - 1]f32, @splat(0.0)));
        const n = @min(rows, surv.len, cfg_mod.ring_slack);
        @memcpy(self.verify_row_surv[0..n], surv[0..n]);
    }

    pub fn endVerifyRows(self: *StqStream) usize {
        const exact = if (self.verify_active) self.verify_exact_rows else self.verify_rows;
        if (self.verify_active and exact < self.verify_rows) {
            self.ev_zmsc_clamped_rounds += 1;
            if (self.ev_zmsc_clamped_rounds == 1 or self.ev_zmsc_clamped_rounds % 32 == 0) {
                log.info("[ev-zmsc] clamped_rounds={d} clamped_layers={d} last={d}->{d} surv<{d:.2} miss>={d}\n", .{
                    self.ev_zmsc_clamped_rounds,
                    self.ev_zmsc_clamped_layers,
                    self.verify_rows,
                    exact,
                    ev_zmsc_surv,
                    ev_zmsc_miss,
                });
            }
        }
        self.verify_active = false;
        return @max(@as(usize, 1), exact);
    }

    /// Scans `map` for a cached (`map[e] >= 0`) expert that does NOT appear anywhere in `live_picks`.
    /// Using an unused cached expert to pad dead tail rows guarantees zero multiplicity inflation on any live
    /// row (preserving EXL3 `p1PreparedArm` K-tile bit-exactness) and zero new SSD misses / redo entries.
    fn findCachedUnusedExpert(live_picks: []const u16, map: []const i32) ?u16 {
        const limit = @min(map.len, std.math.maxInt(u16) + 1);
        for (0..limit) |e| {
            if (map[e] < 0) continue;
            const eid: u16 = @intCast(e);
            if (std.mem.indexOfScalar(u16, live_picks, eid) == null) return eid;
        }
        return null;
    }

    /// Evaluates Confidence-Gated Causal Tail-Clamping (`EV-ZMSC`) on a layer with cache misses:
    /// clamps speculative tail rows `r >= 1` when cumulative survival `surv[r] < ev_zmsc_surv` AND row `r` introduces
    /// `>= ev_zmsc_miss` distinct uncached experts not already demanded by rows `0..r-1`. Overwrites dead tail picks
    /// `host[exact * k ..]` with a cached expert absent from `host[0 .. exact * k]` so live rows stay mathematically
    /// bit-exact and zero dead-tail SSD fills or redo projections occur. Skips clamping cleanly if no cached unused
    /// expert exists in `map`.
    pub fn clampVerifyTailOnMiss(self: *StqStream, host: []u16, k: usize, map: []const i32) void {
        if (!self.verify_active or k == 0) return;
        const total_rows = host.len / k;
        if (total_rows <= 1 or total_rows != self.verify_rows or host.len != total_rows * k) return;
        var exact = @min(self.verify_exact_rows, total_rows);
        if (exact > 1) {
            var r: usize = 1;
            while (r < exact) : (r += 1) {
                if (self.verify_row_surv[r] >= ev_zmsc_surv) continue;
                var new_misses: usize = 0;
                const row_picks = host[r * k .. (r + 1) * k];
                for (row_picks, 0..) |e, j| {
                    if (e < map.len and map[e] >= 0) continue;
                    if (std.mem.indexOfScalar(u16, row_picks[0..j], e) != null) continue;
                    if (std.mem.indexOfScalar(u16, host[0 .. r * k], e) != null) continue;
                    new_misses += 1;
                }
                if (new_misses >= ev_zmsc_miss) {
                    exact = r;
                    break;
                }
            }
        }
        if (exact < total_rows) {
            const fill_expert = findCachedUnusedExpert(host[0 .. exact * k], map) orelse return;
            self.verify_exact_rows = exact;
            self.ev_zmsc_clamped_layers += 1;
            @memset(host[exact * k .. total_rows * k], fill_expert);
        }
    }

    /// Zero-alloc cache-map snapshot for `applyScored` (replay/cooldown layers that skip `queueOpaque`/`settleOpaque`),
    /// so dead tail rows `exact..rows-1` never demand-fill uncached experts via `beginDecodeOverlap`/`prepareHost`.
    fn clampVerifyTailForLayer(self: *StqStream, layer: usize, host: []u16, k: usize) void {
        if (!self.verify_active or layer >= self.engine.layers.len) return;
        const st = &self.engine.layers[layer];
        if (!st.active or st.borrowed) return;
        const gl = st.grouped orelse return;
        const n_exp = gl.expertCount();
        var map_stack: [1024]i32 = undefined;
        if (n_exp == 0 or n_exp > map_stack.len) return;
        self.engine.prefetchDetachForEncode(@intCast(layer));
        const map = map_stack[0..n_exp];
        @memset(map, -1);
        for (0..gl.groups.count) |g| {
            const cache = &gl.caches[g];
            const base = gl.groups.base[g];
            for (cache.expert_to_slot, 0..) |raw, local| {
                const e = base + local;
                if (e < map.len and raw >= 0 and cache.ready[@intCast(raw)]) {
                    map[e] = @as(i32, @intCast(gl.slot_base[g])) + raw;
                }
            }
        }
        self.clampVerifyTailOnMiss(host, k, map);
    }

    pub fn fillPicks(self: *StqStream, gpa: std.mem.Allocator, ids: []const i32) ![]u16 {
        const host = try scratch(u16, &self.picks, gpa, ids.len);
        var i: usize = 0;
        const max_u16_bound: u32 = @as(u32, std.math.maxInt(u16)) + 1;
        if (self.cfg.experts <= max_u16_bound) {
            const bound: @Vector(8, u32) = @splat(self.cfg.experts);
            while (i + 8 <= ids.len) : (i += 8) {
                const v: @Vector(8, i32) = ids[i..][0..8].*;
                const vu: @Vector(8, u32) = @bitCast(v);
                if (@reduce(.Or, vu >= bound)) return error.ExpertOutOfRange;
                const narrow: @Vector(8, u16) = @truncate(vu);
                host[i..][0..8].* = narrow;
            }
        }
        while (i < ids.len) : (i += 1) {
            const id = ids[i];
            if (id < 0 or id >= self.cfg.experts) return error.ExpertOutOfRange;
            host[i] = @intCast(id);
        }
        return host;
    }

    pub fn fillSlots(self: *StqStream, gpa: std.mem.Allocator, remapped: []const u16) ![]i32 {
        const slots = try scratch(i32, &self.slots, gpa, remapped.len);
        var i: usize = 0;
        while (i + 8 <= remapped.len) : (i += 8) {
            const v: @Vector(8, u16) = remapped[i..][0..8].*;
            const wide: @Vector(8, i32) = v;
            slots[i..][0..8].* = wide;
        }
        while (i < remapped.len) : (i += 1) {
            slots[i] = remapped[i];
        }
        return slots;
    }

    /// The prefill chain of a route that spills into the union workspace (more pools than the fused chain takes), run
    /// once at load over a layer's own pools on `rows` rows of zeros: it compiles what the first spilled route of a long
    /// prompt would, reads nothing and changes no cache. At the prefill width its picks sort as a wide chunk's do.
    pub fn warmSplit(self: *StqStream, m: *const model.Model, rows: usize) !void {
        const engine = self.engine;
        const li = for (engine.layers, 0..) |*layer, i| {
            if (layer.active and layer.grouped != null and layer.grouped.?.union_ragged.count == layer.grouped.?.cache_ragged.count) break i;
        } else return;
        const gl = engine.layers[li].grouped.?;
        var overflow: [stream.quant.rate_group_limit]u32 = @splat(1);
        var bank = try exl3.Ragged.initSplit(engine.s, &gl.cache_ragged, &gl.union_ragged, overflow[0..gl.cache_ragged.count]);
        defer bank.deinit();
        var sc = Scope.plain(engine.allocator, mlx.engine.stream());
        defer sc.deinit();
        const host = mlx.engine.enter(sc.s);
        defer host.end();
        const k: usize = self.cfg.top_k;
        const ids = try engine.allocator.alloc(i32, rows * k);
        defer engine.allocator.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(i % bank.experts);
        const x = try sc.zeros(&.{ @intCast(rows), @intCast(self.cfg.dim) }, m.act);
        const slots = try sc.ints(ids, &.{ @intCast(rows), @intCast(k) });
        const wts = try sc.zeros(&.{ @intCast(rows), @intCast(k) }, .float32);
        const out = try moe_mod.stqRoutedEarly(&sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), &bank, x, slots, wts, .{ .layer = m.sharedLayer(li, null) }, null, null);
        try sc_mod.evalAll(&.{out});
    }

    /// Warms `settleOpaque`'s non-expanded fused shared reduce (`sushi_trellis_down_reduce_fused_shared`) at decode widths
    /// (`rows=1`, NAX shared `rows=3`, and `rows=DECODE_ROWS_MAX` so the `9..16`-row BF16 routed+shared NAX arm
    /// precompiles `.prep`, `.mid`, BF16 `sharedGemm`, and BF16 routed GEMMs before Cooler seals) across every
    /// distinct `(shared_dec, shared_rates, routed_rate_mask)` layer combination.
    pub fn warmDecodeFallback(self: *StqStream, m: *const model.Model) !void {
        if (m.act != .bfloat16) return;
        const engine = self.engine;
        const WarmKey = struct {
            dec: ?exl3.format.Decode,
            sn: [3]c_int,
            rates: @FieldType(exl3.Ragged, "rates"),
            tile_major: bool,
        };
        var seen: [64]WarmKey = undefined;
        var seen_n: usize = 0;
        var warmed_first = false;
        const k: usize = self.cfg.top_k;
        for (engine.layers, 0..) |*layer, li| {
            if (!layer.active or layer.grouped == null) continue;
            const rb = self.activeBank(li, &layer.grouped.?.cache_ragged);
            if (rb.experts == 0) continue;
            const key: WarmKey = if (w_mod.sharedBank(&m.layers[li])) |se| .{
                .dec = se.dec,
                .sn = .{
                    mlx.getShape(se.bank.gate.trellis)[3],
                    mlx.getShape(se.bank.up.trellis)[3],
                    mlx.getShape(se.bank.down.trellis)[3],
                },
                .rates = rb.rates,
                .tile_major = rb.tile_major,
            } else .{ .dec = null, .sn = .{ 0, 0, 0 }, .rates = rb.rates, .tile_major = rb.tile_major };
            var dup = false;
            for (seen[0..seen_n]) |prev| if (std.meta.eql(prev, key)) {
                dup = true;
                break;
            };
            if (dup) continue;
            if (seen_n < seen.len) {
                seen[seen_n] = key;
                seen_n += 1;
            }
            const warm_joined17 = m.servedJoinedRows() > exl3.kernels.DECODE_ROWS_MAX and
                moe_mod.joinedDecodeMoeRow(exl3.kernels.DECODE_ROWS_MAX + 1, k, m.rowsOf(.rows));
            const first_rows = [_]usize{ 1, 3, exl3.kernels.DECODE_ROWS_MAX, exl3.kernels.DECODE_ROWS_MAX + 1 };
            const extra_rows = [_]usize{ exl3.kernels.DECODE_ROWS_MAX, exl3.kernels.DECODE_ROWS_MAX + 1 };
            const adaptive_max = if (m.adaptive_tp) @min(@max(exl3.kernels.DECODE_ROWS_MAX, m.servedJoinedRows()), w_mod.JOINED_NARROW_ROWS) else exl3.kernels.DECODE_ROWS_MAX;
            const widths: []const usize = if (!warmed_first)
                (if (warm_joined17) first_rows[0..4] else first_rows[0..3])
            else if (warm_joined17)
                extra_rows[0..2]
            else
                extra_rows[0..1];
            warmed_first = true;
            const count = if (m.adaptive_tp) adaptive_max + 1 else widths.len;
            for (0..count) |i_probe| {
                const probe = if (m.adaptive_tp) moe_mod.adaptiveWarmProbe(i_probe, adaptive_max) else null;
                const rows = if (probe) |p| p.rows else widths[i_probe];
                const joined = if (probe) |p| p.joined else rows > exl3.kernels.DECODE_ROWS_MAX;
                var sc = Scope.plain(engine.allocator, mlx.engine.stream());
                defer sc.deinit();
                // Adaptive TP serves joined `.rows` passes at `17..servedJoinedRows()` via `joinedDecodeMoeRow`
                // and `dsv41_moe_act(N)` on sharded TP2/TP4 views; set `.rows` so those sharded PSOs precompile
                // before `core.seal()`. Keep `1..16` on `Scope.plain` (`exact = false`) so NAX shared warms too.
                if (joined) {
                    sc.rows = m.rowsOf(.rows);
                }
                const host = mlx.engine.enter(sc.s);
                defer host.end();
                const ids = try engine.allocator.alloc(i32, rows * k);
                defer engine.allocator.free(ids);
                for (ids, 0..) |*id, i| id.* = @intCast(i % rb.experts);
                const x = try sc.zeros(&.{ @intCast(rows), @intCast(self.cfg.dim) }, .bfloat16);
                const slots = try sc.ints(ids, &.{ @intCast(rows), @intCast(k) });
                const wts = try sc.zeros(&.{ @intCast(rows), @intCast(k) }, .float32);
                const out = try moe_mod.stqRouted(&sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, slots, wts, .{ .layer = m.sharedLayer(li, null) });
                try sc_mod.evalAll(&.{out});
                if (rb.inter_lo != null and rows <= exl3.kernels.DECODE_ROWS_MAX) {
                    if (w_mod.sharedBank(&m.layers[li])) |se| {
                        const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{@intCast(rows * k)});
                        const scores = try sc.reshape(wts, &.{@intCast(rows * k)});
                        exl3.kernels.setDecodeParams(self.cfg.expert_dec.?);
                        if (try exl3.rate_groups.moeDecodeClampedSharedFused(sc.s, x, rb, flat, scores, @intCast(k), m.act, se, @intFromFloat(self.cfg.swiglu_limit))) |fused| {
                            defer _ = mlx.mlx_array_free(fused);
                            try sc_mod.evalAll(&.{fused});
                        }
                    }
                }
            }
        }
        if (@import("dsv41_mode.zig").dsparkSharded(m)) if (m.dspark) |*ds| if (ds.stq.len > 0 and self.cfg.expert_dec != null and m.cfg.dspark.top_k > 0) {
            const dk: usize = m.cfg.dspark.top_k;
            const dmax: usize = @min(@max(@max(@as(usize, m.cfg.dspark.block), 1), m.servedJoinedRows()), w_mod.JOINED_NARROW_ROWS);
            var ds_seen: [8]WarmKey = undefined;
            var ds_seen_n: usize = 0;
            for (ds.stq, 0..) |*rb, si| {
                const li = m.cfg.layers + si;
                if (rb.experts == 0 or li >= m.layers.len) continue;
                const key: WarmKey = if (w_mod.sharedBank(&m.layers[li])) |se| .{
                    .dec = se.dec,
                    .sn = .{
                        mlx.getShape(se.bank.gate.trellis)[3],
                        mlx.getShape(se.bank.up.trellis)[3],
                        mlx.getShape(se.bank.down.trellis)[3],
                    },
                    .rates = rb.rates,
                    .tile_major = rb.tile_major,
                } else .{ .dec = null, .sn = .{ 0, 0, 0 }, .rates = rb.rates, .tile_major = rb.tile_major };
                var dup = false;
                for (ds_seen[0..ds_seen_n]) |prev| if (std.meta.eql(prev, key)) {
                    dup = true;
                    break;
                };
                if (dup) continue;
                if (ds_seen_n < ds_seen.len) {
                    ds_seen[ds_seen_n] = key;
                    ds_seen_n += 1;
                }
                for (1..dmax + 1) |rows| {
                    var sc = Scope.plain(engine.allocator, mlx.engine.stream());
                    defer sc.deinit();
                    if (rows > exl3.kernels.DECODE_ROWS_MAX and rows <= w_mod.JOINED_NARROW_ROWS) {
                        sc.rows = m.rowsOf(.rows);
                    }
                    const host = mlx.engine.enter(sc.s);
                    defer host.end();
                    const ids = try engine.allocator.alloc(i32, rows * dk);
                    defer engine.allocator.free(ids);
                    for (ids, 0..) |*id, i| id.* = @intCast(i % rb.experts);
                    const x = try sc.zeros(&.{ @intCast(rows), @intCast(self.cfg.dim) }, .bfloat16);
                    const slots = try sc.ints(ids, &.{ @intCast(rows), @intCast(dk) });
                    const wts = try sc.zeros(&.{ @intCast(rows), @intCast(dk) }, .float32);
                    const out = try moe_mod.stqRouted(&sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, slots, wts, .{ .layer = m.sharedLayer(li, null) });
                    try sc_mod.evalAll(&.{out});
                    if (rb.inter_lo != null and rows <= exl3.kernels.DECODE_ROWS_MAX) {
                        if (w_mod.sharedBank(&m.layers[li])) |se| {
                            const flat = try sc.reshape(try sc.astype(slots, .uint32), &.{@intCast(rows * dk)});
                            const scores = try sc.reshape(wts, &.{@intCast(rows * dk)});
                            exl3.kernels.setDecodeParams(self.cfg.expert_dec.?);
                            if (try exl3.rate_groups.moeDecodeClampedSharedFused(sc.s, x, rb, flat, scores, @intCast(dk), m.act, se, @intFromFloat(self.cfg.swiglu_limit))) |fused| {
                                defer _ = mlx.mlx_array_free(fused);
                                try sc_mod.evalAll(&.{fused});
                            }
                        }
                    }
                }
            }
        };
        // Pre-warm shared-folded LoRA pipelines (`fz_mid_lora[_snax]` + `reduce_fused_{shared,expand}_lora`)
        // when `--loop` is active so Cooler sees 0 late PSOs on adapted decode after `core.seal()`.
        if (m.loop) |lp| {
            const LoraWarmKey = struct {
                dec: exl3.format.Decode,
                sn: [3]c_int,
                rates: @FieldType(exl3.Ragged, "rates"),
                tile_major: bool,
                w_dt: mlx.mlx_dtype,
                has_down: bool,
            };
            var lseen: [64]LoraWarmKey = undefined;
            var lseen_n: usize = 0;
            const spans = [_]struct { first: usize, set: []const w_mod.LayerLora }{
                .{ .first = lp.meta.core_start, .set = lp.core },
                .{ .first = lp.meta.core_end, .set = lp.coda },
            };
            for (spans) |sp| {
                for (sp.set, 0..) |*ll, off| {
                    if (!ll.shared()) continue;
                    const li = sp.first + off;
                    if (li >= engine.layers.len or li >= m.layers.len) continue;
                    const layer = &engine.layers[li];
                    if (!layer.active or layer.grouped == null) continue;
                    const rb = &layer.grouped.?.cache_ragged;
                    if (rb.experts == 0) continue;
                    const q0 = m.layers[li].shared[0].stq orelse continue;
                    const q1 = m.layers[li].shared[1].stq orelse continue;
                    const q2 = m.layers[li].shared[2].stq orelse continue;
                    const w_dt: mlx.mlx_dtype = if (ll.sh[0]) |p| mlx.mlx_array_dtype(p.b) else if (ll.sh[1]) |p| mlx.mlx_array_dtype(p.b) else if (ll.sh[2]) |p| mlx.mlx_array_dtype(p.b) else continue;
                    const has_down = if (ll.sh[2]) |p| (!p.zero and p.scale != 0.0) else false;
                    const lkey: LoraWarmKey = .{
                        .dec = q0.dec,
                        .sn = .{ mlx.getShape(q0.p.trellis)[3], mlx.getShape(q1.p.trellis)[3], mlx.getShape(q2.p.trellis)[3] },
                        .rates = rb.rates,
                        .tile_major = rb.tile_major,
                        .w_dt = w_dt,
                        .has_down = has_down,
                    };
                    var ldup = false;
                    for (lseen[0..lseen_n]) |prev| if (std.meta.eql(prev, lkey)) {
                        ldup = true;
                        break;
                    };
                    if (ldup) continue;
                    if (lseen_n < lseen.len) {
                        lseen[lseen_n] = lkey;
                        lseen_n += 1;
                    }
                    var tmp_ly = m.layers[li];
                    tmp_ly.lora = ll;
                    var sc = Scope.plain(engine.allocator, mlx.engine.stream());
                    defer sc.deinit();
                    const host = mlx.engine.enter(sc.s);
                    defer host.end();
                    for ([_]usize{ 1, 3 }) |rows| {
                        if (rows > exl3.kernels.DECODE_ROWS_MAX) continue;
                        const ids = try engine.allocator.alloc(i32, rows * k);
                        defer engine.allocator.free(ids);
                        for (ids, 0..) |*id, i| id.* = @intCast(i % rb.experts);
                        const x = try sc.zeros(&.{ @intCast(rows), @intCast(self.cfg.dim) }, .bfloat16);
                        const slots = try sc.ints(ids, &.{ @intCast(rows), @intCast(k) });
                        const wts = try sc.zeros(&.{ @intCast(rows), @intCast(k) }, .float32);
                        var sl = m.sharedLayer(li, null);
                        sl.ly = &tmp_ly;
                        const out = try moe_mod.stqRouted(&sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, slots, wts, .{ .layer = sl });
                        try sc_mod.evalAll(&.{out});
                        var warm_kept: exl3.rate_groups.Kept = .{};
                        defer warm_kept.deinit();
                        var sl_k = m.sharedLayer(li, null);
                        sl_k.ly = &tmp_ly;
                        if (self.cfg.hc_mult == 4) {
                            const x1 = try sc.zeros(&.{ @intCast(rows), 4, @intCast(self.cfg.dim) }, .bfloat16);
                            const post = try sc.zeros(&.{ @intCast(rows), 4 }, .float32);
                            const comb = try sc.zeros(&.{ @intCast(rows), 4, 4 }, .float32);
                            sl.expand = .{ .x = x1, .post = post, .comb = comb };
                            const out_e = try moe_mod.stqRouted(&sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, slots, wts, .{ .layer = sl });
                            try sc_mod.evalAll(&.{out_e});
                            sl_k.expand = sl.expand;
                            const out_ke = try moe_mod.stqRoutedKept(&sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, slots, wts, .{ .layer = sl_k }, &warm_kept);
                            try sc_mod.evalAll(&.{out_ke});
                            sl_k.expand = null;
                        }
                        const out_k = try moe_mod.stqRoutedKept(&sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, slots, wts, .{ .layer = sl_k }, &warm_kept);
                        try sc_mod.evalAll(&.{out_k});
                        if (warm_kept.down.ctx != null) {
                            const host_u16 = try engine.allocator.alloc(u16, rows * k);
                            defer engine.allocator.free(host_u16);
                            for (host_u16, 0..) |*hu, hi| hu.* = @intCast(hi % rb.experts);
                            const bad_one = [_]u32{0};
                            if (try moe_mod.stqRoutedRedo(&sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, slots, host_u16, wts, .{ .layer = sl_k }, warm_kept, &bad_one)) |out_r| {
                                try sc_mod.evalAll(&.{out_r});
                            }
                        }
                    }
                }
            }
        }
    }

    fn gapSampleOpaque(ctx: *anyopaque, layer: usize, values: []const f32, experts: usize) void {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        self.engine.biasAutoSample(layer, values, experts);
    }

    fn gapSampleActiveOpaque(ctx: *anyopaque, layer: usize) bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return self.engine.biasAutoActive(layer);
    }

    pub fn hook(self: *StqStream) w_mod.Experts.Hook {
        return .{ .ctx = self, .resident_views = .{ .full_bank = fullBank, .bind = bindBanks, .warm = warmBanks, .pin = pinBanks }, .apply = applyOpaque, .lease = leaseOpaque, .release = releaseOpaque, .host_ns = hostNsOpaque, .slot_map = slotMapOpaque, .prefetch = prefetchOpaque, .prefetch_visit = prefetchVisitOpaque, .can_prefetch = canPrefetchOpaque, .spec = .{
            .can = canQueue,
            .queue = queueOpaque,
            .settle = settleOpaque,
        }, .penalty = penaltyOpaque, .penalty_host = penaltyHostOpaque, .has_penalty = hasPenaltyOpaque, .tight_residency = tightResidencyOpaque, .prefetch_penalty = prefetchPenaltyOpaque, .fix_spec = fixSpecOpaque, .all_resident = allResident, .layer_resident = layerResident, .gap_sample = gapSampleOpaque, .gap_sample_active = gapSampleActiveOpaque };
    }

    fn warmBanks(ctx: *anyopaque, model_ctx: *const anyopaque) anyerror!void {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        try self.warmDecodeFallback(@ptrCast(@alignCast(model_ctx)));
    }

    fn pinBanks(ctx: *anyopaque) void {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        // The views borrow handles from these slabs until model teardown.
        self.engine.borrow_from = @intCast(self.engine.layers.len);
        self.engine.publishBorrowable();
    }

    fn fullBank(ctx: *anyopaque, layer: usize) anyerror!*const exl3.Ragged {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        if (!self.engine.plan.resident or layer >= self.engine.layers.len or self.engine.layers[layer].grouped == null or self.engine.layers[layer].aliased)
            return error.Dsv41AdaptiveRequiresResidentStq;
        const route = self.engine.residentRoute(@intCast(layer)) orelse return error.Dsv41AdaptiveRequiresResidentStq;
        return route.bank;
    }

    fn bindBanks(ctx: *anyopaque, banks: ?[]const exl3.Ragged) anyerror!void {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        if (banks) |views| {
            if (views.len != self.engine.layers.len) return error.Dsv41WeightLayout;
            for (0..views.len) |li| _ = try fullBank(ctx, li);
        }
        self.mode_banks = banks;
    }

    fn activeBank(self: *const StqStream, layer: usize, full: *const exl3.Ragged) *const exl3.Ragged {
        return if (self.mode_banks) |views| &views[layer] else full;
    }

    fn fixSpecOpaque(ctx: *anyopaque) anyerror!void {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        try self.engine.fixSpecMaps();
    }

    fn penaltyHostOpaque(ctx: *anyopaque, layer: usize, out: []f32) anyerror!bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return self.engine.cachePenaltyHost(@intCast(layer), out);
    }

    fn hasPenaltyOpaque(ctx: *anyopaque, layer: usize) bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        if (!(self.engine.cache_bias > 0) or expert_plan.shared().pick_tolerance > 0 or layer >= self.engine.layers.len) return false;
        const st = &self.engine.layers[layer];
        return st.active and !st.borrowed and st.resident_map.ctx == null and !self.engine.plan.resident;
    }

    fn tightResidencyOpaque(ctx: *anyopaque) bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return moe_mod.isTightResidency(self.engine.plan.slots_per_layer, self.engine.geometry.experts);
    }

    fn allResident(ctx: *anyopaque) callconv(.c) bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return self.engine.allResident();
    }

    fn layerResident(ctx: *anyopaque, layer: usize) callconv(.c) bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return self.engine.layerResident(@intCast(layer));
    }

    fn penaltyOpaque(ctx: *anyopaque, layer: usize) anyerror!?A {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return self.engine.cachePenalty(@intCast(layer));
    }

    fn prefetchPenaltyOpaque(ctx: *anyopaque, layer: usize, out: []f32) bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return layer < self.engine.layers.len and self.engine.prefetchPenalty(@intCast(layer), out);
    }

    pub fn canQueue(ctx: *anyopaque, layer: usize) bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        if (self.mode_banks != null or expert_plan.shared().pick_tolerance > 0 or layer >= self.engine.layers.len) return false;
        const state = &self.engine.layers[layer];
        return state.grouped != null and state.active and !state.borrowed and state.resident_map.ctx == null;
    }

    /// The chain over the slots the layer's GPU map holds for the picks, which the host checks in `settle`.
    pub fn queueOpaque(ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, local_in: A, wts: A, shared: w_mod.SharedOp, ride: ?[]const A) anyerror!w_mod.Experts.Queued {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        var spec_slots: A = .{ .ctx = null };
        var spec_host: []const i32 = &.{};
        var spec_bank: *const exl3.Ragged = undefined;
        if (plan_api.current().mode == .dry) {
            const st = &self.engine.layers[layer];
            const gl = st.grouped orelse return error.Dsv41StqLayerNotGrouped;
            if (st.spec_slots.ctx == null) return error.Dsv41StqSpecMapNotFixed;
            spec_slots = st.spec_slots;
            spec_host = st.spec_host;
            spec_bank = &gl.cache_ragged;
        } else {
            const spec = try self.engine.specGrouped(@intCast(layer)) orelse return error.Dsv41StqLayerNotGrouped;
            spec_slots = spec.slots;
            spec_host = spec.host;
            spec_bank = spec.bank;
        }
        const idx32 = try sc.astype(idx, .int32);
        // Submitted before the chain, so the host's read of the picks waits for the router only, not for the chain.
        if (ride) |r| try w_mod.submitWith(idx32, r);
        const local = if (local_in.ctx != null) local_in else try sc.take(spec_slots, idx32, 0);
        var kept: exl3.rate_groups.Kept = .{};
        errdefer kept.deinit();
        const out = try moe_mod.stqRoutedKept(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), spec_bank, x, local, wts, shared, &kept);
        return .{ .out = out, .idx = idx32, .map = spec_host, .kept = kept };
    }

    /// Reads the picks and resolves them in the cache: null when each sat in the slot `map` gave the queued chain, else
    /// the chain over the slots they now hold. The cache is touched here only, so a discarded successor never moves it.
    pub fn settleOpaque(ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, wts: A, shared: w_mod.SharedOp, map: []const i32, kept: exl3.rate_groups.Kept) anyerror!?A {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        const gpa = self.engine.allocator;
        var clock = expert_metrics.Clock.init();
        const ids = try sc_mod.hostResultI32Async(idx, @intCast(self.cfg.experts));
        const host = try self.fillPicks(gpa, ids);
        const dry = plan_api.current().mode == .dry;
        var prepared = if (dry) blk: {
            const missed = plan_api.choose(@src(), bool, false);
            if (!missed) return null;
            const may_ws = self.engine.routeMayOverflow(@intCast(layer), host.len);
            const use_ws = may_ws and plan_api.choose(@src(), bool, false);
            break :blk try self.engine.prepareDry(@intCast(layer), host, use_ws);
        } else blk: {
            if (self.engine.prefetcher) |pf| {
                self.settles +%= 1;
                if (self.settles % 4096 == 0) log.info("[expert-stream] prefetch: {d} jobs queued, {d} read {d} experts ({d} skipped, {d} stale-dropped, {d} detached, {d} fast-hit, {d} joined [{d} parked]) in {d:.1} ms, the host waited {d:.1} ms for them\n", .{ pf.jobs_queued.load(.monotonic), pf.jobs_run.load(.monotonic), pf.experts_read.load(.monotonic), pf.experts_skipped.load(.monotonic), pf.jobs_stale_dropped.load(.monotonic), pf.claims_detached_encode.load(.monotonic), pf.claims_fast_hit.load(.monotonic), pf.claims_hit_inflight.load(.monotonic), pf.claims_parked_harvest.load(.monotonic), @as(f64, @floatFromInt(pf.job_ns.load(.monotonic))) / 1e6, @as(f64, @floatFromInt(pf.host_wait_ns.load(.monotonic))) / 1e6 });
            }
            self.engine.noteRoute(@intCast(layer), false, .{ .ids_wait_ns = clock.lap() });
            if (self.engine.tryConfirmSpecHit(@intCast(layer), host, map)) return null;
            if (self.verify_active) {
                const k_top: usize = @intCast(mlx.getShape(idx)[1]);
                self.clampVerifyTailOnMiss(host, k_top, map);
                if (self.verify_exact_rows < self.verify_rows) {
                    if (self.engine.tryConfirmSpecHit(@intCast(layer), host[0 .. self.verify_exact_rows * k_top], map)) return null;
                }
            }
            const p = try self.engine.prepareHost(@intCast(layer), host);
            if (expert_cache.specMatches(map, host, p.remapped, p.workspace)) {
                var pd = p;
                pd.deinit();
                return null;
            }
            break :blk p;
        };
        defer prepared.deinit();
        errdefer _ = mlx.mlx_synchronize(sc.s);
        const rb = prepared.ragged orelse return error.Dsv41StqLayerNotGrouped;
        const slots = try self.fillSlots(gpa, prepared.remapped);
        _ = clock.lap();
        if (!dry) moe_mod.shared().spec_rebuilt_picks += host.len;
        // The picks that held keep the planes the queued chain made; only the ones that moved run again.
        const bad = try scratch(u32, &self.bad, gpa, host.len);
        var n_bad: usize = 0;
        var bounded: usize = 0;
        if (dry) {
            const want_redo = !prepared.workspace and kept.down.ctx != null and host.len > 1 and plan_api.choose(@src(), bool, true);
            n_bad = if (want_redo) host.len - 1 else host.len;
            for (bad[0..n_bad], 0..) |*b, bi| b.* = @intCast(bi);
            if (!prepared.workspace and n_bad < host.len and kept.down.ctx != null) {
                bounded = plan_api.bound(n_bad, host.len - 1);
            }
        } else {
            for (host, prepared.remapped, 0..) |expert, slot, i| {
                if (expert_cache.specPickHeld(map, expert, slot)) continue;
                bad[n_bad] = @intCast(i);
                n_bad += 1;
            }
            if (!prepared.workspace and n_bad < host.len and kept.down.ctx != null) {
                bounded = plan_api.bound(n_bad, host.len - 1);
            }
        }
        const can_redo = !prepared.workspace and n_bad < host.len and kept.down.ctx != null;
        const local = try sc.ints(slots, mlx.getShape(idx));
        if (can_redo) {
            if (try moe_mod.stqRoutedRedo(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, local, prepared.remapped, wts, shared, kept, bad[0..bounded])) |out| {
                if (!dry) {
                    moe_mod.shared().spec_redone += 1;
                    moe_mod.shared().spec_redo_picks += bounded;
                    self.engine.noteExpertCompute(@intCast(layer), clock.lap());
                }
                return out;
            }
        }
        if (!dry) moe_mod.shared().spec_redo_picks += host.len;
        const out = try moe_mod.stqRoutedNoLora(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, local, wts, shared);
        if (!dry) self.engine.noteExpertCompute(@intCast(layer), clock.lap());
        return out;
    }

    fn prefetchOpaque(ctx: *anyopaque, layer: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        self.engine.prefetch(@intCast(layer), cand, score, rows, n, m);
    }

    fn prefetchVisitOpaque(ctx: *anyopaque, visit: usize, cand: []const u16, score: []const f32, rows: usize, n: usize, m: usize) void {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        self.engine.prefetchVisit(visit, cand, score, rows, n, m);
    }

    fn canPrefetchOpaque(ctx: *anyopaque, layer: usize) bool {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return layer < self.engine.layers.len and self.engine.canPrefetch(@intCast(layer));
    }

    fn hostNsOpaque(ctx: *anyopaque) u64 {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return self.engine.fill_ns_total + self.engine.copy_ns_total;
    }

    fn applyOpaque(ctx: *anyopaque, sc: *Scope, layer: usize, x: A, idx: A, wts: A, logits: A, local: A, shared: ?w_mod.SharedOp) anyerror!A {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        return self.applyScored(sc, layer, x, idx, wts, logits, local, shared orelse return error.Dsv41StqNeedsSharedExpert);
    }

    fn slotMapOpaque(ctx: *anyopaque, layer: usize, queued: bool) A {
        const self: *StqStream = @ptrCast(@alignCast(ctx));
        if (queued) {
            if (plan_api.current().mode == .dry) {
                if (layer >= self.engine.layers.len) return .{ .ctx = null };
                const st = &self.engine.layers[layer];
                return if (st.grouped != null and st.spec_slots.ctx != null) st.spec_slots else .{ .ctx = null };
            }
            return if (self.engine.specGrouped(@intCast(layer)) catch null) |spec| spec.slots else .{ .ctx = null };
        }
        return if (self.engine.residentRoute(@intCast(layer))) |rr| rr.map else .{ .ctx = null };
    }

    /// The FP4 kernels lease banks; trellis experts never reach them.
    fn leaseOpaque(_: *anyopaque, _: *Scope, _: usize, _: A) anyerror!w_mod.Experts.Lease {
        return error.Dsv41StqExpertsHaveNoFp4Banks;
    }

    fn releaseOpaque(_: *anyopaque) void {}

    /// The routed sum plus the shared expert's `shared`, f32 `[L, dim]`.
    pub fn apply(self: *StqStream, sc: *Scope, layer: usize, x: A, idx: A, wts: A, shared: A) !A {
        return self.applyScored(sc, layer, x, idx, wts, .{ .ctx = null }, .{ .ctx = null }, .{ .array = shared });
    }

    /// `apply` with the router's `logits`, which a decode-width route's lossy pick (`expert_plan.pick_tolerance`) reads.
    pub fn applyScored(self: *StqStream, sc: *Scope, layer: usize, x: A, idx: A, wts: A, logits: A, local_in: A, shared: w_mod.SharedOp) !A {
        if (!mlx.streamIsGpu(sc.s)) return error.Dsv41StreamRequiresGpu;
        // A resident layer maps the picks to slots on the GPU: no host read, so the forward is never stalled on one.
        if (self.engine.residentRoute(@intCast(layer))) |rr| {
            const local = if (local_in.ctx != null) local_in else try sc.take(rr.map, try sc.astype(idx, .int32), 0);
            return moe_mod.stqRouted(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), self.activeBank(layer, rr.bank), x, local, wts, shared);
        }
        if (self.mode_banks != null) return error.Dsv41AdaptiveRequiresResidentStq;
        const gpa = self.engine.allocator;
        var clock = expert_metrics.Clock.init();
        const wide = @as(usize, @intCast(mlx.getShape(x)[0])) > exl3.kernels.DECODE_ROWS_MAX;
        const tolerance = expert_plan.shared().pick_tolerance;
        // The pick compares sqrt-softplus scores, the weights' own scale: log of the score is half log softplus.
        const scores: ?A = if (tolerance > 0 and !wide and logits.ctx != null)
            try sc.op1(mlx.mlx_log, try sc.op1(mlx.mlx_sqrt, try sc.op2(mlx.mlx_logaddexp, logits, try sc.f(0))))
        else
            null;
        const idx32 = try sc.astype(idx, .int32);
        // The wait for the picks is the GPU's attention of this layer; the breakdown line reports it as idswait.
        // Wide prefill chunks call `evalAll` (with `evalPoint`) so the wide host ring reclaims per-layer host asks;
        // decode widths wait only for `idx32` (and optional `scores`) so `sharedExpert` stays in flight on the GPU.
        const read_t0 = w_mod.readStart();
        const ids = if (wide) blk: {
            try sc_mod.evalAll(if (scores) |sv| &.{ idx32, sv } else &.{idx32});
            break :blk try sc_mod.hostResultI32(idx32, @intCast(self.cfg.experts));
        } else blk: {
            if (scores) |sv| {
                if (mlx.engine.isOurs(sv)) try mlx.engine.waitWritten(sv) else try mlx.check(mlx.mlx_array_eval(sv));
            }
            break :blk try sc_mod.hostResultI32Async(idx32, @intCast(self.cfg.experts));
        };
        w_mod.readDone(.picks_sync, read_t0);
        const dry = plan_api.current().mode == .dry;
        if (!dry) self.engine.noteRoute(@intCast(layer), false, .{ .ids_wait_ns = clock.lap() });
        const host = try self.fillPicks(gpa, ids);
        if (scores) |sv| {
            const svals = if (wide) try sc_mod.hostResultF32(sv) else try sc_mod.hostResultF32Async(sv);
            if (!dry) _ = try self.engine.swapGroupedMisses(@intCast(layer), host, svals, tolerance, @intCast(mlx.getShape(idx)[1]));
        }
        if (!dry and !wide and self.verify_active) {
            const k_top: usize = @intCast(mlx.getShape(idx)[1]);
            self.clampVerifyTailForLayer(layer, host, k_top);
        }
        const can_overlap = !wide and self.overlap and shared == .layer and shared.layer.expand == null and !w_mod.sharedLora(shared.layer.ly) and host.len > 1 and self.engine.canDecodeOverlap(@intCast(layer));
        if (dry and can_overlap and plan_api.choose(@src(), bool, false)) {
            var hit_prep = try self.engine.prepareDry(@intCast(layer), host, false);
            defer hit_prep.deinit();
            var miss_prep = try self.engine.prepareDry(@intCast(layer), host, true);
            defer miss_prep.deinit();
            const hit_slots = try self.fillSlots(gpa, hit_prep.remapped);
            const hit_local = try sc.ints(hit_slots, mlx.getShape(idx));
            var kept: exl3.rate_groups.Kept = .{};
            defer kept.deinit();
            _ = try moe_mod.stqRoutedKept(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), hit_prep.ragged orelse return error.Dsv41StqLayerNotGrouped, x, hit_local, wts, shared, &kept);
            const miss_slots = try self.fillSlots(gpa, miss_prep.remapped);
            const miss_local = try sc.ints(miss_slots, mlx.getShape(idx));
            const bad = try scratch(u32, &self.bad, gpa, host.len);
            const n_bad = host.len - 1;
            for (bad[0..n_bad], 0..) |*b, bi| b.* = @intCast(bi);
            const bounded = plan_api.bound(n_bad, host.len - 1);
            if (kept.down.ctx != null) {
                if (try moe_mod.stqRoutedRedo(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), miss_prep.ragged orelse return error.Dsv41StqLayerNotGrouped, x, miss_local, miss_prep.remapped, wts, shared, kept, bad[0..bounded])) |out| {
                    return out;
                }
            }
            return try moe_mod.stqRoutedNoLora(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), hit_prep.ragged orelse return error.Dsv41StqLayerNotGrouped, x, hit_local, wts, shared);
        }
        if (!dry and can_overlap) {
            if (try self.engine.beginDecodeOverlap(@intCast(layer), host)) |ov_val| {
                var ov = ov_val;
                defer ov.deinit();
                errdefer _ = mlx.mlx_synchronize(sc.s);
                const wait_before = self.engine.layers[@intCast(layer)].stats.fill_wait_ns;
                _ = clock.lap();
                // Dispatch HITs + shared_expert on `gl.cache_ragged` (`layer.slabs` has zero `fill_marks`) while
                // `FillPool` reads MISSes asynchronously into disjoint `grouped_union` slabs. Always submit the
                // open pass before `finishDecodeOverlap` touches `layer.slabs` so no unsubmitted read can collide
                // with `beginSlabs(layer.slabs, .all)`.
                const hit_slots = try self.fillSlots(gpa, ov.hitSlots());
                const hit_local = try sc.ints(hit_slots, mlx.getShape(idx));
                var kept: exl3.rate_groups.Kept = .{};
                defer kept.deinit();
                _ = try moe_mod.stqRoutedKept(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), ov.cacheBank(), x, hit_local, wts, shared, &kept);
                try mlx.engine.submit();
                var prepared = try self.engine.finishDecodeOverlap(&ov);
                defer prepared.deinit();
                const rb = prepared.ragged orelse return error.Dsv41StqLayerNotGrouped;
                if (kept.down.ctx != null) {
                    const union_slots = try self.fillSlots(gpa, prepared.remapped);
                    const union_local = try sc.ints(union_slots, mlx.getShape(idx));
                    if (try moe_mod.stqRoutedRedo(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), rb, x, union_local, prepared.remapped, wts, shared, kept, ov.missPositions())) |out| {
                        const st_now = self.engine.layers[@intCast(layer)].stats;
                        self.engine.noteExpertCompute(@intCast(layer), clock.lap() -| (st_now.fill_wait_ns - wait_before));
                        return out;
                    }
                }
                // Fallback if `stqRoutedRedo` declined: all hits and newly admitted misses are ready in `cache_ragged`.
                const cache_slots = try self.fillSlots(gpa, ov.cacheSlots());
                const cache_local = try sc.ints(cache_slots, mlx.getShape(idx));
                const out = try moe_mod.stqRoutedNoLora(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), ov.cacheBank(), x, cache_local, wts, shared);
                const st_now = self.engine.layers[@intCast(layer)].stats;
                self.engine.noteExpertCompute(@intCast(layer), clock.lap() -| (st_now.fill_wait_ns - wait_before));
                return out;
            }
        }
        const staged = wide and self.overlap and self.stage_on_engine;
        const ranged = wide and self.overlap and !self.stage_on_engine;
        if (!dry) self.mlx_order_routes += @intFromBool(staged);
        var prepared = if (dry) blk: {
            const use_ws = if (wide) (!self.engine.plan.resident) else (self.engine.routeMayOverflow(@intCast(layer), host.len) and plan_api.choose(@src(), bool, false));
            break :blk try self.engine.prepareDry(@intCast(layer), host, use_ws and !ranged);
        } else blk: {
            break :blk try if (ranged) self.engine.prepareHostStagedRanged(@intCast(layer), host) else if (staged) self.engine.prepareHostStaged(@intCast(layer), host) else if (wide) self.engine.prepareHostWide(@intCast(layer), host) else self.engine.prepareHost(@intCast(layer), host);
        };
        defer prepared.deinit();
        errdefer _ = mlx.mlx_synchronize(sc.s);
        const slots = try self.fillSlots(gpa, prepared.remapped);
        const local = try sc.ints(slots, mlx.getShape(idx));
        _ = clock.lap();
        const wait_before = self.engine.layers[@intCast(layer)].stats.fill_wait_ns;
        var early: exl3.rate_groups.EarlyPlanes = .{};
        defer early.deinit();
        const dry_gl = if (dry) (self.engine.layers[layer].grouped orelse return error.Dsv41StqLayerNotGrouped) else null;
        const DryBankKind = enum { cache, @"union", split };
        const dry_bank_kind: DryBankKind = if (dry and ranged) blk: {
            if (!self.engine.plan.resident and dry_gl.?.union_ragged.count == dry_gl.?.cache_ragged.count) {
                break :blk plan_api.choose(@src(), DryBankKind, .cache);
            }
            break :blk .cache;
        } else .cache;
        // The caller evaluates the sum before a later layer can refill the union: the next layer's picks read it.
        const Reads = struct {
            engine: *stream.Engine,
            prepared: *stream.Prepared,
            stall_ns: u64,
            held: *u64,
            s: mlx.mlx_stream,
            dry_cache: ?*const exl3.Ragged,
            dry_union: ?*const exl3.Ragged,
            dry_kind: DryBankKind,
            dry_split: ?exl3.Ragged = null,
            fn deinit(r: *@This()) void {
                if (r.dry_split) |*sb| sb.deinit();
            }
            fn scales(ctx_: *anyopaque) anyerror!*const exl3.Ragged {
                const r: *@This() = @ptrCast(@alignCast(ctx_));
                try mlx.engine.submit();
                if (r.dry_cache) |cache_rb| {
                    return switch (r.dry_kind) {
                        .cache => cache_rb,
                        .@"union" => r.dry_union.?,
                        .split => blk: {
                            if (r.dry_split == null) {
                                const union_rb = r.dry_union.?;
                                var overflow_buf: [stream.quant.rate_group_limit]u32 = @splat(0);
                                const count = cache_rb.count;
                                const overflow = drySplitOverflow(
                                    union_rb.experts_of[0..count],
                                    cache_rb.experts_of[0..count],
                                    exl3.rate_groups.PREFILL_MAX_EXPERTS,
                                    &overflow_buf,
                                );
                                // Build lazily on `sc.s` after `submit()` to match live `Engine.stageBank` order and stream.
                                r.dry_split = try exl3.Ragged.initSplit(r.s, cache_rb, union_rb, overflow);
                            }
                            break :blk &r.dry_split.?;
                        },
                    };
                }
                r.held.* += mlx.engine.openDispatches();
                try r.engine.stageScales(r.prepared);
                return r.engine.stageBank(r.prepared);
            }
            fn group(ctx_: *anyopaque, g: usize) anyerror!void {
                const r: *@This() = @ptrCast(@alignCast(ctx_));
                if (g > 0 and r.stall_ns != 0) _ = std.c.nanosleep(&.{ .sec = 0, .nsec = @intCast(r.stall_ns) }, null);
                try mlx.engine.submit();
                if (r.dry_cache != null) return;
                r.held.* += mlx.engine.openDispatches();
                try r.engine.stageGroup(r.prepared, g);
            }
            fn scalesCb(ctx_: *anyopaque) exl3.rate_groups.CallbackResult(*const exl3.Ragged) {
                return .from(scales(ctx_));
            }
            fn groupCb(ctx_: *anyopaque, g: usize) exl3.rate_groups.CallbackResult(void) {
                return .from(group(ctx_, g));
            }
        };
        var reads = Reads{
            .engine = self.engine,
            .prepared = &prepared,
            .stall_ns = self.stall_ns,
            .held = &self.held_at_read,
            .s = sc.s,
            .dry_cache = if (dry and ranged) &dry_gl.?.cache_ragged else null,
            .dry_union = if (dry and ranged) &dry_gl.?.union_ragged else null,
            .dry_kind = dry_bank_kind,
        };
        defer reads.deinit();
        const staged_bank: ?*const exl3.Ragged = if (!ranged)
            prepared.ragged orelse (if (staged and !dry) try self.engine.stageBank(&prepared) else return error.Dsv41StqLayerNotGrouped)
        else
            null;
        const out = if (ranged)
            try moe_mod.stqRoutedStaged(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), x, local, wts, shared, .{ .ctx = &reads, .scales = Reads.scalesCb, .group = Reads.groupCb })
        else
            try moe_mod.stqRoutedEarly(sc, self.cfg.expert_dec.?, @intFromFloat(self.cfg.swiglu_limit), staged_bank.?, x, local, wts, shared, if (staged) &early else null, null);
        if (ranged and !dry) try self.engine.stageEnd(&prepared);
        if (staged and !dry) {
            const Start = struct {
                early: *const exl3.rate_groups.EarlyPlanes,
                rb: *const exl3.Ragged,
                stall_ns: u64,
                fn ready(ctx_: *anyopaque, group: usize) anyerror!void {
                    const st: *@This() = @ptrCast(@alignCast(ctx_));
                    try st.early.start(st.rb, group);
                    if (st.stall_ns != 0) _ = std.c.nanosleep(&.{ .sec = 0, .nsec = @intCast(st.stall_ns) }, null);
                }
            };
            var start = Start{ .early = &early, .rb = staged_bank orelse prepared.ragged orelse return error.Dsv41StqLayerNotGrouped, .stall_ns = self.stall_ns };
            try self.engine.fillStaged(&prepared, &start, Start.ready);
        }
        // The staged fill and any hosted decode ticks run inside this span; `fill_wait_ns` records the exact
        // inference-thread wall time spent waiting on fills (including any overlapped or overshooting hosted ticks).
        if (!dry) {
            const st_now = self.engine.layers[@intCast(layer)].stats;
            self.engine.noteExpertCompute(@intCast(layer), clock.lap() -| (st_now.fill_wait_ns - wait_before));
        }
        return out;
    }
};
