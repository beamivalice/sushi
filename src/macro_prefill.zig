//! Shared Cooler core for layer-major macro-streamed prefill across architectures (`qwen4`,
//! `dsv41`, `hy4flash`, `mistral5`).
//!
//! Imports ONLY tensor/plan/pool_class/fixed_ring/billing/trunk_types/tp_types/log leaves —
//! never `scheduler*`, `arch/*`, `prefix_cache*`, `kv_disk*`, `expert_stream.zig`, or any
//! `src/<arch>/` — so every arch compilation unit can share it directly under `-Dunits=true`.
const std = @import("std");
pub const math = @import("macro_prefill_math.zig");
const mlx = @import("tensor.zig");
const mlx_pages = @import("tensor_pages.zig");
const core = @import("tensor/core.zig");
const pool_class = @import("tensor/pool_class.zig");
const fixed_ring = @import("tensor/plan/fixed_ring.zig");
const plan_api = @import("tensor/plan/plan_api.zig");
const bills_machine = @import("billing/machine.zig");
const bills_policy = @import("billing/policy.zig");
const ModelConfig = @import("model.zig").ModelConfig;
const trunk_types = @import("trunk_types.zig");
const tp = @import("tp_types.zig");

pub const ChunkSpan = math.ChunkSpan;
pub const ForwardCtx = trunk_types.ForwardCtx;
pub const MacroCapture = trunk_types.MacroCapture;
pub const Arr = mlx.mlx_array;
pub const none: Arr = .{ .ctx = null };

/// Rounds `raw_bytes` up to Cooler's exact pool size class (`pool_class.poolBytes`), saturating on overflow.
pub fn poolBytes(raw_bytes: u64) u64 {
    if (raw_bytes == 0) return 0;
    const clamped: usize = @intCast(@min(raw_bytes, std.math.maxInt(usize)));
    return pool_class.poolBytes(clamped);
}

pub const HeadroomOpts = struct {
    /// Additional unbilled host bytes deducted from `static_ledger` room directly.
    unbilled_host_bytes: u64 = 0,
    /// Optional live host cache bytes (e.g. Engram `RowCache` + `ScaleBuf`) reconciled against
    /// `snap.of(.host)` and `stamped_host_bytes` on static-ledger loads.
    live_host_bytes: u64 = 0,
    stamped_host_bytes: ?u64 = null,
    /// Scratch reserve deducted from live headroom on off-ledger loads (`static_ledger == null`).
    offledger_scratch_reserve: u64 = 0,
};

pub const Headroom = struct {
    avail: u64,
    ceiling: u64,
    ledger_room: ?u64,
    billed_host_line: u64,
    unbilled_host_bytes: u64,
};

/// Pure-CPU headroom calculation reconciling `live_avail` and `ceiling_in` against either
/// `cfg.static_ledger` (minus unbilled host bytes) or `opts.offledger_scratch_reserve`.
pub fn availHeadroomFor(cfg: *const ModelConfig, live_avail: u64, ceiling_in: u64, opts: HeadroomOpts) Headroom {
    var ceiling = ceiling_in;
    var ledger_room: ?u64 = null;
    var billed_host: u64 = 0;
    if (cfg.static_ledger) |l| {
        const snap = l.snapshot();
        if (snap.budget > 0) {
            ledger_room = snap.budget -| snap.committed;
            billed_host = snap.of(.host);
            if (ceiling == 0) ceiling = snap.budget;
        }
    }
    const unbilled = opts.unbilled_host_bytes +| math.unbilledHostBytes(opts.live_host_bytes, billed_host, opts.stamped_host_bytes);
    const avail = math.availWithLedger(live_avail, ledger_room, unbilled, opts.offledger_scratch_reserve);
    return .{
        .avail = avail,
        .ceiling = ceiling,
        .ledger_room = ledger_room,
        .billed_host_line = billed_host,
        .unbilled_host_bytes = unbilled,
    };
}

/// Computes live memory headroom and ceiling for macro prefill sizing across both static-ledger
/// loads (bounding against `(budget - committed) - unbilled_host_bytes`) and off-ledger loads
/// (deducting `offledger_scratch_reserve`).
pub fn availHeadroom(cfg: *const ModelConfig, opts: HeadroomOpts) Headroom {
    return availHeadroomFor(
        cfg,
        bills_policy.headroomNow(cfg, 0).bound(),
        bills_machine.ceilingNow().working_set,
        opts,
    );
}

/// RAII scope saving/restoring `ctx.ahead_ids` and `ctx.ahead_ids_warmed` on every exit and
/// rolling back `ctx.moe_seq_offset.*` on error unless `commit` was called.
pub const AheadScope = struct {
    ctx: *ForwardCtx,
    saved_offset: usize,
    saved_ahead: []const i32,
    saved_ahead_warmed: bool,
    committed: bool = false,

    pub fn begin(ctx: *ForwardCtx) AheadScope {
        return .{
            .ctx = ctx,
            .saved_offset = ctx.moe_seq_offset.*,
            .saved_ahead = ctx.ahead_ids,
            .saved_ahead_warmed = ctx.ahead_ids_warmed,
        };
    }

    pub fn setSubchunk(self: *AheadScope, abs_offset: usize, ahead_ids: []const i32) void {
        self.ctx.moe_seq_offset.* = abs_offset;
        self.ctx.ahead_ids = ahead_ids;
        self.ctx.ahead_ids_warmed = false;
    }

    pub fn commit(self: *AheadScope, final_offset: usize) void {
        self.ctx.moe_seq_offset.* = final_offset;
        self.committed = true;
    }

    pub fn end(self: *AheadScope) void {
        self.ctx.ahead_ids = self.saved_ahead;
        self.ctx.ahead_ids_warmed = self.saved_ahead_warmed;
        if (!self.committed) self.ctx.moe_seq_offset.* = self.saved_offset;
    }
};

/// Zero-copy view of the leading elements of a flat `[cap, 1]` ring buffer owner reshaped to `shape`.
pub fn viewFixed(owner: Arr, shape: []const c_int, s: mlx.mlx_stream) !Arr {
    if (owner.ctx == null) return error.TensorShape;
    var n: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.TensorShape;
        n = std.math.mul(usize, n, @intCast(d)) catch return error.TensorShape;
    }
    const osh = mlx.getShape(owner);
    if (osh.len != 2 or osh[1] != 1 or osh[0] < 0 or n > @as(usize, @intCast(osh[0]))) return error.TensorShape;
    const head = blk: {
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_slice(&h, owner, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(n), 1 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        break :blk h;
    };
    if (shape.len == 2 and shape[1] == 1) return head;
    defer _ = mlx.mlx_array_free(head);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, head, shape.ptr, shape.len, s));
    return out;
}

/// Pre-allocated external `[cap, 1]` ring buffer backed by `tensor_pages.ringBuffer` and
/// `fixed_ring.storeFixed`, suitable for cross-layer ping-pong hidden/routing state.
pub const RingBuf = struct {
    owner: ?Arr = null,

    pub fn alloc(n: usize, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !RingBuf {
        if (n == 0 or n > std.math.maxInt(c_int)) return error.TensorShape;
        return .{ .owner = (try mlx_pages.ringBuffer(&.{ @intCast(n), 1 }, dt, s)).array };
    }

    pub fn deinit(self: *RingBuf) void {
        fixed_ring.freeOne(&self.owner);
    }

    pub fn store(self: *RingBuf, value: Arr, s: mlx.mlx_stream) !Arr {
        const n = mlx.mlx_array_size(value);
        if (n == 0 or n > std.math.maxInt(c_int)) return error.TensorShape;
        return fixed_ring.storeFixed(&self.owner, value, @intCast(n), s);
    }

    pub fn view(self: *const RingBuf, shape: []const c_int, s: mlx.mlx_stream) !Arr {
        const b = self.owner orelse return error.TensorShape;
        return viewFixed(b, shape, s);
    }

    pub fn swap(self: *RingBuf, other: *RingBuf) void {
        std.mem.swap(?Arr, &self.owner, &other.owner);
    }
};

/// Dry-warms `fixed_ring.storeFixed` Metal pipelines for each dtype in `dtypes` under Cooler D97
/// before the pipeline cache seals (zero GPU execution when invoked inside `plan.DryMakesGuard`).
pub fn warmStoreFixedOps(s: mlx.mlx_stream, dtypes: []const mlx.mlx_dtype) !void {
    for (dtypes) |dt| {
        var buf = try RingBuf.alloc(4, dt, s);
        defer buf.deinit();
        var z = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z);
        try mlx.check(mlx.mlx_zeros(&z, &[_]c_int{ 1, 2, 2 }, 3, dt, s));
        const kept = try buf.store(z, s);
        defer _ = mlx.mlx_array_free(kept);
    }
}

/// Frees every non-null handle in `arrs` and resets each slot to `none`.
pub fn freeArrays(arrs: []Arr) void {
    for (arrs) |*a| {
        if (a.ctx != null) _ = mlx.mlx_array_free(a.*);
        a.* = none;
    }
}

/// LIFO Cooler pool trim policy registered BEFORE `Hooks.beginGroup` allocates external ring buffers.
pub const PoolTrimPolicy = enum {
    /// Static-ledger D97 arches (`qwen4`, `hy4flash`): `defer core.trim()` releases every freed ring.
    trim_all,
    /// Off-ledger arches (`mistral5`): `defer core.trimFreeAbove(mlx.engine.offledgerPoolKeepBytes())`
    /// evicts multi-GB freed rings promptly without thrashing reusable warm scratch to 0 B.
    trim_offledger,
    /// Caller/mock tests manage pool trimming externally (zero GPU/Metal pool calls).
    none,
};

pub const DriverConfig = struct {
    max_chunks: usize,
    headroom_margin: u64 = 256 << 20,
    /// LIFO Cooler pool trim executed after `Hooks.endGroup` frees external ring buffers (both on
    /// normal completion and on partial-allocation / mid-layer error unwind).
    pool_trim: PoolTrimPolicy = .trim_all,
};

/// Comptime layer-major macro prefill driver parameterized over arch-specific `Hooks`.
///
/// Required `Hooks` declarations:
/// - `pub const config: DriverConfig`
/// - `pub const Model: type`
/// - `pub const GroupState: type`
/// - `pub const LayerPrep: type` (must declare `pub fn deinit(*LayerPrep) void`)
/// - `pub fn beginGroup(model: Model, ctx: *ForwardCtx, ids: []const i32, spans: []const ChunkSpan, width: usize) !GroupState`
/// - `pub fn endGroup(state: *GroupState) void`
/// - `pub fn layerCount(state: *const GroupState) usize`
/// - `pub fn preExperts(state: *GroupState, li: usize, k: usize, span: ChunkSpan) !void`
/// - `pub fn prepareLayerExperts(state: *GroupState, li: usize) !LayerPrep`
/// - `pub fn postExperts(state: *GroupState, li: usize, k: usize, span: ChunkSpan, prep: *LayerPrep) !void`
/// - `pub fn finishGroup(state: *GroupState, capture: ?*MacroCapture) !void`
///
/// Optional `Hooks` declarations:
/// - `pub fn beginLayer(state: *GroupState, li: usize) !void`
/// - `pub fn cancelLayer(state: *GroupState, li: usize) void` (called on error after `beginLayer` succeeds)
/// - `pub fn finishLayer(state: *GroupState, li: usize) void | !void`
pub fn MacroPrefill(comptime Hooks: type) type {
    const cfg: DriverConfig = Hooks.config;
    comptime {
        if (cfg.max_chunks < 2) @compileError("MacroPrefill: Hooks.config.max_chunks must be >= 2");
    }
    return struct {
        pub const max_chunks: usize = cfg.max_chunks;
        pub const headroom_margin: u64 = cfg.headroom_margin;

        pub fn run(model: Hooks.Model, ctx: *ForwardCtx, ids: []const i32, width: usize) !void {
            if (plan_api.current().mode != .off or tp.on()) return error.TensorUnsupported;
            var span_buf: [cfg.max_chunks]ChunkSpan = undefined;
            const base_abs = if (ctx.macro_capture) |cap| cap.base else ctx.moe_seq_offset.*;
            const point_grid = if (ctx.macro_capture) |cap| cap.point_grid else 0;
            const spans = math.partitionChunks(ids.len, width, base_abs, point_grid, cfg.max_chunks, &span_buf) catch return error.TensorShape;
            if (spans.len < 2) return error.TensorShape;

            var ahead = AheadScope.begin(ctx);
            defer ahead.end();

            // Registered BEFORE `beginGroup` allocates external ring buffers so LIFO cleanup frees
            // every ring buffer before trimming Cooler's pool (static-ledger or off-ledger keep cap).
            defer switch (comptime cfg.pool_trim) {
                .trim_all => core.trim(),
                .trim_offledger => core.trimFreeAbove(mlx.engine.offledgerPoolKeepBytes()),
                .none => {},
            };

            var state = try Hooks.beginGroup(model, ctx, ids, spans, width);
            defer Hooks.endGroup(&state);

            const n_layers = Hooks.layerCount(&state);
            for (0..n_layers) |li| {
                if (comptime @hasDecl(Hooks, "beginLayer")) {
                    try Hooks.beginLayer(&state, li);
                }
                var layer_finished = false;
                errdefer if (comptime @hasDecl(Hooks, "cancelLayer")) {
                    if (!layer_finished) Hooks.cancelLayer(&state, li);
                };

                for (spans, 0..) |span, k| {
                    ahead.setSubchunk(
                        ahead.saved_offset + span.off,
                        math.subchunkAheadIds(ids, spans, k, ahead.saved_ahead, width),
                    );
                    try Hooks.preExperts(&state, li, k, span);
                }

                {
                    var prep = try Hooks.prepareLayerExperts(&state, li);
                    defer prep.deinit();

                    for (spans, 0..) |span, k| {
                        try Hooks.postExperts(&state, li, k, span, &prep);
                    }
                }

                layer_finished = true;
                if (comptime @hasDecl(Hooks, "finishLayer")) {
                    const Ret = @typeInfo(@TypeOf(Hooks.finishLayer)).@"fn".return_type.?;
                    if (comptime @typeInfo(Ret) == .error_union) {
                        try Hooks.finishLayer(&state, li);
                    } else {
                        Hooks.finishLayer(&state, li);
                    }
                }
            }

            try Hooks.finishGroup(&state, ctx.macro_capture);
            ahead.commit(ahead.saved_offset + ids.len);
        }
    };
}

// ── Pure-CPU Host Tests ────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const expectError = @import("test_expect.zig").expectError;

test "macro_prefill: poolBytes rounds up to Cooler size classes and AheadScope rolls back on error" {
    try testing.expectEqual(@as(u64, 0), poolBytes(0));
    try testing.expect(poolBytes(1024) >= 1024);
    try testing.expect(poolBytes(2048 * 2 * 2560 * 4) >= 2048 * 2 * 2560 * 4);

    var cache: trunk_types.KVCache = undefined;
    var offset: usize = 512;
    const orig_ahead = [_]i32{ 7, 8, 9 };
    const sub_ahead = [_]i32{ 1, 2 };
    var ctx: ForwardCtx = .{
        .cache = &cache,
        .moe_seq_offset = &offset,
        .ssm_entries = null,
        .capture_hidden = null,
        .vision_embeddings = null,
        .ahead_ids = &orig_ahead,
        .ahead_ids_warmed = true,
    };

    // Uncommitted scope restores offset, ahead_ids, and ahead_ids_warmed.
    {
        var sc = AheadScope.begin(&ctx);
        defer sc.end();
        sc.setSubchunk(1024, &sub_ahead);
        try testing.expectEqual(@as(usize, 1024), offset);
        try testing.expectEqualSlices(i32, &sub_ahead, ctx.ahead_ids);
        try testing.expect(!ctx.ahead_ids_warmed);
    }
    try testing.expectEqual(@as(usize, 512), offset);
    try testing.expectEqualSlices(i32, &orig_ahead, ctx.ahead_ids);
    try testing.expect(ctx.ahead_ids_warmed);

    // Committed scope keeps final offset while still restoring ahead_ids and ahead_ids_warmed.
    {
        var sc = AheadScope.begin(&ctx);
        defer sc.end();
        sc.setSubchunk(1536, &sub_ahead);
        sc.commit(2048);
    }
    try testing.expectEqual(@as(usize, 2048), offset);
    try testing.expectEqualSlices(i32, &orig_ahead, ctx.ahead_ids);
    try testing.expect(ctx.ahead_ids_warmed);
}

test "macro_prefill: availHeadroomFor reconciles static_ledger unbilled host bytes and offledger reserve" {
    const ledger_mod = @import("billing/ledger.zig");
    const gib: u64 = 1 << 30;
    var cfg: ModelConfig = .{ .model_type = "test" };

    // Off-ledger: deducts offledger_scratch_reserve saturating at 0.
    const off_zero = availHeadroomFor(&cfg, 3 * gib, 8 * gib, .{ .offledger_scratch_reserve = 0 });
    const off_res = availHeadroomFor(&cfg, 3 * gib, 8 * gib, .{ .offledger_scratch_reserve = 512 << 20 });
    const off_huge = availHeadroomFor(&cfg, 3 * gib, 8 * gib, .{ .offledger_scratch_reserve = std.math.maxInt(u64) });
    try testing.expectEqual(@as(?u64, null), off_zero.ledger_room);
    try testing.expectEqual(@as(u64, 3 * gib), off_zero.avail);
    try testing.expectEqual(@as(u64, (3 * gib) - (512 << 20)), off_res.avail);
    try testing.expectEqual(@as(u64, 0), off_huge.avail);

    // Static ledger: caps avail at min(live_avail, (budget - committed) - unbilled_host_bytes).
    var ledger: ledger_mod.Ledger = .{};
    ledger.setBudget(4 * gib);
    try ledger.reserve(.weights, 1536 << 20, null);
    try ledger.reserve(.host, 512 << 20, null);
    cfg.static_ledger = &ledger;

    const hr = availHeadroomFor(&cfg, 3 * gib, 0, .{
        .live_host_bytes = 768 << 20,
        .stamped_host_bytes = 512 << 20,
    });
    try testing.expectEqual(@as(?u64, 2 * gib), hr.ledger_room);
    try testing.expectEqual(@as(u64, 512 << 20), hr.billed_host_line);
    try testing.expectEqual(@as(u64, 256 << 20), hr.unbilled_host_bytes);
    try testing.expectEqual(@as(u64, (2 * gib) - (256 << 20)), hr.avail);
    try testing.expectEqual(@as(u64, 4 * gib), hr.ceiling);
}

test "macro_prefill: MacroPrefill driver enforces phase order, ahead_ids chaining, and error rollback" {
    const Trace = struct {
        events: [64]u16 = @splat(0),
        n_events: usize = 0,
        fail_layer: ?usize = null,
        fail_k: ?usize = null,
        canceled_layers: usize = 0,
        prep_deinits: usize = 0,
        ended_group: bool = false,
        finished_group: bool = false,
        seen_ahead_lens: [8]usize = @splat(0),
        n_seen_ahead: usize = 0,

        fn push(self: *@This(), code: u16) void {
            self.events[self.n_events] = code;
            self.n_events += 1;
        }
    };

    const MockHooks = struct {
        pub const config: DriverConfig = .{
            .max_chunks = 4,
            .pool_trim = .none,
        };
        pub const Model = *Trace;
        pub const LayerPrep = struct {
            trace: *Trace,
            layer: usize,
            pub fn deinit(self: *@This()) void {
                self.trace.prep_deinits += 1;
                self.trace.push(@intCast(400 + self.layer));
            }
        };
        pub const GroupState = struct {
            trace: *Trace,
            ctx: *ForwardCtx,
        };

        pub fn beginGroup(model: Model, ctx: *ForwardCtx, _: []const i32, _: []const ChunkSpan, _: usize) !GroupState {
            model.push(10);
            return .{ .trace = model, .ctx = ctx };
        }
        pub fn endGroup(state: *GroupState) void {
            state.trace.ended_group = true;
            state.trace.push(90);
        }
        pub fn layerCount(_: *const GroupState) usize {
            return 2;
        }
        pub fn beginLayer(state: *GroupState, li: usize) !void {
            state.trace.push(@intCast(100 + li));
        }
        pub fn cancelLayer(state: *GroupState, li: usize) void {
            state.trace.canceled_layers += 1;
            state.trace.push(@intCast(900 + li));
        }
        pub fn preExperts(state: *GroupState, li: usize, k: usize, _: ChunkSpan) !void {
            if (state.trace.n_seen_ahead < state.trace.seen_ahead_lens.len) {
                state.trace.seen_ahead_lens[state.trace.n_seen_ahead] = state.ctx.ahead_ids.len;
                state.trace.n_seen_ahead += 1;
            }
            if (state.trace.fail_layer == li and state.trace.fail_k == k) return error.OutOfMemory;
            state.trace.push(@intCast(200 + li * 10 + k));
        }
        pub fn prepareLayerExperts(state: *GroupState, li: usize) !LayerPrep {
            state.trace.push(@intCast(300 + li));
            return .{ .trace = state.trace, .layer = li };
        }
        pub fn postExperts(state: *GroupState, li: usize, k: usize, _: ChunkSpan, _: *LayerPrep) !void {
            state.trace.push(@intCast(500 + li * 10 + k));
        }
        pub fn finishLayer(state: *GroupState, li: usize) void {
            state.trace.push(@intCast(600 + li));
        }
        pub fn finishGroup(state: *GroupState, _: ?*MacroCapture) !void {
            state.trace.finished_group = true;
            state.trace.push(80);
        }
    };

    const Driver = MacroPrefill(MockHooks);
    var cache: trunk_types.KVCache = undefined;
    const ids = [_]i32{ 1, 2, 3, 4, 5 }; // width=2 -> 3 chunks (2, 2, 1)
    const next_ahead = [_]i32{ 10, 11, 12, 13 };

    // 1. Happy path: 2 layers x 3 chunks -> exact Phase-A -> prepare -> Phase-B -> deinit -> finishLayer ordering.
    {
        var trace: Trace = .{};
        var offset: usize = 100;
        var ctx: ForwardCtx = .{
            .cache = &cache,
            .moe_seq_offset = &offset,
            .ssm_entries = null,
            .capture_hidden = null,
            .vision_embeddings = null,
            .ahead_ids = &next_ahead,
            .ahead_ids_warmed = true,
        };
        try Driver.run(&trace, &ctx, &ids, 2);
        try testing.expect(trace.ended_group);
        try testing.expect(trace.finished_group);
        try testing.expectEqual(@as(usize, 0), trace.canceled_layers);
        try testing.expectEqual(@as(usize, 2), trace.prep_deinits);
        try testing.expectEqual(@as(usize, 105), offset);
        try testing.expectEqualSlices(i32, &next_ahead, ctx.ahead_ids);
        try testing.expect(ctx.ahead_ids_warmed);
        // Sub-chunk ahead lens per layer: k=0 -> chunk 1 (2), k=1 -> chunk 2 (1), k=2 -> next_ahead capped to width (2).
        try testing.expectEqualSlices(usize, &.{ 2, 1, 2, 2, 1, 2 }, trace.seen_ahead_lens[0..trace.n_seen_ahead]);
        const expected = [_]u16{
            10,
            100,
            200,
            201,
            202,
            300,
            500,
            501,
            502,
            400,
            600,
            101,
            210,
            211,
            212,
            301,
            510,
            511,
            512,
            401,
            601,
            80,
            90,
        };
        try testing.expectEqualSlices(u16, &expected, trace.events[0..trace.n_events]);
    }

    // 2. Mid-layer failure: cancelLayer fires, endGroup runs, offset & ahead_ids roll back cleanly.
    {
        var trace: Trace = .{ .fail_layer = 1, .fail_k = 1 };
        var offset: usize = 100;
        var ctx: ForwardCtx = .{
            .cache = &cache,
            .moe_seq_offset = &offset,
            .ssm_entries = null,
            .capture_hidden = null,
            .vision_embeddings = null,
            .ahead_ids = &next_ahead,
            .ahead_ids_warmed = true,
        };
        try expectError(error.OutOfMemory, Driver.run(&trace, &ctx, &ids, 2));
        try testing.expect(trace.ended_group);
        try testing.expect(!trace.finished_group);
        try testing.expectEqual(@as(usize, 1), trace.canceled_layers);
        try testing.expectEqual(@as(usize, 1), trace.prep_deinits);
        try testing.expectEqual(@as(usize, 100), offset);
        try testing.expectEqualSlices(i32, &next_ahead, ctx.ahead_ids);
        try testing.expect(ctx.ahead_ids_warmed);
    }

    // 3. Rejects single-chunk or oversized-chunk input cleanly.
    {
        var trace: Trace = .{};
        var offset: usize = 0;
        var ctx: ForwardCtx = .{
            .cache = &cache,
            .moe_seq_offset = &offset,
            .ssm_entries = null,
            .capture_hidden = null,
            .vision_embeddings = null,
        };
        try expectError(error.TensorShape, Driver.run(&trace, &ctx, ids[0..2], 2));
        const too_many = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        try expectError(error.TensorShape, Driver.run(&trace, &ctx, &too_many, 2));
    }
}

test "macro_prefill: offledger trim policy, fallible finishLayer, and RingBuf bounds guards" {
    // RingBuf rejects zero or > c_int overflow lengths cleanly without touching Metal.
    const dummy_stream: mlx.mlx_stream = .{ .ctx = null };
    try expectError(error.TensorShape, RingBuf.alloc(0, .bfloat16, dummy_stream));
    try expectError(error.TensorShape, RingBuf.alloc(@as(usize, std.math.maxInt(c_int)) + 1, .bfloat16, dummy_stream));

    const State = struct {
        fail_finish_layer: ?usize = null,
        ended: bool = false,
        canceled: usize = 0,
        finished_layers: usize = 0,
    };
    const OffledgerHooks = struct {
        pub const config: DriverConfig = .{
            .max_chunks = 4,
            .pool_trim = .trim_offledger,
        };
        pub const Model = *State;
        pub const GroupState = struct { st: *State };
        pub const LayerPrep = struct {
            pub fn deinit(_: *@This()) void {}
        };
        pub fn beginGroup(model: Model, _: *ForwardCtx, _: []const i32, _: []const ChunkSpan, _: usize) !GroupState {
            return .{ .st = model };
        }
        pub fn endGroup(g: *GroupState) void {
            g.st.ended = true;
        }
        pub fn layerCount(_: *const GroupState) usize {
            return 2;
        }
        pub fn cancelLayer(g: *GroupState, _: usize) void {
            g.st.canceled += 1;
        }
        pub fn preExperts(_: *GroupState, _: usize, _: usize, _: ChunkSpan) !void {}
        pub fn prepareLayerExperts(_: *GroupState, _: usize) !LayerPrep {
            return .{};
        }
        pub fn postExperts(_: *GroupState, _: usize, _: usize, _: ChunkSpan, _: *LayerPrep) !void {}
        pub fn finishLayer(g: *GroupState, li: usize) !void {
            if (g.st.fail_finish_layer == li) return error.OutOfMemory;
            g.st.finished_layers += 1;
        }
        pub fn finishGroup(_: *GroupState, _: ?*MacroCapture) !void {}
    };

    const OffDriver = MacroPrefill(OffledgerHooks);
    var cache: trunk_types.KVCache = undefined;
    const ids = [_]i32{ 1, 2, 3, 4 };

    // Happy path with `.trim_offledger` runs cleanly on CPU-only host without Metal init.
    {
        var st: State = .{};
        var offset: usize = 10;
        var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        try OffDriver.run(&st, &ctx, &ids, 2);
        try testing.expect(st.ended);
        try testing.expectEqual(@as(usize, 0), st.canceled);
        try testing.expectEqual(@as(usize, 2), st.finished_layers);
        try testing.expectEqual(@as(usize, 14), offset);
    }

    // Failure in fallible `finishLayer` unwinds `endGroup`, trims off-ledger safely, rolls back offset,
    // and does NOT double-fire `cancelLayer` after `prep.deinit()` already completed.
    {
        var st: State = .{ .fail_finish_layer = 1 };
        var offset: usize = 10;
        var ctx: ForwardCtx = .{ .cache = &cache, .moe_seq_offset = &offset, .ssm_entries = null, .capture_hidden = null, .vision_embeddings = null };
        try expectError(error.OutOfMemory, OffDriver.run(&st, &ctx, &ids, 2));
        try testing.expect(st.ended);
        try testing.expectEqual(@as(usize, 0), st.canceled);
        try testing.expectEqual(@as(usize, 1), st.finished_layers);
        try testing.expectEqual(@as(usize, 10), offset);
    }
}
