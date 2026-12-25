//! Tests for `dsv41_stream.zig` (split out so `dsv41_stream.zig` stays free of test-only upward imports).
const std = @import("std");
const arch_config = @import("../arch/config.zig");
const dsv41_state = @import("dsv41_state.zig");
const mlx = @import("../tensor.zig");
const expert_plan = @import("../expert_plan.zig");
const stream = @import("../expert_stream_types.zig");
const expert_cache = @import("../expert_stream/cache.zig");
const cfg_mod = @import("dsv41_config.zig");
const model = @import("dsv41_model.zig");
const w_mod = @import("dsv41_weights.zig");
const moe_mod = @import("dsv41_moe.zig");
const fwd_mod = @import("dsv41_forward.zig");
const warm_mod = @import("dsv41_warm.zig");
const model_test = @import("dsv41_model_test.zig");
const sc_mod = @import("dsv41_scope.zig");
const dsv41_stream = @import("dsv41_stream.zig");

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const Config = cfg_mod.Config;
const exl3 = @import("sushi_trellis");
const expert_usage = @import("../expert_usage.zig");
const PrefetchCredit = @import("../prefetch_plan.zig").PrefetchCredit;
const expectError = @import("../test_expect.zig").expectError;
const geometry = dsv41_stream.geometry;
const expertBytes = dsv41_stream.expertBytes;
const Stream = dsv41_stream.Stream;
const scratch = dsv41_stream.scratch;
const drySplitOverflow = dsv41_stream.drySplitOverflow;
const StqStream = dsv41_stream.StqStream;
const testing = std.testing;

test "dsv41 stream: slab-gathered experts give the resident experts' logits, with a cache that holds every expert and one that does not (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try model_test.fixtureDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);

    const opts = w_mod.Opts{ .act = .float32, .qat = true };
    const resident = try model_test.tinyModel(dir, opts, s);
    defer resident.deinit();
    const want_logits = try model.extendSpan(resident, ids, .all, 64);
    defer _ = mlx.mlx_array_free(want_logits);
    const want = try model_test.hostRows(&sc, want_logits);
    defer testing.allocator.free(want);

    const per_expert = try expertBytes(&resident.cfg);
    const streamed = try model_test.tinyModel(dir, .{ .act = .float32, .qat = true, .experts = false }, s);
    defer streamed.deinit();
    for ([_]u64{ 8, 3 }) |slots| {
        var engine = try stream.Engine.initWithOptions(testing.allocator, dir, geometry(&resident.cfg), slots * resident.cfg.layers * per_expert, s, .{
            .layout = .mxfp4_w123,
            .io_workers = 2,
            .bounce_size = 1 << 20,
        });
        defer engine.deinit();
        model.resetState(streamed);
        var st = Stream{ .engine = &engine, .cfg = &streamed.cfg, .act = .float32 };
        streamed.experts = .{ .hook = st.hook() };
        const logits = try model.extendSpan(streamed, ids, .all, 64);
        defer _ = mlx.mlx_array_free(logits);
        const got = try model_test.hostRows(&sc, logits);
        defer testing.allocator.free(got);
        try testing.expectEqual(want.len, got.len);
        for (want, got) |a, b| try testing.expectEqual(a, b);
    }
}

test "dsv41 stream: decode steps through the fused kernels over leased slabs give the resident banks' logits bit for bit (DSV41_TINY)" {
    try mlx.requireGpu();
    const dir = try model_test.fixtureDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const resident = try model_test.tinyModel(dir, .{ .act = .bfloat16 }, s);
    defer resident.deinit();
    const per_expert = try expertBytes(&resident.cfg);
    var engine = try stream.Engine.initWithOptions(testing.allocator, dir, geometry(&resident.cfg), 3 * resident.cfg.layers * per_expert, s, .{
        .layout = .mxfp4_w123,
        .io_workers = 2,
        .bounce_size = 1 << 20,
    });
    defer engine.deinit();
    const streamed = try model_test.tinyModel(dir, .{ .act = .bfloat16, .experts = false }, s);
    defer streamed.deinit();
    var st = Stream{ .engine = &engine, .cfg = &streamed.cfg, .act = .bfloat16 };
    streamed.experts = .{ .hook = st.hook() };
    var at: usize = 0;
    for ([_]usize{ 30, 1, 1, 1, 1, 3, 1 }) |n| {
        const take = @min(n, ids.len - at);
        const want = try model.extend(resident, ids[at..][0..take], .last);
        defer _ = mlx.mlx_array_free(want);
        const got = try model.extend(streamed, ids[at..][0..take], .last);
        defer _ = mlx.mlx_array_free(got);
        at += take;
        const w = try model_test.hostRows(&sc, want);
        defer testing.allocator.free(w);
        const g = try model_test.hostRows(&sc, got);
        defer testing.allocator.free(g);
        for (w, g) |a, b| try testing.expectEqual(a, b);
    }
}

test "dsv41 shell: the transformer serves the streamed model's logits through forward (DSV41_TINY)" {
    try mlx.requireGpu();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try model_test.fixtureDir();
    const model_parse = @import("../model_parse.zig");
    const model_weights = @import("../model_weights.zig");
    const Trunk = @import("../trunk.zig").Trunk;
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);

    var config = try model_parse.parseConfig(io, testing.allocator, dir);
    defer config.deinit(testing.allocator);
    try testing.expect(arch_config.isOf(config, "dsv41") and config.expertStreamingRequired());
    try testing.expectEqual(@import("../expert_quant.zig").Layout.mxfp4_w123, config.expert_layout);
    config.expert_streaming = true;
    config.expert_cache_bytes = 3 * config.num_hidden_layers * try expertBytes(cfg_mod.ofPtr(&config).?);
    config.expert_source_dir = try testing.allocator.dupe(u8, dir);
    config.test_skip_warm = true;

    const resident = try model_test.tinyModel(dir, .{}, s);
    defer resident.deinit();

    var weights = try model_weights.loadWeightsForConfig(io, testing.allocator, dir, &config, false);
    defer weights.deinit();
    var xfm = try Trunk.init(io, testing.allocator, config, &weights);
    defer xfm.deinit();
    try testing.expect(xfm.ownsModuleDecodeState());

    var at: usize = 0;
    for ([_]usize{ 25, 1, 1, 3, 1 }) |n| {
        const take = @min(n, ids.len - at);
        const chunk = try sc.ints(@as([]const i32, @ptrCast(ids[at .. at + take])), &.{ 1, @intCast(take) });
        const logits = try xfm.forward(chunk);
        defer _ = mlx.mlx_array_free(logits);
        const want = try model.extend(resident, ids[at .. at + take], .last);
        defer _ = mlx.mlx_array_free(want);
        at += take;
        const got = try model_test.hostRows(&sc, logits);
        defer testing.allocator.free(got);
        const exp = try model_test.hostRows(&sc, want);
        defer testing.allocator.free(exp);
        try testing.expectEqual(exp.len, got.len);
        for (exp, got) |a, b| try testing.expectEqual(a, b);
    }
    try xfm.resetCache();
    try testing.expectEqual(@as(usize, 0), (try model.ensureState(dsv41_state.modelOf(&xfm).?)).n);
}

/// `DSV41_STQ_TINY`: the tiny STQ pack (PAIR1 experts in rate groups, SPEC1 trunk, affine embedding), with the FP4
/// checkpoint it was made from under `source/`.
pub fn stqDir() ![]const u8 {
    const raw = std.c.getenv("DSV41_STQ_TINY") orelse return error.SkipZigTest;
    return std.mem.span(raw);
}

const HeldStqPool = struct {
    const Entry = struct {
        m: *model.Model,
        act: mlx.mlx_dtype,
        dspark: bool,
        route_spec_rebuilds: u32,
        in_use: bool = false,
    };

    entries: [8]?Entry = @splat(null),

    var current: HeldStqPool = .{};

    fn resetModel(m: *model.Model, rebuilds: u32) void {
        model.resetState(m);
        m.experts = .{ .resident = &.{} };
        m.route_spec = true;
        m.route_spec_rebuilds = rebuilds;
        m.fused = true;
        m.trace = null;
        m.tap = null;
    }

    fn rest(_: *std.Io.Writer) bool {
        for (&current.entries) |*slot| {
            if (slot.*) |*e| {
                resetModel(e.m, e.route_spec_rebuilds);
                e.in_use = false;
            }
        }
        return false;
    }

    fn close(_: *std.Io.Writer) bool {
        for (&current.entries) |*slot| {
            if (slot.*) |e| {
                e.m.experts = .{ .resident = &.{} };
                e.m.deinit();
                slot.* = null;
            }
        }
        @import("../test_rest.zig").held = .{};
        return false;
    }

    fn anyOpen() bool {
        for (current.entries) |slot| if (slot != null) return true;
        return false;
    }

    fn borrow(dir: []const u8, act: mlx.mlx_dtype, qat: bool, dspark: bool, s: mlx.mlx_stream) !?*model.Model {
        const expected_dir = stqDir() catch return null;
        if (!std.mem.eql(u8, dir, expected_dir)) return null;
        if (s.ctx != mlx.gpuStream().ctx) return null;
        if (std.c.getenv("SUSHI_DSV41_STQ_ROUTER_SCALE") != null) return null;
        for (&current.entries) |*slot| {
            if (slot.*) |*e| {
                if (!e.in_use and e.act == act and e.dspark == dspark) {
                    resetModel(e.m, e.route_spec_rebuilds);
                    e.m.qat_on = qat;
                    e.in_use = true;
                    return e.m;
                }
            }
        }
        for (&current.entries) |*slot| {
            if (slot.* == null) {
                const test_rest = @import("../test_rest.zig");
                if (!anyOpen()) test_rest.releaseHeld();
                const gpa = std.heap.smp_allocator;
                const io = std.Io.Threaded.global_single_threaded.io();
                const cfg = try cfg_mod.readFile(io, gpa, dir);
                var w = try @import("dsv41_source.zig").loadResident(io, gpa, dir, .{ .experts = false, .dspark = dspark });
                defer w.deinit();
                const m = try model.init(gpa, cfg, &w, dir, s, .{ .act = act, .qat = qat, .experts = false, .dspark = dspark });
                slot.* = .{ .m = m, .act = act, .dspark = dspark, .route_spec_rebuilds = m.route_spec_rebuilds, .in_use = true };
                test_rest.held = .{ .holds = 0, .warm_skipped = 0, .rest = rest, .close = close };
                return m;
            }
        }
        return null;
    }

    fn release(m: *model.Model) void {
        for (&current.entries) |*slot| {
            if (slot.*) |*e| {
                if (e.m == m) {
                    resetModel(m, e.route_spec_rebuilds);
                    e.in_use = false;
                    return;
                }
            }
        }
    }
};

const StqServed = struct {
    engine: stream.Engine,
    hook: StqStream,
    m: *model.Model,
    borrowed: bool = false,

    fn init(self: *StqServed, dir: []const u8, act: mlx.mlx_dtype, qat: bool, dspark: bool, budget_experts: u64, s: mlx.mlx_stream) !void {
        const per_expert: u64 = 256 * 128 * 3 * 64 / 128;
        return self.initBytes(dir, act, qat, dspark, budget_experts * 8 * per_expert, s);
    }

    fn initOwned(self: *StqServed, dir: []const u8, act: mlx.mlx_dtype, qat: bool, dspark: bool, budget_experts: u64, s: mlx.mlx_stream) !void {
        const per_expert: u64 = 256 * 128 * 3 * 64 / 128;
        return self.initImpl(dir, act, qat, dspark, budget_experts * 8 * per_expert, s, null, false, false);
    }

    fn initBytes(self: *StqServed, dir: []const u8, act: mlx.mlx_dtype, qat: bool, dspark: bool, budget_bytes: u64, s: mlx.mlx_stream) !void {
        return self.initBytesDrop(dir, act, qat, dspark, budget_bytes, s, null, false);
    }

    fn initDrop(self: *StqServed, dir: []const u8, act: mlx.mlx_dtype, qat: bool, dspark: bool, budget_experts: u64, s: mlx.mlx_stream, drop: ?*const expert_usage.Drop, bill: bool) !void {
        const per_expert: u64 = 256 * 128 * 3 * 64 / 128;
        return self.initBytesDrop(dir, act, qat, dspark, budget_experts * 8 * per_expert, s, drop, bill);
    }

    fn initShell(self: *StqServed, dir: []const u8, config: *const @import("../model.zig").ModelConfig, budget_experts: u64, s: mlx.mlx_stream, drop: ?*const expert_usage.Drop, bill: bool) !void {
        const per_expert: u64 = 256 * 128 * 3 * 64 / 128;
        const own = cfg_mod.ofPtr(config).?;
        const dspark = config.drafterOn();
        try self.initImplWithLookup(dir, .bfloat16, true, dspark, own.lookupSpecOn(dspark), budget_experts * 8 * per_expert, s, drop, bill, false);
        try model.setAttnNax(self.m, @import("dsv41_kernels.zig").attn_nax_bar);
        try model.setIndexNax(self.m);
        try model.setHcMixNax(self.m, @import("dsv41_kernels.zig").hc_mix_nax_bar);
    }

    /// `drop` masks the routers; with `bill` the engine also counts those experts out of its pools and bill (without
    /// it, the engine is the full-pool reference of the same mask).
    fn initBytesDrop(self: *StqServed, dir: []const u8, act: mlx.mlx_dtype, qat: bool, dspark: bool, budget_bytes: u64, s: mlx.mlx_stream, drop: ?*const expert_usage.Drop, bill: bool) !void {
        return self.initImpl(dir, act, qat, dspark, budget_bytes, s, drop, bill, drop == null);
    }

    fn initImpl(self: *StqServed, dir: []const u8, act: mlx.mlx_dtype, qat: bool, dspark: bool, budget_bytes: u64, s: mlx.mlx_stream, drop: ?*const expert_usage.Drop, bill: bool, allow_pool: bool) !void {
        return self.initImplWithLookup(dir, act, qat, dspark, false, budget_bytes, s, drop, bill, allow_pool);
    }

    fn initImplWithLookup(self: *StqServed, dir: []const u8, act: mlx.mlx_dtype, qat: bool, dspark: bool, lookup_spec: bool, budget_bytes: u64, s: mlx.mlx_stream, drop: ?*const expert_usage.Drop, bill: bool, allow_pool: bool) !void {
        const io = std.Io.Threaded.global_single_threaded.io();
        const model_parse = @import("../model_parse.zig");
        var config = try model_parse.parseConfig(io, testing.allocator, dir);
        defer config.deinit(testing.allocator);
        try testing.expectEqual(@import("../expert_quant.zig").Layout.trellis_k4, config.expert_layout);
        try testing.expectEqual(@as(u32, 256), config.hidden_size);
        try testing.expectEqual(@as(u32, 128), config.moe_intermediate_size);
        try testing.expectEqual(@as(u32, 8), config.num_hidden_layers);
        var geom = config.expertGeometry();
        if (drop) |d| if (bill) {
            geom.drop_n = d.n;
            geom.drop = d;
        };
        self.engine = try stream.Engine.initWithOptions(testing.allocator, dir, geom, budget_bytes, s, .{
            .layout = .trellis_k4,
            .io_workers = 2,
            .bounce_size = 1 << 20,
            .tile_major = true,
        });
        errdefer self.engine.deinit();
        if (allow_pool) {
            if (try HeldStqPool.borrow(dir, act, qat, dspark, s)) |pooled| {
                self.m = pooled;
                self.borrowed = true;
                self.hook = .{ .engine = &self.engine, .cfg = &self.m.cfg };
                self.m.experts = .{ .hook = self.hook.hook() };
                return;
            }
        }
        self.m = try model_test.tinyModel(dir, .{ .act = act, .qat = qat, .experts = false, .dspark = dspark, .lookup_spec = lookup_spec, .drop = drop }, s);
        self.borrowed = false;
        self.hook = .{ .engine = &self.engine, .cfg = &self.m.cfg };
        self.m.experts = .{ .hook = self.hook.hook() };
    }

    fn deinit(self: *StqServed) void {
        if (self.borrowed) {
            HeldStqPool.release(self.m);
        } else {
            self.m.deinit();
        }
        self.hook.deinit();
        self.engine.deinit();
    }
};

fn sourceOf(buf: []u8, dir: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}/source", .{dir});
}

/// `banks` as one f32 array `[G, out, in]` (or `[out, in]` for one bank and `flat`), owned by `m`.
fn ownDense(sc: *Scope, m: *model.Model, p: exl3.Proj, dec: exl3.format.Decode, flat: bool) !A {
    const sh = mlx.getShape(p.trellis);
    const G: usize = @intCast(sh[0]);
    const in: usize = @intCast(sh[1] * 16);
    const out_dim: usize = @intCast(sh[2] * 16);
    const n: u32 = @intCast(sh[3]);
    const per_w = (in / 16) * (out_dim / 16) * n;
    const per = in * out_dim;
    const ct = try sc.contiguous(p.trellis);
    const csu = try sc.contiguous(p.suh);
    const csv = try sc.contiguous(p.svh);
    const arrs = [_]A{ ct, csu, csv };
    const vec = mlx.mlx_vector_array_new_data(&arrs, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    const all_words: [*]const u16 = @ptrCast(@alignCast(mlx.mlx_array_data_uint8(ct) orelse return error.Unreadable));
    const all_su: [*]const u16 = @ptrCast(@alignCast(mlx.mlx_array_data_uint8(csu) orelse return error.Unreadable));
    const all_sv: [*]const u16 = @ptrCast(@alignCast(mlx.mlx_array_data_uint8(csv) orelse return error.Unreadable));
    const all = try testing.allocator.alloc(f32, G * per);
    defer testing.allocator.free(all);
    const wt = try testing.allocator.alloc(f32, per);
    defer testing.allocator.free(wt);
    for (0..G) |g| {
        try exl3.linear.decodeDense(
            testing.allocator,
            all_words[g * per_w ..][0..per_w],
            all_su[g * in ..][0..in],
            all_sv[g * out_dim ..][0..out_dim],
            in,
            out_dim,
            n,
            dec,
            wt,
        );
        const dst = all[g * per ..][0..per];
        for (0..in) |r| for (0..out_dim) |c| {
            dst[c * in + r] = wt[r * out_dim + c];
        };
    }
    const out: c_int = sh[2] * 16;
    const in_c: c_int = sh[1] * 16;
    const a = if (flat and G == 1)
        try mlx.newData(all.ptr, &[_]c_int{ out, in_c }, .float32)
    else
        try mlx.newData(all.ptr, &[_]c_int{ @intCast(G), out, in_c }, .float32);
    try m.owned.append(m.gpa, a);
    return a;
}

/// Every trellis bank of `m` replaced by its decoded twin through MLX's dense ops, and the routed rate groups of
/// `dir` decoded into resident dense banks in router order.
fn denseTwin(sc: *Scope, m: *model.Model, dir: []const u8) !void {
    const dec = m.cfg.trunk_dec.?;
    const lin = struct {
        fn swap(sc_: *Scope, m_: *model.Model, l: *w_mod.Lin, d: exl3.format.Decode) !void {
            const q = l.stq orelse return;
            l.* = .{ .w = try ownDense(sc_, m_, q.p, d, true) };
        }
    }.swap;
    for (m.layers[0..m.cfg.layers]) |*ly| {
        ly.in_shared = null;
        ly.shared_gu = null;
        for ([_]*w_mod.Lin{ &ly.wq_a, &ly.wq_b, &ly.wkv, &ly.wo_a, &ly.wo_b, &ly.shared[0], &ly.shared[1], &ly.shared[2] }) |l| try lin(sc, m, l, dec);
        if (ly.comp) |*cw| {
            cw.shared = null;
            try lin(sc, m, &cw.wkv, dec);
            if (cw.wgate) |*g| try lin(sc, m, g, dec);
        }
        if (ly.idx) |*iw| {
            try lin(sc, m, &iw.wq_b, dec);
            try lin(sc, m, &iw.weights_proj, dec);
            if (iw.wk) |*k| try lin(sc, m, k, dec);
        }
    }
    for (m.engrams) |*e| try lin(sc, m, &e.wkv, dec);
    try lin(sc, m, &m.head, dec);
    const io = std.Io.Threaded.global_single_threaded.io();
    var w = try @import("dsv41_source.zig").loadResident(io, testing.allocator, dir, .{ .experts = true });
    defer w.deinit();
    const banks = try m.gpa.alloc(w_mod.BankSet, m.cfg.layers);
    m.experts = .{ .resident = banks };
    const xdec = m.cfg.expert_dec.?;
    var to_eval: std.ArrayList(A) = .empty;
    defer to_eval.deinit(testing.allocator);
    for (banks, 0..) |*bs, li| {
        inline for (.{ "gate", "up", "down" }) |pn| {
            var parts: [32]A = undefined;
            var count: usize = 0;
            while (true) : (count += 1) {
                var nb: [3][160]u8 = undefined;
                const t = w.get(try std.fmt.bufPrint(&nb[0], "model.layers.{d}.mlp.switch_mlp." ++ pn ++ "_proj.g{d}.trellis", .{ li, count })) orelse break;
                const p: exl3.Proj = .{
                    .trellis = t,
                    .suh = w.get(try std.fmt.bufPrint(&nb[1], "model.layers.{d}.mlp.switch_mlp." ++ pn ++ "_proj.g{d}.suh", .{ li, count })).?,
                    .svh = w.get(try std.fmt.bufPrint(&nb[2], "model.layers.{d}.mlp.switch_mlp." ++ pn ++ "_proj.g{d}.svh", .{ li, count })).?,
                };
                parts[count] = try ownDense(sc, m, p, xdec, false);
            }
            @field(bs, pn) = .{ .w = try sc.concat(parts[0..count], 0), .s = sc_mod.none };
            try to_eval.append(testing.allocator, @field(bs, pn).w);
        }
    }
    if (to_eval.items.len > 0) {
        const vec = mlx.mlx_vector_array_new_data(to_eval.items.ptr, to_eval.items.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }
    m.cfg.expert_dec = null;
}

/// Diagnostic: `SUSHI_DSV41_STQ_ROUTER_SCALE` multiplies every backbone router, 1e-3 or so makes the scores near-ties.
fn scaleRouters(sc: *Scope, m: *model.Model) !void {
    const raw = std.c.getenv("SUSHI_DSV41_STQ_ROUTER_SCALE") orelse return;
    const factor = try std.fmt.parseFloat(f32, std.mem.span(raw));
    for (m.layers[0..m.cfg.layers]) |*ly| ly.gate_w = try sc.mul(ly.gate_w, try sc.f(factor));
}

/// A router's pick of one row, with the scores it ranked (`sqrt(softplus(logit)) + bias`).
const RouteRow = struct {
    picks: [16]u32 = undefined,
    k: usize = 0,
    sel: [64]f64 = undefined,
    n: usize = 0,

    fn isPick(self: *const RouteRow, e: usize) bool {
        for (self.picks[0..self.k]) |p| if (p == e) return true;
        return false;
    }

    /// Every pick scores at least every other expert, up to the tie tolerance.
    fn isTopK(self: *const RouteRow) bool {
        var low: f64 = std.math.inf(f64);
        var high: f64 = -std.math.inf(f64);
        for (self.sel[0..self.n], 0..) |v, e| {
            if (self.isPick(e)) low = @min(low, v) else high = @max(high, v);
        }
        return low >= high - topk_tie;
    }

    /// The gap between the k-th and the (k+1)-th best scores: a flip between two forwards needs it within the noise.
    fn margin(self: *const RouteRow) f64 {
        var sorted = self.sel;
        std.mem.sortUnstable(f64, sorted[0..self.n], {}, std.sort.desc(f64));
        return sorted[self.k - 1] - sorted[self.k];
    }
};

/// Two forwards of the same weights may pick other experts only where their router scores moved by at most this much.
const route_tie: f64 = 1e-2;
/// A router's own top-k may order scores that tie this closely either way.
const topk_tie: f64 = 1e-3;

const RouteLayer = struct {
    idx: []f32,
    logits: []f32,
    bias: []f32,
    k: usize,
    n: usize,

    fn load(sc: *Scope, m: *const model.Model, li: usize, t: *const w_mod.Trace) !RouteLayer {
        var nb: [48]u8 = undefined;
        const idx_a = t.get(try std.fmt.bufPrint(&nb, "route_idx_{d}", .{li})) orelse return error.TraceMissing;
        const logits_a = t.get(try std.fmt.bufPrint(&nb, "route_logits_{d}", .{li})) orelse return error.TraceMissing;
        const idx = try model_test.hostRows(sc, idx_a);
        errdefer testing.allocator.free(idx);
        const logits = try model_test.hostRows(sc, logits_a);
        errdefer testing.allocator.free(logits);
        const bias = try model_test.hostRows(sc, m.layers[li].gate_bias);
        const rows: usize = @intCast(mlx.getShape(idx_a)[0]);
        return .{ .idx = idx, .logits = logits, .bias = bias, .k = idx.len / rows, .n = logits.len / rows };
    }

    fn deinit(self: *RouteLayer) void {
        testing.allocator.free(self.idx);
        testing.allocator.free(self.logits);
        testing.allocator.free(self.bias);
    }

    fn rowAt(self: *const RouteLayer, row: usize) RouteRow {
        var out: RouteRow = .{ .k = self.k, .n = self.n };
        for (0..out.k) |j| out.picks[j] = @intFromFloat(self.idx[row * out.k + j]);
        for (0..out.n) |e| {
            const x: f64 = self.logits[row * out.n + e];
            out.sel[e] = @sqrt(@max(x, 0) + std.math.log1p(@exp(-@abs(x)))) + self.bias[e];
        }
        return out;
    }
};

fn routeRowDiffers(li: usize, x: RouteRow, y: RouteRow) !bool {
    var same = x.k == y.k;
    for (x.picks[0..x.k]) |p| same = same and y.isPick(p);
    if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null and (!same or !x.isTopK() or !y.isTopK())) {
        std.debug.print("route layer {d}: same {} topk {} {} margins {d:.6} {d:.6} picks {any} {any}\n", .{ li, same, x.isTopK(), y.isTopK(), x.margin(), y.margin(), x.picks[0..x.k], y.picks[0..y.k] });
    }
    try testing.expect(x.isTopK() and y.isTopK());
    if (same) return false;
    var dev: f64 = 0;
    for (x.sel[0..x.n], y.sel[0..y.n]) |u, v| dev = @max(dev, @abs(u - v));
    if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("route layer {d}: scores moved {d:.6} between the forwards\n", .{ li, dev });
    try testing.expect(dev <= route_tie);
    return true;
}

const SelLayer = struct {
    idx: []f32,
    scores: []f32,
    k: usize,
    n: usize,

    fn load(sc: *Scope, t: *const w_mod.Trace, what: []const u8, li: usize) !?SelLayer {
        var nb: [48]u8 = undefined;
        const idx_a = t.get(try std.fmt.bufPrint(&nb, "{s}_idx_{d}", .{ what, li })) orelse return null;
        const sc_a = t.get(try std.fmt.bufPrint(&nb, "{s}_scores_{d}", .{ what, li })) orelse return error.TraceMissing;
        const idx = try model_test.hostRows(sc, idx_a);
        errdefer testing.allocator.free(idx);
        const scores = try model_test.hostRows(sc, sc_a);
        return .{ .idx = idx, .scores = scores, .k = @intCast(mlx.getShape(idx_a)[1]), .n = @intCast(mlx.getShape(sc_a)[1]) };
    }

    fn deinit(self: *SelLayer) void {
        testing.allocator.free(self.idx);
        testing.allocator.free(self.scores);
    }

    fn rowAt(self: *const SelLayer, row: usize) !SelRow {
        var picks: std.ArrayList(u32) = .empty;
        errdefer picks.deinit(testing.allocator);
        for (self.idx[row * self.k ..][0..self.k]) |v| if (v >= 0 and self.scores[row * self.n + @as(usize, @intFromFloat(v))] != -std.math.inf(f32)) try picks.append(testing.allocator, @intFromFloat(v));
        const out = try testing.allocator.alloc(f64, self.n);
        for (out, self.scores[row * self.n ..][0..self.n]) |*o, v| o.* = v;
        return .{ .picks = try picks.toOwnedSlice(testing.allocator), .scores = out };
    }
};

const LayerFlip = enum { none, route, attn };

fn layerFlipKind(sc: *Scope, m: *const model.Model, li: usize, a: *const w_mod.Trace, b: *const w_mod.Trace, rows: usize) !LayerFlip {
    var cand_a = try SelLayer.load(sc, a, "cand", li);
    defer if (cand_a) |*x| x.deinit();
    var cand_b = if (cand_a != null) (try SelLayer.load(sc, b, "cand", li)) orelse return error.TraceMissing else null;
    defer if (cand_b) |*x| x.deinit();
    var idx_a = try SelLayer.load(sc, a, "index", li);
    defer if (idx_a) |*x| x.deinit();
    var idx_b = if (idx_a != null) (try SelLayer.load(sc, b, "index", li)) orelse return error.TraceMissing else null;
    defer if (idx_b) |*x| x.deinit();
    var ra = try RouteLayer.load(sc, m, li, a);
    defer ra.deinit();
    var rb = try RouteLayer.load(sc, m, li, b);
    defer rb.deinit();
    var attn_flipped = false;
    var route_flipped = false;
    for (0..rows) |row| {
        if (cand_a) |*ca| {
            var x = try ca.rowAt(row);
            defer x.deinit();
            var y = try cand_b.?.rowAt(row);
            defer y.deinit();
            if (!x.sameSet(&y)) {
                try expectTie("cand", li, &x, &y);
                attn_flipped = true;
            }
        }
        if (idx_a) |*ia| {
            var x = try ia.rowAt(row);
            defer x.deinit();
            var y = try idx_b.?.rowAt(row);
            defer y.deinit();
            if (!x.sameSet(&y)) {
                try expectTie("index", li, &x, &y);
                attn_flipped = true;
            }
        }
        if (try routeRowDiffers(li, ra.rowAt(row), rb.rowAt(row))) route_flipped = true;
    }
    if (attn_flipped) return .attn;
    if (route_flipped) return .route;
    return .none;
}

fn layerDiffers(sc: *Scope, m: *const model.Model, li: usize, a: *const w_mod.Trace, b: *const w_mod.Trace, rows: usize) !bool {
    return (try layerFlipKind(sc, m, li, a, b, rows)) != .none;
}

fn cosine(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0;
    var na: f64 = 0;
    var nb: f64 = 0;
    for (a, b) |x, y| {
        dot += @as(f64, x) * y;
        na += @as(f64, x) * x;
        nb += @as(f64, y) * y;
    }
    return dot / @sqrt(na * nb);
}

/// One forward's selection of compressed rows for one row (the candidate blocks or the index top-k): its picks and the
/// scores it ranked them by (-inf where the row sees nothing).
const SelRow = struct {
    picks: []u32,
    scores: []f64,

    fn deinit(self: *SelRow) void {
        testing.allocator.free(self.picks);
        testing.allocator.free(self.scores);
    }

    fn isPick(self: *const SelRow, e: usize) bool {
        for (self.picks) |p| if (p == e) return true;
        return false;
    }

    fn sameSet(self: *const SelRow, other: *const SelRow) bool {
        if (self.picks.len != other.picks.len) return false;
        for (self.picks) |p| if (!other.isPick(p)) return false;
        return true;
    }

    /// Every pick scores at least every other seen row, up to `tol`.
    fn isTopK(self: *const SelRow, tol: f64) bool {
        var low: f64 = std.math.inf(f64);
        var high: f64 = -std.math.inf(f64);
        for (self.scores, 0..) |v, e| {
            if (self.isPick(e)) low = @min(low, v) else high = @max(high, v);
        }
        return low >= high - tol;
    }

    /// The gap between the last pick and the best row left out.
    fn margin(self: *const SelRow) !f64 {
        const sorted = try testing.allocator.dupe(f64, self.scores);
        defer testing.allocator.free(sorted);
        std.mem.sortUnstable(f64, sorted, {}, std.sort.desc(f64));
        const k = self.picks.len;
        if (k == 0 or k >= sorted.len or sorted[k] == -std.math.inf(f64)) return std.math.inf(f64);
        return sorted[k - 1] - sorted[k];
    }
};

/// Two forwards may select other compressed rows only where the scores tie to this much of the last pick's score;
/// the GPU twin's own f32 matmul noise is ~1e-2 of a stream by layer 4, and a layer-5 pick pair sat at 1.01e-2.
const select_tie: f64 = 2e-2;

fn expectTie(what: []const u8, li: usize, a: *const SelRow, b: *const SelRow) !void {
    const ma = try a.margin();
    const mb = try b.margin();
    var scale: f64 = 1;
    for (a.scores) |v| if (std.math.isFinite(v)) {
        scale = @max(scale, @abs(v));
    };
    const tol = select_tie * scale;
    if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("{s} selection layer {d}: margins {d:.6} {d:.6} scale {d:.3} picks {any} {any}\n", .{ what, li, ma, mb, scale, a.picks, b.picks });
    try testing.expect(a.isTopK(tol) and b.isTopK(tol));
    try testing.expect(ma <= tol or mb <= tol);
}

fn traceOf(sc: *Scope, tr: *const w_mod.Trace, name: []const u8) ![]f32 {
    return model_test.hostRows(sc, tr.get(name) orelse return error.TraceMissing);
}

test "dsv41 stq: the served STQ pack (trunk banks, affine embedding, streamed rate-grouped experts) follows its dense twin (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    // Pin the f16 prepared-input prefill arm for the 0.9999 cosine / 1e-2 route-tie contract; INT8 NAX prefill has its own parity test.
    const was_i8 = exl3.kernels.int8PrefillForcePtr().*;
    exl3.kernels.int8PrefillForcePtr().* = false;
    defer exl3.kernels.int8PrefillForcePtr().* = was_i8;
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var twin_src: StqServed = undefined;
    try twin_src.initOwned(dir, .float32, false, false, 8, s);
    defer twin_src.deinit();
    try scaleRouters(&sc, twin_src.m);
    const twin = twin_src.m;
    try denseTwin(&sc, twin, dir);
    twin.fused = false;
    var tw_tr: w_mod.Trace = .{ .gpa = testing.allocator };
    defer tw_tr.deinit();
    twin.trace = &tw_tr;
    const want_l = try model.extendSpan(twin, ids, .all, 64);
    twin.trace = null;
    defer _ = mlx.mlx_array_free(want_l);
    const want = try model_test.hostRows(&sc, want_l);
    defer testing.allocator.free(want);
    // A cache that holds every expert, and one that streams (reusing the 3-slot one for decode chunks).
    var streamed: StqServed = undefined;
    var streamed_ready = false;
    defer if (streamed_ready) streamed.deinit();
    for ([_]u64{ 8, 3 }) |slots| {
        var local: StqServed = undefined;
        const served: *StqServed = if (slots == 3) blk: {
            try streamed.init(dir, .float32, false, false, 3, s);
            streamed_ready = true;
            break :blk &streamed;
        } else blk: {
            try local.init(dir, .float32, false, false, slots, s);
            break :blk &local;
        };
        defer if (slots != 3) local.deinit();
        try scaleRouters(&sc, served.m);
        try testing.expect(served.m.layers[0].wq_b.stq != null and served.m.layers[0].wo_a.stq != null and served.m.head.stq != null);
        try testing.expect(served.m.embed.scales.ctx != null);
        served.m.fused = false;
        var tr: w_mod.Trace = .{ .gpa = testing.allocator };
        defer tr.deinit();
        served.m.trace = &tr;
        const got_l = try model.extendSpan(served.m, ids, .all, 64);
        served.m.trace = null;
        defer _ = mlx.mlx_array_free(got_l);
        const got = try model_test.hostRows(&sc, got_l);
        defer testing.allocator.free(got);
        // QAT off: a round trip turns a store's rounding into a jump. The first layers agree to the kernels' f16
        // stores; past them a routing near-tie may flip an expert, so the logits hold their direction.
        // Past the first flipped layer the two forwards hold other activations, so only the layers up to it compare.
        var first_flip: usize = served.m.cfg.layers;
        for (0..served.m.cfg.layers) |li| {
            if (try layerDiffers(&sc, served.m, li, &tr, &tw_tr, ids.len)) {
                first_flip = li;
                break;
            }
        }
        for ([_][]const u8{ "attn_in_0", "sa_q_0", "sa_kv_0", "attn_0", "ffn_0", "stream_0", "attn_1", "ffn_1", "stream_1" }) |name| {
            if (name[name.len - 1] - '0' >= first_flip) continue;
            const a = try traceOf(&sc, &tr, name);
            defer testing.allocator.free(a);
            const b = try traceOf(&sc, &tw_tr, name);
            defer testing.allocator.free(b);
            const c = cosine(a, b);
            if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("dsv41 stq twin slots {d} {s}: cosine {d:.6}\n", .{ slots, name, c });
            try testing.expect(c > 0.9999);
        }
        for (got) |v| try testing.expect(std.math.isFinite(v));
        const c = cosine(got, want);
        if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("dsv41 stq twin slots {d}: logits cosine {d:.6}\n", .{ slots, c });
        // A router tie broken the other way moves the logits; the routes above then carry the check.
        if (first_flip == served.m.cfg.layers) try testing.expect(c > 0.99);
    }
    // Decode chunks of one row and a few after a prefill, the decode chain's widths.
    const served = &streamed;
    model.resetState(served.m);
    served.m.fused = false;
    model.resetState(twin);
    var at: usize = 0;
    for ([_]usize{ 20, 1, 3 }) |n| {
        var tra: w_mod.Trace = .{ .gpa = testing.allocator };
        defer tra.deinit();
        var trb: w_mod.Trace = .{ .gpa = testing.allocator };
        defer trb.deinit();
        served.m.trace = &tra;
        twin.trace = &trb;
        const a = try model.extend(served.m, ids[at..][0..n], .last);
        defer _ = mlx.mlx_array_free(a);
        const b = try model.extend(twin, ids[at..][0..n], .last);
        defer _ = mlx.mlx_array_free(b);
        served.m.trace = null;
        twin.trace = null;
        at += n;
        var flipped = false;
        const w: usize = served.m.cfg.window;
        for (0..served.m.cfg.layers) |li| {
            // A CED chunk's decoder layers hold its last window of rows.
            const rows = if (served.m.ced_split != null and li >= served.m.ced_split.? and n > w) w else n;
            if (try layerDiffers(&sc, served.m, li, &tra, &trb, rows)) {
                flipped = true;
                break;
            }
        }
        // From a flip on the two caches hold other rows.
        if (flipped) return;
        const ga = try model_test.hostRows(&sc, a);
        defer testing.allocator.free(ga);
        const gb = try model_test.hostRows(&sc, b);
        defer testing.allocator.free(gb);
        if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("dsv41 stq twin decode chunk {d}: logits cosine {d:.6}\n", .{ n, cosine(ga, gb) });
        try testing.expect(cosine(ga, gb) > 0.98);
    }
}

test "dsv41 stq: the STQ pack's K4 trunk and affine embedding keep the FP4 model's first attention (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var pbuf: [1024]u8 = undefined;
    const src = try sourceOf(&pbuf, dir);
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const resident = try model_test.tinyModel(src, .{ .act = .float32 }, s);
    defer resident.deinit();
    var served: StqServed = undefined;
    try served.init(dir, .float32, true, false, 8, s);
    defer served.deinit();
    var tr: [2]w_mod.Trace = .{ .{ .gpa = testing.allocator }, .{ .gpa = testing.allocator } };
    defer for (&tr) |*t| t.deinit();
    var logits: [2][]f32 = undefined;
    for ([_]*model.Model{ resident, served.m }, 0..) |m, k| {
        m.trace = &tr[k];
        const lg = try model.extendSpan(m, ids, .all, 64);
        defer _ = mlx.mlx_array_free(lg);
        m.trace = null;
        logits[k] = try model_test.hostRows(&sc, lg);
    }
    defer for (logits) |l| testing.allocator.free(l);
    const a = try traceOf(&sc, &tr[1], "attn_0");
    defer testing.allocator.free(a);
    const b = try traceOf(&sc, &tr[0], "attn_0");
    defer testing.allocator.free(b);
    // Random tiny weights at K1.5 to K4 move the routed experts by tens of percent, so past the first attention
    // the logits follow only loosely; the dense twin above is the exact bar.
    if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("dsv41 stq vs fp4: attn_0 cosine {d:.5}, logits cosine {d:.5}\n", .{ cosine(a, b), cosine(logits[1], logits[0]) });
    try testing.expect(cosine(a, b) > 0.95);
}

fn argmax(row: []const f32) usize {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return best;
}

/// Rows of `a` and `b` (f32 logits) equal to the bit.
fn expectSameBits(sc: *Scope, a: A, b: A) !void {
    const fa = try sc.astype(a, .float32);
    const fb = try sc.astype(b, .float32);
    const arrs = [_]A{ fa, fb };
    const vec = mlx.mlx_vector_array_new_data(&arrs, arrs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    const ga = try sc_mod.hostF32(fa);
    const gb = try sc_mod.hostF32(fb);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ga), std.mem.sliceAsBytes(gb));
}

test "dsv41 stq: queueing the routed chains from the cache map gives the waiting schedule's bytes, through hits, misses, the union and rebuilt layers (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    // The prepared chain is the pack's geometry (5120/2304) in serving: it keeps the planes a settle reuses.
    defer exl3.rate_groups.preparedForcePtr().* = null;
    for ([_]struct { prepared: ?bool, slots: u64 }{ .{ .prepared = null, .slots = 8 }, .{ .prepared = null, .slots = 3 }, .{ .prepared = true, .slots = 3 } }) |case| {
        const prepared = case.prepared;
        const slots = case.slots;
        exl3.rate_groups.preparedForcePtr().* = prepared;
        var waiting: StqServed = undefined;
        try waiting.init(dir, .bfloat16, true, false, slots, s);
        defer waiting.deinit();
        waiting.m.route_spec = false;
        // Every layer of a pass may be rebuilt.
        var eager: StqServed = undefined;
        try eager.init(dir, .bfloat16, true, false, slots, s);
        defer eager.deinit();
        eager.m.route_spec_rebuilds = std.math.maxInt(u32);
        const kept0 = moe_mod.shared().spec_kept;
        const rebuilt0 = moe_mod.shared().spec_rebuilt;
        const folded0 = moe_mod.shared().expands_folded;
        const redone0 = moe_mod.shared().spec_redone;
        const redo_picks0 = moe_mod.shared().spec_redo_picks;
        const rebuilt_picks0 = moe_mod.shared().spec_rebuilt_picks;
        var at: usize = 0;
        for ([_]usize{ 20, 1, 3, 9, 3, 1 }) |n| {
            const take = @min(n, ids.len - at);
            if (take == 0) break;
            const b = try model.extend(waiting.m, ids[at..][0..take], .all);
            defer _ = mlx.mlx_array_free(b);
            const d = try model.extend(eager.m, ids[at..][0..take], .all);
            defer _ = mlx.mlx_array_free(d);
            at += take;
            try expectSameBits(&sc, b, d);
        }
        const kept = moe_mod.shared().spec_kept - kept0;
        const rebuilt = moe_mod.shared().spec_rebuilt - rebuilt0;
        const redone = moe_mod.shared().spec_redone - redone0;
        if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("dsv41 stq route-spec prepared {?} slots {d}: {d} layers kept, {d} rebuilt, {d} of them recomputing only the missed picks ({d} of {d} picks)\n", .{ prepared, slots, kept, rebuilt, redone, moe_mod.shared().spec_redo_picks - redo_picks0, moe_mod.shared().spec_rebuilt_picks - rebuilt_picks0 });
        // The decode layers write their stream in the reduce, queued from the cache map or resident (8 slots).
        // A GPU whose f32 matmul is true f32 fails the expand kernel's probe and keeps the chain, so no layer folds.
        try testing.expectEqual(@import("dsv41_kernels.zig").hcExpandProbed(), moe_mod.shared().expands_folded > folded0);
        if (slots == 8) {
            try testing.expectEqual(@as(u64, 0), kept + rebuilt);
        } else {
            try testing.expect(kept > 0);
            try testing.expect(rebuilt > 0);
            if (prepared != null) try testing.expect(redone > 0) else try testing.expectEqual(@as(u64, 0), redone);
        }
    }
}

test "dsv41 stq: a settle that recomputes only the picks off the map gives the whole chain's bytes, 1 to 16 rows, one, two and every pick off (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    exl3.rate_groups.preparedForcePtr().* = true;
    defer exl3.rate_groups.preparedForcePtr().* = null;
    const s = mlx.gpuStream();
    var pack: StqServed = undefined;
    try pack.init(dir, .bfloat16, true, false, 4, s);
    defer pack.deinit();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const h = &pack.hook;
    const layer: usize = 3;
    try testing.expect(StqStream.canQueue(h, layer));
    const k = pack.m.layers[layer].top_k;
    const dim_h: usize = pack.m.cfg.dim;
    var prng = std.Random.DefaultPrng.init(0x5e771e);
    const rnd = prng.random();
    const shared: w_mod.SharedOp = .{ .layer = pack.m.sharedLayer(layer, null) };
    var redone: u64 = 0;
    for ([_]usize{ 1, 3, 8, 16 }) |rows| for ([_]usize{ 1, 2, 0 }) |off| {
        const picks = try testing.allocator.alloc(i32, rows * k);
        defer testing.allocator.free(picks);
        for (0..rows) |r| for (0..k) |j| {
            picks[r * k + j] = @intCast((r + j * 2) % 4);
        };
        const xs = try testing.allocator.alloc(f32, rows * dim_h);
        defer testing.allocator.free(xs);
        for (xs) |*v| v.* = (rnd.float(f32) * 2 - 1) * 4;
        const ws = try testing.allocator.alloc(f32, rows * k);
        defer testing.allocator.free(ws);
        for (ws) |*v| v.* = 0.05 + rnd.float(f32) * 0.3;
        const x = try sc.astype(try sc.floats(xs, &.{ @intCast(rows), @intCast(dim_h) }), .bfloat16);
        const idx = try sc.ints(picks, &.{ @intCast(rows), @intCast(k) });
        const wts = try sc.floats(ws, &.{ @intCast(rows), @intCast(k) });
        // The first settle fills the pool; the second queues from the map it left.
        const none_map = try testing.allocator.alloc(i32, pack.m.cfg.experts);
        defer testing.allocator.free(none_map);
        @memset(none_map, -1);
        _ = try StqStream.settleOpaque(h, &sc, layer, x, idx, wts, shared, none_map, .{});
        var q = try StqStream.queueOpaque(h, &sc, layer, x, idx, .{ .ctx = null }, wts, shared, null);
        defer q.kept.deinit();
        try mlx.check(mlx.mlx_array_eval(q.out));
        // The picks the chain read from the map, taken off it: the settle sees them move.
        const forced = try testing.allocator.dupe(i32, q.map);
        defer testing.allocator.free(forced);
        const n_off = if (off == 0) rows * k else off;
        for (picks[0..n_off]) |e| forced[@intCast(e)] = -1;
        const redone0 = moe_mod.shared().spec_redone;
        const part = (try StqStream.settleOpaque(h, &sc, layer, x, q.idx, wts, shared, forced, q.kept)) orelse return error.TestUnexpectedResult;
        const whole = (try StqStream.settleOpaque(h, &sc, layer, x, q.idx, wts, shared, forced, .{})) orelse return error.TestUnexpectedResult;
        try expectSameBits(&sc, part, whole);
        // Every pick that shares an expert with a forced one is off the map as well.
        redone += moe_mod.shared().spec_redone - redone0;
    };
    try testing.expect(redone > 0);
}

test "dsv41 stq: a queued decode layer is one command buffer, two where a prefetch prediction rides its picks (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    // 8 holds every expert (the picks are read before the chain is built), 4 queues the chains from the cache map.
    const cases = [_]struct { slots: u64, dspark: bool, prefetch: bool }{
        .{ .slots = 8, .dspark = false, .prefetch = false },
        .{ .slots = 4, .dspark = true, .prefetch = true },
    };
    for (cases) |case| {
        const slots = case.slots;
        const dspark = case.dspark;
        const prefetch = case.prefetch;
        var pack: StqServed = undefined;
        try pack.init(dir, .bfloat16, true, dspark, slots, s);
        defer pack.deinit();
        if (prefetch) try enablePrefetch(&pack, 2, 8, 2);
        // Every layer of a pass may be rebuilt, so each build is a queued one.
        pack.m.route_spec_rebuilds = std.math.maxInt(u32);
        const layers = pack.m.cfg.layers;
        const prefill = try model.extend(pack.m, ids[0..20], .last);
        _ = mlx.mlx_array_free(prefill);
        var at: usize = 20;
        // The DSpark stage rings' commit goes out once per step.
        const flush: u64 = @intFromBool(dspark);
        const predicted_all = moe_mod.shared().prefetch_predicted;
        for ([_]usize{ 1, 3, 1, 3, 1 }) |n| {
            const q0 = w_mod.shared().async_evals;
            const rebuilt0 = moe_mod.shared().spec_rebuilt;
            const predicted0 = moe_mod.shared().prefetch_predicted;
            const lg = try model.extend(pack.m, ids[at..][0..n], .all);
            _ = mlx.mlx_array_free(lg);
            at += n;
            const submits = w_mod.shared().async_evals - q0;
            const rebuilt = moe_mod.shared().spec_rebuilt - rebuilt0;
            const predicted = moe_mod.shared().prefetch_predicted - predicted0;
            if (slots == 8) {
                // On Cooler resident layers skip per-layer picks splits and coalesce across layers
                // except where `residentRidesCB` closes a command buffer (layers 0, 3, layers - 1, ...).
                var expected_submits: u64 = flush;
                for (0..layers) |li| {
                    if (li == 0 or !model.residentRidesCB(layers, li, n)) expected_submits += 1;
                }
                try testing.expectEqual(expected_submits, submits);
                continue;
            }
            // A queued build is one buffer, with the picks, the hc split and the routed chain in it; its prefetch
            // prediction (`predicted`) goes out ahead with the picks as a second. A rollback adds a build and one buffer
            // for the exact stream, a queued head one; a last-layer miss has no rollback.
            // On Cooler, a queued layer is at most one command buffer (multi-layer CB coalescing can share one across
            // layers, and `early_submitted` skips the redundant trailing `asyncEval` when a prefetch prediction rides
            // the picks). `with_all` is the legacy 1-deep uncoalesced upper bound.
            const with_all = (layers + rebuilt) + predicted + rebuilt + 1 + flush;
            try testing.expect(submits >= layers + flush);
            try testing.expect(submits <= with_all);
            if (predicted > 0) try testing.expect(submits < with_all);
        }
        if (prefetch and slots == 4) try testing.expect(moe_mod.shared().prefetch_predicted > predicted_all);
    }
}

// A layer's queued chain pays when every pick of the pass is in the cache map; a pass of many rows has too many picks
// for that, and waits for each layer's picks instead.
test "dsv41 stq: a pass queues its routed chains up to the queue's row limit and waits for its picks past it (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    const limit: usize = @intCast(cfg_mod.route_spec_rows);
    const prompt: usize = 20;
    try testing.expect(limit < exl3.kernels.DECODE_ROWS_MAX and ids.len >= prompt + 2 * limit + 3);
    // Fewer slots than experts: a layer whose every expert is resident has no cache map to queue from.
    var queued: StqServed = undefined;
    try queued.init(dir, .bfloat16, true, false, 4, s);
    defer queued.deinit();
    _ = mlx.mlx_array_free(try model.extend(queued.m, ids[0..prompt], .last));
    var at: usize = prompt;
    for ([_]struct { rows: usize, queues: bool }{ .{ .rows = 1, .queues = true }, .{ .rows = limit, .queues = true }, .{ .rows = limit + 1, .queues = false }, .{ .rows = 1, .queues = true } }) |pass| {
        const settled = moe_mod.shared().spec_kept + moe_mod.shared().spec_rebuilt;
        const out = try model.extend(queued.m, ids[at..][0..pass.rows], .all);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        at += pass.rows;
        try testing.expectEqual(pass.queues, moe_mod.shared().spec_kept + moe_mod.shared().spec_rebuilt > settled);
    }
}

fn enablePrefetch(served: *StqServed, lead_rows: u8, n: u8, m: u8) !void {
    try served.engine.startPrefetch(PrefetchCredit.unmetered);
    served.m.prefetch_lead_rows = lead_rows;
    served.m.prefetch_n = n;
    served.m.prefetch_m = m;
}

/// Every pool of a layer: recency, residency, SLRU segments, and counters.
fn poolState(layer: anytype) ![]expert_cache.GroupCache {
    const gl = layer.grouped.?;
    const out = try testing.allocator.alloc(expert_cache.GroupCache, gl.groups.count);
    for (out, gl.caches[0..gl.groups.count]) |*o, c| {
        o.* = c;
        o.expert_to_slot = try testing.allocator.dupe(i32, c.expert_to_slot);
        o.slot_to_expert = try testing.allocator.dupe(u16, c.slot_to_expert);
        o.ages = try testing.allocator.dupe(u64, c.ages);
        o.ready = try testing.allocator.dupe(bool, c.ready);
        o.prefetch_seq = try testing.allocator.dupe(u64, c.prefetch_seq);
        o.segments = try testing.allocator.dupe(u8, c.segments);
    }
    return out;
}

fn freePoolState(pools: []expert_cache.GroupCache) void {
    for (pools) |c| {
        testing.allocator.free(c.expert_to_slot);
        testing.allocator.free(c.slot_to_expert);
        testing.allocator.free(c.ages);
        testing.allocator.free(c.ready);
        testing.allocator.free(c.prefetch_seq);
        testing.allocator.free(c.segments);
    }
    testing.allocator.free(pools);
}

fn expectPoolsAre(want: []const expert_cache.GroupCache, layer: anytype) !void {
    const gl = layer.grouped.?;
    for (want, gl.caches[0..gl.groups.count]) |w, c| {
        try testing.expectEqualSlices(i32, w.expert_to_slot, c.expert_to_slot);
        try testing.expectEqualSlices(u16, w.slot_to_expert, c.slot_to_expert);
        try testing.expectEqualSlices(u64, w.ages, c.ages);
        try testing.expectEqualSlices(bool, w.ready, c.ready);
        try testing.expectEqualSlices(u64, w.prefetch_seq, c.prefetch_seq);
        try testing.expectEqualSlices(u8, w.segments, c.segments);
        try testing.expectEqual(w.tick, c.tick);
        try testing.expectEqual(w.next_prefetch_seq, c.next_prefetch_seq);
        try testing.expectEqual(w.protected_count, c.protected_count);
    }
}

test "dsv41 stq: a route whose experts all hit copies no pool, and a route that fails leaves every pool's recency and residency as it was (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var pack: StqServed = undefined;
    try pack.init(dir, .bfloat16, true, false, 8, mlx.gpuStream());
    defer pack.deinit();
    const e = &pack.engine;
    const layer: u16 = 3;
    const state = &e.layers[layer];
    const routed = [_]u16{ 5, 1, 6, 1 };
    {
        var warm = try e.prepareHost(layer, &routed);
        warm.deinit();
    }
    const copies = e.cache_snapshots;
    {
        var hit = try e.prepareHost(layer, &routed);
        hit.deinit();
    }
    try testing.expectEqual(copies, e.cache_snapshots);

    // A slab still filling fails the route after its experts resolved.
    const slab = state.slabs[0].slab.?;
    const before_hit = try poolState(state);
    defer freePoolState(before_hit);
    e.drainPendingReaders();
    _ = try slab.tryBeginFill();
    try expectError(error.SlabFilling, e.prepareHost(layer, &routed));
    try testing.expectEqual(copies, e.cache_snapshots);
    try expectPoolsAre(before_hit, state);
    _ = try slab.publish();
    try slab.retire();

    // An expert whose slot is not ready is a miss: its pool is copied before the route moves it, and put back.
    const gl = state.grouped.?;
    const g = gl.groups.groupOf(1);
    gl.caches[g].ready[@intCast(gl.caches[g].expert_to_slot[1 - gl.groups.base[g]])] = false;
    const before_miss = try poolState(state);
    defer freePoolState(before_miss);
    _ = try slab.tryBeginFill();
    try expectError(error.SlabFilling, e.prepareHost(layer, &routed));
    try testing.expect(e.cache_snapshots > copies);
    try expectPoolsAre(before_miss, state);
    _ = try slab.publish();
    try slab.retire();

    var again = try e.prepareHost(layer, &routed);
    again.deinit();
}

test "dsv41 prefetch: experts read ahead leave the pool, the map and the slab bytes as a route to them does, and the route then hits (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    const s = mlx.gpuStream();
    var ahead: StqServed = undefined;
    try ahead.init(dir, .bfloat16, true, false, 4, s);
    defer ahead.deinit();
    try ahead.engine.startPrefetch(PrefetchCredit.unmetered);
    var routed: StqServed = undefined;
    try routed.init(dir, .bfloat16, true, false, 4, s);
    defer routed.deinit();
    const layer: u16 = 3;
    // Two rows of three ranked candidates; each asks for its first two: the experts 1 (both rows), 5 and 6.
    const cand = [_]u16{ 5, 1, 7, 1, 6, 2 };
    const ranked_scores = [_]f32{ 6, 5, 4, 3, 2, 1 };
    ahead.engine.prefetch(layer, &cand, &ranked_scores, 2, 3, 2);
    ahead.engine.prefetchWait(layer);
    {
        var p = try routed.engine.prepareHost(layer, &.{ 1, 5, 6 });
        p.deinit();
    }
    const a = &ahead.engine.layers[layer];
    const r = &routed.engine.layers[layer];
    const gl = a.grouped.?;
    for (0..gl.groups.count) |g| {
        try testing.expectEqualSlices(i32, r.grouped.?.caches[g].expert_to_slot, gl.caches[g].expert_to_slot);
        try testing.expectEqualSlices(u16, r.grouped.?.caches[g].slot_to_expert, gl.caches[g].slot_to_expert);
        try testing.expectEqualSlices(bool, r.grouped.?.caches[g].ready, gl.caches[g].ready);
    }
    for (a.slabs, r.slabs) |x, y| try testing.expectEqualSlices(u8, y.slab.?.bytes, x.slab.?.bytes);
    // The route to the same experts finds each in its slot and reads nothing.
    const filled = ahead.engine.fill_experts_total;
    var p = try ahead.engine.prepareHost(layer, &.{ 6, 5, 1 });
    p.deinit();
    try testing.expectEqual(filled, ahead.engine.fill_experts_total);
    try testing.expectEqual(@as(u64, 3), ahead.engine.prefetcher.?.experts_read.load(.monotonic));
    // Experts the pool holds are not read again, while remaining uncached candidates from `cand`
    // (`7`, `2`) are prefetched when requested.
    const held_cand = [_]u16{ 5, 1, 1, 6 };
    const held_scores = [_]f32{ 3.0, 2.0, 3.0, 2.0 };
    ahead.engine.prefetch(layer, &held_cand, &held_scores, 2, 2, 2);
    ahead.engine.prefetchWait(layer);
    try testing.expectEqual(@as(u64, 3), ahead.engine.prefetcher.?.experts_read.load(.monotonic));
    ahead.engine.prefetch(layer, &cand, &ranked_scores, 2, 3, 2);
    ahead.engine.prefetchWait(layer);
    try testing.expectEqual(@as(u64, 5), ahead.engine.prefetcher.?.experts_read.load(.monotonic));
}

test "dsv41 prefetch: decode steps and verify rounds with the pools read ahead give the bytes of a model that reads nothing ahead, through hits, misses and rebuilt layers (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    {
        const slots = 3;
        var plain: StqServed = undefined;
        try plain.init(dir, .bfloat16, true, true, slots, s);
        defer plain.deinit();
        // A credit of one expert a job, so most of what the rows want goes unread.
        var metered: StqServed = undefined;
        try metered.init(dir, .bfloat16, true, true, slots, s);
        defer metered.deinit();
        try enablePrefetch(&metered, 2, 8, 2);
        metered.engine.prefetcher.?.credit = oneExpertAJob(&metered.engine);
        const pa = try model.extend(plain.m, ids[0..20], .last);
        _ = mlx.mlx_array_free(pa);
        const pb = try model.extend(metered.m, ids[0..20], .last);
        _ = mlx.mlx_array_free(pb);
        var at: usize = 20;
        // (rows, accepted) of a verify round; 0 rows is a one-row decode step.
        for ([_][2]usize{ .{ 0, 0 }, .{ 3, 2 }, .{ 3, 0 }, .{ 3, 1 }, .{ 0, 0 } }) |round| {
            const a = if (round[0] == 0) try model.extend(plain.m, ids[at..][0..1], .all) else try fwd_mod.verify(plain.m, ids[at..][0..round[0]]);
            defer _ = mlx.mlx_array_free(a);
            const c = if (round[0] == 0) try model.extend(metered.m, ids[at..][0..1], .all) else try fwd_mod.verify(metered.m, ids[at..][0..round[0]]);
            defer _ = mlx.mlx_array_free(c);
            try expectSameBits(&sc, a, c);
            if (round[0] == 0) {
                at += 1;
            } else {
                try fwd_mod.finishVerify(plain.m, round[1]);
                try fwd_mod.finishVerify(metered.m, round[1]);
                at += round[1] + 1;
            }
        }
        const meter = metered.engine.prefetcher.?;
        try testing.expect(meter.experts_read.load(.monotonic) > 0);
        try testing.expect(meter.experts_skipped.load(.monotonic) > 0);
    }
}

/// A credit that grants every job the bytes of the layer's largest expert, however many jobs ran before it.
fn oneExpertAJob(engine: *const stream.Engine) PrefetchCredit {
    var widest: u64 = 0;
    for (0..engine.geometry.experts) |e| widest = @max(widest, engine.expertReadBytes(3, @intCast(e)));
    return .{ .pct = 0, .max_bps = 0, .target_layers = 1, .credit = std.math.inf(f64), .share = @floatFromInt(widest) };
}

test "dsv41 prefetch: the read-rate probe leaves the caches and the engine's counters as a load without it (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    const s = mlx.gpuStream();
    var plain: StqServed = undefined;
    try plain.init(dir, .bfloat16, true, false, 4, s);
    defer plain.deinit();
    var probed: StqServed = undefined;
    try probed.init(dir, .bfloat16, true, false, 4, s);
    defer probed.deinit();
    try plain.engine.warmCache();
    const reading = try probed.engine.probeReadRate();
    try testing.expect(reading.max_bps > 0);
    try probed.engine.warmCache();
    for (plain.engine.layers, probed.engine.layers) |a, b| {
        const ga = a.grouped orelse continue;
        for (ga.caches[0..ga.groups.count], b.grouped.?.caches[0..ga.groups.count]) |ca, cb| {
            try testing.expectEqualSlices(i32, ca.expert_to_slot, cb.expert_to_slot);
            try testing.expectEqualSlices(u16, ca.slot_to_expert, cb.slot_to_expert);
            try testing.expectEqualSlices(bool, ca.ready, cb.ready);
            try testing.expectEqualSlices(u64, ca.ages, cb.ages);
            try testing.expectEqual(ca.tick, cb.tick);
        }
        try testing.expectEqual(a.stats.fill_bytes, b.stats.fill_bytes);
    }
    try testing.expectEqual(plain.engine.fill_experts_total, probed.engine.fill_experts_total);
    try testing.expectEqual(plain.engine.fill_bytes_total, probed.engine.fill_bytes_total);
}

test "dsv41 prefetch: one-row decode steps follow row-1 prefetch policy and keep exact bytes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var plain: StqServed = undefined;
    try plain.init(dir, .bfloat16, true, false, 3, s);
    defer plain.deinit();
    var armed: StqServed = undefined;
    try armed.init(dir, .bfloat16, true, false, 3, s);
    defer armed.deinit();
    try enablePrefetch(&armed, 2, 8, 2);
    var at: usize = 0;
    for ([_]usize{ 20, 1, 1, 1, 1, 1, 1 }) |n| {
        const a = try model.extend(plain.m, ids[at..][0..n], .all);
        defer _ = mlx.mlx_array_free(a);
        const b = try model.extend(armed.m, ids[at..][0..n], .all);
        defer _ = mlx.mlx_array_free(b);
        try expectSameBits(&sc, a, b);
        at += n;
    }
    const tight = moe_mod.isTightResidency(armed.engine.plan.slots_per_layer, armed.engine.geometry.experts);
    if (moe_mod.prefetchRow1OnFor(armed.engine.cache_bias > 0, tight)) {
        try testing.expect(armed.engine.prefetcher.?.jobs_queued.load(.monotonic) > 0);
    } else {
        try testing.expectEqual(@as(u64, 0), armed.engine.prefetcher.?.jobs_queued.load(.monotonic));
    }
}

test "dsv41 prefetch: candidates the pool already holds queue no job, the rest queue one (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    const s = mlx.gpuStream();
    var served: StqServed = undefined;
    try served.init(dir, .bfloat16, true, false, 4, s);
    defer served.deinit();
    try served.engine.startPrefetch(PrefetchCredit.unmetered);
    const pf = served.engine.prefetcher.?;
    const layer: u16 = 3;
    served.engine.prefetch(layer, &.{ 5, 1, 1, 6 }, &.{ 4, 3, 2, 1 }, 2, 2, 2);
    served.engine.prefetchWait(layer);
    try testing.expectEqual(@as(u64, 1), pf.jobs_queued.load(.monotonic));
    const waited = pf.host_wait_ns.load(.monotonic);
    // The pool holds every candidate the rows ask for.
    served.engine.prefetch(layer, &.{ 5, 1, 1, 6 }, &.{ 4, 3, 2, 1 }, 2, 2, 2);
    try testing.expectEqual(@as(u32, 0), pf.live.load(.acquire));
    try testing.expectEqual(@as(u64, 1), pf.jobs_queued.load(.monotonic));
    served.engine.prefetchWait(layer);
    try testing.expectEqual(waited, pf.host_wait_ns.load(.monotonic));
    // Row 0 now lacks 7.
    served.engine.prefetch(layer, &.{ 5, 7, 1, 6 }, &.{ 4, 3, 2, 1 }, 2, 2, 2);
    served.engine.prefetchWait(layer);
    try testing.expectEqual(@as(u64, 2), pf.jobs_queued.load(.monotonic));
    try testing.expectEqual(@as(u64, 2), pf.jobs_run.load(.monotonic));
}

test "dsv41 prefetch: a layer that cannot be prefetched is not predicted (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var armed: StqServed = undefined;
    try armed.init(dir, .bfloat16, true, true, 3, s);
    defer armed.deinit();
    try enablePrefetch(&armed, 2, 8, 2);
    armed.engine.borrow_from = 2;
    for (2..armed.m.cfg.layers) |li| _ = try armed.engine.borrowLayer(@intCast(li));
    const before = moe_mod.shared().prefetch_predicted;
    const b = try model.extend(armed.m, ids[0..20], .last);
    defer _ = mlx.mlx_array_free(b);
    for ([_]usize{ 3, 3 }) |rows| {
        const y = try fwd_mod.verify(armed.m, ids[20..][0..rows]);
        defer _ = mlx.mlx_array_free(y);
        try fwd_mod.finishVerify(armed.m, 1);
    }
    try testing.expectEqual(before, moe_mod.shared().prefetch_predicted);
}

test "dsv41 prefetch: with no credit for one whole expert a round predicts nothing and queues nothing (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var starved: StqServed = undefined;
    try starved.init(dir, .bfloat16, true, true, 3, s);
    defer starved.deinit();
    try enablePrefetch(&starved, 2, 8, 2);
    // Demand alone fills the budget: the grant of every round is 0.
    starved.engine.prefetcher.?.credit = PrefetchCredit.init(65, 1e9, 4);
    starved.engine.prefetcher.?.credit.refill(std.time.ns_per_s, 1 << 40);
    const before = moe_mod.shared().prefetch_predicted;
    const b = try model.extend(starved.m, ids[0..20], .last);
    defer _ = mlx.mlx_array_free(b);
    for ([_]usize{ 3, 3 }) |rows| {
        const y = try fwd_mod.verify(starved.m, ids[20..][0..rows]);
        defer _ = mlx.mlx_array_free(y);
        try fwd_mod.finishVerify(starved.m, 1);
    }
    try testing.expectEqual(before, moe_mod.shared().prefetch_predicted);
    try testing.expectEqual(@as(u64, 0), starved.engine.prefetcher.?.jobs_queued.load(.monotonic));
}

test "dsv41 prefetch: fractional per-layer share still schedules jobs across target layers (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var frac: StqServed = undefined;
    try frac.init(dir, .bfloat16, true, true, 3, s);
    defer frac.deinit();
    try enablePrefetch(&frac, 2, 8, 2);
    // Keep speculative prefetch active across all target layers on this 3/8-cached tiny fixture so
    // the fractional per-layer credit accumulator reaches `min_bytes` without SpecGate cooldown,
    // and use lead=2 so `settleRecordAt`'s in-flight slab guard (`pred_visit > latest_visit`) allows dispatch.
    frac.m.route_spec_rebuilds = std.math.maxInt(u32);
    const pf = frac.engine.prefetcher.?;
    const target_layers = frac.engine.prefetchTargets(2);
    try testing.expect(target_layers >= 2);
    // Grant just enough for one expert across all target layers, so each layer's share is < min_bytes.
    const grant: f64 = @floatFromInt(pf.min_bytes);
    pf.credit = .{ .pct = 100, .max_bps = grant, .target_layers = @floatFromInt(target_layers), .credit = grant, .share = grant / @as(f64, @floatFromInt(target_layers)), .slice = 0 };
    try testing.expect(!pf.credit.affords(pf.min_bytes));
    const b = try model.extend(frac.m, ids[0..20], .last);
    defer _ = mlx.mlx_array_free(b);
    // Reset credit right before verify because prefill's endForward refilled it.
    pf.credit = .{ .pct = 100, .max_bps = grant, .target_layers = @floatFromInt(target_layers), .credit = grant, .share = grant / @as(f64, @floatFromInt(target_layers)), .slice = 0 };
    const y = try fwd_mod.verify(frac.m, ids[20..][0..3]);
    defer _ = mlx.mlx_array_free(y);
    try fwd_mod.finishVerify(frac.m, 1);
    frac.engine.prefetchQuiesce();
    try testing.expect(pf.jobs_queued.load(.monotonic) > 0);
}

test "dsv41 prefetch: a model that never started it predicts and queues nothing in verify rounds and gives the bytes of one that did (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var off: StqServed = undefined;
    try off.init(dir, .bfloat16, true, true, 3, s);
    defer off.deinit();
    var on: StqServed = undefined;
    try on.init(dir, .bfloat16, true, true, 3, s);
    defer on.deinit();
    try enablePrefetch(&on, 2, 8, 2);
    const a = try model.extend(off.m, ids[0..20], .last);
    defer _ = mlx.mlx_array_free(a);
    const b = try model.extend(on.m, ids[0..20], .last);
    defer _ = mlx.mlx_array_free(b);
    try expectSameBits(&sc, a, b);
    for ([_]usize{ 3, 3 }) |rows| {
        const before = moe_mod.shared().prefetch_predicted;
        const x = try fwd_mod.verify(off.m, ids[20..][0..rows]);
        defer _ = mlx.mlx_array_free(x);
        try testing.expectEqual(before, moe_mod.shared().prefetch_predicted);
        const y = try fwd_mod.verify(on.m, ids[20..][0..rows]);
        defer _ = mlx.mlx_array_free(y);
        try testing.expect(moe_mod.shared().prefetch_predicted > before);
        try expectSameBits(&sc, x, y);
        try fwd_mod.finishVerify(off.m, 1);
        try fwd_mod.finishVerify(on.m, 1);
    }
    try testing.expect(off.engine.prefetcher == null);
}

test "dsv41 drop: the STQ pack with experts dropped gives the logits of the full pools under the same router mask, bit for bit, and never reads or caches a dropped expert (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var d = try model_test.testDrop(8);
    defer d.deinit();
    // A cache that holds every kept expert, and one that streams through hits, misses and the union.
    for ([_]u64{ 8, 3 }) |slots| {
        var ref: StqServed = undefined;
        try ref.initDrop(dir, .bfloat16, true, false, slots, s, &d, false);
        defer ref.deinit();
        var cut: StqServed = undefined;
        try cut.initDrop(dir, .bfloat16, true, false, slots, s, &d, true);
        defer cut.deinit();
        // A pool that holds every expert serves them resident, with no union workspace to shrink.
        if (!ref.engine.plan.resident) {
            try testing.expect(cut.engine.plan.workspace_bytes < ref.engine.plan.workspace_bytes);
            var union_bytes: [2]usize = .{ 0, 0 };
            for ([_]*const stream.Engine{ &ref.engine, &cut.engine }, 0..) |e, k| {
                for (e.grouped_union) |operand| union_bytes[k] += operand.stride * operand.count;
            }
            try testing.expect(union_bytes[1] < union_bytes[0]);
        }
        try testing.expect(cut.engine.droppedBytes() > 0 and ref.engine.droppedBytes() == 0);
        var at: usize = 0;
        for ([_]usize{ 20, 1, 1, 3, 1, 9, 1 }) |n| {
            const take = @min(n, ids.len - at);
            if (take == 0) break;
            const a = try model.extend(ref.m, ids[at..][0..take], .all);
            defer _ = mlx.mlx_array_free(a);
            const b = try model.extend(cut.m, ids[at..][0..take], .all);
            defer _ = mlx.mlx_array_free(b);
            at += take;
            const ga = try model_test.hostRows(&sc, a);
            defer testing.allocator.free(ga);
            const gb = try model_test.hostRows(&sc, b);
            defer testing.allocator.free(gb);
            try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ga), std.mem.sliceAsBytes(gb));
        }
        for (cut.engine.layers, 0..) |layer, li| {
            const gl = layer.grouped orelse continue;
            for (0..gl.groups.count) |g| for (0..gl.groups.experts[g]) |local| {
                if (d.isDropped(li, gl.groups.base[g] + local)) try testing.expect(gl.caches[g].expert_to_slot[local] < 0);
            };
        }
        const gone: u16 = model_test.testDropIds(0)[0];
        try expectError(error.ExpertDropped, cut.engine.prepareHost(0, &.{gone}));
        try expectError(error.ExpertDropped, cut.engine.prepareHostWide(0, &.{ 1, gone }));
    }
}

/// A scratch pack: `fixture` linked in, plus an `expert_usage.json` that counts the experts `model_test.testDropIds` names
/// least used in each of `layers` layers. The caller frees the path.
fn usageDir(tmp: *testing.TmpDir, fixture: []const u8, layers: usize, experts: usize) ![:0]u8 {
    const io = std.Io.Threaded.global_single_threaded.io();
    try @import("../test_support.zig").linkPack(tmp, fixture);
    var json: std.ArrayList(u8) = .empty;
    defer json.deinit(testing.allocator);
    try json.appendSlice(testing.allocator, "{\"version\":1,\"source\":\"unit\",\"tokens\":1,\"top_k\":3,\"layers\":[");
    for (0..layers) |li| {
        try json.appendSlice(testing.allocator, if (li == 0) "[" else ",[");
        const gone = model_test.testDropIds(li);
        for (0..experts) |e| {
            var buf: [24]u8 = undefined;
            const least = std.mem.indexOfScalar(u16, &gone, @intCast(e)) != null;
            try json.appendSlice(testing.allocator, try std.fmt.bufPrint(&buf, "{s}{d}", .{ if (e == 0) "" else ",", if (least) @as(usize, 1) else 100 + e }));
        }
        try json.appendSlice(testing.allocator, "]");
    }
    try json.appendSlice(testing.allocator, "]}");
    try tmp.dir.writeFile(io, .{ .sub_path = expert_usage.file_name, .data = json.items });
    return tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
}

test "dsv41 drop: the transformer loads the pack's usage list, bills the smaller expert set and serves the masked logits (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try stqDir();
    const model_parse = @import("../model_parse.zig");
    const model_weights = @import("../model_weights.zig");
    const model_load_streaming = @import("../model_load/streaming.zig");
    const Trunk = @import("../trunk.zig").Trunk;
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try usageDir(&tmp, dir, 8, 8);
    defer testing.allocator.free(root);

    var config = try model_parse.parseConfig(io, testing.allocator, dir);
    defer config.deinit(testing.allocator);
    try testing.expect(config.drop_expert == 0 and config.keptExperts() == 8);
    var plain = config;
    config.drop_expert = 3;
    try testing.expectEqual(@as(u32, 5), config.keptExperts());
    // The plan counts the dropped experts out of the union workspace and of the budget's fixed bill.
    const full_plan = try model_load_streaming.planExpertStreamingWith(io, testing.allocator, &plain, root, 2 << 30, false, 0);
    const cut_plan = try model_load_streaming.planExpertStreamingWith(io, testing.allocator, &config, root, 2 << 30, false, 0);
    // The tiny pack fits the budget whole, so the bill is the resident one: every kept expert and its meta table.
    try testing.expect(full_plan.cache.resident and cut_plan.cache.resident);
    try testing.expect(cut_plan.cache.cache_bytes < full_plan.cache.cache_bytes);
    try testing.expect(cut_plan.resolved.ledger.?.cache_bytes < full_plan.resolved.ledger.?.cache_bytes);
    // A pack without the list refuses before any weight loads.
    try expectError(error.ExpertDropRefused, model_load_streaming.planExpertStreamingWith(io, testing.allocator, &config, dir, 2 << 30, false, 0));

    config.expert_streaming = true;
    config.expert_cache_bytes = 64 << 20;
    config.expert_source_dir = try testing.allocator.dupe(u8, root);
    config.test_skip_warm = true;
    var served: StqServed = undefined;
    var d = try model_test.testDrop(8);
    defer d.deinit();
    try served.initShell(dir, &config, 8, s, &d, true);
    defer served.deinit();
    var weights = try model_weights.loadWeightsForConfig(io, testing.allocator, dir, &config, false);
    defer weights.deinit();
    var xfm = try Trunk.init(io, testing.allocator, config, &weights);
    defer xfm.deinit();
    const engine = xfm.expert_stream.?;
    try testing.expect(engine.geometry.drop != null and engine.geometry.drop_n == 3 and engine.droppedBytes() > 0);

    var at: usize = 0;
    for ([_]usize{ 25, 1, 1, 3, 1 }) |n| {
        const take = @min(n, ids.len - at);
        const chunk = try sc.ints(@as([]const i32, @ptrCast(ids[at .. at + take])), &.{ 1, @intCast(take) });
        const logits = try xfm.forward(chunk);
        defer _ = mlx.mlx_array_free(logits);
        const want = blk: {
            const armed = served.m.arm(if (take == 1) .step else .prefill);
            defer armed.end();
            break :blk try model.extend(served.m, ids[at .. at + take], .last);
        };
        defer _ = mlx.mlx_array_free(want);
        at += take;
        const got = try model_test.hostRows(&sc, logits);
        defer testing.allocator.free(got);
        const exp = try model_test.hostRows(&sc, want);
        defer testing.allocator.free(exp);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(exp), std.mem.sliceAsBytes(got));
    }
}

test "dsv41 drop: a real STQ pack's headers and its usage file plan a drop of 8 and 16 without emptying a rate group (SUSHI_DSV41_REAL_PACK, SUSHI_DSV41_REAL_USAGE)" {
    const io = std.Io.Threaded.global_single_threaded.io();
    const pack = std.mem.span(std.c.getenv("SUSHI_DSV41_REAL_PACK") orelse return error.SkipZigTest);
    const usage = std.mem.span(std.c.getenv("SUSHI_DSV41_REAL_USAGE") orelse return error.SkipZigTest);
    const model_parse = @import("../model_parse.zig");
    const model_load_streaming = @import("../model_load/streaming.zig");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try @import("../test_support.zig").linkPack(&tmp, pack);
    var link: [1024]u8 = undefined;
    try tmp.dir.symLink(io, try std.fmt.bufPrint(&link, "{s}/{s}", .{ usage, expert_usage.file_name }), expert_usage.file_name, .{});
    const root = try tmp.dir.realPathFileAlloc(io, ".", testing.allocator);
    defer testing.allocator.free(root);
    var config = try model_parse.parseConfig(io, testing.allocator, pack);
    defer config.deinit(testing.allocator);
    const whole = try model_load_streaming.planExpertStreamingWith(io, testing.allocator, &config, root, 116 << 30, false, 0);
    for ([_]u16{ 8, 16 }) |n| {
        config.drop_expert = n;
        const cut = try model_load_streaming.planExpertStreamingWith(io, testing.allocator, &config, root, 116 << 30, false, 0);
        const freed = if (whole.cache.resident) whole.cache.cache_bytes - cut.cache.cache_bytes else whole.cache.workspace_bytes - cut.cache.workspace_bytes;
        if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("dsv41 drop {d}: resident {} -> {}, union workspace {d:.3} -> {d:.3} GB, expert cache {d:.3} -> {d:.3} GB, {d} -> {d} slots/layer\n", .{
            n,
            whole.cache.resident,
            cut.cache.resident,
            @as(f64, @floatFromInt(whole.cache.workspace_bytes)) / 1e9,
            @as(f64, @floatFromInt(cut.cache.workspace_bytes)) / 1e9,
            @as(f64, @floatFromInt(whole.cache.cache_bytes)) / 1e9,
            @as(f64, @floatFromInt(cut.cache.cache_bytes)) / 1e9,
            whole.cache.slots_per_layer,
            cut.cache.slots_per_layer,
        });
        try testing.expect(freed > 0);
    }
}

test "dsv41 stq shell: the transformer loads an STQ pack through the one loader and serves the model's logits (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try stqDir();
    const model_parse = @import("../model_parse.zig");
    const model_weights = @import("../model_weights.zig");
    const Trunk = @import("../trunk.zig").Trunk;
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);

    var config = try model_parse.parseConfig(io, testing.allocator, dir);
    defer config.deinit(testing.allocator);
    try testing.expect(arch_config.isOf(config, "dsv41") and config.expertStreamingRequired());
    try testing.expectEqual(@import("../expert_quant.zig").Layout.trellis_k4, config.expert_layout);
    config.expert_streaming = true;
    config.expert_cache_bytes = 64 << 20;
    config.expert_source_dir = try testing.allocator.dupe(u8, dir);
    config.test_skip_warm = true;

    var served: StqServed = undefined;
    try served.initShell(dir, &config, 8, s, null, false);
    defer served.deinit();

    var weights = try model_weights.loadWeightsForConfig(io, testing.allocator, dir, &config, false);
    defer weights.deinit();
    var xfm = try Trunk.init(io, testing.allocator, config, &weights);
    defer xfm.deinit();
    try testing.expect(dsv41_state.stqExpertsOf(&xfm) != null and dsv41_state.modelOf(&xfm).?.head.stq != null);

    var at: usize = 0;
    for ([_]usize{ 25, 1, 1, 3, 1 }) |n| {
        const take = @min(n, ids.len - at);
        const chunk = try sc.ints(@as([]const i32, @ptrCast(ids[at .. at + take])), &.{ 1, @intCast(take) });
        const logits = try xfm.forward(chunk);
        defer _ = mlx.mlx_array_free(logits);
        const want = blk: {
            const armed = served.m.arm(if (take == 1) .step else .prefill);
            defer armed.end();
            break :blk try model.extend(served.m, ids[at .. at + take], .last);
        };
        defer _ = mlx.mlx_array_free(want);
        at += take;
        const got = try model_test.hostRows(&sc, logits);
        defer testing.allocator.free(got);
        const exp = try model_test.hostRows(&sc, want);
        defer testing.allocator.free(exp);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(exp), std.mem.sliceAsBytes(got));
    }
}

test "dsv41 borrow: a released pool gives MLX its bytes back, its routes read the union with the same bytes out, and a restore reads its experts back (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var kept: StqServed = undefined;
    try kept.init(dir, .bfloat16, true, false, 3, s);
    defer kept.deinit();
    var lent: StqServed = undefined;
    try lent.init(dir, .bfloat16, true, false, 3, s);
    defer lent.deinit();
    const split = lent.m.ced_split.?;
    lent.engine.borrow_from = @intCast(split);
    var published: u64 = 0;
    lent.engine.borrow_publish = &published;
    lent.engine.publishBorrowable();
    var pools: u64 = 0;
    for (split..lent.m.cfg.layers) |li| pools += lent.engine.poolBytes(@intCast(li));
    try testing.expect(pools > 0);
    try testing.expectEqual(pools, published);

    var at: usize = 0;
    for ([_]usize{ 20, 9, 1, 1, 3, 1 }, 0..) |n, step| {
        const take = @min(n, ids.len - at);
        if (step == 1) {
            const li: u16 = @intCast(lent.m.cfg.layers - 1);
            const bytes = lent.engine.poolBytes(li);
            _ = mlx.mlx_synchronize(s);
            var before: usize = 0;
            _ = mlx.mlx_get_active_memory(&before);
            try testing.expectEqual(bytes, try lent.engine.borrowLayer(li));
            var after: usize = 0;
            _ = mlx.mlx_get_active_memory(&after);
            // MLX gets back no less than the ledger says. It may get a little more: its allocator hands a small array
            // (the pool's table) a buffer its pool already held, which can be larger than the array.
            try testing.expect(before - after >= bytes);
            try testing.expect(before - after - bytes < std.heap.pageSize());
            try testing.expectEqual(@as(u64, 0), lent.engine.poolBytes(li));
            try testing.expectEqual(pools - bytes, published);
        }
        if (step == 3) {
            const li: u16 = @intCast(lent.m.cfg.layers - 1);
            const saved = try testing.allocator.dupe(u16, lent.engine.layers[li].saved);
            defer testing.allocator.free(saved);
            try testing.expect(saved.len > 0);
            try lent.engine.restoreLayer(li);
            try testing.expectEqual(pools, published);
            const gl = lent.engine.layers[li].grouped.?;
            for (saved) |e| {
                const g = gl.groups.groupOf(e);
                const slot = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
                try testing.expect(slot >= 0 and gl.caches[g].ready[@intCast(slot)]);
            }
        }
        const a = try model.extend(kept.m, ids[at..][0..take], .last);
        defer _ = mlx.mlx_array_free(a);
        const b = try model.extend(lent.m, ids[at..][0..take], .last);
        defer _ = mlx.mlx_array_free(b);
        at += take;
        const ga = try model_test.hostRows(&sc, a);
        defer testing.allocator.free(ga);
        const gb = try model_test.hostRows(&sc, b);
        defer testing.allocator.free(gb);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ga), std.mem.sliceAsBytes(gb));
    }
}

const BorrowProbe = struct {
    var engine: ?*stream.Engine = null;
    var base: u64 = 0;

    /// A box whose free memory is `base` plus what the decoder pools have given back, less a resident pack's union.
    fn headroom(_: *const @import("../model.zig").ModelConfig) @import("../billing/policy.zig").Headroom {
        const e = engine.?;
        var lent: u64 = 0;
        for (e.borrow_from..e.layers.len) |li| lent += e.lentBytes(@intCast(li));
        const made = if (e.plan.resident and e.grouped_union.len != 0) e.unionBytes() else 0;
        return .{ .live = (base + lent) -| made };
    }
};

test "dsv41 borrow: a prefill short of memory releases the latest decoder pools, serves the same bytes, and decode reads them back (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try stqDir();
    const model_parse = @import("../model_parse.zig");
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var cfg = try model_parse.parseConfig(io, testing.allocator, dir);
    defer cfg.deinit(testing.allocator);
    var served: StqServed = undefined;
    try served.initShell(dir, &cfg, 8, s, null, false);
    defer served.deinit();
    const steps = [_]usize{ 25, 1, 1, 3, 1 };
    var want_rows: [steps.len][]f32 = undefined;
    var made: usize = 0;
    defer for (want_rows[0..made]) |r| testing.allocator.free(r);
    var at: usize = 0;
    for (steps, 0..) |n, i| {
        const take = @min(n, ids.len - at);
        const w = blk: {
            const armed = served.m.arm(if (take == 1) .step else .prefill);
            defer armed.end();
            break :blk try model.extend(served.m, ids[at .. at + take], .last);
        };
        defer _ = mlx.mlx_array_free(w);
        want_rows[i] = try model_test.hostRows(&sc, w);
        made = i + 1;
        at += take;
    }
    // A streamed pack, and a resident one whose first release also pays for the union workspace.
    for ([_]u64{ 3 * 8 * 256 * 128 * 3 * 64 / 128, 64 << 20 }) |cache_bytes| try borrowCase(dir, ids, &sc, &steps, &want_rows, cache_bytes);
}

fn borrowCase(dir: []const u8, ids: []const u32, sc: *Scope, steps: []const usize, want_rows: []const []f32, cache_bytes: u64) !void {
    const io = std.Io.Threaded.global_single_threaded.io();
    const model_parse = @import("../model_parse.zig");
    const model_weights = @import("../model_weights.zig");
    const Trunk = @import("../trunk.zig").Trunk;
    const borrow = @import("dsv41_borrow.zig");

    var config = try model_parse.parseConfig(io, testing.allocator, dir);
    defer config.deinit(testing.allocator);
    config.expert_streaming = true;
    config.expert_cache_bytes = cache_bytes;
    config.expert_source_dir = try testing.allocator.dupe(u8, dir);
    config.test_skip_warm = true;
    var weights = try model_weights.loadWeightsForConfig(io, testing.allocator, dir, &config, false);
    defer weights.deinit();
    var xfm = try Trunk.init(io, testing.allocator, config, &weights);
    defer xfm.deinit();
    const engine = xfm.expert_stream.?;
    const last: u16 = @intCast(cfg_mod.ofPtr(&config).?.layers - 1);
    try testing.expectEqual(@as(u16, @intCast(dsv41_state.modelOf(&xfm).?.ced_split.?)), engine.borrow_from);

    // The first chunk finds the need less one and a half of the last two pools: those two go, the rest stay.
    const first = steps[0];
    const need = borrow.prefillNeed(&dsv41_state.modelOf(&xfm).?.cfg, first, first);
    BorrowProbe.engine = engine;
    try testing.expectEqual(cache_bytes == 64 << 20, engine.plan.resident);
    BorrowProbe.base = need + engine.unionPending() - engine.poolBytes(last) - engine.poolBytes(last - 1) / 2;
    borrow.headroom_fn = &BorrowProbe.headroom;
    defer {
        borrow.headroom_fn = null;
        BorrowProbe.engine = null;
    }

    var at: usize = 0;
    for (steps, 0..) |n, step| {
        const take = @min(n, ids.len - at);
        // On Cooler the fixed decode cap (`cap_fixed_bytes`) exceeds the tiny fixture's 25-row wide bill; lift the
        // synthetic headroom on the first decode step so restore sees the room a real model's prefill leaves behind.
        if (step == 1) BorrowProbe.base = @max(BorrowProbe.base, borrow.prefillNeed(&dsv41_state.modelOf(&xfm).?.cfg, take, at + take) + engine.unionBytes());
        const chunk = try sc.ints(@as([]const i32, @ptrCast(ids[at .. at + take])), &.{ 1, @intCast(take) });
        const logits = try xfm.forward(chunk);
        defer _ = mlx.mlx_array_free(logits);
        for (engine.borrow_from..engine.layers.len) |li| {
            const lent = step == 0 and li + 2 >= engine.layers.len;
            try testing.expectEqual(lent, engine.isBorrowed(@intCast(li)));
        }
        at += take;
        const got = try model_test.hostRows(sc, logits);
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_rows[step]), std.mem.sliceAsBytes(got));
    }

    // A prefill that every pool cannot cover is refused before it releases anything.
    try xfm.resetCache();
    BorrowProbe.base = 0;
    const chunk = try sc.ints(@as([]const i32, @ptrCast(ids[0..first])), &.{ 1, @intCast(first) });
    try expectError(error.PrefillChunkDoesNotFit, xfm.forward(chunk));
    const refusal = @import("../forward_refusal.zig").take().?;
    try testing.expect(std.mem.startsWith(u8, refusal.text(), "This prompt ran out of GPU memory at the first chunk of its prefill.\n"));
    for (engine.borrow_from..engine.layers.len) |li| try testing.expect(!engine.isBorrowed(@intCast(li)));
}

fn expectSameStep(sc: *Scope, a: *model.Model, b: *model.Model, ids: []const u32) !void {
    const la = try model.extend(a, ids, .last);
    defer _ = mlx.mlx_array_free(la);
    const lb = try model.extend(b, ids, .last);
    defer _ = mlx.mlx_array_free(lb);
    const ga = try model_test.hostRows(sc, la);
    defer testing.allocator.free(ga);
    const gb = try model_test.hostRows(sc, lb);
    defer testing.allocator.free(gb);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(ga), std.mem.sliceAsBytes(gb));
}

test "dsv41 resident: a budget that holds every expert reads them all at load, makes no union workspace, and serves the streamed bytes with no route read (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var streamed: StqServed = undefined;
    try streamed.init(dir, .bfloat16, true, false, 3, s);
    defer streamed.deinit();
    var resident: StqServed = undefined;
    try resident.initBytes(dir, .bfloat16, true, false, 1 << 40, s);
    defer resident.deinit();
    const engine = &resident.engine;
    try testing.expect(engine.plan.resident and !streamed.engine.plan.resident);
    try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
    for (0..resident.m.cfg.layers) |li| try testing.expect(engine.residentRoute(@intCast(li)) != null);
    const loaded = engine.fill_bytes_total;
    try testing.expect(loaded > 0);

    // Until the load names the borrowing layers an engine lends nothing, which is what its borrow and its bill both read.
    try testing.expectEqual(@as(u64, 0), engine.borrowableBytes());
    const split = resident.m.ced_split.?;
    engine.borrow_from = @intCast(split);
    var pools: u64 = 0;
    for (split..resident.m.cfg.layers) |li| pools += engine.poolBytes(@intCast(li));
    try testing.expectEqual(pools - engine.unionBytes(), engine.borrowableBytes());
    const last: u16 = @intCast(resident.m.cfg.layers - 1);
    var at: usize = 0;
    for ([_]usize{ 20, 9, 1, 1, 3, 1 }, 0..) |n, step| {
        const take = @min(n, ids.len - at);
        if (step == 1) {
            // A release pays for the union workspace out of the pool it gives back, and its routes read the union.
            const pool = engine.poolBytes(last);
            try testing.expectEqual(pool, try engine.borrowLayer(last));
            try testing.expectEqual(@as(usize, stream.quant.component_count), engine.grouped_union.len);
            try testing.expect(engine.residentRoute(last) == null);
        }
        if (step == 3) {
            // The last restore drops the workspace and the layer maps its picks on the GPU again.
            try engine.restoreLayer(last);
            try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
            try testing.expect(engine.residentRoute(last) != null);
        }
        try expectSameStep(&sc, streamed.m, resident.m, ids[at..][0..take]);
        at += take;
        // Only the released layer's picks and its restore read the SSD.
        if (step == 0) try testing.expectEqual(loaded, engine.fill_bytes_total);
    }
}

test "dsv41 resident: a decode-width layer runs the shared expert on the routed launches and writes its stream in the reduce, the separate chain's bytes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    // The serving geometry's prepared chain is the one the shared expert rides.
    exl3.rate_groups.preparedForcePtr().* = true;
    defer exl3.rate_groups.preparedForcePtr().* = null;
    // The waiting schedule runs the shared expert as a chain of its own.
    var separate: StqServed = undefined;
    try separate.init(dir, .bfloat16, true, false, 3, s);
    defer separate.deinit();
    separate.m.route_spec = false;
    var resident: StqServed = undefined;
    try resident.initBytes(dir, .bfloat16, true, false, 1 << 40, s);
    defer resident.deinit();
    const rides0 = moe_mod.shared().shared_rides;
    const folded0 = moe_mod.shared().expands_folded;
    var at: usize = 0;
    for ([_]usize{ 20, 1, 1, 3, 1, 16, 1 }) |n| {
        const take = @min(n, ids.len - at);
        if (take == 0) break;
        const a = try model.extend(separate.m, ids[at..][0..take], .all);
        defer _ = mlx.mlx_array_free(a);
        const b = try model.extend(resident.m, ids[at..][0..take], .all);
        defer _ = mlx.mlx_array_free(b);
        at += take;
        try expectSameBits(&sc, a, b);
    }
    try testing.expect(moe_mod.shared().shared_rides > rides0);
    // A GPU whose f32 matmul is true f32 fails the expand kernel's probe and keeps the chain, so no layer folds.
    try testing.expectEqual(@import("dsv41_kernels.zig").hcExpandProbed(), moe_mod.shared().expands_folded > folded0);
}

/// A resident pair, streamed and resident, of the tiny STQ pack, the resident one releasable from its CED split.
const ResidentPair = struct {
    streamed: StqServed,
    resident: StqServed,

    fn init(self: *ResidentPair, dir: []const u8, s: mlx.mlx_stream) !void {
        try self.streamed.init(dir, .bfloat16, true, false, 3, s);
        errdefer self.streamed.deinit();
        try self.resident.initBytes(dir, .bfloat16, true, false, 1 << 40, s);
        self.resident.engine.borrow_from = @intCast(self.resident.m.ced_split.?);
    }
    fn deinit(self: *ResidentPair) void {
        self.resident.deinit();
        self.streamed.deinit();
    }
    fn last(self: *ResidentPair) u16 {
        return @intCast(self.resident.m.cfg.layers - 1);
    }
};

/// Arms checked call `k`, runs `op` on `engine`'s last layer, disarms and drops what the fault left latched. The
/// result is the error `op` returned, null when it completed; the fault must have fired.
fn faulted(engine: *stream.Engine, k: u64, comptime op: fn (*stream.Engine, u16) anyerror!void) !?anyerror {
    mlx.fault.arm(k);
    const r = op(engine, @intCast(engine.layers.len - 1));
    mlx.fault.disarm();
    var msg: [300]u8 = undefined;
    _ = mlx.takeError(&msg);
    try testing.expect(mlx.fault.didFire());
    r catch |e| return @as(?anyerror, e);
    return null;
}

const LayerOps = struct {
    fn borrow(e: *stream.Engine, li: u16) anyerror!void {
        _ = try e.borrowLayer(li);
    }
    fn borrowLast(e: *stream.Engine) anyerror!void {
        try borrow(e, @intCast(e.layers.len - 1));
    }
};

test "dsv41 borrow: a release that fails at any checked call leaves the layer holding its pool and map, never released with no union workspace, and the next prefill serves (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var pair: ResidentPair = undefined;
    try pair.init(dir, s);
    defer pair.deinit();
    const engine = &pair.resident.engine;
    const last = pair.last();
    const pool = engine.poolBytes(last);

    mlx.fault.sitesPtr().* = .{ .lasts = false };
    defer mlx.fault.sitesPtr().* = .{};
    const points = try mlx.sweepPoints(testing.allocator, mlx.fault.sitesPtr(), engine, LayerOps.borrowLast);
    defer testing.allocator.free(points);
    try engine.restoreLayer(last);
    var first_failure: ?u64 = null;
    for (points) |k| {
        if (try faulted(engine, k, LayerOps.borrow)) |_| {
            if (first_failure == null) first_failure = k;
            try testing.expect(!engine.isBorrowed(last));
            try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
            try testing.expectEqual(pool, engine.poolBytes(last));
            try testing.expect(engine.residentRoute(last) != null);
        } else {
            try testing.expect(engine.isBorrowed(last));
            try testing.expectEqual(@as(usize, stream.quant.component_count), engine.grouped_union.len);
        }
        try engine.restoreLayer(last);
    }

    // A failed release is the last thing a request did; the next one's prefill finds room and borrows nothing.
    try testing.expect(try faulted(engine, first_failure.?, LayerOps.borrow) != null);
    try expectSameStep(&sc, pair.streamed.m, pair.resident.m, ids[0..25]);
}

test "dsv41 borrow: a layer left released with no union workspace is healed before the next forward, which serves, and the forward is refused by name when neither the workspace nor the pool can be made (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const io = std.Io.Threaded.global_single_threaded.io();
    const dir = try stqDir();
    const model_parse = @import("../model_parse.zig");
    const model_weights = @import("../model_weights.zig");
    const Trunk = @import("../trunk.zig").Trunk;
    const borrow = @import("dsv41_borrow.zig");
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);

    var config = try model_parse.parseConfig(io, testing.allocator, dir);
    defer config.deinit(testing.allocator);
    config.expert_streaming = true;
    config.expert_cache_bytes = 64 << 20;
    config.expert_source_dir = try testing.allocator.dupe(u8, dir);
    config.test_skip_warm = true;
    var served: StqServed = undefined;
    try served.initShell(dir, &config, 8, s, null, false);
    defer served.deinit();
    var weights = try model_weights.loadWeightsForConfig(io, testing.allocator, dir, &config, false);
    defer weights.deinit();
    var xfm = try Trunk.init(io, testing.allocator, config, &weights);
    defer xfm.deinit();
    const engine = xfm.expert_stream.?;
    try testing.expect(engine.plan.resident);
    const last: u16 = @intCast(cfg_mod.ofPtr(&config).?.layers - 1);
    const first = 25;
    const chunk = try sc.ints(@as([]const i32, @ptrCast(ids[0..first])), &.{ 1, first });
    const want = blk: {
        const armed = served.m.arm(.prefill);
        defer armed.end();
        break :blk try model.extend(served.m, ids[0..first], .last);
    };
    defer _ = mlx.mlx_array_free(want);
    const exp = try model_test.hostRows(&sc, want);
    defer testing.allocator.free(exp);
    // The next request finds room for its whole prefill: it borrows nothing.
    BorrowProbe.engine = engine;
    BorrowProbe.base = 1 << 40;
    borrow.headroom_fn = &BorrowProbe.headroom;
    defer {
        borrow.headroom_fn = null;
        BorrowProbe.engine = null;
    }
    const gpa = engine.allocator;
    defer engine.allocator = gpa;

    // Every allocation from the swept one on fails, so a release whose workspace fails cannot take its pool back either.
    var stranded: usize = 0;
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = testing.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        engine.allocator = failing.allocator();
        const r = engine.borrowLayer(last);
        engine.allocator = gpa;
        if (r) |_| {
            try engine.restoreLayer(last);
            break;
        } else |_| {}
        if (!engine.isBorrowed(last)) continue;
        try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
        stranded += 1;
        const saved = engine.layers[last].saved.len;
        try xfm.resetCache();
        var none = testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
        engine.allocator = none.allocator();
        try expectError(error.ReleasedLayerHasNoUnion, xfm.forward(chunk));
        engine.allocator = gpa;
        try testing.expect(engine.isBorrowed(last));
        try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
        try testing.expectEqual(saved, engine.layers[last].saved.len);

        try xfm.resetCache();
        const logits = try xfm.forward(chunk);
        defer _ = mlx.mlx_array_free(logits);
        const got = try model_test.hostRows(&sc, logits);
        defer testing.allocator.free(got);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(exp), std.mem.sliceAsBytes(got));
        try engine.restoreLayer(last);
        try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
    }
    try testing.expect(stranded > 0);
}

test "dsv41 borrow: a restore whose allocation fails at any point leaves the layer released with its union workspace and its experts remembered, and the next restore completes (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var pair: ResidentPair = undefined;
    try pair.init(dir, s);
    defer pair.deinit();
    const engine = &pair.resident.engine;
    const last = pair.last();
    const pool = engine.poolBytes(last);
    const gpa = engine.allocator;
    defer engine.allocator = gpa;

    // The restore's allocations fail one at a time, the pool's, the refill's and the resident map's, until none does.
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        _ = try engine.borrowLayer(last);
        const saved = engine.layers[last].saved.len;
        var failing = testing.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        engine.allocator = failing.allocator();
        const r = engine.restoreLayer(last);
        engine.allocator = gpa;
        if (r) |_| {
            try testing.expect(!failing.has_induced_failure);
            break;
        } else |_| {
            try testing.expect(engine.isBorrowed(last));
            try testing.expectEqual(@as(usize, stream.quant.component_count), engine.grouped_union.len);
            try testing.expectEqual(saved, engine.layers[last].saved.len);
            try testing.expectEqual(@as(u64, 0), engine.poolBytes(last));
            try engine.restoreLayer(last);
        }
        try testing.expect(!engine.isBorrowed(last));
        try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
        try testing.expectEqual(pool, engine.poolBytes(last));
        try testing.expect(engine.residentRoute(last) != null);
    }
    try testing.expect(fail_index > 0);
    try testing.expect(!engine.isBorrowed(last) and engine.residentRoute(last) != null);
    try expectSameStep(&sc, pair.streamed.m, pair.resident.m, ids[0..25]);
}

test "dsv41 drop: a budget that holds the kept experts alone serves them resident, and a dropped id is in no pool and no map (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var d = try model_test.testDrop(8);
    defer d.deinit();
    // The bytes that hold every expert, and every kept one.
    var whole: StqServed = undefined;
    try whole.initBytesDrop(dir, .bfloat16, true, false, 1 << 40, s, &d, false);
    const all_bytes = whole.engine.store.quantized.?.shape().all_bytes;
    whole.deinit();
    var kept: StqServed = undefined;
    try kept.initBytesDrop(dir, .bfloat16, true, false, 1 << 40, s, &d, true);
    const kept_bytes = kept.engine.store.quantized.?.shape().all_bytes;
    kept.deinit();
    try testing.expect(kept_bytes < all_bytes);

    // Without the drop billed the budget is short of resident; with it, it holds.
    var streamed: StqServed = undefined;
    try streamed.initBytesDrop(dir, .bfloat16, true, false, kept_bytes, s, &d, false);
    defer streamed.deinit();
    try testing.expect(!streamed.engine.plan.resident);
    var resident: StqServed = undefined;
    try resident.initBytesDrop(dir, .bfloat16, true, false, kept_bytes, s, &d, true);
    defer resident.deinit();
    const engine = &resident.engine;
    try testing.expect(engine.plan.resident and engine.plan.cache_bytes == kept_bytes);
    try testing.expectEqual(@as(usize, 0), engine.grouped_union.len);
    for (engine.layers, 0..) |layer, li| {
        const gl = layer.grouped orelse continue;
        try testing.expect(engine.residentRoute(@intCast(li)) != null);
        var pooled: u32 = 0;
        for (0..gl.groups.count) |g| {
            try testing.expectEqual(@as(u32, gl.groups.keptOf(g)), gl.slots[g]);
            pooled += gl.slots[g];
            for (0..gl.groups.experts[g]) |local| {
                const gone = d.isDropped(li, gl.groups.base[g] + local);
                try testing.expectEqual(gone, gl.caches[g].expert_to_slot[local] < 0);
            }
        }
        try testing.expectEqual(@as(u32, 5), pooled);
        const map = try sc_mod.hostI32(layer.resident_map);
        var seen: [8]bool = @splat(false);
        for (map, 0..) |slot, e| {
            if (d.isDropped(li, e)) {
                try testing.expectEqual(@as(i32, -1), slot);
            } else {
                try testing.expect(slot >= 0 and slot < pooled and !seen[@intCast(slot)]);
                seen[@intCast(slot)] = true;
            }
        }
    }
    var at: usize = 0;
    for ([_]usize{ 20, 9, 1, 1, 3, 1 }) |n| {
        const take = @min(n, ids.len - at);
        try expectSameStep(&sc, streamed.m, resident.m, ids[at..][0..take]);
        at += take;
    }
}

test "dsv41 lossy pick: on rate-grouped layers a missed expert takes the best pooled one within the tolerance, from any group, and nothing at 0 (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var served: StqServed = undefined;
    try served.init(dir, .bfloat16, true, false, 3, s);
    defer served.deinit();
    const engine = &served.engine;
    const warm = try model.extend(served.m, ids[0..20], .last);
    _ = mlx.mlx_array_free(warm);

    const E = served.m.cfg.experts;
    const gl = engine.layers[0].grouped.?;
    var missed: ?u16 = null;
    var pooled: ?u16 = null;
    for (0..E) |e| {
        const g = gl.groups.groupOf(@intCast(e));
        const slot = gl.caches[g].expert_to_slot[e - gl.groups.base[g]];
        if (slot >= 0 and gl.caches[g].ready[@intCast(slot)]) {
            if (pooled == null or (missed != null and gl.groups.groupOf(pooled.?) == gl.groups.groupOf(missed.?))) pooled = @intCast(e);
        } else if (missed == null) missed = @intCast(e);
    }
    const m_id = missed.?;
    const p_id = pooled.?;
    var scores = try testing.allocator.alloc(f32, E);
    defer testing.allocator.free(scores);
    for ([_]struct { tol: f32, pooled_ratio: f32, swaps: u32 }{
        .{ .tol = 0, .pooled_ratio = 0.99, .swaps = 0 },
        .{ .tol = 0.2, .pooled_ratio = 0.7, .swaps = 0 },
        .{ .tol = 0.2, .pooled_ratio = 0.9, .swaps = 1 },
    }) |case| {
        @memset(scores, -20);
        scores[m_id] = 0;
        scores[p_id] = @log(case.pooled_ratio);
        var row = [_]u16{m_id};
        const before = engine.swapped_ids;
        try testing.expectEqual(case.swaps, try engine.swapGroupedMisses(0, &row, scores, case.tol, 1));
        try testing.expectEqual(if (case.swaps == 1) p_id else m_id, row[0]);
        try testing.expectEqual(before + case.swaps, engine.swapped_ids);
    }

    // Through the forward the pick engages at decode width; at 0 the counter never moves.
    const saved = expert_plan.shared().pick_tolerance;
    defer expert_plan.shared().pick_tolerance = saved;
    var at: usize = 20;
    for ([_]f32{ 0, 0.6 }) |tol| {
        expert_plan.shared().pick_tolerance = tol;
        const seen = engine.swap_seen_ids;
        for (0..6) |_| {
            const out = try model.extend(served.m, ids[at..][0..1], .last);
            _ = mlx.mlx_array_free(out);
            at += 1;
        }
        try testing.expectEqual(tol > 0, engine.swap_seen_ids > seen);
    }

    // A DSpark verify block (2..16 rows) picks too; a wider span (prefill) stays exact.
    expert_plan.shared().pick_tolerance = 0.6;
    for ([_]struct { rows: usize, acts: bool }{ .{ .rows = 3, .acts = true }, .{ .rows = 17, .acts = false } }) |case| {
        const seen = engine.swap_seen_ids;
        // `.all` keeps a wide pass whole: the CED tail of a `.last` pass is a decode-width span on its own.
        const out = try model.extendSpan(served.m, ids[0..case.rows], .all, 64);
        _ = mlx.mlx_array_free(out);
        try testing.expectEqual(case.acts, engine.swap_seen_ids > seen);
    }
}

/// ||a - t|| / ||t||.
fn relErr(a: []const f32, t: []const f32) f64 {
    var d: f64 = 0;
    var n: f64 = 0;
    for (a, t) |x, y| {
        d += (@as(f64, x) - y) * (@as(f64, x) - y);
        n += @as(f64, y) * y;
    }
    return @sqrt(d / n);
}

const F16_ULP: f64 = 0x1p-10;

/// How far the served path's relative error may sit above the twin's: a quarter f16 ulp, the scale these traces' errors sit at.
/// Where the twin's f32 matmul is true f32 (no matrix units, or TF32 off) the twin is exact and the served path's error is
/// the trunk linears' f16 prepared input alone, as large as on the matrix units (a TF32 twin carries its own): only the
/// cap holds.
const NO_WORSE_F16_ULPS = 0.25;

test "dsv41 stq: the served path is no farther from the f32 CPU truth than the GPU twin, layers 0 to 4 (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    // Pin the f16 prepared-input arm for the NO_WORSE_F16_ULPS / 2e-2 contract; INT8 NAX prefill is checked below.
    const was_i8 = exl3.kernels.int8PrefillForcePtr().*;
    exl3.kernels.int8PrefillForcePtr().* = false;
    defer exl3.kernels.int8PrefillForcePtr().* = was_i8;
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const gs = mlx.gpuStream();
    const cs = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, gs);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    w_mod.shared().exact_matmul = true;
    var truth_src: StqServed = undefined;
    try truth_src.initOwned(dir, .float32, false, false, 8, cs);
    defer truth_src.deinit();
    try denseTwin(&sc, truth_src.m, dir);
    truth_src.m.fused = false;
    var tt: w_mod.Trace = .{ .gpa = testing.allocator };
    defer tt.deinit();
    truth_src.m.trace = &tt;
    const tl = try model.extendSpan(truth_src.m, ids, .all, 64);
    truth_src.m.trace = null;
    defer _ = mlx.mlx_array_free(tl);
    w_mod.shared().exact_matmul = false;

    var twin_src: StqServed = undefined;
    try twin_src.initOwned(dir, .float32, false, false, 8, gs);
    defer twin_src.deinit();
    try denseTwin(&sc, twin_src.m, dir);
    twin_src.m.fused = false;
    var wt: w_mod.Trace = .{ .gpa = testing.allocator };
    defer wt.deinit();
    twin_src.m.trace = &wt;
    const wl = try model.extendSpan(twin_src.m, ids, .all, 64);
    twin_src.m.trace = null;
    defer _ = mlx.mlx_array_free(wl);

    var served: StqServed = undefined;
    try served.init(dir, .float32, false, false, 8, gs);
    defer served.deinit();
    served.m.fused = false;
    var st: w_mod.Trace = .{ .gpa = testing.allocator };
    defer st.deinit();
    served.m.trace = &st;
    const sl = try model.extendSpan(served.m, ids, .all, 64);
    served.m.trace = null;
    defer _ = mlx.mlx_array_free(sl);

    // Under TF32, verify every layer up to the first verified top-k near-tie flip (`layerFlipKind` checks
    // `expectTie` on any flipped index/cand pick and `routeRowDiffers` on any flipped route pick), plus
    // every pre-flip trace on the flipped layer itself (`attn_in`/`sa_q`/`sa_kv` for an attention-selection
    // flip, or `attn_in`/`attn`/`ffn_in` for a router-only flip so `attn` is never dropped).
    var first_flip: usize = 5;
    var first_flip_kind: LayerFlip = .none;
    for (0..5) |li| {
        const fk = try layerFlipKind(&sc, served.m, li, &st, &tt, ids.len);
        if (fk != .none) {
            first_flip = li;
            first_flip_kind = fk;
            break;
        }
    }
    for (0..5) |li| {
        if (li > first_flip) break;
        const names: []const []const u8 = if (li == first_flip) switch (first_flip_kind) {
            .attn => &.{ "attn_in", "sa_q", "sa_kv" },
            .route => &.{ "attn_in", "attn", "ffn_in" },
            .none => unreachable,
        } else &.{ "attn_in", "attn", "ffn", "stream" };
        for (names) |nm| {
            var nb: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}_{d}", .{ nm, li });
            const t = try traceOf(&sc, &tt, name);
            defer testing.allocator.free(t);
            const a = try traceOf(&sc, &wt, name);
            defer testing.allocator.free(a);
            const b = try traceOf(&sc, &st, name);
            defer testing.allocator.free(b);
            const twin_err = relErr(a, t);
            const served_err = relErr(b, t);
            if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("dsv41 stq truth {s}: twin {e:.3} served {e:.3}\n", .{ name, twin_err, served_err });
            const near_twin = !mlx.engine.tf32Units() or served_err <= twin_err + NO_WORSE_F16_ULPS * F16_ULP;
            try testing.expect(near_twin and served_err < 2e-2);
        }
    }

    // With exact f32 attention/indexer matmuls (`exact_matmul = true`, no TF32 near-tie flips), all 5 layers
    // (`0..4`) must have zero selection/route flips and hold the strict `< 2e-2` bound against exact f32 truth.
    if (first_flip < 5) {
        w_mod.shared().exact_matmul = true;
        defer w_mod.shared().exact_matmul = false;
        var exact_served: StqServed = undefined;
        try exact_served.initOwned(dir, .float32, false, false, 8, gs);
        defer exact_served.deinit();
        exact_served.m.fused = false;
        var est: w_mod.Trace = .{ .gpa = testing.allocator };
        defer est.deinit();
        exact_served.m.trace = &est;
        const esl = try model.extendSpan(exact_served.m, ids, .all, 64);
        exact_served.m.trace = null;
        defer _ = mlx.mlx_array_free(esl);
        for (0..5) |li| try testing.expectEqual(LayerFlip.none, try layerFlipKind(&sc, exact_served.m, li, &est, &tt, ids.len));
        for (0..5) |li| for ([_][]const u8{ "attn_in", "attn", "ffn", "stream" }) |nm| {
            var nb: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&nb, "{s}_{d}", .{ nm, li });
            const t = try traceOf(&sc, &tt, name);
            defer testing.allocator.free(t);
            const b = try traceOf(&sc, &est, name);
            defer testing.allocator.free(b);
            const exact_err = relErr(b, t);
            if (std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null) std.debug.print("dsv41 stq exact truth {s}: served {e:.3}\n", .{ name, exact_err });
            try testing.expect(exact_err < 2e-2);
        };
    }
}

/// INT8 NAX prefill parity bounds: per-128 Hadamard activation quantization and fixed codebook weight quantization
/// add ~1.1% RMS per linear, compounding across attention (`wq_a/b`, `wkv`, grouped `wo_a`, `wo_b`) and FFN.
const INT8_SINGLE_LINEAR_BAR: f64 = 1.8e-2;
const INT8_CHAINED_Q_BAR: f64 = 2.5e-2;
const INT8_ATTN_OUT_BAR: f64 = 3.0e-2;
const INT8_ATTN_BAR: f64 = 3.5e-2;
const INT8_FFN_UNFLIPPED_BAR: f64 = 4.5e-2;
const INT8_ROUTE_TIE: f64 = 2.5e-2;

test "dsv41 stq: default INT8 NAX prefill holds per-layer trace, streaming bit-identity, and logits parity (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    if (!exl3.kernels.int8PrefillActive()) return error.SkipZigTest;
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const gs = mlx.gpuStream();
    const cs = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, gs);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    // Ordinary prefill uses the default projection mode, independent of the joined verify ceiling.
    try testing.expect(ids.len > exl3.project_rows.rowsMax(.{}) and ids.len > exl3.kernels.DECODE_ROWS_MAX);
    try testing.expect(ids.len > exl3.project_rows.ROW32_I8_MAX);

    var tt: w_mod.Trace = .{ .gpa = testing.allocator };
    defer tt.deinit();
    const truth_logits = blk: {
        w_mod.shared().exact_matmul = true;
        defer w_mod.shared().exact_matmul = false;
        var truth_src: StqServed = undefined;
        try truth_src.initOwned(dir, .float32, false, false, 8, cs);
        defer truth_src.deinit();
        try denseTwin(&sc, truth_src.m, dir);
        truth_src.m.fused = false;
        truth_src.m.trace = &tt;
        const tl = try model.extendSpan(truth_src.m, ids, .all, 64);
        truth_src.m.trace = null;
        defer _ = mlx.mlx_array_free(tl);
        break :blk try model_test.hostRows(&sc, tl);
    };
    defer testing.allocator.free(truth_logits);

    var resident: StqServed = undefined;
    try resident.init(dir, .float32, false, false, 8, gs);
    defer resident.deinit();
    try testing.expect(resident.m.layers[0].wq_b.stq != null and resident.m.layers[0].wo_a.stq != null and resident.m.head.stq != null);
    resident.m.fused = false;
    var st: w_mod.Trace = .{ .gpa = testing.allocator };
    defer st.deinit();
    resident.m.trace = &st;
    const sl = try model.extendSpan(resident.m, ids, .all, 64);
    resident.m.trace = null;
    defer _ = mlx.mlx_array_free(sl);
    const got_logits = try model_test.hostRows(&sc, sl);
    defer testing.allocator.free(got_logits);

    // Streamed experts (3 slots) under default INT8 NAX prefill must reproduce the resident run bit for bit.
    var streamed: StqServed = undefined;
    try streamed.init(dir, .float32, false, false, 3, gs);
    defer streamed.deinit();
    streamed.m.fused = false;
    const sl3 = try model.extendSpan(streamed.m, ids, .all, 64);
    defer _ = mlx.mlx_array_free(sl3);
    const got_streamed = try model_test.hostRows(&sc, sl3);
    defer testing.allocator.free(got_streamed);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(got_logits), std.mem.sliceAsBytes(got_streamed));

    // Layer-0 pre-routing traces cover every attention trunk linear (`wq_a`, `wq_b`, `wkv`, grouped `wo_a`, `wo_b`).
    const report = std.c.getenv("SUSHI_DSV41_STQ_REPORT") != null;
    for ([_]struct { name: []const u8, max_err: f64, min_cos: f64 }{
        .{ .name = "attn_in_0", .max_err = 1e-4, .min_cos = 0.999999 },
        .{ .name = "sa_kv_0", .max_err = INT8_SINGLE_LINEAR_BAR, .min_cos = 0.9998 },
        .{ .name = "sa_q_0", .max_err = INT8_CHAINED_Q_BAR, .min_cos = 0.9995 },
        .{ .name = "sa_o_0", .max_err = INT8_ATTN_OUT_BAR, .min_cos = 0.9995 },
        .{ .name = "attn_0", .max_err = INT8_ATTN_BAR, .min_cos = 0.999 },
    }) |chk| {
        const t = try traceOf(&sc, &tt, chk.name);
        defer testing.allocator.free(t);
        const b = try traceOf(&sc, &st, chk.name);
        defer testing.allocator.free(b);
        for (b) |v| try testing.expect(std.math.isFinite(v));
        const err = relErr(b, t);
        const cos = cosine(b, t);
        if (report) std.debug.print("dsv41 stq int8 {s}: relErr {e:.3} cosine {d:.6}\n", .{ chk.name, err, cos });
        try testing.expect(err < chk.max_err and cos > chk.min_cos);
    }

    // Layer-0 routing & FFN: every row picks its own top-k, any flip is a near-tie within INT8 score movement,
    // and unflipped rows hold the compounded FFN bound.
    const ffn0_t = try traceOf(&sc, &tt, "ffn_0");
    defer testing.allocator.free(ffn0_t);
    const ffn0_s = try traceOf(&sc, &st, "ffn_0");
    defer testing.allocator.free(ffn0_s);
    const d_dim = resident.m.cfg.dim;
    var same_routes: usize = 0;
    var sq_clean: f64 = 0;
    var norm_clean: f64 = 0;
    var rx_layer = try RouteLayer.load(&sc, resident.m, 0, &st);
    defer rx_layer.deinit();
    var rt_layer = try RouteLayer.load(&sc, resident.m, 0, &tt);
    defer rt_layer.deinit();
    for (0..ids.len) |row| {
        const rx = rx_layer.rowAt(row);
        const rt = rt_layer.rowAt(row);
        try testing.expect(rx.isTopK() and rt.isTopK());
        var same = rx.k == rt.k;
        for (rx.picks[0..rx.k]) |p| same = same and rt.isPick(p);
        if (same) {
            same_routes += 1;
            for (ffn0_s[row * d_dim ..][0..d_dim], ffn0_t[row * d_dim ..][0..d_dim]) |u, v| {
                sq_clean += (@as(f64, u) - v) * (@as(f64, u) - v);
                norm_clean += @as(f64, v) * v;
            }
        } else {
            var dev: f64 = 0;
            for (rx.sel[0..rx.n], rt.sel[0..rt.n]) |u, v| dev = @max(dev, @abs(u - v));
            try testing.expect(dev <= INT8_ROUTE_TIE and rt.margin() <= INT8_ROUTE_TIE);
        }
    }
    try testing.expect(same_routes * 5 >= ids.len * 4);
    const clean_ffn_err = @sqrt(sq_clean / norm_clean);
    if (report) std.debug.print("dsv41 stq int8 ffn_0: same_routes {d}/{d} clean_relErr {e:.3}\n", .{ same_routes, ids.len, clean_ffn_err });
    try testing.expect(clean_ffn_err < INT8_FFN_UNFLIPPED_BAR);

    // Layers 0 to 4 stay finite and directionally aligned with CPU f32 truth.
    for (0..5) |li| for ([_][]const u8{ "attn", "stream" }) |nm| {
        var nb: [32]u8 = undefined;
        const name = try std.fmt.bufPrint(&nb, "{s}_{d}", .{ nm, li });
        const t = try traceOf(&sc, &tt, name);
        defer testing.allocator.free(t);
        const b = try traceOf(&sc, &st, name);
        defer testing.allocator.free(b);
        for (b) |v| try testing.expect(std.math.isFinite(v));
        const cos = cosine(b, t);
        if (report) std.debug.print("dsv41 stq int8 {s}: relErr {e:.3} cosine {d:.6}\n", .{ name, relErr(b, t), cos });
        try testing.expect(cos > 0.90);
    };

    // Final logits: finite, strong cosine, and top-1 agreement well above chance across the 256-token vocab.
    for (got_logits) |v| try testing.expect(std.math.isFinite(v));
    const logits_cos = cosine(got_logits, truth_logits);
    const vocab = resident.m.cfg.vocab;
    var top1_agree: usize = 0;
    for (0..ids.len) |r| {
        if (argmax(got_logits[r * vocab ..][0..vocab]) == argmax(truth_logits[r * vocab ..][0..vocab])) top1_agree += 1;
    }
    if (report) std.debug.print("dsv41 stq int8 logits: cosine {d:.6} top1 {d}/{d}\n", .{ logits_cos, top1_agree, ids.len });
    try testing.expect(logits_cos > 0.80 and top1_agree * 4 >= ids.len);

    // Mixed prefill -> decode chunks (20 rows via INT8 NAX, then 1 and 3 via multi-row decode kernels).
    var twin_src: StqServed = undefined;
    try twin_src.initOwned(dir, .float32, false, false, 8, gs);
    defer twin_src.deinit();
    try denseTwin(&sc, twin_src.m, dir);
    twin_src.m.fused = false;
    model.resetState(streamed.m);
    streamed.m.fused = false;
    var at: usize = 0;
    for ([_]usize{ 20, 1, 3 }) |n| {
        const a = try model.extend(streamed.m, ids[at..][0..n], .last);
        defer _ = mlx.mlx_array_free(a);
        const b = try model.extend(twin_src.m, ids[at..][0..n], .last);
        defer _ = mlx.mlx_array_free(b);
        at += n;
        const ga = try model_test.hostRows(&sc, a);
        defer testing.allocator.free(ga);
        const gb = try model_test.hostRows(&sc, b);
        defer testing.allocator.free(gb);
        for (ga) |v| try testing.expect(std.math.isFinite(v));
        const dc = cosine(ga, gb);
        if (report) std.debug.print("dsv41 stq int8 decode chunk {d}: cosine {d:.6}\n", .{ n, dc });
        try testing.expect(dc > 0.85);
    }
}

test "dsv41 kernels: the spilled-route warm reads nothing, leaves every pool as it was, and the served logits are the unwarmed model's bit for bit (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    var rows: [2][]f32 = undefined;
    for (&rows, [_]bool{ false, true }) |*out, warm| {
        var served: StqServed = undefined;
        try served.init(dir, .bfloat16, true, false, 3, s);
        defer served.deinit();
        if (warm) {
            const filled = served.engine.fill_experts_total;
            var before: std.ArrayList(i32) = .empty;
            defer before.deinit(testing.allocator);
            for (served.engine.layers) |*layer| if (layer.grouped) |gl| for (gl.caches[0..gl.groups.count]) |c| try before.appendSlice(testing.allocator, c.expert_to_slot);
            try served.hook.warmSplit(served.m, 400);
            try testing.expectEqual(filled, served.engine.fill_experts_total);
            var after: std.ArrayList(i32) = .empty;
            defer after.deinit(testing.allocator);
            for (served.engine.layers) |*layer| if (layer.grouped) |gl| for (gl.caches[0..gl.groups.count]) |c| try after.appendSlice(testing.allocator, c.expert_to_slot);
            try testing.expectEqualSlices(i32, before.items, after.items);
        }
        const lg = try model.extend(served.m, ids, .last);
        defer _ = mlx.mlx_array_free(lg);
        out.* = try testing.allocator.dupe(f32, try sc_mod.hostF32(lg));
    }
    defer for (rows) |r| testing.allocator.free(r);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(rows[0]), std.mem.sliceAsBytes(rows[1]));
}

test "dsv41 kernels: the load's warm leaves no state, and the served logits are the unwarmed model's bit for bit (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    const io = std.Io.Threaded.global_single_threaded.io();
    const model_parse = @import("../model_parse.zig");
    const model_weights = @import("../model_weights.zig");
    const Trunk = @import("../trunk.zig").Trunk;
    const ids = blk: {
        var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
        defer fx.deinit();
        var sc = Scope.plain(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        break :blk try model_test.tokens(&sc, &fx);
    };
    defer testing.allocator.free(ids);
    var rows: [2][]f32 = undefined;
    var filled: usize = 0;
    defer for (rows[0..filled]) |r| testing.allocator.free(r);
    for (&rows, [_]bool{ false, true }) |*out, warm| {
        var config = try model_parse.parseConfig(io, testing.allocator, dir);
        defer config.deinit(testing.allocator);
        config.expert_streaming = true;
        config.stream_mtp_head = true;
        config.expert_cache_bytes = 3 * 8 * 256 * 128 * 3 * 64 / 128;
        config.expert_source_dir = try testing.allocator.dupe(u8, dir);
        config.test_skip_warm = true;
        var weights = try model_weights.loadWeightsForConfig(io, testing.allocator, dir, &config, false);
        defer weights.deinit();
        var xfm = try Trunk.init(io, testing.allocator, config, &weights);
        defer xfm.deinit();
        const m = dsv41_state.modelOf(&xfm).?;
        if (warm) {
            try warm_mod.warmKernels(m);
            try testing.expect((try model.currentState(m)) == null);
        }
        var cs = Scope.plain(testing.allocator, m.s);
        defer cs.deinit();
        var all: std.ArrayList(f32) = .empty;
        errdefer all.deinit(testing.allocator);
        var t: u32 = 0;
        for (0..5) |i| {
            const slice = if (i == 0) ids[0..20] else &.{t};
            const chunk = try cs.ints(@as([]const i32, @ptrCast(slice)), &.{ 1, @intCast(slice.len) });
            const lg = try xfm.forward(chunk);
            defer _ = mlx.mlx_array_free(lg);
            const row = try sc_mod.hostF32(lg);
            try all.appendSlice(testing.allocator, row);
            t = @intCast(argmax(row));
        }
        out.* = try all.toOwnedSlice(testing.allocator);
        filled += 1;
    }
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(rows[0]), std.mem.sliceAsBytes(rows[1]));
}

test "dsv41 stq: a settle's scratch grows once and then serves every smaller or equal size without allocating" {
    var list: std.ArrayList(u16) = .empty;
    defer list.deinit(testing.allocator);
    _ = try scratch(u16, &list, testing.allocator, 6);
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    for ([_]usize{ 6, 3, 6, 0, 5 }) |n| {
        const got = try scratch(u16, &list, failing.allocator(), n);
        try testing.expectEqual(n, got.len);
    }
    try testing.expectEqual(@as(usize, 0), failing.allocations);
}

test "dsv41 stq: StqStream caller scratch ensure and fill makes 0 steady-state allocations and preserves values" {
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{});
    var engine: stream.Engine = undefined;
    engine.allocator = failing.allocator();
    var cfg: Config = .{ .experts = 16 };
    var st: StqStream = .{ .engine = &engine, .cfg = &cfg };
    defer st.deinit();

    const ids1 = [_]i32{ 3, 1, 7, 3, 15, 0 };
    const remapped1 = [_]u16{ 2, 0, 5, 2, 11, 4 };
    _ = try st.fillPicks(failing.allocator(), &ids1);
    _ = try st.fillSlots(failing.allocator(), &remapped1);

    const allocs_before = failing.alloc_index;
    const resizes_before = failing.resize_index;
    const ids2 = [_]i32{ 14, 2, 9, 14, 4, 8 };
    const remapped2 = [_]u16{ 7, 1, 3, 7, 6, 0 };
    const host2 = try st.fillPicks(failing.allocator(), &ids2);
    const slots2 = try st.fillSlots(failing.allocator(), &remapped2);
    const alloc_delta = failing.alloc_index - allocs_before;
    const resize_delta = failing.resize_index - resizes_before;

    try testing.expectEqualSlices(u16, &.{ 14, 2, 9, 14, 4, 8 }, host2);
    try testing.expectEqualSlices(i32, &.{ 7, 1, 3, 7, 6, 0 }, slots2);
    try testing.expectEqual(@as(usize, 0), alloc_delta);
    try testing.expectEqual(@as(usize, 0), resize_delta);
    try expectError(error.ExpertOutOfRange, st.fillPicks(failing.allocator(), &.{ 1, 16 }));
}

test "dsv41 stq: applyScored steady-state hit route makes zero caller-scratch allocations and 6 engine allocations (6 CacheSnapshot + 0 inline Prepared.remapped) (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    const s = mlx.gpuStream();
    var failing = std.testing.FailingAllocator.init(testing.allocator, .{});
    const io = std.Io.Threaded.global_single_threaded.io();
    const model_parse = @import("../model_parse.zig");
    var config = try model_parse.parseConfig(io, testing.allocator, dir);
    defer config.deinit(testing.allocator);
    const per_expert: u64 = 256 * 128 * 3 * 64 / 128;
    var engine = try stream.Engine.initWithOptions(failing.allocator(), dir, config.expertGeometry(), 4 * 8 * per_expert, s, .{
        .layout = .trellis_k4,
        .io_workers = 2,
        .bounce_size = 1 << 20,
        .tile_major = true,
    });
    defer engine.deinit();
    const m = try model_test.tinyModel(dir, .{ .act = .bfloat16, .qat = true, .experts = false, .dspark = false }, s);
    defer m.deinit();
    var st: StqStream = .{ .engine = &engine, .cfg = &m.cfg };
    defer st.deinit();

    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const layer: usize = 3;
    const k = m.layers[layer].top_k;
    const dim_h: usize = m.cfg.dim;
    const picks = try testing.allocator.alloc(i32, k);
    defer testing.allocator.free(picks);
    @memset(picks, 0);
    const xs = try testing.allocator.alloc(f32, dim_h);
    defer testing.allocator.free(xs);
    for (xs, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * 0.25;
    const ws = try testing.allocator.alloc(f32, k);
    defer testing.allocator.free(ws);
    @memset(ws, 0.25);

    const x = try sc.astype(try sc.floats(xs, &.{ 1, @intCast(dim_h) }), .bfloat16);
    const idx = try sc.ints(picks, &.{ 1, @intCast(k) });
    const wts = try sc.floats(ws, &.{ 1, @intCast(k) });
    const shared: w_mod.SharedOp = .{ .layer = m.sharedLayer(layer, null) };

    // First call warms the cache slots and caller scratch buffers.
    const out1 = try st.applyScored(&sc, layer, x, idx, wts, .{ .ctx = null }, .{ .ctx = null }, shared);
    const picks_ptr_before = st.picks.items.ptr;
    const slots_ptr_before = st.slots.items.ptr;
    const picks_cap_before = st.picks.capacity;
    const slots_cap_before = st.slots.capacity;
    // Second call repeats the exact hit picks at steady state: 0 caller scratch allocations
    // CacheSnapshot copies both maps, ages, readiness, prefetch sequence numbers, and SLRU segments. Remapping stays inline.
    const allocs_before = failing.alloc_index;
    const resizes_before = failing.resize_index;
    const out2 = try st.applyScored(&sc, layer, x, idx, wts, .{ .ctx = null }, .{ .ctx = null }, shared);
    const alloc_delta = failing.alloc_index - allocs_before;
    const resize_delta = failing.resize_index - resizes_before;

    try expectSameBits(&sc, out1, out2);
    try testing.expectEqual(picks_ptr_before, st.picks.items.ptr);
    try testing.expectEqual(slots_ptr_before, st.slots.items.ptr);
    try testing.expectEqual(picks_cap_before, st.picks.capacity);
    try testing.expectEqual(slots_cap_before, st.slots.capacity);
    try testing.expectEqual(@as(usize, 6), alloc_delta);
    try testing.expectEqual(@as(usize, 0), resize_delta);
}

const pm_pack = @import("pair_major_pack_test.zig");
const io_mod = @import("../expert_io.zig");

const PmDir = struct {
    tmp: testing.TmpDir,
    path: []u8,

    fn make(src: []const u8, fault: pm_pack.Fault) !PmDir {
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(io, &buf);
        const path = try testing.allocator.dupe(u8, buf[0..n]);
        errdefer testing.allocator.free(path);
        try pm_pack.write(testing.allocator, src, path, fault);
        return .{ .tmp = tmp, .path = path };
    }

    fn makeAligned(src: []const u8) !PmDir {
        return makeAlignedExcept(src, "");
    }

    fn makeAlignedExcept(src: []const u8, off_page: []const u8) !PmDir {
        const io = std.Io.Threaded.global_single_threaded.io();
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(io, &buf);
        const path = try testing.allocator.dupe(u8, buf[0..n]);
        errdefer testing.allocator.free(path);
        try pm_pack.writeAlignedExcept(testing.allocator, src, path, io_mod.pageSize(), off_page);
        return .{ .tmp = tmp, .path = path };
    }

    fn deinit(self: *PmDir) void {
        testing.allocator.free(self.path);
        self.tmp.cleanup();
    }
};

/// The feed `expectPmParity` gives both loads: a prefill, then decode and verify widths.
const pm_feed = [_]usize{ 20, 3, 1, 1, 9 };

/// The pack-order load's bytes over `pm_feed` and its draft at one expert budget.
const PmReference = struct {
    dir: []const u8,
    slots: u64,
    rows: [pm_feed.len][]const u8 = undefined,
    chunks: usize = 0,
    draft_ids: []const u32 = &.{},
    draft_logits: []const u8 = &.{},
    draft_conf: []const u8 = &.{},
};

/// The pack-order references made in this process, one a pack and budget: every pair-major pack is held to the same
/// load's bytes, so that load runs once, not once a pair-major variant. Host bytes, kept past the test that made them.
var pm_references: [4]?PmReference = @splat(null);
var pm_reference_arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);

fn pmReference(dir: []const u8, ids: []const u32, sc: *Scope, slots: u64, s: mlx.mlx_stream) !*const PmReference {
    for (&pm_references) |*r| if (r.*) |*x| if (x.slots == slots and std.mem.eql(u8, x.dir, dir)) return x;
    const keep = pm_reference_arena.allocator();
    var legacy: StqServed = undefined;
    try legacy.init(dir, .bfloat16, true, true, slots, s);
    defer legacy.deinit();
    var ref: PmReference = .{ .dir = try keep.dupe(u8, dir), .slots = slots };
    var at: usize = 0;
    for (pm_feed) |n| {
        const take = @min(n, ids.len - at);
        if (take == 0) break;
        const x = try model.extend(legacy.m, ids[at..][0..take], .all);
        defer _ = mlx.mlx_array_free(x);
        at += take;
        const rows = try model_test.hostRows(sc, x);
        defer testing.allocator.free(rows);
        ref.rows[ref.chunks] = try keep.dupe(u8, std.mem.sliceAsBytes(rows));
        ref.chunks += 1;
    }
    var d = try fwd_mod.draft(legacy.m, ids[0], true);
    defer d.deinit();
    ref.draft_ids = try keep.dupe(u32, d.ids);
    ref.draft_logits = try keep.dupe(u8, std.mem.sliceAsBytes(d.logits));
    ref.draft_conf = try keep.dupe(u8, std.mem.sliceAsBytes(d.conf));
    // The pack-order load's fills reshuffle its tiles into the tile-major pools.
    try testing.expect(legacy.engine.fillStats().bytes_reshuffled > 0);
    for (&pm_references) |*r| if (r.* == null) {
        r.* = ref;
        return &r.*.?;
    };
    return error.TestUnexpectedResult;
}

/// `direct_bytes`: at least this many fill bytes of the resident load (every expert read once) skip the bounce buffer.
pub fn expectPmParity(dir: []const u8, pm_path: []const u8, direct_bytes: u64, budgets: []const u64) !void {
    try mlx.requireGpu();
    @import("../test_rest.zig").releaseHeld();
    var fx = try model_test.loadFixture(dir, "fixture_noqat.safetensors");
    defer fx.deinit();
    const s = mlx.gpuStream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const ids = try model_test.tokens(&sc, &fx);
    defer testing.allocator.free(ids);
    for (budgets) |slots| {
        const want = try pmReference(dir, ids, &sc, slots, s);
        var major: StqServed = undefined;
        try major.init(pm_path, .bfloat16, true, true, slots, s);
        defer major.deinit();
        var at: usize = 0;
        var chunks: usize = 0;
        for (pm_feed) |n| {
            const take = @min(n, ids.len - at);
            if (take == 0) break;
            const b = try model.extend(major.m, ids[at..][0..take], .all);
            defer _ = mlx.mlx_array_free(b);
            at += take;
            const gb = try model_test.hostRows(&sc, b);
            defer testing.allocator.free(gb);
            try testing.expectEqualSlices(u8, want.rows[chunks], std.mem.sliceAsBytes(gb));
            chunks += 1;
        }
        try testing.expectEqual(want.chunks, chunks);
        var db = try fwd_mod.draft(major.m, ids[0], true);
        defer db.deinit();
        try testing.expectEqualSlices(u32, want.draft_ids, db.ids);
        try testing.expectEqualSlices(u8, want.draft_logits, std.mem.sliceAsBytes(db.logits));
        try testing.expectEqualSlices(u8, want.draft_conf, std.mem.sliceAsBytes(db.conf));
        const new = major.engine.fillStats();
        try testing.expectEqual(@as(u64, 0), new.bytes_reshuffled);
        try testing.expect(new.bytes_read > 0);
        if (slots == 8) try testing.expect(new.bytes_read - new.bytes_bounced >= direct_bytes);
    }
}

test "dsv41 pair-major: a pair-major STQ pack serves the pack-order pack's bytes over prefill, decode, verify rows and the DSpark draft, its fills reshuffling no tile (DSV41_STQ_TINY)" {
    const dir = try stqDir();
    var pm = try PmDir.make(dir, .none);
    defer pm.deinit();
    try expectPmParity(dir, pm.path, 0, &.{ 8, 6 });
}

test "dsv41 pair-major: a page-aligned pair-major pack reads the experts whose spans and pools lie on pages directly, and serves the pack-order pack's bytes (DSV41_STQ_TINY)" {
    if (io_mod.pageSize() != 16384) return error.SkipZigTest;
    const dir = try stqDir();
    var pm = try PmDir.makeAligned(dir);
    defer pm.deinit();
    // Down group 2 holds two experts at n = 64, one page each, in each of the 8 layers.
    try expectPmParity(dir, pm.path, 8 * 2 * 16384, &.{8});
}

test "dsv41 pair-major: a pair-major pack with one trellis off its page still pads its pools and reads the down experts that fill a page directly (DSV41_STQ_TINY)" {
    if (io_mod.pageSize() != 16384) return error.SkipZigTest;
    const dir = try stqDir();
    var pm = try PmDir.makeAlignedExcept(dir, ".up_proj.g0.");
    defer pm.deinit();
    // At the budget alone: an evicting budget is the plain pair-major pack's.
    try expectPmParity(dir, pm.path, 8 * 2 * 16384, &.{8});
}

test "dsv41 pair-major: the resident bill and load of a padded pair-major pack equal the pack-order pack's (DSV41_STQ_TINY)" {
    if (io_mod.pageSize() != 16384) return error.SkipZigTest;
    const dir = try stqDir();
    var pm = try PmDir.makeAligned(dir);
    defer pm.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();
    const source = @import("dsv41_source.zig");
    try testing.expectEqual(try source.residentBytes(io, testing.allocator, dir), try source.residentBytes(io, testing.allocator, pm.path));
    try testing.expectEqual(try source.dsparkBytes(io, testing.allocator, dir), try source.dsparkBytes(io, testing.allocator, pm.path));
}

test "dsv41 pair-major: a pack-order pool cannot take pair-major tiles, and a uniform layer cannot be pair-major (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    var pm = try PmDir.make(dir, .none);
    defer pm.deinit();
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try @import("../model_parse.zig").parseConfig(io, testing.allocator, pm.path);
    defer config.deinit(testing.allocator);
    try testing.expectEqual(exl3.format.TileOrder.pair_major, config.expert_tile_order);
    try expectError(error.TrellisTileOrderNeedsTileMajor, stream.Engine.initWithOptions(testing.allocator, pm.path, config.expertGeometry(), 1 << 30, mlx.gpuStream(), .{ .layout = .trellis_k4, .tile_major = false }));
}

test "dsv41 pair-major: a pack whose order the config, the index, the shapes or the shard stamps disagree on is refused by name before a weight loads (DSV41_STQ_TINY)" {
    if (@import("../arch/meta.zig").ofModelType("deepseek_v41") == null) return error.SkipZigTest;
    const dir = try stqDir();
    const io = std.Io.Threaded.global_single_threaded.io();
    const model_parse = @import("../model_parse.zig");
    const source = @import("dsv41_source.zig");
    const Case = struct {
        fault: pm_pack.Fault,
        config: ?anyerror = null,
        validate: ?anyerror = null,
    };
    const cases = [_]Case{
        .{ .fault = .none },
        .{ .fault = .bad_order_value, .config = error.TrellisTileOrderUnsupported },
        .{ .fault = .mixed_keys, .config = error.TrellisTileOrderMixed },
        .{ .fault = .config_without_keys, .config = error.TrellisTileOrderMismatch },
        .{ .fault = .shape_mismatch, .validate = error.TrellisGroupGeometry },
        .{ .fault = .stamp_missing, .validate = error.TrellisShardStampMismatch },
        .{ .fault = .stamp_on_legacy, .validate = error.TrellisShardStampMismatch },
    };
    for (cases) |c| {
        var pm = try PmDir.make(dir, c.fault);
        defer pm.deinit();
        if (c.config) |want| {
            try expectError(want, model_parse.parseConfig(io, testing.allocator, pm.path));
            continue;
        }
        var config = try model_parse.parseConfig(io, testing.allocator, pm.path);
        defer config.deinit(testing.allocator);
        const got = source.validateTileOrder(io, testing.allocator, pm.path, config.expert_tile_order, config.hidden_size, config.moe_intermediate_size);
        if (c.validate) |want| try expectError(want, got) else try got;
    }
}

test "dsv41 pair-major: the expert store refuses a swapped grid and an unstamped shard itself, so a caller that skips the loader's check still never reads garbage (DSV41_STQ_TINY)" {
    try mlx.requireGpu();
    const dir = try stqDir();
    const io = std.Io.Threaded.global_single_threaded.io();
    for ([_]struct { fault: pm_pack.Fault, want: anyerror }{
        .{ .fault = .shape_mismatch, .want = error.TrellisGroupGeometry },
        .{ .fault = .stamp_missing, .want = error.TrellisShardStampMismatch },
        .{ .fault = .stamp_on_legacy, .want = error.TrellisShardStampMismatch },
    }) |c| {
        var pm = try PmDir.make(dir, c.fault);
        defer pm.deinit();
        var config = try @import("../model_parse.zig").parseConfig(io, testing.allocator, pm.path);
        defer config.deinit(testing.allocator);
        try expectError(c.want, stream.Engine.initWithOptions(testing.allocator, pm.path, config.expertGeometry(), 1 << 30, mlx.gpuStream(), .{ .layout = .trellis_k4, .tile_major = true }));
    }
}

test "dsv41 stream: the ssd budget a refused streamed load names is priced by the load's own planner on the config it applied (DSV41_STQ_TINY)" {
    const dir = try stqDir();
    const model_parse = @import("../model_parse.zig");
    const model_load_streaming = @import("../model_load/streaming.zig");
    const bills_ledger = @import("../billing/ledger_plan.zig");
    const streaming_budget = @import("../billing/budget.zig");
    const io = std.Io.Threaded.global_single_threaded.io();
    var config = try model_parse.parseConfig(io, testing.allocator, dir);
    defer config.deinit(testing.allocator);
    const budget: u64 = 4 << 30;
    const plan = try model_load_streaming.planExpertStreamingWith(io, testing.allocator, &config, dir, budget, false, 0);
    var applied = config;
    streaming_budget.applyStreamingPlan(&applied, plan, budget);
    const resident = plan.split.trunk +| plan.split.mtp +| plan.split.vision;
    const planner = model_load_streaming.BudgetPlanner{ .io = io, .allocator = testing.allocator, .config = &applied, .model_dir = dir, .vision = false, .assistant = 0, .beside = 0, .mtp_on = false };
    // Planned again from the config the load applied, its own budget costs what the preflight billed.
    try testing.expectEqual(bills_ledger.loadRequirementBytes(&applied, resident, false, 0), planner.needAt(budget).?);
    var b: u64 = 1;
    while (b < budget >> 30) : (b += 1) {
        const need = planner.needAt(b << 30) orelse continue;
        for ([_]u64{ need -| 1, need, need + (1 << 20) }) |avail| {
            const fits = streaming_budget.streamedBudgetThatFits(budget, avail, planner);
            if (fits == 0) continue;
            try testing.expect(planner.needAt(fits << 30).? <= avail);
            if (fits + 1 < budget >> 30) try testing.expect(planner.needAt((fits + 1) << 30).? > avail);
        }
    }
}

fn splitPoolCount(slots: []const u32, overflow: []const u32) usize {
    var pools: usize = 0;
    for (slots, overflow) |s, ov| {
        if (s > 0) pools += 1;
        if (ov > 0) pools += 1;
    }
    return pools;
}

fn liveSplitPoolCount(kept: []const u32, slots: []const u32) usize {
    // Matches `Engine.prepareSplit`: whenever any group spills (`kept > slots`), every spillable group gets >= 1
    // overflow slot so `Ragged.initSplit` emits a spill pool for each spillable group.
    var any_spills = false;
    for (kept, slots) |k, s| any_spills = any_spills or (k > s);
    var pools: usize = 0;
    for (kept, slots) |k, s| {
        if (s > 0) pools += 1;
        if (any_spills and k > s) pools += 1;
    }
    return pools;
}

test "dsv41 stream: drySplitOverflow matches live prepareSplit pool-for-pool on 384-expert geometries with cache > 128 without starving trailing rate groups" {
    const max_e = exl3.rate_groups.PREFILL_MAX_EXPERTS;
    const Case = struct {
        kept: []const u32,
        slots: []const u32,
        want_overflow: []const u32,
        want_pools: usize,
    };
    const cases = [_]Case{
        // 384 experts across 3 rate groups, 192 cached (> 128):
        // old `room = 512 - 192 = 320` drained on groups 0+1 (200+120) and starved group 2 to 0 (5 pools vs live 6).
        .{
            .kept = &.{ 200, 140, 44 },
            .slots = &.{ 100, 70, 22 },
            .want_overflow = &.{ 100, 70, 22 },
            .want_pools = 6,
        },
        // 384 experts across 2 rate groups, 260 cached: old `room = 252` starved group 1 to 0 (3 pools vs live 4).
        .{
            .kept = &.{ 256, 128 },
            .slots = &.{ 174, 86 },
            .want_overflow = &.{ 82, 42 },
            .want_pools = 4,
        },
        // 384 experts across 4 rate groups, 216 cached: old `room = 296` starved groups 2+3 -> 6 pools (<= DIRECT_PLANES)
        // while live produces 8 pools (> DIRECT_PLANES, switching to combined fallback).
        .{
            .kept = &.{ 180, 120, 56, 28 },
            .slots = &.{ 100, 68, 32, 16 },
            .want_overflow = &.{ 80, 52, 24, 12 },
            .want_pools = 8,
        },
        // Partially resident group 0 (`slots[0] == kept[0]`): only spillable groups 1+2 get overflow pools.
        .{
            .kept = &.{ 200, 140, 44 },
            .slots = &.{ 200, 70, 22 },
            .want_overflow = &.{ 0, 70, 22 },
            .want_pools = 5,
        },
        // Fully resident layer (`slots == kept`): zero overflow pools.
        .{
            .kept = &.{ 200, 140, 44 },
            .slots = &.{ 200, 140, 44 },
            .want_overflow = &.{ 0, 0, 0 },
            .want_pools = 3,
        },
        // Defensive >512-expert model: caps total at `PREFILL_MAX_EXPERTS` while still giving every spillable group >= 1 slot.
        .{
            .kept = &.{ 300, 200, 100 },
            .slots = &.{ 150, 100, 50 },
            .want_overflow = &.{ 150, 61, 1 },
            .want_pools = 6,
        },
    };
    for (cases) |c| {
        var buf: [stream.quant.rate_group_limit]u32 = undefined;
        const got = drySplitOverflow(c.kept, c.slots, max_e, &buf);
        try testing.expectEqualSlices(u32, c.want_overflow, got);
        try testing.expectEqual(c.want_pools, splitPoolCount(c.slots, got));
        try testing.expectEqual(liveSplitPoolCount(c.kept, c.slots), splitPoolCount(c.slots, got));
        var total: u32 = 0;
        for (c.slots, got) |s, ov| total += s + ov;
        try testing.expect(total <= max_e);
    }
}

test "dsv41 moe.residentLayer respects per-layer layer_resident hook and defaults cleanly to all_resident" {
    const Mock = struct {
        all: bool = false,
        per_layer: [4]bool = .{ false, false, true, true },
        fn apply(_: *anyopaque, _: *Scope, _: usize, _: A, _: A, _: A, _: A, _: A, _: ?w_mod.SharedOp) anyerror!A {
            unreachable;
        }
        fn lease(_: *anyopaque, _: *Scope, _: usize, _: A) anyerror!w_mod.Experts.Lease {
            unreachable;
        }
        fn release(_: *anyopaque) void {}
        fn allRes(ctx: *anyopaque) callconv(.c) bool {
            return @as(*const @This(), @ptrCast(@alignCast(ctx))).all;
        }
        fn layerRes(ctx: *anyopaque, li: usize) callconv(.c) bool {
            const self: *const @This() = @ptrCast(@alignCast(ctx));
            return li < self.per_layer.len and self.per_layer[li];
        }
    };

    var mock: Mock = .{};
    var cfg = std.mem.zeroes(Config);
    cfg.layers = 4;

    // 1. Per-layer `layer_resident` distinguishes resident core layers (2..3) from streamed layers (0..1)
    //    even while `all_resident` is false (`streamsExperts == true`).
    var experts_per: w_mod.Experts = .{ .hook = .{
        .ctx = &mock,
        .apply = Mock.apply,
        .lease = Mock.lease,
        .release = Mock.release,
        .all_resident = Mock.allRes,
        .layer_resident = Mock.layerRes,
    } };
    const ctx_per: moe_mod.MoeCtx = .{
        .gpa = testing.allocator,
        .cfg = &cfg,
        .layers = &.{},
        .experts = &experts_per,
        .dspark = null,
        .s = mlx.gpuStream(),
        .act = .bfloat16,
        .fused = true,
        .shared_fold = true,
        .sync_layers = false,
        .route_spec = true,
        .route_spec_rebuilds = 4,
        .pipe_depth = 0,
        .rows = .{},
        .prefill_int8 = false,
        .prefetch_n = 0,
        .prefetch_m = 0,
        .prefetch_lead_rows = 0,
        .profile = null,
        .trace = null,
        .tap = null,
    };
    try testing.expect(moe_mod.streamsExperts(&experts_per));
    try testing.expect(!moe_mod.residentLayer(ctx_per, 0));
    try testing.expect(!moe_mod.residentLayer(ctx_per, 1));
    try testing.expect(moe_mod.residentLayer(ctx_per, 2));
    try testing.expect(moe_mod.residentLayer(ctx_per, 3));
    try testing.expect(!moe_mod.residentLayer(ctx_per, 4));

    // 2. When `layer_resident` and `slot_map` are unset, `residentLayer` defaults cleanly to `all_resident`.
    var experts_fallback: w_mod.Experts = .{ .hook = .{
        .ctx = &mock,
        .apply = Mock.apply,
        .lease = Mock.lease,
        .release = Mock.release,
        .all_resident = Mock.allRes,
    } };
    var ctx_fb = ctx_per;
    ctx_fb.experts = &experts_fallback;
    mock.all = false;
    try testing.expect(!moe_mod.residentLayer(ctx_fb, 2));
    mock.all = true;
    try testing.expect(moe_mod.residentLayer(ctx_fb, 0));
    try testing.expect(moe_mod.residentLayer(ctx_fb, 2));
}

test "S9/S9b StqStream.fillPicks and fillSlots: SIMD @Vector(8) matches scalar reference across all lengths, bounds, and OOB lanes" {
    const a = testing.allocator;
    for ([_]u32{ 1, 256, 65536 }) |experts| {
        var cfg: Config = .{ .experts = experts };
        var stq: StqStream = .{ .engine = undefined, .cfg = &cfg };
        defer {
            stq.picks.deinit(a);
            stq.slots.deinit(a);
        }
        for ([_]usize{ 0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 257 }) |n| {
            const ids = try a.alloc(i32, n);
            defer a.free(ids);
            const exp_picks = try a.alloc(u16, n);
            defer a.free(exp_picks);
            const exp_slots = try a.alloc(i32, n);
            defer a.free(exp_slots);
            for (0..n) |i| {
                const v: u32 = @intCast((i * 131 + 7) % experts);
                ids[i] = @intCast(v);
                exp_picks[i] = @intCast(v);
                exp_slots[i] = @intCast(v);
            }
            if (n > 0) {
                ids[0] = 0;
                exp_picks[0] = 0;
                exp_slots[0] = 0;
                ids[n - 1] = @intCast(experts - 1);
                exp_picks[n - 1] = @intCast(experts - 1);
                exp_slots[n - 1] = @intCast(experts - 1);
            }
            const got_picks = try stq.fillPicks(a, ids);
            try testing.expectEqualSlices(u16, exp_picks, got_picks);
            const got_slots = try stq.fillSlots(a, got_picks);
            try testing.expectEqualSlices(i32, exp_slots, got_slots);
        }

        // OOB detection at every lane 0..7 in a SIMD vector AND in the scalar tail.
        var bad_ids: [11]i32 = @splat(0);
        const bad_vals = [_]i32{ -1, std.math.minInt(i32), @intCast(experts), std.math.maxInt(i32) };
        for (bad_vals) |bv| {
            for (0..bad_ids.len) |pos| {
                @memset(&bad_ids, 0);
                bad_ids[pos] = bv;
                try expectError(error.ExpertOutOfRange, stq.fillPicks(a, &bad_ids));
            }
        }
    }
}

test "dsv41 stream: EV-ZMSC clampVerifyTailOnMiss pads dead tail with cached unused expert, stays bit-exact on live rows, and skips if none exist" {
    var cfg: Config = .{ .experts = 8 };
    var stq: StqStream = .{ .engine = undefined, .cfg = &cfg };

    // 4 verify rows, k=2. Row 0..1 high survival; row 2 has surv=0.10 (< 0.22) and 2 new misses (experts 5, 6).
    // Map: experts 0, 1, 2, 7 are cached (map >= 0); experts 3, 4, 5, 6 are misses (-1).
    // Live rows 0..1 use {0, 1, 2, 3} -> expert 3 is a live miss! Unused cached expert MUST be 7 (NOT 3, NOT 2).
    const map = [_]i32{ 10, 11, 12, -1, -1, -1, -1, 17 };
    var host = [_]u16{
        0, 1, // row 0 (live, hits)
        2, 3, // row 1 (live, expert 3 is a miss)
        5, 6, // row 2 (low surv, 2 new misses -> clamp point exact = 2)
        4, 5, // row 3 (dead tail)
    };
    const live_before: [4]u16 = host[0..4].*;
    stq.beginVerifyRows(4, &.{ 1.0, 0.80, 0.10, 0.05 });
    stq.clampVerifyTailOnMiss(&host, 2, &map);

    try testing.expectEqual(@as(usize, 2), stq.verify_exact_rows);
    try testing.expectEqual(@as(u64, 1), stq.ev_zmsc_clamped_layers);
    // Live rows 0..1 are bit-identical and untouched.
    try testing.expectEqualSlices(u16, &live_before, host[0..4]);
    // Dead tail rows 2..3 are filled with cached unused expert 7 (map[7] >= 0, absent from live rows 0..1).
    for (host[4..8]) |e| {
        try testing.expectEqual(@as(u16, 7), e);
        try testing.expect(map[e] >= 0);
        try testing.expect(std.mem.indexOfScalar(u16, host[0..4], e) == null);
    }

    // Extreme tiny-cache case: every cached expert already appears in live rows 0..1 -> skip clamping cleanly.
    const full_live_map = [_]i32{ 10, 11, 12, -1, -1, -1, -1, -1 };
    var host2 = [_]u16{
        0, 1,
        2, 3,
        5, 6,
        4, 5,
    };
    const orig2 = host2;
    const layers_before = stq.ev_zmsc_clamped_layers;
    stq.beginVerifyRows(4, &.{ 1.0, 0.80, 0.10, 0.05 });
    stq.clampVerifyTailOnMiss(&host2, 2, &full_live_map);
    try testing.expectEqual(@as(usize, 4), stq.verify_exact_rows);
    try testing.expectEqual(layers_before, stq.ev_zmsc_clamped_layers);
    try testing.expectEqualSlices(u16, &orig2, &host2);
}

test "dsv41 forward_exports: streamDestroy releases held/pinned Prepared leases and fixSpec forwards hook errors" {
    const fwd_exports = @import("forward_exports.zig");
    const types = @import("dsv41_types.zig");

    // 1. streamDestroy must invoke Stream.deinit() so held and pinned Prepared allocations do not leak.
    const st = try testing.allocator.create(Stream);
    st.* = .{
        .engine = undefined,
        .cfg = undefined,
        .act = .bfloat16,
        .held = .{ .allocator = testing.allocator, .remapped = try testing.allocator.alloc(u16, 4) },
        .pinned = .{ .layer = 0, .prepared = .{ .allocator = testing.allocator, .remapped = try testing.allocator.alloc(u16, 8) } },
    };
    fwd_exports.fns.streamDestroy(testing.allocator, @ptrCast(st));

    // 2. fixSpec routes through dsv41_forward.o exports rather than calling hk.fix_spec raw across units.
    const FixMock = struct {
        called: bool = false,
        fail: bool = false,
        fn apply(_: *anyopaque, _: *Scope, _: usize, _: A, _: A, _: A, _: A, _: A, _: ?w_mod.SharedOp) anyerror!A {
            unreachable;
        }
        fn lease(_: *anyopaque, _: *Scope, _: usize, _: A) anyerror!w_mod.Experts.Lease {
            unreachable;
        }
        fn release(_: *anyopaque) void {}
        fn fixSpec(raw: *anyopaque) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.called = true;
            if (self.fail) return error.Dsv41StqSpecMapNotFixed;
        }
    };
    var mock: FixMock = .{};
    var m: types.Model = undefined;
    m.experts = .{ .hook = .{
        .ctx = &mock,
        .apply = FixMock.apply,
        .lease = FixMock.lease,
        .release = FixMock.release,
        .fix_spec = FixMock.fixSpec,
    } };
    try fwd_exports.fns.fixSpec(&m);
    try testing.expect(mock.called);
    mock.fail = true;
    try expectError(error.Dsv41StqSpecMapNotFixed, fwd_exports.fns.fixSpec(&m));
}
