//! Qwen3.8-Flash-Next decode on a one-bank layer (MCG EXL3): the shared expert's kernels (`riders_gated.zig`) ride the
//! routed chain's pair and fused-mid down launches as extra threadgroups (`fuse.zig`), and the gated shared add rides
//! the finish reduce, so a layer's shared gate/up, SwiGLU, down, gate logit, pair, down, reduce and sigmoid tail
//! become three launches. Every part keeps its own statements, so the output is the bytes of the separate chain.
const std = @import("std");
const trellis_call = @import("call.zig");
const mlx = @import("tensor_host").tensor;
const exl3 = @import("expert_trellis.zig");
const kernels = @import("expert_trellis_kernels.zig");
const src_fused = @import("kernels_source_fused.zig");
const rate_groups = @import("rate_groups.zig");
const codebook_tables = @import("codebook_tables.zig");
const fuse = @import("fuse.zig");
const riders = @import("riders_gated.zig");
const shared_trellis = @import("shared_trellis.zig");
const root = @import("root.zig");

const Stage = enum { pair, down, down_prepared };

/// What shapes a fused stage's kernel and launch.
const Key = struct {
    stage: Stage,
    hidden: c_int,
    inter: c_int,
    width: c_int,
    topk: c_int,
    rows: c_int,
    nsplit: c_int,
    n: u32,
    group: c_int,
    logit_group: c_int,
    logit: bool,
    tr: ?shared_trellis.Geo,
    layout: kernels.GemvLayout,
    dec: exl3.Decode,
    shared_first: bool,
};

const Built = struct { kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config };
var stages: std.AutoHashMapUnmanaged(Key, Built) = .empty;
/// Test and bench arm: which part's threadgroups the fused grid lists first.
pub var shared_first: bool = false;
/// Test and bench arm: overrides prepared-mid down selection (`null` = engage on 128-multiple `inter`).
pub var down_prep_override: ?bool = null;
var folded_layers: usize = 0;
var folded_launches: usize = 0;
/// Layers run folded, and the GPU launches they issued; test seams.
pub fn foldedCount() usize {
    if (comptime trellis_call.remote) return trellis_call.call("fold_gated_foldedCount", .{});
    return folded_layers;
}
pub fn launchCount() usize {
    if (comptime trellis_call.remote) return trellis_call.call("fold_gated_launchCount", .{});
    return folded_launches;
}

fn ints(alloc: std.mem.Allocator, pairs: anytype) ![]const fuse.IntArg {
    const out = try alloc.alloc(fuse.IntArg, pairs.len);
    inline for (pairs, 0..) |p, i| out[i] = .{ .name = p[0], .value = p[1] };
    return out;
}

fn outs(alloc: std.mem.Allocator, comptime count: usize, dims: [count][]const c_int, dtypes: [count]mlx.mlx_dtype) ![]const fuse.Out {
    const out = try alloc.alloc(fuse.Out, count);
    for (dims, dtypes, out) |d, t, *o| o.* = .{ .shape = try alloc.dupe(c_int, d), .dtype = t };
    return out;
}

/// The routed pair launch (`pairGemv`) and the fused-mid down launch (`downGemvFusedMid`), as those functions
/// configure them.
fn routedParts(alloc: std.mem.Allocator, stage: Stage, hidden: c_int, inter: c_int, topk: c_int, rows: c_int, nsplit: c_int, n: u32, layout: kernels.GemvLayout, header: []const u8) !fuse.Part {
    const nslots = rows * topk;
    const funnel: c_int = @intFromBool(layout.funnel);
    switch (stage) {
        .pair => return .{
            .launch = .{ .tgs = .{ @divExact(@divExact(inter, 16), layout.tiles), nslots, nsplit }, .threads = 128, .ints = try ints(alloc, .{ .{ "IDIM", hidden }, .{ "ODIM", inter }, .{ "NSPLIT", nsplit }, .{ "NHW", @as(c_int, @intCast(n)) }, .{ "TOPK", topk }, .{ "FUNNEL", funnel }, .{ "OTPT", layout.tiles } }), .outs = try outs(alloc, 2, .{ &.{ nslots * nsplit, inter }, &.{ nslots * nsplit, inter } }, .{ .float32, .float32 }) },
            .body = src_fused.PAIR_GEMV_SOURCE,
            .ins = &.{ "x", "suhg", "suhu", "tg", "tu", "slots" },
            .outs = &.{ "yg", "yu" },
            .header = header,
        },
        .down => return .{
            .launch = .{ .tgs = .{ @divExact(@divExact(hidden, 16), layout.tiles), nslots, 1 }, .threads = 128, .ints = try ints(alloc, .{ .{ "IDIM", inter }, .{ "ODIM", hidden }, .{ "NSPLIT", nsplit }, .{ "NHW", @as(c_int, @intCast(n)) }, .{ "FUNNEL", funnel }, .{ "OTPT", layout.tiles } }), .outs = try outs(alloc, 1, .{&.{ nslots, hidden }}, .{.float16}) },
            .body = src_fused.DOWN_FUSED_SOURCE,
            .ins = &.{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots" },
            .outs = &.{"y"},
            .header = header,
        },
        .down_prepared => return .{
            .launch = .{ .tgs = .{ @divExact(@divExact(hidden, 16), layout.tiles), nslots, 1 }, .threads = 128, .ints = try ints(alloc, .{ .{ "IDIM", inter }, .{ "ODIM", hidden }, .{ "NSPLIT", nsplit }, .{ "NHW", @as(c_int, @intCast(n)) }, .{ "FUNNEL", funnel }, .{ "OTPT", layout.tiles } }), .outs = try outs(alloc, 1, .{&.{ nslots, hidden }}, .{.float16}) },
            .body = src_fused.DOWN_PREPARED_SOURCE,
            .ins = &.{ "middle", "trellis", "slots" },
            .outs = &.{"y"},
            .header = header,
        },
    }
}

fn stageFor(k: Key) !*const Built {
    if (stages.getPtr(k)) |b| return b;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const geo: riders.Geometry = .{ .hidden = k.hidden, .width = k.width, .group = k.group, .logit_group = k.logit_group, .tr = k.tr };
    const a = try routedParts(alloc, k.stage, k.hidden, k.inter, k.topk, k.rows, k.nsplit, k.n, k.layout, try rate_groups.headerOf(alloc, k.dec));
    const b = switch (k.stage) {
        .pair => try riders.gateUpPart(alloc, geo, k.rows, k.logit),
        .down, .down_prepared => try riders.downPart(alloc, geo, k.rows),
    };
    const src = try fuse.source(alloc, a, b);
    const head = try fuse.header(alloc, a, b);
    var name: std.ArrayList(u8) = .empty;
    try name.print(alloc, "sushi_gated_fold_{s}_{s}_w{d}", .{ @tagName(k.stage), @tagName(k.dec.codebook), k.dec.window.key() });
    if (k.dec.codebook.tabledHashMask()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[k.dec.table.?].digest});
    if (k.stage == .pair and k.logit) try name.appendSlice(alloc, "_logit");
    if (k.tr) |t| {
        const tag = if (t.gu.nax) "_tr_" else "_tr_simd_";
        try name.print(alloc, "{s}{s}_w{d}_n{d}_{d}", .{ tag, @tagName(t.dec.codebook), t.dec.window.key(), t.n_gu, t.n_dn });
        if (t.dec.codebook.tabledHashMask()) try name.print(alloc, "_t{s}", .{codebook_tables.tables[t.dec.table.?].digest});
    }
    try name.append(alloc, 0);
    var slot: ?mlx.mlx_fast_metal_kernel = null;
    const kernel = try kernels.getNamedKernel(&slot, @ptrCast(name.items.ptr), try fuse.insOf(alloc, a, b), try fuse.outsOf(alloc, a, b), src, head);
    errdefer _ = mlx.mlx_fast_metal_kernel_free(kernel);
    const cfg = try fuse.config(alloc, a.launch, b.launch, k.shared_first);
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try stages.put(std.heap.page_allocator, k, .{ .kernel = kernel, .cfg = cfg });
    return stages.getPtr(k).?;
}

fn get(v: mlx.mlx_vector_array, i: usize) !mlx.mlx_array {
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, v, i));
    return a;
}

/// The routed sum plus `sigmoid(gate) * shared` of `moeWithGatedShared`, with the shared expert `sh` folded into the
/// routed chain's launches, for one to sixteen rows of `x` [1, rows, hidden]: bf16, in `x`'s shape. `gate` [rows] is the
/// shared-expert gate's bf16 logit unless `sh.logit` names its bank. Null where the chain or the riders do not serve
/// the inputs; nothing has run then.
pub fn moeGatedSharedFolded(s: mlx.mlx_stream, x: mlx.mlx_array, bank: root.Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array) anyerror!?mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("fold_gated_moeGatedSharedFolded", .{s, x, bank, inds, scores, dec, sh, gate});
    if (!mlx.streamIsGpu(s)) return null;
    const route = riders.Routing.of(x, inds, scores) orelse return null;
    const hidden = mlx.getShape(x)[2];
    const geo = riders.geometry(sh, hidden, route.rows) orelse return null;
    return fold(s, x, bank, bankShape(bank, hidden) orelse return null, inds, scores, dec, sh, gate, route, geo);
}

/// A one-bank routed layer's launch shape, read and checked once (`bankShape`).
pub const BankShape = struct { hidden: c_int, inter: c_int, n: u32, down_n: u32 };

/// The shape the fold launches `bank` at for `hidden`-wide rows, or null where the fold does not serve it.
pub fn bankShape(bank: root.Bank, hidden: c_int) ?BankShape {
    const gs = mlx.getShape(bank.gate.trellis);
    const us = mlx.getShape(bank.up.trellis);
    const ds = mlx.getShape(bank.down.trellis);
    if (hidden <= 0 or @mod(hidden, 128) != 0 or gs.len != 4 or us.len != 4 or ds.len != 4 or gs[2] <= 0 or gs[2] > std.math.maxInt(c_int) / 16) return null;
    const inter = gs[2] * 16;
    root.validateClampedProjection(bank.gate, gs[0], hidden, inter) catch return null;
    root.validateClampedProjection(bank.up, gs[0], hidden, inter) catch return null;
    root.validateClampedProjection(bank.down, gs[0], inter, hidden) catch return null;
    if (gs[3] != us[3]) return null;
    const rate = exl3.kFromPackedDim(@intCast(gs[3])) orelse return null;
    const down_rate = exl3.kFromPackedDim(@intCast(ds[3])) orelse return null;
    return .{ .hidden = hidden, .inter = inter, .n = rate.n, .down_n = down_rate.n };
}

/// `moeGatedSharedFolded` with the shared expert's geometry given: `geo` is `riders_gated.geometry(sh, hidden, rows)`
/// for this `sh`, hidden width and row count, read once at load. One that does not fit `x` or `sh` gives null.
pub fn moeGatedSharedFoldedGeo(s: mlx.mlx_stream, x: mlx.mlx_array, bank: root.Bank, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array, geo: *const riders.Geometry) anyerror!?mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("fold_gated_moeGatedSharedFoldedGeo", .{s, x, bank, inds, scores, dec, sh, gate, geo});
    if (!mlx.streamIsGpu(s)) return null;
    const route = riders.Routing.of(x, inds, scores) orelse return null;
    if (!riders.geometryFits(geo.*, sh)) return null;
    return fold(s, x, bank, bankShape(bank, geo.hidden) orelse return null, inds, scores, dec, sh, gate, route, geo.*);
}

/// `moeGatedSharedFoldedGeo` with the routed bank's shape given too: `shape` is `bankShape(bank, hidden)` for these
/// arrays, read once at load.
pub fn moeGatedSharedFoldedBound(s: mlx.mlx_stream, x: mlx.mlx_array, bank: root.Bank, shape: *const BankShape, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array, geo: *const riders.Geometry) anyerror!?mlx.mlx_array {
    if (comptime trellis_call.remote) return trellis_call.call("fold_gated_moeGatedSharedFoldedBound", .{s, x, bank, shape, inds, scores, dec, sh, gate, geo});
    if (!mlx.streamIsGpu(s)) return null;
    const route = riders.Routing.of(x, inds, scores) orelse return null;
    if (!riders.geometryFits(geo.*, sh)) return null;
    return fold(s, x, bank, shape.*, inds, scores, dec, sh, gate, route, geo.*);
}

fn fold(s: mlx.mlx_stream, x: mlx.mlx_array, bank: root.Bank, shape: BankShape, inds: mlx.mlx_array, scores: mlx.mlx_array, dec: exl3.Decode, sh: riders.Shared, gate: ?mlx.mlx_array, route: riders.Routing, geo: riders.Geometry) !?mlx.mlx_array {
    const rows = route.rows;
    const topk = route.topk;
    const hidden = mlx.getShape(x)[2];
    const inter = shape.inter;
    if (geo.hidden != hidden or shape.hidden != hidden or inter <= 0 or @rem(inter, 128) != 0) return null;
    const use_down_prep = (@rem(inter, 128) == 0) and (down_prep_override orelse true);
    if (!use_down_prep and inter > 4096) return null;
    const nsplit_u = kernels.pairSplitCountFor(hidden);
    const nsplit_i: c_int = @intCast(nsplit_u);
    if (@rem(hidden, nsplit_i * 128) != 0 or 2 * @divExact(hidden, nsplit_i) > @as(c_int, @intCast(kernels.PAIR_PREPARED_CAP))) return null;
    const want_logit = sh.logit != null;
    if (!want_logit) {
        const g = gate orelse return null;
        if (mlx.mlx_array_dtype(g) != .bfloat16 or mlx.mlx_array_size(g) != @as(usize, @intCast(rows))) return null;
    }
    dec.requireTable() catch return null;
    if (dec.codebook == .pair1 and (dec.codebook.pair(.{ .n = shape.n }) == null or dec.codebook.pair(.{ .n = shape.down_n }) == null)) return null;
    if (dec.codebook.isHashMask() and (dec.hashMask(.{ .n = shape.n }) == null or dec.hashMask(.{ .n = shape.down_n }) == null)) return null;

    kernels.setDecodeParams(dec);
    const nslots = rows * topk;
    var x2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x2);
    try mlx.check(mlx.mlx_reshape(&x2, x, &[_]c_int{ rows, hidden }, 2, s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, inds, &[_]c_int{nslots}, 1, s));
    var slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(slots);
    try mlx.check(mlx.mlx_astype(&slots, flat, .uint32, s));
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_reshape(&sc, scores, &[_]c_int{nslots}, 1, s));

    const nsplit: c_int = nsplit_i;
    var key: Key = .{ .stage = .pair, .hidden = hidden, .inter = inter, .width = geo.width, .topk = topk, .rows = rows, .nsplit = nsplit, .n = shape.n, .group = geo.group, .logit_group = geo.logit_group, .logit = want_logit, .tr = geo.tr, .layout = kernels.gemvLayout(@divExact(inter, 16)), .dec = dec.effectiveForRate(.{ .n = shape.n }), .shared_first = shared_first };
    const pair = try stageFor(key);
    var buf: [11]mlx.mlx_array = undefined;
    const rider_in = riders.gateUpInputs(sh, x2, &buf);
    var pair_in: [17]mlx.mlx_array = undefined;
    pair_in[0..6].* = .{ x2, bank.gate.suh, bank.up.suh, bank.gate.trellis, bank.up.trellis, slots };
    @memcpy(pair_in[6..][0..rider_in.len], rider_in);
    const pair_ov = try kernels.applyOuts(s, pair.kernel, pair_in[0 .. 6 + rider_in.len], pair.cfg, if (want_logit) 4 else 3);
    defer _ = mlx.mlx_vector_array_free(pair_ov);
    const ig = try get(pair_ov, 0);
    defer _ = mlx.mlx_array_free(ig);
    const iu = try get(pair_ov, 1);
    defer _ = mlx.mlx_array_free(iu);
    const mid = try get(pair_ov, 2);
    defer _ = mlx.mlx_array_free(mid);
    const logit_out: ?mlx.mlx_array = if (want_logit) try get(pair_ov, 3) else null;
    defer if (logit_out) |l| {
        _ = mlx.mlx_array_free(l);
    };

    key.stage = if (use_down_prep) .down_prepared else .down;
    key.logit = false;
    key.n = shape.down_n;
    key.dec = dec.effectiveForRate(.{ .n = shape.down_n });
    key.layout = kernels.gemvLayout(@divExact(hidden, 16));
    const down_stage = try stageFor(key);
    var down_buf: [7]mlx.mlx_array = undefined;
    const rider_down = riders.downInputs(sh, x2, mid, &down_buf);
    var middle_arr: ?mlx.mlx_array = null;
    errdefer if (middle_arr) |m| {
        _ = mlx.mlx_array_free(m);
    };
    var down_in: [14]mlx.mlx_array = undefined;
    const down_a_len: usize = if (use_down_prep) blk: {
        middle_arr = try kernels.prepareDecodeMid(s, ig, iu, bank.gate.svh, bank.up.svh, bank.down.suh, slots, inter, nslots, nsplit);
        down_in[0..3].* = .{ middle_arr.?, bank.down.trellis, slots };
        break :blk 3;
    } else blk: {
        down_in[0..7].* = .{ ig, iu, bank.down.trellis, bank.gate.svh, bank.up.svh, bank.down.suh, slots };
        break :blk 7;
    };
    @memcpy(down_in[down_a_len..][0..rider_down.len], rider_down);
    const down_ov = try kernels.applyOuts(s, down_stage.kernel, down_in[0 .. down_a_len + rider_down.len], down_stage.cfg, 2);
    if (middle_arr) |m| {
        _ = mlx.mlx_array_free(m);
        middle_arr = null;
    }
    defer _ = mlx.mlx_vector_array_free(down_ov);
    const down = try get(down_ov, 0);
    defer _ = mlx.mlx_array_free(down);
    const shared_out = try get(down_ov, 1);
    defer _ = mlx.mlx_array_free(shared_out);

    folded_layers += 1;
    // Pair, [decode_mid,] down, reduce.
    folded_launches += if (use_down_prep) 4 else 3;
    const y = try riders.reduce(s, sh, geo, down, bank.down.svh, slots, sc, hidden, rows, topk, shared_out, logit_out orelse gate.?);
    defer _ = mlx.mlx_array_free(y);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    const xs = mlx.getShape(x);
    try mlx.check(mlx.mlx_reshape(&out, y, xs.ptr, xs.len, s));
    return out;
}
