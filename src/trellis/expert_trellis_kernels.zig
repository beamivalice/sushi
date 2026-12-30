const build_options = @import("build_options");
const std = @import("std");
const types = @import("types.zig");
const bn128 = @import("moe_i8_bn128.zig");
const bm32 = @import("moe_i8_bm32.zig");
const bn64 = @import("moe_i8_bn64.zig");
const mlx = @import("tensor_host").tensor;
const host_side = @import("host_side.zig");
const device = @import("sushi_device");
const sources = @import("sushi_trellis_sources");
const policy = sources.policy;
const log = @import("tensor_host").log;
const io_util = @import("tensor_host").io_util;
const exl3 = sources.format;
const codebook_tables = sources.codebook_tables;
const kernel_src = @import("kernel_source.zig");
const sorted_windows = @import("sorted_windows.zig");
const src_f16 = sources.kernels_source_f16;
const src_i8 = sources.kernels_source_i8;
const src_fused = sources.kernels_source_fused;

comptime {
    std.debug.assert(std.mem.eql(c_int, &policy.GROUP_BUCKETS, &src_fused.GROUP_BUCKETS));
}

var stage_profile_env: ?bool = null;

pub var pair_splits_force: ?u32 = null;

var swiglu_maxabs_env: ?bool = null;

var swiglu_maxabs_dumped: u32 = 0;

pub fn diagEnvValueOn(raw: ?[*:0]const u8) bool {
    const v = raw orelse return false;
    return v[0] != 0 and v[0] != '0';
}

/// Test seam for the fast STQ prefill routed MoE path (`null` = ON).
pub var prefill_fast_override: ?bool = null;

/// Fast STQ prefill routed MoE path: physical grid transpose on NAX GEMMs, single-plane in-place
/// group writes, token-order vec4 prep, vectorized mid, and zero-TG vectorized prefill reduce.
pub fn prefillFastOn() bool {
    return prefill_fast_override orelse true;
}

/// Narrowing GEMMs and the Ultra 1536-square path run column tiles fastest once the table holds
/// at least this many padded rows (`nwin * win`). Below it, windows run fastest. The table's size follows
/// only the chunk's rows and the group's expert count, so the warm's widest and narrowest chunks make both pipelines.
/// Tests lower it to reach the column-tiles arm on a small fixture.
pub var gemm_xy_min_padded_rows: c_int = 32768;

var shape_grid_env: ?bool = null;

/// Test seam for `SUSHI_TRELLIS_MOE_SHAPE_GRID` (legacy `SUSHI_EXL3_MOE_SHAPE_GRID`; `null` reads env, default ON).
pub var shape_grid_override: ?bool = null;

fn shapeGridOn() bool {
    if (shape_grid_override) |v| return v;
    if (shape_grid_env) |v| return v;
    const raw = policy.trellisEnv("MOE_SHAPE_GRID");
    const v = if (raw) |r| (r[0] != 0 and r[0] != '0') else true;
    shape_grid_env = v;
    return v;
}

/// Whether a routed NAX GEMM over `nwin` windows of `win` rows runs windows fastest (`WIN + 65536`, the grid
/// transpose). Grid order changes no product: every arm writes the same bytes.
pub fn gemmGridYx(in_dim: c_int, out_dim: c_int, nwin: c_int, win: c_int) bool {
    if (!prefillFastOn() or nwin <= 1) return false;
    if (!shapeGridOn()) return true;
    return policy.gemmWindowsFirst(in_dim, out_dim, nwin, win, gemm_xy_min_padded_rows, device.current().class);
}

/// Maximum `2 * (IDIM / NSPLIT)` half-elements held by `PAIR_GEMV_SOURCE`'s FC-folded
/// `threadgroup half prepared[7680]` buffer (`metallib_trellis.tg_caps.pair_prepared`).
pub const PAIR_PREPARED_CAP: u32 = policy.PAIR_PREPARED_CAP;

/// A pair-GEMV threadgroup prepares its own slice of x, so the split must cut
/// the hidden dim on a 128-wide Hadamard block boundary (`in_dim % (s * 128) == 0`)
/// and fit inside `PAIR_PREPARED_CAP` (`2 * (in_dim / s) <= 7680`).
pub fn pairSplitCountFor(in_dim: c_int) u32 {
    return policy.pairSplitCount(in_dim, pair_splits_force);
}

pub fn setPairSplitsForTest(n: ?u32) void {
    pair_splits_force = n;
}

/// Routes the decode GEMVs through the generic window reader, one tile per
/// threadgroup: the byte reference the lane funnel's layout is held to.
pub var funnel_off_for_test: bool = false;

pub fn funnelOff() bool {
    return funnel_off_for_test;
}

/// Every prefill reader below K4 reads its weights through funnels whose shifts follow
/// from n; K4 keeps its own packed prefill branch, the same reads at a word-aligned rate.
pub fn funnelReads(n: u32) bool {
    return n != 64;
}

/// How a decode GEMV threadgroup (`FUNNEL`, `OTPT`) reads the bank. The lane
/// funnel carries two output tiles per threadgroup, sharing index math, inputs
/// and the prepare; the other readers carry one.
pub const GemvLayout = policy.GemvLayout;

pub fn gemvLayout(out_tiles: c_int) GemvLayout {
    return policy.gemvLayout(out_tiles, funnel_off_for_test);
}

pub fn addGemvLayout(cfg: mlx.mlx_fast_metal_kernel_config, layout: GemvLayout) !void {
    std.debug.assert(layout.tiles == 1 or layout.tiles == 2);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "FUNNEL", @intFromBool(layout.funnel)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "OTPT", layout.tiles));
}

/// Slots one expert-grouped threadgroup leads on the served MiMo chain.
pub const DECODE_GROUP_MEMBERS: c_int = policy.DECODE_GROUP_MEMBERS;

/// The grouped kernels find an expert's slots with one ballot per 32 slots.
pub const DECODE_GROUP_MAX_SLOTS: c_int = policy.DECODE_GROUP_MAX_SLOTS;

/// Member capacities a grouped kernel is built for; a wider one also runs one output tile per threadgroup.
pub const GROUP_BUCKETS = policy.GROUP_BUCKETS;

/// Routes a multi-row block through the single-slot kernels: the grouped kernels' byte reference.
pub var grouped_off_for_test: bool = false;

/// Overrides the grouping a multi-row block asks for (0 = ungrouped): the tests' and the grouping ubench's arm switch.
pub var group_force: ?c_int = null;

/// Makes the grouped pair prepare its inputs in-kernel instead of reading `pairPrepare`'s plane.
pub var pair_selfprep_for_test: bool = false;

/// The widest member capacity any grouped dispatch has asked for since a test last cleared it.
pub var grouped_widest: c_int = 0;

pub fn addGroup(cfg: mlx.mlx_fast_metal_kernel_config, group: c_int, nslots: c_int) !void {
    _ = nslots;
    if (group == 0) return;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GROUP", group));
}

pub fn logGroupedEngaged(group: c_int) void {
    if (group == 0) return;
    grouped_widest = @max(grouped_widest, group);
    if (grouped_engaged) return;
    grouped_engaged = true;
    log.info("[trellis-decode] expert-grouped rows engaged group={d}\n", .{group});
}

const GroupedSlots = [GROUP_BUCKETS.len]kernel_src.KernelSlots;

/// A bucket wider than a pair keeps its members' accumulators in registers: one output tile per threadgroup.
pub fn groupedLayout(layout: GemvLayout, group: c_int) GemvLayout {
    return policy.groupedLayout(layout, group);
}

fn groupedKernel(
    slots: *GroupedSlots,
    low_g2_slots: ?*kernel_src.KernelSlots,
    dec: exl3.Decode,
    comptime base: [:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    comptime source: fn (std.mem.Allocator, u32) anyerror![:0]u8,
    comptime low_source: ?fn (std.mem.Allocator, u32) anyerror![:0]u8,
    group: c_int,
) !mlx.mlx_fast_metal_kernel {
    inline for (GROUP_BUCKETS, 0..) |bucket, i| {
        if (group == bucket) {
            if (low_source != null and low_g2_slots != null and bucket == 2 and policy.lowRegPairG2(device.current())) {
                if (kernel_src.cachedCodebookKernel(low_g2_slots.?, dec)) |k| return k;
                var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer arena.deinit();
                const body = try low_source.?(arena.allocator(), 2);
                return kernel_src.codebookKernel(low_g2_slots.?, dec, base ++ "_g2_lr", ins, outs, body);
            }
            if (kernel_src.cachedCodebookKernel(&slots[i], dec)) |k| return k;
            var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
            defer arena.deinit();
            const body = try source(arena.allocator(), @intCast(bucket));
            return kernel_src.codebookKernel(&slots[i], dec, base ++ std.fmt.comptimePrint("_g{d}", .{bucket}), ins, outs, body);
        }
    }
    return error.BadTrellisGroup;
}

fn stageProfileOn() bool {
    if (stage_profile_env) |v| return v;
    const v = diagEnvValueOn(policy.trellisEnv("STAGE_PROFILE"));
    stage_profile_env = v;
    return v;
}

fn stagePrint(comptime fmt: []const u8, args: anytype) void {
    if (!stageProfileOn()) return;
    std.debug.print(fmt, args);
}

fn stageEval(a: mlx.mlx_array, name: []const u8) !void {
    if (!stageProfileOn()) return;
    const io = std.Io.Threaded.global_single_threaded.io();
    var sw = io_util.Stopwatch.init(io);
    try mlx.check(mlx.mlx_array_eval(a));
    const ns = sw.read();
    stagePrint("[trellis-stage] {s} {d:.3} ms\n", .{ name, @as(f64, @floatFromInt(ns)) / 1e6 });
    log.info("[trellis-stage] {s} {d:.3} ms\n", .{ name, @as(f64, @floatFromInt(ns)) / 1e6 });
}

fn swigluMaxabsOn() bool {
    if (swiglu_maxabs_env) |v| return v;
    const v = diagEnvValueOn(policy.trellisEnv("SWIGLU_MAXABS"));
    swiglu_maxabs_env = v;
    return v;
}

fn dumpAbsMax(s: mlx.mlx_stream, a: mlx.mlx_array, name: []const u8) !void {
    var ab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ab);
    try mlx.check(mlx.mlx_abs(&ab, a, s));
    var mx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx);
    try mlx.check(mlx.mlx_max(&mx, ab, false, s));
    try mlx.check(mlx.mlx_array_eval(mx));
    var v: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&v, mx));
    log.info("[trellis-maxabs] {s} {d:.6}\n", .{ name, v });
}

pub const DECODE_ROWS_MAX: usize = policy.DECODE_ROWS_MAX;

/// The trellis rate a packed last dim carries: n halfwords per 256-weight tile,
/// K = n/16. Every kernel keys on n, never on an integer K.
pub fn packedRate(last: c_int) !exl3.Rate {
    if (last < 0) return error.BadTrellisShape;
    return exl3.kFromPackedDim(@intCast(last)) orelse error.BadTrellisShape;
}

pub fn usesPrefillArm(rows: usize) bool {
    return policy.usesPrefillArm(rows);
}

pub const UNION_EXPERTS: usize = 512;

pub fn unionUnique(eids: []const u32) u32 {
    var seen: [UNION_EXPERTS]u8 = @splat(0);
    var n: u32 = 0;
    for (eids) |e| {
        if (e >= UNION_EXPERTS) continue;
        if (seen[e] == 0) {
            seen[e] = 1;
            n += 1;
        }
    }
    return n;
}

pub fn unionMultiplicity(eids: []const u32, counts: []u32) u32 {
    var unique: u32 = 0;
    for (eids) |e| {
        if (e >= counts.len) continue;
        if (counts[e] == 0) unique += 1;
        counts[e] += 1;
    }
    return unique;
}

var union_hist_env: ?bool = null;

fn unionHistOn() bool {
    if (union_hist_env) |v| return v;
    const v = diagEnvValueOn(policy.trellisEnv("UNION_HIST"));
    union_hist_env = v;
    return v;
}

pub fn dumpUnionHist(slots_u: mlx.mlx_array, S: usize, K: usize) !void {
    if (!unionHistOn()) return;
    if (S < 2 or K == 0) return;
    // The caller swallows this error, so the latch this eval may raise is ours
    // to drop: left standing it becomes the next decode tick's `TensorFailure`.
    const had_error = mlx.errorPending();
    mlx.check(mlx.mlx_array_eval(slots_u)) catch |e| {
        mlx.dropLatchedErrorUnless(had_error);
        return e;
    };
    const n = S * K;
    const ptr = mlx.mlx_array_data_uint32(slots_u) orelse return;
    const slice = ptr[0..n];
    var counts: [UNION_EXPERTS]u32 = @splat(0);
    const unique = unionMultiplicity(slice, &counts);
    var shared: u32 = 0;
    var max_m: u32 = 0;
    for (counts) |c| {
        if (c >= 2) shared += 1;
        if (c > max_m) max_m = c;
    }
    log.info("[trellis-union] S={d} K={d} assignments={d} unique={d} shared={d} max_mult={d}\n", .{ S, K, n, unique, shared, max_m });
    if (S <= DECODE_ROWS_MAX) return;
    // A prefill layer's per-expert row counts, the input `SUSHI_EXL3_GEMM_COUNTS` replays.
    var buf: [UNION_EXPERTS * 6]u8 = undefined;
    var used: usize = 0;
    for (counts) |c| used += (std.fmt.bufPrint(buf[used..], "{d},", .{c}) catch break).len;
    log.info("[trellis-counts] {s}\n", .{buf[0..used]});
}

/// Rows a routed-expert call sees: the product of every leading dim, never the
/// activation width.
pub fn rowsOfShape(shape: []const c_int) usize {
    if (shape.len < 2) return 1;
    var n: usize = 1;
    for (shape[0 .. shape.len - 1]) |d| n *= @intCast(@max(d, 0));
    return n;
}

pub const RunTable = struct {
    start: []u32,
    len: []u32,
    eid: []u32,
    n: u32,
};

pub fn buildRuns(alloc: std.mem.Allocator, experts: []const u32) !RunTable {
    if (experts.len == 0) return .{ .start = &.{}, .len = &.{}, .eid = &.{}, .n = 0 };
    var n: u32 = 1;
    var i: usize = 1;
    while (i < experts.len) : (i += 1) {
        if (experts[i] != experts[i - 1]) n += 1;
    }
    const start = try alloc.alloc(u32, n);
    errdefer alloc.free(start);
    const len = try alloc.alloc(u32, n);
    errdefer alloc.free(len);
    const eid = try alloc.alloc(u32, n);
    var r: u32 = 0;
    start[0] = 0;
    eid[0] = experts[0];
    i = 1;
    while (i < experts.len) : (i += 1) {
        if (experts[i] != experts[i - 1]) {
            len[r] = @intCast(i - start[r]);
            r += 1;
            start[r] = @intCast(i);
            eid[r] = experts[i];
        }
    }
    len[r] = @intCast(experts.len - start[r]);
    return .{ .start = start, .len = len, .eid = eid, .n = n };
}

/// How a bank's tiles lie: the pack's `[IT][OT][n]`, or `layout.tileMajor`'s `[OT/2][IT][2][n]` (an output tile pair's whole
/// K range is one run). Only the first tile and the k stride of a GEMM differ.
pub const TileOrder = types.TileOrder;

/// Test and GEMM-bench seam: dispatch GEMM_NAX_REFERENCE_SOURCE instead.
pub var nax_reference_override: bool = false;
pub fn setNaxReferenceOverride(v: bool) void {
    nax_reference_override = v;
}

var gemm_nax_ref_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var gemm_sorted_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var gemm_simdmat_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var gemm_sorted_tm_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var gemm_simdmat_tm_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var gemm_nax_tm_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

/// Test and bench seam: false sends a non-NAX GEMM to the scalar SIMD body.
pub var gemm_simdmat_force: ?bool = null;

pub var gemm_simdmat_engaged: bool = false;

var prepare_kernel: ?mlx.mlx_fast_metal_kernel = null;

var finish_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// Thread-local compatibility fallback for legacy callers that do not pass `dec: exl3.Decode` directly.
/// All internal EXL3 kernel builders and dispatchers thread `dec` explicitly.
threadlocal var tls_decode: exl3.Decode = .mul1;

pub fn setDecodeParams(dec: exl3.Decode) void {
    tls_decode = dec;
}

pub fn activeDecode() exl3.Decode {
    return tls_decode;
}

/// Test seam: a hash-mask or PAIR1 codebook's weight kernels decode the scale into every weight and store
/// their sums as they are (the converter's form), built into slot row `N_CB + cbIndex(cb)`.
pub var unfolded_for_test: bool = false;

const IndexedKey = struct { in_dim: c_int, out_dim: c_int, topk: c_int, n: u32 };

const UnaryKey = struct { dim: c_int, topk: c_int };

const GemmSortedKey = struct { in_dim: c_int, out_dim: c_int, rows: c_int, win: c_int, n: u32 };

pub const GEMM_WINDOW_ROWS: c_int = 32;

/// Maximum run supported by all sorted-GEMM bodies; larger runs leave tail rows unwritten.
const GEMM_WINDOW_MAX_ROWS: c_int = 32;

pub const GEMM_I8_WINDOW_MAX_ROWS: c_int = 64;

pub var gemm_win_cached: ?c_int = null;

var gemm_win_pinned: ?bool = null;

pub var gemm_align_cached: ?bool = null;

/// null = not a window these kernels run, so the default stands.
pub fn resolveGemmWindowRows(raw: ?[]const u8) ?c_int {
    const v = raw orelse return null;
    const n = std.fmt.parseInt(c_int, v, 10) catch return null;
    if (n < 1 or n > GEMM_WINDOW_MAX_ROWS) return null;
    return n;
}

fn gemmWindowPinned() bool {
    if (gemm_win_pinned) |p| return p;
    const pinned = resolveGemmWindowRows(policy.trellisEnvSlice("GEMM_WIN")) != null;
    gemm_win_pinned = pinned;
    return pinned;
}

pub fn gemmWindowRows() c_int {
    if (gemm_win_cached) |v| return v;
    const v = blk: {
        const raw = policy.trellisEnvSlice("GEMM_WIN") orelse {
            gemm_win_pinned = false;
            break :blk GEMM_WINDOW_ROWS;
        };
        if (resolveGemmWindowRows(raw)) |n| {
            gemm_win_pinned = true;
            break :blk n;
        }
        gemm_win_pinned = false;
        log.warn("[trellis] SUSHI_TRELLIS_GEMM_WIN={s} is not a window in 1..{d}; keeping {d}\n", .{ raw, GEMM_WINDOW_MAX_ROWS, GEMM_WINDOW_ROWS });
        break :blk GEMM_WINDOW_ROWS;
    };
    gemm_win_cached = v;
    return v;
}

pub fn gemmWindowAligned() bool {
    if (gemm_align_cached) |v| return v;
    var on = true;
    if (policy.trellisEnvSlice("WIN_ALIGN")) |v| {
        if (v.len > 0 and v[0] == '0') on = false;
    }
    gemm_align_cached = on;
    return on;
}

var indexed_coop_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};

var prepare_cfgs: kernel_src.CfgCache(UnaryKey, 8) = .{};

const FinishKey = struct { dim: c_int, topk: c_int, out_dt: mlx.mlx_dtype };

var finish_cfgs: kernel_src.CfgCache(FinishKey, 8) = .{};

var gemm_sorted_cfgs: kernel_src.CfgCache(GemmSortedKey, 64) = .{};

var gemm_simdmat_cfgs: kernel_src.CfgCache(GemmSortedKey, 64) = .{};

var gemm_nax_cfgs: kernel_src.CfgCache(GemmSortedKey, 64) = .{};

const GemmNaxI8Key = struct { in_dim: c_int, out_dim: c_int, rows: c_int, win: c_int, n: u32, inv_sw_h_bits: u16 };

const DenseNaxI8Key = struct { stride: c_int = 0, lo: c_int = 0, in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: u32, inv_sw_h_bits: u16 };
const DenseI8DecodeKey = struct { stride: c_int = 0, lo: c_int = 0, in_dim: c_int, out_dim: c_int, groups: c_int, n: u32, inv_sw_h_bits: u16 };
const DenseI8FastKey = struct { in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, inv_sw_h_bits: u16 };
const DenseI8FastFusedKey = struct { in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, inv_sw_h_bits: u16, out_dt: mlx.mlx_dtype, row_major_out: bool };

var gemm_nax_i8_cfgs: kernel_src.CfgCache(GemmNaxI8Key, 8) = .{};

var dense_nax_i8_cfgs: kernel_src.CfgCache(DenseNaxI8Key, 32) = .{};
var dense_i8_decode_cfgs: kernel_src.CfgCache(DenseI8DecodeKey, 32) = .{};
var dense_i8_fast_cfgs: kernel_src.CfgCache(DenseI8FastKey, 32) = .{};
var dense_i8_fast_fused_cfgs: kernel_src.CfgCache(DenseI8FastFusedKey, 32) = .{};

var gemm_nax_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var gemm_nax_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var gemm_nax_i8_tm_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var resident_dense_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var dense_nax_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var dense_i8_decode_slots: kernel_src.KernelSlots = kernel_src.no_kernels;
var dense_i8_fast_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dense_i8_fast_fused_kernel: ?mlx.mlx_fast_metal_kernel = null;

var prepare_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;

var prepare_i8_cfgs: kernel_src.CfgCache(UnaryKey, 8) = .{};

var gemm_nax_failed_local: bool = false;
pub inline fn gemmNaxFailedPtr() *bool {
    return if (comptime build_options.test_seams) &types.testFlags().gemm_nax_failed else &gemm_nax_failed_local;
}

pub var gemm_nax_i8_failed: bool = false;

/// Test and bench seam: force int8 NAX prefill on (true) or off (false); null reads `SUSHI_TRELLIS_INT8_PREFILL` (legacy `SUSHI_EXL3_INT8_PREFILL`, default on).
var int8_prefill_force_local: ?bool = null;
pub inline fn int8PrefillForcePtr() *?bool {
    return if (comptime build_options.test_seams) &types.testFlags().int8_prefill_force else &int8_prefill_force_local;
}

var int8_prefill_env: ?bool = null;

pub const EnvBool = struct {
    const NONE: u8 = 0;
    const FALSE: u8 = 1;
    const TRUE: u8 = 2;
    loaded: std.atomic.Value(bool) = .init(false),
    val: std.atomic.Value(u8) = .init(NONE),

    pub fn parse(raw: ?[]const u8) u8 {
        const s = raw orelse return NONE;
        if (s.len == 0) return NONE;
        return if (s[0] == '0' or s[0] == 'f' or s[0] == 'F' or s[0] == 'n' or s[0] == 'N') FALSE else TRUE;
    }

    pub fn get(self: *@This(), comptime name: [*:0]const u8) ?bool {
        return self.getDual(name, null);
    }

    pub fn getDual(self: *@This(), comptime canonical: [*:0]const u8, comptime legacy: ?[*:0]const u8) ?bool {
        if (!self.loaded.load(.acquire)) {
            const raw = std.c.getenv(canonical) orelse if (legacy) |leg| std.c.getenv(leg) else null;
            const parsed = parse(if (raw) |r| std.mem.span(r) else null);
            self.val.store(parsed, .release);
            self.loaded.store(true, .release);
        }
        return switch (self.val.load(.acquire)) {
            FALSE => false,
            TRUE => true,
            else => null,
        };
    }
};

var env_m16_f16_kpar: EnvBool = .{};

/// Runtime env override `SUSHI_TRELLIS_M16_F16` (legacy `SUSHI_EXL3_M16_F16`; `null` = policy default: ON for Class.d PAIR1 tile_major `nslots <= 16*E`).
pub fn m16F16KparForce() ?bool {
    return env_m16_f16_kpar.getDual("SUSHI_TRELLIS_M16_F16", "SUSHI_EXL3_M16_F16");
}

/// Test seam: force decode-once dense INT8 NAX GEMM (`BM=64, BN=128`) on/off (`null` = ON).
var dense_i8_fast_force_local: ?bool = null;
pub inline fn denseI8FastForcePtr() *?bool {
    return if (comptime build_options.test_seams) &types.testFlags().dense_i8_fast_force else &dense_i8_fast_force_local;
}

/// Minimum row count where decode-once dense INT8 NAX amortizes over zero-scratch on-the-fly decode.
pub const DENSE_I8_FAST_MIN_ROWS: c_int = 32;

/// Default maximum weight count for direct `innerDenseNaxI8View` decode-once (`1 << 26` weights = `64 MiB` of `int8`,
/// matching `trunk_gemm.DECODED_MAX_WEIGHTS` f16 bytes and excluding `lm_head`).
pub const DENSE_I8_FAST_DEFAULT_MAX_WEIGHTS: usize = 1 << 26;

/// Observable counter of `decodeDenseI8` dispatches (tests assert bypass on unbilled / oversized banks).
var dense_i8_decode_calls_local: usize = 0;
pub inline fn denseI8DecodeCallsPtr() *usize {
    return if (comptime build_options.test_seams) &types.testFlags().dense_i8_decode_calls else &dense_i8_decode_calls_local;
}

/// Test and bench seam: force int8 NAX routed MoE prefill on (true) or off (false); null reads `SUSHI_TRELLIS_INT8_MOE` (legacy `SUSHI_EXL3_INT8_MOE`, default on).
var int8_moe_force_local: ?bool = null;
pub inline fn int8MoeForcePtr() *?bool {
    return if (comptime build_options.test_seams) &types.testFlags().int8_moe_force else &int8_moe_force_local;
}

var env_int8_moe: EnvBool = .{};

/// Explicit routed INT8 MoE override: the test seam first, else `SUSHI_TRELLIS_INT8_MOE` (legacy `SUSHI_EXL3_INT8_MOE`).
/// `true` forces routed INT8 past the Class.s occupancy floor, `false` disables it, `null` follows policy (default on).
pub fn int8MoeOverride() ?bool {
    if (int8MoeForcePtr().*) |v| return v;
    return env_int8_moe.getDual("SUSHI_TRELLIS_INT8_MOE", "SUSHI_EXL3_INT8_MOE");
}

pub fn int8PrefillEnabled() bool {
    if (int8PrefillForcePtr().*) |v| return v;
    if (int8_prefill_env) |v| return v;
    const off = if (policy.trellisEnvSlice("INT8_PREFILL")) |s|
        std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false")
    else
        false;
    int8_prefill_env = !off;
    return !off;
}

pub fn denseI8FastEnabled() bool {
    return denseI8FastForcePtr().* orelse true;
}

/// Whether the decode-once dense INT8 NAX path (`BM=64, BN=128` 8-SG) can serve
/// stream `s`. Cooler (`host_side.of(s) == 1`) requires `sushi_trellis_dense_i8_decode` / `sushi_trellis_dense_i8_gemm` /
/// `sushi_trellis_dense_i8_gemm_fused` registered in `metallib_trellis_dense.zig`.
pub fn denseI8FastServes(s: mlx.mlx_stream) bool {
    _ = s;
    return denseI8FastEnabled() and int8PrefillActive();
}

/// Whether decode-once dense INT8 NAX serves `groups` banks (`in_dim x out_dim`) over `rows` rows within `max_weights`
/// (`1` byte per weight).
pub fn denseI8FastServesDims(s: mlx.mlx_stream, rows: usize, in_dim: c_int, out_dim: c_int, groups: usize, min_rows: c_int, max_weights: usize) bool {
    if (!denseI8FastServes(s)) return false;
    if (in_dim <= 0 or out_dim <= 0 or @rem(in_dim, 128) != 0 or @rem(out_dim, 128) != 0 or groups == 0 or min_rows < 0) return false;
    if (rows < @as(usize, @intCast(min_rows))) return false;
    const w_per_group = std.math.mul(usize, @intCast(in_dim), @intCast(out_dim)) catch return false;
    const total_weights = std.math.mul(usize, groups, w_per_group) catch return false;
    return total_weights <= max_weights;
}

pub fn int8MoeEnabled() bool {
    return int8MoeOverride() orelse true;
}

/// A NAX launch has worked in this process. A launch that fails after that is the launch's own failure (a pass the
/// engine refuses by name, memory), not the arm's: it is returned, and the arm stays on.
var gemm_nax_worked: bool = false;

const PairPrepKey = struct { in_dim: c_int, nslots: c_int, topk: c_int };

const PairGemvKey = struct { in_dim: c_int, out_dim: c_int, nslots: c_int, nsplit: c_int, topk: c_int, n: u32, layout: GemvLayout, group: c_int };

const DownFusedKey = struct { in_dim: c_int, out_dim: c_int, nslots: c_int, nsplit: c_int, n: u32, layout: GemvLayout, group: c_int = 0 };

const MidKey = struct { stride: c_int = 0, lo: c_int = 0, dim: c_int, nslots: c_int, limit: c_int = 0 };

pub const DecodeReduceKey = struct { out_dim: c_int, rows: c_int, topk: c_int, dtype: mlx.mlx_dtype };

const DecodeReduceExpandKey = struct { out_dim: c_int, rows: c_int, topk: c_int, dtype: mlx.mlx_dtype, expand_dt: mlx.mlx_dtype };

var pair_gemv_cfgs: kernel_src.CfgCache(PairGemvKey, 8) = .{};

var mid_cfgs: kernel_src.CfgCache(MidKey, 8) = .{};

var mid_i8_cfgs: kernel_src.CfgCache(MidKey, 8) = .{};

var reduce_cfgs: kernel_src.CfgCache(DecodeReduceKey, 8) = .{};

var reduce_shared_expand_cfgs: kernel_src.CfgCache(DecodeReduceExpandKey, 8) = .{};

var down_fused_cfgs: kernel_src.CfgCache(DownFusedKey, 8) = .{};

var token_pair_prep_cfgs: kernel_src.CfgCache(PairPrepKey, 8) = .{};

var token_pair_prep_i8_cfgs: kernel_src.CfgCache(PairPrepKey, 8) = .{};

const ScatterKey = struct { dim: c_int, nslots: c_int };

var token_scatter_cfgs: kernel_src.CfgCache(ScatterKey, 8) = .{};

var token_pair_prepare_kernel: ?mlx.mlx_fast_metal_kernel = null;

var token_pair_unsorted_kernel: ?mlx.mlx_fast_metal_kernel = null;

var token_pair_prepare_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;

var token_pair_unsorted_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;

var token_scatter_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub var fused_dispatches: u32 = 0;

var apply_host_ns: u64 = 0;

var apply_host_n: u32 = 0;

var apply_host_layers: u32 = 0;

var apply_host_dumps: u32 = 0;

var apply_ubench_env: ?bool = null;

fn applyUbenchOn() bool {
    if (apply_ubench_env) |v| return v;
    const v = diagEnvValueOn(std.c.getenv("SUSHI_DECODE_TICK_UBENCH"));
    apply_ubench_env = v;
    return v;
}

pub fn resetFusedDispatchCount() void {
    fused_dispatches = 0;
}

pub fn fusedDispatchCount() u32 {
    return fused_dispatches;
}

pub fn gemmNaxOn() bool {
    return policy.naxAvailable(device.current(), .{ .gemm_nax_failed = gemmNaxFailedPtr().* });
}

/// Whether zero-middleman `int8 x int8` NAX dense prefill is enabled and supported on the active hardware.
pub fn int8PrefillActive() bool {
    return int8PrefillEnabled() and gemmNaxOn() and !gemm_nax_i8_failed;
}

/// Whether zero-middleman `int8 x int8` NAX routed MoE prefill is enabled (default on, opt-out `SUSHI_EXL3_INT8_MOE=0`) and active.
pub fn int8MoeActive() bool {
    return int8PrefillActive() and int8MoeEnabled();
}

/// Records a successful INT8 NAX GEMM dispatch for funnel telemetry and NAX health latching.
pub fn noteNaxI8Dispatch(n: u32) void {
    noteNaxI8DispatchFor(n, activeDecode());
}

pub fn noteNaxI8DispatchFor(n: u32, dec: exl3.Decode) void {
    if (@import("build_options").test_seams) sorted_i8_nax_calls += 1;
    logFunnel(dec.effectiveForRate(.{ .n = n }), funnelReads(n), n, .nax, .int8);
    gemm_nax_worked = true;
}

/// Whether zero-middleman `int8 x int8` NAX prefill serves `(dec, rate, out_dim)`.
pub fn int8NaxServes(dec: exl3.Decode, rate: exl3.Rate, out_dim: c_int) bool {
    if (!int8PrefillActive()) return false;
    return @rem(out_dim, 128) == 0 and exl3.int8WeightScale(dec, rate) != null;
}

/// Builds and proves the NAX GEMM kernel of `dec` and `order` now, on `s`, the stream the forwards run on: the proof
/// is a launch like any other, so a load proves the kernel where it will run it.
/// On the host's own engine a kernel that cannot be proven is the load's error, with what the proof latched: every GPU
/// that load runs on has the arm, so a failure there is a fault, never a reason to serve another arm's bytes. On MLX's
/// stream the arm is declined, as a GPU without matrix units needs.
pub fn prepareGemmNax(dec: exl3.Decode, order: TileOrder, s: mlx.mlx_stream) anyerror!void {
    if (!gemmNaxOn()) return;
    const had_error = mlx.errorPending();
    _ = getGemmNaxKernelFor(dec, order, s) catch |e| {
        if (host_side.of(s) == 1) return e;
        mlx.dropLatchedErrorUnless(had_error);
    };
    if (int8MoeActive()) {
        _ = getGemmNaxI8KernelFor(dec, order, s) catch |e| {
            if (host_side.of(s) == 1) return e;
            mlx.dropLatchedErrorUnless(had_error);
        };
    }
    if (int8PrefillActive() and order == .pack) {
        _ = getDenseNaxI8KernelFor(dec, s) catch |e| {
            if (host_side.of(s) == 1) return e;
            mlx.dropLatchedErrorUnless(had_error);
        };
    }
}

pub fn prepareGemmNaxI8(dec: exl3.Decode, order: TileOrder, s: mlx.mlx_stream) anyerror!void {
    if (!int8MoeActive()) return;
    const had_error = mlx.errorPending();
    _ = getGemmNaxI8KernelFor(dec, order, s) catch |e| {
        if (host_side.of(s) == 1) return e;
        mlx.dropLatchedErrorUnless(had_error);
    };
}

// Capability is independent of the dispatch failure latch: tests must still
// probe the real kernel after an earlier dispatch fell back to SIMD.
pub fn gemmNaxAvailable() bool {
    return device.current().has(.matrix_g17);
}

fn getGemmNaxKernel(dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
    return getGemmNaxKernelFor(dec, .pack, mlx.gpuStream());
}

/// Where the NAX GEMM kernel of `dec` and `order` is kept once proven.
fn gemmNaxSlot(dec: exl3.Decode, order: TileOrder) *?mlx.mlx_fast_metal_kernel {
    const ref = nax_reference_override and order == .pack;
    const slots = if (ref) &gemm_nax_ref_kernel else if (order == .tile_major) &gemm_nax_tm_kernel else &gemm_nax_kernel;
    return &slots[kernel_src.slotRow(dec, false)][dec.window.index()];
}

/// Whether the NAX GEMM kernel of `dec` and `order` is built and proven.
pub fn gemmNaxProven(dec: exl3.Decode, order: TileOrder) bool {
    return gemmNaxSlot(dec, order).* != null;
}

/// A test's hold on a proven kernel: its slot left empty until `putBack`.
pub const TakenGemmNax = struct {
    slot: *?mlx.mlx_fast_metal_kernel,
    kernel: ?mlx.mlx_fast_metal_kernel,

    pub fn putBack(self: *TakenGemmNax) void {
        if (self.slot.*) |k| _ = mlx.mlx_fast_metal_kernel_free(k);
        self.slot.* = self.kernel;
    }
};

pub fn takeGemmNaxForTest(dec: exl3.Decode, order: TileOrder) TakenGemmNax {
    const slot = gemmNaxSlot(dec, order);
    defer slot.* = null;
    return .{ .slot = slot, .kernel = slot.* };
}

/// The kernel of `dec` and `order`, built and proven on `s` at its first use. A dry recording runs no
/// launch, so its proof would prove nothing: a kernel not yet proven there is refused, and the load proves it first
/// (`prepareGemmNax`).
fn getGemmNaxKernelFor(dec: exl3.Decode, order: TileOrder, s: mlx.mlx_stream) !mlx.mlx_fast_metal_kernel {
    const ref = nax_reference_override and order == .pack;
    const slots = if (ref) &gemm_nax_ref_kernel else if (order == .tile_major) &gemm_nax_tm_kernel else &gemm_nax_kernel;
    const unfolded = @import("build_options").test_seams and kernel_src.foldScale(dec.codebook) != 1 and unfolded_for_test;
    const slot = &slots[kernel_src.slotRow(dec, unfolded)][dec.window.index()];
    if (slot.*) |k| return k;
    if (host_side.dry()) return error.TrellisKernelProofDry;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header = try kernel_src.codebookHeader(alloc, dec, unfolded, src_f16.GEMM_NAX_INCLUDES, src_f16.GEMM_NAX_FRAGS);
    const base: [:0]const u8 = if (ref) "sushi_trellis_k4_gemm_nax_ref" else if (order == .tile_major) "sushi_trellis_k4_gemm_nax_tm" else "sushi_trellis_k4_gemm_nax";
    const source: [:0]const u8 = if (ref) src_f16.GEMM_NAX_REFERENCE_SOURCE else if (order == .tile_major) src_f16.GEMM_NAX_TM_SOURCE else src_f16.GEMM_NAX_SOURCE;
    const name = try kernel_src.codebookKernelName(alloc, dec, base, unfolded);
    const kernel = buildNaxGemmKernel(source, header, name.ptr, s) orelse {
        if (host_side.of(s) == 1) return error.MetalKernelCompileFailed;
        gemmNaxFailedPtr().* = true;
        log.info("[trellis-gemm] NAX arm declined (kernel probe failed); the sorted GEMM serves prefill\n", .{});
        return error.MetalKernelCompileFailed;
    };
    slot.* = kernel;
    return kernel;
}

fn getGemmNaxI8KernelFor(dec: exl3.Decode, order: TileOrder, s: mlx.mlx_stream) !mlx.mlx_fast_metal_kernel {
    const slots = if (order == .tile_major) &gemm_nax_i8_tm_kernel else &gemm_nax_i8_kernel;
    const slot = &slots[kernel_src.slotRow(dec, false)][dec.window.index()];
    if (slot.*) |k| return k;
    if (host_side.dry()) return error.TrellisKernelProofDry;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header = try kernel_src.codebookHeader(alloc, dec, false, src_f16.GEMM_NAX_INCLUDES, src_f16.GEMM_NAX_FRAGS);
    const base: [:0]const u8 = if (order == .tile_major) "sushi_trellis_k4_gemm_nax_i8_tm" else "sushi_trellis_k4_gemm_nax_i8";
    const name = try kernel_src.codebookKernelName(alloc, dec, base, false);
    const source = if (order == .tile_major) src_i8.GEMM_NAX_I8_TM_SOURCE else src_i8.GEMM_NAX_I8_SOURCE;
    const kernel = buildNaxI8GemmKernel(dec, source, header, name.ptr, s) orelse {
        if (host_side.of(s) == 1) return error.MetalKernelCompileFailed;
        gemm_nax_i8_failed = true;
        return error.MetalKernelCompileFailed;
    };
    slot.* = kernel;
    return kernel;
}

fn buildNaxI8GemmKernel(dec: exl3.Decode, source: [:0]const u8, header: [:0]const u8, name: [*:0]const u8, s: mlx.mlx_stream) ?mlx.mlx_fast_metal_kernel {
    const input_names = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (kernel.ctx == null) return null;
    if (probeNaxI8Gemm(dec, kernel, s)) return kernel;
    _ = mlx.mlx_fast_metal_kernel_free(kernel);
    return null;
}

fn probeNaxI8Gemm(dec: exl3.Decode, kernel: mlx.mlx_fast_metal_kernel, s: mlx.mlx_stream) bool {
    const scope = host_side.enter(s);
    defer scope.end();
    const had_error = mlx.errorPending();
    defer if (host_side.of(s) != 1) mlx.dropLatchedErrorUnless(had_error);
    const rate_n: u32 = if (dec.table) |ti| codebook_tables.tables[ti].rateOf(0).n else 32;
    const ws = exl3.int8WeightScale(dec, .{ .n = rate_n }) orelse return false;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const in_dim: c_int = 128;
    const out_dim: c_int = 128;
    if (mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, out_dim }, 2, .float16) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_set_grid(cfg, out_dim * 4, 1, 1) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IDIM", in_dim) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ODIM", out_dim) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WIN", GEMM_I8_WINDOW_MAX_ROWS) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NHW", @intCast(rate_n)) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INV_SW_H", @intCast(ws.inv_sw_h_bits)) != 0) return false;
    const xh = std.mem.zeroes([128]i8);
    const x = host_side.made(mlx.mlx_array_new_data(&xh, &[_]c_int{ 1, in_dim }, 2, .int8)) catch return false;
    defer _ = mlx.mlx_array_free(x);
    const xsh = [_]f32{0.0};
    const xs = host_side.made(mlx.mlx_array_new_data(&xsh, &[_]c_int{ 1, 1 }, 2, .float32)) catch return false;
    defer _ = mlx.mlx_array_free(xs);
    const n_trellis = 8 * 8 * @as(usize, rate_n);
    const th = std.heap.page_allocator.alloc(u16, n_trellis) catch return false;
    defer std.heap.page_allocator.free(th);
    @memset(th, 0);
    const trellis = host_side.made(mlx.mlx_array_new_data(th.ptr, &[_]c_int{ 1, 8, 8, @intCast(rate_n) }, 4, .uint16)) catch return false;
    defer _ = mlx.mlx_array_free(trellis);
    const zero = [_]u32{0};
    const one = [_]u32{1};
    const eids = host_side.made(mlx.mlx_array_new_data(&zero, &[_]c_int{1}, 1, .uint32)) catch return false;
    defer _ = mlx.mlx_array_free(eids);
    const starts = host_side.made(mlx.mlx_array_new_data(&zero, &[_]c_int{1}, 1, .uint32)) catch return false;
    defer _ = mlx.mlx_array_free(starts);
    const nlive = host_side.made(mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .uint32)) catch return false;
    defer _ = mlx.mlx_array_free(nlive);
    const inputs = [_]mlx.mlx_array{ x, xs, trellis, eids, starts, nlive };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    if (mlx.mlx_fast_metal_kernel_apply(&outputs, kernel, inputs_vec, cfg, s) != 0) return false;
    if (mlx.mlx_vector_array_size(outputs) != 1) return false;
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_vector_array_get(&out, outputs, 0) != 0) return false;
    if (mlx.mlx_array_eval(out) != 0) return false;
    return !mlx.errorPending();
}

/// Metal JIT-compiles a kernel at its first EVAL, not at apply, so a source the
/// toolchain rejects is proven here on a one-tile problem before any prefill
/// depends on it. null = the arm is unusable; the latch it raised is dropped.
pub fn buildNaxGemmKernel(source: [:0]const u8, header: [:0]const u8, name: [*:0]const u8, s: mlx.mlx_stream) ?mlx.mlx_fast_metal_kernel {
    const input_names = [_][*:0]const u8{ "x", "trellis", "eids", "wstarts", "wnlive" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (kernel.ctx == null) return null;
    if (probeNaxGemm(kernel, s)) return kernel;
    _ = mlx.mlx_fast_metal_kernel_free(kernel);
    return null;
}

fn probeNaxGemm(kernel: mlx.mlx_fast_metal_kernel, s: mlx.mlx_stream) bool {
    const scope = host_side.enter(s);
    defer scope.end();
    const had_error = mlx.errorPending();
    // On the host's own engine a failed proof is an error of its caller's, which reads what it latched.
    defer if (host_side.of(s) != 1) mlx.dropLatchedErrorUnless(had_error);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const in_dim: c_int = 16;
    const out_dim: c_int = 128;
    if (mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, out_dim }, 2, .float16) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_set_grid(cfg, out_dim, 1, 1) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IDIM", in_dim) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ODIM", out_dim) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "WIN", gemmWindowRows()) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NHW", 64) != 0) return false;
    const xh = std.mem.zeroes([16]u16);
    const x = host_side.made(mlx.mlx_array_new_data(&xh, &[_]c_int{ 1, in_dim }, 2, .float16)) catch return false;
    defer _ = mlx.mlx_array_free(x);
    const th = std.mem.zeroes([8 * 64]u16);
    const trellis = host_side.made(mlx.mlx_array_new_data(&th, &[_]c_int{ 1, 1, 8, 64 }, 4, .uint16)) catch return false;
    defer _ = mlx.mlx_array_free(trellis);
    const zero = [_]u32{0};
    const one = [_]u32{1};
    const eids = host_side.made(mlx.mlx_array_new_data(&zero, &[_]c_int{1}, 1, .uint32)) catch return false;
    defer _ = mlx.mlx_array_free(eids);
    const starts = host_side.made(mlx.mlx_array_new_data(&zero, &[_]c_int{1}, 1, .uint32)) catch return false;
    defer _ = mlx.mlx_array_free(starts);
    const nlive = host_side.made(mlx.mlx_array_new_data(&one, &[_]c_int{1}, 1, .uint32)) catch return false;
    defer _ = mlx.mlx_array_free(nlive);
    const inputs = [_]mlx.mlx_array{ x, trellis, eids, starts, nlive };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    if (mlx.mlx_fast_metal_kernel_apply(&outputs, kernel, inputs_vec, cfg, s) != 0) return false;
    if (mlx.mlx_vector_array_size(outputs) != 1) return false;
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_vector_array_get(&out, outputs, 0) != 0) return false;
    if (mlx.mlx_array_eval(out) != 0) return false;
    return !mlx.errorPending();
}

fn getGemmSortedKernel(dec: exl3.Decode, order: TileOrder) !mlx.mlx_fast_metal_kernel {
    const ins = [_][*:0]const u8{ "x", "trellis", "eids", "wstarts", "wnlive" };
    const outs = [_][*:0]const u8{"y"};
    return switch (order) {
        .pack => kernel_src.codebookKernel(&gemm_sorted_kernel, dec, "sushi_trellis_k4_gemm_sorted", &ins, &outs, src_f16.GEMM_SORTED_SOURCE),
        .tile_major => kernel_src.codebookKernel(&gemm_sorted_tm_kernel, dec, "sushi_trellis_k4_gemm_sorted_tm", &ins, &outs, src_f16.GEMM_SORTED_TM_SOURCE),
    };
}

fn getGemmSimdmatKernel(dec: exl3.Decode, order: TileOrder) !mlx.mlx_fast_metal_kernel {
    const ins = [_][*:0]const u8{ "x", "trellis", "eids", "wstarts", "wnlive" };
    const outs = [_][*:0]const u8{"y"};
    return switch (order) {
        .pack => kernel_src.codebookKernelWith(&gemm_simdmat_kernel, dec, "sushi_trellis_k4_gemm_simdmat", &ins, &outs, src_f16.GEMM_SIMDMAT_SOURCE, src_f16.GEMM_SIMDMAT_FRAGS),
        .tile_major => kernel_src.codebookKernelWith(&gemm_simdmat_tm_kernel, dec, "sushi_trellis_k4_gemm_simdmat_tm", &ins, &outs, src_f16.GEMM_SIMDMAT_TM_SOURCE, src_f16.GEMM_SIMDMAT_FRAGS),
    };
}

/// Widest window the simdmat sorted-GEMM body serves on non-NAX GPUs.
pub const GEMM_SIMDMAT_WINDOW_MAX_ROWS: c_int = 64;

/// Pure window-row decision for a prefill GEMM: on non-NAX with an unpinned default window,
/// an `out_dim > 0` multiple of 64 takes the 64-row simdmat window.
pub fn prefillGemmWindowRowsFor(nax: bool, base: c_int, pinned: bool, simdmat_force: ?bool, out_dim: c_int) c_int {
    if (nax or pinned or base != GEMM_WINDOW_ROWS) return base;
    if (simdmat_force) |f| if (!f) return base;
    if (out_dim <= 0 or @rem(out_dim, 64) != 0) return base;
    return GEMM_SIMDMAT_WINDOW_MAX_ROWS;
}

/// Window rows for a prefill GEMM: on non-NAX an out_dim multiple of 64 takes the 64-row simdmat window.
pub fn prefillGemmWindowRows(out_dim: c_int) c_int {
    const base = gemmWindowRows();
    return prefillGemmWindowRowsFor(gemmNaxOn(), base, gemmWindowPinned(), gemm_simdmat_force, out_dim);
}

/// Maps a sorted-GEMM window limit and row count to the tightest precompiled
/// `k4_gemm_simdmat` / `_tm` `WIN` variant (`16`, `32` or `64` in `metallib_trellis_moe.zig`).
pub fn simdmatWindowRows(n: c_int, win: c_int) c_int {
    return if (win <= 16 or n <= 16) 16 else if (win <= 32 or n <= 32) 32 else GEMM_SIMDMAT_WINDOW_MAX_ROWS;
}

fn sortedGemmCfg(cache: *kernel_src.CfgCache(GemmSortedKey, 64), key: GemmSortedKey) !mlx.mlx_fast_metal_kernel_config {
    if (cache.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ key.rows, key.out_dim }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", key.in_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", key.out_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WIN", key.win));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(key.n)));
    cache.put(key, c);
    return c;
}

fn applySortedGemm(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, x: mlx.mlx_array, trellis: mlx.mlx_array, eids: mlx.mlx_array, tab: WindowTable, into: ?mlx.mlx_array) !mlx.mlx_array {
    const inputs = [_]mlx.mlx_array{ x, trellis, eids, tab.starts, tab.nlives };
    return applyGemmInputs(s, kernel, cfg, &inputs, into);
}

fn applyGemmInputs(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, cfg: mlx.mlx_fast_metal_kernel_config, inputs: []const mlx.mlx_array, into: ?mlx.mlx_array) !mlx.mlx_array {
    const inputs_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(applyOut(&outputs_vec, kernel, inputs_vec, cfg, s, into));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}

pub const WindowTable = types.WindowTable;

var gemm_sel_logged: bool = false;

fn logGemmSelector(win: c_int, aligned: bool, nwin: c_int, n: c_int) void {
    if (n < 2048) return;
    if (gemm_sel_logged) return;
    gemm_sel_logged = true;
    log.info("[trellis-gemm] win={d} aligned={d} nwin={d} mixed={d} n={d}\n", .{
        win,
        @intFromBool(aligned),
        nwin,
        @as(u32, if (aligned) 0 else 1),
        n,
    });
}

fn buildWindowTable(s: mlx.mlx_stream, eids: mlx.mlx_array, n: c_int, win: c_int) !WindowTable {
    return buildWindowTableHost(s, eids, n, win);
}

pub fn gemmWindowTable(s: mlx.mlx_stream, eids: mlx.mlx_array, n: c_int, win: c_int, aligned: bool) anyerror!WindowTable {
    const scope = host_side.enter(s);
    defer scope.end();
    return if (aligned) buildWindowTable(s, eids, n, win) else buildStrideTable(n, win);
}

pub fn buildWindowTableHost(s: mlx.mlx_stream, eids: mlx.mlx_array, n: c_int, win: c_int) !WindowTable {
    const scope = host_side.enter(s);
    defer scope.end();
    const ids = try std.heap.page_allocator.alloc(u32, @intCast(n));
    defer std.heap.page_allocator.free(ids);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, eids, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    switch (mlx.mlx_array_dtype(contig)) {
        .uint32 => {
            const p = mlx.mlx_array_data_uint32(contig) orelse return error.F16Unreadable;
            @memcpy(ids, p[0..ids.len]);
        },
        .int32 => {
            const p = mlx.mlx_array_data_int32(contig) orelse return error.F16Unreadable;
            for (ids, 0..) |*d, i| d.* = @intCast(p[i]);
        },
        else => return error.BadTrellisShape,
    }
    const runs = try buildRuns(std.heap.page_allocator, ids);
    defer std.heap.page_allocator.free(runs.start);
    defer std.heap.page_allocator.free(runs.len);
    defer std.heap.page_allocator.free(runs.eid);
    const w: u32 = @intCast(win);
    var nwin_u: u32 = 0;
    var r: u32 = 0;
    while (r < runs.n) : (r += 1) {
        nwin_u += (runs.len[r] + w - 1) / w;
    }
    const sh = try std.heap.page_allocator.alloc(u32, nwin_u);
    defer std.heap.page_allocator.free(sh);
    const lh = try std.heap.page_allocator.alloc(u32, nwin_u);
    defer std.heap.page_allocator.free(lh);
    var k: u32 = 0;
    r = 0;
    while (r < runs.n) : (r += 1) {
        var off: u32 = 0;
        while (off < runs.len[r]) {
            const live = @min(w, runs.len[r] - off);
            sh[k] = runs.start[r] + off;
            lh[k] = live;
            k += 1;
            off += live;
        }
    }
    const starts = try host_side.made(mlx.mlx_array_new_data(sh.ptr, &[_]c_int{@intCast(nwin_u)}, 1, .uint32));
    errdefer _ = mlx.mlx_array_free(starts);
    const nlives = try host_side.made(mlx.mlx_array_new_data(lh.ptr, &[_]c_int{@intCast(nwin_u)}, 1, .uint32));
    if (stageProfileOn()) {
        stagePrint("[trellis-stage] win_table_host nwin={d} n={d} win={d} eval=eids\n", .{ nwin_u, n, win });
    }
    return .{ .starts = starts, .nlives = nlives, .nwin = @intCast(nwin_u) };
}

fn buildStrideTable(n: c_int, win: c_int) !WindowTable {
    const w: u32 = @intCast(win);
    const nn: u32 = @intCast(n);
    const nwin_u = (nn + w - 1) / w;
    const sh = try std.heap.page_allocator.alloc(u32, nwin_u);
    defer std.heap.page_allocator.free(sh);
    const lh = try std.heap.page_allocator.alloc(u32, nwin_u);
    defer std.heap.page_allocator.free(lh);
    var i: u32 = 0;
    while (i < nwin_u) : (i += 1) {
        const st = i * w;
        sh[i] = st;
        lh[i] = @min(w, nn - st);
    }
    const starts = try host_side.made(mlx.mlx_array_new_data(sh.ptr, &[_]c_int{@intCast(nwin_u)}, 1, .uint32));
    errdefer _ = mlx.mlx_array_free(starts);
    const nlives = try host_side.made(mlx.mlx_array_new_data(lh.ptr, &[_]c_int{@intCast(nwin_u)}, 1, .uint32));
    if (stageProfileOn()) {
        stagePrint("[trellis-stage] win_table_stride nwin={d} n={d} win={d}\n", .{ nwin_u, n, win });
    }
    return .{ .starts = starts, .nlives = nlives, .nwin = @intCast(nwin_u) };
}

pub fn windowStats(ids: []const u32, win: u32, aligned: bool) struct { nwin: u32, mixed: u32, decodes: u32 } {
    if (aligned) {
        const runs = buildRuns(std.heap.page_allocator, ids) catch return .{ .nwin = 0, .mixed = 0, .decodes = 0 };
        defer std.heap.page_allocator.free(runs.start);
        defer std.heap.page_allocator.free(runs.len);
        defer std.heap.page_allocator.free(runs.eid);
        var nwin: u32 = 0;
        var r: u32 = 0;
        while (r < runs.n) : (r += 1) {
            nwin += (runs.len[r] + win - 1) / win;
        }
        return .{ .nwin = nwin, .mixed = 0, .decodes = nwin };
    }
    const nwin = (@as(u32, @intCast(ids.len)) + win - 1) / win;
    var mixed: u32 = 0;
    var decodes: u32 = 0;
    var w: u32 = 0;
    while (w < nwin) : (w += 1) {
        const st = w * win;
        const nlive = @min(win, @as(u32, @intCast(ids.len)) - st);
        var runs_here: u32 = 1;
        var i: u32 = 1;
        while (i < nlive) : (i += 1) {
            if (ids[st + i] != ids[st + i - 1]) runs_here += 1;
        }
        decodes += runs_here;
        if (runs_here > 1) mixed += 1;
    }
    return .{ .nwin = nwin, .mixed = mixed, .decodes = decodes };
}

pub fn innerGemmSorted(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
) !mlx.mlx_array {
    return innerGemmSortedWinAlign(s, x, trellis, eids, gemmWindowRows(), gemmWindowAligned());
}

pub fn innerGemmSortedWin(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
) !mlx.mlx_array {
    return innerGemmSortedWinAlign(s, x, trellis, eids, win, true);
}

pub fn innerGemmSortedWinAlign(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or tsh.len != 4) return error.BadTrellisShape;
    if (win <= 0 or win > GEMM_WINDOW_MAX_ROWS) return error.BadTrellisShape;
    const tab = try gemmWindowTable(s, eids, xsh[0], win, aligned);
    defer _ = mlx.mlx_array_free(tab.starts);
    defer _ = mlx.mlx_array_free(tab.nlives);
    return innerGemmSortedTable(s, x, trellis, eids, win, aligned, tab);
}

/// The window table depends only on the sorted slots, so a layer's three
/// projections share one: each build is a host eval that drains the GPU.
pub fn innerGemmSortedTable(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
) anyerror!mlx.mlx_array {
    return innerGemmSortedTableFor(s, x, trellis, eids, win, aligned, tab, activeDecode());
}

pub fn innerGemmSortedTableFor(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    dec: exl3.Decode,
) anyerror!mlx.mlx_array {
    return innerGemmSortedTableOrderedFor(s, x, trellis, eids, win, aligned, tab, .pack, dec);
}

/// `innerGemmSortedTable` over a bank whose tiles lie in `order`: the same words feed the same decode and MMA order,
/// so the planes are the pack order's, byte for byte.
pub fn innerGemmSortedTableOrdered(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
) !mlx.mlx_array {
    return innerGemmSortedTableOrderedFor(s, x, trellis, eids, win, aligned, tab, order, activeDecode());
}

pub fn innerGemmSortedTableOrderedFor(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
    dec: exl3.Decode,
) !mlx.mlx_array {
    return gemmSortedInto(s, x, trellis, eids, win, aligned, tab, order, null, dec);
}

/// `innerGemmSortedTableOrdered` writing its windows' live rows over `into`, a plane of the engine's of the output's
/// shape: the rows no window of `tab` holds keep what `into` holds, so the groups of a rate-grouped bank write one plane.
pub const PreparedI8 = types.PreparedI8;

pub const TileView = types.TileView;

const ResidentGemmKey = struct {
    tiles: TileView,
    it_stride: c_int,
    ot_stride: c_int,
    n: u32,
    rows: c_int,
    win: c_int,
    inv_sw: ?u16,
    threads: c_int = 128,
};

var resident_gemm_cfgs: kernel_src.CfgCache(ResidentGemmKey, 64) = .{};

var resident_gemm_slots: [2][2]kernel_src.KernelSlots = @splat(@splat(kernel_src.no_kernels));
var resident_gemm_kpar_slots: [2]kernel_src.KernelSlots = @splat(kernel_src.no_kernels);

pub fn residentGemmVariant(comptime i8_act: bool, comptime pm: bool) struct { slots: *kernel_src.KernelSlots, name: [:0]const u8 } {
    const name = "sushi_trellis_resident_gemm" ++ (if (i8_act) "_i8" else "") ++ (if (pm) "_pm" else "");
    return .{ .slots = &resident_gemm_slots[@intFromBool(i8_act)][@intFromBool(pm)], .name = name };
}

fn residentGemmKernel(dec: exl3.Decode, comptime i8_act: bool, comptime pm: bool) !mlx.mlx_fast_metal_kernel {
    const raw = if (i8_act)
        (if (pm) src_i8.GEMM_NAX_I8_TM_SOURCE else src_i8.GEMM_NAX_I8_SOURCE)
    else
        (if (pm) src_f16.GEMM_NAX_TM_SOURCE else src_f16.GEMM_NAX_SOURCE);
    const ins = if (i8_act) &[_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" } else &[_][*:0]const u8{ "x", "trellis", "eids", "wstarts", "wnlive" };
    const variant = residentGemmVariant(i8_act, pm);
    return kernel_src.codebookKernelWith(variant.slots, dec, variant.name, ins, &.{"y"}, src_f16.residentGemm(raw, pm), src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
}

fn residentGemmKparKernel(dec: exl3.Decode, comptime pm: bool) !mlx.mlx_fast_metal_kernel {
    const raw = if (pm) src_f16.GEMM_NAX_KPAR_TM_SOURCE else src_f16.GEMM_NAX_KPAR_SOURCE;
    const name = if (pm) "sushi_trellis_resident_gemm_kpar_pm" else "sushi_trellis_resident_gemm_kpar";
    return kernel_src.codebookKernelWith(&resident_gemm_kpar_slots[@intFromBool(pm)], dec, name, &.{ "x", "trellis", "eids", "wstarts", "wnlive" }, &.{"y"}, src_f16.residentGemm(raw, pm), src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
}

pub fn residentGemmSorted(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    xs: ?mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    tab: WindowTable,
    order: TileOrder,
    tiles: TileView,
    into: ?mlx.mlx_array,
) !mlx.mlx_array {
    return residentGemmSortedFor(s, x, xs, trellis, eids, win, tab, order, tiles, into, activeDecode());
}

pub fn residentGemmSortedFor(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    xs: ?mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    tab: WindowTable,
    order: TileOrder,
    tiles: TileView,
    into: ?mlx.mlx_array,
    policy_dec: exl3.Decode,
) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const ts = mlx.getShape(trellis);
    const sh = mlx.getShape(x);
    if (ts.len != 4 or sh.len != 2 or !tiles.fits(ts[1], ts[2]) or sh[1] != tiles.it * 16 or sh[0] <= 0 or
        mlx.mlx_array_dtype(trellis) != .uint16 or !gemmNaxOn() or tab.nwin <= 0 or win <= 0)
        return error.BadTrellisShape;
    const rate = try packedRate(ts[3]);
    const dec = policy_dec.effectiveForRate(rate);
    const out_dim = tiles.ot * 16;
    if (out_dim <= 0 or @rem(out_dim, 64) != 0) return error.BadTrellisShape;
    const inv_sw: ?u16 = if (xs) |scales| blk: {
        const ss = mlx.getShape(scales);
        if (mlx.mlx_array_dtype(x) != .int8 or mlx.mlx_array_dtype(scales) != .float32 or ss.len != 2 or
            @rem(tiles.it, 8) != 0 or ss[0] != sh[0] or ss[1] != @divExact(tiles.it, 8) or win > GEMM_I8_WINDOW_MAX_ROWS) return error.BadTrellisShape;
        break :blk (exl3.int8WeightScale(dec, rate) orelse return error.BadTrellisShape).inv_sw_h_bits;
    } else blk: {
        if (mlx.mlx_array_dtype(x) != .float16 or win > GEMM_WINDOW_MAX_ROWS) return error.BadTrellisShape;
        break :blk null;
    };
    const allow_bn128 = !@import("build_options").test_seams or bn128.moe_i8_bn128_force != false;
    const allow_bm32 = !@import("build_options").test_seams or bm32.force != false;
    const pm = order == .tile_major;
    const want_bm16 = xs != null and allow_bn128 and (tab.sparse_verify or tab.moe_i8_schedule == .bm16_bn128);
    if (xs) |scales| {
        if (want_bm16) {
            if (!bn128.serves(tiles, order)) {
                if (allow_bm32 and bm32.serves(tiles, order))
                    return bm32.gemmSortedFor(s, x, scales, trellis, eids, win, tab, order, tiles, into, dec);
                if (bn64.serves(tiles, order))
                    return bn64.gemmSortedOrdered(s, x, scales, trellis, eids, win, tab, order, tiles, into, dec);
            }
        } else {
            const want_bm32 = tab.moe_i8_schedule == .bm32_bn64 or (tab.moe_i8_schedule == .bm16_bn128 and !allow_bn128);
            if (want_bm32 and allow_bm32 and bm32.serves(tiles, order))
                return bm32.gemmSortedFor(s, x, scales, trellis, eids, win, tab, order, tiles, into, dec);
            if (tab.moe_i8_schedule == .bm64_bn64_4sg and bn64.serves4Sg(tiles, order))
                return bn64.gemmSorted4Sg(s, x, scales, trellis, eids, win, tab, tiles, into, dec);
            const want_bn64 = tab.moe_i8_schedule == .bm64_bn64_8sg or tab.moe_i8_schedule == .bm64_bn64_4sg or (want_bm32 and !allow_bm32);
            if (want_bn64 and bn64.serves(tiles, order))
                return bn64.gemmSortedOrdered(s, x, scales, trellis, eids, win, tab, order, tiles, into, dec);
        }
    }
    const use_f16_kpar = xs == null and tab.f16_kpar and @rem(out_dim, 32) == 0;
    if (!use_f16_kpar and @rem(out_dim, 128) != 0) return error.BadTrellisShape;
    const sparse = want_bm16 and bn128.serves(tiles, order);
    const grid_yx = gemmGridYx(sh[1], out_dim, tab.nwin, win);
    const grouped = use_f16_kpar and tab.group_grid != null;
    const eff_win = WindowTable.encodedWin(win, grid_yx, grouped);
    const tg_threads: c_int = if (use_f16_kpar) 256 else 128;
    const key: ResidentGemmKey = .{ .tiles = tiles, .it_stride = ts[1], .ot_stride = ts[2], .rows = sh[0], .n = rate.n, .win = eff_win, .inv_sw = inv_sw, .threads = tg_threads };
    const cfg = resident_gemm_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ sh[0], out_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, tg_threads, 1, 1));
        inline for (.{ "NHW", "IDIM", "ODIM", "WIN", "IT_STRIDE", "OT_STRIDE", "IT_LO", "OT_LO" }, .{ @as(c_int, @intCast(rate.n)), sh[1], out_dim, eff_win, ts[1], ts[2], tiles.it_lo, tiles.ot_lo }) |name, value|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, name, value));
        if (inv_sw) |bits| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SW_H", bits));
        resident_gemm_cfgs.put(key, c);
        break :blk c;
    };
    if (use_f16_kpar or (xs != null and !sparse)) {
        const col_tgs = @divExact(out_dim, 32);
        const width = if (grouped) tab.group_grid.? else tab.nwin;
        const gx = std.math.mul(c_int, if (grid_yx) width else col_tgs, tg_threads) catch return error.BadTrellisShape;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, if (grid_yx) col_tgs else width, 1));
    } else {
        const dims = try bn128.grid(out_dim, tab.nwin, grid_yx);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, dims[0], dims[1], 1));
    }
    if (xs) |scales| {
        const k = if (sparse) try bn128.kernel(dec, order) else if (pm) try residentGemmKernel(dec, true, true) else try residentGemmKernel(dec, true, false);
        const inputs = [_]mlx.mlx_array{ x, scales, trellis, eids, tab.starts, tab.nlives };
        const out = try applyGemmInputs(s, k, cfg, &inputs, into);
        if (sparse) {
            if (@import("build_options").test_seams) {
                bn128.calls += 1;
                if (order == .pack and into != null) pack_i8_into_windows += @intCast(tab.nwin);
            }
            noteNaxI8DispatchFor(rate.n, dec);
        }
        return out;
    }
    const k = if (use_f16_kpar)
        (if (pm) try residentGemmKparKernel(dec, true) else try residentGemmKparKernel(dec, false))
    else if (pm)
        try residentGemmKernel(dec, false, true)
    else
        try residentGemmKernel(dec, false, false);
    return applySortedGemm(s, k, cfg, x, trellis, eids, tab, into);
}

pub fn innerGemmSortedTableOrderedI8(
    s: mlx.mlx_stream,
    x: PreparedI8,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
) anyerror!mlx.mlx_array {
    return innerGemmSortedTableOrderedI8For(s, x, trellis, eids, win, aligned, tab, order, activeDecode());
}

pub fn innerGemmSortedTableOrderedI8For(
    s: mlx.mlx_stream,
    x: PreparedI8,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
    dec: exl3.Decode,
) anyerror!mlx.mlx_array {
    return gemmSortedI8Into(s, x, trellis, eids, win, aligned, tab, order, null, dec);
}

pub fn innerGemmSortedTableOrderedI8Into(
    s: mlx.mlx_stream,
    x: PreparedI8,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
    into: mlx.mlx_array,
) !mlx.mlx_array {
    return innerGemmSortedTableOrderedI8IntoFor(s, x, trellis, eids, win, aligned, tab, order, into, activeDecode());
}

pub fn innerGemmSortedTableOrderedI8IntoFor(
    s: mlx.mlx_stream,
    x: PreparedI8,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
    into: mlx.mlx_array,
    dec: exl3.Decode,
) !mlx.mlx_array {
    return gemmSortedI8Into(s, x, trellis, eids, win, aligned, tab, order, into, dec);
}

fn gemmNaxI8Cfg(key: GemmNaxI8Key) !mlx.mlx_fast_metal_kernel_config {
    if (gemm_nax_i8_cfgs.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ key.rows, key.out_dim }, 2, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", key.in_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", key.out_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "WIN", key.win));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(key.n)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SW_H", @intCast(key.inv_sw_h_bits)));
    gemm_nax_i8_cfgs.put(key, c);
    return c;
}

fn gemmSortedI8Into(
    s: mlx.mlx_stream,
    x: PreparedI8,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
    into: ?mlx.mlx_array,
    policy_dec: exl3.Decode,
) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const xsh = mlx.getShape(x.q);
    const xssh = mlx.getShape(x.scales);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or xssh.len != 2 or tsh.len != 4) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(x.q) != .int8 or mlx.mlx_array_dtype(x.scales) != .float32) return error.BadTrellisShape;
    if (win <= 0 or win > GEMM_I8_WINDOW_MAX_ROWS) return error.BadTrellisShape;
    const n = xsh[0];
    const in_dim = xsh[1];
    const out_dim = tsh[2] * 16;
    if (n <= 0 or in_dim <= 0 or out_dim <= 0) return error.BadTrellisShape;
    const rate = try packedRate(tsh[3]);
    if (tsh[1] * 16 != in_dim or xssh[0] != n or xssh[1] * 128 != in_dim) return error.BadTrellisShape;
    if (@rem(out_dim, 128) != 0 or tab.nwin <= 0 or !gemmNaxOn()) return error.BadTrellisShape;
    const dec = policy_dec.effectiveForRate(rate);
    const ws = exl3.int8WeightScale(dec, rate) orelse return error.BadTrellisShape;
    logGemmSelector(win, aligned, tab.nwin, n);
    const allow_bn128 = !@import("build_options").test_seams or bn128.moe_i8_bn128_force != false;
    const allow_bm32 = !@import("build_options").test_seams or bm32.force != false;
    if (tab.sparse_verify or (tab.moe_i8_schedule != null and tab.moe_i8_schedule != .bm64_bn32)) {
        const tiles: TileView = .{ .it = tsh[1], .ot = tsh[2] };
        const sched = if (tab.sparse_verify) policy.MoeI8Schedule.bm16_bn128 else tab.moe_i8_schedule.?;
        const served = switch (sched) {
            .bm16_bn128 => (allow_bn128 and bn128.serves(tiles, order)) or (allow_bm32 and bm32.serves(tiles, order)) or (!allow_bn128 and !allow_bm32 and bn64.serves(tiles, order)),
            .bm32_bn64 => (allow_bm32 and bm32.serves(tiles, order)) or (!allow_bm32 and bn64.serves(tiles, order)),
            .bm64_bn64_4sg => bn64.serves4Sg(tiles, order) or bn64.serves(tiles, order),
            .bm64_bn64_8sg => bn64.serves(tiles, order),
            .bm64_bn32 => false,
        };
        if (served) return residentGemmSortedFor(s, x.q, x.scales, trellis, eids, win, tab, order, tiles, into, dec);
    }
    const nk = try getGemmNaxI8KernelFor(dec, order, s);
    const grid_yx = gemmGridYx(in_dim, out_dim, tab.nwin, win);
    const eff_win: c_int = if (grid_yx) win + 65536 else win;
    const cfg = try gemmNaxI8Cfg(.{ .in_dim = in_dim, .out_dim = out_dim, .rows = n, .win = eff_win, .n = rate.n, .inv_sw_h_bits = ws.inv_sw_h_bits });
    const col_tgs = @divExact(out_dim, 32);
    const grid_x = std.math.mul(c_int, if (grid_yx) tab.nwin else col_tgs, 128) catch return error.BadTrellisShape;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, if (grid_yx) col_tgs else tab.nwin, 1));
    const inputs = [_]mlx.mlx_array{ x.q, x.scales, trellis, eids, tab.starts, tab.nlives };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    if (applyOut(&outputs, nk, inputs_vec, cfg, s, into) != 0 or mlx.mlx_vector_array_size(outputs) != 1) return error.TrellisGemmLaunchFailed;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs, 0));
    if (@import("build_options").test_seams and order == .pack and into != null) pack_i8_into_windows += @intCast(tab.nwin);
    noteNaxI8DispatchFor(rate.n, dec);
    return out;
}

fn getDenseNaxI8KernelFor(dec: exl3.Decode, s: mlx.mlx_stream) !mlx.mlx_fast_metal_kernel {
    const slot = &dense_nax_i8_kernel[kernel_src.slotRow(dec, false)][dec.window.index()];
    if (slot.*) |k| return k;
    if (host_side.dry()) return error.TrellisKernelProofDry;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header = try kernel_src.codebookHeader(alloc, dec, false, src_f16.GEMM_NAX_INCLUDES, src_f16.GEMM_NAX_FRAGS);
    const name = try kernel_src.codebookKernelName(alloc, dec, "sushi_trellis_dense_nax_i8", false);
    const kernel = buildDenseNaxI8Kernel(dec, src_i8.GEMM_NAX_I8_DENSE_SOURCE, header, name.ptr, s) orelse {
        if (host_side.of(s) == 1) return error.MetalKernelCompileFailed;
        gemm_nax_i8_failed = true;
        return error.MetalKernelCompileFailed;
    };
    slot.* = kernel;
    return kernel;
}

fn buildDenseNaxI8Kernel(dec: exl3.Decode, source: [:0]const u8, header: [:0]const u8, name: [*:0]const u8, s: mlx.mlx_stream) ?mlx.mlx_fast_metal_kernel {
    const input_names = [_][*:0]const u8{ "x", "xs", "trellis" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (kernel.ctx == null) return null;
    if (probeDenseNaxI8(dec, kernel, s)) return kernel;
    _ = mlx.mlx_fast_metal_kernel_free(kernel);
    return null;
}

fn probeDenseNaxI8(dec: exl3.Decode, kernel: mlx.mlx_fast_metal_kernel, s: mlx.mlx_stream) bool {
    const scope = host_side.enter(s);
    defer scope.end();
    const had_error = mlx.errorPending();
    defer if (host_side.of(s) != 1) mlx.dropLatchedErrorUnless(had_error);
    const rate_n: u32 = if (dec.table) |ti| codebook_tables.tables[ti].rateOf(0).n else 32;
    const ws = exl3.int8WeightScale(dec, .{ .n = rate_n }) orelse return false;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const in_dim: c_int = 128;
    const out_dim: c_int = 128;
    if (mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, out_dim }, 2, .float16) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_set_grid(cfg, out_dim * 4, 1, 1) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "IDIM", in_dim) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ODIM", out_dim) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NHW", @intCast(rate_n)) != 0) return false;
    if (mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "INV_SW_H", @intCast(ws.inv_sw_h_bits)) != 0) return false;
    const xh = std.mem.zeroes([128]i8);
    const x = host_side.made(mlx.mlx_array_new_data(&xh, &[_]c_int{ 1, in_dim }, 2, .int8)) catch return false;
    defer _ = mlx.mlx_array_free(x);
    const xsh = [_]f32{0.0};
    const xs = host_side.made(mlx.mlx_array_new_data(&xsh, &[_]c_int{ 1, 1 }, 2, .float32)) catch return false;
    defer _ = mlx.mlx_array_free(xs);
    const th = std.heap.page_allocator.alloc(u16, 8 * 8 * @as(usize, rate_n)) catch return false;
    defer std.heap.page_allocator.free(th);
    @memset(th, 0);
    const trellis = host_side.made(mlx.mlx_array_new_data(th.ptr, &[_]c_int{ 1, 8, 8, @intCast(rate_n) }, 4, .uint16)) catch return false;
    defer _ = mlx.mlx_array_free(trellis);
    const inputs = [_]mlx.mlx_array{ x, xs, trellis };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    if (mlx.mlx_fast_metal_kernel_apply(&outputs, kernel, inputs_vec, cfg, s) != 0) return false;
    if (mlx.mlx_vector_array_size(outputs) != 1) return false;
    var out = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out);
    if (mlx.mlx_vector_array_get(&out, outputs, 0) != 0) return false;
    if (mlx.mlx_array_eval(out) != 0) return false;
    return !mlx.errorPending();
}

pub fn innerDenseNaxI8(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array) anyerror!mlx.mlx_array {
    return innerDenseNaxI8ViewFor(s, x, trellis, null, activeDecode());
}

pub fn innerDenseNaxI8For(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array, dec: exl3.Decode) !mlx.mlx_array {
    return innerDenseNaxI8ViewFor(s, x, trellis, null, dec);
}

pub fn innerDenseNaxI8View(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array, columns: ?TileView) !mlx.mlx_array {
    return innerDenseNaxI8ViewFor(s, x, trellis, columns, activeDecode());
}

pub fn innerDenseNaxI8ViewFor(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array, columns: ?TileView, dec: exl3.Decode) !mlx.mlx_array {
    const tsh = mlx.getShape(trellis);
    const xsh = mlx.getShape(x.q);
    if (tsh.len == 4 and xsh.len == 2 and tsh[0] >= 1 and xsh[0] > 0 and @rem(xsh[0], tsh[0]) == 0) {
        const groups: usize = @intCast(tsh[0]);
        const rows: usize = @intCast(@divExact(xsh[0], tsh[0]));
        const in_dim = tsh[1] * 16;
        const out_dim = (if (columns) |tiles| tiles.ot else tsh[2]) * 16;
        if (denseI8FastServesDims(s, rows, in_dim, out_dim, groups, DENSE_I8_FAST_MIN_ROWS, DENSE_I8_FAST_DEFAULT_MAX_WEIGHTS))
            return innerDenseNaxI8FastFor(s, x, trellis, columns, dec);
    }
    return innerDenseNaxI8OnTheFlyFor(s, x, trellis, columns, dec);
}

/// Zero-scratch on-the-fly dense INT8 NAX GEMM (`GEMM_NAX_I8_DENSE_SOURCE` / `DENSE_I8_COLUMNS`),
/// decoding trellis weights in threadgroup memory without allocating a `[G, out_dim, in_dim]` `int8` buffer.
pub fn innerDenseNaxI8OnTheFly(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array, columns: ?TileView) !mlx.mlx_array {
    return innerDenseNaxI8OnTheFlyFor(s, x, trellis, columns, activeDecode());
}

pub fn innerDenseNaxI8OnTheFlyFor(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array, columns: ?TileView, policy_dec: exl3.Decode) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const xsh = mlx.getShape(x.q);
    const xssh = mlx.getShape(x.scales);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or xssh.len != 2 or tsh.len != 4 or tsh[0] < 1) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(trellis) != .uint16 or mlx.mlx_array_dtype(x.q) != .int8 or mlx.mlx_array_dtype(x.scales) != .float32) return error.BadTrellisShape;
    const groups = tsh[0];
    const total_rows = xsh[0];
    if (total_rows <= 0 or @rem(total_rows, groups) != 0) return error.BadTrellisShape;
    const rows = @divExact(total_rows, groups);
    const in_dim = xsh[1];
    if (columns) |tiles| if (!tiles.fits(tsh[1], tsh[2]) or tiles.it != tsh[1] or tiles.it_lo != 0) return error.BadTrellisShape;
    const out_dim = (if (columns) |tiles| tiles.ot else tsh[2]) * 16;
    const rate = try packedRate(tsh[3]);
    const dec = policy_dec.effectiveForRate(rate);
    if (in_dim <= 0 or out_dim <= 0) return error.BadTrellisShape;
    if (tsh[1] * 16 != in_dim or xssh[0] != total_rows or xssh[1] * 128 != in_dim) return error.BadTrellisShape;
    if (@rem(out_dim, 128) != 0 or !gemmNaxOn()) return error.BadTrellisShape;
    const grid_x = std.math.cast(c_int, @as(i64, out_dim) * 4) orelse return error.BadTrellisShape;
    const grid_y = std.math.cast(c_int, @divFloor(@as(i64, rows) + 127, 128)) orelse return error.BadTrellisShape;
    const ws = exl3.int8WeightScale(dec, rate) orelse return error.BadTrellisShape;
    const k = if (columns != null)
        try kernel_src.codebookKernelWith(&resident_dense_i8_kernel, dec, "sushi_trellis_dense_nax_i8_columns", &.{ "x", "xs", "trellis" }, &.{"y"}, src_i8.DENSE_I8_COLUMNS, src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS)
    else
        try getDenseNaxI8KernelFor(dec, s);
    const key = DenseNaxI8Key{ .stride = if (columns != null) tsh[2] else 0, .lo = if (columns) |col| col.ot_lo else 0, .in_dim = in_dim, .out_dim = out_dim, .rows = total_rows, .groups = groups, .n = rate.n, .inv_sw_h_bits = ws.inv_sw_h_bits };
    const cfg = dense_nax_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_rows, out_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SW_H", @intCast(ws.inv_sw_h_bits)));
        if (columns != null) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", key.stride));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", key.lo));
        }
        dense_nax_i8_cfgs.put(key, c);
        break :blk c;
    };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, groups));
    const inputs = [_]mlx.mlx_array{ x.q, x.scales, trellis };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    if (applyOut(&outputs, k, inputs_vec, cfg, s, null) != 0 or mlx.mlx_vector_array_size(outputs) != 1) return error.TrellisGemmLaunchFailed;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs, 0));
    logFunnel(dec, funnelReads(rate.n), rate.n, .nax, .int8);
    gemm_nax_worked = true;
    return out;
}

fn getDenseI8FastKernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, source: [:0]const u8) !mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const outs = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&outs, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, src_i8.GEMM_NAX_I8_HEADER, true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

/// Decodes STQ `trellis` `[G, IT, OT_STRIDE, NHW]` (or column view) once into `[G, out_dim, in_dim]` `int8`.
pub fn decodeDenseI8(s: mlx.mlx_stream, trellis: mlx.mlx_array, columns: ?TileView) !mlx.mlx_array {
    return decodeDenseI8For(s, trellis, columns, activeDecode());
}

pub fn decodeDenseI8For(s: mlx.mlx_stream, trellis: mlx.mlx_array, columns: ?TileView, policy_dec: exl3.Decode) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const tsh = mlx.getShape(trellis);
    if (tsh.len != 4 or tsh[0] < 1 or mlx.mlx_array_dtype(trellis) != .uint16) return error.BadTrellisShape;
    if (columns) |tiles| if (!tiles.fits(tsh[1], tsh[2]) or tiles.it != tsh[1] or tiles.it_lo != 0) return error.BadTrellisShape;
    const groups = tsh[0];
    const in_dim = tsh[1] * 16;
    const ot = if (columns) |tiles| tiles.ot else tsh[2];
    const out_dim = ot * 16;
    if (in_dim <= 0 or out_dim <= 0 or @rem(out_dim, 32) != 0 or @rem(in_dim, 32) != 0) return error.BadTrellisShape;
    const rate = try packedRate(tsh[3]);
    const dec = policy_dec.effectiveForRate(rate);
    const ws = exl3.int8WeightScale(dec, rate) orelse return error.BadTrellisShape;
    const key = DenseI8DecodeKey{
        .stride = if (columns != null) tsh[2] else 0,
        .lo = if (columns) |col| col.ot_lo else 0,
        .in_dim = in_dim,
        .out_dim = out_dim,
        .groups = groups,
        .n = rate.n,
        .inv_sw_h_bits = ws.inv_sw_h_bits,
    };
    const cfg = dense_i8_decode_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ groups, out_dim, in_dim }, 3, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divFloor(@divExact(ot, 2) + 3, 4) * 128, @divExact(tsh[1], 2), groups));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SW_H", @intCast(ws.inv_sw_h_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", key.stride));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", key.lo));
        dense_i8_decode_cfgs.put(key, c);
        break :blk c;
    };
    const k = try kernel_src.codebookKernelWith(&dense_i8_decode_slots, dec, "sushi_trellis_dense_i8_decode", &.{"trellis"}, &.{"y"}, src_i8.DENSE_I8_DECODE_SOURCE, src_f16.GEMM_NAX_INCLUDES ++ src_f16.GEMM_NAX_FRAGS);
    const ov = try applyOuts(s, k, &.{trellis}, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, ov, 0));
    denseI8DecodeCallsPtr().* += 1;
    return out;
}

pub const DenseI8Args = struct {
    groups: c_int,
    total_rows: c_int,
    rows: c_int,
    in_dim: c_int,
    out_dim: c_int,
    rate: exl3.Rate,
    inv_sw_h_bits: u16,
    dec: exl3.Decode = .mul1,
};

pub fn validateDenseI8Args(x: PreparedI8, trellis: mlx.mlx_array, columns: ?TileView) !DenseI8Args {
    return validateDenseI8ArgsFor(x, trellis, columns, activeDecode());
}

pub fn validateDenseI8ArgsFor(x: PreparedI8, trellis: mlx.mlx_array, columns: ?TileView, dec: exl3.Decode) !DenseI8Args {
    const xsh = mlx.getShape(x.q);
    const xssh = mlx.getShape(x.scales);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or xssh.len != 2 or tsh.len != 4 or tsh[0] < 1) return error.BadTrellisShape;
    if (mlx.mlx_array_dtype(trellis) != .uint16 or mlx.mlx_array_dtype(x.q) != .int8 or mlx.mlx_array_dtype(x.scales) != .float32) return error.BadTrellisShape;
    const groups = tsh[0];
    const total_rows = xsh[0];
    if (total_rows <= 0 or @rem(total_rows, groups) != 0) return error.BadTrellisShape;
    const rows = @divExact(total_rows, groups);
    const in_dim = xsh[1];
    if (columns) |tiles| if (!tiles.fits(tsh[1], tsh[2]) or tiles.it != tsh[1] or tiles.it_lo != 0) return error.BadTrellisShape;
    const out_dim = (if (columns) |tiles| tiles.ot else tsh[2]) * 16;
    const rate = try packedRate(tsh[3]);
    if (in_dim <= 0 or out_dim <= 0) return error.BadTrellisShape;
    if (tsh[1] * 16 != in_dim or xssh[0] != total_rows or xssh[1] * 128 != in_dim) return error.BadTrellisShape;
    if (@rem(out_dim, 128) != 0 or !gemmNaxOn()) return error.BadTrellisShape;
    const eff = dec.effectiveForRate(rate);
    const ws = exl3.int8WeightScale(eff, rate) orelse return error.BadTrellisShape;
    return .{ .groups = groups, .total_rows = total_rows, .rows = rows, .in_dim = in_dim, .out_dim = out_dim, .rate = rate, .inv_sw_h_bits = ws.inv_sw_h_bits, .dec = eff };
}

/// Decode-once `BM=64, BN=128` 8-SG dense INT8 NAX GEMM returning `inner: float16 [G*rows, out_dim]`.
pub fn innerDenseNaxI8Fast(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array, columns: ?TileView) !mlx.mlx_array {
    return innerDenseNaxI8FastFor(s, x, trellis, columns, activeDecode());
}

pub fn innerDenseNaxI8FastFor(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array, columns: ?TileView, dec: exl3.Decode) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const a = try validateDenseI8ArgsFor(x, trellis, columns, dec);
    const w = try decodeDenseI8For(s, trellis, columns, dec);
    defer _ = mlx.mlx_array_free(w);
    return innerDenseNaxI8FastW(s, x, a, w);
}

/// The GEMM of `innerDenseNaxI8Fast` over weights already decoded by `decodeDenseI8`.
pub fn innerDenseNaxI8FastW(s: mlx.mlx_stream, x: PreparedI8, a: DenseI8Args, w: mlx.mlx_array) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const tile = src_i8.dense_i8_tile;
    if (a.rows <= 0 or a.groups <= 0 or a.in_dim <= 0 or @rem(a.in_dim, 128) != 0 or a.out_dim <= 0 or @rem(a.out_dim, @as(c_int, @intCast(tile.bn()))) != 0) return error.BadTrellisShape;
    const col_tiles = std.math.cast(c_int, @divExact(@as(i64, a.out_dim), tile.bn())) orelse return error.BadTrellisShape;
    const row_blocks = std.math.cast(c_int, @divFloor(@as(i64, a.rows) + tile.bm() - 1, tile.bm())) orelse return error.BadTrellisShape;
    const rows_x = policy.denseI8GridRowsX(a.rows, a.in_dim, a.out_dim);
    const grid_x = std.math.cast(c_int, @as(i64, if (rows_x) row_blocks else col_tiles) * tile.threads()) orelse return error.BadTrellisShape;
    const grid_y = if (rows_x) col_tiles else row_blocks;
    const k = try getDenseI8FastKernel(&dense_i8_fast_kernel, "sushi_trellis_dense_i8_gemm", &.{ "x", "xs", "w" }, src_i8.GEMM_NAX_I8_FAST_SOURCE);
    const key = DenseI8FastKey{ .in_dim = a.in_dim, .out_dim = a.out_dim, .rows = a.total_rows, .groups = a.groups, .inv_sw_h_bits = a.inv_sw_h_bits };
    const cfg = dense_i8_fast_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ a.total_rows, a.out_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @intCast(tile.threads()), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", a.in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", a.out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SW_H", @intCast(a.inv_sw_h_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_X", @intFromBool(rows_x)));
        dense_i8_fast_cfgs.put(key, c);
        break :blk c;
    };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, a.groups));
    const out = try applyUnary(s, k, &.{ x.q, x.scales, w }, cfg);
    logFunnel(a.dec, funnelReads(a.rate.n), a.rate.n, .nax, .int8);
    gemm_nax_worked = true;
    return out;
}

/// Decode-once `BM=64, BN=128` 8-SG dense INT8 NAX GEMM with fused `half`-rounded `H128 * svh` epilogue,
/// returning `[rows, groups * out_dim]` when `row_major_out` else `[groups * rows, out_dim]` in `out_dt`.
pub fn denseNaxI8FastFused(
    s: mlx.mlx_stream,
    x: PreparedI8,
    trellis: mlx.mlx_array,
    svh: mlx.mlx_array,
    columns: ?TileView,
    out_dt: mlx.mlx_dtype,
    row_major_out: bool,
) anyerror!mlx.mlx_array {
    return denseNaxI8FastFusedFor(s, x, trellis, svh, columns, out_dt, row_major_out, activeDecode());
}

pub fn denseNaxI8FastFusedFor(
    s: mlx.mlx_stream,
    x: PreparedI8,
    trellis: mlx.mlx_array,
    svh: mlx.mlx_array,
    columns: ?TileView,
    out_dt: mlx.mlx_dtype,
    row_major_out: bool,
    dec: exl3.Decode,
) anyerror!mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const a = try validateDenseI8ArgsFor(x, trellis, columns, dec);
    const svh_sh = mlx.getShape(svh);
    if (mlx.mlx_array_dtype(svh) != .float16 or svh_sh.len != 2 or svh_sh[0] != a.groups or svh_sh[1] != a.out_dim) return error.BadTrellisShape;
    const w = try decodeDenseI8For(s, trellis, columns, dec);
    defer _ = mlx.mlx_array_free(w);
    return denseNaxI8FastFusedW(s, x, a, w, svh, out_dt, row_major_out);
}

/// The GEMM of `denseNaxI8FastFused` over weights already decoded by `decodeDenseI8`.
pub fn denseNaxI8FastFusedW(s: mlx.mlx_stream, x: PreparedI8, a: DenseI8Args, w: mlx.mlx_array, svh: mlx.mlx_array, out_dt: mlx.mlx_dtype, row_major_out: bool) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const tile = src_i8.dense_i8_fused_tile;
    if (a.rows <= 0 or a.groups <= 0 or a.in_dim <= 0 or @rem(a.in_dim, 128) != 0 or a.out_dim <= 0 or @rem(a.out_dim, @as(c_int, @intCast(tile.bn()))) != 0) return error.BadTrellisShape;
    const col_tiles = std.math.cast(c_int, @divExact(@as(i64, a.out_dim), tile.bn())) orelse return error.BadTrellisShape;
    const row_blocks = std.math.cast(c_int, @divFloor(@as(i64, a.rows) + tile.bm() - 1, tile.bm())) orelse return error.BadTrellisShape;
    const rows_x = policy.denseI8GridRowsX(a.rows, a.in_dim, a.out_dim);
    const grid_x = std.math.cast(c_int, @as(i64, if (rows_x) row_blocks else col_tiles) * tile.threads()) orelse return error.BadTrellisShape;
    const grid_y = if (rows_x) col_tiles else row_blocks;
    const k = try getDenseI8FastKernel(&dense_i8_fast_fused_kernel, "sushi_trellis_dense_i8_gemm_fused", &.{ "x", "xs", "w", "svh" }, src_i8.GEMM_NAX_I8_FAST_FUSED_SOURCE);
    const key = DenseI8FastFusedKey{
        .in_dim = a.in_dim,
        .out_dim = a.out_dim,
        .rows = a.total_rows,
        .groups = a.groups,
        .inv_sw_h_bits = a.inv_sw_h_bits,
        .out_dt = out_dt,
        .row_major_out = row_major_out,
    };
    const cfg = dense_i8_fast_fused_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_shape = if (row_major_out) [_]c_int{ a.rows, a.groups * a.out_dim } else [_]c_int{ a.total_rows, a.out_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, @intCast(tile.threads()), 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", a.in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", a.out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SW_H", @intCast(a.inv_sw_h_bits)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROW_MAJOR_OUT", @intFromBool(row_major_out)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ROWS_X", @intFromBool(rows_x)));
        dense_i8_fast_fused_cfgs.put(key, c);
        break :blk c;
    };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, a.groups));
    const out = try applyUnary(s, k, &.{ x.q, x.scales, w, svh }, cfg);
    logFunnel(a.dec, funnelReads(a.rate.n), a.rate.n, .nax, .int8);
    gemm_nax_worked = true;
    return out;
}

pub fn innerGemmSortedTableOrderedInto(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
    into: mlx.mlx_array,
) !mlx.mlx_array {
    return innerGemmSortedTableOrderedIntoFor(s, x, trellis, eids, win, aligned, tab, order, into, activeDecode());
}

pub fn innerGemmSortedTableOrderedIntoFor(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
    into: mlx.mlx_array,
    dec: exl3.Decode,
) !mlx.mlx_array {
    return gemmSortedInto(s, x, trellis, eids, win, aligned, tab, order, into, dec);
}

/// A kernel's one output, fresh or written over `into` (the engine's only).
fn applyOut(outputs: *mlx.mlx_vector_array, k: mlx.mlx_fast_metal_kernel, inputs: mlx.mlx_vector_array, cfg: mlx.mlx_fast_metal_kernel_config, s: mlx.mlx_stream, into: ?mlx.mlx_array) c_int {
    if (into) |t| return mlx.kernelApplyInto(outputs, k, inputs, cfg, s, t) orelse 1;
    return mlx.mlx_fast_metal_kernel_apply(outputs, k, inputs, cfg, s);
}

fn gemmSortedInto(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
    into: ?mlx.mlx_array,
    policy_dec: exl3.Decode,
) !mlx.mlx_array {
    const scope = host_side.enter(s);
    defer scope.end();
    const xsh = mlx.getShape(x);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or tsh.len != 4) return error.BadTrellisShape;
    if (win <= 0 or win > GEMM_SIMDMAT_WINDOW_MAX_ROWS) return error.BadTrellisShape;
    const n = xsh[0];
    const in_dim = xsh[1];
    const out_dim = tsh[2] * 16;
    if (n <= 0 or in_dim <= 0 or out_dim <= 0) return error.BadTrellisShape;
    const out_tiles = tsh[2];
    const rate = try packedRate(tsh[3]);
    if (tsh[1] * 16 != in_dim) return error.BadTrellisShape;
    if (tab.nwin <= 0) return error.BadTrellisShape;
    logGemmSelector(win, aligned, tab.nwin, n);
    const dec = policy_dec.effectiveForRate(rate);
    const key = GemmSortedKey{ .in_dim = in_dim, .out_dim = out_dim, .rows = n, .win = win, .n = rate.n };
    if (gemmNaxOn() and win <= GEMM_WINDOW_MAX_ROWS and @rem(out_dim, 128) == 0 and mlx.mlx_array_dtype(x) == .float16) {
        // The fallback below answers a NAX build or dispatch that failed, so the
        // failure's latch is ours to drop: left standing it becomes the next
        // decode tick's `TensorFailure`.
        const had_error = mlx.errorPending();
        if (getGemmNaxKernelFor(dec, order, s)) |nk| {
            const grid_yx = gemmGridYx(in_dim, out_dim, tab.nwin, win) and !nax_reference_override;
            const nax_key = GemmSortedKey{ .in_dim = in_dim, .out_dim = out_dim, .rows = n, .win = if (grid_yx) win + 65536 else win, .n = rate.n };
            const ncfg = try sortedGemmCfg(&gemm_nax_cfgs, nax_key);
            if (grid_yx) {
                const gx = std.math.mul(c_int, 128, tab.nwin) catch return error.BadTrellisShape;
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(ncfg, gx, @divExact(out_dim, 128), 1));
            } else {
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(ncfg, out_dim, tab.nwin, 1));
            }
            const ninputs = [_]mlx.mlx_array{ x, trellis, eids, tab.starts, tab.nlives };
            const ninputs_vec = mlx.mlx_vector_array_new_data(&ninputs, ninputs.len);
            defer _ = mlx.mlx_vector_array_free(ninputs_vec);
            var noutputs = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(noutputs);
            if (applyOut(&noutputs, nk, ninputs_vec, ncfg, s, into) == 0 and mlx.mlx_vector_array_size(noutputs) == 1) {
                var nout = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(nout);
                try mlx.check(mlx.mlx_vector_array_get(&nout, noutputs, 0));
                if (@import("build_options").test_seams) sorted_f16_nax_calls += 1;
                logFunnel(dec, funnelReads(rate.n), rate.n, .nax, mlx.mlx_array_dtype(x));
                gemm_nax_worked = true;
                return nout;
            }
            // An arm that has served, or any launch on the host's own engine: a failure is an error, never a quiet
            // move to another arm with other bytes.
            if (gemm_nax_worked or host_side.of(s) == 1) return error.TrellisGemmLaunchFailed;
            gemmNaxFailedPtr().* = true;
        } else |e| {
            if (host_side.of(s) == 1) return e;
            gemmNaxFailedPtr().* = true;
        }
        mlx.dropLatchedErrorUnless(had_error);
    }
    // x feeds `simdgroup_matrix<half>` as stored, so only f16 activations take the matrix body.
    if ((gemm_simdmat_force orelse true) and @rem(out_dim, 64) == 0 and mlx.mlx_array_dtype(x) == .float16) {
        const smat_win = simdmatWindowRows(n, win);
        const smat_key = GemmSortedKey{ .in_dim = in_dim, .out_dim = out_dim, .rows = n, .win = smat_win, .n = rate.n };
        const cfg = try sortedGemmCfg(&gemm_simdmat_cfgs, smat_key);
        const gx = std.math.mul(c_int, @divExact(out_dim, 64), 128) catch return error.BadTrellisShape;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, tab.nwin, 1));
        const out = try applySortedGemm(s, try getGemmSimdmatKernel(dec, order), cfg, x, trellis, eids, tab, into);
        if (!gemm_simdmat_engaged) {
            gemm_simdmat_engaged = true;
            log.info("[trellis-gemm] simdgroup-matrix body engaged n={d}\n", .{rate.n});
        }
        logFunnel(dec, funnelReads(rate.n), rate.n, .simdmat, mlx.mlx_array_dtype(x));
        return out;
    }
    if (win > GEMM_WINDOW_MAX_ROWS) return error.BadTrellisShape;
    const cfg = try sortedGemmCfg(&gemm_sorted_cfgs, key);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, out_tiles * 128, tab.nwin, 1));
    return applySortedGemm(s, try getGemmSortedKernel(dec, order), cfg, x, trellis, eids, tab, into);
}

fn getPrepareI8Kernel() !mlx.mlx_fast_metal_kernel {
    if (prepare_i8_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "suh", "slots" };
    const output_names = [_][*:0]const u8{ "y", "scales" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_trellis_prepare_h128_i8",
        in_vec,
        out_vec,
        src_i8.PREPARE_I8_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    prepare_i8_kernel = kernel;
    return kernel;
}

fn gridSlotsY(rows: c_int) !c_int {
    if (rows <= 0) return error.BadTrellisShape;
    return std.math.cast(c_int, @divFloor(@as(i64, rows) + 31, 32)) orelse error.BadTrellisShape;
}

pub fn prepareIndexedI8(s: mlx.mlx_stream, x_in: mlx.mlx_array, suh: mlx.mlx_array, slots: mlx.mlx_array) anyerror!PreparedI8 {
    const ssh = mlx.getShape(slots);
    if (ssh.len != 1) return error.BadTrellisShape;
    const topk = ssh[0];
    const xsh = mlx.getShape(x_in);
    const in_dim = xsh[xsh.len - 1];
    if (topk <= 0 or in_dim <= 0 or @rem(in_dim, 128) != 0) return error.BadTrellisShape;
    if (xsh.len > 2 or (xsh.len == 2 and xsh[0] != topk)) return error.BadTrellisShape;
    const grid_y = src_i8.prepareI8GridY(topk);
    var x = x_in;
    var owned = false;
    if (xsh.len == 1) {
        var b = mlx.mlx_array_new();
        const shape = [_]c_int{ topk, in_dim };
        try mlx.check(mlx.mlx_broadcast_to(&b, x_in, &shape, 2, s));
        x = b;
        owned = true;
    }
    defer if (owned) {
        _ = mlx.mlx_array_free(x);
    };
    const blocks = @divExact(in_dim, 128);
    const key = UnaryKey{ .dim = in_dim, .topk = topk };
    const cfg = prepare_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const q_shape = [_]c_int{ topk, in_dim };
        const s_shape = [_]c_int{ topk, blocks };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_shape, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_shape, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, in_dim, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        prepare_i8_cfgs.put(key, c);
        break :blk c;
    };
    const outputs_vec = try applyOuts(s, try getPrepareI8Kernel(), &.{ x, suh, slots }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    var q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q);
    var scales = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scales);
    try mlx.check(mlx.mlx_vector_array_get(&q, outputs_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&scales, outputs_vec, 1));
    return .{ .q = q, .scales = scales };
}

fn getPrepareKernel() !mlx.mlx_fast_metal_kernel {
    if (prepare_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "x", "suh", "slots" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_trellis_prepare_h128",
        in_vec,
        out_vec,
        src_f16.PREPARE_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    prepare_kernel = kernel;
    return kernel;
}

fn getFinishKernel() !mlx.mlx_fast_metal_kernel {
    if (finish_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "inner", "svh", "slots" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_trellis_finish_h128",
        in_vec,
        out_vec,
        src_f16.FINISH_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    finish_kernel = kernel;
    return kernel;
}

pub fn applyUnary(
    s: mlx.mlx_stream,
    kernel: mlx.mlx_fast_metal_kernel,
    inputs: []const mlx.mlx_array,
    cfg: mlx.mlx_fast_metal_kernel_config,
) !mlx.mlx_array {
    const inputs_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}

pub fn prepareIndexed(s: mlx.mlx_stream, x_in: mlx.mlx_array, suh: mlx.mlx_array, slots: mlx.mlx_array) anyerror!mlx.mlx_array {
    const ssh = mlx.getShape(slots);
    if (ssh.len != 1) return error.BadTrellisShape;
    const topk = ssh[0];
    const xsh = mlx.getShape(x_in);
    const in_dim = xsh[xsh.len - 1];
    // The kernel reads `topk` rows of x, so a rank-2 x must already carry them.
    if (xsh.len > 2 or (xsh.len == 2 and xsh[0] != topk)) return error.BadTrellisShape;
    var x = x_in;
    var owned = false;
    if (xsh.len == 1) {
        var b = mlx.mlx_array_new();
        const shape = [_]c_int{ topk, in_dim };
        try mlx.check(mlx.mlx_broadcast_to(&b, x_in, &shape, 2, s));
        x = b;
        owned = true;
    }
    defer if (owned) {
        _ = mlx.mlx_array_free(x);
    };
    const blocks = @divExact(in_dim, 128);
    const key = UnaryKey{ .dim = in_dim, .topk = topk };
    const cfg = prepare_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_shape = [_]c_int{ topk, in_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 128 * blocks, @divFloor(topk + 31, 32), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        prepare_cfgs.put(key, c);
        break :blk c;
    };
    return applyUnary(s, try getPrepareKernel(), &.{ x, suh, slots }, cfg);
}

pub fn finishIndexed(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array) !mlx.mlx_array {
    return finishIndexedAs(s, inner, svh, slots, .float16);
}

/// `finishIndexed` storing `out_dt` (f16, bf16 or f32), rounded once from the f32 result.
pub fn finishIndexedAs(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, out_dt: mlx.mlx_dtype) anyerror!mlx.mlx_array {
    const sh = mlx.getShape(inner);
    const ssh = mlx.getShape(slots);
    if (sh.len != 2 or ssh.len != 1 or ssh[0] != sh[0]) return error.BadTrellisShape;
    const topk = sh[0];
    const out_dim = sh[1];
    const blocks = @divExact(out_dim, 128);
    const key = FinishKey{ .dim = out_dim, .topk = topk, .out_dt = out_dt };
    const cfg = finish_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_shape = [_]c_int{ topk, out_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "OutT", out_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 128 * blocks, @divFloor(topk + 31, 32), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        finish_cfgs.put(key, c);
        break :blk c;
    };
    return applyUnary(s, try getFinishKernel(), &.{ inner, svh, slots }, cfg);
}

var indexed_coop_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

fn getIndexedCoopKernel(dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
    const ins = [_][*:0]const u8{ "x", "trellis", "slots" };
    const outs = [_][*:0]const u8{"y"};
    return kernel_src.codebookKernel(&indexed_coop_kernel, dec, "sushi_trellis_k4_mul1_gemv_indexed", &ins, &outs, src_fused.INDEXED_COOP_SOURCE);
}

var indexed_pair_coop_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var indexed_pair_coop_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};

var indexed_pair_coop_engaged: bool = false;

pub fn indexedPairCoopF16(s: mlx.mlx_stream, xg: mlx.mlx_array, xu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array) !?[2]mlx.mlx_array {
    return indexedPairCoopF16For(s, xg, xu, tg, tu, slots, activeDecode());
}

pub fn indexedPairCoopF16For(s: mlx.mlx_stream, xg: mlx.mlx_array, xu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, policy_dec: exl3.Decode) !?[2]mlx.mlx_array {
    const xs = mlx.getShape(xg);
    const ts = mlx.getShape(tg);
    const ss = mlx.getShape(slots);
    if (!mlx.streamIsGpu(s) or xs.len != 2 or ts.len != 4 or ss.len != 1 or
        !std.mem.eql(c_int, xs, mlx.getShape(xu)) or !std.mem.eql(c_int, ts, mlx.getShape(tu)) or
        xs[0] <= 0 or xs[1] <= 0 or ts[0] <= 0 or ts[1] <= 0 or ts[2] <= 0 or
        ts[1] > std.math.maxInt(c_int) / 16 or ts[2] > std.math.maxInt(c_int) / 128 or
        xs[0] != ss[0] or ts[1] * 16 != xs[1] or
        mlx.mlx_array_dtype(xg) != .float16 or mlx.mlx_array_dtype(xu) != .float16 or
        mlx.mlx_array_dtype(tg) != .uint16 or mlx.mlx_array_dtype(tu) != .uint16 or
        (mlx.mlx_array_dtype(slots) != .uint32 and mlx.mlx_array_dtype(slots) != .int32)) return null;
    const rate = try packedRate(ts[3]);
    const output = ts[2] * 16;
    const key = IndexedKey{ .in_dim = xs[1], .out_dim = output, .topk = ss[0], .n = rate.n };
    const cfg = indexed_pair_coop_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const shape = [_]c_int{ ss[0], output };
        for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &shape, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, ts[2] * 128, ss[0], 2));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", xs[1]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", output));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        indexed_pair_coop_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try kernel_src.codebookKernel(&indexed_pair_coop_kernel, policy_dec.effectiveForRate(rate), "sushi_trellis_indexed_pair_coop", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, src_fused.INDEXED_PAIR_COOP_SOURCE);
    const outputs = try applyOuts(s, kernel, &.{ xg, xu, tg, tu, slots }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(outputs);
    var result = [2]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (result) |value| {
        _ = mlx.mlx_array_free(value);
    };
    for (&result, 0..) |*value, i| try mlx.check(mlx.mlx_vector_array_get(value, outputs, i));
    if (!indexed_pair_coop_engaged) {
        indexed_pair_coop_engaged = true;
        if (!@import("build_options").test_seams) log.info("[trellis-decode] paired cooperative gate/up engaged inner=f16 k_splits=1\n", .{});
    }
    return result;
}

pub fn indexedGemvCoopF16(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, slots: mlx.mlx_array) !mlx.mlx_array {
    return indexedGemvCoopF16For(s, x, trellis, slots, activeDecode());
}

pub fn indexedGemvCoopF16For(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, slots: mlx.mlx_array, policy_dec: exl3.Decode) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const tsh = mlx.getShape(trellis);
    const ssh = mlx.getShape(slots);
    if ((xsh.len != 1 and xsh.len != 2) or tsh.len != 4 or ssh.len != 1) return error.BadTrellisShape;
    const in_dim = xsh[xsh.len - 1];
    const out_dim = tsh[2] * 16;
    const out_tiles = tsh[2];
    const topk = ssh[0];
    const rate = try packedRate(tsh[3]);
    if (tsh[1] * 16 != in_dim) return error.BadTrellisShape;
    const key = IndexedKey{ .in_dim = in_dim, .out_dim = out_dim, .topk = topk, .n = rate.n };
    const cfg = indexed_coop_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_shape = [_]c_int{ topk, out_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, out_tiles * 128, topk, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        indexed_coop_cfgs.put(key, c);
        break :blk c;
    };
    const inputs_arr = [_]mlx.mlx_array{ x, trellis, slots };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getIndexedCoopKernel(policy_dec.effectiveForRate(rate));
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}

pub fn downGemvFusedMid(
    s: mlx.mlx_stream,
    ig: mlx.mlx_array,
    iu: mlx.mlx_array,
    trellis: mlx.mlx_array,
    svhg: mlx.mlx_array,
    svhu: mlx.mlx_array,
    suhd: mlx.mlx_array,
    slots: mlx.mlx_array,
    in_dim: c_int,
    out_dim: c_int,
    nslots: c_int,
) !mlx.mlx_array {
    return downGemvFusedMidFor(s, ig, iu, trellis, svhg, svhu, suhd, slots, in_dim, out_dim, nslots, activeDecode());
}

pub fn downGemvFusedMidFor(
    s: mlx.mlx_stream,
    ig: mlx.mlx_array,
    iu: mlx.mlx_array,
    trellis: mlx.mlx_array,
    svhg: mlx.mlx_array,
    svhu: mlx.mlx_array,
    suhd: mlx.mlx_array,
    slots: mlx.mlx_array,
    in_dim: c_int,
    out_dim: c_int,
    nslots: c_int,
    policy_dec: exl3.Decode,
) !mlx.mlx_array {
    const tsh = mlx.getShape(trellis);
    const rate = try packedRate(tsh[tsh.len - 1]);
    const out_tiles = @divExact(out_dim, 16);
    const nsplit: c_int = @intCast(pairSplitCountFor(out_dim));
    const layout = gemvLayout(out_tiles);
    const key = DownFusedKey{ .in_dim = in_dim, .out_dim = out_dim, .nslots = nslots, .nsplit = nsplit, .n = rate.n, .layout = layout };
    const cfg = down_fused_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, out_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(out_tiles, layout.tiles) * 128, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        try addGemvLayout(c, layout);
        down_fused_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots" };
    const outs = [_][*:0]const u8{"y"};
    const dec = policy_dec.effectiveForRate(rate);
    const kernel = try kernel_src.codebookKernel(&down_fused_kernel, dec, "sushi_trellis_k4_down_fused", &ins, &outs, src_fused.DOWN_FUSED_SOURCE);
    const ov = try applyOuts(s, kernel, &.{ ig, iu, trellis, svhg, svhu, suhd, slots }, cfg, 1);
    logFunnel(dec, layout.funnel, rate.n, .fused_mid_down, mlx.mlx_array_dtype(ig));
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}

pub fn projectIndexed(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, suh: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array) !mlx.mlx_array {
    const prepared = try prepareIndexed(s, x, suh, slots);
    defer _ = mlx.mlx_array_free(prepared);
    const inner = try indexedGemvCoopF16(s, prepared, trellis, slots);
    defer _ = mlx.mlx_array_free(inner);
    return finishIndexed(s, inner, svh, slots);
}

pub const FunnelArm = enum { pair, fused_mid_down, prepared_down, nax, simdmat };

/// Test-only counts of successful sorted NAX launches by precision.
pub var sorted_f16_nax_calls: u64 = 0;
pub var sorted_i8_nax_calls: u64 = 0;
pub var pack_i8_into_windows: u64 = 0;

pub var funnel_engaged: [5]bool = @splat(false);

fn logFunnel(dec: exl3.Decode, on: bool, n: u32, arm: FunnelArm, dtype: mlx.mlx_dtype) void {
    if (!on or funnel_engaged[@backingInt(arm)]) return;
    funnel_engaged[@backingInt(arm)] = true;
    log.info("[trellis] n{d} funnel engaged arm={s} codebook={s} dtype={s} window={s}\n", .{ n, @tagName(arm), @tagName(dec.codebook), @tagName(dtype), dec.window.text() });
}

var pair_gemv_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var pair_gemv_grouped_kernel: GroupedSlots = @splat(kernel_src.no_kernels);

var resident_mid_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mid_kernel: ?mlx.mlx_fast_metal_kernel = null;

var resident_mid_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mid_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;

var reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;

var reduce_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var reduce_shared_redo_kernel: ?mlx.mlx_fast_metal_kernel = null;

var reduce_shared_expand_kernel: ?mlx.mlx_fast_metal_kernel = null;
var reduce_shared_expand_fp32_kernel: ?mlx.mlx_fast_metal_kernel = null;

var reduce_shared_lead_kernel: ?mlx.mlx_fast_metal_kernel = null;

var reduce_gated_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;

var down_fused_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

pub fn getNamedKernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8, header: [:0]const u8) anyerror!mlx.mlx_fast_metal_kernel {
    if (slot.*) |k| return k;
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header.ptr, true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    slot.* = kernel;
    return kernel;
}

pub fn applyOuts(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, n_out: usize) anyerror!mlx.mlx_vector_array {
    return applyOutsAs(s, kernel, inputs, cfg, n_out, null);
}

/// `applyOuts` with output 0 written over `into` on the engine stream (`mlx.kernelApplyInto`).
pub fn applyOutsInto(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, n_out: usize, into: mlx.mlx_array) !mlx.mlx_vector_array {
    return applyOutsAs(s, kernel, inputs, cfg, n_out, into);
}

fn applyOutsAs(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, n_out: usize, into: ?mlx.mlx_array) !mlx.mlx_vector_array {
    const scope = host_side.enter(s);
    defer scope.end();
    fused_dispatches += 1;
    const inputs_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(outputs_vec);
    const host_on = applyUbenchOn();
    const io = std.Io.Threaded.global_single_threaded.io();
    var sw = if (host_on) io_util.Stopwatch.init(io) else undefined;
    if (into) |dst| {
        try mlx.check(mlx.kernelApplyInto(&outputs_vec, kernel, inputs_vec, cfg, s, dst) orelse {
            mlx.engine.setRefusal("expert_trellis_kernels.applyOutsAs: an `into` destination the fused kernel refused");
            return error.TensorUnsupported;
        });
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfg, s));
    }
    if (host_on) {
        apply_host_ns += sw.read();
        apply_host_n += 1;
    }
    if (mlx.mlx_vector_array_size(outputs_vec) != n_out) return error.MetalKernelBadOutputCount;
    return outputs_vec;
}

/// `group_ask` > 0 asks for the expert-grouped kernel; only the lane funnel has one.
fn pairGemvConfig(in_dim: c_int, out_dim: c_int, nslots: c_int, topk: c_int, rate: exl3.Rate, layout: GemvLayout, group: c_int) !mlx.mlx_fast_metal_kernel_config {
    const out_tiles = @divExact(out_dim, 16);
    const nsplit: c_int = @intCast(pairSplitCountFor(in_dim));
    const key = PairGemvKey{ .in_dim = in_dim, .out_dim = out_dim, .nslots = nslots, .nsplit = nsplit, .topk = topk, .n = rate.n, .layout = layout, .group = group };
    if (pair_gemv_cfgs.get(key)) |c| return c;
    const c = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
    const sh = [_]c_int{ nslots * nsplit, out_dim };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(out_tiles, layout.tiles) * 128, nslots, nsplit));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
    try addGemvLayout(c, layout);
    try addGroup(c, group, nslots);
    pair_gemv_cfgs.put(key, c);
    return c;
}

pub fn pairGemv(s: mlx.mlx_stream, x: mlx.mlx_array, suhg: mlx.mlx_array, suhu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, out_dim: c_int, nslots: c_int, topk: c_int, group_ask: c_int) !struct { mlx.mlx_array, mlx.mlx_array } {
    return pairGemvFor(s, x, suhg, suhu, tg, tu, slots, in_dim, out_dim, nslots, topk, group_ask, activeDecode());
}

pub fn pairGemvFor(s: mlx.mlx_stream, x: mlx.mlx_array, suhg: mlx.mlx_array, suhu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, out_dim: c_int, nslots: c_int, topk: c_int, group_ask: c_int, policy_dec: exl3.Decode) !struct { mlx.mlx_array, mlx.mlx_array } {
    const tsh = mlx.getShape(tg);
    const ush = mlx.getShape(tu);
    const rate = try packedRate(tsh[tsh.len - 1]);
    if (ush[ush.len - 1] != tsh[tsh.len - 1]) return error.BadTrellisShape;
    const funnel = gemvLayout(@divExact(out_dim, 16));
    const group: c_int = if (funnel.funnel) group_ask else 0;
    const layout = groupedLayout(funnel, group);
    const cfg = try pairGemvConfig(in_dim, out_dim, nslots, topk, rate, layout, group);
    const ins = [_][*:0]const u8{ "x", "suhg", "suhu", "tg", "tu", "slots" };
    const outs = [_][*:0]const u8{ "yg", "yu" };
    const dec = policy_dec.effectiveForRate(rate);
    const kernel = if (group > 0)
        try groupedKernel(&pair_gemv_grouped_kernel, null, dec, "sushi_trellis_pair_gemv_grouped", &ins, &outs, src_fused.pairGroupedSourceAlloc, null, group)
    else
        try kernel_src.codebookKernel(&pair_gemv_kernel, dec, "sushi_trellis_pair_gemv", &ins, &outs, src_fused.PAIR_GEMV_SOURCE);
    logGroupedEngaged(group);
    const ov = try applyOuts(s, kernel, &.{ x, suhg, suhu, tg, tu, slots }, cfg, 2);
    logFunnel(dec, layout.funnel, rate.n, .pair, mlx.mlx_array_dtype(x));
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&b, ov, 1));
    return .{ a, b };
}

pub const POST_SILU_CLAMP_BIAS: c_int = src_f16.POST_SILU_CLAMP_BIAS;
pub const encodeClampLimit = src_f16.encodeClampLimit;

pub fn midSwigluPrep(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int) !mlx.mlx_array {
    return midSwigluPrepWithLimit(s, ig, iu, svhg, svhu, suhd, slots, dim, nslots, 0);
}

pub fn midSwigluPrepWithLimit(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, limit: c_int) !mlx.mlx_array {
    return midWithScaleView(s, ig, iu, svhg, svhu, suhd, slots, dim, nslots, limit, 0, 0);
}

pub fn midWithScaleView(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, limit: c_int, stride: c_int, lo: c_int) !mlx.mlx_array {
    const encoded = encodeClampLimit(limit);
    const key = MidKey{ .dim = dim, .nslots = nslots, .limit = encoded, .stride = stride, .lo = lo };
    const cfg = mid_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        const blocks = @divExact(dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 128 * blocks, @divTrunc(nslots + 31, 32), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        if (stride != 0) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", stride));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", lo));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "CLAMP_LIMIT", encoded));
        mid_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "ig", "iu", "svhg", "svhu", "suhd", "slots" };
    const outs = [_][*:0]const u8{"yd"};
    const kernel = if (stride != 0) try getNamedKernel(&resident_mid_kernel, "sushi_trellis_mid_swiglu_resident", &ins, &outs, src_f16.residentMid(src_f16.MID_MULTI_SOURCE), "") else try getNamedKernel(&mid_kernel, "sushi_trellis_mid_swiglu", &ins, &outs, src_f16.MID_MULTI_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ ig, iu, svhg, svhu, suhd, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}

pub fn midWithScaleViewI8(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, limit: c_int, stride: c_int, lo: c_int) !PreparedI8 {
    if (dim <= 0 or @rem(dim, 128) != 0) return error.BadTrellisShape;
    const grid_y = try gridSlotsY(nslots);
    const encoded = encodeClampLimit(limit);
    const key = MidKey{ .dim = dim, .nslots = nslots, .limit = encoded, .stride = stride, .lo = lo };
    const cfg = mid_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const q_sh = [_]c_int{ nslots, dim };
        const s_sh = [_]c_int{ nslots, @divExact(dim, 128) };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, dim, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        if (stride != 0) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_STRIDE", stride));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "OT_LO", lo));
        }
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "CLAMP_LIMIT", encoded));
        mid_i8_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "ig", "iu", "svhg", "svhu", "suhd", "slots" };
    const outs = [_][*:0]const u8{ "yd", "yd_s" };
    const kernel = if (stride != 0) try getNamedKernel(&resident_mid_i8_kernel, "sushi_trellis_mid_swiglu_i8_resident", &ins, &outs, src_f16.residentMid(src_i8.MID_MULTI_I8_SOURCE), "") else try getNamedKernel(&mid_i8_kernel, "sushi_trellis_mid_swiglu_i8", &ins, &outs, src_i8.MID_MULTI_I8_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ ig, iu, svhg, svhu, suhd, slots }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    var q = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(q);
    var scales = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(scales);
    try mlx.check(mlx.mlx_vector_array_get(&q, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&scales, ov, 1));
    return .{ .q = q, .scales = scales };
}

/// One simdgroup per (row, k) slot, so the threadgroup cannot hold more slots
/// than Metal allows threads.
pub const REDUCE_MAX_TOPK: c_int = policy.REDUCE_MAX_TOPK;

pub fn downFinishReduce(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype) !mlx.mlx_array {
    return downFinishReduceWithShared(s, inner, svh, slots, scores, out_dim, rows, topk, out_dtype, null, null, false);
}

pub fn downFinishReduceWithShared(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array, shared_leads: bool) anyerror!mlx.mlx_array {
    if (topk < 1 or topk > REDUCE_MAX_TOPK) return error.TrellisTopkUnsupported;
    const key = DecodeReduceKey{ .out_dim = out_dim, .rows = rows, .topk = topk, .dtype = out_dtype };
    const cfg = reduce_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = if (rows == 1) [_]c_int{out_dim} ++ [_]c_int{0} else [_]c_int{ rows, out_dim };
        const ndim: usize = if (rows == 1) 1 else 2;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, ndim, out_dtype));
        const blocks = @divExact(out_dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * topk * blocks, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * topk, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        reduce_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "inner", "svh", "slots", "sc" };
    const outs = [_][*:0]const u8{"y"};
    const ov = if (shared) |value| blk: {
        if (gate) |logit| {
            const gated_ins = ins ++ [_][*:0]const u8{ "shared", "gate" };
            const kernel = try getNamedKernel(&reduce_gated_shared_kernel, "sushi_trellis_down_reduce_gated_shared", &gated_ins, &outs, src_f16.REDUCE_GATED_SHARED_SOURCE, "");
            break :blk try applyOuts(s, kernel, &.{ inner, svh, slots, scores, value, logit }, cfg, 1);
        }
        if (shared_leads) {
            // MLX encodes inputs in order: a serial decode layer then runs its shared chain before the routed one.
            const lead_ins = [_][*:0]const u8{"shared"} ++ ins;
            const kernel = try getNamedKernel(&reduce_shared_lead_kernel, "sushi_trellis_down_reduce_shared_lead", &lead_ins, &outs, src_f16.REDUCE_SHARED_SOURCE, "");
            break :blk try applyOuts(s, kernel, &.{ value, inner, svh, slots, scores }, cfg, 1);
        }
        const shared_ins = ins ++ [_][*:0]const u8{"shared"};
        const kernel = try getNamedKernel(&reduce_shared_kernel, "sushi_trellis_down_reduce_shared", &shared_ins, &outs, src_f16.REDUCE_SHARED_SOURCE, "");
        break :blk try applyOuts(s, kernel, &.{ inner, svh, slots, scores, value }, cfg, 1);
    } else blk: {
        const kernel = try getNamedKernel(&reduce_kernel, "sushi_trellis_down_reduce", &ins, &outs, src_f16.REDUCE_SOURCE, "");
        break :blk try applyOuts(s, kernel, &.{ inner, svh, slots, scores }, cfg, 1);
    };
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}

pub fn downFinishReduceShared(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype, shared: mlx.mlx_array) !mlx.mlx_array {
    return downFinishReduceWithShared(s, inner, svh, slots, scores, out_dim, rows, topk, out_dtype, shared, null, false);
}

pub fn downFinishReduceSharedRedo(s: mlx.mlx_stream, inner: mlx.mlx_array, part: mlx.mlx_array, redo: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype, shared: mlx.mlx_array) !mlx.mlx_array {
    if (topk < 1 or topk > REDUCE_MAX_TOPK) return error.TrellisTopkUnsupported;
    const key = DecodeReduceKey{ .out_dim = out_dim, .rows = rows, .topk = topk, .dtype = out_dtype };
    const cfg = reduce_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = if (rows == 1) [_]c_int{out_dim} ++ [_]c_int{0} else [_]c_int{ rows, out_dim };
        const ndim: usize = if (rows == 1) 1 else 2;
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, ndim, out_dtype));
        const blocks = @divExact(out_dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * topk * blocks, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * topk, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        reduce_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "inner", "part", "redo", "svh", "slots", "sc", "shared" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try getNamedKernel(&reduce_shared_redo_kernel, "sushi_trellis_down_reduce_shared_redo", &ins, &outs, src_f16.REDUCE_SHARED_REDO_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ inner, part, redo, svh, slots, scores, shared }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}

/// `downFinishReduceShared` fused with 4-copy hyper-connection stream expand (`[rows, 4 * out_dim]`, dtype `dtype(x1)`).
pub fn downFinishReduceSharedExpand(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype, shared: mlx.mlx_array, x1: mlx.mlx_array, post: mlx.mlx_array, comb: mlx.mlx_array) !mlx.mlx_array {
    return downFinishReduceSharedExpandWith(s, inner, svh, slots, scores, out_dim, rows, topk, out_dtype, shared, x1, post, comb, false);
}

pub fn downFinishReduceSharedExpandWith(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype, shared: mlx.mlx_array, x1: mlx.mlx_array, post: mlx.mlx_array, comb: mlx.mlx_array, fp32: bool) !mlx.mlx_array {
    if (topk < 1 or topk > REDUCE_MAX_TOPK) return error.TrellisTopkUnsupported;
    const xdt = mlx.mlx_array_dtype(x1);
    const key = DecodeReduceExpandKey{ .out_dim = out_dim, .rows = rows, .topk = topk, .dtype = out_dtype, .expand_dt = xdt };
    const cfg = reduce_shared_expand_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ rows, 4 * out_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, xdt));
        const blocks = @divExact(out_dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * topk * blocks, rows, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32 * topk, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", out_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "XT", xdt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        reduce_shared_expand_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "inner", "svh", "slots", "sc", "shared", "x1", "post", "comb" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = if (fp32)
        try getNamedKernel(&reduce_shared_expand_fp32_kernel, "sushi_trellis_down_reduce_shared_expand_fp32", &ins, &outs, src_f16.REDUCE_SHARED_EXPAND_FP32_SOURCE, "")
    else
        try getNamedKernel(&reduce_shared_expand_kernel, "sushi_trellis_down_reduce_shared_expand", &ins, &outs, src_f16.REDUCE_SHARED_EXPAND_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ inner, svh, slots, scores, shared, x1, post, comb }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}

/// `down` is the shared expert's projection and `gate` its logit [1], both bf16; the reduce adds sigmoid(gate) * down.
pub fn downFinishReduceGatedShared(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, down: mlx.mlx_array, gate: mlx.mlx_array) !mlx.mlx_array {
    return downFinishReduceWithShared(s, inner, svh, slots, scores, out_dim, rows, topk, .bfloat16, down, gate, false);
}

pub fn pairPrepareFromTokens(s: mlx.mlx_stream, x: mlx.mlx_array, suhg: mlx.mlx_array, suhu: mlx.mlx_array, slots: mlx.mlx_array, order: ?mlx.mlx_array, in_dim: c_int, nslots: c_int, topk: c_int) !struct { mlx.mlx_array, mlx.mlx_array } {
    const key = PairPrepKey{ .in_dim = in_dim, .nslots = nslots, .topk = topk };
    const cfg = token_pair_prep_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, in_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        const blocks = @divExact(in_dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 128 * blocks, @divTrunc(nslots + 31, 32), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        token_pair_prep_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "x", "suhg", "suhu", "slots", "order" };
    const outs = [_][*:0]const u8{ "yg", "yu" };
    const kernel = if (order != null)
        try getNamedKernel(&token_pair_prepare_kernel, "sushi_trellis_token_pair_prepare", &ins, &outs, src_f16.TOKEN_PAIR_PREPARE_MULTI_SOURCE, "")
    else
        try getNamedKernel(&token_pair_unsorted_kernel, "sushi_trellis_token_pair_unsorted", ins[0..4], &outs, src_f16.metalReplaceFound(src_f16.TOKEN_PAIR_PREPARE_MULTI_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"), "");
    const ov = if (order) |sorted|
        try applyOuts(s, kernel, &.{ x, suhg, suhu, slots, sorted }, cfg, 2)
    else
        try applyOuts(s, kernel, &.{ x, suhg, suhu, slots }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&b, ov, 1));
    return .{ a, b };
}

pub const PairPreparedI8 = struct {
    gate: PreparedI8,
    up: PreparedI8,
};

pub fn pairPrepareFromTokensI8(s: mlx.mlx_stream, x: mlx.mlx_array, suhg: mlx.mlx_array, suhu: mlx.mlx_array, slots: mlx.mlx_array, order: ?mlx.mlx_array, in_dim: c_int, nslots: c_int, topk: c_int) !PairPreparedI8 {
    if (in_dim <= 0 or @rem(in_dim, 128) != 0 or topk <= 0) return error.BadTrellisShape;
    const grid_y = try gridSlotsY(nslots);
    const key = PairPrepKey{ .in_dim = in_dim, .nslots = nslots, .topk = topk };
    const cfg = token_pair_prep_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const q_sh = [_]c_int{ nslots, in_dim };
        const s_sh = [_]c_int{ nslots, @divExact(in_dim, 128) };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, in_dim, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        token_pair_prep_i8_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "x", "suhg", "suhu", "slots", "order" };
    const outs = [_][*:0]const u8{ "yg", "yg_s", "yu", "yu_s" };
    const kernel = if (order != null)
        try getNamedKernel(&token_pair_prepare_i8_kernel, "sushi_trellis_token_pair_prepare_i8", &ins, &outs, src_i8.TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE, "")
    else
        try getNamedKernel(&token_pair_unsorted_i8_kernel, "sushi_trellis_token_pair_unsorted_i8", ins[0..4], &outs, src_f16.metalReplaceFound(src_i8.TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"), "");
    const ov = if (order) |sorted|
        try applyOuts(s, kernel, &.{ x, suhg, suhu, slots, sorted }, cfg, 4)
    else
        try applyOuts(s, kernel, &.{ x, suhg, suhu, slots }, cfg, 4);
    defer _ = mlx.mlx_vector_array_free(ov);
    var gq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gq);
    var gs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(gs);
    var uq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(uq);
    var us = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(us);
    try mlx.check(mlx.mlx_vector_array_get(&gq, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&gs, ov, 1));
    try mlx.check(mlx.mlx_vector_array_get(&uq, ov, 2));
    try mlx.check(mlx.mlx_vector_array_get(&us, ov, 3));
    return .{ .gate = .{ .q = gq, .scales = gs }, .up = .{ .q = uq, .scales = us } };
}

pub fn scatterSorted(s: mlx.mlx_stream, x: mlx.mlx_array, order: mlx.mlx_array, dim: c_int, nslots: c_int) !mlx.mlx_array {
    const key = ScatterKey{ .dim = dim, .nslots = nslots };
    const cfg = token_scatter_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, dim, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "DIM", dim));
        token_scatter_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "x", "order" };
    const outs = [_][*:0]const u8{"y"};
    const kernel = try getNamedKernel(&token_scatter_kernel, "sushi_trellis_token_scatter", &ins, &outs, src_f16.TOKEN_SCATTER_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ x, order }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}

pub fn moeSwigluFused(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    return moeSwigluFusedWithShared(s, x, gate_t, gate_suh, gate_svh, up_t, up_suh, up_svh, down_t, down_suh, down_svh, slots, scores, out_dtype, null, null);
}

pub fn decodeGroupFor(prepared: bool, hidden: c_int, inter: c_int, rows: c_int, nslots: c_int) c_int {
    return policy.uniformDecodeGroup(.{ .hidden = hidden, .inter = inter }, rows, nslots, prepared, uniformOverrides());
}

var routed_nax_off_env: ?bool = null;
/// Test seam overriding `SUSHI_TRELLIS_ROUTED_NAX_OFF` (legacy `SUSHI_EXL3_ROUTED_NAX_OFF`) without mutating process env.
var routed_nax_off_override_local: ?bool = null;
pub inline fn routedNaxOffOverridePtr() *?bool {
    return if (comptime build_options.test_seams) &types.testFlags().routed_nax_off_override else &routed_nax_off_override_local;
}

/// Pure parser for `SUSHI_TRELLIS_ROUTED_NAX_OFF` values.
pub fn routedNaxOffFor(raw: ?[*:0]const u8) bool {
    return diagEnvValueOn(raw);
}

/// Opt out of sorted NAX for wide verify without changing ordinary prefill.
pub fn routedNaxOff() bool {
    if (routedNaxOffOverridePtr().*) |off| return off;
    if (routed_nax_off_env) |off| return off;
    const off = routedNaxOffFor(policy.trellisEnv("ROUTED_NAX_OFF"));
    routed_nax_off_env = off;
    return off;
}

pub fn uniformVerifyNax(gate: mlx.mlx_array, rows: c_int, topk: c_int) bool {
    const ov = uniformOverrides();
    if (ov.prepared_mid != null or ov.grouped_off or ov.pair_selfprep or !gemmWindowAligned()) return false;
    const sh = mlx.getShape(gate);
    if (sh.len != 4 or rows <= 0 or topk < 1 or topk > REDUCE_MAX_TOPK) return false;
    const nslots = std.math.mul(c_int, rows, topk) catch return false;
    return policy.routedNaxPrefillOn(.none, .{
        .hidden = sh[1] * 16,
        .inter = sh[2] * 16,
        .experts = sh[0],
        .topk = topk,
    }, rows, nslots, device.current(), ov);
}

fn uniformOverrides() policy.Overrides {
    return .{
        .group = group_force,
        .prepared_mid = prepared_mid_force,
        .funnel_off = funnel_off_for_test,
        .grouped_off = grouped_off_for_test,
        .pair_selfprep = pair_selfprep_for_test,
        .gemm_nax_failed = gemmNaxFailedPtr().*,
        .pair_splits = pair_splits_force,
        .one_row_coop_off = one_row_coop_off,
    };
}

pub fn moeSwigluFusedWithShared(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
    shared: ?mlx.mlx_array,
    shared_gate: ?mlx.mlx_array,
) !mlx.mlx_array {
    return moeSwigluFusedWithSharedFor(s, x, gate_t, gate_suh, gate_svh, up_t, up_suh, up_svh, down_t, down_suh, down_svh, slots, scores, out_dtype, shared, shared_gate, activeDecode());
}

pub fn moeSwigluFusedWithSharedFor(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    out_dtype: mlx.mlx_dtype,
    shared: ?mlx.mlx_array,
    shared_gate: ?mlx.mlx_array,
    dec: exl3.Decode,
) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const ssh = mlx.getShape(slots);
    const tsh = mlx.getShape(gate_t);
    const nslots = ssh[0];
    const hidden: c_int = if (xsh.len == 1) xsh[0] else xsh[xsh.len - 1];
    const rows: c_int = if (xsh.len == 1) 1 else xsh[0];
    const topk = @divExact(nslots, rows);
    const inter = tsh[2] * 16;
    const geo: policy.Geometry = .{ .hidden = hidden, .inter = inter, .experts = tsh[0], .topk = topk };
    const ov = uniformOverrides();
    const out_bf16 = out_dtype == .bfloat16;
    const x_bf16 = policy.uniformPreparedMid(geo, rows, out_bf16, ov) and mlx.mlx_array_dtype(x) == .bfloat16;
    const up = policy.uniformDecodePolicy(geo, rows, nslots, x_bf16, out_bf16, ov);
    const prepared = up.prepared_mid;
    const group = up.group_ask;
    // A one-row pair keeps preparing its own K span: the extra prepare dispatch costs it more than it saves.
    const inners = if (up.pair_prepared) blk: {
        const prep = try pairPrepare(s, x, gate_suh, up_suh, slots, hidden, nslots, topk);
        defer _ = mlx.mlx_array_free(prep);
        break :blk try pairGemvPreparedFor(s, prep, gate_t, up_t, slots, hidden, inter, nslots, topk, group, dec);
    } else try pairGemvFor(s, x, gate_suh, up_suh, gate_t, up_t, slots, hidden, inter, nslots, topk, group, dec);
    defer _ = mlx.mlx_array_free(inners[0]);
    defer _ = mlx.mlx_array_free(inners[1]);
    try stageEval(inners[0], "pair_gemv");
    if (stageProfileOn()) try mlx.check(mlx.mlx_array_eval(inners[1]));
    const maxabs = swigluMaxabsOn() and swiglu_maxabs_dumped < 96;
    if (maxabs) {
        try dumpAbsMax(s, inners[0], "ig");
        try dumpAbsMax(s, inners[1], "iu");
    }
    const down_inner = if (prepared) blk: {
        const y = try downGemvPreparedMid(s, inners[0], inners[1], down_t, gate_svh, up_svh, down_suh, slots, inter, hidden, nslots, group, dec);
        if (!prepared_mid_engaged) {
            prepared_mid_engaged = true;
            log.info("[trellis-decode] prepared mid engaged dtype=bfloat16 middle=f16 after down-input Hadamard\n", .{});
        }
        break :blk y;
    } else try downGemvFusedMidFor(s, inners[0], inners[1], down_t, gate_svh, up_svh, down_suh, slots, inter, hidden, nslots, dec);
    defer _ = mlx.mlx_array_free(down_inner);
    try stageEval(down_inner, "down_gemv");
    // The SwiGLU product and the down inner plane are the f16 stores that can
    // saturate: a non-finite here is the mid overflow, not a decode fault.
    if (maxabs) {
        try dumpAbsMax(s, down_inner, "down_inner");
        swiglu_maxabs_dumped += 1;
    }
    const out = try downFinishReduceWithShared(s, down_inner, down_svh, slots, scores, hidden, rows, topk, out_dtype, shared, shared_gate, false);
    errdefer _ = mlx.mlx_array_free(out);
    try stageEval(out, "reduce");
    if (applyUbenchOn()) {
        apply_host_layers += 1;
        if (apply_host_layers == 48) {
            if (apply_host_dumps < 8) {
                const ms = @as(f64, @floatFromInt(apply_host_ns)) / 1e6;
                const n: f64 = @floatFromInt(@max(apply_host_n, 1));
                log.info("[trellis-apply] host {d:.3} ms n={d} us/apply={d:.1}\n", .{
                    ms,
                    apply_host_n,
                    (ms * 1e3) / n,
                });
                apply_host_dumps += 1;
            }
            apply_host_ns = 0;
            apply_host_n = 0;
            apply_host_layers = 0;
            if (apply_host_dumps >= 8) apply_ubench_env = false;
        }
    }
    return out;
}

pub fn moeSwigluIndexed(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
) !mlx.mlx_array {
    const g = try projectIndexed(s, x, gate_t, gate_suh, gate_svh, slots);
    defer _ = mlx.mlx_array_free(g);
    const u = try projectIndexed(s, x, up_t, up_suh, up_svh, slots);
    defer _ = mlx.mlx_array_free(u);
    var sig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sig);
    try mlx.check(mlx.mlx_sigmoid(&sig, g, s));
    var silu = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(silu);
    try mlx.check(mlx.mlx_multiply(&silu, g, sig, s));
    var h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h);
    try mlx.check(mlx.mlx_multiply(&h, silu, u, s));
    const d = try projectIndexed(s, h, down_t, down_suh, down_svh, slots);
    defer _ = mlx.mlx_array_free(d);
    var sc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc);
    try mlx.check(mlx.mlx_astype(&sc, scores, .float16, s));
    var sc2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sc2);
    try mlx.check(mlx.mlx_expand_dims(&sc2, sc, -1, s));
    var weighted = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weighted);
    try mlx.check(mlx.mlx_multiply(&weighted, d, sc2, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_sum_axis(&out, weighted, 0, false, s));
    return out;
}

pub fn repeatRows(s: mlx.mlx_stream, x: mlx.mlx_array, rows: c_int, topk: c_int) !mlx.mlx_array {
    var ar = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ar);
    try mlx.check(mlx.mlx_arange(&ar, 0, @floatFromInt(rows), 1, .int32, s));
    var col = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(col);
    try mlx.check(mlx.mlx_reshape(&col, ar, &[_]c_int{ rows, 1 }, 2, s));
    var wide = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(wide);
    const shape = [_]c_int{ rows, topk };
    try mlx.check(mlx.mlx_broadcast_to(&wide, col, &shape, 2, s));
    var idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(idx);
    try mlx.check(mlx.mlx_reshape(&idx, wide, &[_]c_int{rows * topk}, 1, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_take_axis(&out, x, idx, 0, s));
    return out;
}

/// Uniform-rate grouped prefills run: what a warm-up ran, for a test (a rate-group pack counts `rate_groups.prefill_chains`).
var prefill_calls_local: u64 = 0;
pub inline fn prefillCallsPtr() *u64 {
    return if (comptime build_options.test_seams) &types.testFlags().prefill_calls else &prefill_calls_local;
}

pub fn moePrefill(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    topk: c_int,
    window_meta: ?bool,
) !mlx.mlx_array {
    return moePrefillWith(s, x, gate_t, gate_suh, gate_svh, up_t, up_suh, up_svh, down_t, down_suh, down_svh, slots, scores, topk, window_meta, false);
}

fn uniformInt8Serves(trellis: mlx.mlx_array, in_dim: c_int, out_dim: c_int, experts: c_int, dec: exl3.Decode) bool {
    const sh = mlx.getShape(trellis);
    if (in_dim <= 0 or out_dim <= 0 or sh.len != 4 or sh[0] != experts or
        @as(i64, sh[1]) * 16 != in_dim or @as(i64, sh[2]) * 16 != out_dim) return false;
    return int8NaxServes(dec, packedRate(sh[3]) catch return false, out_dim);
}

/// Only joined Cooler verify opts into quantization. Ordinary uniform prefill retains its FP16 contract.
pub fn moePrefillWith(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    topk: c_int,
    window_meta: ?bool,
    sorted_verify: bool,
) !mlx.mlx_array {
    return moePrefillWithFor(s, x, gate_t, gate_suh, gate_svh, up_t, up_suh, up_svh, down_t, down_suh, down_svh, slots, scores, topk, window_meta, sorted_verify, activeDecode());
}

pub fn moePrefillWithFor(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    topk: c_int,
    window_meta: ?bool,
    sorted_verify: bool,
    dec: exl3.Decode,
) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const rows = xsh[0];
    const hidden = xsh[1];
    const nslots = rows * topk;
    prefillCallsPtr().* += 1;
    var order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order);
    try mlx.check(mlx.mlx_argsort_axis(&order, slots, 0, s));
    var order_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order_i);
    try mlx.check(mlx.mlx_astype(&order_i, order, .int32, s));
    var sorted_slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_slots);
    try mlx.check(mlx.mlx_take_axis(&sorted_slots, slots, order, 0, s));
    try stageEval(sorted_slots, "sort");
    const gt = mlx.getShape(gate_t);
    if (gt.len != 4) return error.BadTrellisShape;
    const inter = std.math.mul(c_int, gt[2], 16) catch return error.BadTrellisShape;
    const engine_gpu_meta = host_side.of(s) == 1 and
        gt[0] >= 1 and gt[0] <= sorted_windows.GPU_WINDOW_MAX_EXPERTS and
        @rem(hidden, 128) == 0 and topk >= 1 and topk <= REDUCE_MAX_TOPK;
    const aligned = gemmWindowAligned();
    if (sorted_verify and rows > DECODE_ROWS_MAX and engine_gpu_meta and window_meta != false and aligned and
        hidden > 0 and inter > 0 and int8MoeActive() and
        uniformInt8Serves(gate_t, hidden, inter, gt[0], dec) and uniformInt8Serves(up_t, hidden, inter, gt[0], dec) and
        uniformInt8Serves(down_t, inter, hidden, gt[0], dec))
    {
        const win = GEMM_I8_WINDOW_MAX_ROWS;
        const m = try sorted_windows.buildGpuWindowTable(s, sorted_slots, order_i, nslots, win, gt[0]);
        defer _ = mlx.mlx_array_free(m.inverse);
        defer _ = mlx.mlx_array_free(m.table.starts);
        defer _ = mlx.mlx_array_free(m.table.nlives);
        var table = m.table;
        table.sparse_verify = bn128.preferFor(rows, @intCast(gt[0]), topk, .pack);
        table.moe_i8_schedule = if (table.sparse_verify)
            .bm16_bn128
        else if (@import("build_options").test_seams and bm32.force == true)
            .bm32_bn64
        else
            policy.moeI8ScheduleFor(rows, @intCast(gt[0]), topk, false, device.current().class);
        const d_inner = blk: {
            var down_x = mid: {
                const inner = pair: {
                    var prep = try pairPrepareFromTokensI8(s, x, gate_suh, up_suh, sorted_slots, order_i, hidden, nslots, topk);
                    defer prep.gate.deinit();
                    defer prep.up.deinit();
                    const g = try innerGemmSortedTableOrderedI8For(s, prep.gate, gate_t, sorted_slots, win, true, table, .pack, dec);
                    errdefer _ = mlx.mlx_array_free(g);
                    const u = try innerGemmSortedTableOrderedI8For(s, prep.up, up_t, sorted_slots, win, true, table, .pack, dec);
                    break :pair .{ g, u };
                };
                defer _ = mlx.mlx_array_free(inner[0]);
                defer _ = mlx.mlx_array_free(inner[1]);
                break :mid try midWithScaleViewI8(s, inner[0], inner[1], gate_svh, up_svh, down_suh, sorted_slots, inter, nslots, 0, 0, 0);
            };
            defer down_x.deinit();
            break :blk try innerGemmSortedTableOrderedI8For(s, down_x, down_t, sorted_slots, win, true, table, .pack, dec);
        };
        defer _ = mlx.mlx_array_free(d_inner);
        return sorted_windows.finishSortedInverse(s, d_inner, m.inverse, down_svh, slots, scores, hidden, rows, topk, mlx.mlx_array_dtype(x));
    }
    const prep = try pairPrepareFromTokens(s, x, gate_suh, up_suh, sorted_slots, order_i, hidden, nslots, topk);
    var prep0: ?mlx.mlx_array = prep[0];
    var prep1: ?mlx.mlx_array = prep[1];
    defer if (prep0) |a| {
        _ = mlx.mlx_array_free(a);
    };
    defer if (prep1) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try stageEval(prep0.?, "token_prepare");
    if (stageProfileOn()) try mlx.check(mlx.mlx_array_eval(prep1.?));
    const win = if (@rem(inter, 64) == 0 and @rem(hidden, 64) == 0) prefillGemmWindowRows(inter) else gemmWindowRows();
    const optimized = (window_meta orelse (engine_gpu_meta or sorted_windows.gpuWindowPrefillOn(hidden, inter, gt[0], topk))) and aligned;
    const metadata: ?sorted_windows.GpuWindowTable = if (optimized) try sorted_windows.buildGpuWindowTable(s, sorted_slots, order_i, nslots, win, gt[0]) else null;
    defer if (metadata) |m| {
        _ = mlx.mlx_array_free(m.inverse);
    };
    const tab = if (metadata) |m| m.table else try gemmWindowTable(s, sorted_slots, nslots, win, aligned);
    defer _ = mlx.mlx_array_free(tab.starts);
    defer _ = mlx.mlx_array_free(tab.nlives);
    var g_inner: ?mlx.mlx_array = try innerGemmSortedTableFor(s, prep0.?, gate_t, sorted_slots, win, aligned, tab, dec);
    _ = mlx.mlx_array_free(prep0.?);
    prep0 = null;
    defer if (g_inner) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try stageEval(g_inner.?, "gemm_gate");
    var u_inner: ?mlx.mlx_array = try innerGemmSortedTableFor(s, prep1.?, up_t, sorted_slots, win, aligned, tab, dec);
    _ = mlx.mlx_array_free(prep1.?);
    prep1 = null;
    defer if (u_inner) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try stageEval(u_inner.?, "gemm_up");
    var down_x: ?mlx.mlx_array = try midSwigluPrep(s, g_inner.?, u_inner.?, gate_svh, up_svh, down_suh, sorted_slots, mlx.getShape(g_inner.?)[1], nslots);
    _ = mlx.mlx_array_free(g_inner.?);
    g_inner = null;
    _ = mlx.mlx_array_free(u_inner.?);
    u_inner = null;
    defer if (down_x) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try stageEval(down_x.?, "mid");
    const d_inner = try innerGemmSortedTableFor(s, down_x.?, down_t, sorted_slots, win, aligned, tab, dec);
    _ = mlx.mlx_array_free(down_x.?);
    down_x = null;
    defer _ = mlx.mlx_array_free(d_inner);
    try stageEval(d_inner, "gemm_down");
    if (metadata) |m| {
        const out = try sorted_windows.finishSortedInverse(s, d_inner, m.inverse, down_svh, slots, scores, hidden, rows, topk, mlx.mlx_array_dtype(x));
        errdefer _ = mlx.mlx_array_free(out);
        try stageEval(out, "token_reduce");
        return out;
    }
    const d_unsorted = try scatterSorted(s, d_inner, order_i, hidden, nslots);
    defer _ = mlx.mlx_array_free(d_unsorted);
    const out = try downFinishReduce(s, d_unsorted, down_svh, slots, scores, hidden, rows, topk, mlx.mlx_array_dtype(x));
    errdefer _ = mlx.mlx_array_free(out);
    try stageEval(out, "token_reduce");
    return out;
}

pub fn clampedWindowTable(s: mlx.mlx_stream, ids: mlx.mlx_array, order: mlx.mlx_array, n: c_int, win: c_int, experts: c_int, aligned: bool) !sorted_windows.GpuWindowTable {
    if (aligned and experts > 0 and experts <= sorted_windows.GPU_WINDOW_MAX_EXPERTS)
        return sorted_windows.buildGpuWindowTable(s, ids, order, n, win, experts);
    return .{ .table = try gemmWindowTable(s, ids, n, win, aligned), .inverse = .{ .ctx = null } };
}

/// Decode rows add `shared` in the finish reduce after the routed sum's own rounding; wider rows refuse it.
pub fn moeSwigluClampedWithShared(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    topk: c_int,
    limit: c_int,
    out_dtype: mlx.mlx_dtype,
    shared: ?mlx.mlx_array,
) !mlx.mlx_array {
    return moeSwigluClampedWithSharedFor(s, x, gate_t, gate_suh, gate_svh, up_t, up_suh, up_svh, down_t, down_suh, down_svh, slots, scores, topk, limit, out_dtype, shared, activeDecode());
}

pub fn moeSwigluClampedWithSharedFor(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    gate_t: mlx.mlx_array,
    gate_suh: mlx.mlx_array,
    gate_svh: mlx.mlx_array,
    up_t: mlx.mlx_array,
    up_suh: mlx.mlx_array,
    up_svh: mlx.mlx_array,
    down_t: mlx.mlx_array,
    down_suh: mlx.mlx_array,
    down_svh: mlx.mlx_array,
    slots: mlx.mlx_array,
    scores: mlx.mlx_array,
    topk: c_int,
    limit: c_int,
    out_dtype: mlx.mlx_dtype,
    shared: ?mlx.mlx_array,
    dec: exl3.Decode,
) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    const rows = sh[0];
    const hidden = sh[1];
    const nslots = rows * topk;
    if (rows <= DECODE_ROWS_MAX) {
        const pair = (try laneClampedPair(s, x, gate_t, up_t, gate_suh, up_suh, slots, hidden, rows, topk, dec)) orelse blk: {
            const prep = try pairPrepareFromTokens(s, x, gate_suh, up_suh, slots, null, hidden, nslots, topk);
            const prep_g = prep[0];
            const prep_u = prep[1];
            defer _ = mlx.mlx_array_free(prep_g);
            defer _ = mlx.mlx_array_free(prep_u);
            break :blk (try indexedPairCoopF16For(s, prep_g, prep_u, gate_t, up_t, slots, dec)) orelse fallback: {
                const gate = try indexedGemvCoopF16For(s, prep_g, gate_t, slots, dec);
                errdefer _ = mlx.mlx_array_free(gate);
                break :fallback [2]mlx.mlx_array{ gate, try indexedGemvCoopF16For(s, prep_u, up_t, slots, dec) };
            };
        };
        const gate = pair[0];
        const up = pair[1];
        defer for (pair) |value| {
            _ = mlx.mlx_array_free(value);
        };
        const down = blk: {
            const gs = mlx.getShape(gate_t);
            const us = mlx.getShape(up_t);
            const ds = mlx.getShape(down_t);
            if (out_dtype == .bfloat16 and dec.codebook.servesLaneFastPaths() and
                gs[3] == us[3] and gs[3] == ds[3] and laneServesRate(gs[3]))
            {
                const prepared = try downLanePrepare(s, gate, up, gate_svh, up_svh, down_suh, slots, mlx.getShape(gate)[1], nslots, limit);
                defer _ = mlx.mlx_array_free(prepared);
                lane_decode_dispatches += 1;
                break :blk try downLaneCoopWithFor(s, prepared, down_t, slots, rows == 1 and oneRowCoopServes(ds[1], ds[2]), dec);
            }
            const prepared = try midSwigluPrepWithLimit(s, gate, up, gate_svh, up_svh, down_suh, slots, mlx.getShape(gate)[1], nslots, limit);
            defer _ = mlx.mlx_array_free(prepared);
            break :blk try indexedGemvCoopF16For(s, prepared, down_t, slots, dec);
        };
        defer _ = mlx.mlx_array_free(down);
        if (shared) |value| return downFinishReduceWithShared(s, down, down_svh, slots, scores, hidden, rows, topk, out_dtype, value, null, true);
        return downFinishReduce(s, down, down_svh, slots, scores, hidden, rows, topk, out_dtype);
    }
    if (shared != null) return error.TrellisSharedNeedsDecodeRows;
    var order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order);
    try mlx.check(mlx.mlx_argsort_axis(&order, slots, 0, s));
    var order_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order_i);
    try mlx.check(mlx.mlx_astype(&order_i, order, .int32, s));
    var sorted_slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_slots);
    try mlx.check(mlx.mlx_take_axis(&sorted_slots, slots, order, 0, s));
    const prep = try pairPrepareFromTokens(s, x, gate_suh, up_suh, sorted_slots, order_i, hidden, nslots, topk);
    defer _ = mlx.mlx_array_free(prep[0]);
    defer _ = mlx.mlx_array_free(prep[1]);
    const win = gemmWindowRows();
    const aligned = gemmWindowAligned();
    const metadata = try clampedWindowTable(s, sorted_slots, order_i, nslots, win, mlx.getShape(gate_t)[0], aligned);
    defer if (metadata.inverse.ctx != null) {
        _ = mlx.mlx_array_free(metadata.inverse);
    };
    const tab = metadata.table;
    defer _ = mlx.mlx_array_free(tab.starts);
    defer _ = mlx.mlx_array_free(tab.nlives);
    const gate = try innerGemmSortedTableFor(s, prep[0], gate_t, sorted_slots, win, aligned, tab, dec);
    defer _ = mlx.mlx_array_free(gate);
    const up = try innerGemmSortedTableFor(s, prep[1], up_t, sorted_slots, win, aligned, tab, dec);
    defer _ = mlx.mlx_array_free(up);
    const prepared = try midSwigluPrepWithLimit(s, gate, up, gate_svh, up_svh, down_suh, sorted_slots, mlx.getShape(gate)[1], nslots, limit);
    defer _ = mlx.mlx_array_free(prepared);
    const down = try innerGemmSortedTableFor(s, prepared, down_t, sorted_slots, win, aligned, tab, dec);
    defer _ = mlx.mlx_array_free(down);
    if (metadata.inverse.ctx != null)
        return sorted_windows.finishSortedInverse(s, down, metadata.inverse, down_svh, slots, scores, hidden, rows, topk, out_dtype);
    const original_order = try scatterSorted(s, down, order_i, hidden, nslots);
    defer _ = mlx.mlx_array_free(original_order);
    return downFinishReduce(s, original_order, down_svh, slots, scores, hidden, rows, topk, out_dtype);
}

pub fn moeSwigluHost(
    alloc: std.mem.Allocator,
    x: []const f32,
    gate_t: []const u16,
    gate_suh: []const u16,
    gate_svh: []const u16,
    up_t: []const u16,
    up_suh: []const u16,
    up_svh: []const u16,
    down_t: []const u16,
    down_suh: []const u16,
    down_svh: []const u16,
    slots: []const u32,
    weights: []const f32,
    hidden: usize,
    inter: usize,
    packed_n: usize,
    in_tiles_h: usize,
    out_tiles_i: usize,
    dec: exl3.Decode,
) ![]f32 {
    const kbits = exl3.kFromPackedDim(packed_n) orelse return error.BadTrellisShape;
    const topk = slots.len;
    const y = try alloc.alloc(f32, hidden);
    @memset(y, 0);
    const transformed = try alloc.alloc(f32, hidden);
    defer alloc.free(transformed);
    const inner = try alloc.alloc(f32, @max(hidden, inter));
    defer alloc.free(inner);
    const gate_y = try alloc.alloc(f32, inter);
    defer alloc.free(gate_y);
    const up_y = try alloc.alloc(f32, inter);
    defer alloc.free(up_y);
    const h = try alloc.alloc(f32, inter);
    defer alloc.free(h);
    const down_y = try alloc.alloc(f32, hidden);
    defer alloc.free(down_y);
    const tstride_gu = in_tiles_h * out_tiles_i * packed_n;
    const tstride_d = out_tiles_i * in_tiles_h * packed_n;
    for (0..topk) |k| {
        const e = slots[k];
        const g_off = e * tstride_gu;
        const u_off = e * tstride_gu;
        const d_off = e * tstride_d;
        exl3.project(x, gate_t[g_off..][0..tstride_gu], gate_suh[e * hidden ..][0..hidden], gate_svh[e * inter ..][0..inter], hidden, inter, kbits, dec, transformed, inner[0..inter], gate_y);
        exl3.project(x, up_t[u_off..][0..tstride_gu], up_suh[e * hidden ..][0..hidden], up_svh[e * inter ..][0..inter], hidden, inter, kbits, dec, transformed, inner[0..inter], up_y);
        for (0..inter) |i| {
            const g = gate_y[i];
            h[i] = (g / (1.0 + @exp(-g))) * up_y[i];
        }
        exl3.project(h, down_t[d_off..][0..tstride_d], down_suh[e * inter ..][0..inter], down_svh[e * hidden ..][0..hidden], inter, hidden, kbits, dec, inner[0..inter], transformed, down_y);
        const w = weights[k];
        for (0..hidden) |i| y[i] += w * down_y[i];
    }
    return y;
}

/// What a GEMM/GEMV arm's output may differ from the exact dot product of the
/// same decoded weights.
///
/// A trellis dot product cancels: the result lands about four orders below
/// sum|w_i x_i|, so a bar written against the RESULT measures noise and passes
/// or fails on the seed. Every bar here is relative to the SUMMANDS, which is
/// the scale the arithmetic runs at.
pub const TrellisGemmParity = struct {
    /// f16 unit roundoff. An arm rounds its result to f16 exactly once and
    /// |result| <= sum|w_i x_i|, so that store costs at most U_F16 of the sum.
    pub const U_F16: f64 = 0x1p-11;
    /// f32 unit roundoff. Every arm accumulates its products in f32 planes, so
    /// a `depth`-long accumulation costs at most depth * U_F32 of the sum.
    pub const U_F32: f64 = 0x1p-24;
    /// How much of the composite's RMS error the arm may carry.
    pub const RMS_FACTOR: f64 = 3.0;

    /// Ceiling on one element's error as a fraction of sum|w_i x_i|.
    pub fn elemCeiling(depth: usize) f64 {
        return U_F16 + @as(f64, @floatFromInt(depth)) * U_F32;
    }
};

/// A defect injected between the arm and its reference, so the bar is shown to
/// FAIL on a wrong arm and not only to pass on a right one. `.none` is the
/// real test; the others make the arm's decode disagree with the reference's
/// exactly as a miscoded kernel would.
pub const TrellisMutation = enum {
    none,
    /// The arm reads the codeword window the pack names, the reference reads
    /// another — the same defect as a kernel built for the wrong mask.
    window,
    /// One bit of one trellis halfword, which moves the weights whose sliding
    /// window covers it.
    codeword,
};

pub fn mutatedDecode(dec: exl3.Decode, mutate: TrellisMutation) exl3.Decode {
    if (mutate != .window) return dec;
    return .{ .codebook = dec.codebook, .window = if (dec.window == .w16) .w15 else .w16, .table = dec.table };
}

/// Why a GEMM parity check failed, or null when it passed. Pure, so the
/// decision is unit-testable without a GPU.
pub const TrellisGemmParityFail = enum { nonfinite, gross_element, systematic };

pub fn trellisGemmParityVerdict(
    finite: bool,
    kern_max: f64,
    rms_kern: f64,
    rms_comp: f64,
    ceiling: f64,
) ?TrellisGemmParityFail {
    if (!finite) return .nonfinite;
    if (kern_max > ceiling) return .gross_element;
    // A zero composite RMS means f16 represents every truth exactly on this
    // data; the arm then owes the same, which is the strictest reading.
    if (rms_kern > TrellisGemmParity.RMS_FACTOR * rms_comp) return .systematic;
    return null;
}

pub const TrellisGemmParityStats = struct {
    n: usize = 0,
    finite: bool = true,
    kern_max: f64 = 0,
    comp_max: f64 = 0,
    rms_kern: f64 = 0,
    rms_comp: f64 = 0,
    ceiling: f64 = 0,
};

/// The verdict on measured stats, with one failure line naming both sides and
/// the bars.
pub fn reportGemmParity(st: TrellisGemmParityStats) !void {
    if (trellisGemmParityVerdict(st.finite, st.kern_max, st.rms_kern, st.rms_comp, st.ceiling)) |why| {
        std.debug.print(
            "exl3 GEMM parity FAIL ({s}): n={d} kernel max={d:.7} rms={d:.7}; composite max={d:.7} rms={d:.7}; " ++
                "bars: max<={d:.7} rms<={d:.1}x\n",
            .{ @tagName(why), st.n, st.kern_max, st.rms_kern, st.comp_max, st.rms_comp, st.ceiling, TrellisGemmParity.RMS_FACTOR },
        );
        return error.TestExpectedApproxEq;
    }
}

/// Seeds are a sample, not a choice: the bar holds for any trellis, so every
/// case sweeps a fixed run of them rather than one that happened to pass.
pub const PARITY_SEEDS: usize = 1;

/// One MiMo-V2.6-Flash MoE layer's shape and routing on the GPU arms: hidden
/// != inter, every expert holding its OWN bank, and a routing that leaves some
/// experts unrouted while giving others more rows than one GEMM window holds.
pub const MoeCase = types.MoeCase;

/// The served w12 pack's own scale magnitudes: |suh| is ~0.01 and |svh| ~1,
/// so the residual's size reaches the arm's f16 planes through the GEMMs.
pub const SERVED_W12_BANKS = [4]f32{ 0.0126, 1.03, 0.0083, 1.009 };

pub const MoeFixture = types.MoeFixture;

/// Real routing: every row takes `topk` DISTINCT experts from a skewed draw, so
/// a few experts carry runs longer than a window and many carry none.
pub fn moeRouting(alloc: std.mem.Allocator, rows: usize, topk: usize, e: usize, rnd: std.Random) ![]u32 {
    const out = try alloc.alloc(u32, rows * topk);
    const hot = @max(topk, e / 8);
    for (0..rows) |r| {
        const row = out[r * topk ..][0..topk];
        var k: usize = 0;
        while (k < topk) {
            const pick: u32 = if (rnd.float(f32) < 0.75)
                rnd.uintLessThan(u32, @intCast(hot))
            else
                rnd.uintLessThan(u32, @intCast(e));
            if (std.mem.indexOfScalar(u32, row[0..k], pick) != null) continue;
            row[k] = pick;
            k += 1;
        }
    }
    return out;
}

pub fn moeFixture(alloc: std.mem.Allocator, c: MoeCase) anyerror!MoeFixture {
    const n = c.rate.halfwords();
    const ith = c.hidden / 16;
    const iti = c.inter / 16;
    const gu_tile = ith * iti * n;
    var prng = std.Random.DefaultPrng.init(c.seed);
    const rnd = prng.random();
    const gate_t = try alloc.alloc(u16, c.e * gu_tile);
    const up_t = try alloc.alloc(u16, c.e * gu_tile);
    const down_t = try alloc.alloc(u16, c.e * gu_tile);
    for ([_][]u16{ gate_t, up_t, down_t }) |bank| {
        for (bank) |*v| v.* = @truncate(rnd.int(u32));
    }
    const suh_h = try alloc.alloc(u16, c.e * c.hidden);
    const svh_i = try alloc.alloc(u16, c.e * c.inter);
    const suh_i = try alloc.alloc(u16, c.e * c.inter);
    const svh_h = try alloc.alloc(u16, c.e * c.hidden);
    for ([_][]u16{ suh_h, svh_i, suh_i, svh_h }, c.banks) |bank, mag| {
        for (bank) |*v| v.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    }
    const xh = try alloc.alloc(u16, c.rows * c.hidden);
    const xf = try alloc.alloc(f32, c.rows * c.hidden);
    for (xh, xf) |*b, *v| {
        b.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * c.x_scale);
        v.* = exl3.f16BitsToF32(b.*);
    }
    const slots = try moeRouting(alloc, c.rows, c.topk, c.e, rnd);
    const scores = try alloc.alloc(f32, c.rows * c.topk);
    for (scores) |*v| v.* = 0.05 + rnd.float(f32) * 0.3;
    const ci = struct {
        fn i(v: usize) c_int {
            return @intCast(v);
        }
    }.i;
    return .{
        .arrays = .{
            try host_side.made(mlx.mlx_array_new_data(gate_t.ptr, &[_]c_int{ ci(c.e), ci(ith), ci(iti), ci(n) }, 4, .uint16)),
            try host_side.made(mlx.mlx_array_new_data(up_t.ptr, &[_]c_int{ ci(c.e), ci(ith), ci(iti), ci(n) }, 4, .uint16)),
            try host_side.made(mlx.mlx_array_new_data(down_t.ptr, &[_]c_int{ ci(c.e), ci(iti), ci(ith), ci(n) }, 4, .uint16)),
            try host_side.made(mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ ci(c.e), ci(c.hidden) }, 2, .float16)),
            try host_side.made(mlx.mlx_array_new_data(svh_i.ptr, &[_]c_int{ ci(c.e), ci(c.inter) }, 2, .float16)),
            try host_side.made(mlx.mlx_array_new_data(suh_i.ptr, &[_]c_int{ ci(c.e), ci(c.inter) }, 2, .float16)),
            try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ ci(c.e), ci(c.hidden) }, 2, .float16)),
            try host_side.made(mlx.mlx_array_new_data(slots.ptr, &[_]c_int{ci(c.rows * c.topk)}, 1, .uint32)),
            try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ ci(c.rows), ci(c.hidden) }, 2, .float16)),
            try host_side.made(mlx.mlx_array_new_data(scores.ptr, &[_]c_int{ci(c.rows * c.topk)}, 1, .float32)),
        },
        .gate_t = gate_t,
        .up_t = up_t,
        .down_t = down_t,
        .suh_h = suh_h,
        .svh_i = svh_i,
        .suh_i = suh_i,
        .svh_h = svh_h,
        .xf = xf,
        .slots = slots,
        .scores = scores,
        .window_meta = c.window_meta,
    };
}

pub fn moePrefillArm(s: mlx.mlx_stream, f: *const MoeFixture, topk: usize) !mlx.mlx_array {
    const a = f.arrays;
    return moePrefill(s, a[8], a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], @intCast(topk), f.window_meta);
}

pub fn evalF16(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![*c]const f16 {
    try mlx.check(mlx.mlx_contiguous(out, a, false, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    return mlx.mlx_array_data_float16(out.*) orelse error.F16Unreadable;
}

/// Withholds the matrix units for part of a test.
pub const SimdOnly = struct {
    scope: ?device.Scope = null,
    pub fn force(self: *SimdOnly) void {
        self.scope = device.withProfile(device.simdOnly());
    }
    pub fn restore(self: *SimdOnly) void {
        if (self.scope) |scope| scope.end();
        self.scope = null;
    }
};

pub var prepared_mid_force: ?bool = null;

const PairPrepKeyD = struct { in_dim: c_int, nslots: c_int, topk: c_int };

var pair_prep_cfgs: kernel_src.CfgCache(PairPrepKeyD, 8) = .{};

var pair_prep_kernel: ?mlx.mlx_fast_metal_kernel = null;

var pair_gemv_prepared_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var pair_gemv_prepared_grouped_kernel: GroupedSlots = @splat(kernel_src.no_kernels);
var pair_gemv_prepared_grouped_g2_lr_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

/// Each slot's gate and up inputs, Hadamard-prepared once: `[nslots * 2, in_dim]` f16.
pub fn pairPrepare(s: mlx.mlx_stream, x: mlx.mlx_array, suhg: mlx.mlx_array, suhu: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, nslots: c_int, topk: c_int) !mlx.mlx_array {
    const key = PairPrepKeyD{ .in_dim = in_dim, .nslots = nslots, .topk = topk };
    const cfg = pair_prep_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ nslots * 2, in_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(in_dim, 128) * 32, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        pair_prep_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try getNamedKernel(&pair_prep_kernel, "sushi_trellis_pair_prepare", &.{ "x", "suhg", "suhu", "slots" }, &.{"prep"}, src_fused.PAIR_PREP_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ x, suhg, suhu, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var prep = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(prep);
    try mlx.check(mlx.mlx_vector_array_get(&prep, ov, 0));
    return prep;
}

/// `pairGemv` on `pairPrepare`'s output: the same planes, bit for bit.
pub fn pairGemvPrepared(s: mlx.mlx_stream, prep: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, out_dim: c_int, nslots: c_int, topk: c_int, group_ask: c_int) !struct { mlx.mlx_array, mlx.mlx_array } {
    return pairGemvPreparedFor(s, prep, tg, tu, slots, in_dim, out_dim, nslots, topk, group_ask, activeDecode());
}

pub fn pairGemvPreparedFor(s: mlx.mlx_stream, prep: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, out_dim: c_int, nslots: c_int, topk: c_int, group_ask: c_int, policy_dec: exl3.Decode) !struct { mlx.mlx_array, mlx.mlx_array } {
    const tsh = mlx.getShape(tg);
    const rate = try packedRate(tsh[tsh.len - 1]);
    if (mlx.getShape(tu)[mlx.getShape(tu).len - 1] != tsh[tsh.len - 1]) return error.BadTrellisShape;
    const funnel = gemvLayout(@divExact(out_dim, 16));
    const group: c_int = if (funnel.funnel) group_ask else 0;
    const layout = groupedLayout(funnel, group);
    const cfg = try pairGemvConfig(in_dim, out_dim, nslots, topk, rate, layout, group);
    const ins = [_][*:0]const u8{ "prep", "tg", "tu", "slots" };
    const outs = [_][*:0]const u8{ "yg", "yu" };
    const dec = policy_dec.effectiveForRate(rate);
    const kernel = if (group > 0)
        try groupedKernel(&pair_gemv_prepared_grouped_kernel, &pair_gemv_prepared_grouped_g2_lr_kernel, dec, "sushi_trellis_pair_gemv_prepared_grouped", &ins, &outs, src_fused.pairPreparedGroupedSourceAlloc, src_fused.pairPreparedGroupedLowRegSourceAlloc, group)
    else
        try kernel_src.codebookKernel(&pair_gemv_prepared_kernel, dec, "sushi_trellis_pair_gemv_prepared", &ins, &outs, src_fused.PAIR_GEMV_PREPARED_SOURCE);
    logGroupedEngaged(group);
    const ov = try applyOuts(s, kernel, &.{ prep, tg, tu, slots }, cfg, 2);
    logFunnel(dec, layout.funnel, rate.n, .pair, .float16);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&b, ov, 1));
    return .{ a, b };
}

const DecodeMidKey = struct { dim: c_int, nslots: c_int, nsplit: c_int };

var decode_mid_cfgs: kernel_src.CfgCache(DecodeMidKey, 8) = .{};

var decode_mid_kernel: ?mlx.mlx_fast_metal_kernel = null;

var down_prepared_cfgs: kernel_src.CfgCache(DownFusedKey, 8) = .{};

var down_prepared_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var down_prepared_grouped_kernel: GroupedSlots = @splat(kernel_src.no_kernels);

var prepared_mid_engaged: bool = false;

pub var grouped_engaged: bool = false;

pub fn prepareDecodeMid(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, nsplit: c_int) !mlx.mlx_array {
    const key = DecodeMidKey{ .dim = dim, .nslots = nslots, .nsplit = nsplit };
    const cfg = decode_mid_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ nslots, dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(dim, 128) * 32, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NSPLIT", nsplit));
        decode_mid_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try getNamedKernel(&decode_mid_kernel, "sushi_trellis_decode_mid", &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" }, &.{"prepared"}, src_fused.DECODE_MID_SOURCE, "");
    const outputs = try applyOuts(s, kernel, &.{ ig, iu, svhg, svhu, suhd, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(outputs);
    var middle = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(middle);
    try mlx.check(mlx.mlx_vector_array_get(&middle, outputs, 0));
    return middle;
}

fn downGemvPreparedMid(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, trellis: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, out_dim: c_int, nslots: c_int, group_ask: c_int, policy_dec: exl3.Decode) !mlx.mlx_array {
    const nsplit: c_int = @intCast(pairSplitCountFor(out_dim));
    const middle = try prepareDecodeMid(s, ig, iu, svhg, svhu, suhd, slots, in_dim, nslots, nsplit);
    defer _ = mlx.mlx_array_free(middle);
    const tsh = mlx.getShape(trellis);
    const rate = try packedRate(tsh[tsh.len - 1]);
    const out_tiles = @divExact(out_dim, 16);
    const funnel = gemvLayout(out_tiles);
    const group: c_int = if (funnel.funnel) group_ask else 0;
    const layout = groupedLayout(funnel, group);
    const key = DownFusedKey{ .in_dim = in_dim, .out_dim = out_dim, .nslots = nslots, .nsplit = nsplit, .n = rate.n, .layout = layout, .group = group };
    const cfg = down_prepared_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ nslots, out_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(out_tiles, layout.tiles) * 128, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        try addGemvLayout(c, layout);
        try addGroup(c, group, nslots);
        down_prepared_cfgs.put(key, c);
        break :blk c;
    };
    const dec = policy_dec.effectiveForRate(rate);
    const kernel = if (group > 0)
        try groupedKernel(&down_prepared_grouped_kernel, null, dec, "sushi_trellis_down_prepared_grouped", &.{ "middle", "trellis", "slots" }, &.{"y"}, src_fused.downGroupedSourceAlloc, null, group)
    else
        try kernel_src.codebookKernel(&down_prepared_kernel, dec, "sushi_trellis_down_prepared", &.{ "middle", "trellis", "slots" }, &.{"y"}, src_fused.DOWN_PREPARED_SOURCE);
    logGroupedEngaged(group);
    const outputs = try applyOuts(s, kernel, &.{ middle, trellis, slots }, cfg, 1);
    logFunnel(dec, layout.funnel, rate.n, .prepared_down, mlx.mlx_array_dtype(middle));
    defer _ = mlx.mlx_vector_array_free(outputs);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs, 0));
    return y;
}

pub fn preparedMidOn(hidden: c_int, inter: c_int, experts: c_int, topk: c_int, rows: c_int, dtype: mlx.mlx_dtype) bool {
    return policy.uniformPreparedMid(.{ .hidden = hidden, .inter = inter, .experts = experts, .topk = topk }, rows, dtype == .bfloat16, uniformOverrides());
}

/// The sample's rates inside (or outside) [lo, hi], in ascending order.
fn sampleCount(comptime lo: u32, comptime hi: u32, comptime inside: bool) usize {
    var n: usize = 0;
    for (exl3.ADMITTED_SAMPLE) |v| {
        if ((v >= lo and v <= hi) == inside) n += 1;
    }
    return n;
}

fn sampleRates(comptime lo: u32, comptime hi: u32, comptime inside: bool) [sampleCount(lo, hi, inside)]u32 {
    var out: [sampleCount(lo, hi, inside)]u32 = undefined;
    var n: usize = 0;
    for (exl3.ADMITTED_SAMPLE) |v| {
        if ((v >= lo and v <= hi) == inside) {
            out[n] = v;
            n += 1;
        }
    }
    return out;
}

pub const SPEC1_W15 = exl3.Decode.tabled(.spec1, .w15);

pub const STD1_W15 = exl3.Decode.tabled(.std1, .w15);

// The shipping per-rate SPEC1 table (`spec1-w15`, covering all 57 rates n=16..128) decoded at a window other than its
// own (`.w12`), by every reader at the bank's own rate. A reader that took one pair for every bank, or the legacy pair,
// or another rate's row, fails against the host decode.
pub const SPEC1_PER_RATE: exl3.Decode = .{ .codebook = .spec1, .window = .w12, .table = codebook_tables.indexOf("spec1-w15") };

pub const PER_RATE_NS = sampleRates(24, 64, true);

// The rates beyond the K1.5 to K4 run, K1 to K1.375 and K4.125 to K8, on the shipping `spec1-w15` table: each reader,
// the prefill GEMM, the decode chain and the f32-truth bar, as at the rates above.
pub const SPEC1_WIDE_NS = sampleRates(24, 64, false);

pub fn naturalBucket(rows: usize) c_int {
    for (GROUP_BUCKETS) |b| if (rows <= b) return b;
    return GROUP_BUCKETS[GROUP_BUCKETS.len - 1];
}

/// A verify block's routing at a stated overlap: row 0 and the replacement draws come from `moeRouting`'s
/// skewed draw, and every later expert is instead one of the previous row's with probability `carry`.
fn carriedRouting(alloc: std.mem.Allocator, rows: usize, topk: usize, e: usize, carry: f32, rnd: std.Random) ![]u32 {
    const out = try moeRouting(alloc, rows, topk, e, rnd);
    for (1..rows) |r| {
        const row = out[r * topk ..][0..topk];
        const prev = out[(r - 1) * topk ..][0..topk];
        for (row) |*v| {
            if (rnd.float(f32) >= carry) continue;
            const pick = prev[rnd.uintLessThan(usize, topk)];
            if (std.mem.indexOfScalar(u32, row, pick) == null) v.* = pick;
        }
    }
    return out;
}

/// Renumbers the experts a routing touches to 0..U-1 in first-seen order, so the timed bank holds only
/// the experts the block reads: same member structure, a fraction of the memory. Returns U.
fn compactRouting(slots: []u32, e: usize, alloc: std.mem.Allocator) !usize {
    const map = try alloc.alloc(u32, e);
    @memset(map, std.math.maxInt(u32));
    var next: u32 = 0;
    for (slots) |*v| {
        if (map[v.*] == std.math.maxInt(u32)) {
            map[v.*] = next;
            next += 1;
        }
        v.* = map[v.*];
    }
    return next;
}

pub const CarriedBlock = types.CarriedBlock;

/// A bf16 decode block over `real.e` experts routed by `carriedRouting`, its bank cut to the experts touched. The routing
/// never depends on the rate, so two rates compare over the same experts.
pub fn carriedBlock(alloc: std.mem.Allocator, real: MoeCase, carry: f32) anyerror!CarriedBlock {
    var prng = std.Random.DefaultPrng.init(0x6d656d + real.rows * 31);
    const slots = try carriedRouting(alloc, real.rows, real.topk, real.e, carry, prng.random());
    const used = try compactRouting(slots, real.e, alloc);
    var c = real;
    c.e = used;
    var f = try moeFixture(alloc, c);
    errdefer f.deinit();
    _ = mlx.mlx_array_free(f.arrays[7]);
    f.arrays[7] = try host_side.made(mlx.mlx_array_new_data(slots.ptr, &.{@intCast(slots.len)}, 1, .uint32));
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |v, *b| b.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    _ = mlx.mlx_array_free(f.arrays[8]);
    f.arrays[8] = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(real.rows), @intCast(real.hidden) }, 2, .bfloat16));
    return .{ .f = f, .slots = slots, .used = used };
}

/// The served decode chain (pair, middle, down, reduce) over block fixture `f`, fed `x`.
pub fn decodeChain(s: mlx.mlx_stream, f: *const MoeFixture, x: mlx.mlx_array) anyerror!mlx.mlx_array {
    const a = f.arrays;
    return moeSwigluFused(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], .bfloat16);
}

/// How the grouping bench forces a multi-row decode block: the prepared plane or the self-preparing pair, and the
/// member capacity (0 = ungrouped, null = the served choice).
pub const GroupArm = types.GroupArm;

pub const GROUP_ARMS = [_][]const u8{ "fused", "prep", "pairs", "sized" };

/// What arm `i` of `GROUP_ARMS` forces at `rows`. One row never groups, and at two rows `sized` is `pairs`; an arm the
/// rows cannot tell from another takes that one's setting.
pub fn groupArm(rows: usize, i: usize) GroupArm {
    const fused: GroupArm = .{ .prepared = false, .group = null };
    if (rows == 1) return fused;
    return switch (i) {
        0 => fused,
        1 => .{ .prepared = true, .group = 0 },
        2 => .{ .prepared = true, .group = 2 },
        else => .{ .prepared = true, .group = naturalBucket(rows) },
    };
}

pub fn setGroupArm(arm: GroupArm) void {
    prepared_mid_force = arm.prepared;
    group_force = arm.group;
}

pub fn clearGroupArm() void {
    prepared_mid_force = null;
    group_force = null;
}

const ClampedMiddleKey = struct { input: c_int, output: c_int, slots: c_int, n: u32, limit: c_int, tiles: c_int };

var clamped_middle_cfgs: kernel_src.CfgCache(ClampedMiddleKey, 8) = .{};

var clamped_middle_kernels: kernel_src.KernelSlots = kernel_src.no_kernels;

fn clampedMiddleDownCoop(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, down: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, limit: c_int, tiles: c_int) !?mlx.mlx_array {
    return clampedMiddleDownCoopFor(s, ig, iu, down, svhg, svhu, suhd, slots, limit, tiles, activeDecode());
}

fn clampedMiddleDownCoopFor(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, down: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, limit: c_int, tiles: c_int, policy_dec: exl3.Decode) !?mlx.mlx_array {
    const x = mlx.getShape(ig);
    const w = mlx.getShape(down);
    const ids = mlx.getShape(slots);
    if (!mlx.streamIsGpu(s) or x.len != 2 or w.len != 4 or ids.len != 1 or
        !std.mem.eql(c_int, x, mlx.getShape(iu)) or x[0] != ids[0] or x[0] < 1 or x[1] < 128 or x[1] > 8192 or @mod(x[1], 128) != 0 or
        w[0] < 1 or w[1] < 1 or w[1] > std.math.maxInt(c_int) / 16 or w[1] * 16 != x[1] or w[2] < 1 or w[2] > std.math.maxInt(c_int) / 128 or (tiles != 1 and tiles != 4 and tiles != 8) or @mod(w[2], tiles) != 0 or limit == 0 or limit < -128 or limit > 128 or
        mlx.mlx_array_dtype(ig) != .float16 or mlx.mlx_array_dtype(iu) != .float16 or mlx.mlx_array_dtype(down) != .uint16 or
        (mlx.mlx_array_dtype(slots) != .uint32 and mlx.mlx_array_dtype(slots) != .int32)) return null;
    for ([_]mlx.mlx_array{ svhg, svhu, suhd }) |a|
        if (mlx.mlx_array_dtype(a) != .float16 or !std.mem.eql(c_int, &.{ w[0], x[1] }, mlx.getShape(a))) return null;
    const rate = try packedRate(w[3]);
    const encoded = encodeClampLimit(limit);
    const key = ClampedMiddleKey{ .input = x[1], .output = w[2] * 16, .slots = x[0], .n = rate.n, .limit = encoded, .tiles = tiles };
    const cfg = clamped_middle_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ x[0], key.output }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(w[2], tiles) * 128, x[0], 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        inline for (.{ .{ "IDIM", key.input }, .{ "ODIM", key.output }, .{ "NHW", @as(c_int, @intCast(rate.n)) }, .{ "CLAMP_LIMIT", encoded }, .{ "OTPT", tiles } }) |p|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, p[0], p[1]));
        clamped_middle_cfgs.put(key, c);
        break :blk c;
    };
    const k = try kernel_src.codebookKernel(&clamped_middle_kernels, policy_dec.effectiveForRate(rate), "sushi_trellis_clamped_middle_down", &.{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots" }, &.{"y"}, src_fused.CLAMPED_MIDDLE_DOWN_SOURCE);
    const outputs = try applyOuts(s, k, &.{ ig, iu, down, svhg, svhu, suhd, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(outputs);
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_vector_array_get(&result, outputs, 0));
    return result;
}

var lane_prep_cfgs: kernel_src.CfgCache(PairPrepKey, 8) = .{};

var lane_prep_sorted: ?mlx.mlx_fast_metal_kernel = null;

var lane_prep_unsorted: ?mlx.mlx_fast_metal_kernel = null;

var lane_pair_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};

var lane_pair_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

pub fn lanePairPrepare(s: mlx.mlx_stream, x: mlx.mlx_array, suhg: mlx.mlx_array, suhu: mlx.mlx_array, slots: mlx.mlx_array, order: ?mlx.mlx_array, in_dim: c_int, nslots: c_int, topk: c_int) anyerror!struct { mlx.mlx_array, mlx.mlx_array } {
    const key = PairPrepKey{ .in_dim = in_dim, .nslots = nslots, .topk = topk };
    const cfg = lane_prep_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, in_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        const blocks = @divExact(in_dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * blocks, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        lane_prep_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "x", "suhg", "suhu", "slots", "order" };
    const outs = [_][*:0]const u8{ "yg", "yu" };
    const kernel = if (order != null)
        try getNamedKernel(&lane_prep_sorted, "sushi_lane_prepare", &ins, &outs, src_fused.LANE_PREP_SOURCE, "")
    else
        try getNamedKernel(&lane_prep_unsorted, "sushi_lane_unsorted", ins[0..4], &outs, src_f16.metalReplaceFound(src_fused.LANE_PREP_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"), "");
    const ov = if (order) |sorted|
        try applyOuts(s, kernel, &.{ x, suhg, suhu, slots, sorted }, cfg, 2)
    else
        try applyOuts(s, kernel, &.{ x, suhg, suhu, slots }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&b, ov, 1));
    return .{ a, b };
}

pub fn lanePairCoop(s: mlx.mlx_stream, xg: mlx.mlx_array, xu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array) !?[2]mlx.mlx_array {
    return lanePairCoopWith(s, xg, xu, tg, tu, slots, false);
}

pub fn lanePairCoopWith(s: mlx.mlx_stream, xg: mlx.mlx_array, xu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, one_row: bool) anyerror!?[2]mlx.mlx_array {
    return lanePairCoopWithFor(s, xg, xu, tg, tu, slots, one_row, activeDecode());
}

pub fn lanePairCoopWithFor(s: mlx.mlx_stream, xg: mlx.mlx_array, xu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, one_row: bool, policy_dec: exl3.Decode) anyerror!?[2]mlx.mlx_array {
    const xs = mlx.getShape(xg);
    const ts = mlx.getShape(tg);
    const ss = mlx.getShape(slots);
    if (!mlx.streamIsGpu(s) or xs.len != 2 or ts.len != 4 or ss.len != 1 or
        !std.mem.eql(c_int, xs, mlx.getShape(xu)) or !std.mem.eql(c_int, ts, mlx.getShape(tu)) or
        xs[0] <= 0 or xs[1] <= 0 or ts[0] <= 0 or ts[1] <= 0 or ts[2] <= 0 or
        ts[1] > std.math.maxInt(c_int) / 16 or ts[2] > std.math.maxInt(c_int) / 128 or
        xs[0] != ss[0] or ts[1] * 16 != xs[1] or
        mlx.mlx_array_dtype(xg) != .float16 or mlx.mlx_array_dtype(xu) != .float16 or
        mlx.mlx_array_dtype(tg) != .uint16 or mlx.mlx_array_dtype(tu) != .uint16 or
        (mlx.mlx_array_dtype(slots) != .uint32 and mlx.mlx_array_dtype(slots) != .int32)) return null;
    if (one_row and !oneRowCoopServes(ts[1], ts[2])) return null;
    const rate = try packedRate(ts[3]);
    const output = ts[2] * 16;
    const key = IndexedKey{ .in_dim = xs[1], .out_dim = output, .topk = ss[0], .n = rate.n };
    const cache = if (one_row) &lane_pair_one_cfgs else &lane_pair_cfgs;
    const cfg = cache.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const shape = [_]c_int{ ss[0], output };
        for (0..2) |_| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &shape, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, ts[2] * (if (one_row) @as(c_int, 64) else 128), ss[0], 2));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", xs[1]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", output));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        cache.put(key, c);
        break :blk c;
    };
    const dec = policy_dec.effectiveForRate(rate);
    const kernel = if (one_row)
        try kernel_src.codebookKernel(&lane_pair_one_kernel, dec, "sushi_lane_pair_one", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, src_fused.ONE_ROW_PAIR_SOURCE)
    else
        try kernel_src.codebookKernel(&lane_pair_kernel, dec, "sushi_lane_pair", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, src_fused.LANE_PAIR_SOURCE);
    if (one_row) countOneRow(rate.n);
    const outputs = try applyOuts(s, kernel, &.{ xg, xu, tg, tu, slots }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(outputs);
    var result = [2]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (result) |value| {
        _ = mlx.mlx_array_free(value);
    };
    for (&result, 0..) |*value, i| try mlx.check(mlx.mlx_vector_array_get(value, outputs, i));
    return result;
}

// Kernels shared with the group-of-two expert path in coop_rows2.zig.
pub const Group2Support = struct {
    pub const Slots = kernel_src.KernelSlots;
    pub const empty = kernel_src.no_kernels;
    pub const prepare = pairPrepareFromTokens;
    pub const middle = midSwigluPrepWithLimit;
    pub const lane_middle = downLanePrepare;
    pub const lane_down = downLaneCoop;
    pub const fused_middle_down = clampedMiddleDownCoop;
    pub fn makeKernel(storage: *Slots, dec: exl3.Decode, name: [:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8) !mlx.mlx_fast_metal_kernel {
        return kernel_src.codebookKernel(storage, dec, name, ins, outs, source);
    }
};

/// NAX source and helpers shared by the GLM prefill grid permutation.
pub const PrefillGridSupport = struct {
    pub const prepare = pairPrepareFromTokens;
    pub const windows = clampedWindowTable;
    pub const middle = midSwigluPrepWithLimit;
    pub const finish = sorted_windows.finishSortedInverse;
    pub fn available(dec: exl3.Decode) bool {
        if (!gemmNaxOn()) return false;
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        _ = getGemmNaxKernel(dec) catch return false;
        return true;
    }
    pub fn makeKernel(kernel_source: [:0]const u8, dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        const alloc = arena.allocator();
        const header = try kernel_src.codebookHeader(alloc, dec, false, src_f16.GEMM_NAX_INCLUDES, src_f16.GEMM_NAX_FRAGS);
        const name = try kernel_src.codebookKernelName(alloc, dec, "sushi_prefill_grid_transpose", false);
        return buildNaxGemmKernel(kernel_source, header, name.ptr, mlx.gpuStream()) orelse error.MetalKernelCompileFailed;
    }
};

pub var lane_decode_dispatches: usize = 0;

/// The GLM lane kernels read through `trellis_lane`, whose words and shifts follow from n.
pub fn laneServesRate(n: c_int) bool {
    return n >= 0 and exl3.kFromPackedDim(@intCast(n)) != null;
}

fn laneClampedPair(s: mlx.mlx_stream, x: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, sg: mlx.mlx_array, su: mlx.mlx_array, slots: mlx.mlx_array, hidden: c_int, rows: c_int, topk: c_int, dec: exl3.Decode) !?[2]mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !dec.codebook.servesLaneFastPaths() or mlx.mlx_array_dtype(x) != .bfloat16 or rows < 1 or rows > 16 or hidden < 128 or @mod(hidden, 128) != 0) return null;
    const gs = mlx.getShape(tg);
    if (gs.len != 4 or !std.mem.eql(c_int, gs, mlx.getShape(tu)) or !laneServesRate(gs[3])) return null;
    const prepared = try lanePairPrepare(s, x, sg, su, slots, null, hidden, rows * topk, topk);
    defer _ = mlx.mlx_array_free(prepared[0]);
    defer _ = mlx.mlx_array_free(prepared[1]);
    const pair = (if (rows == 1) try lanePairCoopWithFor(s, prepared[0], prepared[1], tg, tu, slots, true, dec) else null) orelse try lanePairCoopWithFor(s, prepared[0], prepared[1], tg, tu, slots, false, dec);
    if (pair != null) lane_decode_dispatches += 1;
    return pair;
}

var down_lane_mid_cfgs: kernel_src.CfgCache(MidKey, 8) = .{};

var down_lane_mid_kernel: ?mlx.mlx_fast_metal_kernel = null;

var down_lane_coop_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};

var down_lane_coop_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

fn getDownLaneCoopKernel(dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
    return kernel_src.codebookKernel(&down_lane_coop_kernel, dec, "sushi_down_lane_coop", &.{ "x", "trellis", "slots" }, &.{"y"}, src_fused.DOWN_LANE_COOP_SOURCE);
}

pub fn downLanePrepare(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, limit: c_int) anyerror!mlx.mlx_array {
    const encoded = encodeClampLimit(limit);
    const key = MidKey{ .dim = dim, .nslots = nslots, .limit = encoded };
    const cfg = down_lane_mid_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        const blocks = @divExact(dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * blocks, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "CLAMP_LIMIT", encoded));
        down_lane_mid_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "ig", "iu", "svhg", "svhu", "suhd", "slots" };
    const outs = [_][*:0]const u8{"yd"};
    const kernel = try getNamedKernel(&down_lane_mid_kernel, "sushi_down_lane_prepare", &ins, &outs, src_fused.DOWN_LANE_MID_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ ig, iu, svhg, svhu, suhd, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}

var lane_pair_one_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};

var lane_pair_one_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

var down_one_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};

var down_one_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

/// Dispatches of the one-row kernels; a test seam, like the other engagement counters.
pub var one_row_coop_dispatches: usize = 0;

pub var one_row_coop_off: bool = false;
pub fn setGemmNaxFailed(v: bool) void {
    gemmNaxFailedPtr().* = v;
}
pub fn setGemmSimdmatForce(v: ?bool) void {
    gemm_simdmat_force = v;
}
pub fn groupedWidest() c_int {
    return grouped_widest;
}
pub fn setGroupedWidest(v: c_int) void {
    grouped_widest = v;
}
pub fn isOneRowCoopOff() bool {
    return one_row_coop_off;
}
pub fn setOneRowCoopOff(v: bool) void {
    one_row_coop_off = v;
}

var one_row_coop_logged: bool = false;

fn countOneRow(n: u32) void {
    one_row_coop_dispatches += 1;
    if (one_row_coop_logged) return;
    one_row_coop_logged = true;
    log.info("[trellis-decode] one-row coop GEMV engaged n{d}\n", .{n});
}

/// Whole H128 blocks give 8k-tile iterations; an even tile count gives the tile pairs.
pub fn oneRowCoopServes(in_tiles: c_int, out_tiles: c_int) bool {
    return policy.oneRowCoopServes(in_tiles, out_tiles, one_row_coop_off);
}

fn downLaneCoop(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, slots: mlx.mlx_array) !mlx.mlx_array {
    return downLaneCoopWith(s, x, trellis, slots, false);
}

pub fn downLaneCoopWith(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, slots: mlx.mlx_array, one_row: bool) anyerror!mlx.mlx_array {
    return downLaneCoopWithFor(s, x, trellis, slots, one_row, activeDecode());
}

pub fn downLaneCoopWithFor(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, slots: mlx.mlx_array, one_row: bool, policy_dec: exl3.Decode) anyerror!mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const tsh = mlx.getShape(trellis);
    const ssh = mlx.getShape(slots);
    if ((xsh.len != 1 and xsh.len != 2) or tsh.len != 4 or ssh.len != 1) return error.BadTrellisShape;
    const in_dim = xsh[xsh.len - 1];
    const out_dim = tsh[2] * 16;
    const out_tiles = tsh[2];
    const topk = ssh[0];
    const rate = try packedRate(tsh[3]);
    if (tsh[1] * 16 != in_dim) return error.BadTrellisShape;
    if (one_row and !oneRowCoopServes(tsh[1], tsh[2])) return error.BadTrellisShape;
    const key = IndexedKey{ .in_dim = in_dim, .out_dim = out_dim, .topk = topk, .n = rate.n };
    const cache = if (one_row) &down_one_cfgs else &down_lane_coop_cfgs;
    const cfg = cache.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const out_shape = [_]c_int{ topk, out_dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &out_shape, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, out_tiles * (if (one_row) @as(c_int, 64) else 128), topk, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        cache.put(key, c);
        break :blk c;
    };
    const inputs_arr = [_]mlx.mlx_array{ x, trellis, slots };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const dec = policy_dec.effectiveForRate(rate);
    const kernel = if (one_row)
        try kernel_src.codebookKernel(&down_one_kernel, dec, "sushi_down_one", &.{ "x", "trellis", "slots" }, &.{"y"}, src_fused.ONE_ROW_COOP_SOURCE)
    else
        try getDownLaneCoopKernel(dec);
    if (one_row) countOneRow(rate.n);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}
