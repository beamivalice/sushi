const std = @import("std");
const mlx = @import("mlx_host").mlx;
const host_side = @import("host_side.zig");
const device = @import("device.zig");
const policy = @import("policy.zig");
const log = @import("mlx_host").log;
const io_util = @import("mlx_host").io_util;
const exl3 = @import("expert_exl3.zig");
const codebook_tables = @import("codebook_tables.zig");
const kernel_src = @import("kernel_source.zig");
const project_rows = @import("project_rows.zig");
const sorted_windows = @import("sorted_windows.zig");

var stage_profile_env: ?bool = null;
var pair_splits_force: ?u32 = null;
var swiglu_maxabs_env: ?bool = null;
var swiglu_maxabs_dumped: u32 = 0;

fn diagEnvValueOn(raw: ?[*:0]const u8) bool {
    const v = raw orelse return false;
    return v[0] != 0 and v[0] != '0';
}

/// Maximum `2 * (IDIM / NSPLIT)` half-elements held by `PAIR_GEMV_SOURCE`'s FC-folded
/// `threadgroup half prepared[7680]` buffer (`metallib_exl3.tg_caps.pair_prepared`).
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
var funnel_off_for_test: bool = false;

pub fn funnelOff() bool {
    return funnel_off_for_test;
}

/// Every prefill reader below K4 reads its weights through funnels whose shifts follow
/// from n; K4 keeps its own packed prefill branch, the same reads at a word-aligned rate.
fn funnelReads(n: u32) bool {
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
const DECODE_GROUP_MEMBERS: c_int = policy.DECODE_GROUP_MEMBERS;
/// The grouped kernels find an expert's slots with one ballot per 32 slots.
pub const DECODE_GROUP_MAX_SLOTS: c_int = policy.DECODE_GROUP_MAX_SLOTS;
/// Member capacities a grouped kernel is built for; a wider one also runs one output tile per threadgroup.
pub const GROUP_BUCKETS = policy.GROUP_BUCKETS;
/// Routes a multi-row block through the single-slot kernels: the grouped kernels' byte reference.
var grouped_off_for_test: bool = false;
/// Overrides the grouping a multi-row block asks for (0 = ungrouped): the tests' and the grouping ubench's arm switch.
var group_force: ?c_int = null;
/// Makes the grouped pair prepare its inputs in-kernel instead of reading `pairPrepare`'s plane.
var pair_selfprep_for_test: bool = false;
/// The widest member capacity any grouped dispatch has asked for since a test last cleared it.
pub var grouped_widest: c_int = 0;

pub fn addGroup(cfg: mlx.mlx_fast_metal_kernel_config, group: c_int, nslots: c_int) !void {
    if (group == 0) return;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GROUP", group));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSLOTS", nslots));
}

pub fn logGroupedEngaged(group: c_int) void {
    if (group == 0) return;
    grouped_widest = @max(grouped_widest, group);
    if (grouped_engaged) return;
    grouped_engaged = true;
    log.info("[exl3-decode] expert-grouped rows engaged group={d}\n", .{group});
}

const GroupedSlots = [GROUP_BUCKETS.len]kernel_src.KernelSlots;

/// A bucket wider than a pair keeps its members' accumulators in registers: one output tile per threadgroup.
pub fn groupedLayout(layout: GemvLayout, group: c_int) GemvLayout {
    return policy.groupedLayout(layout, group);
}

fn groupedKernel(slots: *GroupedSlots, comptime base: [:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, comptime source: fn (comptime u32) [:0]const u8, group: c_int) !mlx.mlx_fast_metal_kernel {
    inline for (GROUP_BUCKETS, 0..) |bucket, i| {
        if (group == bucket) return kernel_src.codebookKernel(&slots[i], base ++ std.fmt.comptimePrint("_g{d}", .{bucket}), ins, outs, comptime source(@intCast(bucket)));
    }
    return error.BadExl3Group;
}

fn stageProfileOn() bool {
    if (stage_profile_env) |v| return v;
    const v = diagEnvValueOn(std.c.getenv("SUSHI_EXL3_STAGE_PROFILE"));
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
    stagePrint("[exl3-stage] {s} {d:.3} ms\n", .{ name, @as(f64, @floatFromInt(ns)) / 1e6 });
    log.info("[exl3-stage] {s} {d:.3} ms\n", .{ name, @as(f64, @floatFromInt(ns)) / 1e6 });
}

fn swigluMaxabsOn() bool {
    if (swiglu_maxabs_env) |v| return v;
    const v = diagEnvValueOn(std.c.getenv("SUSHI_EXL3_SWIGLU_MAXABS"));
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
    log.info("[exl3-maxabs] {s} {d:.6}\n", .{ name, v });
}

pub const DECODE_ROWS_MAX: usize = policy.DECODE_ROWS_MAX;

/// The trellis rate a packed last dim carries: n halfwords per 256-weight tile,
/// K = n/16. Every kernel keys on n, never on an integer K.
pub fn packedRate(last: c_int) !exl3.Rate {
    if (last < 0) return error.BadExl3Shape;
    return exl3.kFromPackedDim(@intCast(last)) orelse error.BadExl3Shape;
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
    const v = diagEnvValueOn(std.c.getenv("SUSHI_EXL3_UNION_HIST"));
    union_hist_env = v;
    return v;
}

pub fn dumpUnionHist(slots_u: mlx.mlx_array, S: usize, K: usize) !void {
    if (!unionHistOn()) return;
    if (S < 2 or K == 0) return;
    // The caller swallows this error, so the latch this eval may raise is ours
    // to drop: left standing it becomes the next decode tick's `MlxFailure`.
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
    log.info("[exl3-union] S={d} K={d} assignments={d} unique={d} shared={d} max_mult={d}\n", .{ S, K, n, unique, shared, max_m });
    if (S <= DECODE_ROWS_MAX) return;
    // A prefill layer's per-expert row counts, the input `SUSHI_EXL3_GEMM_COUNTS` replays.
    var buf: [UNION_EXPERTS * 6]u8 = undefined;
    var used: usize = 0;
    for (counts) |c| used += (std.fmt.bufPrint(buf[used..], "{d},", .{c}) catch break).len;
    log.info("[exl3-counts] {s}\n", .{buf[0..used]});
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

pub const GEMM_SORTED_SOURCE: [:0]const u8 =
    \\threadgroup float partial[2 * 256];
    \\uint ot = uint(threadgroup_position_in_grid.x);
    \\uint win = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN)) return;
    \\const uint pg = sg >> 1u;
    \\const uint th = sg & 1u;
    \\const uint first = th * 128u + lane * 4u;
    \\uint pos[4];
    \\uint irow[4];
    \\for (uint s = 0u; s < 4u; s++) {
    \\  const uint src = first + s;
    \\  const uint ln = src >> 3u;
    \\  const uint sl = src & 7u;
    \\  const uint prow = (ln & 3u) * 2u;
    \\  const uint col0 = ln >> 2u;
    \\  uint p;
    \\  switch (sl) {
    \\    case 0u: p = prow * 16u + col0; break;
    \\    case 1u: p = (prow + 1u) * 16u + col0; break;
    \\    case 2u: p = (prow + 8u) * 16u + col0; break;
    \\    case 3u: p = (prow + 9u) * 16u + col0; break;
    \\    case 4u: p = prow * 16u + col0 + 8u; break;
    \\    case 5u: p = (prow + 1u) * 16u + col0 + 8u; break;
    \\    case 6u: p = (prow + 8u) * 16u + col0 + 8u; break;
    \\    default: p = (prow + 9u) * 16u + col0 + 8u; break;
    \\  }
    \\  pos[s] = p;
    \\  irow[s] = p >> 4u;
    \\}
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\const uint run0 = row;
    \\const uint eid = uint(eids[row]);
    \\uint run_end = row + 1u;
    \\while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\const uint nlive = run_end - row;
    \\float4 acc[8][4];
    \\for (uint g = 0u; g < 8u; g++) {
    \\  acc[g][0] = float4(0.0f);
    \\  acc[g][1] = float4(0.0f);
    \\  acc[g][2] = float4(0.0f);
    \\  acc[g][3] = float4(0.0f);
    \\}
    \\  for (uint tk = pg; tk < IT; tk += 2u) {
    \\    const device uint* words = (const device uint*)(trellis + ((((size_t)eid * (size_t)IT + tk) * (size_t)OT + ot) * PACKED_HW));
    \\    const exl3_win wlo_v = exl3_pair_window(first, N);
    \\    const exl3_win whi_v = exl3_pair_window(first + 2u, N);
    \\    const ulong m0 = ((ulong)words[wlo_v.i0] << 32) | (ulong)words[wlo_v.i1];
    \\    const uint f0 = uint(m0 >> wlo_v.sh);
    \\    const ulong m1 = ((ulong)words[whi_v.i0] << 32) | (ulong)words[whi_v.i1];
    \\    const uint f1 = uint(m1 >> whi_v.sh);
    \\    const uint2 lo = uint2((f0 >> wlo_v.fresh) & 0xffffu, f0 & 0xffffu);
    \\    const uint2 hi = uint2((f1 >> whi_v.fresh) & 0xffffu, f1 & 0xffffu);
    \\    const float2 wlo = exl3_decode2(lo);
    \\    const float2 whi = exl3_decode2(hi);
    \\    const float4 wt = float4(wlo.x, wlo.y, whi.x, whi.y);
    \\    const uint ib = tk * TILE;
    \\    for (uint g = 0u; g < 8u; g++) {
    \\      if (g * 4u >= nlive) break;
    \\      const uint base_r = run0 + g * 4u;
    \\      for (uint s = 0u; s < 4u; s++) {
    \\        const size_t col = (size_t)(ib + irow[s]);
    \\        float4 a = float4(0.0f);
    \\        a.x = float(x[(size_t)base_r * (size_t)(IDIM) + col]);
    \\        if (g * 4u + 1u < nlive) a.y = float(x[(size_t)(base_r + 1u) * (size_t)(IDIM) + col]);
    \\        if (g * 4u + 2u < nlive) a.z = float(x[(size_t)(base_r + 2u) * (size_t)(IDIM) + col]);
    \\        if (g * 4u + 3u < nlive) a.w = float(x[(size_t)(base_r + 3u) * (size_t)(IDIM) + col]);
    \\        acc[g][s] = fma(a, float4(wt[s]), acc[g][s]);
    \\      }
    \\    }
    \\  }
    \\  for (uint g = 0u; g < 8u; g++) {
    \\    for (uint r = 0u; r < 4u; r++) {
    \\      const uint rr = g * 4u + r;
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      for (uint s = 0u; s < 4u; s++) {
    \\        partial[pg * 256u + pos[s]] = acc[g][s][r];
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\      if (lid < 16u && rr < nlive) {
    \\        float sum = 0.0f;
    \\        for (uint pr = 0u; pr < 16u; pr++) {
    \\          const uint p = pr * 16u + lid;
    \\          sum += partial[p] + partial[256u + p];
    \\        }
    \\        y[(size_t)(run0 + rr) * (size_t)(ODIM) + ot * TILE + lid] = half(exl3_out(sum));
    \\      }
    \\    }
    \\  }
    \\  row = run_end;
    \\}
;
/// The simdgroup-matrix body's 8x8 fragment readers. A lane at fragment coordinate (fm, fn)
/// owns tile slot group g = 4*fm + fn/2: its pair j, slots (8g+2j, 8g+2j+1), is W^T block
/// (n half j>>1, k half j&1) at (fm, fn) and (fm, fn+1).
pub const GEMM_SIMDMAT_FRAGS: [:0]const u8 =
    \\#define SMAT_UNROLL _Pragma("clang loop unroll(full)")
    \\__attribute__((always_inline)) static inline uint smat_funnel(uint late, uint early, uint s) {
    \\  return uint(((ulong(early) << 32u) | ulong(late)) >> s);
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 smat_pairh(uint2 cw) {
    \\  if constexpr (Scaled) return exl3_pairh(cw & uint2(0xffffu));
    \\  else return exl3_mma_pairh(cw & uint2(0xffffu));
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 smat_pair(uint f, uint s0, uint s1) {
    \\  return smat_pairh<N, Scaled>(uint2(f >> s0, f >> s1));
    \\}
    \\// The group's weights 0..L come from one 32-bit funnel ending at weight L, the rest from
    \\// one ending at weight 7: L is the widest split whose first codeword still fits.
    \\static inline constexpr uint smat_split(uint N) {
    \\  return exl3_end(N, 7u) - exl3_end(N, 0u) <= 16u ? 7u : exl3_end(N, 5u) - exl3_end(N, 0u) <= 16u ? 5u : 3u;
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline void smat_group(const device uint *words, uint g, thread half2 *p) {
    \\  if constexpr (EXL3_LANE_FIRST == 1u) {
    \\    if constexpr (N == 64u) {
    \\      const uint curr = words[g];
    \\      const uint prev = words[(g + 31u) & 31u];
    \\      p[0] = smat_pairh<N, Scaled>(uint2(0u, (prev << 8u) | (curr >> 24u)));
    \\      p[1] = smat_pairh<N, Scaled>(uint2(0u, curr >> 16u));
    \\      p[2] = smat_pairh<N, Scaled>(uint2(0u, curr >> 8u));
    \\      p[3] = smat_pairh<N, Scaled>(uint2(0u, curr));
    \\    } else if constexpr (N <= 42u) {
    \\      constexpr uint W = N / 2u;
    \\      const uint lo = uint(exl3_window(words, W * g + W, W, false));
    \\      p[0] = smat_pair<N, Scaled>(lo, 0u, W - exl3_end(N, 1u));
    \\      p[1] = smat_pair<N, Scaled>(lo, 0u, W - exl3_end(N, 3u));
    \\      p[2] = smat_pair<N, Scaled>(lo, 0u, W - exl3_end(N, 5u));
    \\      p[3] = smat_pair<N, Scaled>(lo, 0u, 0u);
    \\    } else {
    \\      constexpr uint W = N / 2u;
    \\      constexpr uint E = exl3_end(N, 5u);
    \\      const uint lo = uint(exl3_window(words, W * g + E, W, false));
    \\      const uint hi = uint(exl3_window(words, W * g + W, W, false));
    \\      p[0] = smat_pair<N, Scaled>(lo, 0u, E - exl3_end(N, 1u));
    \\      p[1] = smat_pair<N, Scaled>(lo, 0u, E - exl3_end(N, 3u));
    \\      p[2] = smat_pair<N, Scaled>(lo, 0u, 0u);
    \\      p[3] = smat_pair<N, Scaled>(hi, 0u, 0u);
    \\    }
    \\    return;
    \\  }
    \\  if constexpr (N == 64u) {
    \\    const uint cur = words[g];
    \\    const uint prev = words[(g + 31u) & 31u];
    \\    const uint hi = (cur >> 16u) | (prev << 16u);
    \\    p[0] = smat_pair<N, Scaled>(hi, 12u, 8u);
    \\    p[1] = smat_pair<N, Scaled>(hi, 4u, 0u);
    \\    p[2] = smat_pair<N, Scaled>(cur, 12u, 8u);
    \\    p[3] = smat_pair<N, Scaled>(cur, 4u, 0u);
    \\  } else if constexpr (exl3_end(N, 3u) - exl3_end(N, 0u) > 16u || N / 2u - exl3_end(N, 4u) > 16u) {
    \\    constexpr uint W = N / 2u;
    \\    const uint end = W * g + W;
    \\    const uint last = (end - 1u) >> 5u;
    \\    const uint prev = last == 0u ? W - 1u : last - 1u;
    \\    const uint third = prev == 0u ? W - 1u : prev - 1u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint a = words[last], b = words[prev], c = words[third];
    \\    const uint w0 = smat_funnel(a, b, s);
    \\    const uint w1 = smat_funnel(b, c, s);
    \\    if constexpr (exl3_lane_sh(N, 0u) + 16u <= 64u) {
    \\      const ulong bits = as_type<ulong>(uint2(w0, w1));
    \\      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\        p[j] = smat_pairh<N, Scaled>(uint2(uint(bits >> exl3_lane_sh(N, 2u * j)), uint(bits >> exl3_lane_sh(N, 2u * j + 1u))));
    \\      }
    \\    } else {
    \\      constexpr uint low = W & (0u - W);
    \\      constexpr bool need4 = exl3_lane_sh(N, 0u) + 16u > 64u + (low < 32u ? low : 32u);
    \\      const uint w2 = need4 ? smat_funnel(c, words[third == 0u ? W - 1u : third - 1u], s) : (c >> s);
    \\      const ulong b0 = as_type<ulong>(uint2(w0, w1));
    \\      const ulong b1 = as_type<ulong>(uint2(w1, w2));
    \\      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) {
    \\        const uint sh0 = exl3_lane_sh(N, 2u * j);
    \\        const uint sh1 = exl3_lane_sh(N, 2u * j + 1u);
    \\        const uint c0 = sh0 <= 48u ? uint(b0 >> sh0) : uint(b1 >> (sh0 - 32u));
    \\        const uint c1 = sh1 <= 48u ? uint(b0 >> sh1) : uint(b1 >> (sh1 - 32u));
    \\        p[j] = smat_pairh<N, Scaled>(uint2(c0, c1));
    \\      }
    \\    }
    \\  } else {
    \\    constexpr uint W = N / 2u;
    \\    constexpr uint L = smat_split(N);
    \\    const uint lo = uint(exl3_window(words, W * g + exl3_end(N, L), W, false));
    \\    const uint hi = (L < 7u) ? uint(exl3_window(words, W * g + W, W, false)) : 0u;
    \\    constexpr uint E = exl3_end(N, L);
    \\    p[0] = smat_pair<N, Scaled>(lo, E - exl3_end(N, 0u), E - exl3_end(N, 1u));
    \\    p[1] = smat_pair<N, Scaled>(lo, E - exl3_end(N, 2u), E - exl3_end(N, 3u));
    \\    p[2] = L >= 5u ? smat_pair<N, Scaled>(lo, E - exl3_end(N, 4u), E - exl3_end(N, 5u)) : smat_pair<N, Scaled>(hi, W - exl3_end(N, 4u), W - exl3_end(N, 5u));
    \\    p[3] = L == 7u ? smat_pair<N, Scaled>(lo, E - exl3_end(N, 6u), 0u) : smat_pair<N, Scaled>(hi, W - exl3_end(N, 6u), 0u);
    \\  }
    \\}
;
/// A data-dependent block count spills the accumulators, so use compile-time WIN.
/// Short runs repeat their last row; padded rows are never stored.
pub const GEMM_SIMDMAT_SOURCE: [:0]const u8 =
    \\uint win = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\ushort lane = ushort(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN)) return;
    \\const uint col0 = uint(threadgroup_position_in_grid.x) * 128u + sg * 32u;
    \\const ushort qid = lane >> 2;
    \\const ushort fm = (qid & 4) + ((lane >> 1) & 3);
    \\const ushort fn = (qid & 2) * 2 + (lane & 1) * 2;
    \\const uint g = uint(fm) * 4u + uint(fn >> 1);
    \\constexpr uint MB = (uint(WIN) + 7u) / 8u;
    \\#define SMAT_RUN(MB_R) do { \
    \\  const uint fn_off = uint(fn) * uint(IDIM); \
    \\  const uint r0_last = min(((MB_R) - 1u) * 8u + uint(fn), nlive - 1u) * uint(IDIM); \
    \\  const uint r1_last = min(((MB_R) - 1u) * 8u + uint(fn) + 1u, nlive - 1u) * uint(IDIM); \
    \\  simdgroup_matrix<float, 8, 8> acc[4][(MB_R)]; \
    \\  SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) { \
    \\    SMAT_UNROLL for (uint mb = 0u; mb < (MB_R); mb++) acc[nb][mb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \
    \\  } \
    \\  for (uint tk = 0u; tk < IT; tk++) { \
    \\    const device half *xb = xrun + tk * TILE; \
    \\    simdgroup_matrix<half, 8, 8> b[2][(MB_R)]; \
    \\    SMAT_UNROLL for (uint mb = 0u; mb < (MB_R); mb++) { \
    \\      const uint r0 = (mb + 1u < (MB_R)) ? (fn_off + (mb * 8u) * uint(IDIM)) : r0_last; \
    \\      const uint r1 = (mb + 1u < (MB_R)) ? (r0 + uint(IDIM)) : r1_last; \
    \\      b[0][mb].thread_elements()[0] = xb[r0]; \
    \\      b[0][mb].thread_elements()[1] = xb[r1]; \
    \\      b[1][mb].thread_elements()[0] = xb[r0 + 8u]; \
    \\      b[1][mb].thread_elements()[1] = xb[r1 + 8u]; \
    \\    } \
    \\    const device uint *words = tiles + (size_t)tk * (size_t)OT * (size_t)PACKED_W; \
    \\    simdgroup_matrix<half, 8, 8> a[4][2]; \
    \\    SMAT_UNROLL for (uint t = 0u; t < 2u; t++) { \
    \\      half2 p[4]; \
    \\      smat_group<N>(words + t * PACKED_W, g, p); \
    \\      SMAT_UNROLL for (uint j = 0u; j < 4u; j++) { \
    \\        a[2u * t + (j >> 1u)][j & 1u].thread_elements()[0] = p[j].x; \
    \\        a[2u * t + (j >> 1u)][j & 1u].thread_elements()[1] = p[j].y; \
    \\      } \
    \\    } \
    \\    SMAT_UNROLL for (uint mb = 0u; mb < (MB_R); mb++) { \
    \\      SMAT_UNROLL for (uint kb = 0u; kb < 2u; kb++) { \
    \\        SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) simdgroup_multiply_accumulate(acc[nb][mb], a[nb][kb], b[kb][mb], acc[nb][mb]); \
    \\      } \
    \\    } \
    \\  } \
    \\  SMAT_UNROLL for (uint nb = 0u; nb < 4u; nb++) { \
    \\    const size_t oc = (size_t)(col0 + nb * 8u + uint(fm)); \
    \\    SMAT_UNROLL for (uint mb = 0u; mb < (MB_R); mb++) { \
    \\      const uint m = mb * 8u + uint(fn); \
    \\      if (m < nlive) y[(size_t)(run0 + m) * (size_t)(ODIM) + oc] = half(exl3_out(acc[nb][mb].thread_elements()[0])); \
    \\      if (m + 1u < nlive) y[(size_t)(run0 + m + 1u) * (size_t)(ODIM) + oc] = half(exl3_out(acc[nb][mb].thread_elements()[1])); \
    \\    } \
    \\  } \
    \\} while (0)
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\const uint run0 = row;
    \\const uint eid = uint(eids[row]);
    \\uint run_end = row + 1u;
    \\while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\const uint nlive = run_end - row;
    \\const device half *xrun = x + (size_t)run0 * (size_t)(IDIM) + uint(fm);
    \\const device uint *tiles = (const device uint *)(trellis + (size_t)eid * (size_t)IT * (size_t)OT * (size_t)N) + (col0 / TILE) * PACKED_W;
    \\if constexpr (MB <= 2u) {
    \\  if (nlive <= 8u) { SMAT_RUN(1u); } else { SMAT_RUN(2u); }
    \\} else {
    \\  switch ((nlive - 1u) >> 3u) {
    \\    case 0u: SMAT_RUN(1u); break;
    \\    case 1u: SMAT_RUN(2u); break;
    \\    case 2u: SMAT_RUN(3u); break;
    \\    default: SMAT_RUN(4u); break;
    \\  }
    \\}
    \\row = run_end;
    \\}
    \\#undef SMAT_RUN
;
pub const GEMM_NAX_INCLUDES: [:0]const u8 =
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\
;
pub const GEMM_NAX_FRAGS: [:0]const u8 =
    \\using nfrag = vec<half, 8>;
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 nax_pairh(uint2 cw) {
    \\  if constexpr (Scaled) return exl3_pairh(cw & uint2(0xffffu));
    \\  else return exl3_mma_pairh(cw & uint2(0xffffu));
    \\}
    \\__attribute__((always_inline)) static inline uint nax_funnel(uint late, uint early, uint s) { return uint(((ulong(early) << 32u) | ulong(late)) >> s); }
    \\template<bool Scaled = false>
    \\__attribute__((always_inline)) static inline nfrag nax_wfrag(const device uint *words, uint lane) {
    \\  constexpr uint N = 64u;
    \\  const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
    \\  const uint2 current = *(const device uint2 *)(words + source0);
    \\  const uint previous = words[(source0 + 31u) & 31u];
    \\  const uint slot = ((lane >> 3u) & 1u) * 2u;
    \\  const uint hi0 = (current.x >> 16u) | (previous << 16u);
    \\  const uint hi1 = (current.y >> 16u) | (current.x << 16u);
    \\  const uint sh = 12u - slot * 4u;
    \\  const half2 p00 = nax_pairh<N, Scaled>(uint2(hi0 >> sh, hi0 >> (sh - 4u)));
    \\  const half2 p01 = nax_pairh<N, Scaled>(uint2(hi1 >> sh, hi1 >> (sh - 4u)));
    \\  const half2 p10 = nax_pairh<N, Scaled>(uint2(current.x >> sh, current.x >> (sh - 4u)));
    \\  const half2 p11 = nax_pairh<N, Scaled>(uint2(current.y >> sh, current.y >> (sh - 4u)));
    \\  return nfrag(p00.x, p00.y, p01.x, p01.y, p10.x, p10.y, p11.x, p11.y);
    \\}
    \\// A lane's weights are 16m + 2b + {0, 1, 4, 5} and the same + 8: one funnel per quad, ending at
    \\// its last weight. 16 weights span N whole bits, so the shifts depend on b alone.
    \\static inline constexpr uint nax_end(uint N, uint b, uint j) { return ((2u * b + j + 1u) * N) >> 4u; }
    \\__attribute__((always_inline)) static inline uint nax_sh(uint N, uint b, uint j) {
    \\  const uint s0 = nax_end(N, 0u, 5u) - nax_end(N, 0u, j);
    \\  return s0 + b * (nax_end(N, 1u, 5u) - nax_end(N, 1u, j) - s0);
    \\}
    \\template<uint N, bool Scaled = false, typename F>
    \\__attribute__((always_inline)) static inline nfrag nax_quads(F lo, F hi, uint s0, uint s1, uint s4) {
    \\  const half2 p0 = nax_pairh<N, Scaled>(uint2(uint(lo >> s0), uint(lo >> s1)));
    \\  const half2 p1 = nax_pairh<N, Scaled>(uint2(uint(lo >> s4), uint(lo)));
    \\  const half2 p2 = nax_pairh<N, Scaled>(uint2(uint(hi >> s0), uint(hi >> s1)));
    \\  const half2 p3 = nax_pairh<N, Scaled>(uint2(uint(hi >> s4), uint(hi)));
    \\  return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline half2 nax_k5_pair(uint bits) {
    \\  return nax_pairh<N, Scaled>(uint2(bits >> 5u, bits));
    \\}
    \\// A K5 lane's four codeword pairs lie in four adjacent words, funneled once at the lane's offset;
    \\// word 0's predecessor is the tile's last word, as the trellis wraps.
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline nfrag nax_k5_frag(const device uint *words, uint lane) {
    \\  const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\  const uint word = (5u * group) >> 1u;
    \\  const uint shift = 26u - 16u * (group & 1u) - 10u * ((lane >> 3u) & 1u);
    \\  const uint prev = words[word == 0u ? N / 2u - 1u : word - 1u];
    \\  const uint x = words[word], y = words[word + 1u], z = words[word + 2u];
    \\  const uint a = nax_funnel(x, prev, shift);
    \\  const uint b = nax_funnel(y, x, shift);
    \\  const uint c = nax_funnel(z, y, shift);
    \\  const half2 p0 = nax_k5_pair<N, Scaled>(nax_funnel(b, a, 28u));
    \\  const half2 p1 = nax_k5_pair<N, Scaled>(b >> 8u);
    \\  const half2 p2 = nax_k5_pair<N, Scaled>(nax_funnel(c, b, 20u));
    \\  const half2 p3 = nax_k5_pair<N, Scaled>(c);
    \\  return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\}
    \\template<uint N, bool Scaled = false>
    \\__attribute__((always_inline)) static inline nfrag nax_wfrag_k(const device uint *words, uint lane) {
    \\  // Every PAIR1 rate (n = 24..64): direct L1 loads + 2 parallel funnels for n = 26..62 (N != 32),
    \\  // or aligned uint2 + previous word with pure 32-bit funnels at K4.
    \\  if constexpr (EXL3_LANE_FIRST == 1u && N >= 24u && N <= 64u) {
    \\    if constexpr (N == 64u) {
    \\      const uint source0 = (lane & 16u) + ((lane & 7u) << 1u);
    \\      const uint2 current = *(const device uint2 *)(words + source0);
    \\      const uint previous = words[(source0 + 31u) & 31u];
    \\      const uint s = 8u - (((lane >> 3u) & 1u) << 3u);
    \\      return nax_quads<64u, Scaled>(nax_funnel(current.x, previous, s), nax_funnel(current.y, current.x, s), 0u, 16u, 0u);
    \\    } else if constexpr (N == 32u) {
    \\      const uint b = (lane >> 3u) & 1u;
    \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\      const uint a = words[group];
    \\      const uint pw = words[(group + 15u) & 15u];
    \\      const uint s = 4u - (b << 2u);
    \\      return nax_quads<32u, Scaled>(nax_funnel(a, pw, s + 16u), nax_funnel(a, pw, s), 0u, 8u, 0u);
    \\    } else {
    \\      constexpr uint W = N / 2u;
    \\      const uint b = (lane >> 3u) & 1u;
    \\      const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\      const uint end = group * N + W + nax_end(N, 0u, 5u) + b * (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u));
    \\      const uint last = (end - 1u) >> 5u;
    \\      const uint s = (0u - end) & 31u;
    \\      const uint d = nax_sh(N, b, 1u);
    \\      if constexpr (N == 24u) {
    \\        const uint pw = words[last == 0u ? W - 1u : last - 1u];
    \\        const uint lo = nax_funnel(words[last], pw, s);
    \\        return nax_quads<N, Scaled>(nax_funnel(lo, pw >> s, W), lo, 0u, d, 0u);
    \\      } else {
    \\        const uint prev_i = (N >= 38u) ? (last - 1u) : (last == 0u ? W - 1u : last - 1u);
    \\        const uint w_last = words[last];
    \\        const uint pw = words[prev_i];
    \\        const uint p2 = words[prev_i == 0u ? W - 1u : prev_i - 1u];
    \\        const uint lo = nax_funnel(w_last, pw, s);
    \\        const bool small = (s + W) < 32u;
    \\        const uint hi_w = nax_funnel(small ? w_last : pw, small ? pw : p2, (s + W) & 31u);
    \\        return nax_quads<N, Scaled>(hi_w, lo, 0u, d, 0u);
    \\      }
    \\    }
    \\  }
    \\  if constexpr (N == 32u) {
    \\    const uint group = ((lane & 16u) >> 1u) + (lane & 7u);
    \\    const uint cur = words[group];
    \\    const uint prev = words[(group + 15u) & 15u];
    \\    const uint s = ((lane >> 3u) & 1u) ? 0u : 4u;
    \\    const uint lo = cur >> s;
    \\    const uint hi = ((cur >> 16u) | (prev << 16u)) >> s;
    \\    const half2 p0 = nax_pairh<N, Scaled>(uint2(hi >> 10u, hi >> 8u));
    \\    const half2 p1 = nax_pairh<N, Scaled>(uint2(hi >> 2u, hi));
    \\    const half2 p2 = nax_pairh<N, Scaled>(uint2(lo >> 10u, lo >> 8u));
    \\    const half2 p3 = nax_pairh<N, Scaled>(uint2(lo >> 2u, lo));
    \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\  }
    \\  if constexpr (N == 64u) return nax_wfrag<Scaled>(words, lane);
    \\  if constexpr (N == 80u) return nax_k5_frag<N, Scaled>(words, lane);
    \\  if constexpr (N == 96u) {
    \\    constexpr uint W = 48u;
    \\    const uint b = (lane >> 3u) & 1u;
    \\    const uint end = 8u * N * (lane >> 4u) + N * (lane & 7u) + (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u)) * b + nax_end(N, 0u, 5u);
    \\    const uint l = (end - 1u) >> 5u;
    \\    const uint s = (0u - end) & 31u;
    \\    const uint sp = (s + 16u) & 31u;
    \\    const uint wm = words[l == 1u ? W - 1u : l - 2u];
    \\    const uint w0 = words[l - 1u];
    \\    const uint w1 = words[l];
    \\    const uint w2 = words[l + 1u];
    \\    const uint2 lo = uint2(nax_funnel(w1, w0, s), nax_funnel(w0, wm, sp));
    \\    const uint2 hi = uint2(nax_funnel(w2, w1, sp), nax_funnel(w2, w1, s));
    \\    const half2 p0 = nax_pairh<N, Scaled>(uint2(lo.y >> 14u, lo.y >> 8u));
    \\    const half2 p1 = nax_pairh<N, Scaled>(uint2(lo.x >> 6u, lo.x));
    \\    const half2 p2 = nax_pairh<N, Scaled>(uint2(hi.y >> 14u, hi.y >> 8u));
    \\    const half2 p3 = nax_pairh<N, Scaled>(uint2(hi.x >> 6u, hi.x));
    \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\  }
    \\  if constexpr (N == 128u) {
    \\    const uint wbase = (((lane & 16u) >> 1u) + (lane & 7u)) << 2u;
    \\    const uint4 v = *(const device uint4 *)(words + wbase);
    \\    const uint prev = words[(wbase + 63u) & 63u];
    \\    const uint s = ((lane >> 3u) & 1u) ? 0u : 16u;
    \\    const uint u0 = nax_funnel(v.x, prev, s);
    \\    const uint u1 = nax_funnel(v.y, v.x, s);
    \\    const uint u2 = nax_funnel(v.z, v.y, s);
    \\    const uint u3 = nax_funnel(v.w, v.z, s);
    \\    const half2 p0 = nax_pairh<N, Scaled>(uint2(u0 >> 8u, u0));
    \\    const half2 p1 = nax_pairh<N, Scaled>(uint2(u1 >> 8u, u1));
    \\    const half2 p2 = nax_pairh<N, Scaled>(uint2(u2 >> 8u, u2));
    \\    const half2 p3 = nax_pairh<N, Scaled>(uint2(u3 >> 8u, u3));
    \\    return nfrag(p0.x, p0.y, p2.x, p2.y, p1.x, p1.y, p3.x, p3.y);
    \\  }
    \\  constexpr uint W = N / 2u;
    \\  const uint b = (lane >> 3u) & 1u;
    \\  const uint end_lo = 8u * N * (lane >> 4u) + N * (lane & 7u) + (nax_end(N, 1u, 5u) - nax_end(N, 0u, 5u)) * b + nax_end(N, 0u, 5u);
    \\  const uint end_hi = end_lo + W;
    \\  const uint l = (end_hi - 1u) >> 5u;
    \\  const uint s = (0u - end_hi) & 31u;
    \\  const uint s0 = nax_sh(N, b, 0u);
    \\  const uint s1 = nax_sh(N, b, 1u);
    \\  const uint s4 = nax_sh(N, b, 4u);
    \\  if constexpr (N <= 58u) {
    \\    // 3 adjacent words + 2 hardware funnels hold all 64 bits (W + s0 + 16 <= 64 for N <= 58).
    \\    const uint p1 = l == 0u ? W - 1u : l - 1u;
    \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    \\    const uint w2 = words[l], w1 = words[p1], w0 = words[p0];
    \\    const ulong bits = as_type<ulong>(uint2(nax_funnel(w2, w1, s), nax_funnel(w1, w0, s)));
    \\    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(bits >> (W + s0)), uint(bits >> (W + s1))));
    \\    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(bits >> (W + s4)), uint(bits >> W)));
    \\    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(bits >> s0), uint(bits >> s1)));
    \\    const half2 hp3 = nax_pairh<N, Scaled>(uint2(uint(bits >> s4), uint(bits)));
    \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
    \\  } else if constexpr (N <= 98u) {
    \\    // 4 adjacent words + 3 hardware funnels hold 96 bits (W + s0 + 16 <= 96 for N = 60..98).
    \\    const uint p2 = l == 0u ? W - 1u : l - 1u;
    \\    const uint p1 = p2 == 0u ? W - 1u : p2 - 1u;
    \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    \\    const uint w3 = words[l], w2 = words[p2], w1 = words[p1], w0 = words[p0];
    \\    const uint c = nax_funnel(w3, w2, s);
    \\    const uint m = nax_funnel(w2, w1, s);
    \\    const uint a = nax_funnel(w1, w0, s);
    \\    const ulong lo = as_type<ulong>(uint2(c, m));
    \\    const ulong hi = as_type<ulong>(uint2(m, a));
    \\    uint cw5;
    \\    if constexpr (N <= 62u) cw5 = uint(lo >> W);
    \\    else cw5 = uint(hi >> (W - 32u));
    \\    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(hi >> (W + s0 - 32u)), uint(hi >> (W + s1 - 32u))));
    \\    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(hi >> (W + s4 - 32u)), cw5));
    \\    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(lo >> s0), uint(lo >> s1)));
    \\    const half2 hp3 = nax_pairh<N, Scaled>(uint2(c >> s4, c));
    \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
    \\  } else {
    \\    // 5 adjacent words + 4 hardware funnels hold 128 bits (W + s0 + 16 <= 119 for N = 100..126).
    \\    const uint p3 = l == 0u ? W - 1u : l - 1u;
    \\    const uint p2 = p3 == 0u ? W - 1u : p3 - 1u;
    \\    const uint p1 = p2 == 0u ? W - 1u : p2 - 1u;
    \\    const uint p0 = p1 == 0u ? W - 1u : p1 - 1u;
    \\    const uint w4 = words[l], w3 = words[p3], w2 = words[p2], w1 = words[p1], w0 = words[p0];
    \\    const uint d0 = nax_funnel(w4, w3, s);
    \\    const uint d1 = nax_funnel(w3, w2, s);
    \\    const uint d2 = nax_funnel(w2, w1, s);
    \\    const uint d3 = nax_funnel(w1, w0, s);
    \\    const ulong q0 = as_type<ulong>(uint2(d0, d1));
    \\    const ulong q1 = as_type<ulong>(uint2(d1, d2));
    \\    const ulong q2 = as_type<ulong>(uint2(d2, d3));
    \\    const half2 hp0 = nax_pairh<N, Scaled>(uint2(uint(q2 >> (W + s0 - 64u)), uint(q2 >> (W + s1 - 64u))));
    \\    const half2 hp1 = nax_pairh<N, Scaled>(uint2(uint(q1 >> (W + s4 - 32u)), uint(q1 >> (W - 32u))));
    \\    const half2 hp2 = nax_pairh<N, Scaled>(uint2(uint(q0 >> s0), uint(q0 >> s1)));
    \\    const half2 hp3 = nax_pairh<N, Scaled>(uint2(d0 >> s4, d0));
    \\    return nfrag(hp0.x, hp0.y, hp2.x, hp2.y, hp1.x, hp1.y, hp3.x, hp3.y);
    \\  }
    \\}
    \\__attribute__((always_inline)) static inline uint nax_pack_i8_4(half2 a, half2 b) {
    \\  const uchar4 c0 = as_type<uchar4>(a);
    \\  const uchar4 c1 = as_type<uchar4>(b);
    \\  return as_type<uint>(uchar4(c0.x, c0.z, c1.x, c1.z));
    \\}
    \\template<uint N>
    \\__attribute__((always_inline)) static inline uint2 nax_wfrag_i8_k(const device uint *words, uint lane, half inv_sw_h) {
    \\  const half2 inv2 = half2(inv_sw_h);
    \\#if EXL3_FOLD4096
    \\  const nfrag w = nax_wfrag_k<N, false>(words, lane);
    \\  const half2 bias = half2(0.375h);
    \\#else
    \\  const nfrag w = nax_wfrag_k<N, true>(words, lane);
    \\  const half2 bias = half2(1536.0h);
    \\#endif
    \\  const half2 q0 = metal::fma(half2(w[0], w[1]), inv2, bias);
    \\  const half2 q1 = metal::fma(half2(w[2], w[3]), inv2, bias);
    \\  const half2 q2 = metal::fma(half2(w[4], w[5]), inv2, bias);
    \\  const half2 q3 = metal::fma(half2(w[6], w[7]), inv2, bias);
    \\  return uint2(nax_pack_i8_4(q0, q1), nax_pack_i8_4(q2, q3));
    \\}
    \\__attribute__((always_inline)) static inline short2 nax_origin(uint lane) {
    \\  const short qid = short(lane >> 2u);
    \\  return short2(short(((qid & 2) | short(lane & 1u)) * 4), short((qid & 4) | short((lane >> 1u) & 3u)));
    \\}
    \\template <typename D>
    \\__attribute__((always_inline)) static inline void nax_zero(thread D &dst) {
    \\  for (uint s = 0u; s < dst.get_capacity(); s++) dst[s] = 0.0f;
    \\}
    \\// `rem` is the block's live row count: the 16-row tile is padded with zeros
    \\// so a short run still runs the full mma. The half4 read is 8-byte aligned
    \\// because IDIM is a multiple of 16 and origin.x a multiple of 4.
    \\template <typename L, typename X>
    \\static inline void nax_left(thread L &left, const device X *x, uint row, uint idim, uint kbase, short2 origin, uint rem) {
    \\  using x4 = vec<X, 4>;
    \\  const size_t r0 = (size_t)(row + uint(origin.y)) * (size_t)idim + kbase + uint(origin.x);
    \\  const size_t r1 = r0 + 8u * (size_t)idim;
    \\  const x4 v0 = (uint(origin.y) < rem) ? *(const device x4 *)(x + r0) : x4(0);
    \\  const x4 v1 = (uint(origin.y) + 8u < rem) ? *(const device x4 *)(x + r1) : x4(0);
    \\  for (uint c = 0u; c < 4u; c++) {
    \\    left[c] = v0[c];
    \\    left[4 + c] = v1[c];
    \\  }
    \\}
    \\// Element offset of row `row`, clamped to the last input row, at the lane's column.
    \\static inline size_t nax_row(uint row, uint last, uint idim, short2 origin) {
    \\  return (size_t)min(row, last) * (size_t)idim + uint(origin.x);
    \\}
    \\template <typename L, typename X>
    \\static inline void nax_left_rows(thread L &left, const device X *p0, const device X *p1) {
    \\  using x4 = vec<X, 4>;
    \\  const x4 v0 = *(const device x4 *)p0;
    \\  const x4 v1 = *(const device x4 *)p1;
    \\  for (uint c = 0u; c < 4u; c++) {
    \\    left[c] = v0[c];
    \\    left[4 + c] = v1[c];
    \\  }
    \\}
    \\template <typename D, typename Y>
    \\static inline void nax_store(const thread D &dst, device Y *y, uint row, uint odim, uint obase, short2 origin, uint rem) {
    \\  const size_t o0 = (size_t)(row + uint(origin.y)) * (size_t)odim;
    \\  const size_t o1 = o0 + 8u * (size_t)odim;
    \\  const bool l0 = uint(origin.y) < rem;
    \\  const bool l1 = uint(origin.y) + 8u < rem;
    \\  using y4 = vec<Y, 4>;
    \\  for (uint ct = 0u; ct < 2u; ct++) {
    \\    const uint col0 = obase + ct * 16u + uint(origin.x);
    \\    if (col0 >= odim) continue;
    \\    if (l0) *(device y4 *)(y + o0 + col0) = y4(Y(exl3_out(float(dst[ct * 8u]))), Y(exl3_out(float(dst[ct * 8u + 1u]))), Y(exl3_out(float(dst[ct * 8u + 2u]))), Y(exl3_out(float(dst[ct * 8u + 3u]))));
    \\    if (l1) *(device y4 *)(y + o1 + col0) = y4(Y(exl3_out(float(dst[ct * 8u + 4u]))), Y(exl3_out(float(dst[ct * 8u + 5u]))), Y(exl3_out(float(dst[ct * 8u + 6u]))), Y(exl3_out(float(dst[ct * 8u + 7u]))));
    \\  }
    \\}
    \\__attribute__((always_inline)) static inline float nax_i8_deq(int c, float s, float acc) {
    \\  return (s < 0.0f) ? (acc + ldexp(float(c) * (-s), -64)) : fma(float(c), s, acc);
    \\}
    \\template <typename Y>
    \\static inline void nax_i8_store16(const thread float *acc, device Y *y, uint row, uint odim, uint obase, short2 origin, uint rem, float sw) {
    \\  const size_t o0 = (size_t)(row + uint(origin.y)) * (size_t)odim;
    \\  const size_t o1 = o0 + 8u * (size_t)odim;
    \\  const bool l0 = uint(origin.y) < rem;
    \\  const bool l1 = uint(origin.y) + 8u < rem;
    \\  using y4 = vec<Y, 4>;
    \\  for (uint ct = 0u; ct < 2u; ct++) {
    \\    const uint col0 = obase + ct * 16u + uint(origin.x);
    \\    if (col0 >= odim) continue;
    \\    if (l0) *(device y4 *)(y + o0 + col0) = y4(Y(acc[ct * 8u] * sw), Y(acc[ct * 8u + 1u] * sw), Y(acc[ct * 8u + 2u] * sw), Y(acc[ct * 8u + 3u] * sw));
    \\    if (l1) *(device y4 *)(y + o1 + col0) = y4(Y(acc[ct * 8u + 4u] * sw), Y(acc[ct * 8u + 5u] * sw), Y(acc[ct * 8u + 6u] * sw), Y(acc[ct * 8u + 7u] * sw));
    \\  }
    \\}
    \\template <typename Y>
    \\static inline void nax_i8_store32(const thread float *acc, device Y *y, uint row, uint odim, uint obase, short2 origin, uint rem, float sw) {
    \\  nax_i8_store16(acc, y, row, odim, obase, origin, rem, sw);
    \\  if (rem > 16u) nax_i8_store16(acc + 16u, y, row + 16u, odim, obase, origin, rem - 16u, sw);
    \\}
;

/// The branch-guarded NAX body GEMM_NAX_SOURCE must reproduce byte for byte (tests only).
pub const GEMM_NAX_REFERENCE_SOURCE: [:0]const u8 =
    \\uint win = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN)) return;
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto destination = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\auto dest_hi = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = uint(threadgroup_position_in_grid.x) * 128u + sg * 32u;
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\const uint run0 = row;
    \\const uint eid = uint(eids[row]);
    \\uint run_end = row + 1u;
    \\while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\const uint nlive = run_end - row;
    \\const uint n_hi = (nlive > TILE) ? (nlive - TILE) : 0u;
    \\nax_zero(destination);
    \\if (n_hi > 0u) nax_zero(dest_hi);
    \\const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\for (uint tk = 0u; tk < IT; tk++) {
    \\  const uint kbase = tk * TILE;
    \\  const device uint *words0 = trellis_e + ((size_t)tk * (size_t)OT + output_base / TILE) * PACKED_W;
    \\  const nfrag w0 = nax_wfrag_k<N>(words0, lane);
    \\  const nfrag w1 = nax_wfrag_k<N>(words0 + PACKED_W, lane);
    \\  for (short s = 0; s < 8; s++) {
    \\    right[s] = w0[s];
    \\    right[8 + s] = w1[s];
    \\  }
    \\  nax_left(left, x, run0, uint(IDIM), kbase, origin, nlive);
    \\  op.run(left, right, destination);
    \\  if (n_hi > 0u) {
    \\    nax_left(left, x, run0 + TILE, uint(IDIM), kbase, origin, n_hi);
    \\    op.run(left, right, dest_hi);
    \\  }
    \\}
    \\nax_store(destination, y, run0, uint(ODIM), output_base, origin, nlive);
    \\if (n_hi > 0u) nax_store(dest_hi, y, run0 + TILE, uint(ODIM), output_base, origin, n_hi);
    \\row = run_end;
    \\}
;

/// The NAX body. A lane's x rows are clamped into the input, so a padded row reads a live
/// neighbour whose product is never stored and the loads carry no bounds branch; the k loop is
/// unswitched on the window's second 16-row block, with x loads issued ahead of weight decode to
/// overlap activation latency with trellis ALU. Bytes equal GEMM_NAX_REFERENCE_SOURCE's.
pub const GEMM_NAX_SOURCE: [:0]const u8 = blk: {
    const decode_w =
        \\  const nfrag w0 = nax_wfrag_k<N>(words, lane);
        \\  const nfrag w1 = nax_wfrag_k<N>(words + PACKED_W, lane);
        \\  for (short s = 0; s < 8; s++) {
        \\    right[s] = w0[s];
        \\    right[8 + s] = w1[s];
        \\  }
        \\
    ;
    const open_loop =
        \\#pragma clang loop unroll_count(2)
        \\for (uint tk = 0u; tk < IT; tk++) {
        \\  const device uint *words = wp;
        \\  wp += (size_t)OT * PACKED_W;
        \\
    ;
    break :blk
    \\uint win = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN)) return;
    \\constexpr auto desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc, execution_simdgroup> op;
    \\auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\auto destination = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\auto dest_hi = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = uint(threadgroup_position_in_grid.x) * 128u + sg * 32u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\const uint run0 = row;
    \\const uint eid = uint(eids[row]);
    \\uint run_end = row + 1u;
    \\while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\const uint nlive = run_end - row;
    \\const uint n_hi = (nlive > TILE) ? (nlive - TILE) : 0u;
    \\nax_zero(destination);
    \\if (n_hi > 0u) nax_zero(dest_hi);
    \\const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\const device auto *xl0 = x + nax_row(run0 + uint(origin.y), last_row, uint(IDIM), origin);
    \\const device auto *xl1 = x + nax_row(run0 + uint(origin.y) + 8u, last_row, uint(IDIM), origin);
    \\const device auto *xh0 = x + nax_row(run0 + TILE + uint(origin.y), last_row, uint(IDIM), origin);
    \\const device auto *xh1 = x + nax_row(run0 + TILE + uint(origin.y) + 8u, last_row, uint(IDIM), origin);
    \\const device uint *wp = trellis_e + (size_t)(output_base / TILE) * PACKED_W;
    \\if (n_hi > 0u) {
    \\
    ++ open_loop ++
        \\  const half4 a0 = *(const device half4 *)(xl0 + tk * TILE);
        \\  const half4 a1 = *(const device half4 *)(xl1 + tk * TILE);
        \\
    ++ decode_w ++
        \\  for (uint c = 0u; c < 4u; c++) { left[c] = a0[c]; left[4 + c] = a1[c]; }
        \\  op.run(left, right, destination);
        \\  const half4 b0 = *(const device half4 *)(xh0 + tk * TILE);
        \\  const half4 b1 = *(const device half4 *)(xh1 + tk * TILE);
        \\  for (uint c = 0u; c < 4u; c++) { left[c] = b0[c]; left[4 + c] = b1[c]; }
        \\  op.run(left, right, dest_hi);
        \\}
        \\} else {
        \\
    ++ open_loop ++
        \\  const half4 a0 = *(const device half4 *)(xl0 + tk * TILE);
        \\  const half4 a1 = *(const device half4 *)(xl1 + tk * TILE);
        \\
    ++ decode_w ++
        \\  for (uint c = 0u; c < 4u; c++) { left[c] = a0[c]; left[4 + c] = a1[c]; }
        \\  op.run(left, right, destination);
        \\}
        \\}
        \\nax_store(destination, y, run0, uint(ODIM), output_base, origin, nlive);
        \\if (n_hi > 0u) nax_store(dest_hi, y, run0 + TILE, uint(ODIM), output_base, origin, n_hi);
        \\row = run_end;
        \\}
    ;
};

/// How a bank's tiles lie: the pack's `[IT][OT][n]`, or `layout.tileMajor`'s `[OT/2][IT][2][n]` (an output tile pair's whole
/// K range is one run). Only the first tile and the k stride of a GEMM differ.
pub const TileOrder = enum { pack, tile_major };

pub const GEMM_NAX_TM_SOURCE: [:0]const u8 = metalReplaceFound(
    metalReplaceFound(GEMM_NAX_SOURCE, "const device uint *wp = trellis_e + (size_t)(output_base / TILE) * PACKED_W;", "const device uint *wp = trellis_e + (size_t)(output_base / (2u * TILE)) * (size_t)IT * 2u * PACKED_W;"),
    "wp += (size_t)OT * PACKED_W;",
    "wp += 2u * PACKED_W;",
);

/// Direct `int8 x int8 -> int32` NAX MoE GEMM (`BM=64, BN=32`, 4 SGs collaboratively decoding 16 trellis
/// tiles per `K=128` into double-buffered 8 KB `bT_tg[2]`, 16 rows/SG `16x32x32` MMA with separated register
/// phases so `cT[16]` dies before trellis decode and `mode::multiply` avoids zeroing `cT`).
pub const GEMM_NAX_I8_SOURCE: [:0]const u8 =
    \\uint win = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint KB = uint(IDIM) / 128u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const uint start = wstarts[win];
    \\const uint n = wnlive[win];
    \\if (n == 0u || n > uint(WIN)) return;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const float sw_f32 = 1.0f / float(inv_sw_h);
    \\const short2 origin = nax_origin(lane);
    \\const uint output_base = uint(threadgroup_position_in_grid.x) * 32u;
    \\const uint last_row = uint(x_shape[0]) - 1u;
    \\const uint sg_k = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\threadgroup uint bT_tg[2][4][4][2][32];
    \\constexpr auto desc_mul = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\uint row = start;
    \\const uint end = start + n;
    \\while (row < end) {
    \\  const uint run0 = row;
    \\  const uint eid = uint(eids[row]);
    \\  uint run_end = row + 1u;
    \\  while (run_end < end && uint(eids[run_end]) == eid) run_end++;
    \\  const uint nlive = run_end - row;
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  const device uint *wp = trellis_e + ((size_t)sg_k * (size_t)OT + (size_t)(output_base / TILE + sg_n)) * PACKED_W;
    \\  const uint sg_row = sg * 16u;
    \\  const bool active = sg_row < nlive;
    \\  const uint sg_nlive = active ? min(16u, nlive - sg_row) : 0u;
    \\  const uint row0 = run0 + sg_row;
    \\  const uint r0 = min(row0 + uint(origin.y), last_row);
    \\  const uint r1 = min(row0 + uint(origin.y) + 8u, last_row);
    \\  const device int8_t *x0 = x + (size_t)r0 * (size_t)IDIM + uint(origin.x);
    \\  const device int8_t *x1 = x + (size_t)r1 * (size_t)IDIM + uint(origin.x);
    \\  const size_t xsb0 = (size_t)r0 * (size_t)KB;
    \\  const size_t xsb1 = (size_t)r1 * (size_t)KB;
    \\  float acc[16];
    \\  for (uint s = 0u; s < 16u; s++) acc[s] = 0.0f;
    \\  #pragma clang loop unroll(full)
    \\  for (uint sub = 0u; sub < 4u; sub++) {
    \\    const uint2 t = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\    wp += 2u * (size_t)OT * PACKED_W;
    \\    bT_tg[0][sub][sg][0][lane] = t.x;
    \\    bT_tg[0][sub][sg][1][lane] = t.y;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint kb = 0u; kb < KB; kb++) {
    \\    const uint buf = kb & 1u;
    \\    const uint nxt = buf ^ 1u;
    \\    if (active) {
    \\      auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\      auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\      thread uint *ap = (thread uint *)&left;
    \\      thread uint *bp = (thread uint *)&right;
    \\      #pragma clang loop unroll(full)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint k_off = kb * 128u + sub * 32u;
    \\        ap[0] = *(const device uint *)(x0 + k_off);
    \\        ap[1] = *(const device uint *)(x1 + k_off);
    \\        ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\        ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\        bp[0] = bT_tg[buf][sub][0][0][lane]; bp[1] = bT_tg[buf][sub][0][1][lane];
    \\        bp[2] = bT_tg[buf][sub][1][0][lane]; bp[3] = bT_tg[buf][sub][1][1][lane];
    \\        bp[4] = bT_tg[buf][sub][2][0][lane]; bp[5] = bT_tg[buf][sub][2][1][lane];
    \\        bp[6] = bT_tg[buf][sub][3][0][lane]; bp[7] = bT_tg[buf][sub][3][1][lane];
    \\        if (sub == 0u) op_mul.run(left, right, cT);
    \\        else op_acc.run(left, right, cT);
    \\      }
    \\      const float s0 = xs[xsb0 + kb], s1 = xs[xsb1 + kb];
    \\      if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f), 0)) {
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc[0u + c] = nax_i8_deq(cT[0u + c], s0, acc[0u + c]);
    \\          acc[4u + c] = nax_i8_deq(cT[4u + c], s1, acc[4u + c]);
    \\          acc[8u + c] = nax_i8_deq(cT[8u + c], s0, acc[8u + c]);
    \\          acc[12u + c] = nax_i8_deq(cT[12u + c], s1, acc[12u + c]);
    \\        }
    \\      } else {
    \\        #pragma clang loop unroll(full)
    \\        for (uint c = 0u; c < 4u; c++) {
    \\          acc[0u + c] = fma(float(cT[0u + c]), s0, acc[0u + c]);
    \\          acc[4u + c] = fma(float(cT[4u + c]), s1, acc[4u + c]);
    \\          acc[8u + c] = fma(float(cT[8u + c]), s0, acc[8u + c]);
    \\          acc[12u + c] = fma(float(cT[12u + c]), s1, acc[12u + c]);
    \\        }
    \\      }
    \\    }
    \\    if (kb + 1u < KB) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint sub = 0u; sub < 4u; sub++) {
    \\        const uint2 t = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\        wp += 2u * (size_t)OT * PACKED_W;
    \\        bT_tg[nxt][sub][sg][0][lane] = t.x;
    \\        bT_tg[nxt][sub][sg][1][lane] = t.y;
    \\      }
    \\      threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\  if (active) nax_i8_store16(acc, y, row0, uint(ODIM), output_base, origin, sg_nlive, sw_f32);
    \\  if (run_end < end) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  row = run_end;
    \\}
;

pub const GEMM_NAX_I8_TM_SOURCE: [:0]const u8 = metalReplaceFound(
    metalReplaceFound(
        GEMM_NAX_I8_SOURCE,
        "const device uint *wp = trellis_e + ((size_t)sg_k * (size_t)OT + (size_t)(output_base / TILE + sg_n)) * PACKED_W;",
        "const device uint *wp = trellis_e + ((size_t)(output_base / (2u * TILE)) * (size_t)IT * 2u + (size_t)sg_k * 2u + (size_t)sg_n) * PACKED_W;",
    ),
    "wp += 2u * (size_t)OT * PACKED_W;",
    "wp += 4u * PACKED_W;",
);

pub const GEMM_NAX_I8_DENSE_SOURCE: [:0]const u8 =
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint KB = uint(IDIM) / 128u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\const half inv_sw_h = as_type<half>(ushort(uint(INV_SW_H)));
    \\const float sw_f32 = 1.0f / float(inv_sw_h);
    \\const short2 origin = nax_origin(lane);
    \\const uint grp = uint(threadgroup_position_in_grid.z);
    \\const uint groups = uint(threadgroups_per_grid.z);
    \\const uint rows = uint(x_shape[0]) / groups;
    \\const uint row_base = grp * rows;
    \\const uint last_row = row_base + rows - 1u;
    \\const uint output_base = uint(threadgroup_position_in_grid.x) * 32u;
    \\const uint row_in_grp = uint(threadgroup_position_in_grid.y) * 128u + sg * 32u;
    \\const bool active = row_in_grp < rows;
    \\const uint nlive = active ? min(32u, rows - row_in_grp) : 0u;
    \\const uint row0 = row_base + row_in_grp;
    \\const device uint *trellis_g = (const device uint *)trellis + (size_t)grp * (size_t)IT * (size_t)OT * PACKED_W;
    \\const uint sg_k = sg >> 1u;
    \\const uint sg_n = sg & 1u;
    \\const device uint *wp = trellis_g + ((size_t)sg_k * (size_t)OT + (size_t)(output_base / TILE + sg_n)) * PACKED_W;
    \\threadgroup uint bT_tg[2][4][4][2][32];
    \\constexpr auto desc_mul = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    \\constexpr auto desc_acc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    \\matmul2d<desc_mul, execution_simdgroup> op_mul;
    \\matmul2d<desc_acc, execution_simdgroup> op_acc;
    \\float acc[32];
    \\for (uint s = 0u; s < 32u; s++) acc[s] = 0.0f;
    \\const uint r0 = min(row0 + uint(origin.y), last_row);
    \\const uint r1 = min(row0 + uint(origin.y) + 8u, last_row);
    \\const uint r2 = min(row0 + 16u + uint(origin.y), last_row);
    \\const uint r3 = min(row0 + 16u + uint(origin.y) + 8u, last_row);
    \\const device int8_t *x0 = x + (size_t)r0 * (size_t)IDIM + uint(origin.x);
    \\const device int8_t *x1 = x + (size_t)r1 * (size_t)IDIM + uint(origin.x);
    \\const device int8_t *x2 = x + (size_t)r2 * (size_t)IDIM + uint(origin.x);
    \\const device int8_t *x3 = x + (size_t)r3 * (size_t)IDIM + uint(origin.x);
    \\const size_t xsb0 = (size_t)r0 * (size_t)KB;
    \\const size_t xsb1 = (size_t)r1 * (size_t)KB;
    \\const size_t xsb2 = (size_t)r2 * (size_t)KB;
    \\const size_t xsb3 = (size_t)r3 * (size_t)KB;
    \\#pragma clang loop unroll(full)
    \\for (uint sub = 0u; sub < 4u; sub++) {
    \\  const uint2 t = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\  wp += 2u * (size_t)OT * PACKED_W;
    \\  bT_tg[0][sub][sg][0][lane] = t.x;
    \\  bT_tg[0][sub][sg][1][lane] = t.y;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint kb = 0u; kb < KB; kb++) {
    \\  const uint buf = kb & 1u;
    \\  const uint nxt = buf ^ 1u;
    \\  if (active) {
    \\    auto left = op_mul.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto right = op_mul.get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    \\    auto cT = op_mul.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, int32_t>();
    \\    thread uint *ap = (thread uint *)&left;
    \\    thread uint *bp = (thread uint *)&right;
    \\    #pragma clang loop unroll(full)
    \\    for (uint sub = 0u; sub < 4u; sub++) {
    \\      const uint k_off = kb * 128u + sub * 32u;
    \\      ap[0] = *(const device uint *)(x0 + k_off);
    \\      ap[1] = *(const device uint *)(x1 + k_off);
    \\      ap[2] = *(const device uint *)(x0 + k_off + 16u);
    \\      ap[3] = *(const device uint *)(x1 + k_off + 16u);
    \\      ap[4] = *(const device uint *)(x2 + k_off);
    \\      ap[5] = *(const device uint *)(x3 + k_off);
    \\      ap[6] = *(const device uint *)(x2 + k_off + 16u);
    \\      ap[7] = *(const device uint *)(x3 + k_off + 16u);
    \\      bp[0] = bT_tg[buf][sub][0][0][lane]; bp[1] = bT_tg[buf][sub][0][1][lane];
    \\      bp[2] = bT_tg[buf][sub][1][0][lane]; bp[3] = bT_tg[buf][sub][1][1][lane];
    \\      bp[4] = bT_tg[buf][sub][2][0][lane]; bp[5] = bT_tg[buf][sub][2][1][lane];
    \\      bp[6] = bT_tg[buf][sub][3][0][lane]; bp[7] = bT_tg[buf][sub][3][1][lane];
    \\      if (sub == 0u) op_mul.run(left, right, cT);
    \\      else op_acc.run(left, right, cT);
    \\    }
    \\    const float s0 = xs[xsb0 + kb], s1 = xs[xsb1 + kb], s2 = xs[xsb2 + kb], s3 = xs[xsb3 + kb];
    \\    if (__builtin_expect((s0 < 0.0f) || (s1 < 0.0f) || (s2 < 0.0f) || (s3 < 0.0f), 0)) {
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        acc[0u + c] = nax_i8_deq(cT[0u + c], s0, acc[0u + c]);
    \\        acc[4u + c] = nax_i8_deq(cT[4u + c], s1, acc[4u + c]);
    \\        acc[8u + c] = nax_i8_deq(cT[8u + c], s0, acc[8u + c]);
    \\        acc[12u + c] = nax_i8_deq(cT[12u + c], s1, acc[12u + c]);
    \\        acc[16u + c] = nax_i8_deq(cT[16u + c], s2, acc[16u + c]);
    \\        acc[20u + c] = nax_i8_deq(cT[20u + c], s3, acc[20u + c]);
    \\        acc[24u + c] = nax_i8_deq(cT[24u + c], s2, acc[24u + c]);
    \\        acc[28u + c] = nax_i8_deq(cT[28u + c], s3, acc[28u + c]);
    \\      }
    \\    } else {
    \\      #pragma clang loop unroll(full)
    \\      for (uint c = 0u; c < 4u; c++) {
    \\        acc[0u + c] = fma(float(cT[0u + c]), s0, acc[0u + c]);
    \\        acc[4u + c] = fma(float(cT[4u + c]), s1, acc[4u + c]);
    \\        acc[8u + c] = fma(float(cT[8u + c]), s0, acc[8u + c]);
    \\        acc[12u + c] = fma(float(cT[12u + c]), s1, acc[12u + c]);
    \\        acc[16u + c] = fma(float(cT[16u + c]), s2, acc[16u + c]);
    \\        acc[20u + c] = fma(float(cT[20u + c]), s3, acc[20u + c]);
    \\        acc[24u + c] = fma(float(cT[24u + c]), s2, acc[24u + c]);
    \\        acc[28u + c] = fma(float(cT[28u + c]), s3, acc[28u + c]);
    \\      }
    \\    }
    \\  }
    \\  if (kb + 1u < KB) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint sub = 0u; sub < 4u; sub++) {
    \\      const uint2 t = nax_wfrag_i8_k<N>(wp, lane, inv_sw_h);
    \\      wp += 2u * (size_t)OT * PACKED_W;
    \\      bT_tg[nxt][sub][sg][0][lane] = t.x;
    \\      bT_tg[nxt][sub][sg][1][lane] = t.y;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\if (active) nax_i8_store32(acc, y, row0, uint(ODIM), output_base, origin, nlive, sw_f32);
;
pub const GEMM_SIMDMAT_TM_SOURCE: [:0]const u8 = metalReplaceFound(
    metalReplaceFound(GEMM_SIMDMAT_SOURCE, "(size_t)N) + (col0 / TILE) * PACKED_W;", "(size_t)N) + (col0 / (2u * TILE)) * (size_t)IT * 2u * PACKED_W;"),
    "tiles + (size_t)tk * (size_t)OT * (size_t)PACKED_W;",
    "tiles + (size_t)tk * 2u * (size_t)PACKED_W;",
);
pub const GEMM_SORTED_TM_SOURCE: [:0]const u8 = metalReplaceFound(
    GEMM_SORTED_SOURCE,
    "(trellis + ((((size_t)eid * (size_t)IT + tk) * (size_t)OT + ot) * PACKED_HW));",
    "(trellis + (((size_t)eid * (size_t)IT * (size_t)OT + ((((size_t)(ot >> 1u) * (size_t)IT + tk) << 1u) + (ot & 1u))) * PACKED_HW));",
);

/// Test and GEMM-bench seam: dispatch GEMM_NAX_REFERENCE_SOURCE instead.
pub var nax_reference_override: bool = false;
var gemm_nax_ref_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

pub const TOKEN_PAIR_PREPARE_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(suhg_shape[0])) return;
    \\const uint orig = uint(order[slot]);
    \\const uint row = orig / uint(TOPK);
    \\const uint base = block * 128u;
    \\const size_t xb = (size_t)row * (size_t)(IDIM) + base;
    \\const size_t yb = (size_t)slot * (size_t)(IDIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\const float x0 = float(x[xb + lane]);
    \\const float x1 = float(x[xb + lane + 32u]);
    \\const float x2 = float(x[xb + lane + 64u]);
    \\const float x3 = float(x[xb + lane + 96u]);
    \\float4 v = float4(
    \\  x0 * float(suhg[sb + lane]),
    \\  x1 * float(suhg[sb + lane + 32u]),
    \\  x2 * float(suhg[sb + lane + 64u]),
    \\  x3 * float(suhg[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float sc = 0.08838834764831845f;
    \\float s0 = v.x + v.y;
    \\float s1 = v.x - v.y;
    \\float s2 = v.z + v.w;
    \\float s3 = v.z - v.w;
    \\yg[yb + lane] = half((s0 + s2) * sc);
    \\yg[yb + lane + 32u] = half((s1 + s3) * sc);
    \\yg[yb + lane + 64u] = half((s0 - s2) * sc);
    \\yg[yb + lane + 96u] = half((s1 - s3) * sc);
    \\v = float4(
    \\  x0 * float(suhu[sb + lane]),
    \\  x1 * float(suhu[sb + lane + 32u]),
    \\  x2 * float(suhu[sb + lane + 64u]),
    \\  x3 * float(suhu[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\s0 = v.x + v.y;
    \\s1 = v.x - v.y;
    \\s2 = v.z + v.w;
    \\s3 = v.z - v.w;
    \\yu[yb + lane] = half((s0 + s2) * sc);
    \\yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\yu[yb + lane + 96u] = half((s1 - s3) * sc);
;

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `TOKEN_PAIR_PREPARE_SOURCE` caching `suhg`/`suhu` across
/// consecutive sorted slots of the same expert; bit-exact with `TOKEN_PAIR_PREPARE_SOURCE`.
pub const TOKEN_PAIR_PREPARE_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(suhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\    shg = float4(float(suhg[sb + lane]), float(suhg[sb + lane + 32u]), float(suhg[sb + lane + 64u]), float(suhg[sb + lane + 96u]));
    \\    shu = float4(float(suhu[sb + lane]), float(suhu[sb + lane + 32u]), float(suhu[sb + lane + 64u]), float(suhu[sb + lane + 96u]));
    \\  }
    \\  const uint orig = uint(order[slot]);
    \\  const uint row = orig / uint(TOPK);
    \\  const size_t xb = (size_t)row * (size_t)(IDIM) + base;
    \\  const size_t yb = (size_t)slot * (size_t)(IDIM) + base;
    \\  const float x0 = float(x[xb + lane]);
    \\  const float x1 = float(x[xb + lane + 32u]);
    \\  const float x2 = float(x[xb + lane + 64u]);
    \\  const float x3 = float(x[xb + lane + 96u]);
    \\  float4 v = float4(x0 * shg.x, x1 * shg.y, x2 * shg.z, x3 * shg.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  yg[yb + lane] = half((s0 + s2) * sc);
    \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
    \\  v = float4(x0 * shu.x, x1 * shu.y, x2 * shu.z, x3 * shu.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

/// Loads `[xb + lane + {0,32,64,96}]` into `float x0..x3` without Metal fast-math FTZ losing BF16 subnormals
/// or tiny normals (`max_ab < 0x0E00u`), setting `pre_var` true when scaled up by `2^64`.
pub fn i8Load4Block(comptime pre_var: []const u8) []const u8 {
    return "  float x0, x1, x2, x3;\n" ++
        "  bool " ++ pre_var ++ " = false;\n" ++
        "  if constexpr (sizeof(x[0]) == 2) {\n" ++
        "    auto x_val = x[0];\n" ++
        "    if constexpr (float(decltype(x_val)(1.00390625f)) == 1.0f) {\n" ++
        "      const device ushort *xp = (const device ushort *)x;\n" ++
        "      const uint u0 = xp[xb + lane];\n" ++
        "      const uint u1 = xp[xb + lane + 32u];\n" ++
        "      const uint u2 = xp[xb + lane + 64u];\n" ++
        "      const uint u3 = xp[xb + lane + 96u];\n" ++
        "      const uint a0 = u0 & 0x7FFFu, a1 = u1 & 0x7FFFu, a2 = u2 & 0x7FFFu, a3 = u3 & 0x7FFFu;\n" ++
        "      const uint max_ab = simd_max(max(max(a0, a1), max(a2, a3)));\n" ++
        "      " ++ pre_var ++ " = (max_ab > 0u) && (max_ab < 0x0E00u);\n" ++
        "      if (" ++ pre_var ++ ") {\n" ++
        "        x0 = (a0 == 0u) ? 0.0f : ((a0 < 0x0080u) ? (((u0 & 0x8000u) ? -1.0f : 1.0f) * float(a0) * 0x1.0p-69f) : as_type<float>(((u0 & 0x8000u) << 16u) | ((a0 + 0x2000u) << 16u)));\n" ++
        "        x1 = (a1 == 0u) ? 0.0f : ((a1 < 0x0080u) ? (((u1 & 0x8000u) ? -1.0f : 1.0f) * float(a1) * 0x1.0p-69f) : as_type<float>(((u1 & 0x8000u) << 16u) | ((a1 + 0x2000u) << 16u)));\n" ++
        "        x2 = (a2 == 0u) ? 0.0f : ((a2 < 0x0080u) ? (((u2 & 0x8000u) ? -1.0f : 1.0f) * float(a2) * 0x1.0p-69f) : as_type<float>(((u2 & 0x8000u) << 16u) | ((a2 + 0x2000u) << 16u)));\n" ++
        "        x3 = (a3 == 0u) ? 0.0f : ((a3 < 0x0080u) ? (((u3 & 0x8000u) ? -1.0f : 1.0f) * float(a3) * 0x1.0p-69f) : as_type<float>(((u3 & 0x8000u) << 16u) | ((a3 + 0x2000u) << 16u)));\n" ++
        "      } else {\n" ++
        "        x0 = float(x[xb + lane]); x1 = float(x[xb + lane + 32u]); x2 = float(x[xb + lane + 64u]); x3 = float(x[xb + lane + 96u]);\n" ++
        "      }\n" ++
        "    } else {\n" ++
        "      x0 = float(x[xb + lane]); x1 = float(x[xb + lane + 32u]); x2 = float(x[xb + lane + 64u]); x3 = float(x[xb + lane + 96u]);\n" ++
        "    }\n" ++
        "  } else {\n" ++
        "    x0 = float(x[xb + lane]); x1 = float(x[xb + lane + 32u]); x2 = float(x[xb + lane + 64u]); x3 = float(x[xb + lane + 96u]);\n" ++
        "  }";
}

/// Shared per-128-element Hadamard -> INT8 quantization snippet (tiny normal overflow safe, clamped, NaN/Inf safe).
pub fn i8QuantBlock(
    comptime out_name: []const u8,
    comptime scale_name: []const u8,
    comptime prefix: []const u8,
    comptime dim: []const u8,
    comptime base_var: []const u8,
    comptime pre_scaled_expr: []const u8,
) []const u8 {
    return "  const float " ++ prefix ++ "0 = s0 + s2, " ++ prefix ++ "1 = s1 + s3, " ++ prefix ++ "2 = s0 - s2, " ++ prefix ++ "3 = s1 - s3;\n" ++
        "  const float " ++ prefix ++ "a = max(max(metal::abs(" ++ prefix ++ "0), metal::abs(" ++ prefix ++ "1)), max(metal::abs(" ++ prefix ++ "2), metal::abs(" ++ prefix ++ "3)));\n" ++
        "  const bool " ++ prefix ++ "fin = (simd_sum(uint(!metal::isfinite(" ++ prefix ++ "a))) == 0u);\n" ++
        "  const float " ++ prefix ++ "m = simd_max(" ++ prefix ++ "a);\n" ++
        "  const bool " ++ prefix ++ "pre = " ++ pre_scaled_expr ++ ";\n" ++
        "  const bool " ++ prefix ++ "tiny = " ++ prefix ++ "fin && !" ++ prefix ++ "pre && (" ++ prefix ++ "m > 0.0f) && (" ++ prefix ++ "m < 0x1.0p-110f);\n" ++
        "  const float " ++ prefix ++ "mu = " ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "m, 64) : " ++ prefix ++ "m;\n" ++
        "  const float " ++ prefix ++ "i = (" ++ prefix ++ "fin && " ++ prefix ++ "mu > 0.0f) ? (127.0f / " ++ prefix ++ "mu) : 0.0f;\n" ++
        "  " ++ out_name ++ "[" ++ base_var ++ " + lane] = char(clamp(int(metal::rint((" ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "0, 64) : " ++ prefix ++ "0) * " ++ prefix ++ "i)), -127, 127));\n" ++
        "  " ++ out_name ++ "[" ++ base_var ++ " + lane + 32u] = char(clamp(int(metal::rint((" ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "1, 64) : " ++ prefix ++ "1) * " ++ prefix ++ "i)), -127, 127));\n" ++
        "  " ++ out_name ++ "[" ++ base_var ++ " + lane + 64u] = char(clamp(int(metal::rint((" ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "2, 64) : " ++ prefix ++ "2) * " ++ prefix ++ "i)), -127, 127));\n" ++
        "  " ++ out_name ++ "[" ++ base_var ++ " + lane + 96u] = char(clamp(int(metal::rint((" ++ prefix ++ "tiny ? ldexp(" ++ prefix ++ "3, 64) : " ++ prefix ++ "3) * " ++ prefix ++ "i)), -127, 127));\n" ++
        "  if (lane == 0u) {\n" ++
        "    const float " ++ prefix ++ "st = " ++ prefix ++ "mu * (sc / 127.0f);\n" ++
        "    " ++ scale_name ++ "[(size_t)slot * (size_t)(uint(" ++ dim ++ ") / 128u) + block] = " ++ prefix ++ "fin ? ((" ++ prefix ++ "mu > 0.0f && (" ++ prefix ++ "pre || " ++ prefix ++ "tiny)) ? -" ++ prefix ++ "st : " ++ prefix ++ "st) : NAN;\n" ++
        "  }";
}

pub const TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE: [:0]const u8 = metalReplaceFound(
    metalReplaceFound(
        metalReplaceFound(
            TOKEN_PAIR_PREPARE_MULTI_SOURCE,
            \\  const float x0 = float(x[xb + lane]);
            \\  const float x1 = float(x[xb + lane + 32u]);
            \\  const float x2 = float(x[xb + lane + 64u]);
            \\  const float x3 = float(x[xb + lane + 96u]);
            ,
            i8Load4Block("x_pre"),
        ),
        \\  yg[yb + lane] = half((s0 + s2) * sc);
        \\  yg[yb + lane + 32u] = half((s1 + s3) * sc);
        \\  yg[yb + lane + 64u] = half((s0 - s2) * sc);
        \\  yg[yb + lane + 96u] = half((s1 - s3) * sc);
        ,
        i8QuantBlock("yg", "yg_s", "g", "IDIM", "yb", "x_pre"),
    ),
    \\  yu[yb + lane] = half((s0 + s2) * sc);
    \\  yu[yb + lane + 32u] = half((s1 + s3) * sc);
    \\  yu[yb + lane + 64u] = half((s0 - s2) * sc);
    \\  yu[yb + lane + 96u] = half((s1 - s3) * sc);
    ,
    i8QuantBlock("yu", "yu_s", "u", "IDIM", "yb", "x_pre"),
);

pub const TOKEN_SCATTER_SOURCE: [:0]const u8 =
    \\uint col = uint(thread_position_in_grid.x);
    \\uint slot = uint(thread_position_in_grid.y);
    \\if (col >= uint(DIM)) return;
    \\const uint orig = uint(order[slot]);
    \\y[(size_t)orig * (size_t)(DIM) + col] = x[(size_t)slot * (size_t)(DIM) + col];
;

pub const PREPARE_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 sh = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\    sh = float4(float(suh[sb + lane]), float(suh[sb + lane + 32u]), float(suh[sb + lane + 64u]), float(suh[sb + lane + 96u]));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(IDIM) + base;
    \\  float4 v = float4(
    \\    float(x[xb + lane]) * sh.x,
    \\    float(x[xb + lane + 32u]) * sh.y,
    \\    float(x[xb + lane + 64u]) * sh.z,
    \\    float(x[xb + lane + 96u]) * sh.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  const float s0 = v.x + v.y;
    \\  const float s1 = v.x - v.y;
    \\  const float s2 = v.z + v.w;
    \\  const float s3 = v.z - v.w;
    \\  y[xb + lane] = half((s0 + s2) * sc);
    \\  y[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  y[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  y[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

/// `PREPARE_SOURCE` emitting row-major `int8_t` (`y`) + per-128-block `float` scale (`scales`) with `HAD_SCALE` deferred into `scales`.
pub const PREPARE_I8_SOURCE: [:0]const u8 = metalReplaceFound(
    metalReplaceFound(
        PREPARE_SOURCE,
        \\  float4 v = float4(
        \\    float(x[xb + lane]) * sh.x,
        \\    float(x[xb + lane + 32u]) * sh.y,
        \\    float(x[xb + lane + 64u]) * sh.z,
        \\    float(x[xb + lane + 96u]) * sh.w);
        ,
        i8Load4Block("x_pre") ++ "\n  float4 v = float4(x0 * sh.x, x1 * sh.y, x2 * sh.z, x3 * sh.w);",
    ),
    \\  y[xb + lane] = half((s0 + s2) * sc);
    \\  y[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  y[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  y[xb + lane + 96u] = half((s1 - s3) * sc);
    ,
    i8QuantBlock("y", "scales", "o", "IDIM", "xb", "x_pre"),
);

pub const FINISH_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 sh = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\    sh = float4(float(svh[sb + lane]), float(svh[sb + lane + 32u]), float(svh[sb + lane + 64u]), float(svh[sb + lane + 96u]));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(
    \\    float(inner[xb + lane]),
    \\    float(inner[xb + lane + 32u]),
    \\    float(inner[xb + lane + 64u]),
    \\    float(inner[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  const float s0 = v.x + v.y;
    \\  const float s1 = v.x - v.y;
    \\  const float s2 = v.z + v.w;
    \\  const float s3 = v.z - v.w;
    \\  y[xb + lane] = OutT((s0 + s2) * sc * sh.x);
    \\  y[xb + lane + 32u] = OutT((s1 + s3) * sc * sh.y);
    \\  y[xb + lane + 64u] = OutT((s0 - s2) * sc * sh.z);
    \\  y[xb + lane + 96u] = OutT((s1 - s3) * sc * sh.w);
    \\}
;

var gemm_sorted_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var gemm_simdmat_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var gemm_sorted_tm_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var gemm_simdmat_tm_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var gemm_nax_tm_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
/// Test and bench seam: false sends a non-NAX GEMM to the scalar SIMD body.
pub var gemm_simdmat_force: ?bool = null;
var gemm_simdmat_engaged: bool = false;
var prepare_kernel: ?mlx.mlx_fast_metal_kernel = null;
var finish_kernel: ?mlx.mlx_fast_metal_kernel = null;

/// How the next dispatch decodes: the pack's codebook and codeword window.
/// A weight kernel is built per (codebook, window), so the slots below are
/// indexed by both; the model's own pair is asserted at each dispatch entry,
/// since several packs can be resident.
pub var active_decode: exl3.Decode = .mul1;
pub fn setDecodeParams(dec: exl3.Decode) void {
    active_decode = dec;
}
pub fn activeDecode() exl3.Decode {
    return active_decode;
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

var gemm_win_cached: ?c_int = null;
var gemm_align_cached: ?bool = null;

/// null = not a window these kernels run, so the default stands.
fn resolveGemmWindowRows(raw: ?[]const u8) ?c_int {
    const v = raw orelse return null;
    const n = std.fmt.parseInt(c_int, v, 10) catch return null;
    if (n < 1 or n > GEMM_WINDOW_MAX_ROWS) return null;
    return n;
}

pub fn gemmWindowRows() c_int {
    if (gemm_win_cached) |v| return v;
    const v = blk: {
        const p = std.c.getenv("SUSHI_EXL3_GEMM_WIN") orelse break :blk GEMM_WINDOW_ROWS;
        const raw = std.mem.span(p);
        if (resolveGemmWindowRows(raw)) |n| break :blk n;
        log.warn("[exl3] SUSHI_EXL3_GEMM_WIN={s} is not a window in 1..{d}; keeping {d}\n", .{ raw, GEMM_WINDOW_MAX_ROWS, GEMM_WINDOW_ROWS });
        break :blk GEMM_WINDOW_ROWS;
    };
    gemm_win_cached = v;
    return v;
}

pub fn gemmWindowAligned() bool {
    if (gemm_align_cached) |v| return v;
    var on = true;
    if (std.c.getenv("SUSHI_EXL3_WIN_ALIGN")) |p| {
        const v = std.mem.span(p);
        if (v.len > 0 and v[0] == '0') on = false;
    }
    gemm_align_cached = on;
    return on;
}
var indexed_coop_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};
var prepare_cfgs: kernel_src.CfgCache(UnaryKey, 8) = .{};
const FinishKey = struct { dim: c_int, topk: c_int, out_dt: mlx.mlx_dtype };
var finish_cfgs: kernel_src.CfgCache(FinishKey, 8) = .{};
var gemm_sorted_cfgs: kernel_src.CfgCache(GemmSortedKey, 8) = .{};
var gemm_simdmat_cfgs: kernel_src.CfgCache(GemmSortedKey, 8) = .{};
var gemm_nax_cfgs: kernel_src.CfgCache(GemmSortedKey, 8) = .{};
const GemmNaxI8Key = struct { in_dim: c_int, out_dim: c_int, rows: c_int, win: c_int, n: u32, inv_sw_h_bits: u16 };
const DenseNaxI8Key = struct { in_dim: c_int, out_dim: c_int, rows: c_int, groups: c_int, n: u32, inv_sw_h_bits: u16 };
var gemm_nax_i8_cfgs: kernel_src.CfgCache(GemmNaxI8Key, 8) = .{};
var dense_nax_i8_cfgs: kernel_src.CfgCache(DenseNaxI8Key, 32) = .{};
var gemm_nax_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var gemm_nax_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var gemm_nax_i8_tm_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var dense_nax_i8_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var prepare_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var prepare_i8_cfgs: kernel_src.CfgCache(UnaryKey, 8) = .{};
pub var gemm_nax_failed: bool = false;
pub var gemm_nax_i8_failed: bool = false;
/// Test and bench seam: force int8 NAX prefill on (true) or off (false); null reads `SUSHI_EXL3_INT8_PREFILL` (default on).
pub var int8_prefill_force: ?bool = null;
var int8_prefill_env: ?bool = null;
/// Test and bench seam: force int8 NAX routed MoE prefill on (true) or off (false); null reads `SUSHI_EXL3_INT8_MOE` (default off).
pub var int8_moe_force: ?bool = null;
var int8_moe_env: ?bool = null;

pub fn int8PrefillEnabled() bool {
    if (int8_prefill_force) |v| return v;
    if (int8_prefill_env) |v| return v;
    const off = if (std.c.getenv("SUSHI_EXL3_INT8_PREFILL")) |raw| blk: {
        const s = std.mem.span(raw);
        break :blk std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false");
    } else false;
    int8_prefill_env = !off;
    return !off;
}

pub fn int8MoeEnabled() bool {
    if (int8_moe_force) |v| return v;
    if (int8_moe_env) |v| return v;
    const on = if (std.c.getenv("SUSHI_EXL3_INT8_MOE")) |raw| blk: {
        const s = std.mem.span(raw);
        break :blk std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
    } else false;
    int8_moe_env = on;
    return on;
}
/// A NAX launch has worked in this process. A launch that fails after that is the launch's own failure (a pass the
/// engine refuses by name, memory), not the arm's: it is returned, and the arm stays on.
var gemm_nax_worked: bool = false;
const PairPrepKey = struct { in_dim: c_int, nslots: c_int, topk: c_int };
const PairGemvKey = struct { in_dim: c_int, out_dim: c_int, nslots: c_int, nsplit: c_int, topk: c_int, n: u32, layout: GemvLayout, group: c_int };
const DownFusedKey = struct { in_dim: c_int, out_dim: c_int, nslots: c_int, nsplit: c_int, n: u32, layout: GemvLayout, group: c_int = 0 };
const MidKey = struct { dim: c_int, nslots: c_int, limit: c_int = 0 };
pub const DecodeReduceKey = struct { out_dim: c_int, rows: c_int, topk: c_int, dtype: mlx.mlx_dtype };
var pair_gemv_cfgs: kernel_src.CfgCache(PairGemvKey, 8) = .{};
var mid_cfgs: kernel_src.CfgCache(MidKey, 8) = .{};
var mid_i8_cfgs: kernel_src.CfgCache(MidKey, 8) = .{};
var reduce_cfgs: kernel_src.CfgCache(DecodeReduceKey, 8) = .{};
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
var fused_dispatches: u32 = 0;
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
    return policy.naxAvailable(device.current(), .{ .gemm_nax_failed = gemm_nax_failed });
}

/// Whether zero-middleman `int8 x int8` NAX dense prefill is enabled and supported on the active hardware.
pub fn int8PrefillActive() bool {
    return int8PrefillEnabled() and gemmNaxOn() and !gemm_nax_i8_failed;
}

/// Whether zero-middleman `int8 x int8` NAX routed MoE prefill is enabled (opt-in `SUSHI_EXL3_INT8_MOE=1`) and active.
pub fn int8MoeActive() bool {
    return int8PrefillActive() and int8MoeEnabled();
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
pub fn prepareGemmNax(dec: exl3.Decode, order: TileOrder, s: mlx.mlx_stream) !void {
    if (!gemmNaxOn()) return;
    const had_error = mlx.errorPending();
    const previous = active_decode;
    defer active_decode = previous;
    active_decode = dec;
    _ = getGemmNaxKernelFor(order, s) catch |e| {
        if (host_side.of(s) == 1) return e;
        mlx.dropLatchedErrorUnless(had_error);
    };
    if (int8MoeActive()) {
        _ = getGemmNaxI8KernelFor(order, s) catch |e| {
            if (host_side.of(s) == 1) return e;
            mlx.dropLatchedErrorUnless(had_error);
        };
    }
    if (int8PrefillActive() and order == .pack) {
        _ = getDenseNaxI8KernelFor(s) catch |e| {
            if (host_side.of(s) == 1) return e;
            mlx.dropLatchedErrorUnless(had_error);
        };
    }
}

pub fn prepareDenseNaxI8(dec: exl3.Decode, s: mlx.mlx_stream) !void {
    if (!int8PrefillActive()) return;
    const had_error = mlx.errorPending();
    const previous = active_decode;
    defer active_decode = previous;
    active_decode = dec;
    _ = getDenseNaxI8KernelFor(s) catch |e| {
        if (host_side.of(s) == 1) return e;
        mlx.dropLatchedErrorUnless(had_error);
    };
}

pub fn prepareGemmNaxI8(dec: exl3.Decode, order: TileOrder, s: mlx.mlx_stream) !void {
    if (!int8MoeActive()) return;
    const had_error = mlx.errorPending();
    const previous = active_decode;
    defer active_decode = previous;
    active_decode = dec;
    _ = getGemmNaxI8KernelFor(order, s) catch |e| {
        if (host_side.of(s) == 1) return e;
        mlx.dropLatchedErrorUnless(had_error);
    };
}

// Capability is independent of the dispatch failure latch: tests must still
// probe the real kernel after an earlier dispatch fell back to SIMD.
fn gemmNaxAvailable() bool {
    return device.current().has(.matrix_g17);
}

fn getGemmNaxKernel() !mlx.mlx_fast_metal_kernel {
    return getGemmNaxKernelFor(.pack, mlx.gpuStream());
}

/// Where the NAX GEMM kernel of `dec` and `order` is kept once proven.
fn gemmNaxSlot(dec: exl3.Decode, order: TileOrder) *?mlx.mlx_fast_metal_kernel {
    const ref = nax_reference_override and order == .pack;
    const slots = if (ref) &gemm_nax_ref_kernel else if (order == .tile_major) &gemm_nax_tm_kernel else &gemm_nax_kernel;
    return switch (dec.codebook) {
        inline else => |cb| &slots[kernel_src.slotRow(cb, false)][dec.window.index()],
    };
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

/// The kernel of the active decode and `order`, built and proven on `s` at its first use. A dry recording runs no
/// launch, so its proof would prove nothing: a kernel not yet proven there is refused, and the load proves it first
/// (`prepareGemmNax`).
fn getGemmNaxKernelFor(order: TileOrder, s: mlx.mlx_stream) !mlx.mlx_fast_metal_kernel {
    @setEvalBranchQuota(100_000);
    const ref = nax_reference_override and order == .pack;
    const slots = if (ref) &gemm_nax_ref_kernel else if (order == .tile_major) &gemm_nax_tm_kernel else &gemm_nax_kernel;
    switch (active_decode.codebook) {
        inline else => |cb| switch (active_decode.window) {
            inline else => |win| {
                const unfolded = @import("builtin").is_test and kernel_src.foldScale(cb) != 1 and unfolded_for_test;
                const slot = &slots[kernel_src.slotRow(cb, unfolded)][win.index()];
                if (slot.*) |k| return k;
                if (host_side.dry()) return error.Exl3KernelProofDry;
                var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer arena.deinit();
                const alloc = arena.allocator();
                const header = try kernel_src.withTableRows(alloc, cb, if (unfolded) kernel_src.naxHeaderUnfolded(cb, win) else kernel_src.naxHeader(cb, win));
                const kernel = (if (ref)
                    if (unfolded)
                        buildNaxGemmKernel(GEMM_NAX_REFERENCE_SOURCE, header, (try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_k4_gemm_nax_ref" ++ kernel_src.cbSuffix(cb) ++ "_unfolded" ++ kernel_src.winSuffix(win))).ptr, s)
                    else
                        buildNaxGemmKernel(GEMM_NAX_REFERENCE_SOURCE, header, (try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_k4_gemm_nax_ref" ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win))).ptr, s)
                else if (order == .tile_major)
                    if (unfolded)
                        buildNaxGemmKernel(GEMM_NAX_TM_SOURCE, header, (try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_k4_gemm_nax_tm" ++ kernel_src.cbSuffix(cb) ++ "_unfolded" ++ kernel_src.winSuffix(win))).ptr, s)
                    else
                        buildNaxGemmKernel(GEMM_NAX_TM_SOURCE, header, (try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_k4_gemm_nax_tm" ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win))).ptr, s)
                else if (unfolded)
                    buildNaxGemmKernel(GEMM_NAX_SOURCE, header, (try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_k4_gemm_nax" ++ kernel_src.cbSuffix(cb) ++ "_unfolded" ++ kernel_src.winSuffix(win))).ptr, s)
                else
                    buildNaxGemmKernel(GEMM_NAX_SOURCE, header, (try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_k4_gemm_nax" ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win))).ptr, s)) orelse {
                    if (host_side.of(s) == 1) return error.MetalKernelCompileFailed;
                    gemm_nax_failed = true;
                    log.info("[exl3-gemm] NAX arm declined (kernel probe failed); the sorted GEMM serves prefill\n", .{});
                    return error.MetalKernelCompileFailed;
                };
                slot.* = kernel;
                return kernel;
            },
        },
    }
}

fn getGemmNaxI8KernelFor(order: TileOrder, s: mlx.mlx_stream) !mlx.mlx_fast_metal_kernel {
    @setEvalBranchQuota(100_000);
    const slots = if (order == .tile_major) &gemm_nax_i8_tm_kernel else &gemm_nax_i8_kernel;
    switch (active_decode.codebook) {
        inline else => |cb| switch (active_decode.window) {
            inline else => |win| {
                const slot = &slots[kernel_src.slotRow(cb, false)][win.index()];
                if (slot.*) |k| return k;
                if (host_side.dry()) return error.Exl3KernelProofDry;
                var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer arena.deinit();
                const alloc = arena.allocator();
                const header = try kernel_src.withTableRows(alloc, cb, kernel_src.naxHeader(cb, win));
                const name = if (order == .tile_major)
                    try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_k4_gemm_nax_i8_tm" ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win))
                else
                    try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_k4_gemm_nax_i8" ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win));
                const source = if (order == .tile_major) GEMM_NAX_I8_TM_SOURCE else GEMM_NAX_I8_SOURCE;
                const kernel = buildNaxI8GemmKernel(source, header, name.ptr, s) orelse {
                    if (host_side.of(s) == 1) return error.MetalKernelCompileFailed;
                    gemm_nax_i8_failed = true;
                    return error.MetalKernelCompileFailed;
                };
                slot.* = kernel;
                return kernel;
            },
        },
    }
}

fn buildNaxI8GemmKernel(source: [:0]const u8, header: [:0]const u8, name: [*:0]const u8, s: mlx.mlx_stream) ?mlx.mlx_fast_metal_kernel {
    const input_names = [_][*:0]const u8{ "x", "xs", "trellis", "eids", "wstarts", "wnlive" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (kernel.ctx == null) return null;
    if (probeNaxI8Gemm(kernel, s)) return kernel;
    _ = mlx.mlx_fast_metal_kernel_free(kernel);
    return null;
}

fn probeNaxI8Gemm(kernel: mlx.mlx_fast_metal_kernel, s: mlx.mlx_stream) bool {
    const had_error = mlx.errorPending();
    defer if (host_side.of(s) != 1) mlx.dropLatchedErrorUnless(had_error);
    const rate_n: u32 = if (active_decode.table) |ti| codebook_tables.tables[ti].rateOf(0).n else 32;
    const ws = exl3.int8WeightScale(active_decode, .{ .n = rate_n }) orelse return false;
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
fn buildNaxGemmKernel(source: [:0]const u8, header: [:0]const u8, name: [*:0]const u8, s: mlx.mlx_stream) ?mlx.mlx_fast_metal_kernel {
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

fn getGemmSortedKernel(order: TileOrder) !mlx.mlx_fast_metal_kernel {
    const ins = [_][*:0]const u8{ "x", "trellis", "eids", "wstarts", "wnlive" };
    const outs = [_][*:0]const u8{"y"};
    return switch (order) {
        .pack => kernel_src.codebookKernel(&gemm_sorted_kernel, "sushi_exl3_k4_gemm_sorted", &ins, &outs, GEMM_SORTED_SOURCE),
        .tile_major => kernel_src.codebookKernel(&gemm_sorted_tm_kernel, "sushi_exl3_k4_gemm_sorted_tm", &ins, &outs, GEMM_SORTED_TM_SOURCE),
    };
}

fn getGemmSimdmatKernel(order: TileOrder) !mlx.mlx_fast_metal_kernel {
    const ins = [_][*:0]const u8{ "x", "trellis", "eids", "wstarts", "wnlive" };
    const outs = [_][*:0]const u8{"y"};
    return switch (order) {
        .pack => kernel_src.codebookKernelWith(&gemm_simdmat_kernel, "sushi_exl3_k4_gemm_simdmat", &ins, &outs, GEMM_SIMDMAT_SOURCE, GEMM_SIMDMAT_FRAGS),
        .tile_major => kernel_src.codebookKernelWith(&gemm_simdmat_tm_kernel, "sushi_exl3_k4_gemm_simdmat_tm", &ins, &outs, GEMM_SIMDMAT_TM_SOURCE, GEMM_SIMDMAT_FRAGS),
    };
}

fn sortedGemmCfg(cache: *kernel_src.CfgCache(GemmSortedKey, 8), key: GemmSortedKey) !mlx.mlx_fast_metal_kernel_config {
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
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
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

pub const WindowTable = struct { starts: mlx.mlx_array, nlives: mlx.mlx_array, nwin: c_int };

var gemm_sel_logged: bool = false;

fn logGemmSelector(win: c_int, aligned: bool, nwin: c_int, n: c_int) void {
    if (n < 2048) return;
    if (gemm_sel_logged) return;
    gemm_sel_logged = true;
    log.info("[exl3-gemm] win={d} aligned={d} nwin={d} mixed={d} n={d}\n", .{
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

pub fn gemmWindowTable(s: mlx.mlx_stream, eids: mlx.mlx_array, n: c_int, win: c_int, aligned: bool) !WindowTable {
    return if (aligned) buildWindowTable(s, eids, n, win) else buildStrideTable(n, win);
}

fn buildWindowTableHost(s: mlx.mlx_stream, eids: mlx.mlx_array, n: c_int, win: c_int) !WindowTable {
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
        else => return error.BadExl3Shape,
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
        stagePrint("[exl3-stage] win_table_host nwin={d} n={d} win={d} eval=eids\n", .{ nwin_u, n, win });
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
        stagePrint("[exl3-stage] win_table_stride nwin={d} n={d} win={d}\n", .{ nwin_u, n, win });
    }
    return .{ .starts = starts, .nlives = nlives, .nwin = @intCast(nwin_u) };
}

fn windowStats(ids: []const u32, win: u32, aligned: bool) struct { nwin: u32, mixed: u32, decodes: u32 } {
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

fn innerGemmSortedWin(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
) !mlx.mlx_array {
    return innerGemmSortedWinAlign(s, x, trellis, eids, win, true);
}

fn innerGemmSortedWinAlign(
    s: mlx.mlx_stream,
    x: mlx.mlx_array,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or tsh.len != 4) return error.BadExl3Shape;
    if (win <= 0 or win > GEMM_WINDOW_MAX_ROWS) return error.BadExl3Shape;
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
) !mlx.mlx_array {
    return innerGemmSortedTableOrdered(s, x, trellis, eids, win, aligned, tab, .pack);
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
    return gemmSortedInto(s, x, trellis, eids, win, aligned, tab, order, null);
}

/// `innerGemmSortedTableOrdered` writing its windows' live rows over `into`, a plane of the engine's of the output's
/// shape: the rows no window of `tab` holds keep what `into` holds, so the groups of a rate-grouped bank write one plane.
pub const PreparedI8 = struct {
    q: mlx.mlx_array,
    scales: mlx.mlx_array,

    pub fn deinit(self: *PreparedI8) void {
        _ = mlx.mlx_array_free(self.q);
        _ = mlx.mlx_array_free(self.scales);
    }
};

pub fn innerGemmSortedTableOrderedI8(
    s: mlx.mlx_stream,
    x: PreparedI8,
    trellis: mlx.mlx_array,
    eids: mlx.mlx_array,
    win: c_int,
    aligned: bool,
    tab: WindowTable,
    order: TileOrder,
) !mlx.mlx_array {
    return gemmSortedI8Into(s, x, trellis, eids, win, aligned, tab, order, null);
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
    return gemmSortedI8Into(s, x, trellis, eids, win, aligned, tab, order, into);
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
) !mlx.mlx_array {
    const xsh = mlx.getShape(x.q);
    const xssh = mlx.getShape(x.scales);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or xssh.len != 2 or tsh.len != 4) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(x.q) != .int8 or mlx.mlx_array_dtype(x.scales) != .float32) return error.BadExl3Shape;
    if (win <= 0 or win > GEMM_I8_WINDOW_MAX_ROWS) return error.BadExl3Shape;
    const n = xsh[0];
    const in_dim = xsh[1];
    const out_dim = tsh[2] * 16;
    const rate = try packedRate(tsh[3]);
    if (tsh[1] * 16 != in_dim or xssh[0] != n or xssh[1] * 128 != in_dim) return error.BadExl3Shape;
    if (@rem(out_dim, 128) != 0 or tab.nwin <= 0 or !gemmNaxOn()) return error.BadExl3Shape;
    const ws = exl3.int8WeightScale(active_decode, rate) orelse return error.BadExl3Shape;
    logGemmSelector(win, aligned, tab.nwin, n);
    const nk = try getGemmNaxI8KernelFor(order, s);
    const cfg = try gemmNaxI8Cfg(.{ .in_dim = in_dim, .out_dim = out_dim, .rows = n, .win = win, .n = rate.n, .inv_sw_h_bits = ws.inv_sw_h_bits });
    const grid_x = std.math.cast(c_int, @as(i64, out_dim) * 4) orelse return error.BadExl3Shape;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, tab.nwin, 1));
    const inputs = [_]mlx.mlx_array{ x.q, x.scales, trellis, eids, tab.starts, tab.nlives };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    if (applyOut(&outputs, nk, inputs_vec, cfg, s, into) != 0 or mlx.mlx_vector_array_size(outputs) != 1) return error.Exl3GemmLaunchFailed;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs, 0));
    logFunnel(funnelReads(rate.n), rate.n, .nax, .int8);
    gemm_nax_worked = true;
    return out;
}

fn getDenseNaxI8KernelFor(s: mlx.mlx_stream) !mlx.mlx_fast_metal_kernel {
    @setEvalBranchQuota(100_000);
    switch (active_decode.codebook) {
        inline else => |cb| switch (active_decode.window) {
            inline else => |win| {
                const slot = &dense_nax_i8_kernel[kernel_src.slotRow(cb, false)][win.index()];
                if (slot.*) |k| return k;
                if (host_side.dry()) return error.Exl3KernelProofDry;
                var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                defer arena.deinit();
                const alloc = arena.allocator();
                const header = try kernel_src.withTableRows(alloc, cb, kernel_src.naxHeader(cb, win));
                const name = try kernel_src.tableKernelName(alloc, cb, comptime "sushi_exl3_dense_nax_i8" ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win));
                const kernel = buildDenseNaxI8Kernel(GEMM_NAX_I8_DENSE_SOURCE, header, name.ptr, s) orelse {
                    if (host_side.of(s) == 1) return error.MetalKernelCompileFailed;
                    gemm_nax_i8_failed = true;
                    return error.MetalKernelCompileFailed;
                };
                slot.* = kernel;
                return kernel;
            },
        },
    }
}

fn buildDenseNaxI8Kernel(source: [:0]const u8, header: [:0]const u8, name: [*:0]const u8, s: mlx.mlx_stream) ?mlx.mlx_fast_metal_kernel {
    const input_names = [_][*:0]const u8{ "x", "xs", "trellis" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (kernel.ctx == null) return null;
    if (probeDenseNaxI8(kernel, s)) return kernel;
    _ = mlx.mlx_fast_metal_kernel_free(kernel);
    return null;
}

fn probeDenseNaxI8(kernel: mlx.mlx_fast_metal_kernel, s: mlx.mlx_stream) bool {
    const had_error = mlx.errorPending();
    defer if (host_side.of(s) != 1) mlx.dropLatchedErrorUnless(had_error);
    const rate_n: u32 = if (active_decode.table) |ti| codebook_tables.tables[ti].rateOf(0).n else 32;
    const ws = exl3.int8WeightScale(active_decode, .{ .n = rate_n }) orelse return false;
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

pub fn innerDenseNaxI8(s: mlx.mlx_stream, x: PreparedI8, trellis: mlx.mlx_array) !mlx.mlx_array {
    const xsh = mlx.getShape(x.q);
    const xssh = mlx.getShape(x.scales);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or xssh.len != 2 or tsh.len != 4 or tsh[0] < 1) return error.BadExl3Shape;
    if (mlx.mlx_array_dtype(x.q) != .int8 or mlx.mlx_array_dtype(x.scales) != .float32) return error.BadExl3Shape;
    const groups = tsh[0];
    const total_rows = xsh[0];
    if (total_rows <= 0 or @rem(total_rows, groups) != 0) return error.BadExl3Shape;
    const rows = @divExact(total_rows, groups);
    const in_dim = xsh[1];
    const out_dim = tsh[2] * 16;
    const rate = try packedRate(tsh[3]);
    if (in_dim <= 0 or out_dim <= 0) return error.BadExl3Shape;
    if (tsh[1] * 16 != in_dim or xssh[0] != total_rows or xssh[1] * 128 != in_dim) return error.BadExl3Shape;
    if (@rem(out_dim, 128) != 0 or !gemmNaxOn()) return error.BadExl3Shape;
    const grid_x = std.math.cast(c_int, @as(i64, out_dim) * 4) orelse return error.BadExl3Shape;
    const grid_y = std.math.cast(c_int, @divFloor(@as(i64, rows) + 127, 128)) orelse return error.BadExl3Shape;
    const ws = exl3.int8WeightScale(active_decode, rate) orelse return error.BadExl3Shape;
    const k = try getDenseNaxI8KernelFor(s);
    const key = DenseNaxI8Key{ .in_dim = in_dim, .out_dim = out_dim, .rows = total_rows, .groups = groups, .n = rate.n, .inv_sw_h_bits = ws.inv_sw_h_bits };
    const cfg = dense_nax_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ total_rows, out_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", out_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "NHW", @intCast(rate.n)));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "INV_SW_H", @intCast(ws.inv_sw_h_bits)));
        dense_nax_i8_cfgs.put(key, c);
        break :blk c;
    };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, grid_x, grid_y, groups));
    const inputs = [_]mlx.mlx_array{ x.q, x.scales, trellis };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    if (applyOut(&outputs, k, inputs_vec, cfg, s, null) != 0 or mlx.mlx_vector_array_size(outputs) != 1) return error.Exl3GemmLaunchFailed;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs, 0));
    logFunnel(funnelReads(rate.n), rate.n, .nax, .int8);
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
    return gemmSortedInto(s, x, trellis, eids, win, aligned, tab, order, into);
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
) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const tsh = mlx.getShape(trellis);
    if (xsh.len != 2 or tsh.len != 4) return error.BadExl3Shape;
    if (win <= 0 or win > GEMM_WINDOW_MAX_ROWS) return error.BadExl3Shape;
    const n = xsh[0];
    const in_dim = xsh[1];
    const out_dim = tsh[2] * 16;
    const out_tiles = tsh[2];
    const rate = try packedRate(tsh[3]);
    if (tsh[1] * 16 != in_dim) return error.BadExl3Shape;
    if (tab.nwin <= 0) return error.BadExl3Shape;
    logGemmSelector(win, aligned, tab.nwin, n);
    const key = GemmSortedKey{ .in_dim = in_dim, .out_dim = out_dim, .rows = n, .win = win, .n = rate.n };
    if (gemmNaxOn() and @rem(out_dim, 128) == 0 and mlx.mlx_array_dtype(x) == .float16) {
        // The fallback below answers a NAX build or dispatch that failed, so the
        // failure's latch is ours to drop: left standing it becomes the next
        // decode tick's `MlxFailure`.
        const had_error = mlx.errorPending();
        if (getGemmNaxKernelFor(order, s)) |nk| {
            const ncfg = try sortedGemmCfg(&gemm_nax_cfgs, key);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(ncfg, out_dim, tab.nwin, 1));
            const ninputs = [_]mlx.mlx_array{ x, trellis, eids, tab.starts, tab.nlives };
            const ninputs_vec = mlx.mlx_vector_array_new_data(&ninputs, ninputs.len);
            defer _ = mlx.mlx_vector_array_free(ninputs_vec);
            var noutputs = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(noutputs);
            if (applyOut(&noutputs, nk, ninputs_vec, ncfg, s, into) == 0 and mlx.mlx_vector_array_size(noutputs) == 1) {
                var nout = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(nout);
                try mlx.check(mlx.mlx_vector_array_get(&nout, noutputs, 0));
                logFunnel(funnelReads(rate.n), rate.n, .nax, mlx.mlx_array_dtype(x));
                gemm_nax_worked = true;
                return nout;
            }
            // An arm that has served, or any launch on the host's own engine: a failure is an error, never a quiet
            // move to another arm with other bytes.
            if (gemm_nax_worked or host_side.of(s) == 1) return error.Exl3GemmLaunchFailed;
            gemm_nax_failed = true;
        } else |e| {
            if (host_side.of(s) == 1) return e;
            gemm_nax_failed = true;
        }
        mlx.dropLatchedErrorUnless(had_error);
    }
    // x feeds `simdgroup_matrix<half>` as stored, so only f16 activations take the matrix body.
    if ((gemm_simdmat_force orelse true) and @rem(out_dim, 128) == 0 and mlx.mlx_array_dtype(x) == .float16) {
        const cfg = try sortedGemmCfg(&gemm_simdmat_cfgs, key);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, out_dim, tab.nwin, 1));
        const out = try applySortedGemm(s, try getGemmSimdmatKernel(order), cfg, x, trellis, eids, tab, into);
        if (!gemm_simdmat_engaged) {
            gemm_simdmat_engaged = true;
            log.info("[exl3-gemm] simdgroup-matrix body engaged n={d}\n", .{rate.n});
        }
        logFunnel(funnelReads(rate.n), rate.n, .simdmat, mlx.mlx_array_dtype(x));
        return out;
    }
    const cfg = try sortedGemmCfg(&gemm_sorted_cfgs, key);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, out_tiles * 128, tab.nwin, 1));
    return applySortedGemm(s, try getGemmSortedKernel(order), cfg, x, trellis, eids, tab, into);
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
        "sushi_exl3_prepare_h128_i8",
        in_vec,
        out_vec,
        PREPARE_I8_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    prepare_i8_kernel = kernel;
    return kernel;
}

fn gridSlotsY(rows: c_int) !c_int {
    if (rows <= 0) return error.BadExl3Shape;
    return std.math.cast(c_int, @divFloor(@as(i64, rows) + 31, 32)) orelse error.BadExl3Shape;
}

pub fn prepareIndexedI8(s: mlx.mlx_stream, x_in: mlx.mlx_array, suh: mlx.mlx_array, slots: mlx.mlx_array) !PreparedI8 {
    const ssh = mlx.getShape(slots);
    if (ssh.len != 1) return error.BadExl3Shape;
    const topk = ssh[0];
    const xsh = mlx.getShape(x_in);
    const in_dim = xsh[xsh.len - 1];
    if (topk <= 0 or in_dim <= 0 or @rem(in_dim, 128) != 0) return error.BadExl3Shape;
    if (xsh.len > 2 or (xsh.len == 2 and xsh[0] != topk)) return error.BadExl3Shape;
    const grid_y = try gridSlotsY(topk);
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
        "sushi_exl3_prepare_h128",
        in_vec,
        out_vec,
        PREPARE_SOURCE,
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
        "sushi_exl3_finish_h128",
        in_vec,
        out_vec,
        FINISH_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    finish_kernel = kernel;
    return kernel;
}

fn applyUnary(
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

pub fn prepareIndexed(s: mlx.mlx_stream, x_in: mlx.mlx_array, suh: mlx.mlx_array, slots: mlx.mlx_array) !mlx.mlx_array {
    const ssh = mlx.getShape(slots);
    if (ssh.len != 1) return error.BadExl3Shape;
    const topk = ssh[0];
    const xsh = mlx.getShape(x_in);
    const in_dim = xsh[xsh.len - 1];
    // The kernel reads `topk` rows of x, so a rank-2 x must already carry them.
    if (xsh.len > 2 or (xsh.len == 2 and xsh[0] != topk)) return error.BadExl3Shape;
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
pub fn finishIndexedAs(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, out_dt: mlx.mlx_dtype) !mlx.mlx_array {
    const sh = mlx.getShape(inner);
    const ssh = mlx.getShape(slots);
    if (sh.len != 2 or ssh.len != 1 or ssh[0] != sh[0]) return error.BadExl3Shape;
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

pub const INDEXED_COOP_SOURCE: [:0]const u8 =
    \\threadgroup float partial[4 * 256];
    \\uint ot = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\uint split = uint(threadgroup_position_in_grid.z);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\constexpr uint SPLITS = 1u;
    \\const uint eid = uint(slots[slot]);
    \\const uint tiles_per_split = (IT + SPLITS - 1u) / SPLITS;
    \\const uint tk0 = split * tiles_per_split;
    \\const uint tk1 = min(tk0 + tiles_per_split, IT);
    \\const uint prow = (lane & 3u) * 2u;
    \\const uint pcol = lane >> 2u;
    \\uint pos[8];
    \\pos[0] = prow * 16u + pcol;
    \\pos[1] = (prow + 1u) * 16u + pcol;
    \\pos[2] = (prow + 8u) * 16u + pcol;
    \\pos[3] = (prow + 9u) * 16u + pcol;
    \\pos[4] = prow * 16u + pcol + 8u;
    \\pos[5] = (prow + 1u) * 16u + pcol + 8u;
    \\pos[6] = (prow + 8u) * 16u + pcol + 8u;
    \\pos[7] = (prow + 9u) * 16u + pcol + 8u;
    \\const uint row0 = pos[0] >> 4u;
    \\const uint row1 = pos[1] >> 4u;
    \\const uint row2 = pos[2] >> 4u;
    \\const uint row3 = pos[3] >> 4u;
    \\float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    \\const size_t xb = (size_t)slot * (size_t)(IDIM);
    \\const size_t expert_stride = (size_t)IT * (size_t)OT * (size_t)PACKED_HW;
    \\const device uint* trellis_e = (const device uint*)(trellis + (size_t)eid * expert_stride);
    \\if (N == 64u) {
    \\for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
    \\  const device uint* words = trellis_e + ((size_t)tk * (size_t)OT + ot) * 32u;
    \\  const ulong merged = ((ulong)words[(lane + 31u) & 31u] << 32) | (ulong)words[lane];
    \\  const float in0 = float(x[xb + tk * TILE + row0]);
    \\  const float in1 = float(x[xb + tk * TILE + row1]);
    \\  const float in2 = float(x[xb + tk * TILE + row2]);
    \\  const float in3 = float(x[xb + tk * TILE + row3]);
    \\  const uint sh[8] = {28u, 24u, 20u, 16u, 12u, 8u, 4u, 0u};
    \\  const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\  for (uint p = 0u; p < 4u; p++) {
    \\    const uint2 cw = uint2(uint(merged >> sh[p * 2u]), uint(merged >> sh[p * 2u + 1u])) & uint2(0xffffu);
    \\    const float2 w = exl3_decode2(cw);
    \\    acc[p * 2u] = fma(ins[p * 2u], w.x, acc[p * 2u]);
    \\    acc[p * 2u + 1u] = fma(ins[p * 2u + 1u], w.y, acc[p * 2u + 1u]);
    \\  }
    \\}
    \\} else {
    \\  for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
    \\    const device uint* words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;
    \\    const auto merged = exl3_lane<N>(words, lane);
    \\    const float in0 = float(x[xb + tk * TILE + row0]);
    \\    const float in1 = float(x[xb + tk * TILE + row1]);
    \\    const float in2 = float(x[xb + tk * TILE + row2]);
    \\    const float in3 = float(x[xb + tk * TILE + row3]);
    \\    const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\    for (uint p = 0u; p < 4u; p++) {
    \\      const uint2 cw = uint2(exl3_lane_word(merged, exl3_lane_sh(N, p * 2u)), exl3_lane_word(merged, exl3_lane_sh(N, p * 2u + 1u))) & uint2(0xffffu);
    \\      const float2 w = exl3_decode2(cw);
    \\      acc[p * 2u] = fma(ins[p * 2u], w.x, acc[p * 2u]);
    \\      acc[p * 2u + 1u] = fma(ins[p * 2u + 1u], w.y, acc[p * 2u + 1u]);
    \\    }
    \\  }
    \\}
    \\for (uint si = 0u; si < 8u; si++) {
    \\  partial[sg * 256u + pos[si]] = acc[si];
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (lid < 16u) {
    \\  float sum = 0.0f;
    \\  for (uint r = 0u; r < 16u; r++) {
    \\    const uint p = r * 16u + lid;
    \\    for (uint g = 0u; g < SGS; g++) {
    \\      sum += partial[g * 256u + p];
    \\    }
    \\  }
    \\  y[(size_t)slot * (size_t)(ODIM) + ot * TILE + lid] = half(exl3_out(sum));
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
;

var indexed_coop_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

fn getIndexedCoopKernel() !mlx.mlx_fast_metal_kernel {
    const ins = [_][*:0]const u8{ "x", "trellis", "slots" };
    const outs = [_][*:0]const u8{"y"};
    return kernel_src.codebookKernel(&indexed_coop_kernel, "sushi_exl3_k4_mul1_gemv_indexed", &ins, &outs, INDEXED_COOP_SOURCE);
}

pub const INDEXED_PAIR_COOP_SOURCE: [:0]const u8 = blk: {
    const split = "uint split = uint(threadgroup_position_in_grid.z);";
    const at = std.mem.indexOf(u8, INDEXED_COOP_SOURCE, split).?;
    const pointers =
        \\const bool upper = threadgroup_position_in_grid.z != 0u;
        \\const device half* x = upper ? xu : xg;
        \\const device ushort* trellis = upper ? tu : tg;
        \\device half* y = upper ? yu : yg;
        \\
    ;
    // Grid Z selects a projection, never a K split. Keep the original loop
    // and four-simdgroup reduction exactly as the standalone kernel.
    break :blk pointers ++ INDEXED_COOP_SOURCE[0..at] ++ "uint split = 0u;" ++ INDEXED_COOP_SOURCE[at + split.len ..];
};
var indexed_pair_coop_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var indexed_pair_coop_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};
var indexed_pair_coop_engaged: bool = false;

fn indexedPairCoopF16(s: mlx.mlx_stream, xg: mlx.mlx_array, xu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array) !?[2]mlx.mlx_array {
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
    const kernel = try kernel_src.codebookKernel(&indexed_pair_coop_kernel, "sushi_exl3_indexed_pair_coop", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, INDEXED_PAIR_COOP_SOURCE);
    const outputs = try applyOuts(s, kernel, &.{ xg, xu, tg, tu, slots }, cfg, 2);
    defer _ = mlx.mlx_vector_array_free(outputs);
    var result = [2]mlx.mlx_array{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    errdefer for (result) |value| {
        _ = mlx.mlx_array_free(value);
    };
    for (&result, 0..) |*value, i| try mlx.check(mlx.mlx_vector_array_get(value, outputs, i));
    if (!indexed_pair_coop_engaged) {
        indexed_pair_coop_engaged = true;
        if (!@import("builtin").is_test) log.info("[exl3-decode] paired cooperative gate/up engaged inner=f16 k_splits=1\n", .{});
    }
    return result;
}

pub fn indexedGemvCoopF16(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, slots: mlx.mlx_array) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const tsh = mlx.getShape(trellis);
    const ssh = mlx.getShape(slots);
    if ((xsh.len != 1 and xsh.len != 2) or tsh.len != 4 or ssh.len != 1) return error.BadExl3Shape;
    const in_dim = xsh[xsh.len - 1];
    const out_dim = tsh[2] * 16;
    const out_tiles = tsh[2];
    const topk = ssh[0];
    const rate = try packedRate(tsh[3]);
    if (tsh[1] * 16 != in_dim) return error.BadExl3Shape;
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
    const kernel = try getIndexedCoopKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    return out;
}

pub const DOWN_FUSED_SOURCE: [:0]const u8 =
    \\#ifdef SUSHI_METALLIB
    \\constexpr uint OTPT_CAP = 2u;
    \\#else
    \\constexpr uint OTPT_CAP = uint(OTPT);
    \\#endif
    \\threadgroup float partial[4 * 16 * OTPT_CAP];
    \\threadgroup half prepared[uint(IDIM)];
    \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\uint split = uint(threadgroup_position_in_grid.z);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\constexpr uint SPLITS = 1u;
    \\const uint eid = uint(slots[slot]);
    \\const float sc = 0.08838834764831845f;
    \\const uint nblocks = uint(IDIM) / 128u;
    \\for (uint block = sg; block < nblocks; block += SGS) {
    \\  const uint base = block * 128u;
    \\  const size_t sb = (size_t)eid * (size_t)(IDIM) + base;
    \\  float4 v = float4(0.0f, 0.0f, 0.0f, 0.0f);
    \\  for (uint sp = 0u; sp < uint(NSPLIT); sp++) {
    \\    const size_t xb = ((size_t)slot * uint(NSPLIT) + sp) * (size_t)(IDIM) + base;
    \\    v += float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  }
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  const float g0 = (s0 + s2) * sc * float(svhg[sb + lane]);
    \\  const float g1 = (s1 + s3) * sc * float(svhg[sb + lane + 32u]);
    \\  const float g2 = (s0 - s2) * sc * float(svhg[sb + lane + 64u]);
    \\  const float g3 = (s1 - s3) * sc * float(svhg[sb + lane + 96u]);
    \\  v = float4(0.0f, 0.0f, 0.0f, 0.0f);
    \\  for (uint sp = 0u; sp < uint(NSPLIT); sp++) {
    \\    const size_t xbu = ((size_t)slot * uint(NSPLIT) + sp) * (size_t)(IDIM) + base;
    \\    v += float4(float(iu[xbu + lane]), float(iu[xbu + lane + 32u]), float(iu[xbu + lane + 64u]), float(iu[xbu + lane + 96u]));
    \\  }
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  const float u0 = (s0 + s2) * sc * float(svhu[sb + lane]);
    \\  const float u1 = (s1 + s3) * sc * float(svhu[sb + lane + 32u]);
    \\  const float u2 = (s0 - s2) * sc * float(svhu[sb + lane + 64u]);
    \\  const float u3 = (s1 - s3) * sc * float(svhu[sb + lane + 96u]);
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  const float silu0 = g0 * sig0;
    \\  const float silu1 = g1 * sig1;
    \\  const float silu2 = g2 * sig2;
    \\  const float silu3 = g3 * sig3;
    \\  const float h0 = silu0 * u0;
    \\  const float h1 = silu1 * u1;
    \\  const float h2 = silu2 * u2;
    \\  const float h3 = silu3 * u3;
    \\  v = float4(h0 * float(suhd[sb + lane]), h1 * float(suhd[sb + lane + 32u]), h2 * float(suhd[sb + lane + 64u]), h3 * float(suhd[sb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  prepared[base + lane] = half((s0 + s2) * sc);
    \\  prepared[base + lane + 32u] = half((s1 + s3) * sc);
    \\  prepared[base + lane + 64u] = half((s0 - s2) * sc);
    \\  prepared[base + lane + 96u] = half((s1 - s3) * sc);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint tiles_per_split = (IT + SPLITS - 1u) / SPLITS;
    \\const uint tk0 = split * tiles_per_split;
    \\const uint tk1 = min(tk0 + tiles_per_split, IT);
    \\const uint prow = (lane & 3u) * 2u;
    \\const uint pcol = lane >> 2u;
    \\const uint row0 = prow;
    \\const uint row1 = prow + 1u;
    \\const uint row2 = prow + 8u;
    \\const uint row3 = prow + 9u;
    \\float acc[OTPT_CAP][4] = {};
    \\const device uint* trellis_e = (const device uint*)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\if (FUNNEL) {
    \\  // Both k-tiles' words load before either decodes; a k range is whole H128
    \\  // blocks (8 tiles), so the second k-tile of an iteration is always in range.
    \\  const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
    \\  const threadgroup half *pp = prepared + (tk0 + sg) * TILE;
    \\  constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\  for (uint tk = tk0 + sg; tk < tk1; tk += 2u * SGS) {
    \\    exl3_lane_bits<N> merged[2][OTPT_CAP];
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < 2u; u++) {
    \\      #pragma clang loop unroll(full)
    \\      for (uint o = 0u; o < OTPT_CAP; o++) {
    \\        if (o >= uint(OTPT)) break;
    \\        const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
    \\        merged[u][o] = exl3_lane<N>(words, lane);
    \\      }
    \\    }
    \\    #pragma clang loop unroll(full)
    \\    for (uint u = 0u; u < 2u; u++) {
    \\      const float in0 = float(pp[u * SGS * TILE + row0]);
    \\      const float in1 = float(pp[u * SGS * TILE + row1]);
    \\      const float in2 = float(pp[u * SGS * TILE + row2]);
    \\      const float in3 = float(pp[u * SGS * TILE + row3]);
    \\      const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\      #pragma clang loop unroll(full)
    \\      for (uint o = 0u; o < OTPT_CAP; o++) {
    \\        if (o >= uint(OTPT)) break;
    \\        #pragma clang loop unroll(full)
    \\        for (uint p = 0u; p < 4u; p++) {
    \\          const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(0xffffu);
    \\          const float2 w = exl3_decode2(cw);
    \\          const uint ai = p & 2u;
    \\          acc[o][ai] = fma(ins[p * 2u], w.x, acc[o][ai]);
    \\          acc[o][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[o][ai + 1u]);
    \\        }
    \\      }
    \\    }
    \\    wp += 2u * SGS * OT * PACKED_W;
    \\    pp += 2u * SGS * TILE;
    \\  }
    \\} else {
    \\  uint w0[4];
    \\  uint w1[4];
    \\  uint shv[4];
    \\  uint frv[4];
    \\  for (uint p = 0u; p < 4u; p++) {
    \\    const exl3_win wv = exl3_pair_window(lane * 8u + p * 2u, N);
    \\    w0[p] = wv.i0;
    \\    w1[p] = wv.i1;
    \\    shv[p] = wv.sh;
    \\    frv[p] = wv.fresh;
    \\  }
    \\  for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
    \\    const device uint* words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;
    \\    const float in0 = float(prepared[tk * TILE + row0]);
    \\    const float in1 = float(prepared[tk * TILE + row1]);
    \\    const float in2 = float(prepared[tk * TILE + row2]);
    \\    const float in3 = float(prepared[tk * TILE + row3]);
    \\    const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\    for (uint p = 0u; p < 4u; p++) {
    \\      const ulong merged = ((ulong)words[w0[p]] << 32) | (ulong)words[w1[p]];
    \\      const uint funnel = uint(merged >> shv[p]);
    \\      const uint2 cw = uint2((funnel >> frv[p]) & 0xffffu, funnel & 0xffffu);
    \\      const float2 w = exl3_decode2(cw);
    \\      const uint ai = p & 2u;
    \\      acc[0][ai] = fma(ins[p * 2u], w.x, acc[0][ai]);
    \\      acc[0][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[0][ai + 1u]);
    \\    }
    \\  }
    \\}
    \\#pragma clang loop unroll(full)
    \\for (uint o = 0u; o < OTPT_CAP; o++) {
    \\  if (o >= uint(OTPT)) break;
    \\  float clo = acc[o][0] + acc[o][1];
    \\  float chi = acc[o][2] + acc[o][3];
    \\  clo += simd_shuffle_xor(clo, 1u);
    \\  chi += simd_shuffle_xor(chi, 1u);
    \\  clo += simd_shuffle_xor(clo, 2u);
    \\  chi += simd_shuffle_xor(chi, 2u);
    \\  if ((lane & 3u) == 0u) {
    \\    partial[(o * SGS + sg) * 16u + pcol] = clo;
    \\    partial[(o * SGS + sg) * 16u + pcol + 8u] = chi;
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (lid < 16u * uint(OTPT)) {
    \\  const uint o = lid >> 4u;
    \\  float sum = 0.0f;
    \\  for (uint g = 0u; g < SGS; g++) {
    \\    sum += partial[(o * SGS + g) * 16u + (lid & 15u)];
    \\  }
    \\  y[(size_t)slot * (size_t)(ODIM) + (ot + o) * TILE + (lid & 15u)] = half(exl3_out(sum));
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
;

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
    const kernel = try kernel_src.codebookKernel(&down_fused_kernel, "sushi_exl3_k4_down_fused", &ins, &outs, DOWN_FUSED_SOURCE);
    const ov = try applyOuts(s, kernel, &.{ ig, iu, trellis, svhg, svhu, suhd, slots }, cfg, 1);
    logFunnel(layout.funnel, rate.n, .fused_mid_down, mlx.mlx_array_dtype(ig));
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

/// The suh scale + H128 Hadamard that feeds this GEMV is applied here, over the
/// k range this threadgroup owns, rather than in a dispatch of its own: the tile
/// loop then reads its operands from threadgroup memory instead of device.
pub const PAIR_GEMV_SOURCE: [:0]const u8 =
    \\#ifdef SUSHI_METALLIB
    \\constexpr uint OTPT_CAP = 2u;
    \\#else
    \\constexpr uint OTPT_CAP = uint(OTPT);
    \\#endif
    \\threadgroup float partial[4 * 16 * OTPT_CAP];
    \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\uint split = uint(threadgroup_position_in_grid.z);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\uint lane = uint(thread_index_in_simdgroup);
    \\uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_HW = N;
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\const uint tiles_per_split = (IT + uint(NSPLIT) - 1u) / uint(NSPLIT);
    \\const uint tk0 = split * tiles_per_split;
    \\const uint tk1 = min(tk0 + tiles_per_split, IT);
    \\const uint eid = uint(slots[slot]);
    \\constexpr uint KSPAN = uint(IDIM) / uint(NSPLIT);
    \\threadgroup half prepared[2u * KSPAN];
    \\{
    \\  const uint xrow = slot / uint(TOPK);
    \\  const float psc = 0.08838834764831845f;
    \\  for (uint b = sg; b < KSPAN / 128u; b += SGS) {
    \\    const uint pbase = tk0 * TILE + b * 128u;
    \\    const size_t xr = (size_t)xrow * (size_t)(IDIM) + pbase;
    \\    const size_t sr = (size_t)eid * (size_t)(IDIM) + pbase;
    \\    const float x0 = float(x[xr + lane]);
    \\    const float x1 = float(x[xr + lane + 32u]);
    \\    const float x2 = float(x[xr + lane + 64u]);
    \\    const float x3 = float(x[xr + lane + 96u]);
    \\    for (uint pj = 0u; pj < 2u; pj++) {
    \\      const device half *suh = (pj == 0u) ? suhg : suhu;
    \\      float4 v = float4(
    \\        x0 * float(suh[sr + lane]),
    \\        x1 * float(suh[sr + lane + 32u]),
    \\        x2 * float(suh[sr + lane + 64u]),
    \\        x3 * float(suh[sr + lane + 96u]));
    \\      for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\        const float p0 = simd_shuffle_xor(v.x, bit);
    \\        const float p1 = simd_shuffle_xor(v.y, bit);
    \\        const float p2 = simd_shuffle_xor(v.z, bit);
    \\        const float p3 = simd_shuffle_xor(v.w, bit);
    \\        const bool lower = (lane & bit) == 0u;
    \\        v.x = lower ? v.x + p0 : p0 - v.x;
    \\        v.y = lower ? v.y + p1 : p1 - v.y;
    \\        v.z = lower ? v.z + p2 : p2 - v.z;
    \\        v.w = lower ? v.w + p3 : p3 - v.w;
    \\      }
    \\      const float s0 = v.x + v.y;
    \\      const float s1 = v.x - v.y;
    \\      const float s2 = v.z + v.w;
    \\      const float s3 = v.z - v.w;
    \\      const uint pw = pj * KSPAN + b * 128u;
    \\      prepared[pw + lane] = half((s0 + s2) * psc);
    \\      prepared[pw + lane + 32u] = half((s1 + s3) * psc);
    \\      prepared[pw + lane + 64u] = half((s0 - s2) * psc);
    \\      prepared[pw + lane + 96u] = half((s1 - s3) * psc);
    \\    }
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\const uint prow = (lane & 3u) * 2u;
    \\const uint pcol = lane >> 2u;
    \\const uint row0 = prow;
    \\const uint row1 = prow + 1u;
    \\const uint row2 = prow + 8u;
    \\const uint row3 = prow + 9u;
    \\for (uint proj = 0u; proj < 2u; proj++) {
    \\  const uint xb = proj * KSPAN;
    \\  const device ushort *trellis = (proj == 0u) ? tg : tu;
    \\  device float *y = (proj == 0u) ? yg : yu;
    \\  float acc[OTPT_CAP][4] = {};
    \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * PACKED_HW);
    \\  if (FUNNEL) {
    \\    // Both k-tiles' words load before either decodes; a k range is whole H128
    \\    // blocks (8 tiles), so the second k-tile of an iteration is always in range.
    \\    const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
    \\    const threadgroup half *pp = prepared + xb + sg * TILE;
    \\    constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\    for (uint tk = tk0 + sg; tk < tk1; tk += 2u * SGS) {
    \\      exl3_lane_bits<N> merged[2][OTPT_CAP];
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < 2u; u++) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint o = 0u; o < OTPT_CAP; o++) {
    \\          if (o >= uint(OTPT)) break;
    \\          const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
    \\          merged[u][o] = exl3_lane<N>(words, lane);
    \\        }
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (uint u = 0u; u < 2u; u++) {
    \\        const float in0 = float(pp[u * SGS * TILE + row0]);
    \\        const float in1 = float(pp[u * SGS * TILE + row1]);
    \\        const float in2 = float(pp[u * SGS * TILE + row2]);
    \\        const float in3 = float(pp[u * SGS * TILE + row3]);
    \\        const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\        #pragma clang loop unroll(full)
    \\        for (uint o = 0u; o < OTPT_CAP; o++) {
    \\          if (o >= uint(OTPT)) break;
    \\          #pragma clang loop unroll(full)
    \\          for (uint p = 0u; p < 4u; p++) {
    \\            const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(0xffffu);
    \\            const float2 w = exl3_decode2(cw);
    \\            const uint ai = p & 2u;
    \\            acc[o][ai] = fma(ins[p * 2u], w.x, acc[o][ai]);
    \\            acc[o][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[o][ai + 1u]);
    \\          }
    \\        }
    \\      }
    \\      wp += 2u * SGS * OT * PACKED_W;
    \\      pp += 2u * SGS * TILE;
    \\    }
    \\  } else {
    \\    uint w0[4];
    \\    uint w1[4];
    \\    uint shv[4];
    \\    uint frv[4];
    \\    for (uint p = 0u; p < 4u; p++) {
    \\      const exl3_win wv = exl3_pair_window(lane * 8u + p * 2u, N);
    \\      w0[p] = wv.i0;
    \\      w1[p] = wv.i1;
    \\      shv[p] = wv.sh;
    \\      frv[p] = wv.fresh;
    \\    }
    \\    for (uint tk = tk0 + sg; tk < tk1; tk += SGS) {
    \\      const device uint *words = trellis_e + ((size_t)tk * (size_t)OT + ot) * PACKED_W;
    \\      const float in0 = float(prepared[xb + (tk - tk0) * TILE + row0]);
    \\      const float in1 = float(prepared[xb + (tk - tk0) * TILE + row1]);
    \\      const float in2 = float(prepared[xb + (tk - tk0) * TILE + row2]);
    \\      const float in3 = float(prepared[xb + (tk - tk0) * TILE + row3]);
    \\      const float ins[8] = {in0, in1, in2, in3, in0, in1, in2, in3};
    \\      for (uint p = 0u; p < 4u; p++) {
    \\        const ulong merged = ((ulong)words[w0[p]] << 32) | (ulong)words[w1[p]];
    \\        const uint funnel = uint(merged >> shv[p]);
    \\        const uint2 cw = uint2((funnel >> frv[p]) & 0xffffu, funnel & 0xffffu);
    \\        const float2 w = exl3_decode2(cw);
    \\        const uint ai = p & 2u;
    \\        acc[0][ai] = fma(ins[p * 2u], w.x, acc[0][ai]);
    \\        acc[0][ai + 1u] = fma(ins[p * 2u + 1u], w.y, acc[0][ai + 1u]);
    \\      }
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint o = 0u; o < OTPT_CAP; o++) {
    \\    if (o >= uint(OTPT)) break;
    \\    float clo = acc[o][0] + acc[o][1];
    \\    float chi = acc[o][2] + acc[o][3];
    \\    clo += simd_shuffle_xor(clo, 1u);
    \\    chi += simd_shuffle_xor(chi, 1u);
    \\    clo += simd_shuffle_xor(clo, 2u);
    \\    chi += simd_shuffle_xor(chi, 2u);
    \\    if ((lane & 3u) == 0u) {
    \\      partial[(o * SGS + sg) * 16u + pcol] = clo;
    \\      partial[(o * SGS + sg) * 16u + pcol + 8u] = chi;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (lid < 16u * uint(OTPT)) {
    \\    const uint o = lid >> 4u;
    \\    float sum = 0.0f;
    \\    for (uint g = 0u; g < SGS; g++) {
    \\      sum += partial[(o * SGS + g) * 16u + (lid & 15u)];
    \\    }
    \\    y[(size_t)(slot * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + (lid & 15u)] = exl3_out(sum);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

pub const MID_SOURCE: [:0]const u8 =
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint slot = uint(threadgroup_position_in_grid.y);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint eid = uint(slots[slot]);
    \\if (eid >= uint(svhg_shape[0])) return;
    \\const uint base = block * 128u;
    \\const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\const float sc = 0.08838834764831845f;
    \\float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\float s0 = v.x + v.y;
    \\float s1 = v.x - v.y;
    \\float s2 = v.z + v.w;
    \\float s3 = v.z - v.w;
    \\float g0 = (s0 + s2) * sc * float(svhg[sb + lane]);
    \\float g1 = (s1 + s3) * sc * float(svhg[sb + lane + 32u]);
    \\float g2 = (s0 - s2) * sc * float(svhg[sb + lane + 64u]);
    \\float g3 = (s1 - s3) * sc * float(svhg[sb + lane + 96u]);
    \\v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\s0 = v.x + v.y;
    \\s1 = v.x - v.y;
    \\s2 = v.z + v.w;
    \\s3 = v.z - v.w;
    \\float u0 = (s0 + s2) * sc * float(svhu[sb + lane]);
    \\float u1 = (s1 + s3) * sc * float(svhu[sb + lane + 32u]);
    \\float u2 = (s0 - s2) * sc * float(svhu[sb + lane + 64u]);
    \\float u3 = (s1 - s3) * sc * float(svhu[sb + lane + 96u]);
    \\if constexpr (CLAMP_LIMIT > 0) {
    \\  g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\  g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\  u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\}
    \\const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\const float silu0 = g0 * sig0;
    \\const float silu1 = g1 * sig1;
    \\const float silu2 = g2 * sig2;
    \\const float silu3 = g3 * sig3;
    \\const float h0 = silu0 * u0;
    \\const float h1 = silu1 * u1;
    \\const float h2 = silu2 * u2;
    \\const float h3 = silu3 * u3;
    \\v = float4(h0 * float(suhd[sb + lane]), h1 * float(suhd[sb + lane + 32u]), h2 * float(suhd[sb + lane + 64u]), h3 * float(suhd[sb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\s0 = v.x + v.y;
    \\s1 = v.x - v.y;
    \\s2 = v.z + v.w;
    \\s3 = v.z - v.w;
    \\yd[xb + lane] = half((s0 + s2) * sc);
    \\yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\yd[xb + lane + 96u] = half((s1 - s3) * sc);
;

/// Multi-row (4 SGs x 8 rows = 32 rows/TG) `MID_SOURCE` caching `svhg`/`svhu`/`suhd` across
/// consecutive sorted slots of the same expert; bit-exact with `MID_SOURCE`.
pub const MID_MULTI_SOURCE: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const ushort lane = thread_index_in_simdgroup;
    \\const uint nslots = uint(slots_shape[0]);
    \\const uint base = block * 128u;
    \\const uint slot0 = uint(threadgroup_position_in_grid.y) * 32u + sg;
    \\const float sc = 0.08838834764831845f;
    \\uint prev_eid = 0xffffffffu;
    \\float4 shg = 0.0f;
    \\float4 shu = 0.0f;
    \\float4 shd = 0.0f;
    \\for (uint r = 0u; r < 8u; r++) {
    \\  const uint slot = slot0 + r * 4u;
    \\  if (slot >= nslots) break;
    \\  const uint eid = uint(slots[slot]);
    \\  if (eid >= uint(svhg_shape[0])) continue;
    \\  if (eid != prev_eid) {
    \\    prev_eid = eid;
    \\    const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\    shg = float4(float(svhg[sb + lane]), float(svhg[sb + lane + 32u]), float(svhg[sb + lane + 64u]), float(svhg[sb + lane + 96u]));
    \\    shu = float4(float(svhu[sb + lane]), float(svhu[sb + lane + 32u]), float(svhu[sb + lane + 64u]), float(svhu[sb + lane + 96u]));
    \\    shd = float4(float(suhd[sb + lane]), float(suhd[sb + lane + 32u]), float(suhd[sb + lane + 64u]), float(suhd[sb + lane + 96u]));
    \\  }
    \\  const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\  float4 v = float4(float(ig[xb + lane]), float(ig[xb + lane + 32u]), float(ig[xb + lane + 64u]), float(ig[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  float s0 = v.x + v.y;
    \\  float s1 = v.x - v.y;
    \\  float s2 = v.z + v.w;
    \\  float s3 = v.z - v.w;
    \\  float g0 = (s0 + s2) * sc * shg.x;
    \\  float g1 = (s1 + s3) * sc * shg.y;
    \\  float g2 = (s0 - s2) * sc * shg.z;
    \\  float g3 = (s1 - s3) * sc * shg.w;
    \\  v = float4(float(iu[xb + lane]), float(iu[xb + lane + 32u]), float(iu[xb + lane + 64u]), float(iu[xb + lane + 96u]));
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  float u0 = (s0 + s2) * sc * shu.x;
    \\  float u1 = (s1 + s3) * sc * shu.y;
    \\  float u2 = (s0 - s2) * sc * shu.z;
    \\  float u3 = (s1 - s3) * sc * shu.w;
    \\  if constexpr (CLAMP_LIMIT > 0) {
    \\    g0 = min(g0, float(CLAMP_LIMIT)); g1 = min(g1, float(CLAMP_LIMIT));
    \\    g2 = min(g2, float(CLAMP_LIMIT)); g3 = min(g3, float(CLAMP_LIMIT));
    \\    u0 = clamp(u0, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u1 = clamp(u1, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u2 = clamp(u2, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\    u3 = clamp(u3, -float(CLAMP_LIMIT), float(CLAMP_LIMIT));
    \\  }
    \\  const float ysig0 = 1 / (1 + exp(abs(g0)));
    \\  const float ysig1 = 1 / (1 + exp(abs(g1)));
    \\  const float ysig2 = 1 / (1 + exp(abs(g2)));
    \\  const float ysig3 = 1 / (1 + exp(abs(g3)));
    \\  const float sig0 = (g0 < 0) ? ysig0 : 1 - ysig0;
    \\  const float sig1 = (g1 < 0) ? ysig1 : 1 - ysig1;
    \\  const float sig2 = (g2 < 0) ? ysig2 : 1 - ysig2;
    \\  const float sig3 = (g3 < 0) ? ysig3 : 1 - ysig3;
    \\  const float silu0 = g0 * sig0;
    \\  const float silu1 = g1 * sig1;
    \\  const float silu2 = g2 * sig2;
    \\  const float silu3 = g3 * sig3;
    \\  const float h0 = silu0 * u0;
    \\  const float h1 = silu1 * u1;
    \\  const float h2 = silu2 * u2;
    \\  const float h3 = silu3 * u3;
    \\  v = float4(h0 * shd.x, h1 * shd.y, h2 * shd.z, h3 * shd.w);
    \\  for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\    const float p0 = simd_shuffle_xor(v.x, bit);
    \\    const float p1 = simd_shuffle_xor(v.y, bit);
    \\    const float p2 = simd_shuffle_xor(v.z, bit);
    \\    const float p3 = simd_shuffle_xor(v.w, bit);
    \\    const bool lower = (lane & bit) == 0u;
    \\    v.x = lower ? v.x + p0 : p0 - v.x;
    \\    v.y = lower ? v.y + p1 : p1 - v.y;
    \\    v.z = lower ? v.z + p2 : p2 - v.z;
    \\    v.w = lower ? v.w + p3 : p3 - v.w;
    \\  }
    \\  s0 = v.x + v.y;
    \\  s1 = v.x - v.y;
    \\  s2 = v.z + v.w;
    \\  s3 = v.z - v.w;
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    \\}
;

pub const MID_MULTI_I8_SOURCE: [:0]const u8 = metalReplaceFound(
    MID_MULTI_SOURCE,
    \\  yd[xb + lane] = half((s0 + s2) * sc);
    \\  yd[xb + lane + 32u] = half((s1 + s3) * sc);
    \\  yd[xb + lane + 64u] = half((s0 - s2) * sc);
    \\  yd[xb + lane + 96u] = half((s1 - s3) * sc);
    ,
    i8QuantBlock("yd", "yd_s", "d", "ODIM", "xb", "false"),
);

pub const REDUCE_SOURCE: [:0]const u8 =
    \\threadgroup float vals[uint(TOPK) * 128u];
    \\uint block = uint(threadgroup_position_in_grid.x);
    \\uint row = uint(threadgroup_position_in_grid.y);
    \\uint sg = uint(simdgroup_index_in_threadgroup);
    \\ushort lane = thread_index_in_simdgroup;
    \\const uint base = block * 128u;
    \\const uint slot = row * uint(TOPK) + sg;
    \\const uint eid = uint(slots[slot]);
    \\const size_t xb = (size_t)slot * (size_t)(ODIM) + base;
    \\const size_t sb = (size_t)eid * (size_t)(ODIM) + base;
    \\const float scv = 0.08838834764831845f;
    \\float4 v = float4(float(inner[xb + lane]), float(inner[xb + lane + 32u]), float(inner[xb + lane + 64u]), float(inner[xb + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\vals[sg * 128u + lane] = (s0 + s2) * scv * float(svh[sb + lane]);
    \\vals[sg * 128u + lane + 32u] = (s1 + s3) * scv * float(svh[sb + lane + 32u]);
    \\vals[sg * 128u + lane + 64u] = (s0 - s2) * scv * float(svh[sb + lane + 64u]);
    \\vals[sg * 128u + lane + 96u] = (s1 - s3) * scv * float(svh[sb + lane + 96u]);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (uint(TOPK) >= 4u) {
    \\  if (sg < 4u) {
    \\    const uint c = sg * 32u + lane;
    \\    float a = 0.0f;
    \\    for (uint k = 0u; k < uint(TOPK); k++) {
    \\      const float w = float(sc[row * uint(TOPK) + k]);
    \\      if (w != 0.0f) a += vals[k * 128u + c] * w;
    \\    }
    \\    const size_t yb = (size_t)row * (size_t)(ODIM) + base;
    \\    y[yb + c] = T(a);
    \\  }
    \\} else if (sg == 0u) {
    \\  float a0 = 0.0f;
    \\  float a1 = 0.0f;
    \\  float a2 = 0.0f;
    \\  float a3 = 0.0f;
    \\  for (uint k = 0u; k < uint(TOPK); k++) {
    \\    const float w = float(sc[row * uint(TOPK) + k]);
    \\    if (w != 0.0f) {
    \\      a0 += vals[k * 128u + lane] * w;
    \\      a1 += vals[k * 128u + lane + 32u] * w;
    \\      a2 += vals[k * 128u + lane + 64u] * w;
    \\      a3 += vals[k * 128u + lane + 96u] * w;
    \\    }
    \\  }
    \\  const size_t yb = (size_t)row * (size_t)(ODIM) + base;
    \\  y[yb + lane] = T(a0);
    \\  y[yb + lane + 32u] = T(a1);
    \\  y[yb + lane + 64u] = T(a2);
    \\  y[yb + lane + 96u] = T(a3);
    \\}
;

pub const REDUCE_SHARED_SOURCE: [:0]const u8 = blk: {
    const stores =
        \\  y[yb + lane] = T(a0);
        \\  y[yb + lane + 32u] = T(a1);
        \\  y[yb + lane + 64u] = T(a2);
        \\  y[yb + lane + 96u] = T(a3);
    ;
    // Preserve the separate routed store's rounding before the shared addition.
    const r0 = metalReplaceFound(REDUCE_SOURCE, "    y[yb + c] = T(a);", "    y[yb + c] = T(float(T(a)) + float(shared[yb + c]));");
    break :blk metalReplaceFound(r0, stores,
        \\  y[yb + lane] = T(float(T(a0)) + float(shared[yb + lane]));
        \\  y[yb + lane + 32u] = T(float(T(a1)) + float(shared[yb + lane + 32u]));
        \\  y[yb + lane + 64u] = T(float(T(a2)) + float(shared[yb + lane + 64u]));
        \\  y[yb + lane + 96u] = T(float(T(a3)) + float(shared[yb + lane + 96u]));
    );
};

/// `shared` is the shared expert's raw down projection and `gate[row]` its gate logit, both T = bf16. The gate and the
/// product round to T at each step MLX's bf16 Sigmoid and Multiply do, so the sum equals the three-op chain's.
pub const REDUCE_GATED_SHARED_SOURCE: [:0]const u8 = blk: {
    const stores =
        \\  y[yb + lane] = T(a0);
        \\  y[yb + lane + 32u] = T(a1);
        \\  y[yb + lane + 64u] = T(a2);
        \\  y[yb + lane + 96u] = T(a3);
    ;
    const r0 = metalReplaceFound(REDUCE_SOURCE, "    y[yb + c] = T(a);",
        \\    const T lg = gate[row];
        \\    const T ex = T(metal::precise::exp(float(metal::abs(lg))));
        \\    const T rc = T(1.0f / float(T(1.0f + float(ex))));
        \\    const float sig = float(lg < T(0.0f) ? rc : T(1.0f - float(rc)));
        \\    y[yb + c] = T(float(T(a)) + float(T(sig * float(shared[yb + c]))));
    );
    break :blk metalReplaceFound(r0, stores,
        \\  const T lg = gate[row];
        \\  const T ex = T(metal::precise::exp(float(metal::abs(lg))));
        \\  const T rc = T(1.0f / float(T(1.0f + float(ex))));
        \\  const float sig = float(lg < T(0.0f) ? rc : T(1.0f - float(rc)));
        \\  y[yb + lane] = T(float(T(a0)) + float(T(sig * float(shared[yb + lane]))));
        \\  y[yb + lane + 32u] = T(float(T(a1)) + float(T(sig * float(shared[yb + lane + 32u]))));
        \\  y[yb + lane + 64u] = T(float(T(a2)) + float(T(sig * float(shared[yb + lane + 64u]))));
        \\  y[yb + lane + 96u] = T(float(T(a3)) + float(T(sig * float(shared[yb + lane + 96u]))));
    );
};

const FunnelArm = enum { pair, fused_mid_down, prepared_down, nax, simdmat };
var funnel_engaged: [5]bool = @splat(false);

fn logFunnel(on: bool, n: u32, arm: FunnelArm, dtype: mlx.mlx_dtype) void {
    if (!on or funnel_engaged[@backingInt(arm)]) return;
    funnel_engaged[@backingInt(arm)] = true;
    log.info("[exl3] n{d} funnel engaged arm={s} codebook={s} dtype={s} window={d}\n", .{ n, @tagName(arm), @tagName(active_decode.codebook), @tagName(dtype), active_decode.window.bits() });
}

var pair_gemv_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var pair_gemv_grouped_kernel: GroupedSlots = @splat(kernel_src.no_kernels);
var mid_kernel: ?mlx.mlx_fast_metal_kernel = null;
var mid_i8_kernel: ?mlx.mlx_fast_metal_kernel = null;
var reduce_kernel: ?mlx.mlx_fast_metal_kernel = null;
var reduce_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var reduce_shared_lead_kernel: ?mlx.mlx_fast_metal_kernel = null;
var reduce_gated_shared_kernel: ?mlx.mlx_fast_metal_kernel = null;
var down_fused_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

pub fn getNamedKernel(slot: *?mlx.mlx_fast_metal_kernel, name: [*:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8, header: [:0]const u8) !mlx.mlx_fast_metal_kernel {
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

pub fn applyOuts(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, n_out: usize) !mlx.mlx_vector_array {
    return applyOutsAs(s, kernel, inputs, cfg, n_out, null);
}

/// `applyOuts` with output 0 written over `into` on the engine stream (`mlx.kernelApplyInto`).
pub fn applyOutsInto(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, n_out: usize, into: mlx.mlx_array) !mlx.mlx_vector_array {
    return applyOutsAs(s, kernel, inputs, cfg, n_out, into);
}

fn applyOutsAs(s: mlx.mlx_stream, kernel: mlx.mlx_fast_metal_kernel, inputs: []const mlx.mlx_array, cfg: mlx.mlx_fast_metal_kernel_config, n_out: usize, into: ?mlx.mlx_array) !mlx.mlx_vector_array {
    fused_dispatches += 1;
    const inputs_vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    errdefer _ = mlx.mlx_vector_array_free(outputs_vec);
    const host_on = applyUbenchOn();
    const io = std.Io.Threaded.global_single_threaded.io();
    var sw = if (host_on) io_util.Stopwatch.init(io) else undefined;
    if (into) |dst| {
        try mlx.check(mlx.kernelApplyInto(&outputs_vec, kernel, inputs_vec, cfg, s, dst) orelse return error.TensorUnsupported);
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
    const tsh = mlx.getShape(tg);
    const ush = mlx.getShape(tu);
    const rate = try packedRate(tsh[tsh.len - 1]);
    if (ush[ush.len - 1] != tsh[tsh.len - 1]) return error.BadExl3Shape;
    const funnel = gemvLayout(@divExact(out_dim, 16));
    const group: c_int = if (funnel.funnel) group_ask else 0;
    const layout = groupedLayout(funnel, group);
    const cfg = try pairGemvConfig(in_dim, out_dim, nslots, topk, rate, layout, group);
    const ins = [_][*:0]const u8{ "x", "suhg", "suhu", "tg", "tu", "slots" };
    const outs = [_][*:0]const u8{ "yg", "yu" };
    const kernel = if (group > 0)
        try groupedKernel(&pair_gemv_grouped_kernel, "sushi_exl3_pair_gemv_grouped", &ins, &outs, pairGroupedSource, group)
    else
        try kernel_src.codebookKernel(&pair_gemv_kernel, "sushi_exl3_pair_gemv", &ins, &outs, PAIR_GEMV_SOURCE);
    logGroupedEngaged(group);
    const ov = try applyOuts(s, kernel, &.{ x, suhg, suhu, tg, tu, slots }, cfg, 2);
    logFunnel(layout.funnel, rate.n, .pair, mlx.mlx_array_dtype(x));
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    var b = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(b);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    try mlx.check(mlx.mlx_vector_array_get(&b, ov, 1));
    return .{ a, b };
}

pub fn midSwigluPrep(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int) !mlx.mlx_array {
    return midSwigluPrepWithLimit(s, ig, iu, svhg, svhu, suhd, slots, dim, nslots, 0);
}

pub fn midSwigluPrepWithLimit(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, limit: c_int) !mlx.mlx_array {
    const key = MidKey{ .dim = dim, .nslots = nslots, .limit = limit };
    const cfg = mid_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        const blocks = @divExact(dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 128 * blocks, @divTrunc(nslots + 31, 32), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "CLAMP_LIMIT", limit));
        mid_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "ig", "iu", "svhg", "svhu", "suhd", "slots" };
    const outs = [_][*:0]const u8{"yd"};
    const kernel = try getNamedKernel(&mid_kernel, "sushi_exl3_mid_swiglu", &ins, &outs, MID_MULTI_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ ig, iu, svhg, svhu, suhd, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}

pub fn midSwigluPrepWithLimitI8(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, limit: c_int) !PreparedI8 {
    if (dim <= 0 or @rem(dim, 128) != 0) return error.BadExl3Shape;
    const grid_y = try gridSlotsY(nslots);
    const key = MidKey{ .dim = dim, .nslots = nslots, .limit = limit };
    const cfg = mid_i8_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const q_sh = [_]c_int{ nslots, dim };
        const s_sh = [_]c_int{ nslots, @divExact(dim, 128) };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &q_sh, 2, .int8));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &s_sh, 2, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, dim, grid_y, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "CLAMP_LIMIT", limit));
        mid_i8_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "ig", "iu", "svhg", "svhu", "suhd", "slots" };
    const outs = [_][*:0]const u8{ "yd", "yd_s" };
    const kernel = try getNamedKernel(&mid_i8_kernel, "sushi_exl3_mid_swiglu_i8", &ins, &outs, MID_MULTI_I8_SOURCE, "");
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

pub fn downFinishReduceWithShared(s: mlx.mlx_stream, inner: mlx.mlx_array, svh: mlx.mlx_array, slots: mlx.mlx_array, scores: mlx.mlx_array, out_dim: c_int, rows: c_int, topk: c_int, out_dtype: mlx.mlx_dtype, shared: ?mlx.mlx_array, gate: ?mlx.mlx_array, shared_leads: bool) !mlx.mlx_array {
    if (topk < 1 or topk > REDUCE_MAX_TOPK) return error.Exl3TopkUnsupported;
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
            const kernel = try getNamedKernel(&reduce_gated_shared_kernel, "sushi_exl3_down_reduce_gated_shared", &gated_ins, &outs, REDUCE_GATED_SHARED_SOURCE, "");
            break :blk try applyOuts(s, kernel, &.{ inner, svh, slots, scores, value, logit }, cfg, 1);
        }
        if (shared_leads) {
            // MLX encodes inputs in order: a serial decode layer then runs its shared chain before the routed one.
            const lead_ins = [_][*:0]const u8{"shared"} ++ ins;
            const kernel = try getNamedKernel(&reduce_shared_lead_kernel, "sushi_exl3_down_reduce_shared_lead", &lead_ins, &outs, REDUCE_SHARED_SOURCE, "");
            break :blk try applyOuts(s, kernel, &.{ value, inner, svh, slots, scores }, cfg, 1);
        }
        const shared_ins = ins ++ [_][*:0]const u8{"shared"};
        const kernel = try getNamedKernel(&reduce_shared_kernel, "sushi_exl3_down_reduce_shared", &shared_ins, &outs, REDUCE_SHARED_SOURCE, "");
        break :blk try applyOuts(s, kernel, &.{ inner, svh, slots, scores, value }, cfg, 1);
    } else blk: {
        const kernel = try getNamedKernel(&reduce_kernel, "sushi_exl3_down_reduce", &ins, &outs, REDUCE_SOURCE, "");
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
        try getNamedKernel(&token_pair_prepare_kernel, "sushi_exl3_token_pair_prepare", &ins, &outs, TOKEN_PAIR_PREPARE_MULTI_SOURCE, "")
    else
        try getNamedKernel(&token_pair_unsorted_kernel, "sushi_exl3_token_pair_unsorted", ins[0..4], &outs, metalReplaceFound(TOKEN_PAIR_PREPARE_MULTI_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"), "");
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
    if (in_dim <= 0 or @rem(in_dim, 128) != 0 or topk <= 0) return error.BadExl3Shape;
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
        try getNamedKernel(&token_pair_prepare_i8_kernel, "sushi_exl3_token_pair_prepare_i8", &ins, &outs, TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE, "")
    else
        try getNamedKernel(&token_pair_unsorted_i8_kernel, "sushi_exl3_token_pair_unsorted_i8", ins[0..4], &outs, metalReplaceFound(TOKEN_PAIR_PREPARE_MULTI_I8_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"), "");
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

fn scatterSorted(s: mlx.mlx_stream, x: mlx.mlx_array, order: mlx.mlx_array, dim: c_int, nslots: c_int) !mlx.mlx_array {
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
    const kernel = try getNamedKernel(&token_scatter_kernel, "sushi_exl3_token_scatter", &ins, &outs, TOKEN_SCATTER_SOURCE, "");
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

fn decodeGroupFor(prepared: bool, hidden: c_int, inter: c_int, rows: c_int, nslots: c_int) c_int {
    return policy.uniformDecodeGroup(.{ .hidden = hidden, .inter = inter }, rows, nslots, prepared, uniformOverrides());
}

fn uniformOverrides() policy.Overrides {
    return .{
        .group = group_force,
        .prepared_mid = prepared_mid_force,
        .funnel_off = funnel_off_for_test,
        .grouped_off = grouped_off_for_test,
        .pair_selfprep = pair_selfprep_for_test,
        .gemm_nax_failed = gemm_nax_failed,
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
        break :blk try pairGemvPrepared(s, prep, gate_t, up_t, slots, hidden, inter, nslots, topk, group);
    } else try pairGemv(s, x, gate_suh, up_suh, gate_t, up_t, slots, hidden, inter, nslots, topk, group);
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
        const y = try downGemvPreparedMid(s, inners[0], inners[1], down_t, gate_svh, up_svh, down_suh, slots, inter, hidden, nslots, group);
        if (!prepared_mid_engaged) {
            prepared_mid_engaged = true;
            log.info("[exl3-decode] prepared mid engaged dtype=bfloat16 middle=f16 after down-input Hadamard\n", .{});
        }
        break :blk y;
    } else try downGemvFusedMid(s, inners[0], inners[1], down_t, gate_svh, up_svh, down_suh, slots, inter, hidden, nslots);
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
                log.info("[exl3-apply] host {d:.3} ms n={d} us/apply={d:.1}\n", .{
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

fn repeatRows(s: mlx.mlx_stream, x: mlx.mlx_array, rows: c_int, topk: c_int) !mlx.mlx_array {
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
pub var prefill_calls: u64 = 0;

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
    const xsh = mlx.getShape(x);
    const rows = xsh[0];
    const hidden = xsh[1];
    const nslots = rows * topk;
    prefill_calls += 1;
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
    const win = gemmWindowRows();
    const aligned = gemmWindowAligned();
    const gt = mlx.getShape(gate_t);
    const engine_gpu_meta = host_side.of(s) == 1 and
        gt[0] >= 1 and gt[0] <= sorted_windows.GPU_WINDOW_MAX_EXPERTS and
        @rem(hidden, 128) == 0 and topk >= 1 and topk <= REDUCE_MAX_TOPK;
    const optimized = (window_meta orelse (engine_gpu_meta or sorted_windows.gpuWindowPrefillOn(hidden, gt[2] * 16, gt[0], topk))) and aligned;
    const metadata: ?sorted_windows.GpuWindowTable = if (optimized) try sorted_windows.buildGpuWindowTable(s, sorted_slots, order_i, nslots, win, gt[0]) else null;
    defer if (metadata) |m| {
        _ = mlx.mlx_array_free(m.inverse);
    };
    const tab = if (metadata) |m| m.table else try gemmWindowTable(s, sorted_slots, nslots, win, aligned);
    defer _ = mlx.mlx_array_free(tab.starts);
    defer _ = mlx.mlx_array_free(tab.nlives);
    var g_inner: ?mlx.mlx_array = try innerGemmSortedTable(s, prep0.?, gate_t, sorted_slots, win, aligned, tab);
    _ = mlx.mlx_array_free(prep0.?);
    prep0 = null;
    defer if (g_inner) |a| {
        _ = mlx.mlx_array_free(a);
    };
    try stageEval(g_inner.?, "gemm_gate");
    var u_inner: ?mlx.mlx_array = try innerGemmSortedTable(s, prep1.?, up_t, sorted_slots, win, aligned, tab);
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
    const d_inner = try innerGemmSortedTable(s, down_x.?, down_t, sorted_slots, win, aligned, tab);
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

fn clampedWindowTable(s: mlx.mlx_stream, ids: mlx.mlx_array, order: mlx.mlx_array, n: c_int, win: c_int, experts: c_int, aligned: bool) !sorted_windows.GpuWindowTable {
    if (aligned and experts > 0 and experts <= sorted_windows.GPU_WINDOW_MAX_EXPERTS)
        return sorted_windows.buildGpuWindowTable(s, ids, order, n, win, experts);
    return .{ .table = try gemmWindowTable(s, ids, n, win, aligned), .inverse = .{ .ctx = null } };
}

pub fn moeSwigluClamped(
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
) !mlx.mlx_array {
    return moeSwigluClampedWithShared(s, x, gate_t, gate_suh, gate_svh, up_t, up_suh, up_svh, down_t, down_suh, down_svh, slots, scores, topk, limit, out_dtype, null);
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
    const sh = mlx.getShape(x);
    const rows = sh[0];
    const hidden = sh[1];
    const nslots = rows * topk;
    if (rows <= DECODE_ROWS_MAX) {
        const pair = (try laneClampedPair(s, x, gate_t, up_t, gate_suh, up_suh, slots, hidden, rows, topk)) orelse blk: {
            const prep = try pairPrepareFromTokens(s, x, gate_suh, up_suh, slots, null, hidden, nslots, topk);
            const prep_g = prep[0];
            const prep_u = prep[1];
            defer _ = mlx.mlx_array_free(prep_g);
            defer _ = mlx.mlx_array_free(prep_u);
            break :blk (try indexedPairCoopF16(s, prep_g, prep_u, gate_t, up_t, slots)) orelse fallback: {
                const gate = try indexedGemvCoopF16(s, prep_g, gate_t, slots);
                errdefer _ = mlx.mlx_array_free(gate);
                break :fallback [2]mlx.mlx_array{ gate, try indexedGemvCoopF16(s, prep_u, up_t, slots) };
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
            if (out_dtype == .bfloat16 and active_decode.codebook.servesLaneFastPaths() and
                gs[3] == us[3] and gs[3] == ds[3] and laneServesRate(gs[3]))
            {
                const prepared = try downLanePrepare(s, gate, up, gate_svh, up_svh, down_suh, slots, mlx.getShape(gate)[1], nslots, limit);
                defer _ = mlx.mlx_array_free(prepared);
                lane_decode_dispatches += 1;
                break :blk try downLaneCoopWith(s, prepared, down_t, slots, rows == 1 and oneRowCoopServes(ds[1], ds[2]));
            }
            const prepared = try midSwigluPrepWithLimit(s, gate, up, gate_svh, up_svh, down_suh, slots, mlx.getShape(gate)[1], nslots, limit);
            defer _ = mlx.mlx_array_free(prepared);
            break :blk try indexedGemvCoopF16(s, prepared, down_t, slots);
        };
        defer _ = mlx.mlx_array_free(down);
        if (shared) |value| return downFinishReduceWithShared(s, down, down_svh, slots, scores, hidden, rows, topk, out_dtype, value, null, true);
        return downFinishReduce(s, down, down_svh, slots, scores, hidden, rows, topk, out_dtype);
    }
    if (shared != null) return error.Exl3SharedNeedsDecodeRows;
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
    const gate = try innerGemmSortedTable(s, prep[0], gate_t, sorted_slots, win, aligned, tab);
    defer _ = mlx.mlx_array_free(gate);
    const up = try innerGemmSortedTable(s, prep[1], up_t, sorted_slots, win, aligned, tab);
    defer _ = mlx.mlx_array_free(up);
    const prepared = try midSwigluPrepWithLimit(s, gate, up, gate_svh, up_svh, down_suh, sorted_slots, mlx.getShape(gate)[1], nslots, limit);
    defer _ = mlx.mlx_array_free(prepared);
    const down = try innerGemmSortedTable(s, prepared, down_t, sorted_slots, win, aligned, tab);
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
    const kbits = exl3.kFromPackedDim(packed_n) orelse return error.BadExl3Shape;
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

test "exl3 packedRate reads n from the last dim and refuses outside K1..K8" {
    const t = std.testing;
    try t.expectEqual(@as(u32, 32), (try packedRate(32)).n);
    try t.expectEqual(@as(u32, 40), (try packedRate(40)).n);
    try t.expectEqual(@as(u32, 44), (try packedRate(44)).n);
    try t.expectEqual(@as(u32, 48), (try packedRate(48)).n);
    try t.expectEqual(@as(u32, 64), (try packedRate(64)).n);
    try t.expectError(error.BadExl3Shape, packedRate(14));
    try t.expectError(error.BadExl3Shape, packedRate(41));
    try t.expectError(error.BadExl3Shape, packedRate(130));
}

fn indexedParityStats(rate: exl3.Rate, in_dim: usize, out_dim: usize, e: usize, topk: usize, seed: u64, dec: exl3.Decode, mutate: Exl3Mutation) !Exl3GemmParityStats {
    setDecodeParams(dec);
    defer setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const packed_n = rate.halfwords();
    const in_tiles = in_dim / 16;
    const out_tiles = out_dim / 16;
    const tile_n = in_tiles * out_tiles * packed_n;
    const stacked = try alloc.alloc(u16, e * tile_n);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const xh = try alloc.alloc(u16, topk * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % e);
    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(topk), @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(e), @intCast(in_tiles), @intCast(out_tiles), @intCast(packed_n) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr_arr);
    const slots = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);
    const got = try indexedGemvCoopF16(s, x_arr, tr_arr, slots);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    if (mutate == .codeword) stacked[tile_n / 2] ^= 0x40;
    return measureInnerGemmParity(alloc, s, src[0 .. topk * out_dim], xh, slots_h, stacked, in_dim, out_dim, rate, mutatedDecode(dec, mutate));
}

fn indexedParity(rate: exl3.Rate, in_dim: usize, out_dim: usize, e: usize, topk: usize, seed: u64, dec: exl3.Decode) !void {
    try reportGemmParity(try indexedParityStats(rate, in_dim, out_dim, e, topk, seed, dec, .none));
}

test "exl3 K3.5 cooperative indexed GEMV matches host tile decode, its lanes that need a third word among them" {
    try indexedParity(.{ .n = 56 }, 256, 256, 4, 6, 5601, PAIR1_W16);
    try indexedParity(.{ .n = 56 }, 256, 256, 4, 6, 5602, .{ .codebook = .mcg, .window = .w12 });
}

test "exl3 K3 cooperative indexed GEMV matches host MUL1 tile decode" {
    try indexedParity(exl3.Rate.fromK(3), 128, 128, 4, 10, 17, .mul1);
}

test "exl3 K2 cooperative indexed GEMV matches host MUL1 tile decode" {
    try indexedParity(exl3.Rate.fromK(2), 128, 128, 4, 10, 19, .mul1);
}

test "exl3 K3 cooperative indexed GEMV matches host MUL1 on production shape" {
    try indexedParity(exl3.Rate.fromK(3), 2560, 640, 4, 10, 23, .mul1);
}

test "exl3 K2 cooperative indexed GEMV matches host MUL1 on production shape" {
    try indexedParity(exl3.Rate.fromK(2), 2560, 640, 4, 10, 29, .mul1);
}

test "exl3 verify group union unique vs assignment count" {
    const t = std.testing;
    var eids: [20]u32 = undefined;
    var i: usize = 0;
    while (i < 10) : (i += 1) eids[i] = @intCast(i);
    i = 0;
    while (i < 10) : (i += 1) eids[10 + i] = @intCast(100 + i);
    try t.expectEqual(@as(u32, 20), unionUnique(&eids));
    i = 0;
    while (i < 10) : (i += 1) eids[10 + i] = @intCast(i);
    try t.expectEqual(@as(u32, 10), unionUnique(&eids));
    i = 0;
    while (i < 10) : (i += 1) eids[10 + i] = @intCast(7 + i);
    try t.expectEqual(@as(u32, 17), unionUnique(&eids));
    var counts: [512]u32 = @splat(0);
    const u = unionMultiplicity(&eids, &counts);
    try t.expectEqual(@as(u32, 17), u);
    try t.expectEqual(@as(u32, 1), counts[0]);
    try t.expectEqual(@as(u32, 2), counts[7]);
    try t.expectEqual(@as(u32, 2), counts[9]);
    try t.expectEqual(@as(u32, 1), counts[16]);
}

test "exl3 buildRuns groups sorted expert ids" {
    const t = std.testing;
    const ids = [_]u32{ 3, 3, 3, 7, 7, 1 };
    const runs = try buildRuns(t.allocator, &ids);
    defer t.allocator.free(runs.start);
    defer t.allocator.free(runs.len);
    defer t.allocator.free(runs.eid);
    try t.expectEqual(@as(u32, 3), runs.n);
    try t.expectEqual(@as(u32, 0), runs.start[0]);
    try t.expectEqual(@as(u32, 3), runs.len[0]);
    try t.expectEqual(@as(u32, 3), runs.eid[0]);
    try t.expectEqual(@as(u32, 3), runs.start[1]);
    try t.expectEqual(@as(u32, 2), runs.len[1]);
    try t.expectEqual(@as(u32, 7), runs.eid[1]);
    try t.expectEqual(@as(u32, 5), runs.start[2]);
    try t.expectEqual(@as(u32, 1), runs.len[2]);
    try t.expectEqual(@as(u32, 1), runs.eid[2]);
}

test "exl3 row count is the leading dims, not the activation width" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), rowsOfShape(&[_]c_int{2560}));
    try t.expectEqual(@as(usize, 2), rowsOfShape(&[_]c_int{ 2, 2560 }));
    try t.expectEqual(@as(usize, 6), rowsOfShape(&[_]c_int{ 2, 3, 2560 }));
    try t.expect(!usesPrefillArm(rowsOfShape(&[_]c_int{ 16, 1, 2560 })));
    try t.expect(usesPrefillArm(rowsOfShape(&[_]c_int{ 17, 1, 2560 })));
    try t.expect(!usesPrefillArm(rowsOfShape(&[_]c_int{ 4, 2560 })));
}

test "exl3 prefill arm is used only above 16 rows" {
    const t = std.testing;
    try t.expect(!usesPrefillArm(1));
    try t.expect(!usesPrefillArm(2));
    try t.expect(!usesPrefillArm(16));
    try t.expect(usesPrefillArm(17));
    try t.expect(usesPrefillArm(512));
}

test "exl3 K4 cooperative indexed GEMV matches host MUL1 tile decode" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t_off: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t_end: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t_off..t_end]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 10;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(17);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, topk * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(topk), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const got = try indexedGemvCoopF16(s, x_arr, tr_arr, slots);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. topk * dim], xh, slots_h, stacked, dim, dim, exl3.Rate.fromK(4), .mul1);
}

/// Two renderings of the same chain agree to `bar` in relative RMS. The chains
/// differ in where they round to f16, so the bar is an envelope, never bytes.
fn expectRelRms(got: []const f16, want: []const f16, bar: f64) !void {
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (got, want) |g, w| {
        const a: f64 = @floatCast(g);
        const b: f64 = @floatCast(w);
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.TestExpectedEqual;
        ss += (a - b) * (a - b);
        ref += b * b;
    }
    const rel = @sqrt(ss / @max(ref, 1e-20));
    if (rel < bar) return;
    std.debug.print("exl3 rel_rms {d:.6} over bar {d:.6}\n", .{ rel, bar });
    return error.TestExpectedEqual;
}

/// What a GEMM/GEMV arm's output may differ from the exact dot product of the
/// same decoded weights.
///
/// A trellis dot product cancels: the result lands about four orders below
/// sum|w_i x_i|, so a bar written against the RESULT measures noise and passes
/// or fails on the seed. Every bar here is relative to the SUMMANDS, which is
/// the scale the arithmetic runs at.
const Exl3GemmParity = struct {
    /// f16 unit roundoff. An arm rounds its result to f16 exactly once and
    /// |result| <= sum|w_i x_i|, so that store costs at most U_F16 of the sum.
    const U_F16: f64 = 0x1p-11;
    /// f32 unit roundoff. Every arm accumulates its products in f32 planes, so
    /// a `depth`-long accumulation costs at most depth * U_F32 of the sum.
    const U_F32: f64 = 0x1p-24;
    /// How much of the composite's RMS error the arm may carry.
    const RMS_FACTOR: f64 = 3.0;

    /// Ceiling on one element's error as a fraction of sum|w_i x_i|.
    fn elemCeiling(depth: usize) f64 {
        return U_F16 + @as(f64, @floatFromInt(depth)) * U_F32;
    }
};

/// A defect injected between the arm and its reference, so the bar is shown to
/// FAIL on a wrong arm and not only to pass on a right one. `.none` is the
/// real test; the others make the arm's decode disagree with the reference's
/// exactly as a miscoded kernel would.
const Exl3Mutation = enum {
    none,
    /// The arm reads the codeword window the pack names, the reference reads
    /// another — the same defect as a kernel built for the wrong mask.
    window,
    /// One bit of one trellis halfword, which moves the weights whose sliding
    /// window covers it.
    codeword,
};

fn mutatedDecode(dec: exl3.Decode, mutate: Exl3Mutation) exl3.Decode {
    if (mutate != .window) return dec;
    return .{ .codebook = dec.codebook, .window = if (dec.window == .w16) .w15 else .w16, .table = dec.table };
}

/// Why a GEMM parity check failed, or null when it passed. Pure, so the
/// decision is unit-testable without a GPU.
pub const Exl3GemmParityFail = enum { nonfinite, gross_element, systematic };

pub fn exl3GemmParityVerdict(
    finite: bool,
    kern_max: f64,
    rms_kern: f64,
    rms_comp: f64,
    ceiling: f64,
) ?Exl3GemmParityFail {
    if (!finite) return .nonfinite;
    if (kern_max > ceiling) return .gross_element;
    // A zero composite RMS means f16 represents every truth exactly on this
    // data; the arm then owes the same, which is the strictest reading.
    if (rms_kern > Exl3GemmParity.RMS_FACTOR * rms_comp) return .systematic;
    return null;
}

const Exl3GemmParityStats = struct {
    n: usize = 0,
    finite: bool = true,
    kern_max: f64 = 0,
    comp_max: f64 = 0,
    rms_kern: f64 = 0,
    rms_comp: f64 = 0,
    ceiling: f64 = 0,
};

/// Every expert's trellis decoded into a dense `[E, in_dim, out_dim]` f16
/// bank — the one decode both the truth and the composite read.
fn dequantStacked(
    alloc: std.mem.Allocator,
    stacked: []const u16,
    in_dim: usize,
    out_dim: usize,
    rate: exl3.Rate,
    dec: exl3.Decode,
) ![]u16 {
    const in_tiles = in_dim / 16;
    const out_tiles = out_dim / 16;
    const packed_n = rate.halfwords();
    const tile_n = in_tiles * out_tiles * packed_n;
    const w = try alloc.alloc(u16, (stacked.len / tile_n) * in_dim * out_dim);
    var tile_w: [exl3.TILE_VALUES]u16 = undefined;
    for (0..stacked.len / tile_n) |e| {
        const trellis = stacked[e * tile_n ..][0..tile_n];
        for (0..in_tiles) |tk| {
            for (0..out_tiles) |tn| {
                exl3.decodeTile(trellis[(tk * out_tiles + tn) * packed_n ..][0..packed_n], rate, dec, &tile_w);
                for (0..16) |r| {
                    const row = w[e * in_dim * out_dim + (tk * 16 + r) * out_dim ..];
                    for (0..16) |c| row[tn * 16 + c] = tile_w[r * 16 + c];
                }
            }
        }
    }
    return w;
}

/// Score one arm's output and mlx's own f16 matmul over the same decoded
/// weights, both against the exact dot product of those weights. Never
/// kernel-vs-kernel: the composite supplies a SCALE for the aggregate, never
/// a per-element answer.
fn measureInnerGemmParity(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    got: []const f16,
    xh: []const u16,
    eids: []const u32,
    stacked: []const u16,
    in_dim: usize,
    out_dim: usize,
    rate: exl3.Rate,
    dec: exl3.Decode,
) !Exl3GemmParityStats {
    const w = try dequantStacked(alloc, stacked, in_dim, out_dim, rate, dec);
    return measureInnerGemmParityOn(alloc, s, got, xh, eids, w, in_dim, out_dim);
}

/// The same verdict against a weight bank the caller already holds — a
/// reference decode, where the bar must not be our own decoder's output.
fn measureInnerGemmParityOn(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    got: []const f16,
    xh: []const u16,
    eids: []const u32,
    w: []const u16,
    in_dim: usize,
    out_dim: usize,
) !Exl3GemmParityStats {
    const rows = eids.len;
    const w_arr = try host_side.made(mlx.mlx_array_new_data(w.ptr, &[_]c_int{ @intCast(w.len / (in_dim * out_dim)), @intCast(in_dim), @intCast(out_dim) }, 3, .float16));
    defer _ = mlx.mlx_array_free(w_arr);
    const eid_arr = try host_side.made(mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(eid_arr);
    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), 1, @intCast(in_dim) }, 3, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    var w_sel = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_sel);
    try mlx.check(mlx.mlx_take_axis(&w_sel, w_arr, eid_arr, 0, s));
    var comp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp);
    try mlx.check(mlx.mlx_matmul(&comp, x_arr, w_sel, s));
    var comp_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp_c);
    try mlx.check(mlx.mlx_contiguous(&comp_c, comp, false, s));
    try mlx.check(mlx.mlx_array_eval(comp_c));
    const comp_h = mlx.mlx_array_data_float16(comp_c) orelse return error.F16Unreadable;

    const truth = try alloc.alloc(f64, out_dim);
    const amag = try alloc.alloc(f64, out_dim);
    var st = Exl3GemmParityStats{ .n = rows * out_dim, .ceiling = Exl3GemmParity.elemCeiling(in_dim) };
    var se_k: f64 = 0;
    var se_c: f64 = 0;
    for (0..rows) |r| {
        @memset(truth, 0);
        @memset(amag, 0);
        const wb = w[@as(usize, eids[r]) * in_dim * out_dim ..];
        for (0..in_dim) |k| {
            // An f16 product is exact in f64, so this sum IS the dot product.
            const xv: f64 = exl3.f16BitsToF32(xh[r * in_dim + k]);
            const wrow = wb[k * out_dim ..][0..out_dim];
            for (0..out_dim) |o| {
                const p = xv * @as(f64, exl3.f16BitsToF32(wrow[o]));
                truth[o] += p;
                amag[o] += @abs(p);
            }
        }
        for (0..out_dim) |o| {
            const g: f64 = @floatCast(got[r * out_dim + o]);
            const c: f64 = @floatCast(comp_h[r * out_dim + o]);
            if (!std.math.isFinite(g) or !std.math.isFinite(c) or !std.math.isFinite(truth[o])) {
                st.finite = false;
                return st;
            }
            const denom = if (amag[o] > 0) amag[o] else 1.0;
            const ek = @abs(g - truth[o]) / denom;
            const ec = @abs(c - truth[o]) / denom;
            st.kern_max = @max(st.kern_max, ek);
            st.comp_max = @max(st.comp_max, ec);
            se_k += ek * ek;
            se_c += ec * ec;
        }
    }
    const n: f64 = @floatFromInt(rows * out_dim);
    st.rms_kern = @sqrt(se_k / n);
    st.rms_comp = @sqrt(se_c / n);
    return st;
}

/// The verdict on measured stats, with one failure line naming both sides and
/// the bars.
pub fn reportGemmParity(st: Exl3GemmParityStats) !void {
    if (exl3GemmParityVerdict(st.finite, st.kern_max, st.rms_kern, st.rms_comp, st.ceiling)) |why| {
        std.debug.print(
            "exl3 GEMM parity FAIL ({s}): n={d} kernel max={d:.7} rms={d:.7}; composite max={d:.7} rms={d:.7}; " ++
                "bars: max<={d:.7} rms<={d:.1}x\n",
            .{ @tagName(why), st.n, st.kern_max, st.rms_kern, st.comp_max, st.rms_comp, st.ceiling, Exl3GemmParity.RMS_FACTOR },
        );
        return error.TestExpectedApproxEq;
    }
}

fn expectInnerGemmParity(
    alloc: std.mem.Allocator,
    s: mlx.mlx_stream,
    got: []const f16,
    xh: []const u16,
    eids: []const u32,
    stacked: []const u16,
    in_dim: usize,
    out_dim: usize,
    rate: exl3.Rate,
    dec: exl3.Decode,
) !void {
    try reportGemmParity(try measureInnerGemmParity(alloc, s, got, xh, eids, stacked, in_dim, out_dim, rate, dec));
}

test "exl3GemmParityVerdict: cancellation noise passes, a wrong weight or a systematic drift does not" {
    const ceiling = Exl3GemmParity.elemCeiling(128);
    // The arm's own rounding: a worst element inside the f16 store's share of
    // the bar, an RMS that matches the composite's.
    try std.testing.expect(exl3GemmParityVerdict(true, 2.19e-4, 2.65e-5, 2.65e-5, ceiling) == null);
    // One decoded weight wrong moves a single element far past the ceiling
    // while the RMS barely stirs: the element bar is the one that sees it.
    try std.testing.expectEqual(
        Exl3GemmParityFail.gross_element,
        exl3GemmParityVerdict(true, 8.0e-3, 2.7e-5, 2.65e-5, ceiling).?,
    );
    // Noisier everywhere without one gross element: the RMS ratio sees it.
    try std.testing.expectEqual(
        Exl3GemmParityFail.systematic,
        exl3GemmParityVerdict(true, 4.0e-4, 1.0e-4, 2.65e-5, ceiling).?,
    );
    try std.testing.expectEqual(
        Exl3GemmParityFail.nonfinite,
        exl3GemmParityVerdict(false, 0, 0, 0, ceiling).?,
    );
    // An arm better than the composite is never a failure.
    try std.testing.expect(exl3GemmParityVerdict(true, 1.0e-5, 1.0e-6, 2.65e-5, ceiling) == null);
    // The ceiling follows the accumulation depth.
    try std.testing.expect(Exl3GemmParity.elemCeiling(2560) > ceiling);
}

test "exl3 K4 cooperative indexed GEMV matches host MUL1 on production shape" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: usize = 4;
    const topk: usize = 10;
    const in_dim: usize = 2560;
    const out_dim: usize = 640;
    const in_tiles = in_dim / 16;
    const out_tiles = out_dim / 16;
    const tile_n = in_tiles * out_tiles * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    var prng = std.Random.DefaultPrng.init(23);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const xh = try alloc.alloc(u16, topk * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(topk), @intCast(in_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), @intCast(in_tiles), @intCast(out_tiles), 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const got = try indexedGemvCoopF16(s, x_arr, tr_arr, slots);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. topk * out_dim], xh, slots_h, stacked, in_dim, out_dim, exl3.Rate.fromK(4), .mul1);
}

test "exl3 fused decode chain rows match N solo calls" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const suh_meta = parsed.value.object.get("suh").?.object;
    const svh_meta = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(suh_meta.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(suh_meta.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(svh_meta.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(svh_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 4;
    const rows: usize = 8;
    const tile_n = 8 * 8 * 64;
    const stacked_t = try alloc.alloc(u16, E * tile_n);
    const stacked_suh = try alloc.alloc(u16, E * dim);
    const stacked_svh = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(stacked_t[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(stacked_suh[e * dim ..][0..dim], suh_bits);
        @memcpy(stacked_svh[e * dim ..][0..dim], svh_bits);
    }
    var prng = std.Random.DefaultPrng.init(43);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, rows * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, rows * topk);
    const scores_h = try alloc.alloc(f32, rows * topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    for (scores_h) |*v| v.* = rnd.float(f32);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr = mlx.mlx_array_new_data(stacked_t.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(stacked_suh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = mlx.mlx_array_new_data(stacked_svh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(scores_h.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    pair_splits_force = 1;
    defer {
        pair_splits_force = null;
    }
    const fused = try moeSwigluFused(s, x_arr, tr, suh, svh, tr, suh, svh, tr, suh, svh, slots, scores, .float16);
    defer _ = mlx.mlx_array_free(fused);
    var c_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_f);
    try mlx.check(mlx.mlx_contiguous(&c_f, fused, false, s));
    try mlx.check(mlx.mlx_array_eval(c_f));
    const sf = mlx.mlx_array_data_float16(c_f) orelse return error.F16Unreadable;
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        const x1 = mlx.mlx_array_new_data(xh[r * dim ..][0..dim].ptr, &[_]c_int{@intCast(dim)}, 1, .float16);
        defer _ = mlx.mlx_array_free(x1);
        const sl = mlx.mlx_array_new_data(slots_h[r * topk ..][0..topk].ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(sl);
        const sc = mlx.mlx_array_new_data(scores_h[r * topk ..][0..topk].ptr, &[_]c_int{@intCast(topk)}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc);
        const solo = try moeSwigluIndexed(s, x1, tr, suh, svh, tr, suh, svh, tr, suh, svh, sl, sc);
        defer _ = mlx.mlx_array_free(solo);
        var c_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_s);
        try mlx.check(mlx.mlx_contiguous(&c_s, solo, false, s));
        try mlx.check(mlx.mlx_array_eval(c_s));
        const ss = mlx.mlx_array_data_float16(c_s) orelse return error.F16Unreadable;
        try expectRelRms(sf[r * dim ..][0..dim], ss[0..dim], 0.01);
    }
}

test "exl3 pair split clamps to one where it would cut a Hadamard block" {
    const t = std.testing;
    setPairSplitsForTest(4);
    defer setPairSplitsForTest(null);
    try t.expectEqual(@as(u32, 4), pairSplitCountFor(2048));
    try t.expectEqual(@as(u32, 1), pairSplitCountFor(1280));
    try t.expectEqual(@as(u32, 1), pairSplitCountFor(128));
}

test "exl3 pair GEMV inner planes are f32" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const suh_meta = parsed.value.object.get("suh").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(suh_meta.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(suh_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 4;
    const tile_n = 8 * 8 * 64;
    const stacked_t = try alloc.alloc(u16, E * tile_n);
    const stacked_suh = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(stacked_t[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(stacked_suh[e * dim ..][0..dim], suh_bits);
    }
    var prng = std.Random.DefaultPrng.init(47);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{@intCast(dim)}, 1, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr = mlx.mlx_array_new_data(stacked_t.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(stacked_suh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    pair_splits_force = 1;
    defer {
        pair_splits_force = null;
    }
    const inners = try pairGemv(s, x_arr, suh, suh, tr, tr, slots, @intCast(dim), @intCast(dim), @intCast(topk), @intCast(topk), 0);
    defer _ = mlx.mlx_array_free(inners[0]);
    defer _ = mlx.mlx_array_free(inners[1]);
    try mlx.check(mlx.mlx_array_eval(inners[0]));
    try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(inners[0]));
    try t.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(inners[1]));
}

test "exl3 fused rows at split-2 match N fused solo" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const suh_meta = parsed.value.object.get("suh").?.object;
    const svh_meta = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(suh_meta.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(suh_meta.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(svh_meta.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(svh_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 4;
    const rows: usize = 8;
    const tile_n = 8 * 8 * 64;
    const stacked_t = try alloc.alloc(u16, E * tile_n);
    const stacked_suh = try alloc.alloc(u16, E * dim);
    const stacked_svh = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(stacked_t[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(stacked_suh[e * dim ..][0..dim], suh_bits);
        @memcpy(stacked_svh[e * dim ..][0..dim], svh_bits);
    }
    var prng = std.Random.DefaultPrng.init(43);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, rows * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const slots_h = try alloc.alloc(u32, rows * topk);
    const scores_h = try alloc.alloc(f32, rows * topk);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % E);
    for (scores_h) |*v| v.* = rnd.float(f32);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr = mlx.mlx_array_new_data(stacked_t.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(stacked_suh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = mlx.mlx_array_new_data(stacked_svh.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(scores_h.ptr, &[_]c_int{@intCast(rows * topk)}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    pair_splits_force = 2;
    defer {
        pair_splits_force = null;
    }
    const fused = try moeSwigluFused(s, x_arr, tr, suh, svh, tr, suh, svh, tr, suh, svh, slots, scores, .float16);
    defer _ = mlx.mlx_array_free(fused);
    var c_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c_f);
    try mlx.check(mlx.mlx_contiguous(&c_f, fused, false, s));
    try mlx.check(mlx.mlx_array_eval(c_f));
    const sf = mlx.mlx_array_data_float16(c_f) orelse return error.F16Unreadable;
    var r: usize = 0;
    while (r < rows) : (r += 1) {
        const x1 = mlx.mlx_array_new_data(xh[r * dim ..][0..dim].ptr, &[_]c_int{@intCast(dim)}, 1, .float16);
        defer _ = mlx.mlx_array_free(x1);
        const sl = mlx.mlx_array_new_data(slots_h[r * topk ..][0..topk].ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(sl);
        const sc = mlx.mlx_array_new_data(scores_h[r * topk ..][0..topk].ptr, &[_]c_int{@intCast(topk)}, 1, .float32);
        defer _ = mlx.mlx_array_free(sc);
        const solo = try moeSwigluFused(s, x1, tr, suh, svh, tr, suh, svh, tr, suh, svh, sl, sc, .float16);
        defer _ = mlx.mlx_array_free(solo);
        var c_s = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(c_s);
        try mlx.check(mlx.mlx_contiguous(&c_s, solo, false, s));
        try mlx.check(mlx.mlx_array_eval(c_s));
        const ss = mlx.mlx_array_data_float16(c_s) orelse return error.F16Unreadable;
        for (0..dim) |i| {
            const a: u16 = @bitCast(sf[r * dim + i]);
            const b: u16 = @bitCast(ss[i]);
            try t.expectEqual(b, a);
        }
    }
}

test "exl3 MTP MoE rows stay on the fused decode arm" {
    const t = std.testing;
    try t.expect(!usesPrefillArm(1));
    try t.expect(!usesPrefillArm(4));
    try t.expect(!usesPrefillArm(16));
    try t.expect(usesPrefillArm(17));
}

fn sortedGemmSmallShape(dec: exl3.Decode) !void {
    setDecodeParams(dec);
    defer setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 8;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(47);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const eids = [_]u32{ 0, 0, 0, 0, 2, 2, 1, 1 };
    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = try host_side.made(mlx.mlx_array_new_data(&eids, &[_]c_int{@intCast(n)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try innerGemmSorted(s, x_arr, tr_arr, eid_a);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, &eids, stacked, dim, dim, exl3.Rate.fromK(4), dec);
}

test "exl3 sorted GEMM matches host MUL1 on small shape" {
    try sortedGemmSmallShape(.mul1);
}

test "exl3 sorted GEMM matches host MCG on small shape" {
    try sortedGemmSmallShape(.mcg);
}

test "exl3 a NAX GEMM source the Metal toolchain rejects is declined at the probe, not at prefill" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    mlx.installErrorHandler();
    try t.expect(!mlx.errorPending());
    try t.expect(buildNaxGemmKernel("this is not metal;", "", "sushi_exl3_probe_bad", mlx.gpuStream()) == null);
    try t.expect(!mlx.errorPending());
    // Exercise the regression: an earlier failed dispatch may already have
    // latched NAX off, but that must not turn this capability check into a pass.
    if (!gemmNaxAvailable()) return; // the real NAX kernel needs M5-class hardware
    const previous_failure = gemm_nax_failed;
    defer gemm_nax_failed = previous_failure;
    gemm_nax_failed = true;
    try t.expect(gemmNaxAvailable());
    try t.expect(!gemmNaxOn());
    const real = buildNaxGemmKernel(GEMM_NAX_SOURCE, kernel_src.naxHeader(.mul1, .w16), "sushi_exl3_k4_gemm_nax", mlx.gpuStream()) orelse return error.TestUnexpectedResult;
    _ = mlx.mlx_fast_metal_kernel_free(real);
    try t.expect(!mlx.errorPending());
}

test "exl3 K3 sorted GEMM matches host MUL1 on small shape" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k3;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 8;
    const tile_n = 8 * 8 * 48;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(47);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const eids = [_]u32{ 0, 0, 0, 0, 2, 2, 1, 1 };
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 48 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(&eids, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try innerGemmSorted(s, x_arr, tr_arr, eid_a);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, &eids, stacked, dim, dim, exl3.Rate.fromK(3), .mul1);
}

test "exl3 K4 sorted GEMM matches host MUL1 when a run half-fills the second block" {
    // 20-row runs put 16 rows in the first destination and 4 in the second, so
    // the second block's activation reads are the predicated ones.
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 40;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(61);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    var eids: [40]u32 = undefined;
    var i: usize = 0;
    while (i < 20) : (i += 1) eids[i] = 0;
    while (i < n) : (i += 1) eids[i] = 2;
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(&eids, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 32);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, &eids, stacked, dim, dim, exl3.Rate.fromK(4), .mul1);
}

test "exl3 K3 sorted GEMM matches host MUL1 on 20-40 row runs" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    if (!gemmNaxOn()) return error.SkipZigTest;
    const fixture = exl3.fixtures.k3;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 52;
    const tile_n = 8 * 8 * 48;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(53);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    var eids: [52]u32 = undefined;
    var i: usize = 0;
    while (i < 20) : (i += 1) eids[i] = 0;
    while (i < n) : (i += 1) eids[i] = 1;
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 48 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(&eids, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 32);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, &eids, stacked, dim, dim, exl3.Rate.fromK(3), .mul1);
}

test "exl3 sorted GEMM matches host MUL1 with the NAX arm forced off" {
    // On NAX hardware every other sorted-GEMM test takes the NAX arm (out_dim 128), so this bars the non-NAX body there.
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    if (!gemmNaxOn()) return error.SkipZigTest;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try t.expect(!gemmNaxOn());
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    const runs = [_]u32{ 7, 32, 5, 18, 40, 10 };
    var n: usize = 0;
    for (runs) |r| n += r;
    const eids = try alloc.alloc(u32, n);
    {
        var off: usize = 0;
        for (runs, 0..) |r, ei| {
            var j: usize = 0;
            while (j < r) : (j += 1) eids[off + j] = @intCast(ei % E);
            off += r;
        }
    }
    var prng = std.Random.DefaultPrng.init(0x5124);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    for ([_]bool{ true, false }) |aligned| {
        const got = try innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_a, 32, aligned);
        defer _ = mlx.mlx_array_free(got);
        var contig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(contig);
        try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
        try mlx.check(mlx.mlx_array_eval(contig));
        const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
        errdefer std.debug.print("[exl3-simd-arm] aligned={}\n", .{aligned});
        try expectInnerGemmParity(alloc, s, src[0 .. n * dim], xh, eids, stacked, dim, dim, exl3.Rate.fromK(4), .mul1);
    }
}

test "exl3 aligned GEMM reuses config across nwin" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const trellis_meta = parsed.value.object.get("trellis").?.object;
    const t0: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(trellis_meta.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const E: usize = 4;
    const dim: usize = 128;
    const n: usize = 40;
    const tile_n = 8 * 8 * 64;
    const stacked = try alloc.alloc(u16, E * tile_n);
    for (0..E) |e| @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
    var prng = std.Random.DefaultPrng.init(113);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, n * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    var long_runs: [40]u32 = undefined;
    for (&long_runs) |*v| v.* = 1;
    var short_runs: [40]u32 = undefined;
    for (&short_runs, 0..) |*v, i| v.* = @intCast(i % 4);
    try t.expect(windowStats(long_runs[0..], 32, true).nwin < windowStats(short_runs[0..], 32, true).nwin);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_long = mlx.mlx_array_new_data(&long_runs, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_long);
    const eid_short = mlx.mlx_array_new_data(&short_runs, &[_]c_int{@intCast(n)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_short);
    const a_long = try innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_long, 32, true);
    defer _ = mlx.mlx_array_free(a_long);
    try mlx.check(mlx.mlx_array_eval(a_long));
    const stride_short = try innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_short, 32, false);
    defer _ = mlx.mlx_array_free(stride_short);
    const aligned_short = try innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_short, 32, true);
    defer _ = mlx.mlx_array_free(aligned_short);
    var cs = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cs);
    var ca = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ca);
    try mlx.check(mlx.mlx_contiguous(&cs, stride_short, false, s));
    try mlx.check(mlx.mlx_contiguous(&ca, aligned_short, false, s));
    try mlx.check(mlx.mlx_array_eval(cs));
    try mlx.check(mlx.mlx_array_eval(ca));
    const as = mlx.mlx_array_data_float16(cs) orelse return error.F16Unreadable;
    const aa = mlx.mlx_array_data_float16(ca) orelse return error.F16Unreadable;
    for (0..n * dim) |j| {
        const bs: u16 = @bitCast(as[j]);
        const ba: u16 = @bitCast(aa[j]);
        try t.expectEqual(bs, ba);
    }
}

test "exl3 fused decode chain matches the indexed chain across the top-k range" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const fixture = exl3.fixtures.k4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const tm = parsed.value.object.get("trellis").?.object;
    const sm = parsed.value.object.get("suh").?.object;
    const vm = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(tm.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(tm.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(sm.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(sm.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(vm.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(vm.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 7;
    const dim: usize = 128;
    const tile_n = 8 * 8 * 64;
    const st = try alloc.alloc(u16, E * tile_n);
    const su = try alloc.alloc(u16, E * dim);
    const sv = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(st[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(su[e * dim ..][0..dim], suh_bits);
        @memcpy(sv[e * dim ..][0..dim], svh_bits);
    }
    const tr = mlx.mlx_array_new_data(st.ptr, &[_]c_int{ @intCast(E), 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    const suh = mlx.mlx_array_new_data(su.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const svh = mlx.mlx_array_new_data(sv.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    var prng = std.Random.DefaultPrng.init(131);
    const rnd = prng.random();
    // The reduce bank is per (row, k) slot: a top-k past its width silently read
    // another slot's partial. Bar is 10x the f16 floor these shapes agree at.
    for ([_]usize{ 17, 32 }) |topk| {
        const xh = try alloc.alloc(u16, dim);
        for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
        const sl = try alloc.alloc(u32, topk);
        const sc = try alloc.alloc(f32, topk);
        for (sl) |*v| v.* = rnd.uintLessThan(u32, @intCast(E));
        for (sc) |*v| v.* = rnd.float(f32);
        const xa = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{@intCast(dim)}, 1, .float16);
        defer _ = mlx.mlx_array_free(xa);
        const sa = mlx.mlx_array_new_data(sl.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(sa);
        const ca = mlx.mlx_array_new_data(sc.ptr, &[_]c_int{@intCast(topk)}, 1, .float32);
        defer _ = mlx.mlx_array_free(ca);
        const fused = try moeSwigluFused(s, xa, tr, suh, svh, tr, suh, svh, tr, suh, svh, sa, ca, .float16);
        defer _ = mlx.mlx_array_free(fused);
        const ref = try moeSwigluIndexed(s, xa, tr, suh, svh, tr, suh, svh, tr, suh, svh, sa, ca);
        defer _ = mlx.mlx_array_free(ref);
        var cf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cf);
        var cr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cr);
        try mlx.check(mlx.mlx_contiguous(&cf, fused, false, s));
        try mlx.check(mlx.mlx_contiguous(&cr, ref, false, s));
        try mlx.check(mlx.mlx_array_eval(cf));
        try mlx.check(mlx.mlx_array_eval(cr));
        const af = mlx.mlx_array_data_float16(cf) orelse return error.F16Unreadable;
        const ar = mlx.mlx_array_data_float16(cr) orelse return error.F16Unreadable;
        var ss: f64 = 0;
        var refsq: f64 = 0;
        for (0..dim) |j| {
            const a = exl3.f16BitsToF32(@bitCast(af[j]));
            const b = exl3.f16BitsToF32(@bitCast(ar[j]));
            ss += @as(f64, a - b) * @as(f64, a - b);
            refsq += @as(f64, b) * @as(f64, b);
        }
        const rel = @sqrt(ss / @max(refsq, 1e-20));
        if (!(rel < 0.01)) {
            std.debug.print("exl3 topk={d} rel_rms={d:.6}\n", .{ topk, rel });
            return error.TestExpectedEqual;
        }
    }
}

fn fusedChainMatchesHost(fixture: []const u8, rate: exl3.Rate, dec: exl3.Decode) !void {
    setDecodeParams(dec);
    defer setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const header = fixture[8 .. 8 + header_len];
    const data = fixture[8 + header_len ..];
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, header, .{});
    defer parsed.deinit();
    const tm = parsed.value.object.get("trellis").?.object;
    const sm = parsed.value.object.get("suh").?.object;
    const vm = parsed.value.object.get("svh").?.object;
    const t0: usize = @intCast(tm.get("data_offsets").?.array.items[0].integer);
    const t1: usize = @intCast(tm.get("data_offsets").?.array.items[1].integer);
    const s0: usize = @intCast(sm.get("data_offsets").?.array.items[0].integer);
    const s1: usize = @intCast(sm.get("data_offsets").?.array.items[1].integer);
    const v0: usize = @intCast(vm.get("data_offsets").?.array.items[0].integer);
    const v1: usize = @intCast(vm.get("data_offsets").?.array.items[1].integer);
    const trellis_bits = std.mem.bytesAsSlice(u16, data[t0..t1]);
    const suh_bits = std.mem.bytesAsSlice(u16, data[s0..s1]);
    const svh_bits = std.mem.bytesAsSlice(u16, data[v0..v1]);
    const E: usize = 4;
    const dim: usize = 128;
    const topk: usize = 4;
    const tile_n = 8 * 8 * rate.halfwords();
    const st = try alloc.alloc(u16, E * tile_n);
    const su = try alloc.alloc(u16, E * dim);
    const sv = try alloc.alloc(u16, E * dim);
    for (0..E) |e| {
        @memcpy(st[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(su[e * dim ..][0..dim], suh_bits);
        @memcpy(sv[e * dim ..][0..dim], svh_bits);
    }
    var prng = std.Random.DefaultPrng.init(211);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, dim);
    const xf = try alloc.alloc(f32, dim);
    for (xh, xf) |*b, *v| {
        b.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
        v.* = exl3.f16BitsToF32(b.*);
    }
    const sl = try alloc.alloc(u32, topk);
    const sc = try alloc.alloc(f32, topk);
    for (sl, 0..) |*v, i| v.* = @intCast(i % E);
    for (sc) |*v| v.* = rnd.float(f32);
    const xa = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{@intCast(dim)}, 1, .float16));
    defer _ = mlx.mlx_array_free(xa);
    const tr = try host_side.made(mlx.mlx_array_new_data(st.ptr, &[_]c_int{ @intCast(E), 8, 8, @intCast(rate.halfwords()) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr);
    const suh = try host_side.made(mlx.mlx_array_new_data(su.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh);
    const svh = try host_side.made(mlx.mlx_array_new_data(sv.ptr, &[_]c_int{ @intCast(E), @intCast(dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh);
    const sa = try host_side.made(mlx.mlx_array_new_data(sl.ptr, &[_]c_int{@intCast(topk)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(sa);
    const ca = try host_side.made(mlx.mlx_array_new_data(sc.ptr, &[_]c_int{@intCast(topk)}, 1, .float32));
    defer _ = mlx.mlx_array_free(ca);
    const fused = try moeSwigluFused(s, xa, tr, suh, svh, tr, suh, svh, tr, suh, svh, sa, ca, .float16);
    defer _ = mlx.mlx_array_free(fused);
    var cf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cf);
    try mlx.check(mlx.mlx_contiguous(&cf, fused, false, s));
    try mlx.check(mlx.mlx_array_eval(cf));
    const af = mlx.mlx_array_data_float16(cf) orelse return error.F16Unreadable;
    const want = try moeSwigluHost(alloc, xf, st, su, sv, st, su, sv, st, su, sv, sl, sc, dim, dim, rate.halfwords(), 8, 8, dec);
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (0..dim) |i| {
        const a: f64 = @floatCast(af[i]);
        const b: f64 = want[i];
        ss += (a - b) * (a - b);
        ref += b * b;
    }
    const rel = @sqrt(ss / @max(ref, 1e-20));
    if (!(rel < 0.005)) {
        std.debug.print("exl3 host oracle rel_rms={d:.6}\n", .{rel});
        return error.TestExpectedEqual;
    }
}

test "exl3 fused decode chain matches the host SwiGLU reference" {
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), .mul1);
}

test "exl3 fused decode chain matches the host SwiGLU reference under MCG" {
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), .mcg);
}

test "exl3 fused decode chain matches the host SwiGLU reference at K2.5 MCG" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, .mcg);
}

test "exl3 fused decode chain matches the host SwiGLU reference at a narrowed codeword window" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 });
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg_w12, .{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 });
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), .{ .codebook = .mul1, .window = .w14 });
}

test "exl3 fused decode chain matches the host SwiGLU reference below window 12" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, .{ .codebook = .mcg, .window = .w10 });
}

test "exl3 cooperative indexed GEMV matches host MCG tile decode at K4 K3 K2" {
    for (0..PARITY_SEEDS) |i| {
        try indexedParity(exl3.Rate.fromK(4), 128, 128, 4, 10, 23 + i, .mcg);
        try indexedParity(exl3.Rate.fromK(3), 128, 128, 4, 10, 1201 + i, .mcg);
        try indexedParity(exl3.Rate.fromK(2), 128, 128, 4, 10, 1301 + i, .mcg);
    }
}

test "exl3 cooperative indexed GEMV matches the host tile decode at a fractional rate" {
    for (0..PARITY_SEEDS) |i| {
        try indexedParity(.{ .n = 40 }, 128, 128, 4, 10, 1401 + i, .mcg);
        try indexedParity(.{ .n = 44 }, 128, 128, 4, 10, 1501 + i, .mcg);
    }
    try indexedParity(.{ .n = 40 }, 2560, 640, 4, 10, 43, .mul1);
    try indexedParity(.{ .n = 44 }, 2560, 640, 4, 10, 47, .mul1);
}

/// The w12 fixture through the Metal indexed GEMV, scored against sashimi's
/// own reference decode (the fixture's `inner`) rather than against our host
/// decoder — the one bar that certifies the narrowed-window convention on the
/// GPU end to end.
fn indexedGemvMatchesFixtureInner(fixture: []const u8, rate: exl3.Rate, dec: exl3.Decode) !void {
    setDecodeParams(dec);
    defer setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const header_len = std.mem.readInt(u64, fixture[0..8], .little);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, fixture[8 .. 8 + header_len], .{});
    defer parsed.deinit();
    const data = fixture[8 + header_len ..];
    const span = struct {
        fn of(root: std.json.Value, name: []const u8, blob: []const u8) []align(1) const u16 {
            const off = root.object.get(name).?.object.get("data_offsets").?.array.items;
            const a: usize = @intCast(off[0].integer);
            const b: usize = @intCast(off[1].integer);
            return std.mem.bytesAsSlice(u16, blob[a..b]);
        }
    };
    const trellis_bits = span.of(parsed.value, "trellis", data);
    const inner_bits = span.of(parsed.value, "inner", data);

    const E: usize = 3;
    const dim: usize = 128;
    const rows: usize = 6;
    const tile_n = 8 * 8 * rate.halfwords();
    const stacked = try alloc.alloc(u16, E * tile_n);
    const w = try alloc.alloc(u16, E * dim * dim);
    for (0..E) |e| {
        @memcpy(stacked[e * tile_n ..][0..tile_n], trellis_bits);
        @memcpy(w[e * dim * dim ..][0 .. dim * dim], inner_bits);
    }
    var prng = std.Random.DefaultPrng.init(307);
    const rnd = prng.random();
    const xh = try alloc.alloc(u16, rows * dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const eids = try alloc.alloc(u32, rows);
    for (eids, 0..) |*v, i| v.* = @intCast(i % E);

    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), 8, 8, @intCast(rate.halfwords()) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr_arr);
    const slots = try host_side.made(mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);
    const got = try indexedGemvCoopF16(s, x_arr, tr_arr, slots);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    try reportGemmParity(try measureInnerGemmParityOn(alloc, s, src[0 .. rows * dim], xh, eids, w, dim, dim));
}

test "exl3 indexed GEMV decodes the w12 fixture to sashimi's own inner weights" {
    try indexedGemvMatchesFixtureInner(exl3.fixtures.k2p5_mcg_w12, .{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 });
}

test "exl3 cooperative indexed GEMV matches the host tile decode at a narrowed codeword window" {
    for (0..PARITY_SEEDS) |i| {
        try indexedParity(.{ .n = 40 }, 128, 128, 4, 10, 1601 + i, .{ .codebook = .mcg, .window = .w12 });
        // K4 takes the packed fast branch, which decodes through the same helper.
        try indexedParity(exl3.Rate.fromK(4), 128, 128, 4, 10, 1701 + i, .{ .codebook = .mul1, .window = .w12 });
        try indexedParity(.{ .n = 40 }, 128, 128, 4, 10, 1801 + i, .{ .codebook = .mcg, .window = .w14 });
    }
}

test "exl3 cooperative indexed GEMV matches the host tile decode below window 12" {
    for (0..PARITY_SEEDS) |i| {
        try indexedParity(.{ .n = 40 }, 128, 128, 4, 10, 1901 + i, .{ .codebook = .mcg, .window = .w10 });
    }
}

/// One sorted-GEMM arm (NAX where the shape and silicon allow, else the SIMD
/// body) against the host tile decode, at whatever rate the trellis names.
fn sortedGemmParityStats(rate: exl3.Rate, dec: exl3.Decode, win: c_int, seed: u64, mutate: Exl3Mutation) !Exl3GemmParityStats {
    return sortedGemmParityShape(rate, dec, win, seed, mutate, .{});
}

/// Unequal widths catch a swapped stride a square shape hides; `aligned = false` packs
/// several runs into one window.
const ParityShape = struct { in_dim: usize = 128, out_dim: usize = 128, aligned: bool = true };

fn sortedGemmParityShape(rate: exl3.Rate, dec: exl3.Decode, win: c_int, seed: u64, mutate: Exl3Mutation, shape: ParityShape) !Exl3GemmParityStats {
    setDecodeParams(dec);
    defer setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: usize = 4;
    const in_dim = shape.in_dim;
    const out_dim = shape.out_dim;
    const packed_n = rate.halfwords();
    const tile_n = (in_dim / 16) * (out_dim / 16) * packed_n;
    const stacked = try alloc.alloc(u16, E * tile_n);
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const runs = [_]u32{ 7, 32, 5, 18, 40, 10 };
    var rows: usize = 0;
    for (runs) |r| rows += r;
    const eids = try alloc.alloc(u32, rows);
    {
        var off: usize = 0;
        for (runs, 0..) |r, ei| {
            var j: usize = 0;
            while (j < r) : (j += 1) eids[off + j] = @intCast(ei % E);
            off += r;
        }
    }
    const xh = try alloc.alloc(u16, rows * in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const x_arr = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = try host_side.made(mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(packed_n) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = try host_side.made(mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(eid_a);
    const got = try innerGemmSortedWinAlign(s, x_arr, tr_arr, eid_a, win, shape.aligned);
    defer _ = mlx.mlx_array_free(got);
    var contig = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contig);
    try mlx.check(mlx.mlx_contiguous(&contig, got, false, s));
    try mlx.check(mlx.mlx_array_eval(contig));
    const src = mlx.mlx_array_data_float16(contig) orelse return error.F16Unreadable;
    if (mutate == .codeword) stacked[tile_n / 2] ^= 0x40;
    return measureInnerGemmParity(alloc, s, src[0 .. rows * out_dim], xh, eids, stacked, in_dim, out_dim, rate, mutatedDecode(dec, mutate));
}

fn sortedGemmParity(rate: exl3.Rate, dec: exl3.Decode, win: c_int, seed: u64) !void {
    try reportGemmParity(try sortedGemmParityStats(rate, dec, win, seed, .none));
}

/// Seeds are a sample, not a choice: the bar holds for any trellis, so every
/// case sweeps a fixed run of them rather than one that happened to pass.
pub const PARITY_SEEDS: usize = 1;

test "exl3 sorted GEMM matches the host tile decode at a fractional rate" {
    for (0..PARITY_SEEDS) |i| {
        try sortedGemmParity(.{ .n = 40 }, .mcg, 32, 101 + i);
        try sortedGemmParity(.{ .n = 44 }, .mul1, 32, 201 + i);
        try sortedGemmParity(.{ .n = 42 }, .{ .codebook = .mcg, .window = .w15 }, 32, 251 + i);
        try sortedGemmParity(.{ .n = 42 }, .{ .codebook = .mcg, .window = .w12 }, 16, 271 + i);
        try sortedGemmParity(exl3.Rate.fromK(4), .mul1, 16, 301 + i);
    }
}

test "exl3 sorted GEMM matches the host tile decode at a fractional rate with the NAX arm off" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    if (!gemmNaxOn()) return error.SkipZigTest;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try t.expect(!gemmNaxOn());
    for (0..PARITY_SEEDS) |i| {
        try sortedGemmParity(.{ .n = 40 }, .mcg, 32, 401 + i);
        try sortedGemmParity(.{ .n = 44 }, .mul1, 16, 501 + i);
    }
}

test "exl3 sorted GEMM matches the host tile decode at a narrowed codeword window" {
    for (0..PARITY_SEEDS) |i| {
        try sortedGemmParity(.{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 }, 32, 601 + i);
        try sortedGemmParity(exl3.Rate.fromK(4), .{ .codebook = .mul1, .window = .w12 }, 16, 701 + i);
        try sortedGemmParity(.{ .n = 40 }, .{ .codebook = .mcg, .window = .w14 }, 16, 801 + i);
    }
}

test "exl3 the GEMM parity bar convicts a wrong window and a wrong codeword" {
    // The bar has to fail on a wrong arm, not only pass on a right one: run
    // the real kernel and give the reference a decode the arm did not use.
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    for ([_]Exl3Mutation{ .window, .codeword }) |m| {
        for ([_]exl3.Decode{ .mcg, .{ .codebook = .mul1, .window = .w12 } }) |dec| {
            const st = try sortedGemmParityStats(.{ .n = 40 }, dec, 16, 901, m);
            try std.testing.expect(exl3GemmParityVerdict(st.finite, st.kern_max, st.rms_kern, st.rms_comp, st.ceiling) != null);
        }
        // Again at the production reduction width, where the ceiling is widest.
        const wide = try indexedParityStats(exl3.Rate.fromK(4), 2560, 640, 4, 10, 907, .mul1, m);
        try std.testing.expect(exl3GemmParityVerdict(wide.finite, wide.kern_max, wide.rms_kern, wide.rms_comp, wide.ceiling) != null);
    }
}

test "exl3 sorted GEMM matches the host tile decode at a narrowed window with the NAX arm off" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    if (!gemmNaxOn()) return error.SkipZigTest;
    const simd_only = device.withProfile(device.simdOnly());
    defer simd_only.end();
    try t.expect(!gemmNaxOn());
    for (0..PARITY_SEEDS) |i| {
        try sortedGemmParity(.{ .n = 40 }, .{ .codebook = .mcg, .window = .w12 }, 32, 1001 + i);
        try sortedGemmParity(exl3.Rate.fromK(4), .{ .codebook = .mul1, .window = .w14 }, 16, 1101 + i);
    }
}

test "exl3 sorted GEMM: the simdgroup-matrix body and the scalar body both match the host tile decode" {
    const t = std.testing;
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    var env: SimdOnly = .{};
    env.force();
    defer env.restore();
    try t.expect(!gemmNaxOn());
    defer gemm_simdmat_force = null;
    const w15: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    const w12: exl3.Decode = .{ .codebook = .mcg, .window = .w12 };
    gemm_simdmat_force = true;
    gemm_simdmat_engaged = false;
    funnel_engaged = @splat(false);
    try sortedGemmParity(.{ .n = 36 }, w12, 32, 2001);
    try sortedGemmParity(.{ .n = 40 }, w12, 16, 1401);
    try sortedGemmParity(.{ .n = 42 }, w15, 32, 2301);
    try sortedGemmParity(.{ .n = 44 }, .mul1, 32, 1601);
    try reportGemmParity(try sortedGemmParityShape(.{ .n = 48 }, w15, 32, 1701, .none, .{ .aligned = false }));
    try reportGemmParity(try sortedGemmParityShape(.{ .n = 48 }, w15, 32, 1801, .none, .{ .in_dim = 2560, .out_dim = 640 }));
    try reportGemmParity(try sortedGemmParityShape(exl3.Rate.fromK(4), w15, 32, 1901, .none, .{ .in_dim = 640, .out_dim = 2560, .aligned = false }));
    try t.expect(gemm_simdmat_engaged);
    try t.expect(funnel_engaged[@backingInt(FunnelArm.simdmat)]);

    gemm_simdmat_force = false;
    gemm_simdmat_engaged = false;
    funnel_engaged = @splat(false);
    try sortedGemmParity(.{ .n = 40 }, w12, 16, 1401);
    try sortedGemmParity(.{ .n = 42 }, w15, 32, 2301);
    try reportGemmParity(try sortedGemmParityShape(.{ .n = 48 }, w15, 32, 1801, .none, .{ .in_dim = 2560, .out_dim = 640 }));
    try reportGemmParity(try sortedGemmParityShape(exl3.Rate.fromK(4), w15, 32, 1901, .none, .{ .in_dim = 640, .out_dim = 2560, .aligned = false }));
    try t.expect(!gemm_simdmat_engaged);
    try t.expect(!funnel_engaged[@backingInt(FunnelArm.simdmat)]);

    gemm_simdmat_force = true;
    try reportGemmParity(try sortedGemmParityShape(.{ .n = 36 }, w12, 32, 2101, .none, .{ .in_dim = 4096, .out_dim = 2048 }));
    try reportGemmParity(try sortedGemmParityShape(.{ .n = 36 }, w12, 16, 2201, .none, .{ .in_dim = 2048, .out_dim = 4096, .aligned = false }));
}

// Tile-major moves only a GEMM's first tile and its k stride: a fractional rate and K4's NAX fragment, on a run
// that crosses a window. The pack order's GEMM is held to the host decode.
test "exl3 sorted GEMM: tile-major tiles write the pack order's bytes in the NAX, simdgroup-matrix and scalar bodies" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    defer setDecodeParams(.mul1);
    defer gemm_simdmat_force = null;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x7131);
    const rnd = prng.random();
    const experts: usize = 5;
    for ([_]exl3.Decode{exl3.Decode.tabled(.spec1, .w15)}) |dec| {
        setDecodeParams(dec);
        for ([_]u32{ 40, 64 }) |n| {
            for ([_][2]usize{.{ 384, 640 }}) |shape| {
                const it = shape[0] / 16;
                const ot = shape[1] / 16;
                const per = it * ot * n;
                const pack = try alloc.alloc(u16, experts * per);
                for (pack) |*v| v.* = @truncate(rnd.int(u32));
                const major = try alloc.alloc(u16, pack.len);
                for (0..experts) |e| @import("layout.zig").tileMajor(u16, major[e * per ..][0..per], pack[e * per ..][0..per], it, ot, n);
                const dims = [_]c_int{ @intCast(experts), @intCast(it), @intCast(ot), @intCast(n) };
                const tr_pack = mlx.mlx_array_new_data(pack.ptr, &dims, 4, .uint16);
                defer _ = mlx.mlx_array_free(tr_pack);
                const tr_major = mlx.mlx_array_new_data(major.ptr, &dims, 4, .uint16);
                defer _ = mlx.mlx_array_free(tr_major);
                for ([_]usize{40}) |rows| {
                    const ids = try alloc.alloc(u32, rows);
                    for (ids) |*v| v.* = rnd.uintLessThan(u32, @intCast(experts));
                    std.mem.sort(u32, ids, {}, std.sort.asc(u32));
                    const eids = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32);
                    defer _ = mlx.mlx_array_free(eids);
                    const xh = try alloc.alloc(u16, rows * shape[0]);
                    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) - 0.5);
                    const x = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(shape[0]) }, 2, .float16);
                    defer _ = mlx.mlx_array_free(x);
                    const tab = try gemmWindowTable(s, eids, @intCast(rows), 32, true);
                    defer _ = mlx.mlx_array_free(tab.starts);
                    defer _ = mlx.mlx_array_free(tab.nlives);
                    for (0..3) |body| {
                        var env: SimdOnly = .{};
                        if (body > 0) env.force();
                        defer if (body > 0) env.restore();
                        gemm_simdmat_force = body == 1;
                        if (body == 0 and !gemmNaxOn()) continue;
                        const want = try innerGemmSortedTableOrdered(s, x, tr_pack, eids, 32, true, tab, .pack);
                        defer _ = mlx.mlx_array_free(want);
                        const got = try innerGemmSortedTableOrdered(s, x, tr_major, eids, 32, true, tab, .tile_major);
                        defer _ = mlx.mlx_array_free(got);
                        var cw = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(cw);
                        var cg = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(cg);
                        try mlx.check(mlx.mlx_contiguous(&cw, want, false, s));
                        try mlx.check(mlx.mlx_contiguous(&cg, got, false, s));
                        try mlx.check(mlx.mlx_array_eval(cw));
                        try mlx.check(mlx.mlx_array_eval(cg));
                        const len = mlx.mlx_array_size(cw) * mlx.mlx_array_itemsize(cw);
                        const pw: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(cw) orelse return error.Unreadable);
                        const pg: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(cg) orelse return error.Unreadable);
                        try t.expectEqualSlices(u8, pw[0..len], pg[0..len]);
                    }
                }
            }
        }
    }
}

/// One MiMo-V2.6-Flash MoE layer's shape and routing on the GPU arms: hidden
/// != inter, every expert holding its OWN bank, and a routing that leaves some
/// experts unrouted while giving others more rows than one GEMM window holds.
pub const MoeCase = struct {
    e: usize,
    hidden: usize,
    inter: usize,
    topk: usize,
    rows: usize,
    rate: exl3.Rate,
    dec: exl3.Decode,
    seed: u64,
    /// |suh_h|, |svh_i|, |suh_i|, |svh_h|. The default is the synthetic 0.9 the
    /// parity cases use; the served pack's own magnitudes are `SERVED_W12_BANKS`.
    banks: [4]f32 = @splat(0.9),
    x_scale: f32 = 0.05,
    /// Forces the GPU window metadata and the inverse-indexed finish on or off in the prefill arm; null keeps the geometry's.
    window_meta: ?bool = null,
};

/// The served w12 pack's own scale magnitudes: |suh| is ~0.01 and |svh| ~1,
/// so the residual's size reaches the arm's f16 planes through the GEMMs.
pub const SERVED_W12_BANKS = [4]f32{ 0.0126, 1.03, 0.0083, 1.009 };

pub const MoeFixture = struct {
    arrays: [10]mlx.mlx_array,
    gate_t: []u16,
    up_t: []u16,
    down_t: []u16,
    suh_h: []u16,
    svh_i: []u16,
    suh_i: []u16,
    svh_h: []u16,
    xf: []f32,
    slots: []u32,
    scores: []f32,
    window_meta: ?bool = null,

    pub fn deinit(self: *MoeFixture) void {
        for (self.arrays) |a| _ = mlx.mlx_array_free(a);
    }
};

/// Real routing: every row takes `topk` DISTINCT experts from a skewed draw, so
/// a few experts carry runs longer than a window and many carry none.
fn moeRouting(alloc: std.mem.Allocator, rows: usize, topk: usize, e: usize, rnd: std.Random) ![]u32 {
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

pub fn moeFixture(alloc: std.mem.Allocator, c: MoeCase) !MoeFixture {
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

fn moeDecodeArm(s: mlx.mlx_stream, f: *const MoeFixture) !mlx.mlx_array {
    const a = f.arrays;
    return moeSwigluFused(s, a[8], a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], .float16);
}

pub fn evalF16(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![*c]const f16 {
    try mlx.check(mlx.mlx_contiguous(out, a, false, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    return mlx.mlx_array_data_float16(out.*) orelse error.F16Unreadable;
}

/// The prefill arm against the host tile decode of the SAME routing: the only
/// oracle here that shares no kernel with what it scores.
fn moePrefillMatchesHost(c: MoeCase) !void {
    setDecodeParams(c.dec);
    defer setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try moeFixture(alloc, c);
    defer f.deinit();
    const pre = try moePrefillArm(s, &f, c.topk);
    defer _ = mlx.mlx_array_free(pre);
    var cp = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cp);
    const got = try evalF16(s, pre, &cp);
    const want = try alloc.alloc(f16, c.rows * c.hidden);
    for (0..c.rows) |r| {
        const y = try moeSwigluHost(
            alloc,
            f.xf[r * c.hidden ..][0..c.hidden],
            f.gate_t,
            f.suh_h,
            f.svh_i,
            f.up_t,
            f.suh_h,
            f.svh_i,
            f.down_t,
            f.suh_i,
            f.svh_h,
            f.slots[r * c.topk ..][0..c.topk],
            f.scores[r * c.topk ..][0..c.topk],
            c.hidden,
            c.inter,
            c.rate.halfwords(),
            c.hidden / 16,
            c.inter / 16,
            c.dec,
        );
        for (y, 0..) |v, i| want[r * c.hidden + i] = @floatCast(v);
    }
    try expectRelRms(got[0 .. c.rows * c.hidden], want, 0.02);
}

/// The SwiGLU every EXL3 arm approximates, carried end to end in f32: the
/// stored weights are f16 but nothing between them is. `moeSwigluHost` mirrors
/// the kernels' own f16 stores, so it cannot say whether one of them saturated.
const Exl3F32Peaks = struct { g: f64 = 0, u: f64 = 0, mid: f64 = 0, down_inner: f64 = 0 };

const DecodedExperts = struct {
    gate: []?[]f32,
    up: []?[]f32,
    down: []?[]f32,

    fn init(alloc: std.mem.Allocator, e: usize) !DecodedExperts {
        const gate = try alloc.alloc(?[]f32, e);
        const up = try alloc.alloc(?[]f32, e);
        const down = try alloc.alloc(?[]f32, e);
        @memset(gate, null);
        @memset(up, null);
        @memset(down, null);
        return .{ .gate = gate, .up = up, .down = down };
    }

    fn decode(alloc: std.mem.Allocator, slot: *?[]f32, tr: []const u16, in_f: usize, out_f: usize, rate: exl3.Rate, dec: exl3.Decode) ![]const f32 {
        if (slot.*) |w| return w;
        const w = try alloc.alloc(f32, in_f * out_f);
        var tile: [exl3.TILE_VALUES]u16 = undefined;
        const ot = out_f / 16;
        const nh = rate.halfwords();
        for (0..in_f / 16) |tk| for (0..ot) |tn| {
            exl3.decodeTile(tr[(tk * ot + tn) * nh ..][0..nh], rate, dec, &tile);
            for (0..16) |r| for (0..16) |cc| {
                w[(tk * 16 + r) * out_f + tn * 16 + cc] = exl3.f16BitsToF32(tile[r * 16 + cc]);
            };
        };
        slot.* = w;
        return w;
    }
};

fn exl3SwigluF32(
    alloc: std.mem.Allocator,
    x: []const f32,
    f: *const MoeFixture,
    c: MoeCase,
    slots: []const u32,
    scores: []const f32,
    peaks: *Exl3F32Peaks,
    out: []f32,
    decoded: *DecodedExperts,
) !void {
    const n = c.rate.halfwords();
    const gu_tile = (c.hidden / 16) * (c.inter / 16) * n;
    const t_h = try alloc.alloc(f32, c.hidden);
    const t_i = try alloc.alloc(f32, c.inter);
    const gy = try alloc.alloc(f32, c.inter);
    const uy = try alloc.alloc(f32, c.inter);
    const dy = try alloc.alloc(f32, c.hidden);
    @memset(out, 0);
    const proj = struct {
        fn run(src: []const f32, w: []const f32, suh: []const u16, svh: []const u16, in_f: usize, out_f: usize, scratch: []f32, dst: []f32) void {
            for (src, suh, scratch) |v, sb, *d| d.* = v * exl3.f16BitsToF32(sb);
            var b: usize = 0;
            while (b < in_f) : (b += exl3.HAD_DIM) {
                var vec: [exl3.HAD_DIM]f32 = scratch[b..][0..exl3.HAD_DIM].*;
                exl3.hadamard128(&vec);
                @memcpy(scratch[b..][0..exl3.HAD_DIM], &vec);
            }
            @memset(dst, 0);
            for (0..in_f) |k| {
                const xv: @Vector(4, f32) = @splat(scratch[k]);
                const wrow = w[k * out_f ..][0..out_f];
                var col: usize = 0;
                while (col + 4 <= out_f) : (col += 4) {
                    const wv: @Vector(4, f32) = wrow[col..][0..4].*;
                    var d: @Vector(4, f32) = dst[col..][0..4].*;
                    d += xv * wv;
                    dst[col..][0..4].* = d;
                }
                while (col < out_f) : (col += 1) dst[col] += scratch[k] * wrow[col];
            }
            var ob: usize = 0;
            while (ob < out_f) : (ob += exl3.HAD_DIM) {
                var vec: [exl3.HAD_DIM]f32 = dst[ob..][0..exl3.HAD_DIM].*;
                exl3.hadamard128(&vec);
                @memcpy(dst[ob..][0..exl3.HAD_DIM], &vec);
            }
            for (dst, svh) |*v, sb| v.* *= exl3.f16BitsToF32(sb);
        }
    }.run;
    for (slots, scores) |e, w| {
        const go = e * gu_tile;
        const gw = try DecodedExperts.decode(alloc, &decoded.gate[e], f.gate_t[go..][0..gu_tile], c.hidden, c.inter, c.rate, c.dec);
        const uw = try DecodedExperts.decode(alloc, &decoded.up[e], f.up_t[go..][0..gu_tile], c.hidden, c.inter, c.rate, c.dec);
        const dw = try DecodedExperts.decode(alloc, &decoded.down[e], f.down_t[e * gu_tile ..][0..gu_tile], c.inter, c.hidden, c.rate, c.dec);
        proj(x, gw, f.suh_h[e * c.hidden ..][0..c.hidden], f.svh_i[e * c.inter ..][0..c.inter], c.hidden, c.inter, t_h, gy);
        proj(x, uw, f.suh_h[e * c.hidden ..][0..c.hidden], f.svh_i[e * c.inter ..][0..c.inter], c.hidden, c.inter, t_h, uy);
        for (gy, uy) |*g, u| {
            peaks.g = @max(peaks.g, @abs(@as(f64, g.*)));
            peaks.u = @max(peaks.u, @abs(@as(f64, u)));
            g.* = (g.* / (1.0 + @exp(-g.*))) * u;
            peaks.mid = @max(peaks.mid, @abs(@as(f64, g.*)));
        }
        proj(gy, dw, f.suh_i[e * c.inter ..][0..c.inter], f.svh_h[e * c.hidden ..][0..c.hidden], c.inter, c.hidden, t_i, dy);
        for (dy) |v| peaks.down_inner = @max(peaks.down_inner, @abs(@as(f64, v)));
        for (out, dy) |*o, v| o.* += w * v;
    }
}

/// Both arms against the f32 SwiGLU, at whatever magnitude the case carries.
fn moeArmMatchesF32(c: MoeCase) !void {
    setDecodeParams(c.dec);
    defer setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try moeFixture(alloc, c);
    defer f.deinit();
    const y = if (usesPrefillArm(c.rows))
        try moePrefillArm(s, &f, c.topk)
    else
        try moeDecodeArm(s, &f);
    defer _ = mlx.mlx_array_free(y);
    var cy = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cy);
    const got = try evalF16(s, y, &cy);
    const want = try alloc.alloc(f32, c.hidden);
    var decoded = try DecodedExperts.init(alloc, c.e);
    var peaks: Exl3F32Peaks = .{};
    var ss: f64 = 0;
    var ref: f64 = 0;
    for (0..c.rows) |r| {
        try exl3SwigluF32(alloc, f.xf[r * c.hidden ..][0..c.hidden], &f, c, f.slots[r * c.topk ..][0..c.topk], f.scores[r * c.topk ..][0..c.topk], &peaks, want, &decoded);
        for (want, 0..) |w, i| {
            const a: f64 = @floatCast(got[r * c.hidden + i]);
            if (!std.math.isFinite(a)) {
                std.debug.print("exl3 arm went non-finite at row {d}: |silu(g)*u| peaks at {d:.0}\n", .{ r, peaks.mid });
                return error.TestExpectedEqual;
            }
            ss += (a - w) * (a - w);
            ref += @as(f64, w) * @as(f64, w);
        }
    }
    const rel = @sqrt(ss / @max(ref, 1e-20));
    if (rel < 0.01) return;
    std.debug.print("exl3 vs f32 SwiGLU rel_rms {d:.6}; peaks g={d:.0} u={d:.0} mid={d:.0}\n", .{ rel, peaks.g, peaks.u, peaks.mid });
    return error.TestExpectedEqual;
}

test "exl3 token preparation preserves a subnormal scale on a hot BF16 channel" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var xh: [128]u16 = @splat(0);
    xh[0] = @truncate(@as(u32, @bitCast(@as(f32, 400))) >> 16);
    var scales: [128]u16 = @splat(0x3c00);
    scales[0] = 0x0067;
    const x = mlx.mlx_array_new_data(&xh, &.{ 1, 128 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x);
    const suh = mlx.mlx_array_new_data(&scales, &.{ 1, 128 }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);
    const zero: u32 = 0;
    const slots = mlx.mlx_array_new_data(&zero, &.{1}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const prep = try pairPrepareFromTokens(s, x, suh, suh, slots, slots, 128, 1, 1);
    defer _ = mlx.mlx_array_free(prep[0]);
    defer _ = mlx.mlx_array_free(prep[1]);
    const want = 400.0 * exl3.f16BitsToF32(0x0067) / @sqrt(@as(f32, 128));
    for ([_]mlx.mlx_array{ prep[0], prep[1] }) |a| {
        try mlx.check(mlx.mlx_array_eval(a));
        const got = mlx.mlx_array_data_float16(a) orelse return error.F16Unreadable;
        for (0..128) |i| try t.expectApproxEqAbs(want, @as(f32, @floatCast(got[i])), want * 0.001);
    }
}

test "mimo_v2 EXL3 arms stay finite where the SwiGLU product passes the f16 ceiling" {
    for ([_]usize{ 4, 33 }) |rows| {
        try moeArmMatchesF32(.{
            .e = 8,
            .hidden = 512,
            .inter = 256,
            .topk = 4,
            .rows = rows,
            .rate = .{ .n = 40 },
            .dec = .{ .codebook = .mcg, .window = .w12 },
            .seed = 9001 + rows,
            .banks = SERVED_W12_BANKS,
            .x_scale = 512,
        });
    }
}

test "mimo_v2 EXL3 prefill rows match the host SwiGLU oracle past one GEMM window" {
    for ([_]usize{ 33, 40, 64, 128 }) |rows| {
        try moePrefillMatchesHost(.{
            .e = 64,
            .hidden = 256,
            .inter = 128,
            .topk = 8,
            .rows = rows,
            .rate = .{ .n = 40 },
            .dec = .{ .codebook = .mcg, .window = .w12 },
            .seed = 1301 + rows,
        });
    }
}

// Every MoE layer of a chunk is built before the chunk's ONE evaluation, and
// each layer's routing gives its GEMM a different window count over the one
// cached kernel config, while a tail-bumped pack gives them different RATES:
// the built dispatches must not read each other's.
test "mimo_v2 EXL3 prefill layers built lazily keep their own window count and rate" {
    const c0 = MoeCase{
        .e = 32,
        .hidden = 256,
        .inter = 128,
        .topk = 8,
        .rows = 55,
        .rate = .{ .n = 40 },
        .dec = .{ .codebook = .mcg, .window = .w12 },
        .seed = 0,
    };
    setDecodeParams(c0.dec);
    defer setDecodeParams(.mul1);
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const L = 4;
    var fs: [L]MoeFixture = undefined;
    var lazy: [L]mlx.mlx_array = undefined;
    for (0..L) |i| {
        var c = c0;
        c.seed = 7000 + i;
        // The tail layers a bumped pack packs wider, built into the same graph.
        if (i + 2 >= L) c.rate = .{ .n = 64 };
        fs[i] = try moeFixture(alloc, c);
        lazy[i] = try moePrefillArm(s, &fs[i], c0.topk);
    }
    defer for (0..L) |i| {
        _ = mlx.mlx_array_free(lazy[i]);
        fs[i].deinit();
    };
    const vec = mlx.mlx_vector_array_new_data(&lazy, L);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    for (0..L) |i| {
        const dec = try moeDecodeArm(s, &fs[i]);
        defer _ = mlx.mlx_array_free(dec);
        var cp = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cp);
        var cd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cd);
        const ap = try evalF16(s, lazy[i], &cp);
        const ad = try evalF16(s, dec, &cd);
        try expectRelRms(ap[0 .. c0.rows * c0.hidden], ad[0 .. c0.rows * c0.hidden], 0.02);
    }
}

test "exl3 a window wider than the kernel row capacity refuses" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const n: c_int = 40;
    const dim: c_int = 128;
    const E: c_int = 2;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const xh = try alloc.alloc(u16, @intCast(n * dim));
    @memset(xh, 0);
    const tr = try alloc.alloc(u16, @intCast(E * 8 * 8 * 64));
    @memset(tr, 0);
    var eids: [40]u32 = @splat(0);
    const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ n, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_arr = mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ E, 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_arr);
    const eid_a = mlx.mlx_array_new_data(&eids, &[_]c_int{n}, 1, .uint32);
    defer _ = mlx.mlx_array_free(eid_a);
    // 32 rows is what both kernel bodies accumulate; past it their own
    // `n > WIN` guard still admits the window and the extra rows go unwritten.
    try t.expectError(error.BadExl3Shape, innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 33));
    try t.expectError(error.BadExl3Shape, innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 64));
    const ok = try innerGemmSortedWin(s, x_arr, tr_arr, eid_a, 32);
    defer _ = mlx.mlx_array_free(ok);
    try t.expectEqual(@as(c_int, n), mlx.getShape(ok)[0]);
}

test "exl3 the GEMM window selector answers the window it was asked for" {
    const t = std.testing;
    try t.expectEqual(@as(?c_int, 4), resolveGemmWindowRows("4"));
    try t.expectEqual(@as(?c_int, 8), resolveGemmWindowRows("8"));
    try t.expectEqual(@as(?c_int, 16), resolveGemmWindowRows("16"));
    try t.expectEqual(@as(?c_int, 32), resolveGemmWindowRows("32"));
    try t.expectEqual(@as(?c_int, null), resolveGemmWindowRows(null));
    try t.expectEqual(@as(?c_int, null), resolveGemmWindowRows(""));
    try t.expectEqual(@as(?c_int, null), resolveGemmWindowRows("0"));
    try t.expectEqual(@as(?c_int, null), resolveGemmWindowRows("64"));
    try t.expectEqual(@as(?c_int, null), resolveGemmWindowRows("16x"));
}

test "exl3 prepareIndexed refuses a row count that is not the slot count" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const dim: c_int = 128;
    const topk: c_int = 4;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const xh = try alloc.alloc(u16, @intCast(dim));
    @memset(xh, 0);
    const suh = try alloc.alloc(u16, @intCast(2 * dim));
    @memset(suh, 0);
    var slots: [4]u32 = @splat(0);
    // One row spelled [1, dim] is the natural shape for a single activation and
    // the kernel reads `topk` rows of it.
    const x1 = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ 1, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(x1);
    const suh_a = mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ 2, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh_a);
    const sl = mlx.mlx_array_new_data(&slots, &[_]c_int{topk}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sl);
    try t.expectError(error.BadExl3Shape, prepareIndexed(s, x1, suh_a, sl));
    const x0 = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{dim}, 1, .float16);
    defer _ = mlx.mlx_array_free(x0);
    const ok = try prepareIndexed(s, x0, suh_a, sl);
    defer _ = mlx.mlx_array_free(ok);
    try t.expectEqual(topk, mlx.getShape(ok)[0]);
}

test "exl3 prefill output carries the activation dtype" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: c_int = 2;
    const dim: c_int = 128;
    const rows: c_int = 20;
    const topk: c_int = 1;
    const tr = try alloc.alloc(u16, @intCast(E * 8 * 8 * 64));
    var prng = std.Random.DefaultPrng.init(21);
    const rnd = prng.random();
    for (tr) |*v| v.* = @truncate(rnd.int(u32));
    const suh = try alloc.alloc(u16, @intCast(E * dim));
    for (suh) |*v| v.* = exl3.f32ToF16Bits(1.0);
    const svh = try alloc.alloc(u16, @intCast(E * dim));
    for (svh) |*v| v.* = exl3.f32ToF16Bits(1.0);
    // A bf16 activation is what the qwen4 trunk hands the routed experts; an
    // f16 result both double-rounds and saturates at 65504.
    const xb = try alloc.alloc(u16, @intCast(rows * dim));
    for (xb) |*v| v.* = @truncate(@as(u32, @bitCast(@as(f32, 0.5))) >> 16);
    const slots_h = try alloc.alloc(u32, @intCast(rows * topk));
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % @as(usize, @intCast(E)));
    const scores_h = try alloc.alloc(f32, @intCast(rows * topk));
    for (scores_h) |*v| v.* = 1e8;
    const x_arr = mlx.mlx_array_new_data(xb.ptr, &[_]c_int{ rows, dim }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x_arr);
    const tr_a = mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ E, 8, 8, 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr_a);
    const suh_a = mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ E, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh_a);
    const svh_a = mlx.mlx_array_new_data(svh.ptr, &[_]c_int{ E, dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh_a);
    const sl = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{rows * topk}, 1, .uint32);
    defer _ = mlx.mlx_array_free(sl);
    const sc = mlx.mlx_array_new_data(scores_h.ptr, &[_]c_int{rows * topk}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc);
    const out = try moePrefill(s, x_arr, tr_a, suh_a, svh_a, tr_a, suh_a, svh_a, tr_a, suh_a, svh_a, sl, sc, topk, null);
    defer _ = mlx.mlx_array_free(out);
    try t.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(out));
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, out, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    var f32c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f32c);
    try mlx.check(mlx.mlx_astype(&f32c, c, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f32c));
    const p = mlx.mlx_array_data_float32(f32c) orelse return error.F16Unreadable;
    var finite: usize = 0;
    for (0..@intCast(rows * dim)) |j| {
        if (std.math.isFinite(p[j])) finite += 1;
    }
    try t.expectEqual(@as(usize, @intCast(rows * dim)), finite);
}

test "exl3 the decode reduce folds the scores in f32" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const E: c_int = 2;
    const out_dim: c_int = 128;
    const rows: c_int = 2;
    const topk: c_int = 2;
    const nslots: usize = @intCast(rows * topk);
    const od: usize = @intCast(out_dim);
    var prng = std.Random.DefaultPrng.init(37);
    const rnd = prng.random();
    const inner_h = try alloc.alloc(u16, nslots * od);
    for (inner_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 10);
    // svh puts the per-slot partials past the f16 range while the score fold
    // brings the answer back: an f16 bank saturates here, an f32 one does not.
    const svh_h = try alloc.alloc(u16, @intCast(E * out_dim));
    for (svh_h) |*v| v.* = exl3.f32ToF16Bits(60000.0);
    const slots_h = try alloc.alloc(u32, nslots);
    for (slots_h, 0..) |*v, i| v.* = @intCast(i % @as(usize, @intCast(E)));
    const sc_h = try alloc.alloc(f32, nslots);
    for (sc_h) |*v| v.* = 1e-4;
    const inner = mlx.mlx_array_new_data(inner_h.ptr, &[_]c_int{ @intCast(nslots), out_dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(inner);
    const svh = mlx.mlx_array_new_data(svh_h.ptr, &[_]c_int{ E, out_dim }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(slots_h.ptr, &[_]c_int{@intCast(nslots)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(sc_h.ptr, &[_]c_int{@intCast(nslots)}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const got = try downFinishReduce(s, inner, svh, slots, scores, out_dim, rows, topk, .float32);
    defer _ = mlx.mlx_array_free(got);
    var c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c);
    try mlx.check(mlx.mlx_contiguous(&c, got, false, s));
    try mlx.check(mlx.mlx_array_eval(c));
    const gp = mlx.mlx_array_data_float32(c) orelse return error.F16Unreadable;
    const nrows: usize = @intCast(rows);
    const host = try alloc.alloc(f32, nrows * od);
    @memset(host, 0);
    var vec: [128]f32 = undefined;
    const ntopk: usize = @intCast(topk);
    for (0..nrows) |r| {
        for (0..ntopk) |k| {
            const slot = r * ntopk + k;
            for (0..od) |j| vec[j] = exl3.f16BitsToF32(inner_h[slot * od + j]);
            exl3.hadamard128(&vec);
            const eid: usize = slots_h[slot];
            for (0..od) |j| host[r * od + j] += vec[j] * exl3.f16BitsToF32(svh_h[eid * od + j]) * sc_h[slot];
        }
    }
    var worst: f32 = 0;
    for (host, 0..) |h, j| {
        try t.expect(std.math.isFinite(gp[j]));
        const rel = @abs(gp[j] - h) / @max(@abs(h), 1e-6);
        if (rel > worst) worst = rel;
    }
    if (!(worst < 1e-4)) {
        std.debug.print("exl3 reduce worst rel {d:.8}\n", .{worst});
        return error.TestExpectedEqual;
    }
}

test "exl3 a diagnostic env switch set to nothing is off" {
    const t = std.testing;
    try t.expect(!diagEnvValueOn(null));
    try t.expect(!diagEnvValueOn("0"));
    try t.expect(!diagEnvValueOn(""));
    try t.expect(diagEnvValueOn("1"));
}

test "exl3 the host SwiGLU oracle decodes at the K its packed dim names" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const dim: usize = 128;
    const tiles: usize = dim / 16;
    const E: usize = 2;
    const k: u32 = 3;
    const packed_n = exl3.packedHalfwords(k);
    const stride = tiles * tiles * packed_n;
    // Sized for K4 so a K4 misread stays inside the buffer and shows as a value.
    const room = tiles * tiles * exl3.packedHalfwords(4);
    var prng = std.Random.DefaultPrng.init(3);
    const rnd = prng.random();
    const banks = try alloc.alloc(u16, 3 * E * room);
    for (banks) |*v| v.* = @truncate(rnd.int(u32));
    const gate_t = banks[0 .. E * room];
    const up_t = banks[E * room .. 2 * E * room];
    const down_t = banks[2 * E * room ..];
    const scales = try alloc.alloc(u16, 6 * E * dim);
    for (scales) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 0.5 + 0.75);
    const gate_suh = scales[0 .. E * dim];
    const gate_svh = scales[E * dim .. 2 * E * dim];
    const up_suh = scales[2 * E * dim .. 3 * E * dim];
    const up_svh = scales[3 * E * dim .. 4 * E * dim];
    const down_suh = scales[4 * E * dim .. 5 * E * dim];
    const down_svh = scales[5 * E * dim ..];
    const x = try alloc.alloc(f32, dim);
    for (x) |*v| v.* = rnd.float(f32) * 2 - 1;
    const slots = [_]u32{ 1, 0 };
    const weights = [_]f32{ 0.625, 0.375 };
    const got = try moeSwigluHost(
        alloc,
        x,
        gate_t,
        gate_suh,
        gate_svh,
        up_t,
        up_suh,
        up_svh,
        down_t,
        down_suh,
        down_svh,
        &slots,
        &weights,
        dim,
        dim,
        packed_n,
        tiles,
        tiles,
        .mul1,
    );
    const want = try alloc.alloc(f32, dim);
    @memset(want, 0);
    const scratch_a = try alloc.alloc(f32, dim);
    const scratch_b = try alloc.alloc(f32, dim);
    const gate_y = try alloc.alloc(f32, dim);
    const up_y = try alloc.alloc(f32, dim);
    const h = try alloc.alloc(f32, dim);
    const down_y = try alloc.alloc(f32, dim);
    for (slots, weights) |e, w| {
        const off = e * stride;
        exl3.project(x, gate_t[off..][0..stride], gate_suh[e * dim ..][0..dim], gate_svh[e * dim ..][0..dim], dim, dim, exl3.Rate.fromK(k), .mul1, scratch_a, scratch_b, gate_y);
        exl3.project(x, up_t[off..][0..stride], up_suh[e * dim ..][0..dim], up_svh[e * dim ..][0..dim], dim, dim, exl3.Rate.fromK(k), .mul1, scratch_a, scratch_b, up_y);
        for (0..dim) |i| {
            const g = gate_y[i];
            h[i] = (g / (1.0 + @exp(-g))) * up_y[i];
        }
        exl3.project(h, down_t[off..][0..stride], down_suh[e * dim ..][0..dim], down_svh[e * dim ..][0..dim], dim, dim, exl3.Rate.fromK(k), .mul1, scratch_a, scratch_b, down_y);
        for (0..dim) |i| want[i] += w * down_y[i];
    }
    try t.expectEqualSlices(f32, want, got);
}

test "exl3 a novel row count does not compile another sorted GEMM" {
    const t = std.testing;
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const dim: usize = 256;
    const E: usize = 2;
    const tiles = dim / 16;
    const packed_n = exl3.packedHalfwords(4);
    const tile_n = tiles * tiles * packed_n;
    const stacked = try alloc.alloc(u16, E * tile_n);
    var prng = std.Random.DefaultPrng.init(5);
    const rnd = prng.random();
    for (stacked) |*v| v.* = @truncate(rnd.int(u32));
    const tr = mlx.mlx_array_new_data(stacked.ptr, &[_]c_int{ @intCast(E), @intCast(tiles), @intCast(tiles), @intCast(packed_n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(tr);
    // Row counts the prefill really sees vary per chunk; only the first shape
    // may pay a kernel compile.
    const counts = [_]usize{ 32, 64, 96 };
    _ = mlx.kernel_keys.trackForTest();
    for (counts, 0..) |n, ci| {
        const xh = try alloc.alloc(u16, n * dim);
        for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 0.5);
        const eids = try alloc.alloc(u32, n);
        for (eids, 0..) |*v, i| v.* = @intCast((i / 16) % E);
        const x_arr = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(n), @intCast(dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(x_arr);
        const eid_a = mlx.mlx_array_new_data(eids.ptr, &[_]c_int{@intCast(n)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(eid_a);
        const built = mlx.kernel_keys.count();
        const y = try innerGemmSorted(s, x_arr, tr, eid_a);
        try mlx.check(mlx.mlx_array_eval(y));
        _ = mlx.mlx_array_free(y);
        if (ci > 0) try t.expectEqual(built, mlx.kernel_keys.count());
    }
}

/// Withholds the matrix units for part of a test.
const SimdOnly = struct {
    scope: ?device.Scope = null,
    fn force(self: *SimdOnly) void {
        self.scope = device.withProfile(device.simdOnly());
    }
    fn restore(self: *SimdOnly) void {
        if (self.scope) |scope| scope.end();
        self.scope = null;
    }
};

/// The multi-row kernels preparing each row from the next row's activations: the defect the
/// multi-row parity bar must convict.
const ROWS_ROW_MUTANT = .{ "x + (size_t)r * uint(IDIM) + k;", "x + (size_t)((r + 1u) % uint(ROWS)) * uint(IDIM) + k;" };
var rows_mutant_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var rows_nax_mutant_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;

fn rowsMutantKernel(g: project_rows.RowsGeom) !mlx.mlx_fast_metal_kernel {
    if (g.nax) return kernel_src.codebookKernelWith(&rows_nax_mutant_kernel, "sushi_exl3_rows_nax_row_mutant", &project_rows.ROWS_INS, &.{"y"}, metalReplaceFound(project_rows.ROWS_NAX_SOURCE, ROWS_ROW_MUTANT[0], ROWS_ROW_MUTANT[1]), project_rows.ROWS_NAX_FRAGS);
    return kernel_src.codebookKernelWith(&rows_mutant_kernel, "sushi_exl3_rows_row_mutant", &project_rows.ROWS_INS, &.{"y"}, metalReplaceFound(project_rows.ROWS_SOURCE, ROWS_ROW_MUTANT[0], ROWS_ROW_MUTANT[1]), project_rows.ROWS_HELPERS);
}

/// The unnormalized 128-point Walsh-Hadamard transform, in f64.
fn hadamard128F64(v: *[exl3.HAD_DIM]f64) void {
    var h: usize = 1;
    while (h < exl3.HAD_DIM) : (h *= 2) {
        var i: usize = 0;
        while (i < exl3.HAD_DIM) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = v[j];
                v[j] = a + v[j + h];
                v[j + h] = a - v[j + h];
            }
        }
    }
}

pub const RowsCase = struct {
    n: u32,
    in_dim: usize,
    out_dim: usize,
    rows: usize,
    seed: u64,
    geom: ?project_rows.RowsGeom = null,
    mutate: Exl3Mutation = .none,
    mutant_rows: bool = false,
};

/// `projectRows` and `projectIndexed` (each row its own slot) against the f64 projection of the same
/// decoded weights. A projection's output is an orthonormal rotation (psc * H128) of its inner sums, so
/// each 128-wide output block is scored in inner space: its error L2 (over svh) against the L2 of the
/// block's summand magnitudes, the inner bar's scale. A correct arm carries the prepared input's and the
/// output's f16 stores, `projectIndexed` also the inner's, and f32 accumulations `in_dim` and 128 deep.
pub fn rowsParityStats(c: RowsCase) !Exl3GemmParityStats {
    const dec: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    setDecodeParams(dec);
    defer setDecodeParams(.mul1);
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const rate: exl3.Rate = .{ .n = c.n };
    const it = c.in_dim / 16;
    const ot = c.out_dim / 16;
    const nh = rate.halfwords();
    var prng = std.Random.DefaultPrng.init(c.seed);
    const rnd = prng.random();
    const tr = try alloc.alloc(u16, it * ot * nh);
    rnd.bytes(std.mem.sliceAsBytes(tr));
    const suh = try alloc.alloc(u16, c.in_dim);
    const svh = try alloc.alloc(u16, c.out_dim);
    for ([2][]u16{ suh, svh }) |v| for (v) |*e| {
        const mag = std.math.exp2(rnd.float(f32) * 4 - 2);
        e.* = exl3.f32ToF16Bits(if (rnd.boolean()) mag else -mag);
    };
    const xh = try alloc.alloc(u16, c.rows * c.in_dim);
    for (xh) |*v| v.* = exl3.f32ToF16Bits(rnd.float(f32) * 2 - 1);
    const zeros = try alloc.alloc(u32, c.rows);
    @memset(zeros, 0);
    const x_a = try host_side.made(mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(c.rows), @intCast(c.in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(x_a);
    const tr3 = try host_side.made(mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ @intCast(it), @intCast(ot), @intCast(nh) }, 3, .uint16));
    defer _ = mlx.mlx_array_free(tr3);
    const tr4 = try host_side.made(mlx.mlx_array_new_data(tr.ptr, &[_]c_int{ 1, @intCast(it), @intCast(ot), @intCast(nh) }, 4, .uint16));
    defer _ = mlx.mlx_array_free(tr4);
    const suh_a = try host_side.made(mlx.mlx_array_new_data(suh.ptr, &[_]c_int{ 1, @intCast(c.in_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(suh_a);
    const svh_a = try host_side.made(mlx.mlx_array_new_data(svh.ptr, &[_]c_int{ 1, @intCast(c.out_dim) }, 2, .float16));
    defer _ = mlx.mlx_array_free(svh_a);
    const slots = try host_side.made(mlx.mlx_array_new_data(zeros.ptr, &[_]c_int{@intCast(c.rows)}, 1, .uint32));
    defer _ = mlx.mlx_array_free(slots);
    const geom = c.geom orelse project_rows.rowsGeometry(@intCast(c.in_dim), @intCast(c.out_dim), @intCast(c.rows), 1, @intCast(nh), .{});
    const got_a = try project_rows.projectRowsWith(s, x_a, tr3, suh_a, svh_a, geom, if (c.mutant_rows) try rowsMutantKernel(geom) else try project_rows.rowsKernel(geom), null);
    defer _ = mlx.mlx_array_free(got_a);
    const comp_a = try projectIndexed(s, x_a, tr4, suh_a, svh_a, slots);
    defer _ = mlx.mlx_array_free(comp_a);
    var got_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got_c);
    var comp_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(comp_c);
    const got = try evalF16(s, got_a, &got_c);
    const comp = try evalF16(s, comp_a, &comp_c);

    const ref_dec = mutatedDecode(dec, c.mutate);
    const w = try alloc.alloc(f32, c.in_dim * c.out_dim);
    var tile: [exl3.TILE_VALUES]u16 = undefined;
    for (0..it) |tk| for (0..ot) |tn| {
        exl3.decodeTile(tr[(tk * ot + tn) * nh ..][0..nh], rate, ref_dec, &tile);
        for (0..16) |r| for (0..16) |cc| {
            w[(tk * 16 + r) * c.out_dim + tn * 16 + cc] = exl3.f16BitsToF32(tile[r * 16 + cc]);
        };
    };
    const psc: f64 = exl3.HAD_SCALE;
    const prep = try alloc.alloc(f64, c.in_dim);
    const inner = try alloc.alloc(f64, c.out_dim);
    const amag = try alloc.alloc(f64, c.out_dim);
    var st = Exl3GemmParityStats{ .n = c.rows * c.out_dim, .ceiling = 3 * Exl3GemmParity.U_F16 + @as(f64, @floatFromInt(c.in_dim + exl3.HAD_DIM)) * Exl3GemmParity.U_F32 };
    var se_k: f64 = 0;
    var se_c: f64 = 0;
    var blocks: usize = 0;
    for (0..c.rows) |r| {
        for (prep, 0..) |*p, k| p.* = @as(f64, exl3.f16BitsToF32(xh[r * c.in_dim + k])) * exl3.f16BitsToF32(suh[k]);
        var b: usize = 0;
        while (b < c.in_dim) : (b += exl3.HAD_DIM) {
            hadamard128F64(prep[b..][0..exl3.HAD_DIM]);
            for (prep[b..][0..exl3.HAD_DIM]) |*p| p.* *= psc;
        }
        @memset(inner, 0);
        @memset(amag, 0);
        for (prep, 0..) |p, k| for (w[k * c.out_dim ..][0..c.out_dim], inner, amag) |wv, *i, *a| {
            i.* += p * wv;
            a.* += @abs(p * wv);
        };
        b = 0;
        while (b < c.out_dim) : (b += exl3.HAD_DIM) {
            const blk = inner[b..][0..exl3.HAD_DIM];
            hadamard128F64(blk);
            var a2: f64 = 0;
            var ek: f64 = 0;
            var ec: f64 = 0;
            for (b..b + exl3.HAD_DIM) |o| {
                const sv: f64 = exl3.f16BitsToF32(svh[o]);
                const want = inner[o] * psc * sv;
                const g: f64 = @floatCast(got[r * c.out_dim + o]);
                const cv: f64 = @floatCast(comp[r * c.out_dim + o]);
                if (!std.math.isFinite(g) or !std.math.isFinite(cv)) {
                    st.finite = false;
                    return st;
                }
                a2 += amag[o] * amag[o];
                ek += ((g - want) / sv) * ((g - want) / sv);
                ec += ((cv - want) / sv) * ((cv - want) / sv);
            }
            const mk = @sqrt(ek / a2);
            const mc = @sqrt(ec / a2);
            st.kern_max = @max(st.kern_max, mk);
            st.comp_max = @max(st.comp_max, mc);
            se_k += mk * mk;
            se_c += mc * mc;
            blocks += 1;
        }
    }
    st.rms_kern = @sqrt(se_k / @as(f64, @floatFromInt(blocks)));
    st.rms_comp = @sqrt(se_c / @as(f64, @floatFromInt(blocks)));
    return st;
}

pub fn weightReaderExact(n: u32, comptime cb: exl3.Codebook, comptime win: exl3.Window, comptime raw: bool, comptime reader: ReaderArm) !void {
    return weightReaderExactAt(n, cb, win, raw, reader, if (cb.tabledHashMask()) exl3.Decode.tabled(cb, .w15).table else null);
}

const ReaderArm = enum { lane, nax, simdmat };

pub fn weightReaderExactAt(n: u32, comptime cb: exl3.Codebook, comptime win: exl3.Window, comptime raw: bool, comptime reader: ReaderArm, table: ?u8) !void {
    const t = std.testing;
    const dec: exl3.Decode = .{ .codebook = cb, .window = win, .table = table };
    setDecodeParams(dec);
    defer setDecodeParams(.mul1);
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const source = if (reader == .simdmat)
        \\const uint lane = thread_position_in_grid.x % 32u;
        \\const uint tile = thread_position_in_grid.x / 32u;
        \\half2 p[4];
        \\smat_group<uint(NHW), true>((const device uint *)trellis + tile * (uint(NHW) / 2u), lane, p);
        \\for (uint j = 0u; j < 4u; j++) {
        \\  result[tile * 256u + lane * 8u + 2u * j] = as_type<ushort>(p[j].x);
        \\  result[tile * 256u + lane * 8u + 2u * j + 1u] = as_type<ushort>(p[j].y);
        \\}
    else if (reader == .lane)
        \\constexpr uint N = uint(NHW);
        \\const uint lane = thread_position_in_grid.x % 32u;
        \\const uint tile = thread_position_in_grid.x / 32u;
        \\const device uint *words = (const device uint *)trellis + tile * (uint(NHW) / 2u);
        \\const auto bits = exl3_lane<uint(NHW)>(words, lane);
        \\for (uint j = 0u; j < 8u; j += 2u) {
        \\  const uint2 cw = uint2(exl3_lane_word(bits, exl3_lane_sh(uint(NHW), j)), exl3_lane_word(bits, exl3_lane_sh(uint(NHW), j + 1u))) & uint2(0xffffu);
        \\  const half2 h = exl3_pairh(cw);
        \\  result[tile * 256u + lane * 8u + j] = as_type<ushort>(h.x);
        \\  result[tile * 256u + lane * 8u + j + 1u] = as_type<ushort>(h.y);
        \\}
    else
        \\const uint lane = thread_position_in_grid.x % 32u;
        \\const uint tile = thread_position_in_grid.x / 32u;
        \\const nfrag f = nax_wfrag_k<uint(NHW), true>((const device uint *)trellis + tile * (uint(NHW) / 2u), lane);
        \\for (uint j = 0u; j < 8u; j++) result[tile * 256u + lane * 8u + j] = as_type<ushort>(f[j]);
    ;
    const identity =
        \\static inline half2 exl3_raw_pair(uint2 cw) { return as_type<half2>(ushort2(cw)); }
        \\#undef exl3_pairh
        \\#undef exl3_mma_pairh
        \\#define exl3_pairh exl3_raw_pair
        \\#define exl3_mma_pairh exl3_raw_pair
        \\
    ;
    const header = comptime (if (reader == .simdmat) "" else GEMM_NAX_INCLUDES) ++ kernel_src.codebookHelpers(cb, win) ++ (if (raw) identity else "") ++ (if (reader == .simdmat) GEMM_SIMDMAT_FRAGS else GEMM_NAX_FRAGS);
    var kernel: ?mlx.mlx_fast_metal_kernel = null;
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const name = try std.fmt.allocPrintSentinel(alloc, "exl3_n{d}_reader_exact" ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win) ++ (if (raw) "_raw" else "_weights") ++ "_" ++ @tagName(reader), .{n}, 0);
    const k = try getNamedKernel(&kernel, (try kernel_src.tableKernelName(alloc, cb, name)).ptr, &.{"trellis"}, &.{"result"}, source, try kernel_src.withTableRows(alloc, cb, header));
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    var trellis_buf: [128 * exl3.Rate.max_n]u16 = undefined;
    const trellis_data = trellis_buf[0 .. 128 * n];
    var prng = std.Random.DefaultPrng.init(430);
    for (trellis_data) |*v| v.* = prng.random().int(u16);
    const tr = try host_side.made(mlx.mlx_array_new_data(trellis_data.ptr, &.{ 128, @intCast(n) }, 2, .uint16));
    defer _ = mlx.mlx_array_free(tr);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{ 128, 256 }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128 * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NHW", @intCast(n)));
    const inputs = mlx.mlx_vector_array_new_data(&.{tr}, 1);
    defer _ = mlx.mlx_vector_array_free(inputs);
    var outputs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs, k, inputs, cfg, s));
    var result = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_vector_array_get(&result, outputs, 0));
    try mlx.check(mlx.mlx_array_eval(result));
    const got = mlx.mlx_array_data_uint32(result) orelse return error.U16Unreadable;
    for (0..128) |tile| {
        var codes: [256]u16 = undefined;
        exl3.unpackTile(trellis_data[tile * n ..][0..n], .{ .n = n }, &codes);
        for (0..32) |lane| {
            const tau = 64 * (lane >> 4) + ((lane & 7) << 3) + ((lane >> 3) & 1);
            for ([_]usize{ 0, 1, 8, 9, 4, 5, 12, 13 }, 0..) |offset, j| {
                const weight = if (reader == .nax) 2 * tau + offset else lane * 8 + j;
                const code = codes[weight];
                const want = if (raw) code else if (cb == .pair1)
                    exl3.decodePair(codes[weight | 1] & win.mask(), exl3.pair1Pair(.{ .n = n }).?)[weight & 1]
                else if (dec.hashMask(.{ .n = n })) |hm|
                    exl3.decodeHashMask(code & win.mask(), hm)
                else
                    exl3.decodeCodeword(code & win.mask(), cb);
                try t.expectEqual(want, got[tile * 256 + lane * 8 + j]);
            }
        }
    }
}

fn n40PrefillBf16Truth(seed: u64, win: c_int, window_meta: ?bool) !void {
    return n40Bf16Truth(seed, win, 65, false, window_meta);
}

fn n40Bf16Truth(seed: u64, win: c_int, rows: usize, decode: bool, window_meta: ?bool) !void {
    const c = MoeCase{ .e = 8, .hidden = 256, .inter = 128, .topk = 8, .rows = rows, .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = seed, .banks = SERVED_W12_BANKS, .x_scale = 3, .window_meta = window_meta };
    return bf16TruthCase(c, win, decode);
}

fn bf16TruthCase(c: MoeCase, win: c_int, decode: bool) !void {
    if (!gemmNaxOn()) return error.SkipZigTest;
    return bf16TruthCaseAnyArm(c, win, decode);
}

fn bf16TruthCaseAnyArm(c: MoeCase, win: c_int, decode: bool) !void {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const hidden = c.hidden;
    const rows = c.rows;
    const seed = c.seed;
    setDecodeParams(c.dec);
    defer setDecodeParams(.mul1);
    const saved_win = gemm_win_cached;
    gemm_win_cached = win;
    defer gemm_win_cached = saved_win;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try moeFixture(alloc, c);
    defer f.deinit();
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |*v, *b| {
        b.* = @truncate(@as(u32, @bitCast(v.*)) >> 16);
        v.* = @bitCast(@as(u32, b.*) << 16);
    }
    _ = mlx.mlx_array_free(f.arrays[8]);
    f.arrays[8] = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(rows), @intCast(hidden) }, 2, .bfloat16));
    resetFusedDispatchCount();
    const ar = f.arrays;
    const y = if (decode)
        try moeSwigluFused(s, ar[8], ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], ar[7], ar[9], .bfloat16)
    else
        try moePrefillArm(s, &f, c.topk);
    defer _ = mlx.mlx_array_free(y);
    // Two or more rows prepare the pair input once per slot in its own dispatch; one row prepares in the pair.
    if (decode and (prepared_mid_force orelse false)) try std.testing.expectEqual(@as(u32, if (rows >= 2) 5 else 4), fusedDispatchCount());
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y));
    var yf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yf);
    try mlx.check(mlx.mlx_astype(&yf, y, .float32, s));
    try mlx.check(mlx.mlx_array_eval(yf));
    const got = mlx.mlx_array_data_float32(yf) orelse return error.F32Unreadable;
    var peaks: Exl3F32Peaks = .{};
    var err_new: f64 = 0;
    var err_comp: f64 = 0;
    var ulps_sq: f64 = 0;
    var decoded = try DecodedExperts.init(alloc, c.e);
    const truth = try alloc.alloc(f32, c.hidden);
    const cfs = try alloc.alloc(mlx.mlx_array, c.rows);
    var made_cfs: usize = 0;
    defer for (cfs[0..made_cfs]) |cf| {
        _ = mlx.mlx_array_free(cf);
    };
    const pending = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(pending);
    for (0..c.rows) |r| {
        const slots = f.slots[r * c.topk ..][0..c.topk];
        const scores = f.scores[r * c.topk ..][0..c.topk];
        const xr = try host_side.made(mlx.mlx_array_new_data(xb[r * c.hidden ..].ptr, &.{@intCast(hidden)}, 1, .bfloat16));
        defer _ = mlx.mlx_array_free(xr);
        const sr = try host_side.made(mlx.mlx_array_new_data(slots.ptr, &.{@intCast(c.topk)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(sr);
        const cr = try host_side.made(mlx.mlx_array_new_data(scores.ptr, &.{@intCast(c.topk)}, 1, .float32));
        defer _ = mlx.mlx_array_free(cr);
        const a = f.arrays;
        const composite = try moeSwigluIndexed(s, xr, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], sr, cr);
        defer _ = mlx.mlx_array_free(composite);
        var cb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(cb);
        try mlx.check(mlx.mlx_astype(&cb, composite, .bfloat16, s));
        cfs[r] = mlx.mlx_array_new();
        made_cfs += 1;
        try mlx.check(mlx.mlx_astype(&cfs[r], cb, .float32, s));
        try mlx.check(mlx.mlx_vector_array_append_value(pending, cfs[r]));
    }
    try mlx.check(mlx.mlx_eval(pending));
    for (0..c.rows) |r| {
        const slots = f.slots[r * c.topk ..][0..c.topk];
        const scores = f.scores[r * c.topk ..][0..c.topk];
        try exl3SwigluF32(alloc, f.xf[r * c.hidden ..][0..c.hidden], &f, c, slots, scores, &peaks, truth, &decoded);
        const comp = mlx.mlx_array_data_float32(cfs[r]) orelse return error.F32Unreadable;
        for (truth, 0..) |v, j| {
            const g: f64 = got[r * c.hidden + j];
            const b: f64 = comp[j];
            try std.testing.expect(std.math.isFinite(g) and std.math.isFinite(b) and std.math.isFinite(v));
            err_new += (g - v) * (g - v);
            err_comp += (b - v) * (b - v);
            const u = bf16Ulp(v);
            ulps_sq += u * u;
        }
    }
    if (@sqrt(err_new) > @sqrt(err_comp) + BF16_NO_WORSE_ULPS * @sqrt(ulps_sq)) {
        std.debug.print("n40 bf16 truth seed={d} win={d}: squared error {d:.9} > composite {d:.9} (rms bar {d} ulps of {d:.9})\n", .{ seed, win, err_new, err_comp, BF16_NO_WORSE_ULPS, @sqrt(ulps_sq) });
        return error.PrefillWorseThanComposite;
    }
}

/// The bf16 spacing at `v`, the unit a bf16 result's rounding is measured in.
fn bf16Ulp(v: f64) f64 {
    if (v == 0) return 0;
    return std.math.ldexp(@as(f64, 1), std.math.frexp(v).exponent - 8);
}

/// How far the kernel's rms error may sit above the composite's, in bf16 ulps: both round their stores to bf16,
/// and a flipped rounding moves either by a fraction of an ulp.
const BF16_NO_WORSE_ULPS = 0.1;

test "exl3 n40 NAX BF16 prefill no worse than composite against f32 truth" {
    for ([_]c_int{32}) |win| {
        for (0..3) |seed| try n40PrefillBf16Truth(318 + seed, win, null);
    }
}

test "exl3 BF16 prefill on the simdgroup-matrix body no worse than composite against f32 truth" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    var env: SimdOnly = .{};
    env.force();
    defer env.restore();
    gemm_simdmat_engaged = false;
    // Both window tables: the host-built one, and the GPU-built metadata with its sorted finish.
    for ([_]struct { rate: exl3.Rate, dec: exl3.Decode, window_meta: ?bool }{
        .{ .rate = .{ .n = 36 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .window_meta = null },
        .{ .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .window_meta = null },
        .{ .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .window_meta = true },
        .{ .rate = .{ .n = 48 }, .dec = .{ .codebook = .mcg, .window = .w15 }, .window_meta = true },
    }) |arm| {
        try bf16TruthCaseAnyArm(.{ .e = 8, .hidden = 256, .inter = 128, .topk = 8, .rows = 65, .rate = arm.rate, .dec = arm.dec, .seed = 318, .banks = SERVED_W12_BANKS, .x_scale = 3, .window_meta = arm.window_meta }, 32, false);
    }
    try std.testing.expect(gemm_simdmat_engaged);
}

test "exl3 sorted BF16 finish uses one dispatch and preserves f32 truth error" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(871);
    var xh: [16 * 128]u16 = undefined;
    var vh: [8 * 128]u16 = undefined;
    var sc: [16]f32 = undefined;
    var slots: [16]u32 = undefined;
    var inverse: [16]u32 = undefined;
    for (&xh) |*v| v.* = exl3.f32ToF16Bits(prng.random().float(f32) * 2 - 1);
    for (&vh) |*v| v.* = exl3.f32ToF16Bits(prng.random().float(f32));
    for (&sc, &slots, &inverse, 0..) |*v, *e, *iv, i| {
        v.* = prng.random().float(f32);
        e.* = @intCast(i % 8);
        iv.* = @intCast((5 * i + 3) % 16);
    }
    const x = mlx.mlx_array_new_data(&xh, &.{ 16, 128 }, 2, .float16);
    defer _ = mlx.mlx_array_free(x);
    const va = mlx.mlx_array_new_data(&vh, &.{ 8, 128 }, 2, .float16);
    defer _ = mlx.mlx_array_free(va);
    const sa = mlx.mlx_array_new_data(&sc, &.{16}, 1, .float32);
    defer _ = mlx.mlx_array_free(sa);
    const ea = mlx.mlx_array_new_data(&slots, &.{16}, 1, .uint32);
    defer _ = mlx.mlx_array_free(ea);
    const inv = mlx.mlx_array_new_data(&inverse, &.{16}, 1, .uint32);
    defer _ = mlx.mlx_array_free(inv);
    resetFusedDispatchCount();
    const y = try sorted_windows.finishSortedInverse(s, x, inv, va, ea, sa, 128, 2, 8, .bfloat16);
    defer _ = mlx.mlx_array_free(y);
    try std.testing.expectEqual(@as(u32, 1), fusedDispatchCount());
    var order_h: [16]u32 = undefined;
    for (inverse, 0..) |v, i| order_h[v] = @intCast(i);
    const order_a = mlx.mlx_array_new_data(&order_h, &.{16}, 1, .uint32);
    defer _ = mlx.mlx_array_free(order_a);
    const unsorted = try scatterSorted(s, x, order_a, 128, 16);
    defer _ = mlx.mlx_array_free(unsorted);
    const composite = try downFinishReduce(s, unsorted, va, ea, sa, 128, 2, 8, .bfloat16);
    defer _ = mlx.mlx_array_free(composite);
    var yf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yf);
    var cf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cf);
    try mlx.check(mlx.mlx_astype(&yf, y, .float32, s));
    try mlx.check(mlx.mlx_astype(&cf, composite, .float32, s));
    try mlx.check(mlx.mlx_array_eval(yf));
    try mlx.check(mlx.mlx_array_eval(cf));
    const yp = mlx.mlx_array_data_float32(yf) orelse return error.Unreadable;
    const cp = mlx.mlx_array_data_float32(cf) orelse return error.Unreadable;
    var en: f64 = 0;
    var ec: f64 = 0;
    for (0..2) |r| {
        var truth: [128]f32 = @splat(0);
        for (0..8) |k| {
            const slot = r * 8 + k;
            var h: [128]f32 = undefined;
            for (&h, 0..) |*v, j| v.* = exl3.f16BitsToF32(xh[inverse[slot] * 128 + j]);
            exl3.hadamard128(&h);
            for (&truth, h, 0..) |*v, a, j| v.* += a * exl3.f16BitsToF32(vh[slots[slot] * 128 + j]) * sc[slot];
        }
        for (truth, 0..) |v, j| {
            const g: f64 = yp[r * 128 + j];
            const c: f64 = cp[r * 128 + j];
            try std.testing.expect(std.math.isFinite(g) and std.math.isFinite(c));
            en += (g - v) * (g - v);
            ec += (c - v) * (c - v);
        }
    }
    try std.testing.expect(en <= ec);
}

test "exl3 prefill metadata and sorted finish preserve BF16 f32-truth bar" {
    for (0..3) |seed| try n40PrefillBf16Truth(318 + seed, 32, true);
}

test "exl3 n40 decode BF16 rows no worse than composite against f32 truth" {
    for (SEED_ROWS) |rows| try n40Bf16Truth(318, 32, rows, true, null);
}

var prepared_mid_force: ?bool = null;

test "exl3 n40 prepared mid adds one dispatch and preserves BF16 f32 truth" {
    prepared_mid_force = true;
    defer prepared_mid_force = null;
    for (SEED_ROWS) |rows| try n40Bf16Truth(318, 32, rows, true, null);
}

/// `metalReplaceAll` for a rewrite a kernel depends on: a pattern the source no longer holds is a
/// compile error, never a silently unchanged kernel.
pub fn metalReplaceFound(comptime source: []const u8, comptime old: []const u8, comptime replacement: []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    if (comptime std.mem.indexOf(u8, source, old) == null) @compileError("kernel rewrite pattern not found: " ++ old);
    return metalReplaceAll(source, old, replacement);
}

fn metalReplaceAll(comptime source: []const u8, comptime old: []const u8, comptime replacement: []const u8) [:0]const u8 {
    @setEvalBranchQuota(200000);
    const at = comptime std.mem.indexOf(u8, source, old) orelse return source ++ "";
    return comptime source[0..at] ++ replacement ++ metalReplaceAll(source[at + old.len ..], old, replacement);
}

pub const DECODE_MID_LINEAR_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(200000);
    const start = std.mem.indexOf(u8, DOWN_FUSED_SOURCE, "const float sc =").?;
    const end = start + std.mem.indexOf(u8, DOWN_FUSED_SOURCE[start..], "threadgroup_barrier(mem_flags::mem_threadgroup);").?;
    const head =
        \\const uint slot = uint(threadgroup_position_in_grid.y);
        \\const uint sg = uint(threadgroup_position_in_grid.x);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint eid = uint(slots[slot]);
        \\constexpr uint SGS = uint(IDIM) / 128u;
    ;
    break :blk head ++ "\n" ++ metalReplaceAll(DOWN_FUSED_SOURCE[start..end], "prepared[base", "prepared[(size_t)slot * uint(IDIM) + base");
};

/// `DECODE_MID_LINEAR_SOURCE` writing each 128-block in lane order so `DOWN_PREPARED_SOURCE` and
/// `downGroupedSource` read one device `half4` per lane and k-tile instead of four strided halves.
pub const DECODE_MID_SOURCE: [:0]const u8 = metalReplaceFound(DECODE_MID_LINEAR_SOURCE, "base + lane", "base + " ++ LANE_ORDER_SLOT);

pub const DOWN_PREPARED_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(400000);
    const start = std.mem.indexOf(u8, DOWN_FUSED_SOURCE, "const float sc =").?;
    const barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);";
    const end = start + std.mem.indexOf(u8, DOWN_FUSED_SOURCE[start..], barrier).? + barrier.len;
    const head = metalReplaceAll(DOWN_FUSED_SOURCE[0..start], "threadgroup half prepared[uint(IDIM)];", "");
    const tail = metalReplaceAll(DOWN_FUSED_SOURCE[end..], "const threadgroup half *pp", "const device half *pp");
    break :blk laneQuadReads(head ++ "const device half *prepared = middle + (size_t)slot * uint(IDIM);\n" ++ tail);
};

/// A multi-row block's slots routed to one expert share a threadgroup: the slot whose rank
/// among that expert's slots is a multiple of `GROUP` leads itself and the next `GROUP - 1`
/// (the other threadgroups return). Each weight is read and decoded once, then fed to every
/// member's accumulators in the single-slot kernel's order, so every slot's bytes equal the
/// lane-funnel kernel's.
const GROUP_SELECT_SOURCE =
    \\constexpr uint NW = (uint(NSLOTS) + 31u) / 32u;
    \\const uint eid = uint(slots[first]);
    \\uint members[GROUP];
    \\#pragma clang loop unroll(full)
    \\for (uint j = 0u; j < uint(GROUP); j++) members[j] = first;
    \\uint rank = 0u;
    \\uint m = 0u;
    \\for (uint i = 0u; i < NW; i++) {
    \\  const bool hit = i * 32u + lane < uint(NSLOTS) && uint(slots[i * 32u + lane]) == eid;
    \\  const uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(hit)));
    \\  const uint below = first >= (i + 1u) * 32u ? 0xffffffffu : (first <= i * 32u ? 0u : (1u << (first - i * 32u)) - 1u);
    \\  rank += popcount(word & below);
    \\  uint rem = word & ~below;
    \\  while (rem != 0u && m < uint(GROUP)) {
    \\    const uint at = i * 32u + ctz(rem);
    \\    if constexpr (uint(GROUP) == 2u) {
    \\      if (m == 0u) members[0] = at; else members[1] = at;
    \\    } else {
    \\      members[m] = at;
    \\    }
    \\    m++;
    \\    rem &= rem - 1u;
    \\  }
    \\}
    \\if (rank % uint(GROUP) != 0u) return;
    \\
;

const GROUP_MEMBERS_SOURCE = GROUP_SELECT_SOURCE ++
    \\const uint prow = (lane & 3u) * 2u;
    \\const uint pcol = lane >> 2u;
    \\constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\
;

/// Member counts a grouped kernel's loops are built for: a block of `m` members runs the smallest
/// rung that holds it, so a lone member or a pair does not feed a wide bucket's idle accumulators.
const GROUP_RUNGS = [_]u32{ 1, 2, 3, 4, 6, 8, 12, 16 };
/// Rungs wider than this decode a weight once and sweep the members over it: every member's
/// four inputs are not live at once.
const GROUP_STASH_ABOVE: u32 = 8;

/// `body(size, mc)` for each rung up to bucket `g`; `mc` is the rung's member count as source text.
fn groupLadder(comptime g: u32, comptime body: fn (comptime u32, comptime []const u8) []const u8) []const u8 {
    @setEvalBranchQuota(1000000);
    comptime var out: []const u8 = "if (m == 1u) {\n" ++ body(1, "1u") ++ "}";
    inline for (GROUP_RUNGS[1..]) |r| {
        if (r < g) out = out ++ std.fmt.comptimePrint(" else if (m <= {d}u) {{\n", .{r}) ++ body(r, std.fmt.comptimePrint("{d}u", .{r})) ++ "}";
    }
    return out ++ " else {\n" ++ body(g, "uint(GROUP)") ++ "}\n";
}

/// One funnel iteration (two k-tiles, `OTPT` output tiles) over `mc` members; `member_ptr`
/// points at member j's inputs for this iteration's first k-tile.
fn groupFunnelStep(comptime size: u32, comptime mc: []const u8, comptime member_ptr: []const u8) []const u8 {
    const loads = "exl3_lane_bits<N> merged[2][OTPT_CAP];\n" ++
        \\#pragma clang loop unroll(full)
        \\for (uint u = 0u; u < 2u; u++) {
        \\  #pragma clang loop unroll(full)
        \\  for (uint o = 0u; o < OTPT_CAP; o++) {
        \\    if (o >= uint(OTPT)) break;
        \\    const device uint *words = wp + u * SGS * OT * PACKED_W + o * PACKED_W;
        \\    merged[u][o] = exl3_lane<N>(words, lane);
        \\  }
        \\}
        \\
    ;
    if (size > GROUP_STASH_ABOVE) return loads ++
        \\float2 wq[2][OTPT_CAP][4];
        \\#pragma clang loop unroll(full)
        \\for (uint u = 0u; u < 2u; u++) {
        \\  #pragma clang loop unroll(full)
        \\  for (uint o = 0u; o < OTPT_CAP; o++) {
        \\    if (o >= uint(OTPT)) break;
        \\    #pragma clang loop unroll(full)
        \\    for (uint p = 0u; p < 4u; p++) {
        \\      wq[u][o][p] = exl3_decode2(uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(0xffffu));
        \\    }
        \\  }
        \\}
        \\
    ++ "#pragma clang loop unroll(full)\nfor (uint j = 0u; j < " ++ mc ++ "; j++) {\n  #pragma clang loop unroll(full)\n  for (uint u = 0u; u < 2u; u++) {\n    const auto q = " ++ member_ptr ++ " + u * SGS * TILE;\n" ++
        \\    half ins[4];
        \\    ins[0] = q[prow];
        \\    ins[1] = q[prow + 1u];
        \\    ins[2] = q[prow + 8u];
        \\    ins[3] = q[prow + 9u];
        \\    #pragma clang loop unroll(full)
        \\    for (uint o = 0u; o < OTPT_CAP; o++) {
        \\      if (o >= uint(OTPT)) break;
        \\      #pragma clang loop unroll(full)
        \\      for (uint p = 0u; p < 4u; p++) {
        \\        const uint ai = p & 2u;
        \\        acc[j][o][ai] = fma(float(ins[(p * 2u) & 3u]), wq[u][o][p].x, acc[j][o][ai]);
        \\        acc[j][o][ai + 1u] = fma(float(ins[(p * 2u + 1u) & 3u]), wq[u][o][p].y, acc[j][o][ai + 1u]);
        \\      }
        \\    }
        \\  }
        \\}
        \\wp += 2u * SGS * OT * PACKED_W;
        \\
    ;
    return loads ++
        \\#pragma clang loop unroll(full)
        \\for (uint u = 0u; u < 2u; u++) {
        \\
    ++ "  half ins[" ++ mc ++ "][4];\n  #pragma clang loop unroll(full)\n  for (uint j = 0u; j < " ++ mc ++ "; j++) {\n    const auto q = " ++ member_ptr ++ " + u * SGS * TILE;\n" ++
        \\    ins[j][0] = q[prow];
        \\    ins[j][1] = q[prow + 1u];
        \\    ins[j][2] = q[prow + 8u];
        \\    ins[j][3] = q[prow + 9u];
        \\  }
        \\  #pragma clang loop unroll(full)
        \\  for (uint o = 0u; o < OTPT_CAP; o++) {
        \\    if (o >= uint(OTPT)) break;
        \\    #pragma clang loop unroll(full)
        \\    for (uint p = 0u; p < 4u; p++) {
        \\      const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(0xffffu);
        \\      const float2 w = exl3_decode2(cw);
        \\      const uint ai = p & 2u;
        \\
    ++ "      #pragma clang loop unroll(full)\n      for (uint j = 0u; j < " ++ mc ++ "; j++) {\n" ++
        \\        acc[j][o][ai] = fma(float(ins[j][(p * 2u) & 3u]), w.x, acc[j][o][ai]);
        \\        acc[j][o][ai + 1u] = fma(float(ins[j][(p * 2u + 1u) & 3u]), w.y, acc[j][o][ai + 1u]);
        \\      }
        \\    }
        \\  }
        \\}
        \\wp += 2u * SGS * OT * PACKED_W;
        \\
    ;
}

/// The single-slot kernels' tile reduction for each of `mc` members, the first `m` stored. `y_at`
/// indexes the output with `mj` (member slot), `o` and `e`, the store's index within its 16-wide tile row.
fn groupEpilogue(comptime size: u32, comptime mc: []const u8, comptime y_at: []const u8, comptime cast: []const u8) []const u8 {
    const mj_expr = if (size == 1)
        "members[0]"
    else if (size == 2)
        "(j == 0u ? members[0] : members[1])"
    else
        "members[j]";
    return "#pragma clang loop unroll(full)\nfor (uint j = 0u; j < " ++ mc ++ "; j++) {\n" ++
        \\  #pragma clang loop unroll(full)
        \\  for (uint o = 0u; o < OTPT_CAP; o++) {
        \\    if (o >= uint(OTPT)) break;
        \\    float clo = acc[j][o][0] + acc[j][o][1];
        \\    float chi = acc[j][o][2] + acc[j][o][3];
        \\    clo += simd_shuffle_xor(clo, 1u);
        \\    chi += simd_shuffle_xor(chi, 1u);
        \\    clo += simd_shuffle_xor(clo, 2u);
        \\    chi += simd_shuffle_xor(chi, 2u);
        \\    if ((lane & 3u) == 0u) {
        \\      partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol] = clo;
        \\      partial[((j * uint(OTPT) + o) * SGS + sg) * 16u + pcol + 8u] = chi;
        \\    }
        \\  }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\for (uint t = lid; t < 16u * uint(OTPT) * m; t += 128u) {
        \\  const uint j = t / (16u * uint(OTPT));
        \\  const uint o = (t >> 4u) % uint(OTPT);
        \\  const uint e = t & 15u;
        \\  const uint mj = 
    ++ mj_expr ++ ";\n" ++
        \\  float sum = 0.0f;
        \\  #pragma clang loop unroll(full)
        \\  for (uint g = 0u; g < SGS; g++) {
        \\    sum += partial[((j * uint(OTPT) + o) * SGS + g) * 16u + e];
        \\  }
        \\
    ++ "  " ++ y_at ++ " = " ++ cast ++ "(exl3_out(sum));\n" ++
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\
    ;
}

fn pairFunnelRung(comptime size: u32, comptime mc: []const u8) []const u8 {
    return "for (uint tk = c0 + sg; tk < c1; tk += 2u * SGS) {\n" ++ groupFunnelStep(size, mc, "(pp + j * CHUNK)") ++
        \\  pp += 2u * SGS * TILE;
        \\}
        \\
    ;
}

fn pairEpilogueRung(comptime size: u32, comptime mc: []const u8) []const u8 {
    return groupEpilogue(size, mc, "y[(size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + e]", "");
}

/// `PAIR_GEMV_SOURCE`'s lane-funnel arm, grouped to `g` members. Members' prepared inputs are staged one
/// projection and one k chunk at a time, so threadgroup memory stays the single-slot 8 KiB.
pub fn pairGroupedSource(comptime g: u32) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    return
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\constexpr uint KSPAN = uint(IDIM) / uint(NSPLIT);
    \\constexpr uint CHUNK_FIT = (4096u / uint(GROUP)) / 128u * 128u;
    \\constexpr uint CHUNK = CHUNK_FIT < KSPAN ? CHUNK_FIT : KSPAN;
    \\#ifdef SUSHI_METALLIB
    \\constexpr uint OTPT_CAP = (uint(GROUP) <= 2u) ? 2u : 1u;
    \\#else
    \\constexpr uint OTPT_CAP = uint(OTPT);
    \\#endif
    \\threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];
    \\threadgroup half prepared[uint(GROUP) * CHUNK];
    \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
    \\const uint first = uint(threadgroup_position_in_grid.y);
    \\const uint split = uint(threadgroup_position_in_grid.z);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\const uint tiles_per_split = (IT + uint(NSPLIT) - 1u) / uint(NSPLIT);
    \\const uint tk0 = split * tiles_per_split;
    \\const uint tk1 = min(tk0 + tiles_per_split, IT);
    \\const float psc = 0.08838834764831845f;
    \\
    ++ GROUP_MEMBERS_SOURCE ++
        \\for (uint proj = 0u; proj < 2u; proj++) {
        \\  const device half *suh = (proj == 0u) ? suhg : suhu;
        \\  const device ushort *trellis = (proj == 0u) ? tg : tu;
        \\  device float *y = (proj == 0u) ? yg : yu;
        \\  float acc[GROUP][OTPT_CAP][4] = {};
        \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);
        \\  const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
        \\  for (uint c0 = tk0; c0 < tk1; c0 += CHUNK / TILE) {
        \\    const uint c1 = min(c0 + CHUNK / TILE, tk1);
        \\    const uint nb = (c1 - c0) * TILE / 128u;
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    for (uint j = 0u; j < m; j++) {
        \\      for (uint blk = sg; blk < nb; blk += SGS) {
        \\        const uint pbase = c0 * TILE + blk * 128u;
        \\        const size_t xr = (size_t)(members[j] / uint(TOPK)) * (size_t)(IDIM) + pbase;
        \\        const size_t sr = (size_t)eid * (size_t)(IDIM) + pbase;
        \\        float4 v = float4(
        \\          float(x[xr + lane]) * float(suh[sr + lane]),
        \\          float(x[xr + lane + 32u]) * float(suh[sr + lane + 32u]),
        \\          float(x[xr + lane + 64u]) * float(suh[sr + lane + 64u]),
        \\          float(x[xr + lane + 96u]) * float(suh[sr + lane + 96u]));
        \\        for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
        \\          const float p0 = simd_shuffle_xor(v.x, bit);
        \\          const float p1 = simd_shuffle_xor(v.y, bit);
        \\          const float p2 = simd_shuffle_xor(v.z, bit);
        \\          const float p3 = simd_shuffle_xor(v.w, bit);
        \\          const bool lower = (lane & bit) == 0u;
        \\          v.x = lower ? v.x + p0 : p0 - v.x;
        \\          v.y = lower ? v.y + p1 : p1 - v.y;
        \\          v.z = lower ? v.z + p2 : p2 - v.z;
        \\          v.w = lower ? v.w + p3 : p3 - v.w;
        \\        }
        \\        const float s0 = v.x + v.y;
        \\        const float s1 = v.x - v.y;
        \\        const float s2 = v.z + v.w;
        \\        const float s3 = v.z - v.w;
        \\        const uint pw = j * CHUNK + blk * 128u;
        \\        prepared[pw + lane] = half((s0 + s2) * psc);
        \\        prepared[pw + lane + 32u] = half((s1 + s3) * psc);
        \\        prepared[pw + lane + 64u] = half((s0 - s2) * psc);
        \\        prepared[pw + lane + 96u] = half((s1 - s3) * psc);
        \\      }
        \\    }
        \\    threadgroup_barrier(mem_flags::mem_threadgroup);
        \\    const threadgroup half *pp = prepared + sg * TILE;
        \\
    ++ groupLadder(g, pairFunnelRung) ++
        \\  }
        \\
    ++ groupLadder(g, pairEpilogueRung) ++
        \\}
        \\
    ;
}

fn downGroupedBody(comptime size: u32, comptime mc: []const u8) []const u8 {
    return "float acc[" ++ mc ++ "][OTPT_CAP][4] = {};\n" ++
        \\const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);
        \\const device uint *wp = trellis_e + ((size_t)sg * (size_t)OT + ot) * PACKED_W;
        \\const device half *pbase = middle + sg * TILE;
        \\
    ++ "uint po[" ++ mc ++ "];\n#pragma clang loop unroll(full)\nfor (uint j = 0u; j < " ++ mc ++ "; j++) po[j] = members[j] * uint(IDIM);\n" ++
        \\for (uint tk = sg; tk < IT; tk += 2u * SGS) {
        \\
    ++ groupFunnelStep(size, mc, "(pbase + po[j])") ++
        \\  pbase += 2u * SGS * TILE;
        \\}
        \\
    ++ groupEpilogue(size, mc, "y[(size_t)mj * (size_t)(ODIM) + (ot + o) * TILE + e]", "half");
}

/// `DOWN_PREPARED_SOURCE`'s lane-funnel arm, grouped to `g` members; each member reads its own lane-ordered middle.
pub fn downGroupedSource(comptime g: u32) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    return laneQuadReads(
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\#ifdef SUSHI_METALLIB
    \\constexpr uint OTPT_CAP = (uint(GROUP) <= 2u) ? 2u : 1u;
    \\#else
    \\constexpr uint OTPT_CAP = uint(OTPT);
    \\#endif
    \\threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];
    \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
    \\const uint first = uint(threadgroup_position_in_grid.y);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\
    ++ GROUP_MEMBERS_SOURCE ++ groupLadder(g, downGroupedBody));
}

/// Where lane `lane`'s value of a 128-block lands in lane order: each 16-row tile keeps rows
/// (2q, 2q+1, 2q+8, 2q+9) at 4q..4q+3, the four a GEMV lane with `lane & 3 == q` reads.
pub const LANE_ORDER_SLOT = "((lane & 16u) + ((lane & 7u) >> 1u) * 4u + ((lane & 15u) >> 3u) * 2u + (lane & 1u))";

/// A decode GEMV source reading its prepared input as one device half4 per lane and k-tile from a
/// lane-ordered buffer instead of four halves; the values and their order are unchanged.
fn laneQuadReads(comptime src: [:0]const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    var out: [:0]const u8 = src;
    for ([_][2][]const u8{
        .{ "pp[u * SGS * TILE + row", "pp + u * SGS * TILE" },
        .{ "prepared[xb + (tk - tk0) * TILE + row", "prepared + xb + (tk - tk0) * TILE" },
        .{ "prepared[tk * TILE + row", "prepared + tk * TILE" },
    }) |r| {
        if (std.mem.indexOf(u8, out, "const float in0 = float(" ++ r[0] ++ "0]);") == null) continue;
        out = metalReplaceAll(out, "const float in0 = float(" ++ r[0] ++ "0]);", "const float4 in4 = float4(*((const device half4 *)(" ++ r[1] ++ " + (lane & 3u) * 4u)));\nconst float in0 = in4.x;");
        out = metalReplaceFound(out, "const float in1 = float(" ++ r[0] ++ "1]);", "const float in1 = in4.y;");
        out = metalReplaceFound(out, "const float in2 = float(" ++ r[0] ++ "2]);", "const float in2 = in4.z;");
        out = metalReplaceFound(out, "const float in3 = float(" ++ r[0] ++ "3]);", "const float in3 = in4.w;");
    }
    if (std.mem.indexOf(u8, out, "ins[j][0] = q[prow];") != null) {
        out = metalReplaceAll(out, "ins[j][0] = q[prow];", "const half4 in4 = *((const device half4 *)(q + (lane & 3u) * 4u));\n    ins[j][0] = in4.x;");
        out = metalReplaceFound(out, "ins[j][1] = q[prow + 1u];", "ins[j][1] = in4.y;");
        out = metalReplaceFound(out, "ins[j][2] = q[prow + 8u];", "ins[j][2] = in4.z;");
        out = metalReplaceFound(out, "ins[j][3] = q[prow + 9u];", "ins[j][3] = in4.w;");
    }
    if (std.mem.indexOf(u8, out, "ins[0] = q[prow];") != null) {
        out = metalReplaceAll(out, "ins[0] = q[prow];", "const half4 in4 = *((const device half4 *)(q + (lane & 3u) * 4u));\n    ins[0] = in4.x;");
        out = metalReplaceFound(out, "ins[1] = q[prow + 1u];", "ins[1] = in4.y;");
        out = metalReplaceFound(out, "ins[2] = q[prow + 8u];", "ins[2] = in4.z;");
        out = metalReplaceFound(out, "ins[3] = q[prow + 9u];", "ins[3] = in4.w;");
    }
    if (std.mem.indexOf(u8, out, "in4") == null) @compileError("no prepared read was rewritten");
    if (std.mem.indexOf(u8, out, "row0]") != null or std.mem.indexOf(u8, out, "q[prow]") != null) @compileError("a prepared read kept the natural layout");
    return out;
}

/// The prepared pair kernel's source grouped to bucket `group`, for the rate-grouped chain to rewrite per rate class.
pub fn pairPreparedGroupedText(group: c_int) ![:0]const u8 {
    inline for (GROUP_BUCKETS) |bucket| {
        if (group == bucket) return comptime pairPreparedGroupedSource(@intCast(bucket));
    }
    return error.BadExl3Group;
}

/// The prepared down kernel's source grouped to bucket `group`.
pub fn downPreparedGroupedText(group: c_int) ![:0]const u8 {
    inline for (GROUP_BUCKETS) |bucket| {
        if (group == bucket) return comptime downGroupedSource(@intCast(bucket));
    }
    return error.BadExl3Group;
}

/// A slot's Hadamard-prepared input for both projections, `[slot][gate|up][IDIM]` f16: the values
/// `PAIR_GEMV_SOURCE` otherwise re-derives in every threadgroup of the slot, in lane order.
pub const PAIR_PREP_SOURCE: [:0]const u8 = metalReplaceFound(PAIR_PREP_BODY, "LANE_SLOT", LANE_ORDER_SLOT);
const PAIR_PREP_BODY: [:0]const u8 =
    \\const uint block = uint(threadgroup_position_in_grid.x);
    \\const uint slot = uint(threadgroup_position_in_grid.y);
    \\const uint pj = uint(threadgroup_position_in_grid.z);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint eid = uint(slots[slot]);
    \\const uint pbase = block * 128u;
    \\const size_t xr = (size_t)(slot / uint(TOPK)) * (size_t)(IDIM) + pbase;
    \\const size_t sr = (size_t)eid * (size_t)(IDIM) + pbase;
    \\const float psc = 0.08838834764831845f;
    \\const device half *suh = (pj == 0u) ? suhg : suhu;
    \\float4 v = float4(
    \\  float(x[xr + lane]) * float(suh[sr + lane]),
    \\  float(x[xr + lane + 32u]) * float(suh[sr + lane + 32u]),
    \\  float(x[xr + lane + 64u]) * float(suh[sr + lane + 64u]),
    \\  float(x[xr + lane + 96u]) * float(suh[sr + lane + 96u]));
    \\for (ushort bit = 1u; bit <= 16u; bit <<= 1u) {
    \\  const float p0 = simd_shuffle_xor(v.x, bit);
    \\  const float p1 = simd_shuffle_xor(v.y, bit);
    \\  const float p2 = simd_shuffle_xor(v.z, bit);
    \\  const float p3 = simd_shuffle_xor(v.w, bit);
    \\  const bool lower = (lane & bit) == 0u;
    \\  v.x = lower ? v.x + p0 : p0 - v.x;
    \\  v.y = lower ? v.y + p1 : p1 - v.y;
    \\  v.z = lower ? v.z + p2 : p2 - v.z;
    \\  v.w = lower ? v.w + p3 : p3 - v.w;
    \\}
    \\const float s0 = v.x + v.y;
    \\const float s1 = v.x - v.y;
    \\const float s2 = v.z + v.w;
    \\const float s3 = v.z - v.w;
    \\const size_t pw = ((size_t)slot * 2u + pj) * (size_t)(IDIM) + pbase + LANE_SLOT;
    \\prep[pw] = half((s0 + s2) * psc);
    \\prep[pw + 32u] = half((s1 + s3) * psc);
    \\prep[pw + 64u] = half((s0 - s2) * psc);
    \\prep[pw + 96u] = half((s1 - s3) * psc);
;

/// `PAIR_GEMV_SOURCE` reading its slot's prepared input from device memory instead of
/// preparing its K span in threadgroup memory; every arm reads the same values in the same order.
pub const PAIR_GEMV_PREPARED_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(400000);
    const start = std.mem.indexOf(u8, PAIR_GEMV_SOURCE, "threadgroup half prepared[2u * KSPAN];").?;
    const barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    const end = start + std.mem.indexOf(u8, PAIR_GEMV_SOURCE[start..], barrier).? + barrier.len;
    const body = PAIR_GEMV_SOURCE[0..start] ++ "const device half *prepared = prep + (size_t)slot * 2u * uint(IDIM) + tk0 * TILE;\n" ++ PAIR_GEMV_SOURCE[end..];
    break :blk laneQuadReads(metalReplaceFound(metalReplaceFound(body, "const uint xb = proj * KSPAN;", "const uint xb = proj * uint(IDIM);"), "const threadgroup half *pp", "const device half *pp"));
};

fn pairPreparedGroupedBody(comptime size: u32, comptime mc: []const u8) []const u8 {
    return
    \\for (uint proj = 0u; proj < 2u; proj++) {
    \\  const device ushort *trellis = (proj == 0u) ? tg : tu;
    \\  device float *y = (proj == 0u) ? yg : yu;
    \\
    ++ "  float acc[" ++ mc ++ "][OTPT_CAP][4] = {};\n" ++
        \\  const device uint *trellis_e = (const device uint *)(trellis + ((size_t)eid * (size_t)IT * (size_t)OT) * N);
        \\  const device uint *wp = trellis_e + ((size_t)(tk0 + sg) * (size_t)OT + ot) * PACKED_W;
        \\  const device half *pbase = prep + (size_t)proj * uint(IDIM) + (tk0 + sg) * TILE;
        \\
    ++ "  uint po[" ++ mc ++ "];\n  #pragma clang loop unroll(full)\n  for (uint j = 0u; j < " ++ mc ++ "; j++) po[j] = members[j] * (2u * uint(IDIM));\n" ++
        \\  for (uint tk = tk0 + sg; tk < tk1; tk += 2u * SGS) {
        \\
    ++ groupFunnelStep(size, mc, "(pbase + po[j])") ++
        \\    pbase += 2u * SGS * TILE;
        \\  }
        \\
    ++ groupEpilogue(size, mc, "y[(size_t)(mj * uint(NSPLIT) + split) * (size_t)(ODIM) + (ot + o) * TILE + e]", "") ++
        \\}
        \\
    ;
}

/// `pairGroupedSource` on the prepared input: members read their own prepared rows.
pub fn pairPreparedGroupedSource(comptime g: u32) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    return laneQuadReads(
        \\constexpr uint TILE = 16u;
        \\constexpr uint N = uint(NHW);
        \\constexpr uint PACKED_W = N / 2u;
        \\constexpr uint IT = uint(IDIM) / TILE;
        \\constexpr uint OT = uint(ODIM) / TILE;
        \\constexpr uint SGS = 4u;
        \\#ifdef SUSHI_METALLIB
        \\constexpr uint OTPT_CAP = (uint(GROUP) <= 2u) ? 2u : 1u;
        \\#else
        \\constexpr uint OTPT_CAP = uint(OTPT);
        \\#endif
        \\threadgroup float partial[4 * 16 * OTPT_CAP * uint(GROUP)];
        \\const uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT);
        \\const uint first = uint(threadgroup_position_in_grid.y);
        \\const uint split = uint(threadgroup_position_in_grid.z);
        \\const uint sg = uint(simdgroup_index_in_threadgroup);
        \\const uint lane = uint(thread_index_in_simdgroup);
        \\const uint lid = uint(thread_index_in_threadgroup);
        \\const uint tiles_per_split = (IT + uint(NSPLIT) - 1u) / uint(NSPLIT);
        \\const uint tk0 = split * tiles_per_split;
        \\const uint tk1 = min(tk0 + tiles_per_split, IT);
        \\
    ++ GROUP_MEMBERS_SOURCE ++ groupLadder(g, pairPreparedGroupedBody));
}

const PairPrepKeyD = struct { in_dim: c_int, nslots: c_int, topk: c_int };
var pair_prep_cfgs: kernel_src.CfgCache(PairPrepKeyD, 8) = .{};
var pair_prep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var pair_gemv_prepared_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var pair_gemv_prepared_grouped_kernel: GroupedSlots = @splat(kernel_src.no_kernels);

/// Each slot's gate and up inputs, Hadamard-prepared once: `[nslots * 2, in_dim]` f16.
pub fn pairPrepare(s: mlx.mlx_stream, x: mlx.mlx_array, suhg: mlx.mlx_array, suhu: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, nslots: c_int, topk: c_int) !mlx.mlx_array {
    const key = PairPrepKeyD{ .in_dim = in_dim, .nslots = nslots, .topk = topk };
    const cfg = pair_prep_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ nslots * 2, in_dim }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(in_dim, 128) * 32, nslots, 2));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "IDIM", in_dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "TOPK", topk));
        pair_prep_cfgs.put(key, c);
        break :blk c;
    };
    const kernel = try getNamedKernel(&pair_prep_kernel, "sushi_exl3_pair_prepare", &.{ "x", "suhg", "suhu", "slots" }, &.{"prep"}, PAIR_PREP_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ x, suhg, suhu, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var prep = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(prep);
    try mlx.check(mlx.mlx_vector_array_get(&prep, ov, 0));
    return prep;
}

/// `pairGemv` on `pairPrepare`'s output: the same planes, bit for bit.
pub fn pairGemvPrepared(s: mlx.mlx_stream, prep: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, out_dim: c_int, nslots: c_int, topk: c_int, group_ask: c_int) !struct { mlx.mlx_array, mlx.mlx_array } {
    const tsh = mlx.getShape(tg);
    const rate = try packedRate(tsh[tsh.len - 1]);
    if (mlx.getShape(tu)[mlx.getShape(tu).len - 1] != tsh[tsh.len - 1]) return error.BadExl3Shape;
    const funnel = gemvLayout(@divExact(out_dim, 16));
    const group: c_int = if (funnel.funnel) group_ask else 0;
    const layout = groupedLayout(funnel, group);
    const cfg = try pairGemvConfig(in_dim, out_dim, nslots, topk, rate, layout, group);
    const ins = [_][*:0]const u8{ "prep", "tg", "tu", "slots" };
    const outs = [_][*:0]const u8{ "yg", "yu" };
    const kernel = if (group > 0)
        try groupedKernel(&pair_gemv_prepared_grouped_kernel, "sushi_exl3_pair_gemv_prepared_grouped", &ins, &outs, pairPreparedGroupedSource, group)
    else
        try kernel_src.codebookKernel(&pair_gemv_prepared_kernel, "sushi_exl3_pair_gemv_prepared", &ins, &outs, PAIR_GEMV_PREPARED_SOURCE);
    logGroupedEngaged(group);
    const ov = try applyOuts(s, kernel, &.{ prep, tg, tu, slots }, cfg, 2);
    logFunnel(layout.funnel, rate.n, .pair, .float16);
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
var grouped_engaged: bool = false;

fn prepareDecodeMid(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, nsplit: c_int) !mlx.mlx_array {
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
    const kernel = try getNamedKernel(&decode_mid_kernel, "sushi_exl3_decode_mid", &.{ "ig", "iu", "svhg", "svhu", "suhd", "slots" }, &.{"prepared"}, DECODE_MID_SOURCE, "");
    const outputs = try applyOuts(s, kernel, &.{ ig, iu, svhg, svhu, suhd, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(outputs);
    var middle = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(middle);
    try mlx.check(mlx.mlx_vector_array_get(&middle, outputs, 0));
    return middle;
}

fn downGemvPreparedMid(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, trellis: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, in_dim: c_int, out_dim: c_int, nslots: c_int, group_ask: c_int) !mlx.mlx_array {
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
    const kernel = if (group > 0)
        try groupedKernel(&down_prepared_grouped_kernel, "sushi_exl3_down_prepared_grouped", &.{ "middle", "trellis", "slots" }, &.{"y"}, downGroupedSource, group)
    else
        try kernel_src.codebookKernel(&down_prepared_kernel, "sushi_exl3_down_prepared", &.{ "middle", "trellis", "slots" }, &.{"y"}, DOWN_PREPARED_SOURCE);
    logGroupedEngaged(group);
    const outputs = try applyOuts(s, kernel, &.{ middle, trellis, slots }, cfg, 1);
    logFunnel(layout.funnel, rate.n, .prepared_down, mlx.mlx_array_dtype(middle));
    defer _ = mlx.mlx_vector_array_free(outputs);
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs, 0));
    return y;
}

fn preparedMidOn(hidden: c_int, inter: c_int, experts: c_int, topk: c_int, rows: c_int, dtype: mlx.mlx_dtype) bool {
    return policy.uniformPreparedMid(.{ .hidden = hidden, .inter = inter, .experts = experts, .topk = topk }, rows, dtype == .bfloat16, uniformOverrides());
}

test "exl3 prepared mid keys on MiMo and multi-row Flash-Next geometry, never on the rate" {
    try std.testing.expect(preparedMidOn(4096, 2048, 256, 8, 1, .bfloat16));
    try std.testing.expect(preparedMidOn(4096, 2048, 256, 8, 8, .bfloat16));
    try std.testing.expect(!preparedMidOn(4096, 2048, 256, 8, 9, .bfloat16));
    try std.testing.expect(!preparedMidOn(4096, 2048, 256, 8, 1, .float16));
    try std.testing.expect(!preparedMidOn(2560, 640, 512, 10, 1, .bfloat16));
    try std.testing.expect(preparedMidOn(2560, 640, 512, 10, 2, .bfloat16));
    try std.testing.expect(preparedMidOn(2560, 640, 512, 10, 9, .bfloat16));
    try std.testing.expect(!preparedMidOn(2560, 640, 512, 10, 10, .bfloat16));
    try std.testing.expect(!preparedMidOn(2560, 640, 512, 10, 4, .float16));
}

test "exl3 uniform decode short-circuits x dtype query when prepared-mid is off" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try moeFixture(alloc, .{ .e = 4, .hidden = 256, .inter = 128, .topk = 2, .rows = 1, .rate = .{ .n = 64 }, .dec = .mul1, .seed = 99 });
    defer f.deinit();
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |v, *b| b.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    const x_bf16 = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ 1, 256 }, 2, .bfloat16));
    defer _ = mlx.mlx_array_free(x_bf16);
    const a = f.arrays;
    for ([_]struct { x: mlx.mlx_array, dt: mlx.mlx_dtype }{
        .{ .x = a[8], .dt = .float16 },
        .{ .x = x_bf16, .dt = .bfloat16 },
    }) |case| {
        var queries: u64 = 0;
        for (0..2) |_| {
            const before = mlx.query_count;
            const out = try moeSwigluFused(s, case.x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], case.dt);
            queries = mlx.query_count - before;
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
        }
        // 6 shape queries in moeSwigluFusedWithShared (no eager mlx_array_dtype(x)) + 5 in pairGemv + 3 in downGemvFusedMid = 14.
        try std.testing.expectEqual(@as(u64, 14), queries);
    }
}

fn n48FunnelCase(cb: exl3.Codebook, rows: usize, seed: u64, decode: bool, prepared: ?bool) !void {
    prepared_mid_force = prepared;
    defer prepared_mid_force = null;
    try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = rows, .rate = .{ .n = 48 }, .dec = exl3.Decode.tabled(cb, .w12), .seed = seed, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, decode);
}

test "exl3 the n48 funnel engages for every codebook" {
    for (std.enums.values(exl3.Codebook)) |cb| {
        funnel_engaged = @splat(false);
        try n48FunnelCase(cb, 4, 318, true, null);
        try std.testing.expect(funnel_engaged[@backingInt(FunnelArm.pair)]);
    }
}

test "exl3 the n42 funnel engages on the decode and NAX arms and keeps the f32-truth bar" {
    const w15: exl3.Decode = .{ .codebook = .mcg, .window = .w15 };
    for ([_]struct { rows: usize, decode: bool, arms: []const FunnelArm }{
        .{ .rows = 4, .decode = true, .arms = &.{ .pair, .fused_mid_down } },
        .{ .rows = 33, .decode = false, .arms = &.{.nax} },
    }) |k| {
        funnel_engaged = @splat(false);
        try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = k.rows, .rate = .{ .n = 42 }, .dec = w15, .seed = 318, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, k.decode);
        for (k.arms) |arm| try std.testing.expect(funnel_engaged[@backingInt(arm)]);
    }
}

test "exl3 decode GEMV layout: the lane funnel carries two tiles, every other reader one" {
    const t = std.testing;
    defer setDecodeParams(.mul1);
    setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    try t.expectEqual(GemvLayout{ .funnel = true, .tiles = 2 }, gemvLayout(128));
    try t.expectEqual(GemvLayout{ .funnel = true, .tiles = 2 }, gemvLayout(40));
    try t.expectEqual(GemvLayout{ .funnel = true, .tiles = 1 }, gemvLayout(45));
    setDecodeParams(.{ .codebook = .mul1, .window = .w16 });
    try t.expectEqual(GemvLayout{ .funnel = true, .tiles = 2 }, gemvLayout(128));
    funnel_off_for_test = true;
    defer funnel_off_for_test = false;
    try t.expectEqual(GemvLayout{ .funnel = false, .tiles = 1 }, gemvLayout(128));
}

fn gemvOutBytes(a: mlx.mlx_array) ![]const u8 {
    try mlx.check(mlx.mlx_array_eval(a));
    const n = mlx.mlx_array_size(a);
    return switch (mlx.mlx_array_dtype(a)) {
        .float32 => std.mem.sliceAsBytes((mlx.mlx_array_data_float32(a) orelse return error.F32Unreadable)[0..n]),
        .float16 => std.mem.sliceAsBytes((mlx.mlx_array_data_float16(a) orelse return error.F16Unreadable)[0..n]),
        else => error.UnexpectedDtype,
    };
}

fn mcgReadersExact(comptime n: u32) !void {
    try weightReaderExact(n, .mcg, .w16, true, .lane);
    inline for (.{ .nax, .simdmat }) |reader| try weightReaderExact(n, .mcg, .w16, true, reader);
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

// Every rate the format admits reads its codewords exactly on every reader. The sorted GEMM takes the fast arms at
// K1, a three-word read, K4 (its own packed prefill branch) and the widest read; a rate that falls back to the
// generic reader fails here.
test "exl3 every admitted rate reads exactly on every reader, and the sorted GEMM takes the fast arms" {
    const w12: exl3.Decode = .{ .codebook = .mcg, .window = .w12 };
    inline for (.{ 16, 22, 24, 32, 40, 42, 48, 64, 96, 128 }) |n| try mcgReadersExact(n);
    for ([_]u32{ 16, 42, 64, 128 }) |n| {
        for ([_]bool{ false, true }) |fallback| {
            var env: SimdOnly = .{};
            if (fallback) env.force();
            defer if (fallback) env.restore();
            funnel_engaged = @splat(false);
            try sortedGemmParity(.{ .n = n }, w12, 32, 718 + n);
            const arm: FunnelArm = if (gemmNaxOn()) .nax else .simdmat;
            try std.testing.expectEqual(n != 64, funnel_engaged[@backingInt(arm)]);
        }
    }
}

/// GLM's clamped decode chain at one (rate, window): both lane kernels engage under every codebook
/// GLM's fast paths serve, and the bytes are the staged chain's.
fn laneChainBytesMatch(n: u32, dec: exl3.Decode, rows: usize, seed: u64) !void {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    setDecodeParams(dec);
    defer setDecodeParams(.mul1);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try moeFixture(arena.allocator(), .{ .hidden = 256, .inter = 256, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = n }, .dec = dec, .seed = seed, .banks = .{ 0.125, 0.25, 0.125, 0.25 }, .x_scale = 8 });
    defer f.deinit();
    const a = f.arrays;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, a[8], .bfloat16, s));
    const old = try clampedSortedReference(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16);
    defer _ = mlx.mlx_array_free(old);
    const lanes = lane_decode_dispatches;
    const got = try moeSwigluClamped(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16);
    defer _ = mlx.mlx_array_free(got);
    try std.testing.expectEqual(lanes + @as(usize, if (dec.codebook.servesLaneFastPaths()) 2 else 0), lane_decode_dispatches);
    var cs: [2]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (cs) |c| {
        _ = mlx.mlx_array_free(c);
    };
    try std.testing.expectEqualSlices(u8, try bf16Bytes(s, old, &cs[0]), try bf16Bytes(s, got, &cs[1]));
}

// A window is one mask in the decode helper every arm inlines, so each low rate's decoded weights are held to the host
// on every reader at the window table's ends: the narrowest mask and none. The sorted GEMM takes the fast arms there.
test "exl3 every K1.5 to K2 rate decodes exactly on every reader at the window ends, and the sorted GEMM takes the fast arms" {
    inline for (.{ 24, 26, 32 }) |n| {
        inline for (.{ exl3.Window.w8, exl3.Window.w16 }) |win| {
            inline for (.{ .lane, .nax, .simdmat }) |reader| try weightReaderExact(n, .mcg, win, false, reader);
            const dec: exl3.Decode = .{ .codebook = .mcg, .window = win };
            const seed: u64 = 100 * @as(u64, n) + win.bits();
            for ([_]bool{ false, true }) |fallback| {
                var env: SimdOnly = .{};
                if (fallback) env.force();
                defer if (fallback) env.restore();
                funnel_engaged = @splat(false);
                try sortedGemmParity(.{ .n = n }, dec, 32, seed);
                try std.testing.expect(funnel_engaged[@backingInt(if (gemmNaxOn()) FunnelArm.nax else FunnelArm.simdmat)]);
            }
        }
    }
}

const ALPHA_W15: exl3.Decode = .{ .codebook = .alpha, .window = .w15 };
pub const SPEC1_W15 = exl3.Decode.tabled(.spec1, .w15);
pub const STD1_W15 = exl3.Decode.tabled(.std1, .w15);

test "exl3 alpha prefill GEMM holds the host-decode parity bar on the NAX, simdgroup-matrix and scalar bodies" {
    defer gemm_simdmat_force = null;
    for ([_]exl3.Rate{ .{ .n = 32 }, .{ .n = 42 }, .{ .n = 48 }, exl3.Rate.fromK(4) }) |rate| {
        for ([_]?bool{ null, true, false }) |simdmat| {
            var env: SimdOnly = .{};
            if (simdmat != null) env.force();
            defer if (simdmat != null) env.restore();
            gemm_simdmat_force = simdmat;
            for (0..PARITY_SEEDS) |i| try sortedGemmParity(rate, ALPHA_W15, 32, 3001 + 10 * rate.n + i);
            if (rate.n == 42) for (0..PARITY_SEEDS) |i| {
                try reportGemmParity(try sortedGemmParityShape(rate, ALPHA_W15, 32, 3501 + i, .none, .{ .in_dim = 2560, .out_dim = 640 }));
            };
        }
    }
}

test "exl3 alpha decode chain matches the host SwiGLU reference and the host tile decode" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, ALPHA_W15);
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), ALPHA_W15);
    for (0..PARITY_SEEDS) |i| {
        for ([_]u32{ 32, 42, 48, 64 }) |n| try indexedParity(.{ .n = n }, 128, 128, 4, 10, 4001 + 10 * n + i, ALPHA_W15);
    }
    try indexedParity(.{ .n = 32 }, 2560, 640, 4, 10, 4901, ALPHA_W15);
    try indexedParity(.{ .n = 42 }, 640, 2560, 4, 10, 4903, ALPHA_W15);
}

test "exl3 alpha decode and prefill rows hold the f32-truth bar at Flash-Next's top-k" {
    for ([_]u32{ 32, 42, 48, 64 }) |n| {
        for ([_]usize{ 1, 4, 9, 33 }) |rows| {
            try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = rows, .rate = .{ .n = n }, .dec = ALPHA_W15, .seed = 5000 + 10 * n, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, rows <= DECODE_ROWS_MAX);
        }
    }
    for ([_]usize{ 1, 4 }) |rows| try bf16TruthCase(.{ .e = 32, .hidden = 2560, .inter = 640, .topk = 10, .rows = rows, .rate = .{ .n = 32 }, .dec = ALPHA_W15, .seed = 5900 + rows, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, true);
}

const PAIR1_W16: exl3.Decode = .{ .codebook = .pair1, .window = .w16 };
const PAIR1_NS = [_]u32{ 24, 28, 32, 36, 40, 42, 48, 56, 64 };

// K1.5, a fractional rate and K4's own branch; the readers hold every rate.
test "exl3 PAIR1 prefill GEMM holds the host-decode parity bar on the NAX, simdgroup-matrix and scalar bodies" {
    defer gemm_simdmat_force = null;
    for ([_]exl3.Rate{ .{ .n = 24 }, .{ .n = 42 }, exl3.Rate.fromK(4) }) |rate| {
        for ([_]?bool{ null, true, false }) |simdmat| {
            var env: SimdOnly = .{};
            if (simdmat != null) env.force();
            defer if (simdmat != null) env.restore();
            gemm_simdmat_force = simdmat;
            try sortedGemmParity(rate, PAIR1_W16, 32, 3001 + 10 * rate.n);
        }
    }
}

test "exl3 PAIR1 decode chain matches the host SwiGLU reference and the host tile decode" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, PAIR1_W16);
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), PAIR1_W16);
    for (0..PARITY_SEEDS) |i| {
        for (PAIR1_NS) |n| try indexedParity(.{ .n = n }, 128, 128, 4, 10, 4001 + 10 * n + i, PAIR1_W16);
    }
    try indexedParity(.{ .n = 32 }, 2560, 640, 4, 10, 4901, PAIR1_W16);
    try indexedParity(.{ .n = 42 }, 640, 2560, 4, 10, 4903, PAIR1_W16);
}

// K1.5, PAIR1's first three-word lane read and K4; one decode row, a verify block and a prefill.
test "exl3 PAIR1 decode and prefill rows hold the f32-truth bar at Flash-Next's top-k" {
    for ([_]struct { n: u32, rows: usize }{
        .{ .n = 24, .rows = 1 },
        .{ .n = 24, .rows = 33 },
        .{ .n = 46, .rows = 1 },
        .{ .n = 46, .rows = 4 },
        .{ .n = 64, .rows = 4 },
        .{ .n = 64, .rows = 33 },
    }) |c| {
        try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = c.rows, .rate = .{ .n = c.n }, .dec = PAIR1_W16, .seed = 5000 + 10 * c.n, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, c.rows <= DECODE_ROWS_MAX);
    }
    for ([_]usize{ 1, 4 }) |rows| try bf16TruthCase(.{ .e = 32, .hidden = 2560, .inter = 640, .topk = 10, .rows = rows, .rate = .{ .n = 32 }, .dec = PAIR1_W16, .seed = 5900 + rows, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, true);
}

test "exl3 GLM serves PAIR1 on its lane fast paths with the staged chain's bytes" {
    for ([_]u32{ 24, 36, 40 }) |n| for ([_]usize{ 1, 3, 4 }) |rows| try laneChainBytesMatch(n, PAIR1_W16, rows, 6200 + rows);
}

test "exl3 PAIR1 lane chains at n48 and n56 keep the staged chain's bytes, the third-word lanes of n56 among them" {
    for ([_]u32{ 48, 56 }) |n| for ([_]usize{ 1, 3 }) |rows| try laneChainBytesMatch(n, PAIR1_W16, rows, 6300 + n + rows);
}

test "exl3 GLM serves spec1 and std1 on its lane fast paths with the staged chain's bytes" {
    for ([_]exl3.Decode{ SPEC1_W15, STD1_W15 }) |dec| for ([_]usize{ 1, 3, 4 }) |rows| try laneChainBytesMatch(36, dec, rows, 6200 + rows);
}

// The shipping per-rate SPEC1 table (`spec1-w15`, covering all 57 rates n=16..128) decoded at a window other than its
// own (`.w12`), by every reader at the bank's own rate. A reader that took one pair for every bank, or the legacy pair,
// or another rate's row, fails against the host decode.
pub const SPEC1_PER_RATE: exl3.Decode = .{ .codebook = .spec1, .window = .w12, .table = codebook_tables.indexOf("spec1-w15") };
pub const PER_RATE_NS = sampleRates(24, 64, true);

fn perRate(win: exl3.Window) exl3.Decode {
    return .{ .codebook = .spec1, .window = win, .table = SPEC1_PER_RATE.table };
}

test "exl3 SPEC1 per-rate table: the prefill GEMM holds the host-decode parity bar on every body" {
    defer gemm_simdmat_force = null;
    for ([_]exl3.Rate{ .{ .n = 24 }, .{ .n = 42 }, .{ .n = 64 } }) |rate| {
        for ([_]?bool{ null, true, false }) |simdmat| {
            var env: SimdOnly = .{};
            if (simdmat != null) env.force();
            defer if (simdmat != null) env.restore();
            gemm_simdmat_force = simdmat;
            try sortedGemmParity(rate, SPEC1_PER_RATE, 32, 3001 + 10 * rate.n);
        }
    }
}

test "exl3 SPEC1 per-rate table: the decode chain matches the host SwiGLU reference and the host tile decode" {
    try fusedChainMatchesHost(exl3.fixtures.k2p5_mcg, .{ .n = 40 }, SPEC1_PER_RATE);
    try fusedChainMatchesHost(exl3.fixtures.k4, exl3.Rate.fromK(4), SPEC1_PER_RATE);
    for (0..PARITY_SEEDS) |i| {
        for (PER_RATE_NS) |n| try indexedParity(.{ .n = n }, 128, 128, 4, 10, 4001 + 10 * n + i, SPEC1_PER_RATE);
    }
    try indexedParity(.{ .n = 32 }, 2560, 640, 4, 10, 4901, SPEC1_PER_RATE);
    try indexedParity(.{ .n = 42 }, 640, 2560, 4, 10, 4903, SPEC1_PER_RATE);
}

test "exl3 SPEC1 per-rate table: decode and prefill rows hold the f32-truth bar at Flash-Next's top-k" {
    for ([_]struct { n: u32, rows: usize }{
        .{ .n = 24, .rows = 1 },
        .{ .n = 24, .rows = 33 },
        .{ .n = 42, .rows = 1 },
        .{ .n = 42, .rows = 4 },
        .{ .n = 64, .rows = 4 },
        .{ .n = 64, .rows = 33 },
    }) |c| {
        try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = c.rows, .rate = .{ .n = c.n }, .dec = SPEC1_PER_RATE, .seed = 5000 + 10 * c.n, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, c.rows <= DECODE_ROWS_MAX);
    }
}

// Each kernel of the chain decodes its own rate's row: two rates, on the one-row and the lane kernels.
test "exl3 SPEC1 per-rate table: GLM's lane fast paths keep the staged chain's bytes" {
    for ([_]u32{ 24, 64 }) |n| for ([_]usize{ 1, 4 }) |rows| try laneChainBytesMatch(n, perRate(.w12), rows, 6200 + rows);
}

// The rates beyond the K1.5 to K4 run, K1 to K1.375 and K4.125 to K8, on the shipping `spec1-w15` table: each reader,
// the prefill GEMM, the decode chain and the f32-truth bar, as at the rates above.
pub const SPEC1_WIDE_NS = sampleRates(24, 64, false);

test "exl3 SPEC1 below K1.5 and above K4: the prefill GEMM, the decode chain and the f32-truth bar hold" {
    defer gemm_simdmat_force = null;
    const dec = SPEC1_PER_RATE;
    const simdmats = [_]?bool{ null, true, false };
    const row_counts = [_]usize{ 1, 4, 33 };
    for (SPEC1_WIDE_NS, 0..) |n, ni| {
        const rate: exl3.Rate = .{ .n = n };
        const arm_set: []const ?bool = if (ni == 0) &simdmats else simdmats[ni % 3 .. ni % 3 + 1];
        for (arm_set) |simdmat| {
            var env: SimdOnly = .{};
            if (simdmat != null) env.force();
            defer if (simdmat != null) env.restore();
            gemm_simdmat_force = simdmat;
            try sortedGemmParity(rate, dec, 32, 3001 + 10 * n);
        }
        const rows_set: []const usize = if (n == 16 or n == 128) &row_counts else row_counts[ni % 3 .. ni % 3 + 1];
        for (rows_set) |rows| {
            try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 10, .rows = rows, .rate = rate, .dec = dec, .seed = 5000 + 10 * n, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, rows <= DECODE_ROWS_MAX);
        }
        try indexedParity(rate, 128, 128, 4, 10, 4001 + 10 * n, dec);
    }
}

fn bf16Bytes(s: mlx.mlx_stream, a: mlx.mlx_array, out: *mlx.mlx_array) ![]const u8 {
    try mlx.check(mlx.mlx_contiguous(out, a, false, s));
    try mlx.check(mlx.mlx_array_eval(out.*));
    const p = mlx.mlx_array_data_bfloat16(out.*) orelse return error.Bf16Unreadable;
    return std.mem.sliceAsBytes(p[0..mlx.mlx_array_size(out.*)]);
}

/// A MiMo verify block against each row's own one-row decode tick, on a bank so small that
/// the rows share most experts: every row's bytes must be its tick's (greedy MTP == serial).
fn verifyRowsMatchDecodeTicks(c: MoeCase) !void {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    setDecodeParams(c.dec);
    defer setDecodeParams(.mul1);
    prepared_mid_force = true;
    defer prepared_mid_force = null;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var f = try moeFixture(alloc, c);
    defer f.deinit();
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |v, *b| b.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    _ = mlx.mlx_array_free(f.arrays[8]);
    f.arrays[8] = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(c.rows), @intCast(c.hidden) }, 2, .bfloat16));
    const ar = f.arrays;
    grouped_engaged = false;
    const block = try moeSwigluFused(s, ar[8], ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], ar[7], ar[9], .bfloat16);
    defer _ = mlx.mlx_array_free(block);
    try std.testing.expect(grouped_engaged);
    var block_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block_c);
    const want = try bf16Bytes(s, block, &block_c);
    const row_bytes = c.hidden * 2;
    const k: c_int = @intCast(c.topk);
    for (0..c.rows) |ri| {
        const r: c_int = @intCast(ri);
        var x_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_r);
        try mlx.check(mlx.mlx_slice(&x_r, ar[8], &.{ r, 0 }, 2, &.{ r + 1, @intCast(c.hidden) }, 2, &.{ 1, 1 }, 2, s));
        var slots_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slots_r);
        try mlx.check(mlx.mlx_slice(&slots_r, ar[7], &.{r * k}, 1, &.{(r + 1) * k}, 1, &.{1}, 1, s));
        var scores_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_r);
        try mlx.check(mlx.mlx_slice(&scores_r, ar[9], &.{r * k}, 1, &.{(r + 1) * k}, 1, &.{1}, 1, s));
        const tick = try moeSwigluFused(s, x_r, ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], slots_r, scores_r, .bfloat16);
        defer _ = mlx.mlx_array_free(tick);
        var tick_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tick_c);
        try std.testing.expectEqualSlices(u8, try bf16Bytes(s, tick, &tick_c), want[ri * row_bytes ..][0..row_bytes]);
    }
}

test "exl3 MiMo verify rows sharing experts are bit-identical to their one-row decode ticks" {
    for ([_]usize{ 2, 3, 4 }) |rows| {
        try verifyRowsMatchDecodeTicks(.{ .e = 16, .hidden = 1024, .inter = 512, .topk = 8, .rows = rows, .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 318, .banks = SERVED_W12_BANKS, .x_scale = 3 });
    }
}

const GroupRoute = enum { one_expert, half, none, skewed };

fn shuffled(rnd: std.Random, row: []u32) void {
    rnd.shuffle(u32, row);
}

/// Planted overlap: `one_expert` puts every row on the same experts, `half` shares half of each row's
/// experts across all rows, `none` gives every row its own. Each row's order is shuffled so the sharing
/// slots do not line up by position.
fn plantedRouting(alloc: std.mem.Allocator, route: GroupRoute, rows: usize, topk: usize, e: usize, rnd: std.Random) ![]u32 {
    if (route == .skewed) return moeRouting(alloc, rows, topk, e, rnd);
    const out = try alloc.alloc(u32, rows * topk);
    const shared = if (route == .one_expert) topk else if (route == .half) topk / 2 else 0;
    for (0..rows) |r| {
        const row = out[r * topk ..][0..topk];
        for (row[0..shared], 0..) |*v, i| v.* = @intCast(i);
        for (row[shared..], 0..) |*v, i| v.* = @intCast(shared + r * (topk - shared) + i);
        shuffled(rnd, row);
    }
    return out;
}

fn plantedExperts(route: GroupRoute, rows: usize, topk: usize) usize {
    return switch (route) {
        .one_expert => topk,
        .half => topk / 2 + rows * (topk - topk / 2),
        .none => rows * topk,
        .skewed => @max(topk + 6, 24),
    };
}

/// A multi-row block on the grouped arm of capacity `bucket` against each row's own one-row decode tick:
/// every row's bytes must be its tick's.
fn groupedRowsMatchTicks(c: MoeCase, route: GroupRoute, bucket: c_int, selfprep: bool) !void {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    setDecodeParams(c.dec);
    defer setDecodeParams(.mul1);
    defer {
        prepared_mid_force = null;
        group_force = null;
        pair_selfprep_for_test = false;
    }
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var e_case = c;
    e_case.e = plantedExperts(route, c.rows, c.topk);
    var f = try moeFixture(alloc, e_case);
    defer f.deinit();
    var prng = std.Random.DefaultPrng.init(c.seed ^ 0x9e3779b9);
    const slots = try plantedRouting(alloc, route, c.rows, c.topk, e_case.e, prng.random());
    _ = mlx.mlx_array_free(f.arrays[7]);
    f.arrays[7] = try host_side.made(mlx.mlx_array_new_data(slots.ptr, &.{@intCast(slots.len)}, 1, .uint32));
    const xb = try alloc.alloc(u16, f.xf.len);
    for (f.xf, xb) |v, *b| b.* = @truncate(@as(u32, @bitCast(v)) >> 16);
    _ = mlx.mlx_array_free(f.arrays[8]);
    f.arrays[8] = try host_side.made(mlx.mlx_array_new_data(xb.ptr, &.{ @intCast(c.rows), @intCast(c.hidden) }, 2, .bfloat16));
    const ar = f.arrays;
    prepared_mid_force = true;
    group_force = bucket;
    pair_selfprep_for_test = selfprep;
    grouped_widest = 0;
    const block = try moeSwigluFused(s, ar[8], ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], ar[7], ar[9], .bfloat16);
    defer _ = mlx.mlx_array_free(block);
    try std.testing.expectEqual(bucket, grouped_widest);
    var block_c = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(block_c);
    const want = try bf16Bytes(s, block, &block_c);
    prepared_mid_force = false;
    group_force = null;
    pair_selfprep_for_test = false;
    const row_bytes = c.hidden * 2;
    const k: c_int = @intCast(c.topk);
    for (0..c.rows) |ri| {
        const r: c_int = @intCast(ri);
        var x_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x_r);
        try mlx.check(mlx.mlx_slice(&x_r, ar[8], &.{ r, 0 }, 2, &.{ r + 1, @intCast(c.hidden) }, 2, &.{ 1, 1 }, 2, s));
        var slots_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slots_r);
        try mlx.check(mlx.mlx_slice(&slots_r, ar[7], &.{r * k}, 1, &.{(r + 1) * k}, 1, &.{1}, 1, s));
        var scores_r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores_r);
        try mlx.check(mlx.mlx_slice(&scores_r, ar[9], &.{r * k}, 1, &.{(r + 1) * k}, 1, &.{1}, 1, s));
        const tick = try moeSwigluFused(s, x_r, ar[0], ar[3], ar[4], ar[1], ar[3], ar[4], ar[2], ar[5], ar[6], slots_r, scores_r, .bfloat16);
        defer _ = mlx.mlx_array_free(tick);
        var tick_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tick_c);
        try std.testing.expectEqualSlices(u8, try bf16Bytes(s, tick, &tick_c), want[ri * row_bytes ..][0..row_bytes]);
    }
}

const GROUP_ROUTES = [_]GroupRoute{ .one_expert, .half, .none, .skewed };

fn naturalBucket(rows: usize) c_int {
    for (GROUP_BUCKETS) |b| if (rows <= b) return b;
    return GROUP_BUCKETS[GROUP_BUCKETS.len - 1];
}

/// The served grouping (`DECODE_GROUP_MEMBERS`) on verify blocks of `rows_set` under each of `routes`.
fn groupedCodecSweep(dec: exl3.Decode, n: u32, seed: u64, rows_set: []const usize, routes: []const GroupRoute) !void {
    for (rows_set) |rows| for (routes) |route| {
        const c: MoeCase = .{ .e = 0, .hidden = 1024, .inter = 512, .topk = 10, .rows = rows, .rate = .{ .n = n }, .dec = dec, .seed = seed + rows, .banks = SERVED_W12_BANKS, .x_scale = 3 };
        try groupedRowsMatchTicks(c, route, DECODE_GROUP_MEMBERS, false);
    };
}

// Every planted overlap at the narrowest block and the widest the prepared arm serves (its slots span three ballot
// words); the grouping is codec-free, so another codebook runs one block.
test "exl3 grouped decode rows are bit-identical to their one-row ticks at the served grouping, planted overlap, MCG and MUL1" {
    try groupedCodecSweep(.{ .codebook = .mcg, .window = .w12 }, 40, 11000, &.{ 2, 8 }, &GROUP_ROUTES);
    try groupedCodecSweep(.mul1, 64, 11200, &.{8}, &.{.half});
}

test "exl3 grouped decode rows are bit-identical to their one-row ticks under PAIR1 and SPEC1" {
    try groupedCodecSweep(PAIR1_W16, 36, 11300, &.{8}, &.{.half});
    try groupedCodecSweep(SPEC1_W15, 42, 11400, &.{8}, &.{.half});
}

test "exl3 the served grouping stays the MiMo pair: prepared multi-row blocks only" {
    try std.testing.expectEqual(@as(c_int, 2), decodeGroupFor(true, 4096, 2048, 4, 32));
    try std.testing.expectEqual(@as(c_int, 2), decodeGroupFor(true, 4096, 2048, 8, 64));
    try std.testing.expectEqual(@as(c_int, 0), decodeGroupFor(true, 4096, 2048, 1, 8));
    try std.testing.expectEqual(@as(c_int, 0), decodeGroupFor(false, 4096, 2048, 4, 40));
    try std.testing.expectEqual(@as(c_int, 0), decodeGroupFor(true, 2560, 640, 4, 40));
    grouped_off_for_test = true;
    defer grouped_off_for_test = false;
    try std.testing.expectEqual(@as(c_int, 0), decodeGroupFor(true, 4096, 2048, 4, 32));
}

var group_select_kernel: ?mlx.mlx_fast_metal_kernel = null;

const GROUP_SELECT_TEST_SOURCE: [:0]const u8 =
    \\const uint first = uint(threadgroup_position_in_grid.y);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\if (lid == 0u) out[first * (uint(GROUP) + 1u)] = 0xffffffffu;
++ GROUP_SELECT_SOURCE ++
    \\if (lid == 0u) {
    \\  out[first * (uint(GROUP) + 1u)] = m;
    \\  for (uint j = 0u; j < uint(GROUP); j++) out[first * (uint(GROUP) + 1u) + 1u + j] = members[j];
    \\}
;

test "exl3 expert grouping leads each run of GROUP same-expert slots, at any slot count" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(910);
    const rnd = prng.random();
    for ([_]usize{ 8, 40, 64, 65, 100, 160 }) |nslots| for ([_]u32{ 1, 2, 3, 16 }) |experts| for (GROUP_BUCKETS) |group| {
        var slots: [160]u32 = undefined;
        for (slots[0..nslots]) |*v| v.* = rnd.uintLessThan(u32, experts);
        const input = mlx.mlx_array_new_data(&slots, &.{@intCast(nslots)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(input);
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const width: usize = @intCast(group + 1);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &.{@intCast(nslots * width)}, 1, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, @intCast(nslots), 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "GROUP", group));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "NSLOTS", @intCast(nslots)));
        const kernel = try getNamedKernel(&group_select_kernel, "sushi_exl3_group_select_test", &.{"slots"}, &.{"out"}, GROUP_SELECT_TEST_SOURCE, "");
        const out = try applyUnary(s, kernel, &.{input}, cfg);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        const got = mlx.mlx_array_data_uint32(out) orelse return error.U32Unreadable;
        for (0..nslots) |first| {
            var rank: usize = 0;
            for (slots[0..first]) |v| rank += @intFromBool(v == slots[first]);
            const row = got[first * width ..][0..width];
            if (rank % @as(usize, @intCast(group)) != 0) {
                try std.testing.expectEqual(@as(u32, 0xffffffff), row[0]);
                continue;
            }
            var members: [16]u32 = undefined;
            var m: usize = 0;
            for (first..nslots) |i| {
                if (slots[i] != slots[first] or m == @as(usize, @intCast(group))) continue;
                members[m] = @intCast(i);
                m += 1;
            }
            try std.testing.expectEqual(@as(u32, @intCast(m)), row[0]);
            try std.testing.expectEqualSlices(u32, members[0..m], row[1..][0..m]);
        }
    };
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

pub const CarriedBlock = struct { f: MoeFixture, slots: []u32, used: usize };

/// A bf16 decode block over `real.e` experts routed by `carriedRouting`, its bank cut to the experts touched. The routing
/// never depends on the rate, so two rates compare over the same experts.
pub fn carriedBlock(alloc: std.mem.Allocator, real: MoeCase, carry: f32) !CarriedBlock {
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
pub fn decodeChain(s: mlx.mlx_stream, f: *const MoeFixture, x: mlx.mlx_array) !mlx.mlx_array {
    const a = f.arrays;
    return moeSwigluFused(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], .bfloat16);
}

/// How the grouping bench forces a multi-row decode block: the prepared plane or the self-preparing pair, and the
/// member capacity (0 = ungrouped, null = the served choice).
pub const GroupArm = struct { prepared: bool, group: ?c_int };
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

/// Decode row counts the f32-truth bars sweep: one row, the narrowest group, a part-filled one and the widest.
const SEED_ROWS = [_]usize{ 1, 2, 5, 8 };

test "exl3 MCG n48 BF16 decode and NAX preserve f32 truth" {
    for ([_]bool{ false, true }) |prepared| {
        for (SEED_ROWS) |rows| try n48FunnelCase(.mcg, rows, 318, true, prepared);
    }
    try n48FunnelCase(.mcg, 33, 318, false, null);
}

test "exl3 MCG K2.5 BF16 decode and NAX preserve f32 truth" {
    for ([_]bool{ false, true }) |prepared| {
        prepared_mid_force = prepared;
        defer prepared_mid_force = null;
        for (SEED_ROWS) |rows| {
            try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 8, .rows = rows, .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 318, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, true);
        }
    }
    try bf16TruthCase(.{ .e = 16, .hidden = 256, .inter = 128, .topk = 8, .rows = 33, .rate = .{ .n = 40 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 318, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, false);
}

test "exl3 Sushi CPU dispatch selects fast layouts for every rate" {
    for (8..65) |half| {
        const n: u32 = @intCast(half * 2);
        try std.testing.expectEqual(n != 64, funnelReads(n));
        try std.testing.expectEqual(n, (try packedRate(@intCast(n))).n);
    }
}

test "exl3 Sushi GPU decode and prefill match scalar truth at K1 K1.5 K3 K5 K8" {
    if (!mlx.streamIsGpu(mlx.gpuStream())) return error.SkipZigTest;
    defer prepared_mid_force = null;
    defer gemm_simdmat_force = null;
    // Each rate's bits under MCG; MUL1's decode once, at K3. Decouple prepared/window_meta across rates and arms.
    const cases = [_]struct { n: u32, cb: exl3.Codebook }{
        .{ .n = 16, .cb = .mcg },
        .{ .n = 24, .cb = .mcg },
        .{ .n = 48, .cb = .mul1 },
        .{ .n = 48, .cb = .mcg },
        .{ .n = 80, .cb = .mcg },
        .{ .n = 128, .cb = .mcg },
    };
    for (cases, 0..) |cs, ci| {
        const dec: exl3.Decode = .{ .codebook = cs.cb, .window = .w12 };
        try indexedParity(.{ .n = cs.n }, 256, 128, 8, 4, 913, dec);
        const DecodeRun = struct { prepared: bool, rows: usize };
        const full_decode = [_]DecodeRun{ .{ .prepared = false, .rows = 1 }, .{ .prepared = false, .rows = 4 }, .{ .prepared = true, .rows = 1 }, .{ .prepared = true, .rows = 4 } };
        const one_decode = [_]DecodeRun{.{ .prepared = ci % 2 == 1, .rows = if (ci % 4 < 2) @as(usize, 1) else 4 }};
        for (if (cs.n == 48 and cs.cb == .mcg) &full_decode else &one_decode) |dr| {
            prepared_mid_force = dr.prepared;
            try bf16TruthCaseAnyArm(.{ .e = 8, .hidden = 256, .inter = 128, .topk = 4, .rows = dr.rows, .rate = .{ .n = cs.n }, .dec = dec, .seed = 913, .banks = SERVED_W12_BANKS, .x_scale = 3 }, 32, true);
        }
        prepared_mid_force = null;
        for (0..3) |arm| {
            var env: SimdOnly = .{};
            if (arm != 0) env.force();
            defer if (arm != 0) env.restore();
            gemm_simdmat_force = arm != 2;
            funnel_engaged = @splat(false);
            const expect_nax = arm == 0 and gemmNaxAvailable();
            try sortedGemmParity(.{ .n = cs.n }, dec, 32, 913);
            try std.testing.expectEqual(expect_nax, funnel_engaged[@backingInt(FunnelArm.nax)]);
            try std.testing.expectEqual(!expect_nax and arm != 2, funnel_engaged[@backingInt(FunnelArm.simdmat)]);
            if ((ci == 3 and arm == 0) or (ci == 1 and arm == 1) or (ci == 4 and arm == 2)) {
                for ([_]bool{ false, true }) |metadata| {
                    try bf16TruthCaseAnyArm(.{ .e = 8, .hidden = 256, .inter = 128, .topk = 4, .rows = 33, .rate = .{ .n = cs.n }, .dec = dec, .seed = 913, .banks = SERVED_W12_BANKS, .x_scale = 3, .window_meta = metadata }, 32, false);
                }
            } else if (arm == ci % 3) {
                try bf16TruthCaseAnyArm(.{ .e = 8, .hidden = 256, .inter = 128, .topk = 4, .rows = 33, .rate = .{ .n = cs.n }, .dec = dec, .seed = 913, .banks = SERVED_W12_BANKS, .x_scale = 3, .window_meta = ci % 2 == 0 }, 32, false);
            }
        }
    }
}

test "MiMo EXL3 streaming CPU slab capacities preserve resident kernel arms" {
    const t = std.testing;
    for (1..257) |slots| {
        try t.expect(sorted_windows.gpuWindowPrefillOn(4096, 2048, @intCast(slots), 8));
        for (1..9) |rows| try t.expect(preparedMidOn(4096, 2048, @intCast(slots), 8, @intCast(rows), .bfloat16));
    }
    try t.expect(!sorted_windows.gpuWindowPrefillOn(4096, 2048, 0, 8));
    try t.expect(!sorted_windows.gpuWindowPrefillOn(4096, 2048, 257, 8));
    try t.expect(!preparedMidOn(4096, 2048, 0, 8, 1, .bfloat16));
    try t.expect(!preparedMidOn(4096, 2048, 257, 8, 1, .bfloat16));
    try t.expect(!preparedMidOn(4096, 2048, 16, 8, 9, .bfloat16));
    try t.expect(!preparedMidOn(4096, 2048, 16, 8, 1, .float16));
    try t.expect(sorted_windows.gpuWindowPrefillOn(2560, 640, 16, 10));
    try t.expect(!preparedMidOn(2560, 640, 16, 10, 1, .bfloat16));
    for (2..10) |rows| try t.expect(preparedMidOn(2560, 640, 16, 10, @intCast(rows), .bfloat16));
    try t.expect(!preparedMidOn(2560, 640, 16, 10, 10, .bfloat16));
}

test "exl3 shared reduction preserves the routed output rounding before addition" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(1701);
    const rnd = prng.random();
    var ih: [10 * 256]u16 = undefined;
    var vh: [4 * 256]u16 = undefined;
    var sh: [256]f32 = undefined;
    for (&ih) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 3);
    for (&vh) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 2);
    for (&sh) |*v| v.* = (rnd.float(f32) * 2 - 1) * 4;
    const inner = mlx.mlx_array_new_data(&ih, &.{ 10, 256 }, 2, .float16);
    defer _ = mlx.mlx_array_free(inner);
    const svh = mlx.mlx_array_new_data(&vh, &.{ 4, 256 }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(&[_]u32{ 0, 1, 2, 3, 0, 2, 1, 3, 0, 2 }, &.{10}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(&[_]f32{ 0.03, 0.08, 0.15, 0.2, 0.02, 0.01, 0.09, 0.17, 0.11, 0.14 }, &.{10}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const shared_f32 = mlx.mlx_array_new_data(&sh, &.{256}, 1, .float32);
    defer _ = mlx.mlx_array_free(shared_f32);
    inline for ([_]mlx.mlx_dtype{ .bfloat16, .float16, .float32 }) |dtype| {
        var shared = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(shared);
        try mlx.check(mlx.mlx_astype(&shared, shared_f32, dtype, s));
        const routed = try downFinishReduce(s, inner, svh, slots, scores, 256, 1, 10, dtype);
        defer _ = mlx.mlx_array_free(routed);
        var expected = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(expected);
        try mlx.check(mlx.mlx_add(&expected, routed, shared, s));
        const got = try downFinishReduceShared(s, inner, svh, slots, scores, 256, 1, 10, dtype, shared);
        defer _ = mlx.mlx_array_free(got);
        var ef = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ef);
        var gf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gf);
        try mlx.check(mlx.mlx_astype(&ef, expected, .float32, s));
        try mlx.check(mlx.mlx_astype(&gf, got, .float32, s));
        try mlx.check(mlx.mlx_array_eval(ef));
        try mlx.check(mlx.mlx_array_eval(gf));
        const ep = mlx.mlx_array_data_float32(ef).?;
        const gp = mlx.mlx_array_data_float32(gf).?;
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ep[0..256]), std.mem.sliceAsBytes(gp[0..256]));
    }
}

test "exl3 gated shared reduction equals MLX sigmoid, multiply and add for every bf16 gate logit" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(1702);
    const rnd = prng.random();
    var ih: [10 * 256]u16 = undefined;
    var vh: [4 * 256]u16 = undefined;
    var dh: [256]u16 = undefined;
    for (&ih) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 3);
    for (&vh) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 2);
    for (&dh) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) * 2 - 1) * 4)) >> 16);
    const inner = mlx.mlx_array_new_data(&ih, &.{ 10, 256 }, 2, .float16);
    defer _ = mlx.mlx_array_free(inner);
    const svh = mlx.mlx_array_new_data(&vh, &.{ 4, 256 }, 2, .float16);
    defer _ = mlx.mlx_array_free(svh);
    const slots = mlx.mlx_array_new_data(&[_]u32{ 0, 1, 2, 3, 0, 2, 1, 3, 0, 2 }, &.{10}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);
    const scores = mlx.mlx_array_new_data(&[_]f32{ 0.03, 0.08, 0.15, 0.2, 0.02, 0.01, 0.09, 0.17, 0.11, 0.14 }, &.{10}, 1, .float32);
    defer _ = mlx.mlx_array_free(scores);
    const down = mlx.mlx_array_new_data(&dh, &.{256}, 1, .bfloat16);
    defer _ = mlx.mlx_array_free(down);
    const routed = try downFinishReduce(s, inner, svh, slots, scores, 256, 1, 10, .bfloat16);
    defer _ = mlx.mlx_array_free(routed);

    const chunk = 4096;
    var logit_bits: u32 = 0;
    while (logit_bits < 0x10000) {
        var got: [chunk]mlx.mlx_array = undefined;
        var want: [chunk]mlx.mlx_array = undefined;
        var live: usize = 0;
        defer for (0..live) |i| {
            _ = mlx.mlx_array_free(got[i]);
            _ = mlx.mlx_array_free(want[i]);
        };
        while (live < chunk and logit_bits < 0x10000) {
            const bits: u16 = @intCast(logit_bits);
            const in_edge = (bits & 0x7fff) <= 0x0004 or (bits & 0x7f80) >= 0x7f00;
            logit_bits += if (in_edge) @as(u32, 1) else 16;
            if ((bits & 0x7f80) == 0x7f80 and (bits & 0x7f) != 0) continue;
            const gate = mlx.mlx_array_new_data(&bits, &.{1}, 1, .bfloat16);
            defer _ = mlx.mlx_array_free(gate);
            got[live] = try downFinishReduceGatedShared(s, inner, svh, slots, scores, 256, 1, 10, down, gate);
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            var gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gated);
            want[live] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_sigmoid(&sig, gate, s));
            try mlx.check(mlx.mlx_multiply(&gated, sig, down, s));
            try mlx.check(mlx.mlx_add(&want[live], routed, gated, s));
            live += 1;
        }
        const pending = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(pending);
        for (0..live) |i| {
            try mlx.check(mlx.mlx_vector_array_append_value(pending, got[i]));
            try mlx.check(mlx.mlx_vector_array_append_value(pending, want[i]));
        }
        try mlx.check(mlx.mlx_eval(pending));
        for (0..live) |i| try t.expectEqualSlices(u16, mlx.mlx_array_data_bfloat16(want[i]).?[0..256], mlx.mlx_array_data_bfloat16(got[i]).?[0..256]);
    }
}

// Staged oracle keeps the original projection and reduction ordering.
fn clampedSortedReference(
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
) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    const rows = sh[0];
    const hidden = sh[1];
    const nslots = rows * topk;
    const repeated = try repeatRows(s, x, rows, topk);
    defer _ = mlx.mlx_array_free(repeated);
    var order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(order);
    try mlx.check(mlx.mlx_argsort_axis(&order, slots, 0, s));
    var sorted_slots = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_slots);
    try mlx.check(mlx.mlx_take_axis(&sorted_slots, slots, order, 0, s));
    var sorted_x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_x);
    try mlx.check(mlx.mlx_take_axis(&sorted_x, repeated, order, 0, s));
    const prep_g = try prepareIndexed(s, sorted_x, gate_suh, sorted_slots);
    defer _ = mlx.mlx_array_free(prep_g);
    const prep_u = try prepareIndexed(s, sorted_x, up_suh, sorted_slots);
    defer _ = mlx.mlx_array_free(prep_u);
    const decode = rows <= DECODE_ROWS_MAX;
    const gate = if (decode) try indexedGemvCoopF16(s, prep_g, gate_t, sorted_slots) else try innerGemmSorted(s, prep_g, gate_t, sorted_slots);
    defer _ = mlx.mlx_array_free(gate);
    const up = if (decode) try indexedGemvCoopF16(s, prep_u, up_t, sorted_slots) else try innerGemmSorted(s, prep_u, up_t, sorted_slots);
    defer _ = mlx.mlx_array_free(up);
    const prepared = try midSwigluPrepWithLimit(s, gate, up, gate_svh, up_svh, down_suh, sorted_slots, mlx.getShape(gate)[1], nslots, limit);
    defer _ = mlx.mlx_array_free(prepared);
    const down = if (decode) try indexedGemvCoopF16(s, prepared, down_t, sorted_slots) else try innerGemmSorted(s, prepared, down_t, sorted_slots);
    defer _ = mlx.mlx_array_free(down);
    var inverse = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inverse);
    try mlx.check(mlx.mlx_argsort_axis(&inverse, order, 0, s));
    var original_order = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(original_order);
    try mlx.check(mlx.mlx_take_axis(&original_order, down, inverse, 0, s));
    return downFinishReduce(s, original_order, down_svh, slots, scores, hidden, rows, topk, out_dtype);
}

// K1, the served K2.25, a three-word read, K4 and the widest read; one row, the widest lane block and the first prefill.
test "exl3 clamped routing takes the lane kernels and preserves staged bytes at each reader class's rate" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const dim = 256;
    const experts = 8;
    const topk = 8;
    setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer setDecodeParams(.{ .codebook = .mul1, .window = .w16 });
    var random = std.Random.DefaultPrng.init(89031);
    const rnd = random.random();
    const Case = struct { rows: usize, dt: mlx.mlx_dtype };
    const all_cases = [_]Case{
        .{ .rows = 1, .dt = .bfloat16 },
        .{ .rows = 16, .dt = .bfloat16 },
        .{ .rows = 17, .dt = .bfloat16 },
        .{ .rows = 1, .dt = .float32 },
    };
    for ([_]c_int{ 16, 36, 42, 56, 64, 128 }, 0..) |n, ni| {
        const bits = try a.alloc(u16, experts * 16 * 16 * @as(usize, @intCast(n)));
        defer a.free(bits);
        rnd.bytes(std.mem.sliceAsBytes(bits));
        var scales: [experts * dim]u16 = undefined;
        for (&scales) |*v| v.* = exl3.f32ToF16Bits(0.125 + rnd.float(f32) * 0.125);
        const tr = mlx.mlx_array_new_data(bits.ptr, &[_]c_int{ experts, 16, 16, n }, 4, .uint16);
        defer _ = mlx.mlx_array_free(tr);
        const sc = mlx.mlx_array_new_data(&scales, &[_]c_int{ experts, dim }, 2, .float16);
        defer _ = mlx.mlx_array_free(sc);
        const sub = [_]Case{
            .{ .rows = if (ni % 2 == 0) @as(usize, 1) else 16, .dt = .bfloat16 },
            .{ .rows = if (ni % 3 == 0) @as(usize, 17) else 16, .dt = if (ni == 4) .float32 else .bfloat16 },
        };
        const cases: []const Case = if (n == 36) &all_cases else &sub;
        for (cases) |cs| {
            const rows = cs.rows;
            const dtype = cs.dt;
            const x = try a.alloc(f32, rows * dim);
            defer a.free(x);
            for (x) |*v| v.* = (rnd.float(f32) - 0.5) * 32;
            const ids = try a.alloc(u32, rows * topk);
            defer a.free(ids);
            const weights = try a.alloc(f32, rows * topk);
            defer a.free(weights);
            for (ids, weights, 0..) |*id, *w, i| {
                id.* = @intCast((experts - 1 - i % experts + i / topk) % experts);
                w.* = 0.0625 * @as(f32, @floatFromInt(1 + i % 5));
            }
            const xf = mlx.mlx_array_new_data(x.ptr, &[_]c_int{ @intCast(rows), dim }, 2, .float32);
            defer _ = mlx.mlx_array_free(xf);
            const sl = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(sl);
            const ws = mlx.mlx_array_new_data(weights.ptr, &[_]c_int{@intCast(weights.len)}, 1, .float32);
            defer _ = mlx.mlx_array_free(ws);
            var xa = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xa);
            try mlx.check(mlx.mlx_astype(&xa, xf, dtype, s));
            const old = try clampedSortedReference(s, xa, tr, sc, sc, tr, sc, sc, tr, sc, sc, sl, ws, topk, 10, dtype);
            defer _ = mlx.mlx_array_free(old);
            const lanes = lane_decode_dispatches;
            const got = try moeSwigluClamped(s, xa, tr, sc, sc, tr, sc, sc, tr, sc, sc, sl, ws, topk, 10, dtype);
            defer _ = mlx.mlx_array_free(got);
            const lane_rows = dtype == .bfloat16 and rows <= DECODE_ROWS_MAX;
            try std.testing.expectEqual(lanes + @as(usize, if (lane_rows) 2 else 0), lane_decode_dispatches);
            var old32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(old32);
            var got32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got32);
            try mlx.check(mlx.mlx_astype(&old32, old, .float32, s));
            try mlx.check(mlx.mlx_astype(&got32, got, .float32, s));
            try std.testing.expectEqualSlices(u8, try gemvOutBytes(old32), try gemvOutBytes(got32));
        }
    }
}

test "exl3 clamped routing preserves GLM production width bytes" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer setDecodeParams(.mul1);
    for ([_]usize{ 1, 16, 17 }) |rows| {
        const dec = exl3.Decode{ .codebook = .mcg, .window = .w12 };
        setDecodeParams(dec);
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        var f = try moeFixture(arena.allocator(), .{
            .hidden = 4096,
            .inter = 2048,
            .e = 8,
            .rows = rows,
            .topk = 8,
            .rate = .{ .n = 36 },
            .dec = dec,
            .seed = 621 + rows,
            .banks = .{ 0.125, 0.25, 0.125, 0.25 },
            .x_scale = 8,
        });
        defer f.deinit();
        const a = f.arrays;
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, a[8], .bfloat16, s));
        const old = try clampedSortedReference(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(old);
        const lanes = lane_decode_dispatches;
        const got = try moeSwigluClamped(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(got);
        // Decode widths take the lane gate/up and lane down kernels at every window.
        try std.testing.expectEqual(lanes + @as(usize, if (rows <= DECODE_ROWS_MAX) 2 else 0), lane_decode_dispatches);
        var old32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(old32);
        var got32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got32);
        try mlx.check(mlx.mlx_astype(&old32, old, .float32, s));
        try mlx.check(mlx.mlx_astype(&got32, got, .float32, s));
        try std.testing.expectEqualSlices(u8, try gemvOutBytes(old32), try gemvOutBytes(got32));
    }
}

test "exl3 unsorted paired prepare preserves distinct scale planes at GLM widths" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const experts = 288;
    const topk = 8;
    var random = std.Random.DefaultPrng.init(235124);
    const rnd = random.random();
    for ([_]usize{ 128, 4096 }) |dim| {
        const gate = try a.alloc(u16, experts * dim);
        defer a.free(gate);
        const up = try a.alloc(u16, experts * dim);
        defer a.free(up);
        for (gate, up) |*g, *u| {
            g.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 2);
            u.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 3);
        }
        const ga = mlx.mlx_array_new_data(gate.ptr, &[_]c_int{ experts, @intCast(dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(ga);
        const ua = mlx.mlx_array_new_data(up.ptr, &[_]c_int{ experts, @intCast(dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(ua);
        for ([_]usize{ 1, 8, 16 }) |rows| {
            const input = try a.alloc(f32, rows * dim);
            defer a.free(input);
            for (input) |*x| x.* = (rnd.float(f32) - 0.5) * 32;
            const ids = try a.alloc(u32, rows * topk);
            defer a.free(ids);
            for (ids, 0..) |*id, i| id.* = if (i % topk == 0) 287 else @intCast((i * 37) % experts);
            const xf = mlx.mlx_array_new_data(input.ptr, &[_]c_int{ @intCast(rows), @intCast(dim) }, 2, .float32);
            defer _ = mlx.mlx_array_free(xf);
            const sl = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(ids.len)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(sl);
            inline for (.{ mlx.mlx_dtype.float32, mlx.mlx_dtype.bfloat16 }) |dtype| {
                var x = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(x);
                try mlx.check(mlx.mlx_astype(&x, xf, dtype, s));
                const repeated = try repeatRows(s, x, @intCast(rows), topk);
                defer _ = mlx.mlx_array_free(repeated);
                const oldg = try prepareIndexed(s, repeated, ga, sl);
                defer _ = mlx.mlx_array_free(oldg);
                const oldu = try prepareIndexed(s, repeated, ua, sl);
                defer _ = mlx.mlx_array_free(oldu);
                const new = try pairPrepareFromTokens(s, x, ga, ua, sl, null, @intCast(dim), @intCast(ids.len), topk);
                defer _ = mlx.mlx_array_free(new[0]);
                defer _ = mlx.mlx_array_free(new[1]);
                try std.testing.expectEqualSlices(u8, try gemvOutBytes(oldg), try gemvOutBytes(new[0]));
                try std.testing.expectEqualSlices(u8, try gemvOutBytes(oldu), try gemvOutBytes(new[1]));
            }
        }
    }
}

test "exl3 GLM GPU windows match host metadata with zero padded windows" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const s = mlx.gpuStream();
    const experts = 288;
    for ([_]usize{ 1, 31, 32, 33, 296, 1024 }) |n| for (0..3) |pattern| {
        const ids = try a.alloc(u32, n);
        defer a.free(ids);
        for (ids, 0..) |*id, i| id.* = @intCast(switch (pattern) {
            0 => (i % 5) * 47,
            1 => i % experts,
            else => if (i % 101 == 0) @as(usize, experts - 1) else 7,
        });
        const raw = mlx.mlx_array_new_data(ids.ptr, &.{@intCast(n)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(raw);
        var order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(order);
        var sorted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sorted);
        try mlx.check(mlx.mlx_argsort_axis(&order, raw, 0, s));
        try mlx.check(mlx.mlx_take_axis(&sorted, raw, order, 0, s));
        for ([_]c_int{ 16, 32 }) |win| {
            const host = try buildWindowTableHost(s, sorted, @intCast(n), win);
            defer _ = mlx.mlx_array_free(host.starts);
            defer _ = mlx.mlx_array_free(host.nlives);
            const metadata = try clampedWindowTable(s, sorted, order, @intCast(n), win, experts, true);
            defer _ = mlx.mlx_array_free(metadata.inverse);
            const gpu = metadata.table;
            defer _ = mlx.mlx_array_free(gpu.starts);
            defer _ = mlx.mlx_array_free(gpu.nlives);
            try std.testing.expectEqual(@as(c_int, @intCast((n + @as(usize, @intCast(win)) - 1) / @as(usize, @intCast(win)) + experts)), gpu.nwin);
            try mlx.check(mlx.mlx_array_eval(gpu.starts));
            try mlx.check(mlx.mlx_array_eval(gpu.nlives));
            const starts = mlx.mlx_array_data_uint32(gpu.starts).?[0..@intCast(gpu.nwin)];
            const lives = mlx.mlx_array_data_uint32(gpu.nlives).?[0..@intCast(gpu.nwin)];
            const used: usize = @intCast(host.nwin);
            try std.testing.expectEqualSlices(u32, mlx.mlx_array_data_uint32(host.starts).?[0..used], starts[0..used]);
            try std.testing.expectEqualSlices(u32, mlx.mlx_array_data_uint32(host.nlives).?[0..used], lives[0..used]);
            for (starts[used..], lives[used..]) |begin, live| {
                try std.testing.expectEqual(@as(u32, 0), begin);
                try std.testing.expectEqual(@as(u32, 0), live);
            }
        }
    };
}

fn clampedGpuWindowBytes(hidden: usize, inter: usize, n: u32) !void {
    return clampedWindowBytes(hidden, inter, n, true);
}

fn clampedWindowBytes(hidden: usize, inter: usize, n: u32, aligned: bool) !void {
    const prior = gemm_align_cached;
    gemm_align_cached = aligned;
    defer gemm_align_cached = prior;
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const experts = 288;
    const rows = 37;
    const topk = 8;
    var f = try moeFixture(a, .{
        .hidden = hidden,
        .inter = inter,
        .e = experts,
        .rows = rows,
        .topk = topk,
        .rate = .{ .n = n },
        .dec = .{ .codebook = .mcg, .window = .w12 },
        .seed = 8320 + n,
        .banks = .{ 0.125, 0.25, 0.125, 0.25 },
        .x_scale = 8,
    });
    defer f.deinit();
    const v = f.arrays;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, v[8], .bfloat16, s));
    for (0..3) |pattern| {
        var ids: [rows * topk]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(switch (pattern) {
            0 => (i % topk) * 35,
            1 => (i * 17) % experts,
            else => if ((i / topk) % 11 == 0) 280 + i % topk else i % topk,
        });
        const slots = try host_side.made(mlx.mlx_array_new_data(&ids, &.{rows * topk}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots);
        const reference = try clampedSortedReference(s, x, v[0], v[3], v[4], v[1], v[3], v[4], v[2], v[5], v[6], slots, v[9], topk, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(reference);
        resetFusedDispatchCount();
        const actual = try moeSwigluClamped(s, x, v[0], v[3], v[4], v[1], v[3], v[4], v[2], v[5], v[6], slots, v[9], topk, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(actual);
        try std.testing.expectEqual(@as(u32, 4), fusedDispatchCount());
        var ref32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref32);
        var got32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(got32);
        try mlx.check(mlx.mlx_astype(&ref32, reference, .float32, s));
        try mlx.check(mlx.mlx_astype(&got32, actual, .float32, s));
        try std.testing.expectEqualSlices(u8, try gemvOutBytes(ref32), try gemvOutBytes(got32));
    }
}

// K1, the served K2.25, a three-word read, K4 and the widest read: the reader tests hold every rate.
test "exl3 GLM GPU windows preserve 288 expert bytes at each reader class's rate" {
    try mlx.requireGpu();
    setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer setDecodeParams(.mul1);
    for ([_]u32{ 16, 36, 42, 64, 128 }) |n| try clampedGpuWindowBytes(128, 128, n);
}

test "exl3 paired cooperative projections preserve separate F16 bytes" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const stream = mlx.gpuStream();
    setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer setDecodeParams(.{ .codebook = .mul1, .window = .w16 });
    var random = std.Random.DefaultPrng.init(563891);
    const rnd = random.random();
    // K1, the served K2.25, a three-word read, K4 and the widest read: the reader tests hold every rate.
    for ([_]c_int{ 16, 36, 42, 64, 128 }) |rate| {
        const bits = try a.alloc(u16, 3 * 8 * 16 * @as(usize, @intCast(rate)));
        defer a.free(bits);
        var banks: [2]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (banks[0..made]) |v| {
            _ = mlx.mlx_array_free(v);
        };
        for (&banks) |*bank| {
            for (bits) |*v| v.* = rnd.int(u16);
            bank.* = mlx.mlx_array_new_data(bits.ptr, &[_]c_int{ 3, 8, 16, rate }, 4, .uint16);
            made += 1;
        }
        var g: [8 * 128]u16 = undefined;
        var u: [8 * 128]u16 = undefined;
        var ids: [8]u32 = undefined;
        for (&g, &u) |*gv, *uv| {
            gv.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 8);
            uv.* = exl3.f32ToF16Bits((rnd.float(f32) - 0.5) * 8);
        }
        for (&ids, 0..) |*id, i| id.* = @intCast((i * 7) % 3);
        const xg = mlx.mlx_array_new_data(&g, &[_]c_int{ 8, 128 }, 2, .float16);
        defer _ = mlx.mlx_array_free(xg);
        const xu = mlx.mlx_array_new_data(&u, &[_]c_int{ 8, 128 }, 2, .float16);
        defer _ = mlx.mlx_array_free(xu);
        const slots = mlx.mlx_array_new_data(&ids, &[_]c_int{8}, 1, .uint32);
        defer _ = mlx.mlx_array_free(slots);
        const expected = [_]mlx.mlx_array{ try indexedGemvCoopF16(stream, xg, banks[0], slots), try indexedGemvCoopF16(stream, xu, banks[1], slots) };
        defer for (expected) |v| {
            _ = mlx.mlx_array_free(v);
        };
        resetFusedDispatchCount();
        const got = (try indexedPairCoopF16(stream, xg, xu, banks[0], banks[1], slots)) orelse return error.TestExpectedPairedProjection;
        try std.testing.expectEqual(@as(u32, 1), fusedDispatchCount());
        defer for (got) |v| {
            _ = mlx.mlx_array_free(v);
        };
        for (got, expected) |value, reference| try std.testing.expectEqualSlices(u8, try gemvOutBytes(reference), try gemvOutBytes(value));
    }
}

test "exl3 paired cooperative projections preserve GLM width and mixed rate fallback" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer setDecodeParams(.mul1);
    for ([_]usize{ 1, 16 }) |rows| {
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var f = try moeFixture(a, .{ .hidden = 4096, .inter = 2048, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = 36 }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 29632 + rows, .banks = .{ 0.125, 0.25, 0.125, 0.25 }, .x_scale = 8 });
        defer f.deinit();
        const v = f.arrays;
        var random = std.Random.DefaultPrng.init(9762 + rows);
        var planes: [2]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (planes[0..made]) |value| {
            _ = mlx.mlx_array_free(value);
        };
        for (&planes) |*plane| {
            const data = try a.alloc(u16, rows * 8 * 4096);
            for (data) |*value| value.* = exl3.f32ToF16Bits((random.random().float(f32) - 0.5) * 8);
            plane.* = mlx.mlx_array_new_data(data.ptr, &.{ @intCast(rows * 8), 4096 }, 2, .float16);
            made += 1;
        }
        const pair = (try indexedPairCoopF16(s, planes[0], planes[1], v[0], v[1], v[7])) orelse return error.TestExpectedPairedProjection;
        defer for (pair) |value| {
            _ = mlx.mlx_array_free(value);
        };
        for (pair, planes, [_]mlx.mlx_array{ v[0], v[1] }) |actual, plane, bank| {
            const expected = try indexedGemvCoopF16(s, plane, bank, v[7]);
            defer _ = mlx.mlx_array_free(expected);
            try std.testing.expectEqualSlices(u8, try gemvOutBytes(expected), try gemvOutBytes(actual));
        }
        const mixed_up = mlx.mlx_array_new_data(f.up_t.ptr, &.{ 8, 256, 128, 32 }, 4, .uint16);
        defer _ = mlx.mlx_array_free(mixed_up);
        try std.testing.expect((try indexedPairCoopF16(s, planes[0], planes[1], v[0], mixed_up, v[7])) == null);
        var x = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, v[8], .bfloat16, s));
        const expected = try clampedSortedReference(s, x, v[0], v[3], v[4], mixed_up, v[3], v[4], v[2], v[5], v[6], v[7], v[9], 8, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(expected);
        const actual = try moeSwigluClamped(s, x, v[0], v[3], v[4], mixed_up, v[3], v[4], v[2], v[5], v[6], v[7], v[9], 8, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(actual);
        var ef = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ef);
        var af = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(af);
        try mlx.check(mlx.mlx_astype(&ef, expected, .float32, s));
        try mlx.check(mlx.mlx_astype(&af, actual, .float32, s));
        try std.testing.expectEqualSlices(u8, try gemvOutBytes(ef), try gemvOutBytes(af));
    }
}

test "exl3 GLM sorted finish retains stride fallback bytes" {
    try mlx.requireGpu();
    setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer setDecodeParams(.mul1);
    try clampedWindowBytes(128, 128, 36, false);
}

pub const CLAMPED_MIDDLE_DOWN_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(100000);
    const mid_begin = std.mem.indexOf(u8, MID_SOURCE, "const float sc =").?;
    const mid_end = std.mem.indexOf(u8, MID_SOURCE, "yd[xb + lane]").?;
    const ot = "uint ot = uint(threadgroup_position_in_grid.x);";
    const coop_begin = std.mem.indexOf(u8, INDEXED_COOP_SOURCE, ot).? + ot.len;
    const xb = "const size_t xb = (size_t)slot * (size_t)(IDIM);";
    const coop_xb = std.mem.indexOf(u8, INDEXED_COOP_SOURCE, xb).?;
    const prefix =
        \\threadgroup float partial[4 * 256];
        \\threadgroup half prepared[uint(IDIM)];
        \\{
        \\ const uint slot = threadgroup_position_in_grid.y;
        \\ const uint eid = uint(slots[slot]);
        \\ const ushort lane = thread_index_in_simdgroup;
        \\ for (uint block = simdgroup_index_in_threadgroup; block < uint(IDIM)/128u; block += 4u) {
        \\  const uint base = block * 128u;
        \\  const size_t xb = (size_t)slot * uint(IDIM) + base;
        \\  const size_t sb = (size_t)eid * uint(IDIM) + base;
        \\
    ;
    const bridge =
        \\prepared[base + lane] = half((s0 + s2) * sc);
        \\prepared[base + lane + 32u] = half((s1 + s3) * sc);
        \\prepared[base + lane + 64u] = half((s0 - s2) * sc);
        \\prepared[base + lane + 96u] = half((s1 - s3) * sc);
        \\ }
        \\}
        \\threadgroup_barrier(mem_flags::mem_threadgroup);
        \\const threadgroup half* x = prepared;
        \\for (uint output_tile = 0; output_tile < uint(OTPT); ++output_tile) {
        \\ uint ot = uint(threadgroup_position_in_grid.x) * uint(OTPT) + output_tile;
        \\
    ;
    break :blk prefix ++ MID_SOURCE[mid_begin..mid_end] ++ bridge ++ INDEXED_COOP_SOURCE[coop_begin..coop_xb] ++
        "const size_t xb = 0u;" ++ INDEXED_COOP_SOURCE[coop_xb + xb.len ..] ++ "\n}\n";
};
const ClampedMiddleKey = struct { input: c_int, output: c_int, slots: c_int, n: u32, limit: c_int, tiles: c_int };
var clamped_middle_cfgs: kernel_src.CfgCache(ClampedMiddleKey, 8) = .{};
var clamped_middle_kernels: kernel_src.KernelSlots = kernel_src.no_kernels;

fn clampedMiddleDownCoop(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, down: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, limit: c_int, tiles: c_int) !?mlx.mlx_array {
    const x = mlx.getShape(ig);
    const w = mlx.getShape(down);
    const ids = mlx.getShape(slots);
    if (!mlx.streamIsGpu(s) or x.len != 2 or w.len != 4 or ids.len != 1 or
        !std.mem.eql(c_int, x, mlx.getShape(iu)) or x[0] != ids[0] or x[0] < 1 or x[1] < 128 or x[1] > 8192 or @mod(x[1], 128) != 0 or
        w[0] < 1 or w[1] < 1 or w[1] > std.math.maxInt(c_int) / 16 or w[1] * 16 != x[1] or w[2] < 1 or w[2] > std.math.maxInt(c_int) / 128 or (tiles != 1 and tiles != 4 and tiles != 8) or @mod(w[2], tiles) != 0 or limit < 1 or limit > 128 or
        mlx.mlx_array_dtype(ig) != .float16 or mlx.mlx_array_dtype(iu) != .float16 or mlx.mlx_array_dtype(down) != .uint16 or
        (mlx.mlx_array_dtype(slots) != .uint32 and mlx.mlx_array_dtype(slots) != .int32)) return null;
    for ([_]mlx.mlx_array{ svhg, svhu, suhd }) |a|
        if (mlx.mlx_array_dtype(a) != .float16 or !std.mem.eql(c_int, &.{ w[0], x[1] }, mlx.getShape(a))) return null;
    const rate = try packedRate(w[3]);
    const key = ClampedMiddleKey{ .input = x[1], .output = w[2] * 16, .slots = x[0], .n = rate.n, .limit = limit, .tiles = tiles };
    const cfg = clamped_middle_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &.{ x[0], key.output }, 2, .float16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, @divExact(w[2], tiles) * 128, x[0], 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 128, 1, 1));
        inline for (.{ .{ "IDIM", key.input }, .{ "ODIM", key.output }, .{ "NHW", @as(c_int, @intCast(rate.n)) }, .{ "CLAMP_LIMIT", limit }, .{ "OTPT", tiles } }) |p|
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, p[0], p[1]));
        clamped_middle_cfgs.put(key, c);
        break :blk c;
    };
    const k = try kernel_src.codebookKernel(&clamped_middle_kernels, "sushi_exl3_clamped_middle_down", &.{ "ig", "iu", "trellis", "svhg", "svhu", "suhd", "slots" }, &.{"y"}, CLAMPED_MIDDLE_DOWN_SOURCE);
    const outputs = try applyOuts(s, k, &.{ ig, iu, down, svhg, svhu, suhd, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(outputs);
    var result = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(result);
    try mlx.check(mlx.mlx_vector_array_get(&result, outputs, 0));
    return result;
}

// Lane-ordered half4 gate/up pair; each row keeps the indexed pair's arithmetic.
fn lanePairChain(s: mlx.mlx_stream, v: [10]mlx.mlx_array, x: mlx.mlx_array, hidden: c_int, rows: c_int, arm: usize) ![2]mlx.mlx_array {
    const prepared = if (arm >= 1) try lanePairPrepare(s, x, v[3], v[4], v[7], null, hidden, rows * 8, 8) else try pairPrepareFromTokens(s, x, v[3], v[4], v[7], null, hidden, rows * 8, 8);
    defer _ = mlx.mlx_array_free(prepared[0]);
    defer _ = mlx.mlx_array_free(prepared[1]);
    return (if (arm >= 1) try lanePairCoopWith(s, prepared[0], prepared[1], v[0], v[1], v[7], arm == 2) else try indexedPairCoopF16(s, prepared[0], prepared[1], v[0], v[1], v[7])) orelse error.TestExpectedLanePair;
}
fn lanePairCase(hidden: usize, inter: usize, rows: usize, rate: u32) !void {
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try moeFixture(arena.allocator(), .{ .hidden = hidden, .inter = inter, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = rate }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 78314 + rows, .banks = .{ 0.125, 0.25, 0.125, 0.25 }, .x_scale = 8 });
    defer f.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, f.arrays[8], .bfloat16, s));
    var up_scale = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(up_scale);
    try mlx.check(mlx.mlx_negative(&up_scale, f.arrays[3], s));
    var banks = f.arrays;
    banks[4] = up_scale;
    const expected = try lanePairChain(s, banks, x, @intCast(hidden), @intCast(rows), 0);
    defer for (expected) |v| {
        _ = mlx.mlx_array_free(v);
    };
    const actual = try lanePairChain(s, banks, x, @intCast(hidden), @intCast(rows), 1);
    defer for (actual) |v| {
        _ = mlx.mlx_array_free(v);
    };
    for (expected, actual) |want, got| try std.testing.expectEqualSlices(u8, try gemvOutBytes(want), try gemvOutBytes(got));
    if (rows != 1) return;
    const engaged = one_row_coop_dispatches;
    const one = try lanePairChain(s, banks, x, @intCast(hidden), 1, 2);
    defer for (one) |v| {
        _ = mlx.mlx_array_free(v);
    };
    try std.testing.expectEqual(engaged + 1, one_row_coop_dispatches);
    for (expected, one) |want, got| try std.testing.expectEqualSlices(u8, try gemvOutBytes(want), try gemvOutBytes(got));
}
test "exl3 GLM lane half4 pair exact bytes" {
    try mlx.requireGpu();
    setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer setDecodeParams(.mul1);
    // A two-word, a three-word and K4's read on the lane kernel; the one-row kernel also at two wide reads; the served
    // width at one row and at the widest lane block.
    for ([_]u32{ 32, 42, 64 }) |n| try lanePairCase(256, 128, 3, n);
    for ([_]u32{ 36, 42, 112, 128 }) |n| try lanePairCase(256, 128, 1, n);
    for ([_]usize{ 1, 16 }) |rows| try lanePairCase(4096, 2048, rows, 36);
}

pub const LANE_PREP_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(1000000);
    break :blk metalReplaceAll(TOKEN_PAIR_PREPARE_SOURCE, "[yb + lane", "[yb + " ++ LANE_ORDER_SLOT);
};
pub const LANE_PREP_UNSORTED_SOURCE = metalReplaceFound(LANE_PREP_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;");
pub const LANE_PAIR_SOURCE: [:0]const u8 = blk: {
    @setEvalBranchQuota(1000000);
    var body = INDEXED_PAIR_COOP_SOURCE;
    body = metalReplaceAll(body, "const float in0 = float(x[xb + tk * TILE + row0]);", "const float4 in4 = float4(*((const device half4 *)(x + xb + tk * TILE + (lane & 3u) * 4u)));\nconst float in0 = in4.x;");
    body = metalReplaceAll(body, "const float in1 = float(x[xb + tk * TILE + row1]);", "const float in1 = in4.y;");
    body = metalReplaceAll(body, "const float in2 = float(x[xb + tk * TILE + row2]);", "const float in2 = in4.z;");
    body = metalReplaceAll(body, "const float in3 = float(x[xb + tk * TILE + row3]);", "const float in3 = in4.w;");
    break :blk body;
};
var lane_prep_cfgs: kernel_src.CfgCache(PairPrepKey, 8) = .{};
var lane_prep_sorted: ?mlx.mlx_fast_metal_kernel = null;
var lane_prep_unsorted: ?mlx.mlx_fast_metal_kernel = null;
var lane_pair_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};
var lane_pair_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
pub fn lanePairPrepare(s: mlx.mlx_stream, x: mlx.mlx_array, suhg: mlx.mlx_array, suhu: mlx.mlx_array, slots: mlx.mlx_array, order: ?mlx.mlx_array, in_dim: c_int, nslots: c_int, topk: c_int) !struct { mlx.mlx_array, mlx.mlx_array } {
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
        try getNamedKernel(&lane_prep_sorted, "sushi_lane_prepare", &ins, &outs, LANE_PREP_SOURCE, "")
    else
        try getNamedKernel(&lane_prep_unsorted, "sushi_lane_unsorted", ins[0..4], &outs, metalReplaceFound(LANE_PREP_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"), "");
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

pub fn lanePairCoopWith(s: mlx.mlx_stream, xg: mlx.mlx_array, xu: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, slots: mlx.mlx_array, one_row: bool) !?[2]mlx.mlx_array {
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
    const kernel = if (one_row)
        try kernel_src.codebookKernel(&lane_pair_one_kernel, "sushi_lane_pair_one", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, ONE_ROW_PAIR_SOURCE)
    else
        try kernel_src.codebookKernel(&lane_pair_kernel, "sushi_lane_pair", &.{ "xg", "xu", "tg", "tu", "slots" }, &.{ "yg", "yu" }, LANE_PAIR_SOURCE);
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

// Kernels shared with the DFlash group-of-two expert path in coop_rows2.zig.
pub const Group2Support = struct {
    pub const Slots = kernel_src.KernelSlots;
    pub const empty = kernel_src.no_kernels;
    pub const cooperative_source = INDEXED_COOP_SOURCE;
    pub const prepare = pairPrepareFromTokens;
    pub const middle = midSwigluPrepWithLimit;
    pub const lane_middle = downLanePrepare;
    pub const lane_down = downLaneCoop;
    pub const fused_middle_down = clampedMiddleDownCoop;
    pub fn makeKernel(storage: *Slots, comptime name: [:0]const u8, ins: []const [*:0]const u8, outs: []const [*:0]const u8, source: [:0]const u8) !mlx.mlx_fast_metal_kernel {
        return kernel_src.codebookKernel(storage, name, ins, outs, source);
    }
};

/// NAX source and helpers shared by the GLM prefill grid permutation.
pub const PrefillGridSupport = struct {
    pub const source = GEMM_NAX_SOURCE;
    pub const prepare = pairPrepareFromTokens;
    pub const windows = clampedWindowTable;
    pub const middle = midSwigluPrepWithLimit;
    pub const finish = sorted_windows.finishSortedInverse;
    pub fn available() bool {
        if (!gemmNaxOn()) return false;
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        _ = getGemmNaxKernel() catch return false;
        return true;
    }
    pub fn makeKernel(kernel_source: [:0]const u8, dec: exl3.Decode) !mlx.mlx_fast_metal_kernel {
        @setEvalBranchQuota(20_000);
        const had_error = mlx.errorPending();
        defer mlx.dropLatchedErrorUnless(had_error);
        switch (dec.codebook) {
            inline else => |cb| switch (dec.window) {
                inline else => |win| {
                    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                    defer arena.deinit();
                    const alloc = arena.allocator();
                    return buildNaxGemmKernel(kernel_source, try kernel_src.withTableRows(alloc, cb, kernel_src.naxHeader(cb, win)), (try kernel_src.tableKernelName(alloc, cb, comptime "sushi_prefill_grid_transpose" ++ kernel_src.cbSuffix(cb) ++ kernel_src.winSuffix(win))).ptr, mlx.gpuStream()) orelse error.MetalKernelCompileFailed;
                },
            },
        }
    }
};

var lane_decode_dispatches: usize = 0;
/// The GLM lane kernels read through `exl3_lane`, whose words and shifts follow from n.
pub fn laneServesRate(n: c_int) bool {
    return n >= 0 and exl3.kFromPackedDim(@intCast(n)) != null;
}
fn laneClampedPair(s: mlx.mlx_stream, x: mlx.mlx_array, tg: mlx.mlx_array, tu: mlx.mlx_array, sg: mlx.mlx_array, su: mlx.mlx_array, slots: mlx.mlx_array, hidden: c_int, rows: c_int, topk: c_int) !?[2]mlx.mlx_array {
    if (!mlx.streamIsGpu(s) or !active_decode.codebook.servesLaneFastPaths() or mlx.mlx_array_dtype(x) != .bfloat16 or rows < 1 or rows > 16 or hidden < 128 or @mod(hidden, 128) != 0) return null;
    const gs = mlx.getShape(tg);
    if (gs.len != 4 or !std.mem.eql(c_int, gs, mlx.getShape(tu)) or !laneServesRate(gs[3])) return null;
    const prepared = try lanePairPrepare(s, x, sg, su, slots, null, hidden, rows * topk, topk);
    defer _ = mlx.mlx_array_free(prepared[0]);
    defer _ = mlx.mlx_array_free(prepared[1]);
    const pair = (if (rows == 1) try lanePairCoopWith(s, prepared[0], prepared[1], tg, tu, slots, true) else null) orelse try lanePairCoop(s, prepared[0], prepared[1], tg, tu, slots);
    if (pair != null) lane_decode_dispatches += 1;
    return pair;
}

// Lane-ordered half4 reads for the clamped middle and the down projection.
fn downLaneReads(comptime source: [:0]const u8, comptime space: []const u8) [:0]const u8 {
    @setEvalBranchQuota(1000000);
    var body = source;
    body = metalReplaceAll(body, "const float in0 = float(x[xb + tk * TILE + row0]);", "const float4 in4 = float4(*((const " ++ space ++ " half4 *)(x + xb + tk * TILE + (lane & 3u) * 4u)));\nconst float in0 = in4.x;");
    body = metalReplaceAll(body, "const float in1 = float(x[xb + tk * TILE + row1]);", "const float in1 = in4.y;");
    body = metalReplaceAll(body, "const float in2 = float(x[xb + tk * TILE + row2]);", "const float in2 = in4.z;");
    body = metalReplaceAll(body, "const float in3 = float(x[xb + tk * TILE + row3]);", "const float in3 = in4.w;");
    return body;
}
pub const DOWN_LANE_MID_SOURCE = metalReplaceAll(MID_SOURCE, "yd[xb + lane", "yd[xb + " ++ LANE_ORDER_SLOT);
pub const DOWN_LANE_COOP_SOURCE = downLaneReads(INDEXED_COOP_SOURCE, "device");
var down_lane_mid_cfgs: kernel_src.CfgCache(MidKey, 8) = .{};
var down_lane_mid_kernel: ?mlx.mlx_fast_metal_kernel = null;
var down_lane_coop_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};
var down_lane_coop_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
fn getDownLaneCoopKernel() !mlx.mlx_fast_metal_kernel {
    return kernel_src.codebookKernel(&down_lane_coop_kernel, "sushi_down_lane_coop", &.{ "x", "trellis", "slots" }, &.{"y"}, DOWN_LANE_COOP_SOURCE);
}
pub fn downLanePrepare(s: mlx.mlx_stream, ig: mlx.mlx_array, iu: mlx.mlx_array, svhg: mlx.mlx_array, svhu: mlx.mlx_array, suhd: mlx.mlx_array, slots: mlx.mlx_array, dim: c_int, nslots: c_int, limit: c_int) !mlx.mlx_array {
    const key = MidKey{ .dim = dim, .nslots = nslots, .limit = limit };
    const cfg = down_lane_mid_cfgs.get(key) orelse blk: {
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        const sh = [_]c_int{ nslots, dim };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &sh, 2, .float16));
        const blocks = @divExact(dim, 128);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32 * blocks, nslots, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "ODIM", dim));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, "CLAMP_LIMIT", limit));
        down_lane_mid_cfgs.put(key, c);
        break :blk c;
    };
    const ins = [_][*:0]const u8{ "ig", "iu", "svhg", "svhu", "suhd", "slots" };
    const outs = [_][*:0]const u8{"yd"};
    const kernel = try getNamedKernel(&down_lane_mid_kernel, "sushi_down_lane_prepare", &ins, &outs, DOWN_LANE_MID_SOURCE, "");
    const ov = try applyOuts(s, kernel, &.{ ig, iu, svhg, svhu, suhd, slots }, cfg, 1);
    defer _ = mlx.mlx_vector_array_free(ov);
    var a = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(a);
    try mlx.check(mlx.mlx_vector_array_get(&a, ov, 0));
    return a;
}
/// One-row decode GEMV body. A threadgroup carries two output tiles and a simdgroup two k-tiles per
/// iteration, so four tile reads are in flight and each input quad serves both tiles. Every output cell
/// keeps its k order (tile sg, sg+4, ...) and the epilogue its r-then-simdgroup sum, so the bytes are the
/// lane kernels'. Three or more tiles per group or k-tiles per iteration spill.
pub const ONE_ROW_COOP_SOURCE: [:0]const u8 = "constexpr bool grouped_rows = false; constexpr uint row_count = 1u; constexpr uint outputs = 2u;\n" ++ COOP_OUTPUTS_SOURCE;
pub const SHARED_ROWS_COOP_SOURCE: [:0]const u8 = "constexpr bool grouped_rows = true; constexpr uint row_count = uint(ROWS); constexpr uint outputs = uint(SHARED_ROWS);\n" ++ COOP_OUTPUTS_SOURCE;
const COOP_OUTPUTS_SOURCE: [:0]const u8 =
    \\threadgroup float partial[outputs * 4u * 256u];
    \\const uint ot = uint(threadgroup_position_in_grid.x) * (grouped_rows ? 1u : 2u);
    \\const uint slot = uint(threadgroup_position_in_grid.y) * (grouped_rows ? outputs : 1u);
    \\const uint sg = uint(simdgroup_index_in_threadgroup);
    \\const uint lane = uint(thread_index_in_simdgroup);
    \\const uint lid = uint(thread_index_in_threadgroup);
    \\constexpr uint TILE = 16u;
    \\constexpr uint N = uint(NHW);
    \\constexpr uint PACKED_W = N / 2u;
    \\constexpr uint IT = uint(IDIM) / TILE;
    \\constexpr uint OT = uint(ODIM) / TILE;
    \\constexpr uint SGS = 4u;
    \\const uint prow = (lane & 3u) * 2u;
    \\const uint pcol = lane >> 2u;
    \\uint pos[8];
    \\pos[0] = prow * 16u + pcol;
    \\pos[1] = (prow + 1u) * 16u + pcol;
    \\pos[2] = (prow + 8u) * 16u + pcol;
    \\pos[3] = (prow + 9u) * 16u + pcol;
    \\pos[4] = prow * 16u + pcol + 8u;
    \\pos[5] = (prow + 1u) * 16u + pcol + 8u;
    \\pos[6] = (prow + 8u) * 16u + pcol + 8u;
    \\pos[7] = (prow + 9u) * 16u + pcol + 8u;
    \\float acc[outputs][8] = {};
    \\const size_t expert_stride = (size_t)IT * (size_t)OT * (size_t)N;
    \\const device uint* wp = (const device uint*)(trellis + (size_t)uint(slots[slot]) * expert_stride) + ((size_t)sg * (size_t)OT + ot) * PACKED_W;
    \\const device half* xp = x + (size_t)slot * (size_t)(IDIM) + sg * TILE + (lane & 3u) * 4u;
    \\constexpr uint sh[8] = {exl3_lane_sh(N, 0u), exl3_lane_sh(N, 1u), exl3_lane_sh(N, 2u), exl3_lane_sh(N, 3u), exl3_lane_sh(N, 4u), exl3_lane_sh(N, 5u), exl3_lane_sh(N, 6u), exl3_lane_sh(N, 7u)};
    \\for (uint tk = sg; tk < IT; tk += 2u * SGS) {
    \\  exl3_lane_bits<N> merged[2][grouped_rows ? 1 : 2];
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    #pragma clang loop unroll(full)
    \\    for (uint o = 0u; o < (grouped_rows ? 1u : 2u); o++) {
    \\      merged[u][o] = exl3_lane<N>(wp + u * SGS * OT * PACKED_W + o * PACKED_W, lane);
    \\    }
    \\  }
    \\  #pragma clang loop unroll(full)
    \\  for (uint u = 0u; u < 2u; u++) {
    \\    if constexpr (grouped_rows) {
    \\      float4 input[outputs];
    \\      #pragma clang loop unroll(full)
    \\      for (uint r = 0u; r < outputs; r++) {
    \\        const uint offset = slot + r < row_count ? r * uint(IDIM) : 0u;
    \\        input[r] = float4(*((const device half4 *)(xp + offset + u * SGS * TILE)));
    \\      }
    \\      #pragma clang loop unroll(full)
    \\      for (uint p = 0u; p < 4u; p++) {
    \\        const uint2 cw = uint2(exl3_lane_word(merged[u][0], sh[p * 2u]), exl3_lane_word(merged[u][0], sh[p * 2u + 1u])) & uint2(0xffffu);
    \\        const float2 w = exl3_decode2(cw);
    \\        #pragma clang loop unroll(full)
    \\        for (uint r = 0u; r < outputs; r++) {
    \\          acc[r][p * 2u] = fma(input[r][(p * 2u) & 3u], w.x, acc[r][p * 2u]);
    \\          acc[r][p * 2u + 1u] = fma(input[r][(p * 2u + 1u) & 3u], w.y, acc[r][p * 2u + 1u]);
    \\        }
    \\      }
    \\    } else {
    \\      const float4 in4 = float4(*((const device half4 *)(xp + u * SGS * TILE)));
    \\      const float ins[8] = {in4.x, in4.y, in4.z, in4.w, in4.x, in4.y, in4.z, in4.w};
    \\      #pragma clang loop unroll(full)
    \\      for (uint o = 0u; o < 2u; o++) {
    \\        #pragma clang loop unroll(full)
    \\        for (uint p = 0u; p < 4u; p++) {
    \\          const uint2 cw = uint2(exl3_lane_word(merged[u][o], sh[p * 2u]), exl3_lane_word(merged[u][o], sh[p * 2u + 1u])) & uint2(0xffffu);
    \\          const float2 w = exl3_decode2(cw);
    \\          acc[o][p * 2u] = fma(ins[p * 2u], w.x, acc[o][p * 2u]);
    \\          acc[o][p * 2u + 1u] = fma(ins[p * 2u + 1u], w.y, acc[o][p * 2u + 1u]);
    \\        }
    \\      }
    \\    }
    \\  }
    \\  wp += 2u * SGS * OT * PACKED_W;
    \\  xp += 2u * SGS * TILE;
    \\}
    \\for (uint o = 0u; o < outputs; o++) {
    \\  for (uint si = 0u; si < 8u; si++) {
    \\    partial[(o * 4u + sg) * 256u + pos[si]] = acc[o][si];
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\if (lid < outputs * 16u) {
    \\  const uint o = lid >> 4u;
    \\  const uint c = lid & 15u;
    \\  float sum = 0.0f;
    \\  for (uint r = 0u; r < 16u; r++) {
    \\    for (uint g = 0u; g < SGS; g++) {
    \\      sum += partial[(o * 4u + g) * 256u + r * 16u + c];
    \\    }
    \\  }
    \\  const uint row = slot + (grouped_rows ? o : 0u);
    \\  if (!grouped_rows || row < row_count) y[(size_t)row * (size_t)(ODIM) + (ot + (grouped_rows ? 0u : o)) * TILE + c] = half(exl3_out(sum));
    \\}
;
const COOP_PAIR_INPUTS =
    \\const bool upper = threadgroup_position_in_grid.z != 0u;
    \\const device half* x = upper ? xu : xg;
    \\const device ushort* trellis = upper ? tu : tg;
    \\device half* y = upper ? yu : yg;
    \\
;
pub const ONE_ROW_PAIR_SOURCE: [:0]const u8 = COOP_PAIR_INPUTS ++ ONE_ROW_COOP_SOURCE;
pub const SHARED_ROWS_PAIR_SOURCE: [:0]const u8 = COOP_PAIR_INPUTS ++ SHARED_ROWS_COOP_SOURCE;
var lane_pair_one_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};
var lane_pair_one_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
var down_one_cfgs: kernel_src.CfgCache(IndexedKey, 8) = .{};
var down_one_kernel: kernel_src.KernelSlots = kernel_src.no_kernels;
/// Dispatches of the one-row kernels; a test seam, like the other engagement counters.
var one_row_coop_dispatches: usize = 0;
pub var one_row_coop_off: bool = false;
var one_row_coop_logged: bool = false;
fn countOneRow(n: u32) void {
    one_row_coop_dispatches += 1;
    if (one_row_coop_logged) return;
    one_row_coop_logged = true;
    log.info("[exl3-decode] one-row coop GEMV engaged n{d}\n", .{n});
}
/// Whole H128 blocks give 8k-tile iterations; an even tile count gives the tile pairs.
pub fn oneRowCoopServes(in_tiles: c_int, out_tiles: c_int) bool {
    return policy.oneRowCoopServes(in_tiles, out_tiles, one_row_coop_off);
}
fn downLaneCoop(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, slots: mlx.mlx_array) !mlx.mlx_array {
    return downLaneCoopWith(s, x, trellis, slots, false);
}
pub fn downLaneCoopWith(s: mlx.mlx_stream, x: mlx.mlx_array, trellis: mlx.mlx_array, slots: mlx.mlx_array, one_row: bool) !mlx.mlx_array {
    const xsh = mlx.getShape(x);
    const tsh = mlx.getShape(trellis);
    const ssh = mlx.getShape(slots);
    if ((xsh.len != 1 and xsh.len != 2) or tsh.len != 4 or ssh.len != 1) return error.BadExl3Shape;
    const in_dim = xsh[xsh.len - 1];
    const out_dim = tsh[2] * 16;
    const out_tiles = tsh[2];
    const topk = ssh[0];
    const rate = try packedRate(tsh[3]);
    if (tsh[1] * 16 != in_dim) return error.BadExl3Shape;
    if (one_row and !oneRowCoopServes(tsh[1], tsh[2])) return error.BadExl3Shape;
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
    const kernel = if (one_row)
        try kernel_src.codebookKernel(&down_one_kernel, "sushi_down_one", &.{ "x", "trellis", "slots" }, &.{"y"}, ONE_ROW_COOP_SOURCE)
    else
        try getDownLaneCoopKernel();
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
fn downLaneCase(hidden: usize, inter: usize, rows: usize, rate: u32) !void {
    const s = mlx.gpuStream();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var f = try moeFixture(a, .{ .hidden = hidden, .inter = inter, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = rate }, .dec = .{ .codebook = .mcg, .window = .w12 }, .seed = 99211 + rate + rows, .banks = .{ 0.125, 0.25, 0.125, 0.25 }, .x_scale = 8 });
    defer f.deinit();
    var prng = std.Random.DefaultPrng.init(7821 + rate);
    var planes: [2]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (planes[0..made]) |v| {
        _ = mlx.mlx_array_free(v);
    };
    for (&planes) |*p| {
        const data = try a.alloc(u16, rows * 8 * inter);
        for (data) |*v| v.* = exl3.f32ToF16Bits((prng.random().float(f32) - 0.5) * 128);
        p.* = try host_side.made(mlx.mlx_array_new_data(data.ptr, &.{ @intCast(rows * 8), @intCast(inter) }, 2, .float16));
        made += 1;
    }
    const scale = try a.alloc(u16, 8 * inter);
    for (scale) |*v| v.* = exl3.f32ToF16Bits((prng.random().float(f32) - 0.5) * 0.5);
    const up_scale = try host_side.made(mlx.mlx_array_new_data(scale.ptr, &.{ 8, @intCast(inter) }, 2, .float16));
    defer _ = mlx.mlx_array_free(up_scale);
    const v = f.arrays;
    const args = DownLaneArgs{ .s = s, .g = planes[0], .u = planes[1], .v = v, .up_scale = up_scale, .inter = @intCast(inter), .slots = @intCast(rows * 8) };
    const expected = try downLaneArm(args, 0);
    defer _ = mlx.mlx_array_free(expected);
    for (2..if (rows == 1) 4 else 3) |arm| {
        const engaged = one_row_coop_dispatches;
        const actual = try downLaneArm(args, arm);
        defer _ = mlx.mlx_array_free(actual);
        try std.testing.expectEqual(engaged + @intFromBool(arm == 3), one_row_coop_dispatches);
        try std.testing.expectEqualSlices(u8, try gemvOutBytes(expected), try gemvOutBytes(actual));
    }
}
const DownLaneArgs = struct { s: mlx.mlx_stream, g: mlx.mlx_array, u: mlx.mlx_array, v: [10]mlx.mlx_array, up_scale: mlx.mlx_array, inter: c_int, slots: c_int };
/// Arm 0 is the staged middle and cooperative down, 2 the lane middle and down, 3 the lane middle and one-row down.
fn downLaneArm(a: DownLaneArgs, arm: usize) !mlx.mlx_array {
    const mid = if (arm >= 2) try downLanePrepare(a.s, a.g, a.u, a.v[4], a.up_scale, a.v[5], a.v[7], a.inter, a.slots, 10) else try midSwigluPrepWithLimit(a.s, a.g, a.u, a.v[4], a.up_scale, a.v[5], a.v[7], a.inter, a.slots, 10);
    defer _ = mlx.mlx_array_free(mid);
    return if (arm >= 2) try downLaneCoopWith(a.s, mid, a.v[2], a.v[7], arm == 3) else try indexedGemvCoopF16(a.s, mid, a.v[2], a.v[7]);
}
// The rates and widths of the lane half4 pair test.
test "exl3 GLM down lane and one-row kernels keep the staged chain's bytes" {
    try mlx.requireGpu();
    setDecodeParams(.{ .codebook = .mcg, .window = .w12 });
    defer setDecodeParams(.mul1);
    for ([_]u32{ 32, 42, 64 }) |n| try downLaneCase(256, 128, 3, n);
    for ([_]u32{ 36, 42, 112, 128 }) |n| try downLaneCase(256, 128, 1, n);
    for ([_]usize{ 1, 16 }) |rows| try downLaneCase(4096, 2048, rows, 36);
}

test "exl3 clamped decode adds the shared expert in the finish reduce to the byte" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer setDecodeParams(.mul1);
    const dec = exl3.Decode{ .codebook = .mcg, .window = .w14 };
    setDecodeParams(dec);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try moeFixture(arena.allocator(), .{
        .hidden = 4096,
        .inter = 2048,
        .e = 8,
        .rows = 1,
        .topk = 8,
        .rate = .{ .n = 36 },
        .dec = dec,
        .seed = 622,
        .banks = .{ 0.125, 0.25, 0.125, 0.25 },
        .x_scale = 8,
    });
    defer f.deinit();
    const a = f.arrays;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, a[8], .bfloat16, s));
    // A shared row of the same scale as the routed one, so neither addend vanishes in the rounding.
    var shared = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(shared);
    try mlx.check(mlx.mlx_multiply(&shared, x, x, s));
    const plain_start = fused_dispatches;
    const routed = try moeSwigluClamped(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16);
    defer _ = mlx.mlx_array_free(routed);
    const plain = fused_dispatches - plain_start;
    var want = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want);
    try mlx.check(mlx.mlx_add(&want, routed, shared, s));
    const before = fused_dispatches;
    const got = try moeSwigluClampedWithShared(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, 10, .bfloat16, shared);
    defer _ = mlx.mlx_array_free(got);
    // The routed chain's own dispatches, whichever arm earlier state selects: the shared add rides the last.
    try std.testing.expectEqual(before + plain, fused_dispatches);
    var want32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(want32);
    var got32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got32);
    try mlx.check(mlx.mlx_astype(&want32, want, .float32, s));
    try mlx.check(mlx.mlx_astype(&got32, got, .float32, s));
    try std.testing.expectEqualSlices(u8, try gemvOutBytes(want32), try gemvOutBytes(got32));
}

fn oneRowChain(s: mlx.mlx_stream, f: *const MoeFixture, x: mlx.mlx_array, limit: c_int, off: bool) !mlx.mlx_array {
    one_row_coop_off = off;
    const a = f.arrays;
    const y = try moeSwigluClamped(s, x, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], a[7], a[9], 8, limit, .bfloat16);
    defer _ = mlx.mlx_array_free(y);
    var y32 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y32);
    try mlx.check(mlx.mlx_astype(&y32, y, .float32, s));
    try mlx.check(mlx.mlx_array_eval(y32));
    return y32;
}

fn f32Bytes(a: mlx.mlx_array) ![]const u8 {
    return std.mem.sliceAsBytes((mlx.mlx_array_data_float32(a) orelse return error.F32Unreadable)[0..mlx.mlx_array_size(a)]);
}

test "exl3 STQ shared expert at DeepSeek's shape: a one-row chain gives row 0 of a wider chain the same bytes" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer setDecodeParams(.mul1);
    const dec = exl3.Decode.tabled(.spec1, .w15);
    setDecodeParams(dec);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var f = try moeFixture(arena.allocator(), .{ .hidden = 5120, .inter = 2304, .e = 1, .rows = 6, .topk = 1, .rate = .{ .n = 64 }, .dec = dec, .seed = 5120, .banks = .{ 0.01, 1, 0.01, 1 }, .x_scale = 4 });
    defer f.deinit();
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_astype(&x, f.arrays[8], .bfloat16, s));
    const a = f.arrays;
    var one: ?mlx.mlx_array = null;
    defer if (one) |o| {
        _ = mlx.mlx_array_free(o);
    };
    for ([_]c_int{ 1, 2, 3, 6 }) |rows| {
        var part = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(part);
        try mlx.check(mlx.mlx_slice(&part, x, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows, 5120 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var slots = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(slots);
        try mlx.check(mlx.mlx_slice(&slots, a[7], &[_]c_int{0}, 1, &[_]c_int{rows}, 1, &[_]c_int{1}, 1, s));
        var scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores);
        try mlx.check(mlx.mlx_slice(&scores, a[9], &[_]c_int{0}, 1, &[_]c_int{rows}, 1, &[_]c_int{1}, 1, s));
        const before = one_row_coop_dispatches;
        const y = try moeSwigluClamped(s, part, a[0], a[3], a[4], a[1], a[3], a[4], a[2], a[5], a[6], slots, scores, 1, 10, .bfloat16);
        defer _ = mlx.mlx_array_free(y);
        var y32 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(y32);
        try mlx.check(mlx.mlx_astype(&y32, y, .float32, s));
        try mlx.check(mlx.mlx_array_eval(y32));
        try std.testing.expectEqual(before + @as(usize, if (rows == 1) 2 else 0), one_row_coop_dispatches);
        if (rows == 1) {
            one = y32;
            y32 = mlx.mlx_array_new();
            continue;
        }
        try std.testing.expectEqualSlices(u8, (try f32Bytes(one.?))[0 .. 5120 * 4], (try f32Bytes(y32))[0 .. 5120 * 4]);
    }
}

test "exl3 GLM one-row decode chain equals the lane chain to the byte and engages on one row only" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer setDecodeParams(.mul1);
    defer one_row_coop_off = false;
    const dec = exl3.Decode{ .codebook = .mcg, .window = .w14 };
    setDecodeParams(dec);
    for ([_]u32{36}) |n| {
        for ([_]usize{ 1, 2 }) |rows| {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            var f = try moeFixture(arena.allocator(), .{ .hidden = 4096, .inter = 2048, .e = 8, .rows = rows, .topk = 8, .rate = .{ .n = n }, .dec = dec, .seed = 5100 + n, .banks = .{ 0.9, 0.9, 0.9, 0.9 }, .x_scale = 8 });
            defer f.deinit();
            var x = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_astype(&x, f.arrays[8], .bfloat16, s));
            const lane = try oneRowChain(s, &f, x, 10, true);
            defer _ = mlx.mlx_array_free(lane);
            const before = one_row_coop_dispatches;
            const one = try oneRowChain(s, &f, x, 10, false);
            defer _ = mlx.mlx_array_free(one);
            // Gate/up and down: two dispatches on one row, none on two.
            try std.testing.expectEqual(before + @as(usize, if (rows == 1) 2 else 0), one_row_coop_dispatches);
            try std.testing.expectEqualSlices(u8, try f32Bytes(lane), try f32Bytes(one));
            if (rows == 1) {
                // The clamp is live at these magnitudes, so the chain's bytes cover it.
                const open = try oneRowChain(s, &f, x, 100, false);
                defer _ = mlx.mlx_array_free(open);
                try std.testing.expect(!std.mem.eql(u8, try f32Bytes(open), try f32Bytes(one)));
            }
        }
    }
}

test "exl3 multi-row token_pair_prepare and mid_swiglu match single-row references across tail counts and sentinel transitions" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const ms = mlx.gpuStream();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    var prng = std.Random.DefaultPrng.init(0x3a00_cafe);
    const rnd = prng.random();
    const experts: usize = 12;
    const dim: c_int = 384; // odd multiple of 128
    const topk: c_int = 4;

    // Single-row reference kernels compiled directly from TOKEN_PAIR_PREPARE_SOURCE and MID_SOURCE (MLX stream only).
    var ref_prep_s: ?mlx.mlx_fast_metal_kernel = null;
    var ref_prep_u: ?mlx.mlx_fast_metal_kernel = null;
    var ref_mid: ?mlx.mlx_fast_metal_kernel = null;
    const ins_p = [_][*:0]const u8{ "x", "suhg", "suhu", "slots", "order" };
    const outs_p = [_][*:0]const u8{ "yg", "yu" };
    const k_ref_ps = try getNamedKernel(&ref_prep_s, "test_ref_token_pair_prepare_1row", &ins_p, &outs_p, TOKEN_PAIR_PREPARE_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_ref_ps);
    const k_ref_pu = try getNamedKernel(&ref_prep_u, "test_ref_token_pair_unsorted_1row", ins_p[0..4], &outs_p, metalReplaceFound(TOKEN_PAIR_PREPARE_SOURCE, "const uint orig = uint(order[slot]);", "const uint orig = slot;"), "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_ref_pu);
    const ins_m = [_][*:0]const u8{ "ig", "iu", "svhg", "svhu", "suhd", "slots" };
    const outs_m = [_][*:0]const u8{"yd"};
    const k_ref_m = try getNamedKernel(&ref_mid, "test_ref_mid_swiglu_1row", &ins_m, &outs_m, MID_SOURCE, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_ref_m);

    const suhg_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(suhg_h);
    const suhu_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(suhu_h);
    const svhg_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(svhg_h);
    const svhu_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(svhu_h);
    const suhd_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(suhd_h);
    for ([_][]u16{ suhg_h, suhu_h, svhg_h, svhu_h, suhd_h }) |buf| {
        for (buf) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 1.5);
    }

    const suhg_m = try host_side.made(mlx.mlx_array_new_data(suhg_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(suhg_m);
    const suhu_m = try host_side.made(mlx.mlx_array_new_data(suhu_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(suhu_m);
    const svhg_m = try host_side.made(mlx.mlx_array_new_data(svhg_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(svhg_m);
    const svhu_m = try host_side.made(mlx.mlx_array_new_data(svhu_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(svhu_m);
    const suhd_m = try host_side.made(mlx.mlx_array_new_data(suhd_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
    defer _ = mlx.mlx_array_free(suhd_m);

    // Crafted pattern where within each SG (stride 4) slots hit: sentinel-at-0, valid->sentinel->same-valid,
    // valid->sentinel->different-valid, and back-to-back runs.
    const pattern = [_]u32{ 0xffffffff, 3, 5, 12, 3, 0xffffffff, 5, 2, 12, 3, 0xffffffff, 2, 3, 7, 9, 2, 7, 7, 9, 0xffffffff, 7, 1, 0, 11 };

    for ([_]usize{ 1, 31, 32, 33, 63, 65 }) |nslots| {
        const rows: usize = (nslots + @as(usize, @intCast(topk)) - 1) / @as(usize, @intCast(topk));
        const slots_h = try alloc.alloc(u32, nslots);
        defer alloc.free(slots_h);
        const order_h = try alloc.alloc(i32, nslots);
        defer alloc.free(order_h);
        for (0..nslots) |i| {
            slots_h[i] = if (nslots == 1) 4 else pattern[i % pattern.len];
            order_h[i] = @intCast((i * 7 + 3) % nslots);
        }

        const xf_h = try alloc.alloc(f32, rows * @as(usize, @intCast(dim)));
        defer alloc.free(xf_h);
        for (xf_h) |*v| v.* = (rnd.float(f32) * 2 - 1) * 3.0;
        const ig_h = try alloc.alloc(u16, nslots * @as(usize, @intCast(dim)));
        defer alloc.free(ig_h);
        const iu_h = try alloc.alloc(u16, nslots * @as(usize, @intCast(dim)));
        defer alloc.free(iu_h);
        for (ig_h, iu_h) |*g, *u| {
            g.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 20.0);
            u.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 20.0);
        }

        const xf_m = try host_side.made(mlx.mlx_array_new_data(xf_h.ptr, &.{ @intCast(rows), dim }, 2, .float32));
        defer _ = mlx.mlx_array_free(xf_m);
        const slots_m = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots_m);
        const order_m = try host_side.made(mlx.mlx_array_new_data(order_h.ptr, &.{@intCast(nslots)}, 1, .int32));
        defer _ = mlx.mlx_array_free(order_m);
        const ig_m = try host_side.made(mlx.mlx_array_new_data(ig_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ig_m);
        const iu_m = try host_side.made(mlx.mlx_array_new_data(iu_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(iu_m);

        // 1. Token pair prepare (sorted + unsorted) across f16, bf16, f32.
        for ([_]mlx.mlx_dtype{ .float16, .bfloat16, .float32 }) |xdt| {
            if (xdt != .bfloat16 and nslots != 33) continue;
            var x_m = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_m);
            try mlx.check(mlx.mlx_astype(&x_m, xf_m, xdt, ms));

            for ([_]bool{ true, false }) |is_sorted| {
                const rc = mlx.mlx_fast_metal_kernel_config_new();
                defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
                const sh = [_]c_int{ @intCast(nslots), dim };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(rc, &sh, 2, .float16));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(rc, &sh, 2, .float16));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(rc, 32 * @divExact(dim, 128), @intCast(nslots), 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(rc, 32, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rc, "IDIM", dim));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rc, "TOPK", topk));
                const rov = if (is_sorted)
                    try applyOuts(ms, k_ref_ps, &.{ x_m, suhg_m, suhu_m, slots_m, order_m }, rc, 2)
                else
                    try applyOuts(ms, k_ref_pu, &.{ x_m, suhg_m, suhu_m, slots_m }, rc, 2);
                defer _ = mlx.mlx_vector_array_free(rov);
                var rg = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rg);
                var ru = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ru);
                try mlx.check(mlx.mlx_vector_array_get(&rg, rov, 0));
                try mlx.check(mlx.mlx_vector_array_get(&ru, rov, 1));
                try mlx.check(mlx.mlx_array_eval(rg));
                try mlx.check(mlx.mlx_array_eval(ru));
                const rg_u16 = (mlx.mlx_array_data_uint16(rg) orelse return error.Unreadable)[0 .. nslots * @as(usize, @intCast(dim))];
                const ru_u16 = (mlx.mlx_array_data_uint16(ru) orelse return error.Unreadable)[0 .. nslots * @as(usize, @intCast(dim))];

                for ([_]bool{ false, true }) |on_engine| {
                    mlx.engine.enabled = on_engine;
                    const s = if (on_engine) mlx.engine.stream() else ms;
                    const scope = host_side.enter(s);
                    defer scope.end();
                    const xf_s = try host_side.made(mlx.mlx_array_new_data(xf_h.ptr, &.{ @intCast(rows), dim }, 2, .float32));
                    defer _ = mlx.mlx_array_free(xf_s);
                    var x_s = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(x_s);
                    try mlx.check(mlx.mlx_astype(&x_s, xf_s, xdt, s));
                    const suhg_s = try host_side.made(mlx.mlx_array_new_data(suhg_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
                    defer _ = mlx.mlx_array_free(suhg_s);
                    const suhu_s = try host_side.made(mlx.mlx_array_new_data(suhu_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
                    defer _ = mlx.mlx_array_free(suhu_s);
                    const slots_s = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                    defer _ = mlx.mlx_array_free(slots_s);
                    const order_s = try host_side.made(mlx.mlx_array_new_data(order_h.ptr, &.{@intCast(nslots)}, 1, .int32));
                    defer _ = mlx.mlx_array_free(order_s);

                    const got = try pairPrepareFromTokens(s, x_s, suhg_s, suhu_s, slots_s, if (is_sorted) order_s else null, dim, @intCast(nslots), topk);
                    defer _ = mlx.mlx_array_free(got[0]);
                    defer _ = mlx.mlx_array_free(got[1]);
                    try mlx.check(mlx.mlx_array_eval(got[0]));
                    try mlx.check(mlx.mlx_array_eval(got[1]));
                    const gg = (mlx.mlx_array_data_uint16(got[0]) orelse return error.Unreadable)[0 .. nslots * @as(usize, @intCast(dim))];
                    const gu = (mlx.mlx_array_data_uint16(got[1]) orelse return error.Unreadable)[0 .. nslots * @as(usize, @intCast(dim))];
                    const d_us: usize = @intCast(dim);
                    for (0..nslots) |slot| {
                        if (slots_h[slot] >= experts) continue;
                        try t.expectEqualSlices(u16, rg_u16[slot * d_us ..][0..d_us], gg[slot * d_us ..][0..d_us]);
                        try t.expectEqualSlices(u16, ru_u16[slot * d_us ..][0..d_us], gu[slot * d_us ..][0..d_us]);
                    }
                }
                mlx.engine.enabled = false;
            }
        }

        // 2. Mid SwiGLU prep (unclamped and clamped at 10) vs single-row MID_SOURCE.
        for ([_]c_int{ 0, 10 }) |limit| {
            const rc = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(rc);
            const sh = [_]c_int{ @intCast(nslots), dim };
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(rc, &sh, 2, .float16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(rc, 32 * @divExact(dim, 128), @intCast(nslots), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(rc, 32, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rc, "ODIM", dim));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rc, "CLAMP_LIMIT", limit));
            const rov = try applyOuts(ms, k_ref_m, &.{ ig_m, iu_m, svhg_m, svhu_m, suhd_m, slots_m }, rc, 1);
            defer _ = mlx.mlx_vector_array_free(rov);
            var rm = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rm);
            try mlx.check(mlx.mlx_vector_array_get(&rm, rov, 0));
            try mlx.check(mlx.mlx_array_eval(rm));
            const rm_u16 = (mlx.mlx_array_data_uint16(rm) orelse return error.Unreadable)[0 .. nslots * @as(usize, @intCast(dim))];

            for ([_]bool{ false, true }) |on_engine| {
                mlx.engine.enabled = on_engine;
                const s = if (on_engine) mlx.engine.stream() else ms;
                const scope = host_side.enter(s);
                defer scope.end();
                const ig_s = try host_side.made(mlx.mlx_array_new_data(ig_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(ig_s);
                const iu_s = try host_side.made(mlx.mlx_array_new_data(iu_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(iu_s);
                const svhg_s = try host_side.made(mlx.mlx_array_new_data(svhg_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(svhg_s);
                const svhu_s = try host_side.made(mlx.mlx_array_new_data(svhu_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(svhu_s);
                const suhd_s = try host_side.made(mlx.mlx_array_new_data(suhd_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(suhd_s);
                const slots_s = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(slots_s);

                const got = try midSwigluPrepWithLimit(s, ig_s, iu_s, svhg_s, svhu_s, suhd_s, slots_s, dim, @intCast(nslots), limit);
                defer _ = mlx.mlx_array_free(got);
                try mlx.check(mlx.mlx_array_eval(got));
                const gm_u16 = (mlx.mlx_array_data_uint16(got) orelse return error.Unreadable)[0 .. nslots * @as(usize, @intCast(dim))];
                const d_us: usize = @intCast(dim);
                for (0..nslots) |slot| {
                    if (slots_h[slot] >= experts) continue;
                    try t.expectEqualSlices(u16, rm_u16[slot * d_us ..][0..d_us], gm_u16[slot * d_us ..][0..d_us]);
                }
            }
            mlx.engine.enabled = false;
        }
    }
}

fn reduceOutBytes(a: mlx.mlx_array) ![]const u8 {
    try mlx.check(mlx.mlx_array_eval(a));
    const p: [*]const u8 = @ptrCast(mlx.mlx_array_data_uint8(a) orelse return error.Unreadable);
    return p[0 .. mlx.mlx_array_size(a) * mlx.mlx_array_itemsize(a)];
}

test "exl3 4-SG reduce matches 1-SG reference across topk 1..10, odd dim, sentinels, and f16/bf16/f32 outputs" {
    try mlx.requireGpu();
    const t = std.testing;
    const alloc = t.allocator;
    const ms = mlx.gpuStream();
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    // Build 1-SG reference versions of REDUCE_SOURCE, REDUCE_SHARED_SOURCE, REDUCE_GATED_SHARED_SOURCE, SORTED_INVERSE_SOURCE.
    const ref_plain_src = comptime metalReplaceFound(REDUCE_SOURCE, "if (uint(TOPK) >= 4u) {", "if (false) {");
    const ref_shared_src = comptime metalReplaceFound(REDUCE_SHARED_SOURCE, "if (uint(TOPK) >= 4u) {", "if (false) {");
    const ref_gated_src = comptime metalReplaceFound(REDUCE_GATED_SHARED_SOURCE, "if (uint(TOPK) >= 4u) {", "if (false) {");
    const ref_inv_src = comptime metalReplaceFound(sorted_windows.SORTED_INVERSE_SOURCE, "if (uint(TOPK) >= 4u) {", "if (false) {");
    var k_rp_s: ?mlx.mlx_fast_metal_kernel = null;
    var k_rs_s: ?mlx.mlx_fast_metal_kernel = null;
    var k_rg_s: ?mlx.mlx_fast_metal_kernel = null;
    var k_ri_s: ?mlx.mlx_fast_metal_kernel = null;
    const k_rp = try getNamedKernel(&k_rp_s, "test_ref_reduce_1sg", &.{ "inner", "svh", "slots", "sc" }, &.{"y"}, ref_plain_src, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_rp);
    const k_rs = try getNamedKernel(&k_rs_s, "test_ref_reduce_shared_1sg", &.{ "inner", "svh", "slots", "sc", "shared" }, &.{"y"}, ref_shared_src, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_rs);
    const k_rg = try getNamedKernel(&k_rg_s, "test_ref_reduce_gated_1sg", &.{ "inner", "svh", "slots", "sc", "shared", "gate" }, &.{"y"}, ref_gated_src, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_rg);
    const k_ri = try getNamedKernel(&k_ri_s, "test_ref_sorted_inv_1sg", &.{ "inner", "inverse", "svh", "slots", "sc" }, &.{"y"}, ref_inv_src, "");
    defer _ = mlx.mlx_fast_metal_kernel_free(k_ri);

    var prng = std.Random.DefaultPrng.init(0x4560_beef);
    const rnd = prng.random();
    const experts: usize = 16;
    const dim: c_int = 384; // odd multiple of 128

    const svh_h = try alloc.alloc(u16, experts * @as(usize, @intCast(dim)));
    defer alloc.free(svh_h);
    for (svh_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 0.75);

    for ([_]c_int{ 1, 2, 3, 4, 6, 8, 10 }) |topk| {
        for ([_]c_int{ 1, 3 }) |rows| {
            const nslots: usize = @intCast(rows * topk);
            const inner_h = try alloc.alloc(u16, nslots * @as(usize, @intCast(dim)));
            defer alloc.free(inner_h);
            for (inner_h) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) * 2 - 1) * 2.0);
            const slots_h = try alloc.alloc(u32, nslots);
            defer alloc.free(slots_h);
            const inv_slots_h = try alloc.alloc(u32, nslots);
            defer alloc.free(inv_slots_h);
            const inv_h = try alloc.alloc(u32, nslots);
            defer alloc.free(inv_h);
            for (0..nslots) |i| {
                slots_h[i] = rnd.intRangeLessThan(u32, 0, experts);
                inv_slots_h[i] = if (i % 5 == 0) 0xffffffff else slots_h[i];
                inv_h[i] = @intCast((nslots - 1) - i);
            }
            const sc_h = try alloc.alloc(f32, nslots);
            defer alloc.free(sc_h);
            for (sc_h) |*v| v.* = 0.05 + rnd.float(f32) * 0.5;
            const sh_h = try alloc.alloc(f32, @intCast(rows * dim));
            defer alloc.free(sh_h);
            for (sh_h) |*v| v.* = (rnd.float(f32) * 2 - 1) * 1.5;
            const gate_h = try alloc.alloc(f32, @intCast(rows));
            defer alloc.free(gate_h);
            for (gate_h, 0..) |*v, i| v.* = if ((i & 1) == 0) -0.8 else 0.9;

            for ([_]mlx.mlx_dtype{ .float16, .bfloat16, .float32 }) |dt| {
                // Run references on MLX stream.
                mlx.engine.enabled = false;
                const inner_m = try host_side.made(mlx.mlx_array_new_data(inner_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(inner_m);
                const svh_m = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
                defer _ = mlx.mlx_array_free(svh_m);
                const slots_m = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(slots_m);
                const islots_m = try host_side.made(mlx.mlx_array_new_data(inv_slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(islots_m);
                const inv_m = try host_side.made(mlx.mlx_array_new_data(inv_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                defer _ = mlx.mlx_array_free(inv_m);
                const sc_m = try host_side.made(mlx.mlx_array_new_data(sc_h.ptr, &.{@intCast(nslots)}, 1, .float32));
                defer _ = mlx.mlx_array_free(sc_m);
                const shf_m = try host_side.made(mlx.mlx_array_new_data(sh_h.ptr, &.{ rows, dim }, 2, .float32));
                defer _ = mlx.mlx_array_free(shf_m);
                var sh_m = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(sh_m);
                try mlx.check(mlx.mlx_astype(&sh_m, shf_m, dt, ms));
                const gf_m = try host_side.made(mlx.mlx_array_new_data(gate_h.ptr, &.{rows}, 1, .float32));
                defer _ = mlx.mlx_array_free(gf_m);
                var g_m = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(g_m);
                try mlx.check(mlx.mlx_astype(&g_m, gf_m, dt, ms));

                const cfg = mlx.mlx_fast_metal_kernel_config_new();
                defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
                const out_sh = if (rows == 1) [_]c_int{ dim, 0 } else [_]c_int{ rows, dim };
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_sh, if (rows == 1) 1 else 2, dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 32 * topk * @divExact(dim, 128), rows, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 32 * topk, 1, 1));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "ODIM", dim));
                try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));

                const ov_rp = try applyOuts(ms, k_rp, &.{ inner_m, svh_m, slots_m, sc_m }, cfg, 1);
                defer _ = mlx.mlx_vector_array_free(ov_rp);
                var rp = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rp);
                try mlx.check(mlx.mlx_vector_array_get(&rp, ov_rp, 0));

                const ov_rs = try applyOuts(ms, k_rs, &.{ inner_m, svh_m, slots_m, sc_m, sh_m }, cfg, 1);
                defer _ = mlx.mlx_vector_array_free(ov_rs);
                var rs = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rs);
                try mlx.check(mlx.mlx_vector_array_get(&rs, ov_rs, 0));

                const ov_rg = try applyOuts(ms, k_rg, &.{ inner_m, svh_m, slots_m, sc_m, sh_m, g_m }, cfg, 1);
                defer _ = mlx.mlx_vector_array_free(ov_rg);
                var rg = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(rg);
                try mlx.check(mlx.mlx_vector_array_get(&rg, ov_rg, 0));

                const ov_ri = try applyOuts(ms, k_ri, &.{ inner_m, inv_m, svh_m, islots_m, sc_m }, cfg, 1);
                defer _ = mlx.mlx_vector_array_free(ov_ri);
                var ri = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(ri);
                try mlx.check(mlx.mlx_vector_array_get(&ri, ov_ri, 0));

                for ([_]bool{ false, true }) |on_engine| {
                    mlx.engine.enabled = on_engine;
                    const s = if (on_engine) mlx.engine.stream() else ms;
                    const scope = host_side.enter(s);
                    defer scope.end();

                    const inner_s = try host_side.made(mlx.mlx_array_new_data(inner_h.ptr, &.{ @intCast(nslots), dim }, 2, .float16));
                    defer _ = mlx.mlx_array_free(inner_s);
                    const svh_s = try host_side.made(mlx.mlx_array_new_data(svh_h.ptr, &.{ @intCast(experts), dim }, 2, .float16));
                    defer _ = mlx.mlx_array_free(svh_s);
                    const slots_s = try host_side.made(mlx.mlx_array_new_data(slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                    defer _ = mlx.mlx_array_free(slots_s);
                    const islots_s = try host_side.made(mlx.mlx_array_new_data(inv_slots_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                    defer _ = mlx.mlx_array_free(islots_s);
                    const inv_s = try host_side.made(mlx.mlx_array_new_data(inv_h.ptr, &.{@intCast(nslots)}, 1, .uint32));
                    defer _ = mlx.mlx_array_free(inv_s);
                    const sc_s = try host_side.made(mlx.mlx_array_new_data(sc_h.ptr, &.{@intCast(nslots)}, 1, .float32));
                    defer _ = mlx.mlx_array_free(sc_s);
                    const shf_s = try host_side.made(mlx.mlx_array_new_data(sh_h.ptr, &.{ rows, dim }, 2, .float32));
                    defer _ = mlx.mlx_array_free(shf_s);
                    var sh_s = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sh_s);
                    try mlx.check(mlx.mlx_astype(&sh_s, shf_s, dt, s));
                    const gf_s = try host_side.made(mlx.mlx_array_new_data(gate_h.ptr, &.{rows}, 1, .float32));
                    defer _ = mlx.mlx_array_free(gf_s);
                    var g_s = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(g_s);
                    try mlx.check(mlx.mlx_astype(&g_s, gf_s, dt, s));

                    const gp = try downFinishReduce(s, inner_s, svh_s, slots_s, sc_s, dim, rows, topk, dt);
                    defer _ = mlx.mlx_array_free(gp);
                    const gs = try downFinishReduceShared(s, inner_s, svh_s, slots_s, sc_s, dim, rows, topk, dt, sh_s);
                    defer _ = mlx.mlx_array_free(gs);
                    const gg = try downFinishReduceWithShared(s, inner_s, svh_s, slots_s, sc_s, dim, rows, topk, dt, sh_s, g_s, false);
                    defer _ = mlx.mlx_array_free(gg);
                    const gi = try sorted_windows.finishSortedInverse(s, inner_s, inv_s, svh_s, islots_s, sc_s, dim, rows, topk, dt);
                    defer _ = mlx.mlx_array_free(gi);

                    try t.expectEqualSlices(u8, try reduceOutBytes(rp), try reduceOutBytes(gp));
                    try t.expectEqualSlices(u8, try reduceOutBytes(rs), try reduceOutBytes(gs));
                    try t.expectEqualSlices(u8, try reduceOutBytes(rg), try reduceOutBytes(gg));
                    try t.expectEqualSlices(u8, try reduceOutBytes(ri), try reduceOutBytes(gi));
                }
            }
        }
    }
}

test "exl3 pairSplitCountFor preserves shipped geometries and enforces pair_prepared cap divisibility" {
    const t = std.testing;
    defer setPairSplitsForTest(null);

    // Default (2 splits): all shipped geometries stay at 2, oversized dims bump to smallest valid divisor of in_dim/128.
    setPairSplitsForTest(null);
    try t.expectEqual(@as(u32, 2), pairSplitCountFor(2048));
    try t.expectEqual(@as(u32, 2), pairSplitCountFor(5120));
    try t.expectEqual(@as(u32, 2), pairSplitCountFor(7168));
    try t.expectEqual(@as(u32, 2), pairSplitCountFor(7680));
    try t.expectEqual(@as(u32, 4), pairSplitCountFor(8192));
    try t.expectEqual(@as(u32, 8), pairSplitCountFor(16384));
    try t.expectEqual(@as(u32, 31), pairSplitCountFor(3968)); // 3968/128 = 31 (prime > 30)
    try t.expectEqual(@as(u32, 1), pairSplitCountFor(0));
    try t.expectEqual(@as(u32, 1), pairSplitCountFor(-128));
    try t.expectEqual(@as(u32, 1), pairSplitCountFor(192));

    // Even when forced to 1 split, any in_dim > PAIR_PREPARED_CAP/2 must still bump to satisfy the SRAM cap.
    setPairSplitsForTest(1);
    try t.expectEqual(@as(u32, 1), pairSplitCountFor(3840));
    try t.expectEqual(@as(u32, 2), pairSplitCountFor(4096));
    try t.expectEqual(@as(u32, 4), pairSplitCountFor(8192));

    // Sweep invariant: every valid 128-multiple in_dim produces an exact 128-aligned split within PAIR_PREPARED_CAP.
    setPairSplitsForTest(null);
    var d: c_int = 128;
    while (d <= 20480) : (d += 128) {
        const s = pairSplitCountFor(d);
        try t.expect(s >= 1);
        const du: u32 = @intCast(d);
        try t.expectEqual(@as(u32, 0), du % (s * 128));
        try t.expect(2 * (du / s) <= PAIR_PREPARED_CAP);
    }
}

test "exl3 downFinishReduce guards zero-weight infinite slots against NaN poisoning" {
    try mlx.requireGpu();
    const t = std.testing;
    const was = mlx.engine.enabled;
    defer mlx.engine.enabled = was;

    const dim: c_int = 256;
    const rows: c_int = 1;
    const topk: c_int = 2;
    const n_el: usize = @intCast(dim);

    var svh_h: [2 * n_el]u16 = @splat(exl3.f32ToF16Bits(1.0));
    var inner_fin: [2 * n_el]u16 = @splat(exl3.f32ToF16Bits(0.5));
    var inner_inf = inner_fin;
    // Slot 1 has +/-Inf while its routing score is exactly 0.0.
    for (0..n_el) |i| {
        inner_inf[n_el + i] = if ((i & 1) == 0) 0x7c00 else 0xfc00;
    }
    const slots_h = [_]u32{ 0, 1 };
    const sc_h = [_]f32{ 0.75, 0.0 };
    var sh_h: [n_el]f32 = @splat(0.25);

    for ([_]bool{ false, true }) |on_engine| {
        mlx.engine.enabled = on_engine;
        const s = if (on_engine) mlx.engine.stream() else mlx.gpuStream();
        const scope = host_side.enter(s);
        defer scope.end();

        const svh = try host_side.made(mlx.mlx_array_new_data(&svh_h, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(svh);
        const ifin = try host_side.made(mlx.mlx_array_new_data(&inner_fin, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(ifin);
        const iinf = try host_side.made(mlx.mlx_array_new_data(&inner_inf, &.{ 2, dim }, 2, .float16));
        defer _ = mlx.mlx_array_free(iinf);
        const slots = try host_side.made(mlx.mlx_array_new_data(&slots_h, &.{2}, 1, .uint32));
        defer _ = mlx.mlx_array_free(slots);
        const sc = try host_side.made(mlx.mlx_array_new_data(&sc_h, &.{2}, 1, .float32));
        defer _ = mlx.mlx_array_free(sc);
        const sh = try host_side.made(mlx.mlx_array_new_data(&sh_h, &.{ rows, dim }, 2, .float32));
        defer _ = mlx.mlx_array_free(sh);

        const want = try downFinishReduce(s, ifin, svh, slots, sc, dim, rows, topk, .float32);
        defer _ = mlx.mlx_array_free(want);
        const got = try downFinishReduce(s, iinf, svh, slots, sc, dim, rows, topk, .float32);
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(want));
        try mlx.check(mlx.mlx_array_eval(got));
        const wp = (mlx.mlx_array_data_float32(want) orelse return error.Unreadable)[0..n_el];
        const gp = (mlx.mlx_array_data_float32(got) orelse return error.Unreadable)[0..n_el];
        for (gp) |v| try t.expect(std.math.isFinite(v));
        try t.expectEqualSlices(f32, wp, gp);

        const want_s = try downFinishReduceShared(s, ifin, svh, slots, sc, dim, rows, topk, .float32, sh);
        defer _ = mlx.mlx_array_free(want_s);
        const got_s = try downFinishReduceShared(s, iinf, svh, slots, sc, dim, rows, topk, .float32, sh);
        defer _ = mlx.mlx_array_free(got_s);
        try mlx.check(mlx.mlx_array_eval(want_s));
        try mlx.check(mlx.mlx_array_eval(got_s));
        const wsp = (mlx.mlx_array_data_float32(want_s) orelse return error.Unreadable)[0..n_el];
        const gsp = (mlx.mlx_array_data_float32(got_s) orelse return error.Unreadable)[0..n_el];
        for (gsp) |v| try t.expect(std.math.isFinite(v));
        try t.expectEqualSlices(f32, wsp, gsp);
    }
}

test "exl3 int8 nax parity matches f16 nax across codebooks, rates, shapes, and tile orders" {
    try mlx.requireGpu();
    if (!gemmNaxOn()) return error.SkipZigTest;
    const t = std.testing;
    const s = mlx.gpuStream();
    const was_dec = active_decode;
    defer setDecodeParams(was_dec);
    const was_simdmat = gemm_simdmat_force;
    defer gemm_simdmat_force = was_simdmat;
    gemm_simdmat_force = false;

    const spec1_w15_idx: u8 = blk: {
        for (codebook_tables.tables, 0..) |tb, i| {
            if (std.mem.eql(u8, tb.name, "spec1-w15")) break :blk @intCast(i);
        }
        return error.SkipZigTest;
    };

    const Case = struct { dec: exl3.Decode, rates: []const u32 };
    const cases = [_]Case{
        .{ .dec = .{ .codebook = .pair1, .window = .w16 }, .rates = &.{ 24, 32, 40, 48, 56, 64 } },
        .{ .dec = .{ .codebook = .spec1, .window = .w15, .table = spec1_w15_idx }, .rates = &.{ 24, 32, 40, 48, 64, 80, 96, 128 } },
        .{ .dec = exl3.Decode.tabled(.std1, .w16), .rates = &.{ 32, 64 } },
        .{ .dec = .{ .codebook = .alpha, .window = .w16 }, .rates = &.{32} },
        .{ .dec = .{ .codebook = .mcg, .window = .w16 }, .rates = &.{ 32, 48, 64 } },
        .{ .dec = .{ .codebook = .mul1, .window = .w16 }, .rates = &.{ 32, 48 } },
    };

    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0x18a7_57a9);
    const rnd = prng.random();

    const experts: usize = 4;
    for (cases) |c| {
        setDecodeParams(c.dec);
        for (c.rates) |n| {
            const shape = if (n == 48 or n == 96 or n == 128) [2]usize{ 384, 512 } else [2]usize{ 256, 256 };
            const it = shape[0] / 16;
            const ot = shape[1] / 16;
            const per = it * ot * n;
            const pack = try alloc.alloc(u16, experts * per);
            for (pack) |*v| v.* = @truncate(rnd.int(u32));
            const major = try alloc.alloc(u16, pack.len);
            for (0..experts) |e| @import("layout.zig").tileMajor(u16, major[e * per ..][0..per], pack[e * per ..][0..per], it, ot, n);

            const dims = [_]c_int{ @intCast(experts), @intCast(it), @intCast(ot), @intCast(n) };
            const tr_pack = mlx.mlx_array_new_data(pack.ptr, &dims, 4, .uint16);
            defer _ = mlx.mlx_array_free(tr_pack);
            const tr_major = mlx.mlx_array_new_data(major.ptr, &dims, 4, .uint16);
            defer _ = mlx.mlx_array_free(tr_major);

            const suh_h = try alloc.alloc(u16, experts * shape[0]);
            for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
            const suh = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(experts), @intCast(shape[0]) }, 2, .float16);
            defer _ = mlx.mlx_array_free(suh);

            // Cover single-row tail (<16), exact 16 boundary, >16 (multi-SG), and multi-window (>64).
            const row_counts: []const usize = if (n == 40 or n == 96) &.{ 1, 7, 16, 17, 25, 32, 45, 96 } else &.{ 16, 25 };
            for (row_counts) |rows| {
                const ids = try alloc.alloc(u32, rows);
                for (ids) |*v| v.* = rnd.uintLessThan(u32, @intCast(experts));
                std.mem.sort(u32, ids, {}, std.sort.asc(u32));
                const eids = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32);
                defer _ = mlx.mlx_array_free(eids);

                const xh = try alloc.alloc(u16, rows * shape[0]);
                for (xh) |*v| {
                    // Mix normal activation magnitudes (gaussian-like sum of uniforms).
                    const f = (rnd.float(f32) + rnd.float(f32) + rnd.float(f32) - 1.5) * 0.5;
                    v.* = exl3.f32ToF16Bits(f);
                }
                const x_raw = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(rows), @intCast(shape[0]) }, 2, .float16);
                defer _ = mlx.mlx_array_free(x_raw);

                const prep_f16 = try prepareIndexed(s, x_raw, suh, eids);
                defer _ = mlx.mlx_array_free(prep_f16);
                var prep_i8 = try prepareIndexedI8(s, x_raw, suh, eids);
                defer prep_i8.deinit();

                const tab_f16 = try gemmWindowTable(s, eids, @intCast(rows), 32, true);
                defer _ = mlx.mlx_array_free(tab_f16.starts);
                defer _ = mlx.mlx_array_free(tab_f16.nlives);
                const i8_win: c_int = if (rows > 32) GEMM_I8_WINDOW_MAX_ROWS else 32;
                const i8_aligned = (rows != 45);
                const tab_i8 = try gemmWindowTable(s, eids, @intCast(rows), i8_win, i8_aligned);
                defer _ = mlx.mlx_array_free(tab_i8.starts);
                defer _ = mlx.mlx_array_free(tab_i8.nlives);

                for ([_]TileOrder{ .pack, .tile_major }) |order| {
                    const tr = if (order == .pack) tr_pack else tr_major;
                    const want = try innerGemmSortedTableOrdered(s, prep_f16, tr, eids, 32, true, tab_f16, order);
                    defer _ = mlx.mlx_array_free(want);
                    const got = innerGemmSortedTableOrderedI8(s, prep_i8, tr, eids, i8_win, i8_aligned, tab_i8, order) catch |err| {
                        std.debug.print("ERR cb={s} n={d} rows={d} order={s}: {s}\n", .{ @tagName(c.dec.codebook), n, rows, @tagName(order), @errorName(err) });
                        return err;
                    };
                    defer _ = mlx.mlx_array_free(got);

                    var wf = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(wf);
                    var gf = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(gf);
                    try mlx.check(mlx.mlx_astype(&wf, want, .float32, s));
                    try mlx.check(mlx.mlx_astype(&gf, got, .float32, s));
                    try mlx.check(mlx.mlx_array_eval(wf));
                    try mlx.check(mlx.mlx_array_eval(gf));
                    const count = rows * shape[1];
                    const wp = (mlx.mlx_array_data_float32(wf) orelse return error.Unreadable)[0..count];
                    const gp = (mlx.mlx_array_data_float32(gf) orelse return error.Unreadable)[0..count];
                    var sum_sq_err: f64 = 0;
                    var sum_sq_ref: f64 = 0;
                    for (wp, gp) |wv, gv| {
                        try t.expect(std.math.isFinite(gv));
                        const d = @as(f64, gv) - @as(f64, wv);
                        sum_sq_err += d * d;
                        sum_sq_ref += @as(f64, wv) * @as(f64, wv);
                    }
                    const rel_rmse = @sqrt(sum_sq_err / @max(sum_sq_ref, 1e-12));
                    if (!(rel_rmse < 0.015)) {
                        std.debug.print("FAIL cb={s} n={d} rows={d} order={s} rel_rmse={d:.6} ref0={d:.4} got0={d:.4}\n", .{ @tagName(c.dec.codebook), n, rows, @tagName(order), rel_rmse, wp[0], gp[0] });
                    }
                    try t.expect(rel_rmse < 0.015);
                }
            }
        }
    }
}

test "exl3 i8 quantize & nax: bf16 tiny normal, subnormal, huge finite, and NaN/Inf groups" {
    try mlx.requireGpu();
    if (!gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.gpuStream();
    const prev_dec = active_decode;
    defer setDecodeParams(prev_dec);
    setDecodeParams(SPEC1_W15);
    try SPEC1_W15.requireTable();
    if (!int8NaxServes(SPEC1_W15, .{ .n = 64 }, 128)) return error.SkipZigTest;

    // 5 test rows x 128 cols in bfloat16:
    // 0: tiny normal (0x0081 ~ 1.185e-38)
    // 1: subnormal (0x0001 ~ 9.18e-41)
    // 2: huge finite (0x7D00 ~ 1.38e37, stays finite in prepareIndexedI8)
    // 3: NaN (0x7FC0)
    // 4: +Inf (0x7F80)
    const rows: usize = 5;
    const in_dim: usize = 128;
    const out_dim: usize = 128;
    const x_bf = try alloc.alloc(u16, rows * in_dim);
    defer alloc.free(x_bf);
    @memset(x_bf, 0);
    const row_vals = [rows]u16{ 0x0081, 0x0001, 0x7D00, 0x7FC0, 0x7F80 };
    for (0..rows) |r| {
        x_bf[r * in_dim] = row_vals[r];
        x_bf[r * in_dim + 1] = row_vals[r];
    }
    const x_raw = mlx.mlx_array_new_data(x_bf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x_raw);

    const suh_h = try alloc.alloc(u16, in_dim);
    defer alloc.free(suh_h);
    @memset(suh_h, exl3.f32ToF16Bits(1.0));
    const suh = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ 1, @intCast(in_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);

    const slot_ids = try alloc.alloc(u32, rows);
    defer alloc.free(slot_ids);
    @memset(slot_ids, 0);
    const slots = mlx.mlx_array_new_data(slot_ids.ptr, &[_]c_int{@intCast(rows)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(slots);

    var prep = try prepareIndexedI8(s, x_raw, suh, slots);
    defer prep.deinit();
    try mlx.check(mlx.mlx_array_eval(prep.q));
    try mlx.check(mlx.mlx_array_eval(prep.scales));

    const q_raw: [*]const i8 = @ptrCast(mlx.mlx_array_data_uint8(prep.q) orelse return error.Unreadable);
    const q_host = q_raw[0 .. rows * in_dim];
    const s_host = (mlx.mlx_array_data_float32(prep.scales) orelse return error.Unreadable)[0..rows];
    // Tiny normal (0) and subnormal (1) must be rescued (negative scale flag, non-zero i8 codes, finite).
    for (0..2) |r| {
        try t.expect(std.math.isFinite(s_host[r]));
        try t.expect(s_host[r] < 0.0);
        var nz: usize = 0;
        for (q_host[r * in_dim .. (r + 1) * in_dim]) |qv| {
            try t.expect(qv >= -127 and qv <= 127);
            if (qv != 0) nz += 1;
        }
        try t.expect(nz > 0);
    }
    // Huge finite (2) must stay finite and clamped.
    try t.expect(std.math.isFinite(s_host[2]));
    try t.expect(s_host[2] > 0.0);
    for (q_host[2 * in_dim .. 3 * in_dim]) |qv| try t.expect(qv >= -127 and qv <= 127);
    // NaN (3) and +Inf (4) must yield non-finite scales and clamped zeros.
    for (3..5) |r| {
        try t.expect(!std.math.isFinite(s_host[r]));
        for (q_host[r * in_dim .. (r + 1) * in_dim]) |qv| try t.expectEqual(@as(i8, 0), qv);
    }

    // Run through innerDenseNaxI8 with non-zero weights: tiny/subnormal rows must stay finite; NaN/Inf rows must be NaN.
    var prng = std.Random.DefaultPrng.init(0x9191);
    const rnd = prng.random();
    const tr_h = try alloc.alloc(u16, (in_dim / 16) * (out_dim / 16) * 64);
    defer alloc.free(tr_h);
    for (tr_h) |*v| v.* = rnd.int(u16);
    const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), 64 }, 4, .uint16);
    defer _ = mlx.mlx_array_free(trellis);

    // Replace huge row 2 with a FP16-representable finite value (0x4100 = 8.0) before running innerDenseNaxI8.
    x_bf[2 * in_dim] = 0x4100;
    x_bf[2 * in_dim + 1] = 0x4100;
    const x_nax = mlx.mlx_array_new_data(x_bf.ptr, &[_]c_int{ @intCast(rows), @intCast(in_dim) }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(x_nax);
    var prep_nax = try prepareIndexedI8(s, x_nax, suh, slots);
    defer prep_nax.deinit();
    const inner = try innerDenseNaxI8(s, prep_nax, trellis);
    defer _ = mlx.mlx_array_free(inner);
    var inner_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(inner_f);
    try mlx.check(mlx.mlx_astype(&inner_f, inner, .float32, s));
    try mlx.check(mlx.mlx_array_eval(inner_f));
    const y_host = (mlx.mlx_array_data_float32(inner_f) orelse return error.Unreadable)[0 .. rows * out_dim];
    for (0..3) |r| {
        for (y_host[r * out_dim .. (r + 1) * out_dim]) |yv| try t.expect(std.math.isFinite(yv));
    }
    for (3..5) |r| {
        for (y_host[r * out_dim .. (r + 1) * out_dim]) |yv| try t.expect(std.math.isNan(yv));
    }
}

test "exl3 dense i8 nax: batched groups > 1 matches fp16 sorted reference across tail and multi-tile rows" {
    try mlx.requireGpu();
    if (!gemmNaxAvailable()) return error.SkipZigTest;
    const t = std.testing;
    const alloc = t.allocator;
    const s = mlx.gpuStream();
    const prev_dec = active_decode;
    defer setDecodeParams(prev_dec);
    setDecodeParams(SPEC1_W15);
    try SPEC1_W15.requireTable();
    const groups: usize = 4;
    const in_dim: usize = 256;
    const out_dim: usize = 256;
    const rate_n: u32 = 64;
    if (!int8NaxServes(SPEC1_W15, .{ .n = rate_n }, @intCast(out_dim))) return error.SkipZigTest;

    var prng = std.Random.DefaultPrng.init(0x70a8_1234);
    const rnd = prng.random();
    const it = in_dim / 16;
    const ot = out_dim / 16;
    const tr_h = try alloc.alloc(u16, groups * it * ot * rate_n);
    defer alloc.free(tr_h);
    for (tr_h) |*v| v.* = rnd.int(u16);
    const trellis = mlx.mlx_array_new_data(tr_h.ptr, &[_]c_int{ @intCast(groups), @intCast(it), @intCast(ot), @intCast(rate_n) }, 4, .uint16);
    defer _ = mlx.mlx_array_free(trellis);

    const suh_h = try alloc.alloc(u16, groups * in_dim);
    defer alloc.free(suh_h);
    for (suh_h) |*v| v.* = if ((rnd.int(u8) & 1) == 0) exl3.f32ToF16Bits(1.0) else exl3.f32ToF16Bits(-1.0);
    const suh = mlx.mlx_array_new_data(suh_h.ptr, &[_]c_int{ @intCast(groups), @intCast(in_dim) }, 2, .float16);
    defer _ = mlx.mlx_array_free(suh);

    for ([_]usize{ 17, 145 }) |rows_per_grp| {
        const total_rows = groups * rows_per_grp;
        const ids = try alloc.alloc(u32, total_rows);
        defer alloc.free(ids);
        for (0..groups) |g| @memset(ids[g * rows_per_grp .. (g + 1) * rows_per_grp], @intCast(g));
        const eids = mlx.mlx_array_new_data(ids.ptr, &[_]c_int{@intCast(total_rows)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(eids);

        const xh = try alloc.alloc(u16, total_rows * in_dim);
        defer alloc.free(xh);
        for (xh) |*v| v.* = exl3.f32ToF16Bits((rnd.float(f32) + rnd.float(f32) - 1.0) * 0.5);
        const x_raw = mlx.mlx_array_new_data(xh.ptr, &[_]c_int{ @intCast(total_rows), @intCast(in_dim) }, 2, .float16);
        defer _ = mlx.mlx_array_free(x_raw);

        const prep_f16 = try prepareIndexed(s, x_raw, suh, eids);
        defer _ = mlx.mlx_array_free(prep_f16);
        const tab = try gemmWindowTable(s, eids, @intCast(total_rows), 32, true);
        defer _ = mlx.mlx_array_free(tab.starts);
        defer _ = mlx.mlx_array_free(tab.nlives);
        const want = try innerGemmSortedTable(s, prep_f16, trellis, eids, 32, true, tab);
        defer _ = mlx.mlx_array_free(want);

        var prep_i8 = try prepareIndexedI8(s, x_raw, suh, eids);
        defer prep_i8.deinit();
        const got = try innerDenseNaxI8(s, prep_i8, trellis);
        defer _ = mlx.mlx_array_free(got);

        var wf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wf);
        var gf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gf);
        try mlx.check(mlx.mlx_astype(&wf, want, .float32, s));
        try mlx.check(mlx.mlx_astype(&gf, got, .float32, s));
        try mlx.check(mlx.mlx_array_eval(wf));
        try mlx.check(mlx.mlx_array_eval(gf));
        const count = total_rows * out_dim;
        const wp = (mlx.mlx_array_data_float32(wf) orelse return error.Unreadable)[0..count];
        const gp = (mlx.mlx_array_data_float32(gf) orelse return error.Unreadable)[0..count];
        var se: f64 = 0;
        var sr: f64 = 0;
        for (wp, gp) |wv, gv| {
            try t.expect(std.math.isFinite(gv));
            const d = @as(f64, gv) - @as(f64, wv);
            se += d * d;
            sr += @as(f64, wv) * @as(f64, wv);
        }
        try t.expect(@sqrt(se / @max(sr, 1e-12)) < 0.015);
    }
}
