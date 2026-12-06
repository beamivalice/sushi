//! Joined-row MLA decode helpers and custom Metal kernels for DeepSeek-V4.1:
//! - Zero-copy strided-destination `attnDecodeSpan` (SIMD + NAX, single-split + split-K merge,
//!   unpacked + packed FP4) writing each segment directly into a shared `[og, total_rows, H/og*D]`
//!   (or `[total_rows, H, D]`) buffer via `bindOutDisjoint`, eliminating per-layer `concat` copies
//!   and inter-segment output barriers.
//! - Batched in-place KV window ring writer (`kvRowRingBatchInPlace`) collapsing up to 8 requests'
//!   `kvRowRingInPlace` launches into a single Cooler `launchInPlace` dispatch with full per-ring
//!   CoW/alias/dependency tracking.
//!
//! Leaf helper below `dsv41_mla.zig`: imports only `dsv41_kernels.zig`, `dsv41_qat.zig`,
//! `dsv41_scope.zig`, `metal_def.zig`, `nax_gate.zig`, and `mlx.zig`.
const std = @import("std");
const mlx = @import("../mlx.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const kernels = @import("dsv41_kernels.zig");
const nax_gate = @import("../nax_gate.zig");
const metal_def = @import("../metal_def.zig");

const A = sc_mod.A;
const Scope = sc_mod.Scope;
const dim = sc_mod.dim;
const ci = sc_mod.ci;

const Tmpl = metal_def.Tmpl;
const TDtype = metal_def.TDtype;
const OutSpec = metal_def.OutSpec;
const Def = metal_def.Def;
const Grid = metal_def.Grid;

/// Maximum distinct request window rings written by one `dsv41_kv_row_ring_ip_batch` dispatch.
/// 6 inputs + 8 ring outputs = 14 Metal buffer slots (well below `metal.max_buffer_slots = 31`
/// and `kernel.max_outputs = 12`).
pub const KV_RING_BATCH_MAX: usize = 8;

/// Replaces a unique substring in a comptime Metal source string, failing compilation if the
/// needle moves or matches more than once so span/batch kernels stay bit-identical to upstream.
fn replaceExact(comptime haystack: [:0]const u8, comptime needle: []const u8, comptime replacement: []const u8) [:0]const u8 {
    @setEvalBranchQuota(200_000);
    const idx = std.mem.indexOf(u8, haystack, needle) orelse @compileError("dsv41_mla_joined: needle not found in Metal source");
    if (std.mem.indexOfPos(u8, haystack, idx + needle.len, needle) != null) @compileError("dsv41_mla_joined: needle matched more than once in Metal source");
    return haystack[0..idx] ++ replacement ++ haystack[idx + needle.len ..];
}

// ── strided-destination decode attention kernels ─────────────────────────
// `meta = {p0, total_rows, K, window, cap, nc, ratio, row_off}` (8 int32s):
// `meta[1]` is the destination plane's `total_rows` and `meta[7]` is this segment's starting row
// offset `row_off`, so every segment writes its disjoint `[row_off, row_off + L)` slice directly
// into `[OG, total_rows, H/OG * D]` (or `[total_rows, H, D]` when `OG == 0`).

pub const ATTN_DEC_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_SOURCE,
    "out[dsv41_head_at(i, h, H, meta[1], OG) * D + d] = ov;",
    "out[dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + d] = ov;",
);

pub const ATTN_DEC_PACKED_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_PACKED_SOURCE,
    "out[dsv41_head_at(i, h, H, meta[1], OG) * D + d] = ov;",
    "out[dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + d] = ov;",
);

pub const ATTN_MERGE_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_MERGE_SOURCE,
    "*(device metal::vec<OT, 2>*)(out + dsv41_head_at(i, h, H, meta[1], OG) * D + c0) = metal::vec<OT, 2>(OT(v0), OT(v1));",
    "*(device metal::vec<OT, 2>*)(out + dsv41_head_at(meta[7] + i, h, H, meta[1], OG) * D + c0) = metal::vec<OT, 2>(OT(v0), OT(v1));",
);

pub const ATTN_DEC_NAX_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_NAX_SOURCE,
    "device OT* dst_head = out + dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;",
    "device OT* dst_head = out + dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + cc0;",
);

pub const ATTN_DEC_NAX_PACKED_SPAN_SOURCE: [:0]const u8 = replaceExact(
    kernels.ATTN_DEC_NAX_PACKED_SOURCE,
    "device OT* dst_head = out + dsv41_head_at(l, head, H, meta[1], OG) * D + d0 + cc0;",
    "device OT* dst_head = out + dsv41_head_at(meta[7] + l, head, H, meta[1], OG) * D + d0 + cc0;",
);

/// Multi-segment in-place KV window ring writer: writes all `L` rows across up to 8 distinct request
/// window rings (`r0..r7`) in one `launchInPlace` dispatch. `meta` holds `[seg_0, cap_0, seg_1, cap_1, ...]`
/// (`2 * L` int32s), where `seg_l` is in `0..n-1` (`n <= 8`) and `cap_l` is that ring's row capacity.
pub const KV_ROW_RING_IP_BATCH_SOURCE: [:0]const u8 = replaceExact(kernels.KV_ROW_RING_IP_SOURCE,
    \\const int cap = meta[0];
    \\threadgroup float local_sums[32], inv_s[1];
    \\const device T* x = kx;
    \\device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;
,
    \\const int seg = meta[l * 2];
    \\const int cap = meta[l * 2 + 1];
    \\threadgroup float local_sums[32], inv_s[1];
    \\const device T* x = kx;
    \\device T* rout = r0;
    \\switch (seg) {
    \\  case 1: rout = r1; break;
    \\  case 2: rout = r2; break;
    \\  case 3: rout = r3; break;
    \\  case 4: rout = r4; break;
    \\  case 5: rout = r5; break;
    \\  case 6: rout = r6; break;
    \\  case 7: rout = r7; break;
    \\  default: break;
    \\}
    \\device T* out = rout + ptrdiff_t(int(pos[l]) % cap - l) * D;
);

// Split-K phase 1 defs reuse the existing precompiled `dsv41_attn_split*` entries in `sushi.metallib`.
var attn_split_def = Def{ .name = "dsv41_attn_split", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_SOURCE };
var attn_split_packed_def = Def{ .name = "dsv41_attn_split_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_PACKED_SOURCE, .header = qat_mod.PACK_HEADER };
var attn_split_nax_def = Def{ .name = "dsv41_attn_split_nax", .ins = &.{ "q", "ring", "comp", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_NAX_SOURCE, .header = kernels.ATTN_NAX_HEADER };
var attn_split_nax_packed_def = Def{ .name = "dsv41_attn_split_nax_packed", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "meta", "scal" }, .outs = &.{ "pacc", "pm", "pl" }, .source = kernels.ATTN_SPLIT_NAX_PACKED_SOURCE, .header = kernels.ATTN_NAX_HEADER ++ "\n" ++ kernels.ATTN_NAX_FP4_PACK_HEADER };

// Strided-destination output defs registered in `src/dsv41/metallib.zig`.
var attn_dec_span_def = Def{ .name = "dsv41_attn_decode_span", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_SPAN_SOURCE, .header = kernels.HEADS_HEADER };
var attn_dec_packed_span_def = Def{ .name = "dsv41_attn_decode_packed_span", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_PACKED_SPAN_SOURCE, .header = kernels.HEADS_HEADER ++ "\n" ++ qat_mod.PACK_HEADER };
var attn_merge_span_def = Def{ .name = "dsv41_attn_merge_span", .ins = &.{ "pacc", "pm", "pl", "sink", "meta", "freqs" }, .outs = &.{"out"}, .source = ATTN_MERGE_SPAN_SOURCE, .header = kernels.HEADS_HEADER };
var attn_dec_nax_span_def = Def{ .name = "dsv41_attn_dec_nax_span", .ins = &.{ "q", "ring", "comp", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_NAX_SPAN_SOURCE, .header = kernels.ATTN_DEC_NAX_EPI_HEADER };
var attn_dec_nax_packed_span_def = Def{ .name = "dsv41_attn_dec_nax_packed_span", .ins = &.{ "q", "ring", "ccodes", "cscales", "topk", "sink", "meta", "scal", "freqs" }, .outs = &.{"out"}, .source = ATTN_DEC_NAX_PACKED_SPAN_SOURCE, .header = kernels.ATTN_DEC_NAX_EPI_HEADER ++ "\n" ++ kernels.ATTN_NAX_FP4_PACK_HEADER };

var kv_row_ring_ip_batch_def = Def{
    .name = "dsv41_kv_row_ring_ip_batch",
    .ins = &.{ "kx", "w", "freqs", "pos", "eps", "meta" },
    .outs = &.{ "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7" },
    .source = KV_ROW_RING_IP_BATCH_SOURCE,
    .header = qat_mod.QAT_HEADER,
};

const attn_dec_nsg = 8;

fn keepAll(sc: *Scope, xs: []A) !void {
    for (xs, 0..) |x, i| {
        _ = sc.keep(x) catch |e| {
            for (xs[i + 1 ..]) |rest| _ = mlx.mlx_array_free(rest);
            return e;
        };
    }
}

fn launch(sc: *Scope, def: *Def, inputs: []const A, outs: []const OutSpec, grid: Grid, tg: Grid, ints: []const Tmpl, dts: []const TDtype, result: []A) !void {
    try metal_def.launch(sc.s, def, inputs, outs, grid, tg, ints, dts, result);
    try keepAll(sc, result);
}

fn f32Const(sc: *Scope, vals: []const f32) !A {
    return sc.floats(vals, &.{ci(vals.len)});
}

/// Destination descriptor for zero-copy strided `attnDecodeSpan` writes across joined segments.
/// `into` is `none` on the very first sub-launch (allocating `[og, rows, H/og*D]` or `[rows, H, D]`
/// via `launchDisjoint`), and the shared output array on every subsequent segment/sub-launch
/// (`launchInto`, bound `bindOutDisjoint` so all segments run concurrently with zero `concat`).
pub const SpanDst = struct {
    into: A,
    first: usize,
    rows: usize,
};

/// Single-stream verify row ceiling (`slot_row_cap = 6`): at or below this total row count,
/// split-K stays 100% identical to solo `kernels.attnDecode` (zero `1x` single-stream regression).
pub const SOLO_SPLIT_ROWS_MAX: usize = 6;
/// Target concurrent threadgroups across all joined segments (saturates 64-core Apple Silicon GPUs
/// without over-splitting and writing redundant `f32` `pacc` partials).
pub const TARGET_CONCURRENT_TGS: usize = 64;
/// Very-long KV threshold (`>= 16k` attended keys/row) where high-concurrency joined batches retain
/// 2-way split-K to halve per-threadgroup sequential scan latency.
pub const LONG_KV_SPLIT_MIN_LEN: usize = 16_384;

/// Concurrency-aware effective split-K count for a joined MLA decode row attending `k_len` keys
/// within a joined batch of `total_rows` active rows and `heads` query heads.
/// - At `total_rows <= 6` (`1x` single-stream / small batches): 100% identical to solo
///   `kernels.attnDecode` (`eff_splits = 8..16` on NAX `H=64`, `attnSplits` on SIMD).
/// - At higher concurrency (`total_rows > 6`): caps split-K to `ceil(64 / (total_rows * tgs_per_row))`
///   with a floor of `2` only at very long KV (`k_len >= 16384`), eliminating `pacc` partial
///   write+read traffic and `attn_merge_span` dispatches when active rows already saturate the GPU.
pub fn effectiveSplits(k_len: usize, total_rows: usize, heads: usize, use_nax: bool) usize {
    const raw: usize = if (use_nax) kernels.attnNaxSplits(k_len) else kernels.attnSplits(k_len);
    if (raw <= 1) return 1;
    const tgs_per_row: usize = if (use_nax) @max(@as(usize, 1), heads / 16) else @max(@as(usize, 1), heads);
    if (total_rows <= SOLO_SPLIT_ROWS_MAX) {
        return if (use_nax)
            @max(raw, @min(@as(usize, 16), (@as(usize, 32) + tgs_per_row - 1) / tgs_per_row))
        else
            raw;
    }
    const active_tgs = total_rows *| tgs_per_row;
    const occ_cap: usize = if (active_tgs >= TARGET_CONCURRENT_TGS)
        1
    else
        (TARGET_CONCURRENT_TGS + active_tgs - 1) / active_tgs;
    const long_kv_cap: usize = if (k_len >= LONG_KV_SPLIT_MIN_LEN) 2 else 1;
    return @min(raw, @max(occ_cap, long_kv_cap));
}

fn rowSplits(a: kernels.DecodeArgs, K: usize, r: usize, total_rows: usize, heads: usize, use_nax: bool) usize {
    const k_len = a.window + if (a.ratio > 0) @min(K, (a.p0 + r + 1) / a.ratio) else K;
    return effectiveSplits(k_len, total_rows, heads, use_nax);
}

/// `kernels.attnDecode` writing directly into rows `[dst.first, dst.first + L)` of a shared
/// `[og, dst.rows, H/og * D]` (when `a.groups > 0`) or `[dst.rows, H, D]` output tensor on the
/// Cooler engine stream. Handles intra-segment split-count boundaries without dropping `og` or
/// running an intermediate `concat`.
pub fn attnDecodeSpan(sc: *Scope, a: kernels.DecodeArgs, dst: SpanDst) !A {
    if (!mlx.engine.isStream(sc.s)) return error.TensorUnsupported;
    if (a.mixes != null) return error.TensorUnsupported;
    const L = dim(a.q, 0);
    if (L == 0 or dst.rows == 0 or dst.first > dst.rows or L > dst.rows - dst.first) return error.TensorShape;
    const H = dim(a.q, 1);
    const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
    const packed_comp = K > 0 and a.comp_scales.ctx != null;
    const use_nax = a.nax and kernels.attnDecodeNaxFits(H, dim(a.q, 2), mlx.mlx_array_dtype(a.q), mlx.mlx_array_dtype(a.ring), packed_comp, a.pack_group);

    var cur_into = dst.into;
    var r0: usize = 0;
    while (r0 < L) {
        const s0 = rowSplits(a, K, r0, dst.rows, H, use_nax);
        var r1 = r0 + 1;
        while (r1 < L and rowSplits(a, K, r1, dst.rows, H, use_nax) == s0 and !(a.apart and a.ratio > 0 and K > 0 and r1 == 1)) r1 += 1;
        var g = a;
        if (r0 > 0 or r1 < L) {
            g.q = try sc.slice(a.q, 0, r0, r1);
            if (K > 0) g.topk = try sc.slice(a.topk, 0, r0, r1);
            g.p0 = a.p0 + r0;
        }
        const out = try attnDecodeSpanSplit(sc, g, s0, .{ .into = cur_into, .first = dst.first + r0, .rows = dst.rows });
        if (cur_into.ctx == null) cur_into = out;
        r0 = r1;
    }
    if (a.groups > 0) if (a.grouped) |g| {
        g.* = true;
    };
    return cur_into;
}

fn attnDecodeSpanSplit(sc: *Scope, a: kernels.DecodeArgs, splits: usize, dst: SpanDst) !A {
    const L = dim(a.q, 0);
    const H = dim(a.q, 1);
    const D = dim(a.q, 2);
    const K = if (a.topk.ctx != null) dim(a.topk, 1) else 0;
    const kt = mlx.mlx_array_dtype(a.ring);
    const packed_comp = K > 0 and a.comp_scales.ctx != null;
    if (!kernels.attnDecodeFits(D)) return error.TensorShape;
    if (a.rd > D or a.rd % 2 != 0) return error.TensorShape;
    if (packed_comp and !kernels.attnDecodePackedFits(D, a.pack_group)) return error.TensorShape;
    const og = a.groups;
    if (og > 0 and H % og != 0) return error.TensorShape;
    const nc: usize = if (K == 0) 0 else if (packed_comp and a.comp_n > 0) a.comp_n else dim(a.comp, 0);
    const meta_v = [_]i32{ ci(a.p0), ci(dst.rows), ci(K), ci(a.window), ci(dim(a.ring, 0)), ci(nc), ci(a.ratio), ci(dst.first) };
    const meta = try sc.ints(&meta_v, &.{meta_v.len});
    const scal = try f32Const(sc, &.{a.scale});
    const comp = if (K > 0 and !packed_comp) try sc.astype(a.comp, kt) else a.ring;
    const ids = if (K > 0) try sc.astype(a.topk, .int32) else meta;
    const freqs = if (a.rd > 0) a.freqs else try sc.zeros(&.{1}, .float32);
    const out_shape: [3]c_int = if (og > 0) .{ ci(og), ci(dst.rows), ci(H / og * D) } else .{ ci(dst.rows), ci(H), ci(D) };
    const out_spec = [_]OutSpec{.{ .shape = &out_shape, .dt = a.out_dt, .into = dst.into }};

    if (a.nax and kernels.attnDecodeNaxFits(H, D, mlx.mlx_array_dtype(a.q), kt, packed_comp, a.pack_group)) {
        return attnDecodeNaxSpanSplit(sc, a, splits, L, H, D, kt, packed_comp, comp, ids, meta, scal, freqs, og, &out_spec);
    }

    const grid: Grid = .{ H * attn_dec_nsg * 32, L, splits };
    const tg: Grid = .{ attn_dec_nsg * 32, 1, 1 };
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "NSG", .v = attn_dec_nsg } };
    const pack_tm = [_]Tmpl{ .{ .name = "G", .v = ci(a.pack_group) }, .{ .name = "MODE", .v = qat_mod.packMode(a.pack_mode) } };
    if (splits == 1) {
        const tm = common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) } };
        const dts: []const TDtype = &.{ .{ .name = "KT", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        var o: [1]A = undefined;
        if (packed_comp) {
            try launch(sc, &attn_dec_packed_span_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, &out_spec, grid, tg, &(tm ++ pack_tm), dts, &o);
        } else {
            try launch(sc, &attn_dec_span_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, &out_spec, grid, tg, &tm, dts, &o);
        }
        return o[0];
    }
    const part_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(H), ci(splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(splits) }, .dt = .float32 },
    };
    var parts: [3]A = undefined;
    if (packed_comp) {
        try launch(sc, &attn_split_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal }, &part_outs, grid, tg, &(common ++ pack_tm), &.{.{ .name = "KT", .dt = kt }}, &parts);
    } else {
        try launch(sc, &attn_split_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal }, &part_outs, grid, tg, &common, &.{.{ .name = "KT", .dt = kt }}, &parts);
    }
    var o: [1]A = undefined;
    const merge_tg = (D / 2 + 31) / 32 * 32;
    try launch(sc, &attn_merge_span_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, &out_spec, .{ merge_tg, H, L }, .{ merge_tg, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

fn attnDecodeNaxSpanSplit(
    sc: *Scope,
    a: kernels.DecodeArgs,
    splits: usize,
    L: usize,
    H: usize,
    D: usize,
    kt: mlx.mlx_dtype,
    packed_comp: bool,
    comp: A,
    ids: A,
    meta: A,
    scal: A,
    freqs: A,
    og: usize,
    out_spec: []const OutSpec,
) !A {
    const hb: usize = 16;
    const nsg: usize = 8;
    const tile_k: usize = 16;
    if (D == 0 or D % (nsg * 32) != 0 or D > 512 or H == 0 or H % hb != 0) return error.TensorShape;
    const head_blocks = H / hb;
    const eff_splits: usize = @max(@as(usize, 1), splits);
    const grid: Grid = .{ head_blocks * nsg * 32, L, eff_splits };
    const tg: Grid = .{ nsg * 32, 1, 1 };
    const common = [_]Tmpl{ .{ .name = "D", .v = ci(D) }, .{ .name = "HB", .v = ci(hb) }, .{ .name = "NSG", .v = ci(nsg) }, .{ .name = "KT", .v = ci(tile_k) } };
    const pack_tm = [_]Tmpl{ .{ .name = "G", .v = ci(a.pack_group) }, .{ .name = "MODE", .v = qat_mod.packMode(a.pack_mode) } };
    if (eff_splits == 1) {
        const tm = common ++ [_]Tmpl{ .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) } };
        const dts: []const TDtype = &.{ .{ .name = "T", .dt = kt }, .{ .name = "OT", .dt = a.out_dt } };
        var o: [1]A = undefined;
        if (packed_comp) {
            try launch(sc, &attn_dec_nax_packed_span_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, a.sink, meta, scal, freqs }, out_spec, grid, tg, &(tm ++ pack_tm), dts, &o);
        } else {
            try launch(sc, &attn_dec_nax_span_def, &.{ a.q, a.ring, comp, ids, a.sink, meta, scal, freqs }, out_spec, grid, tg, &tm, dts, &o);
        }
        return o[0];
    }
    const part_outs = [_]OutSpec{
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits), ci(D) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
        .{ .shape = &.{ ci(L), ci(H), ci(eff_splits) }, .dt = .float32 },
    };
    var parts: [3]A = undefined;
    if (packed_comp) {
        try launch(sc, &attn_split_nax_packed_def, &.{ a.q, a.ring, a.comp, a.comp_scales, ids, meta, scal }, &part_outs, grid, tg, &(common ++ pack_tm), &.{.{ .name = "T", .dt = kt }}, &parts);
    } else {
        try launch(sc, &attn_split_nax_def, &.{ a.q, a.ring, comp, ids, meta, scal }, &part_outs, grid, tg, &common, &.{.{ .name = "T", .dt = kt }}, &parts);
    }
    var o: [1]A = undefined;
    const merge_tg = (D / 2 + 31) / 32 * 32;
    try launch(sc, &attn_merge_span_def, &.{ parts[0], parts[1], parts[2], a.sink, meta, freqs }, out_spec, .{ merge_tg, H, L }, .{ merge_tg, 1, 1 }, &.{
        .{ .name = "D", .v = ci(D) }, .{ .name = "RD", .v = ci(a.rd) }, .{ .name = "QAT", .v = @intFromBool(a.qat_fp8) }, .{ .name = "OG", .v = ci(og) },
    }, &.{.{ .name = "OT", .dt = a.out_dt }}, &o);
    return o[0];
}

// ── batched in-place KV ring writer ──────────────────────────────────────

/// Per-segment target for `kvRowRingBatchInPlace`.
pub const RingTarget = struct {
    ring: A,
    cap: usize,
    row: usize,
    rows: usize,
};

/// Writes `kvRow(kv)` directly into up to `KV_RING_BATCH_MAX` (8) distinct request window rings
/// in a single `launchInPlace` dispatch (chunks into ceil(n / 8) dispatches if `n > 8`).
/// Returns false when off the engine stream, any target is ineligible or aliased, or `targets.len < 2`,
/// allowing the caller to fall back cleanly to per-segment `kvRowRingInPlace`.
pub fn kvRowRingBatchInPlace(
    sc: *Scope,
    kv: A,
    w: A,
    freqs: A,
    pos: A,
    rd: usize,
    eps: f32,
    qat: bool,
    targets: []const RingTarget,
) !bool {
    if (!mlx.engine.isStream(sc.s)) return false;
    if (kv.ctx == null or w.ctx == null or freqs.ctx == null or pos.ctx == null) return false;
    if (targets.len < 2) return false;
    const kv_sh = mlx.getShape(kv);
    const pos_sh = mlx.getShape(pos);
    if (kv_sh.len != 2 or pos_sh.len != 1) return false;
    const L = dim(kv, 0);
    const D = dim(kv, 1);
    if (L == 0 or dim(pos, 0) != L or mlx.mlx_array_dtype(pos) != .int32) return false;
    if (!kernels.kvRowFits(D) or D % 8 != 0 or rd > D or rd % 2 != 0) return false;
    const dt = mlx.mlx_array_dtype(kv);
    if (mlx.mlx_array_dtype(w) != dt) return false;

    // Validate every target upfront before issuing any write so a partial failure never leaves
    // some rings updated while returning false, and verify exact disjoint coverage of `0..L`.
    const covered = try sc.a.alloc(bool, L);
    defer sc.a.free(covered);
    @memset(covered, false);
    var total_rows: usize = 0;
    for (targets, 0..) |t, i| {
        if (t.cap == 0 or t.rows == 0 or t.rows > t.cap) return false;
        if (t.row > L or t.rows > L - t.row) return false;
        if (!mlx.engine.isOurs(t.ring) or mlx.mlx_array_dtype(t.ring) != dt) return false;
        const rsh = mlx.getShape(t.ring);
        if (rsh.len != 2 or @as(usize, @intCast(rsh[0])) != t.cap or @as(usize, @intCast(rsh[1])) != D) return false;
        // Require distinct ring handles across the entire batch (no two segments targeting the same State).
        for (targets[0..i]) |prev| if (prev.ring.ctx == t.ring.ctx) return false;
        for (t.row..t.row + t.rows) |r| {
            if (covered[r]) return false;
            covered[r] = true;
        }
        total_rows += t.rows;
    }
    if (total_rows != L) return false;

    // For multi-chunk batches (`targets.len > 8`), require contiguous increasing segment row slices
    // so each chunk slices `kv` and `pos` cleanly.
    if (targets.len > KV_RING_BATCH_MAX) {
        var cursor: usize = 0;
        for (targets) |t| {
            if (t.row != cursor) return false;
            cursor += t.rows;
        }
    }

    const eps_a = try f32Const(sc, &.{eps});
    const tg = ((D + 3) / 4 + 31) / 32 * 32;
    const tm = [_]Tmpl{
        .{ .name = "RD", .v = ci(rd) },
        .{ .name = "D", .v = ci(D) },
        .{ .name = "QAT", .v = @intFromBool(qat) },
    };
    const dts = [_]TDtype{.{ .name = "T", .dt = dt }};

    var seg0: usize = 0;
    while (seg0 < targets.len) {
        const rem = targets.len - seg0;
        if (rem == 1) {
            // Tail single segment when `targets.len == 9, 17, ...`: reuse standard single-ring kernel.
            const t = targets[seg0];
            const kv_sub = try sc.slice(kv, 0, t.row, t.row + t.rows);
            const pos_sub = try sc.slice(pos, 0, t.row, t.row + t.rows);
            if (!try kernels.kvRowRingInPlace(sc, kv_sub, w, freqs, pos_sub, rd, eps, qat, t.ring, t.cap)) {
                return error.TensorUnsupported;
            }
            break;
        }
        const b = @min(KV_RING_BATCH_MAX, rem);
        const batch = targets[seg0 .. seg0 + b];
        const whole = (seg0 == 0 and b == targets.len);
        const row_base: usize = if (whole) 0 else batch[0].row;
        var chunk_rows: usize = 0;
        for (batch) |t| chunk_rows += t.rows;

        const kv_chunk = if (whole) kv else try sc.slice(kv, 0, row_base, row_base + chunk_rows);
        const pos_chunk = if (whole) pos else try sc.slice(pos, 0, row_base, row_base + chunk_rows);

        const meta_host = try sc.a.alloc(i32, chunk_rows * 2);
        defer sc.a.free(meta_host);
        @memset(meta_host, 0);
        for (batch, 0..) |t, bi| {
            const rel0 = t.row - row_base;
            for (0..t.rows) |r| {
                meta_host[(rel0 + r) * 2] = @intCast(bi);
                meta_host[(rel0 + r) * 2 + 1] = ci(t.cap);
            }
        }
        const meta = try sc.ints(meta_host, &.{ci(meta_host.len)});

        // Pad unused ring output slots `b..7` with `batch[0].ring` (never indexed by the kernel since
        // `seg < b`). Because `batch[0].ring` is the same Cooler `*Tensor` handle, `launchInPlace`'s
        // sole/CoW check and `bindOut` hash-set insertions remain idempotent and one single PSO serves
        // all `b ∈ 2..8` with zero D97 late pipelines.
        var dsts: [KV_RING_BATCH_MAX]A = undefined;
        var shapes: [KV_RING_BATCH_MAX][2]c_int = undefined;
        var outs: [KV_RING_BATCH_MAX]OutSpec = undefined;
        for (0..KV_RING_BATCH_MAX) |slot| {
            const src = if (slot < b) batch[slot] else batch[0];
            dsts[slot] = src.ring;
            shapes[slot] = .{ ci(src.cap), ci(D) };
            outs[slot] = .{ .shape = &shapes[slot], .dt = dt };
        }
        if (!try metal_def.launchInPlace(sc.s, &kv_row_ring_ip_batch_def, &.{ kv_chunk, w, freqs, pos_chunk, eps_a, meta }, &outs, .{ tg, chunk_rows, 1 }, .{ tg, 1, 1 }, &tm, &dts, &dsts)) {
            return if (seg0 == 0) false else error.TensorUnsupported;
        }
        seg0 += b;
    }
    return true;
}

/// Geometry and dtype specification for prewarming every `dsv41_mla_joined` Metal PSO before `core.seal()`.
pub const WarmSpec = struct {
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    o_groups: usize,
    act: mlx.mlx_dtype,
    sink_dt: mlx.mlx_dtype,
    qat_on: bool,
    attn_nax: bool,
};

/// Precompiles the joined MLA span & batched-ring Metal pipelines for `spec` before `core.seal()`:
/// - single-split (`splits == 1`: `dsv41_attn_dec_nax_span` or `dsv41_attn_decode_span`),
/// - split-K (`splits == 2`: `dsv41_attn_split[_nax]` + `dsv41_attn_merge_span`), and
/// - `dsv41_kv_row_ring_ip_batch`.
/// Covers `--no-dspark`, `p.joined == 2`, off-plan wide runs, `--loop` short windows, and `--adaptive-tp` `o_groups`.
pub fn warmSpanPipelines(gpa: std.mem.Allocator, s: mlx.mlx_stream, spec: WarmSpec) !void {
    if (!mlx.engine.isStream(s)) return;
    const H = spec.heads;
    const D = spec.head_dim;
    const rd = spec.rope_dim;
    if (H == 0 or rd == 0 or !kernels.attnDecodeFits(D) or rd > D or rd % 2 != 0) return;
    if (spec.act != .bfloat16 and spec.act != .float32) return;
    if (spec.sink_dt != .bfloat16 and spec.sink_dt != .float32) return;

    var sc = Scope.plain(gpa, s);
    defer sc.deinit();

    const og: usize = if (spec.o_groups > 0 and H % spec.o_groups == 0) spec.o_groups else 0;
    const L: usize = 2;
    const cap: usize = 4;
    const q = try sc.zeros(&.{ ci(L), ci(H), ci(D) }, spec.act);
    const ring = try sc.zeros(&.{ ci(cap), ci(D) }, spec.act);
    const sink = try sc.zeros(&.{ 1, ci(H), 1 }, spec.sink_dt);
    const freqs = if (rd > 0) try sc.zeros(&.{ci(rd / 2)}, .float32) else sc_mod.none;

    const base_args: kernels.DecodeArgs = .{
        .q = q,
        .ring = ring,
        .sink = sink,
        .p0 = 0,
        .window = 2,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .freqs = freqs,
        .rd = rd,
        .qat_fp8 = spec.qat_on,
        .out_dt = spec.act,
        .groups = og,
        .nax = spec.attn_nax,
    };

    const dst: SpanDst = .{ .into = sc_mod.none, .first = 0, .rows = L };
    const o1 = try attnDecodeSpanSplit(&sc, base_args, 1, dst);
    const o2 = try attnDecodeSpanSplit(&sc, base_args, 2, dst);
    var ev: [4]A = .{ o1, o2, sc_mod.none, sc_mod.none };
    var n_ev: usize = 2;

    if (kernels.kvRowFits(D) and D % 8 == 0) {
        const kv = try sc.zeros(&.{ ci(L), ci(D) }, spec.act);
        const w = try sc.zeros(&.{ci(D)}, spec.act);
        const pos = try sc.ints(&.{ 0, 0 }, &.{ci(L)});
        const r0 = try sc.zeros(&.{ ci(cap), ci(D) }, spec.act);
        const r1 = try sc.zeros(&.{ ci(cap), ci(D) }, spec.act);
        const fr_kv = if (rd > 0) freqs else try sc.zeros(&.{1}, .float32);
        const targets = [_]RingTarget{
            .{ .ring = r0, .cap = cap, .row = 0, .rows = 1 },
            .{ .ring = r1, .cap = cap, .row = 1, .rows = 1 },
        };
        if (try kvRowRingBatchInPlace(&sc, kv, w, fr_kv, pos, rd, 1e-6, spec.qat_on, &targets)) {
            ev[n_ev] = r0;
            n_ev += 1;
            ev[n_ev] = r1;
            n_ev += 1;
        }
    }
    try sc_mod.evalAll(ev[0..n_ev]);
}

// ── Tests ────────────────────────────────────────────────────────────────

const testing = std.testing;

test "dsv41_mla_joined: comptime Metal source derivations contain expected span/batch patches" {
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_SPAN_SOURCE, "dsv41_head_at(meta[7] + i, h, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_PACKED_SPAN_SOURCE, "dsv41_head_at(meta[7] + i, h, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_MERGE_SPAN_SOURCE, "dsv41_head_at(meta[7] + i, h, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_NAX_SPAN_SOURCE, "dsv41_head_at(meta[7] + l, head, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, ATTN_DEC_NAX_PACKED_SPAN_SOURCE, "dsv41_head_at(meta[7] + l, head, H, meta[1], OG)") != null);
    try testing.expect(std.mem.indexOf(u8, KV_ROW_RING_IP_BATCH_SOURCE, "const int seg = meta[l * 2];") != null);
    try testing.expect(std.mem.indexOf(u8, KV_ROW_RING_IP_BATCH_SOURCE, "case 7: rout = r7; break;") != null);
}

test "dsv41_mla_joined: effectiveSplits pins concurrency cap across total_rows x k_len (NAX + SIMD)" {
    const H: usize = 64;
    const rows_grid = [_]usize{ 1, 4, 6, 8, 16, 24, 32 };
    const klen_grid = [_]usize{ 512, 4096, 32768, 131072 };

    // NAX (H = 64 -> head_blocks = 4):
    // - total_rows <= 6: 100% unchanged vs solo (8 at k_len=512, 16 at k_len>=4096).
    // - total_rows = 8: capped to 2 splits (64 TGs across 64 cores, 4x less pacc traffic).
    // - total_rows >= 16: capped to 1 split for k_len < 16k (0 pacc, 0 merge) and 2 for k_len >= 16k.
    const want_nax = [rows_grid.len][klen_grid.len]usize{
        .{ 8, 16, 16, 16 }, // total_rows = 1
        .{ 8, 16, 16, 16 }, // total_rows = 4
        .{ 8, 16, 16, 16 }, // total_rows = 6
        .{ 2, 2, 2, 2 }, // total_rows = 8
        .{ 1, 1, 2, 2 }, // total_rows = 16
        .{ 1, 1, 2, 2 }, // total_rows = 24
        .{ 1, 1, 2, 2 }, // total_rows = 32
    };
    // SIMD (H = 64 -> 64 TGs/row):
    // - total_rows <= 6: 100% unchanged vs solo (`attnSplits`: 3 at 512, 8 at >= 4096).
    // - total_rows >= 8: 512+ TGs already saturate GPU -> 1 split for k_len < 16k, 2 for k_len >= 16k.
    const want_simd = [rows_grid.len][klen_grid.len]usize{
        .{ 3, 8, 8, 8 }, // total_rows = 1
        .{ 3, 8, 8, 8 }, // total_rows = 4
        .{ 3, 8, 8, 8 }, // total_rows = 6
        .{ 1, 1, 2, 2 }, // total_rows = 8
        .{ 1, 1, 2, 2 }, // total_rows = 16
        .{ 1, 1, 2, 2 }, // total_rows = 24
        .{ 1, 1, 2, 2 }, // total_rows = 32
    };

    for (rows_grid, 0..) |tr, ri| {
        for (klen_grid, 0..) |kl, ki| {
            try testing.expectEqual(want_nax[ri][ki], effectiveSplits(kl, tr, H, true));
            try testing.expectEqual(want_simd[ri][ki], effectiveSplits(kl, tr, H, false));
        }
    }

    // DSv4.1 live window-only (128) & sparse (128 + 512 = 640) layers, tiny context (64), and 16k boundary.
    try testing.expectEqual(@as(usize, 1), effectiveSplits(64, 1, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(64, 32, H, true));
    try testing.expectEqual(@as(usize, 8), effectiveSplits(128, 1, H, true));
    try testing.expectEqual(@as(usize, 8), effectiveSplits(640, 6, H, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(128, 8, H, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(640, 8, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(128, 16, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(640, 32, H, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(LONG_KV_SPLIT_MIN_LEN - 1, 16, H, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(LONG_KV_SPLIT_MIN_LEN, 16, H, true));
}

test "dsv41_mla_joined: effectiveSplits preserves exact 1x solo guardrail and TP head-slice occupancy" {
    // 1x single-stream guardrail: total_rows <= 6 must match solo kernels.attnDecode across head counts.
    for ([_]usize{ 16, 32, 64 }) |heads| {
        const hb = heads / 16;
        for ([_]usize{ 1, 2, 4, 6 }) |tr| {
            for ([_]usize{ 64, 128, 512, 640, 4096, 32768, 131072 }) |kl| {
                const raw_nax = kernels.attnNaxSplits(kl);
                const solo_nax = if (raw_nax > 1) @max(raw_nax, @min(@as(usize, 16), (@as(usize, 32) + hb - 1) / hb)) else raw_nax;
                try testing.expectEqual(solo_nax, effectiveSplits(kl, tr, heads, true));
                try testing.expectEqual(kernels.attnSplits(kl), effectiveSplits(kl, tr, heads, false));
            }
        }
    }

    // Narrow-head TP=2 slice (H = 32 -> head_blocks = 2): scales splits down smoothly to keep >= 64 TGs.
    try testing.expectEqual(@as(usize, 4), effectiveSplits(640, 8, 32, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(640, 16, 32, true));
    try testing.expectEqual(@as(usize, 1), effectiveSplits(640, 32, 32, true));
    try testing.expectEqual(@as(usize, 2), effectiveSplits(32768, 32, 32, true));
}

test "dsv41_mla_joined: metallib catalog resolves all 6 span and batch specs and rejects OOB" {
    const catalog = @import("../metallib_catalog.zig");
    var res: catalog.Resolved = undefined;

    const dec_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "comp", .dtype = .bfloat16 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const dec_targs = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_decode_span", &dec_ins, &.{.bfloat16}, &dec_targs, &res));

    var dec_bad = dec_targs;
    dec_bad[0].value = .{ .int = 544 };
    try testing.expect(!catalog.resolve("dsv41_attn_decode_span", &dec_ins, &.{.bfloat16}, &dec_bad, &res));

    const dec_pk_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "ring", .dtype = .bfloat16 },
        .{ .name = "ccodes", .dtype = .uint8 },
        .{ .name = "cscales", .dtype = .uint8 },
        .{ .name = "topk", .dtype = .int32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "scal", .dtype = .float32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const dec_pk_targs = dec_targs ++ [_]catalog.RuntimeTarg{
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 2 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_decode_packed_span", &dec_pk_ins, &.{.bfloat16}, &dec_pk_targs, &res));

    const merge_ins = [_]catalog.RuntimeInput{
        .{ .name = "pacc", .dtype = .float32 },
        .{ .name = "pm", .dtype = .float32 },
        .{ .name = "pl", .dtype = .float32 },
        .{ .name = "sink", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
        .{ .name = "freqs", .dtype = .float32 },
    };
    const merge_targs = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_merge_span", &merge_ins, &.{.bfloat16}, &merge_targs, &res));

    const nax_targs = [_]catalog.RuntimeTarg{
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "HB", .value = .{ .int = 16 } },
        .{ .name = "NSG", .value = .{ .int = 8 } },
        .{ .name = "KT", .value = .{ .int = 16 } },
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "OT", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
        .{ .name = "OG", .value = .{ .int = 8 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_dec_nax_span", &dec_ins, &.{.bfloat16}, &nax_targs, &res));

    const nax_pk_targs = nax_targs ++ [_]catalog.RuntimeTarg{
        .{ .name = "G", .value = .{ .int = 16 } },
        .{ .name = "MODE", .value = .{ .int = 2 } },
    };
    try testing.expect(catalog.resolve("dsv41_attn_dec_nax_packed_span", &dec_pk_ins, &.{.bfloat16}, &nax_pk_targs, &res));

    const kv_ins = [_]catalog.RuntimeInput{
        .{ .name = "kx", .dtype = .bfloat16 },
        .{ .name = "w", .dtype = .bfloat16 },
        .{ .name = "freqs", .dtype = .float32 },
        .{ .name = "pos", .dtype = .int32 },
        .{ .name = "eps", .dtype = .float32 },
        .{ .name = "meta", .dtype = .int32 },
    };
    const kv_outs = [_]catalog.Dtype{ .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16, .bfloat16 };
    const kv_targs = [_]catalog.RuntimeTarg{
        .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
        .{ .name = "RD", .value = .{ .int = 64 } },
        .{ .name = "D", .value = .{ .int = 512 } },
        .{ .name = "QAT", .value = .{ .int = 1 } },
    };
    try testing.expect(catalog.resolve("dsv41_kv_row_ring_ip_batch", &kv_ins, &kv_outs, &kv_targs, &res));
}

fn makeBf16(sc: *Scope, rnd: std.Random, shape: []const c_int, spread: f32) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try sc.a.alloc(f32, n);
    defer sc.a.free(v);
    for (v) |*x| x.* = (rnd.float(f32) * 2.0 - 1.0) * spread;
    return sc.astype(try sc.floats(v, shape), .bfloat16);
}

fn makeF32(sc: *Scope, rnd: std.Random, shape: []const c_int, spread: f32) !A {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try sc.a.alloc(f32, n);
    defer sc.a.free(v);
    for (v) |*x| x.* = (rnd.float(f32) * 2.0 - 1.0) * spread;
    return sc.floats(v, shape);
}

test "dsv41_mla_joined: attnDecodeSpan matches per-segment attnDecode + concat bit-identically (SIMD + NAX, single + split-K)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9100);
    const rnd = prng.random();

    const H: usize = 32;
    const D: usize = 256;
    const rd: usize = 64;
    const og: usize = 4;
    const window: usize = 64;
    const cap: usize = 80;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const seg_rows = [_]usize{ 1, 2, 2, 1 };
    const seg_p0s = [_]usize{ 5, 40, 120, 200 };
    const total_rows: usize = 6;

    const sink = try makeF32(&sc, rnd, &.{ 1, H, 1 }, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{rd / 2}, 0.05);
    const q_all = try makeBf16(&sc, rnd, &.{ total_rows, H, D }, 0.5);

    var rings: [seg_rows.len]A = undefined;
    var comps: [seg_rows.len]A = undefined;
    var topks: [seg_rows.len]A = undefined;
    for (0..seg_rows.len) |i| {
        rings[i] = try makeBf16(&sc, rnd, &.{ cap, D }, 0.5);
        // Segment 0 has K=0 (window-only, splits=1); segments 1..3 have K=200 (exercises split-K merge).
        const K: usize = if (i == 0) 0 else 200;
        comps[i] = if (K > 0) try makeBf16(&sc, rnd, &.{ 240, D }, 0.5) else sc_mod.none;
        if (K > 0) {
            const p = try sc.a.alloc(i32, seg_rows[i] * K);
            defer sc.a.free(p);
            for (p, 0..) |*v, j| v.* = if (j % 17 == 0) -1 else @intCast((j * 7 + i * 13) % 240);
            topks[i] = try sc.ints(p, &.{ ci(seg_rows[i]), ci(K) });
        } else {
            topks[i] = sc_mod.none;
        }
    }

    const modes = [_]bool{ false, nax_gate.verifyQmmNaxAvailable() };
    for (modes) |use_nax| {
        for ([_]usize{ og, 0 }) |groups| {
            var ref_parts: [seg_rows.len]A = undefined;
            var span_out: A = sc_mod.none;
            var row_off: usize = 0;
            for (0..seg_rows.len) |i| {
                const q_i = try sc.slice(q_all, 0, row_off, row_off + seg_rows[i]);
                var grouped_ref = false;
                var grouped_span = false;
                const args: kernels.DecodeArgs = .{
                    .q = q_i,
                    .ring = rings[i],
                    .comp = comps[i],
                    .topk = topks[i],
                    .sink = sink,
                    .p0 = seg_p0s[i],
                    .window = window,
                    .scale = scale,
                    .freqs = freqs,
                    .rd = rd,
                    .qat_fp8 = true,
                    .out_dt = .bfloat16,
                    .groups = groups,
                    .grouped = &grouped_ref,
                    .nax = use_nax,
                };
                ref_parts[i] = try kernels.attnDecode(&sc, args);
                try testing.expectEqual(groups > 0, grouped_ref);

                var span_args = args;
                span_args.grouped = &grouped_span;
                const out = try attnDecodeSpan(&sc, span_args, .{ .into = span_out, .first = row_off, .rows = total_rows });
                try testing.expectEqual(groups > 0, grouped_span);
                if (span_out.ctx == null) span_out = out;
                row_off += seg_rows[i];
            }
            const ref_cat = try sc.concat(&ref_parts, if (groups > 0) 1 else 0);
            const got_f = try sc_mod.hostF32(try sc.astype(span_out, .float32));
            const ref_f = try sc_mod.hostF32(try sc.astype(ref_cat, .float32));
            try testing.expectEqualSlices(f32, ref_f, got_f);
        }
    }
}

test "dsv41_mla_joined: kvRowRingBatchInPlace matches per-segment kvRowRingInPlace across n=2,5,8" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9500);
    const rnd = prng.random();

    const D: usize = 512;
    const rd: usize = 64;
    const eps: f32 = 1e-6;
    const w = try makeBf16(&sc, rnd, &.{D}, 0.5);
    const freqs = try makeF32(&sc, rnd, &.{rd / 2}, 0.05);

    for ([_]usize{ 2, 5, 8 }) |n| {
        const seg_w = [_]usize{ 1, 3, 2, 1, 4, 2, 1, 3 };
        const seg_cap = [_]usize{ 32, 48, 32, 64, 32, 40, 32, 48 };
        const seg_p0 = [_]usize{ 0, 46, 31, 63, 129, 39, 10, 95 };
        var total_rows: usize = 0;
        for (0..n) |i| total_rows += seg_w[i];

        const kv_all = try makeBf16(&sc, rnd, &.{ ci(total_rows), ci(D) }, 0.5);
        var pos_host: [32]i32 = undefined;
        var row_off: usize = 0;
        for (0..n) |i| {
            for (0..seg_w[i]) |r| pos_host[row_off + r] = @intCast(seg_p0[i] + r);
            row_off += seg_w[i];
        }
        const pos_all = try sc.ints(pos_host[0..total_rows], &.{ci(total_rows)});

        var ref_rings: [8]A = undefined;
        var got_rings: [8]A = undefined;
        var targets: [8]RingTarget = undefined;
        row_off = 0;
        for (0..n) |i| {
            const init_r = try makeBf16(&sc, rnd, &.{ ci(seg_cap[i]), D }, 0.5);
            ref_rings[i] = try sc.contiguous(init_r);
            got_rings[i] = try sc.contiguous(init_r);
            targets[i] = .{ .ring = got_rings[i], .cap = seg_cap[i], .row = row_off, .rows = seg_w[i] };

            const ok_ref = try kernels.kvRowRingInPlace(
                &sc,
                try sc.slice(kv_all, 0, row_off, row_off + seg_w[i]),
                w,
                freqs,
                try sc.slice(pos_all, 0, row_off, row_off + seg_w[i]),
                rd,
                eps,
                true,
                ref_rings[i],
                seg_cap[i],
            );
            try testing.expect(ok_ref);
            row_off += seg_w[i];
        }

        const ok_batch = try kvRowRingBatchInPlace(&sc, kv_all, w, freqs, pos_all, rd, eps, true, targets[0..n]);
        try testing.expect(ok_batch);

        for (0..n) |i| {
            const rf = try sc_mod.hostF32(try sc.astype(ref_rings[i], .float32));
            const gf = try sc_mod.hostF32(try sc.astype(got_rings[i], .float32));
            try testing.expectEqualSlices(f32, rf, gf);
        }
    }
}

test "dsv41_mla_joined: denseF32x stays width-exact up to L=32 (JOINED_NARROW_ROWS)" {
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();
    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();

    var prng = std.Random.DefaultPrng.init(0x9800);
    const rnd = prng.random();
    const K: usize = 512;
    const N: usize = 32;
    const w = try makeBf16(&sc, rnd, &.{ ci(N), ci(K) }, 0.2);
    for ([_]usize{ 17, 24, 32 }) |L| {
        const x = try makeBf16(&sc, rnd, &.{ ci(L), ci(K) }, 1.0);
        const batch_f = try sc_mod.hostF32(try sc.astype(try kernels.denseF32x(&sc, x, w), .float32));
        for ([_]usize{ 0, L / 2, L - 1 }) |r| {
            const solo_f = try sc_mod.hostF32(try sc.astype(try kernels.denseF32x(&sc, try sc.slice(x, 0, r, r + 1), w), .float32));
            try testing.expectEqualSlices(f32, solo_f, batch_f[r * N ..][0..N]);
        }
    }
}

test "dsv41_mla_joined: warmSpanPipelines precompiles single-split, split-K merge, and batched KV ring PSOs" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer mlx.engine.enabled = was;
    const s = mlx.engine.stream();

    const spec: WarmSpec = .{
        .heads = 32,
        .head_dim = 256,
        .rope_dim = 64,
        .o_groups = 4,
        .act = .bfloat16,
        .sink_dt = .float32,
        .qat_on = true,
        .attn_nax = nax_gate.verifyQmmNaxAvailable(),
    };
    try warmSpanPipelines(testing.allocator, s, spec);
    const after_warm = core.pipelines;

    // A second warm and direct launches across splits=1, splits=2, and n=3 batched ring write must compile 0 new PSOs.
    try warmSpanPipelines(testing.allocator, s, spec);
    try testing.expectEqual(after_warm, core.pipelines);

    var sc = Scope.plain(testing.allocator, s);
    defer sc.deinit();
    const q = try sc.zeros(&.{ 3, 32, 256 }, .bfloat16);
    const ring = try sc.zeros(&.{ 16, 256 }, .bfloat16);
    const sink = try sc.zeros(&.{ 1, 32, 1 }, .float32);
    const freqs = try sc.zeros(&.{32}, .float32);
    const args: kernels.DecodeArgs = .{
        .q = q,
        .ring = ring,
        .sink = sink,
        .p0 = 0,
        .window = 4,
        .scale = 1.0 / 16.0,
        .freqs = freqs,
        .rd = 64,
        .qat_fp8 = true,
        .out_dt = .bfloat16,
        .groups = 4,
        .nax = spec.attn_nax,
    };
    const o1 = try attnDecodeSpanSplit(&sc, args, 1, .{ .into = sc_mod.none, .first = 0, .rows = 3 });
    const o2 = try attnDecodeSpanSplit(&sc, args, 2, .{ .into = sc_mod.none, .first = 0, .rows = 3 });
    const kv = try sc.zeros(&.{ 3, 256 }, .bfloat16);
    const w = try sc.zeros(&.{256}, .bfloat16);
    const pos = try sc.ints(&.{ 0, 1, 2 }, &.{3});
    const r0 = try sc.zeros(&.{ 8, 256 }, .bfloat16);
    const r1 = try sc.zeros(&.{ 8, 256 }, .bfloat16);
    const r2 = try sc.zeros(&.{ 8, 256 }, .bfloat16);
    const targets = [_]RingTarget{
        .{ .ring = r0, .cap = 8, .row = 0, .rows = 1 },
        .{ .ring = r1, .cap = 8, .row = 1, .rows = 1 },
        .{ .ring = r2, .cap = 8, .row = 2, .rows = 1 },
    };
    try testing.expect(try kvRowRingBatchInPlace(&sc, kv, w, freqs, pos, 64, 1e-6, true, &targets));
    try sc_mod.evalAll(&.{ o1, o2, r0, r1, r2 });
    try testing.expectEqual(after_warm, core.pipelines);
}
