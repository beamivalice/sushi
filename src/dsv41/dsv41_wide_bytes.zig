//! The bytes a wide forward (more rows than a verify block) holds in the engine's pool at its fullest, tensor by tensor
//! from the shapes the forward makes, each at its pool size class. A layer's intermediates live in its scope to the
//! layer's end, and its attention's and its routed sum's in child scopes of their own, so the fullest point is the end
//! of one layer's attention or of its routed chain, at the layer that holds the most. `Config.forwardCap` bills it.
const std = @import("std");
const sushi_trellis = @import("sushi_trellis");
const fp8_block = @import("../fp8_block.zig");
const fp8_int8_nax = @import("../fp8_int8_nax.zig");
const router_pf_nax = @import("../router_pf_nax.zig");
const pool_class = @import("../tensor/pool_class.zig");
pub const gate_tile_rows: u64 = 2048;
pub const attn_span: u64 = 256;
pub const default_hoist_fp4_max_nc: u64 = 131072;
pub const prefill_pipe_depth: usize = 2;
pub const index_stream_tile: u64 = 65536;

/// The arms `c` bills: a config no parse or load gave them is a bug, never this GPU's guess.
fn armsOf(c: anytype) @TypeOf(c.wide_arms.?) {
    return c.wide_arms orelse @panic("dsv41: a wide forward priced on a config with no arms (Config.wide_arms)");
}

/// The activation dtype's bytes: the streams, the projections and the routed chain's planes are bf16 or f16.
pub const act: u64 = 2;
const f32b: u64 = 4;
pub const i32b: u64 = 4;
/// Rows a window of the routed chain's sorted GEMM covers.
const gemm_win: u64 = @intCast(sushi_trellis.kernels.GEMM_WINDOW_ROWS);
/// Maximum separate planes the multi-plane fused routed chain binds; Cooler's single-plane path also serves `p > direct_planes`.
pub const direct_planes: u64 = sushi_trellis.rate_groups.DIRECT_PLANES;
/// Maximum weight elements for decoded dense FP16 trunk GEMM (`2 * trunk_decoded_max_weights` for 1-byte INT8).
pub const trunk_decoded_max_weights: u64 = 1 << 27;

/// Sums tensors at their pool size class.
pub const Tally = struct {
    bytes: u64 = 0,

    pub fn t(self: *Tally, count: u64, len: u64) void {
        self.bytes += count * pool_class.poolBytes(@intCast(len));
    }

    fn prepIf(self: *Tally, active: bool, count: u64, rows: u64, cols: u64) void {
        if (active and @rem(cols, 128) == 0) {
            self.t(count, rows * cols);
            self.t(count, rows * (cols / 32));
        } else {
            self.t(count, rows * cols * act);
        }
    }
};

pub fn trunkInt8Active(c: anytype) bool {
    return c.trunk_dec != null and sushi_trellis.kernels.int8PrefillActive();
}

fn trunkProjInt8Active(c: anytype, in_dim: u64, out_dim: u64) bool {
    return trunkInt8Active(c) and @rem(in_dim, 128) == 0 and @rem(out_dim, 128) == 0;
}

fn expertInt8Active(c: anytype, rows: u64) bool {
    if (c.expert_dec == null or !sushi_trellis.kernels.int8MoeActive()) return false;
    const rows_c: c_int = std.math.cast(c_int, rows) orelse return false;
    const topk_c: c_int = std.math.cast(c_int, c.top_k) orelse return false;
    return sushi_trellis.policy.routedInt8PrefillOn(
        sushi_trellis.device.current().class,
        c.expert_tile_order == .pair_major,
        rows_c,
        c.experts,
        topk_c,
        sushi_trellis.kernels.int8MoeOverride(),
    );
}

fn sharedInt8Active(c: anytype) bool {
    return trunkProjInt8Active(c, c.dim, c.moe_inter);
}

fn fusedChainInt8Active(c: anytype, rows: u64) bool {
    return sharedInt8Active(c) and expertInt8Active(c, rows);
}

pub fn prepPeakBytes(active: bool, rows: u64, cols: u64) u64 {
    var pt: Tally = .{};
    pt.prepIf(active, 1, rows, cols);
    return pt.bytes;
}

/// The most the pool holds in use over one wide forward of `rows` rows ending at position `seq`, past what was in
/// use when it began: the widest layer's peak.
pub fn bytes(c: anytype, rows: u64, seq: u64) u64 {
    // A streamed route reads each rate group from its cache pool and its spill pool: the routing worst case. A resident
    // plan's route reads the cache pools alone.
    return bytesAt(c, rows, seq, (if (c.spill_pools) @as(u64, 2) else 1) * @as(u64, c.rate_groups));
}

/// `bytes` with the routed chain of STQ experts over `pools` pools.
pub fn bytesAt(c: anytype, rows: u64, seq: u64, pools: u64) u64 {
    return bytesFor(c, rows, seq, pools, false);
}

pub fn ablatedBytes(c: anytype, rows: u64, seq: u64) u64 {
    const pools: u64 = if (c.spill_pools) 2 else 1;
    return bytesFor(c, rows, seq, pools * c.rate_groups, true);
}

fn bytesFor(c: anytype, rows: u64, seq: u64, pools: u64, ablated: bool) u64 {
    const p0 = seq -| rows;
    // beginPassWith releases its embedding scope after startStreams broadcasts the projected rows.
    var start: Tally = .{};
    if (ablated) {
        start.t(1, rows * i32b);
        start.t(1, rows * c.dim * act);
        projectWrite(&start, c, rows, false);
        start.t(1, rows * c.hc_mult * c.dim * act);
        start.t(1, rows * c.hc_mult * f32b);
    }
    var most = start.bytes;
    for (0..c.layers) |li| most = @max(most, layerPeak(c, li, rows, p0, pools, ablated));
    if (c.cedSplit()) |split| most = @max(most, cedCompressPeak(c, split, rows, p0));
    return most;
}

/// Layer `li`'s fullest point: its attention's end or its routed chain's, over what the pass and the layer hold.
fn layerPeak(c: anytype, li: usize, rows: u64, p0: u64, pools: u64, ablated: bool) u64 {
    // CED: a chunk wider than the window runs the decoder over its last `window` rows.
    const split = c.cedSplit();
    const L = if (split != null and li >= split.? and rows > c.window) c.window else rows;
    var base: Tally = .{};
    passHeld(&base, c, li, rows, p0);
    const engram_wkv_peak: u64 = if (c.engram.layerAt(li) != null and c.trunk_dec != null) blk: {
        const engram_in: u64 = @as(u64, c.engram.cols()) * c.engram.head_dim;
        const engram_out: u64 = (@as(u64, c.hc_mult) + 1) * c.dim;
        const wkv_i8 = trunkProjInt8Active(c, engram_in, engram_out);
        const wkv_dec = decodedTrunkWeight(c, L, engram_in, engram_out, 1);
        const kv_out = pool_class.poolBytes(@intCast(L * engram_out * act));
        break :blk base.bytes + stqProjPeak(prepPeakBytes(wkv_i8, L, engram_in), wkv_dec, kv_out, wkv_i8 and wkv_dec > 0);
    } else 0;
    if (c.engram.layerAt(li) != null) engramWrite(&base, c, L, ablated);
    hcPre(&base, c, L, false);
    var attn_proj: Tally = .{};
    if (ablated) projectWrite(&attn_proj, c, L, false);
    const attn = attn_proj.bytes + attention(c, li, L, if (L == rows) p0 else p0 + rows - L);
    // The attention's output, the stream it expands into, the next mixes and the router stay to the layer's end.
    var ffn: Tally = .{};
    openGroup(&ffn, c, li);
    ffn.t(1, L * c.dim * act);
    // The window rows `kv`: a ring write's source view keeps them in use until the layer's pass runs.
    ffn.t(1, L * c.head_dim * act);
    hcPre(&ffn, c, L, true);
    router(&ffn, c, L);
    // The layer's last expand, once the routed chain's scope has gone: the routed sum it keeps, the new stream, and
    // the chain's planes where the fused expand does not serve. A wide forward never folds it into the routed chain.
    var last: Tally = .{};
    last.t(1, L * c.dim * act);
    last.t(1, L * c.hc_mult * c.dim * act);
    if (ablated) projectWrite(&last, c, L, false);
    expandChain(&last, c, L);
    // Row-dependent bias dies with the router scope, before the expert chain.
    var bias: Tally = .{};
    if (L > 1 and c.non_bos_mask.layerSlice(li).len != 0) bias.t(1, L * c.experts * f32b);
    return @max(engram_wkv_peak, base.bytes + @max(attn, ffn.bytes + @max(bias.bytes, routed(c, L, pools), last.bytes)));
}

/// The split layer's compressor over every row of a CED chunk, before the decoder keeps its last rows.
fn cedCompressPeak(c: anytype, split: usize, rows: u64, p0: u64) u64 {
    var t: Tally = .{};
    passHeld(&t, c, split, rows, p0);
    hcPre(&t, c, rows, false);
    compress(&t, c, split, rows);
    return t.bytes;
}

/// What the pass holds while layer `li` runs: the streams the pipeline keeps in flight, the collapse weights, each
/// Engram layer's rows read so far, the positions and picks the layers share, the state rows the layers so far
/// appended, and the trellis GEMM's row tables.
fn passHeld(t: *Tally, c: anytype, li: usize, rows: u64, p0: u64) void {
    const hc: u64 = c.hc_mult;
    if (rows > 1 and c.non_bos_mask.has_any) t.t(1, rows);
    t.t(@max(1, @min(li, prefill_pipe_depth)), rows * hc * c.dim * act);
    t.t(1, rows * hc * f32b);
    var engram_read: u64 = 0;
    for (c.engram.layers[0..c.engram.n]) |l| engram_read += @intFromBool(l <= li);
    t.t(engram_read, rows * c.engram.cols() * c.engram.head_dim * act);
    // `Shared.index` keeps the first eight distinct position and length arrays: the chunk's, the groups', then two a span.
    var arrays: u64 = 1;
    t.t(1, rows * i32b);
    var grouped = false;
    var indexed = false;
    var ratio: u64 = 1;
    for (0..li + 1) |l| {
        if (c.ratios[l] == 0) continue;
        if (!grouped and c.isKvSource(l)) {
            grouped = true;
            arrays += 1;
            t.t(1, groupsOf(rows, c.ratios[l]) * i32b);
        }
        if (c.isIndexSource(l)) {
            indexed = true;
            ratio = c.ratios[l];
        }
    }
    if (indexed) {
        var a: u64 = 0;
        while (a < rows) : (a += attn_span) {
            const ls = @min(attn_span, rows - a);
            if (arrays < 8) {
                t.t(@min(2, 8 - arrays), ls * i32b);
                arrays += 2;
            }
            // Each span's index top-k from the latest index source, kept for the layers after it.
            t.t(1, ls * @min(c.index_topk, (p0 + a + ls) / ratio) * i32b);
        }
    }
    for (0..li) |l| openGroup(t, c, l);
    for (0..li + 1) |l| {
        if (c.ratios[l] == 0) continue;
        const groups = groupsOf(rows, c.ratios[l]);
        if (c.isKvSource(l)) compRows(t, c, groups);
        if (c.isOwner(l)) packedRows(t, groups, c.index_head_dim, 32);
    }
    if (c.trunk_dec != null) {
        // `linear.gemmInputs`: each row's bank and the window table, for one bank, for `wo_a`'s groups, and (when an
        // indexer runs on span-sized chunks below `DECODED_MIN_ROWS`) for one span.
        const wins = (rows + gemm_win - 1) / gemm_win;
        t.t(1, rows * i32b);
        t.t(2, wins * i32b);
        t.t(1, c.o_groups * rows * i32b);
        t.t(2, c.o_groups * wins * i32b);
        if (indexed) {
            const ls = @min(rows, attn_span);
            const swins = (ls + gemm_win - 1) / gemm_win;
            t.t(1, ls * i32b);
            t.t(2, swins * i32b);
        }
    }
}

/// A ratio > 1 compressor's open group, which a wide forward copies out of its projections: `[r - 1, hd]` f32 twice,
/// at the worst phase.
fn openGroup(t: *Tally, c: anytype, l: usize) void {
    const r: u64 = c.ratios[l];
    if (r > 1 and c.isKvSource(l)) t.t(2, (r - 1) * c.head_dim * f32b);
}

fn compRows(t: *Tally, c: anytype, n: u64) void {
    if (!c.comp_i8) return packedRows(t, n, c.head_dim, 16);
    t.t(1, n * c.head_dim);
    t.t(1, n * c.head_dim / c.comp_i8_group * 2);
}

/// FP4 codes `[n, w/2]` and one scale byte per `group`.
fn packedRows(t: *Tally, n: u64, w: u64, group: u64) void {
    t.t(1, n * w / 2);
    t.t(1, n * w / group);
}

/// The gated write of the n-gram rows (`engramApply`): `wkv`'s keys and value (over the bf16 rows `passHeld`
/// already dequantized) and the new stream; the gate kernel's three constants, or the op chain's eight f32 copies
/// of the stream, the f32 value, sixteen per-copy f32 scalars, the sign mask and four constants.
fn engramWrite(t: *Tally, c: anytype, L: u64, ablated: bool) void {
    const hc: u64 = c.hc_mult;
    t.t(1, L * (hc + 1) * c.dim * act);
    if (!ablated and armsOf(c).engram_fused) {
        t.t(1, L * hc * c.dim * act);
        t.t(1, 3 * f32b);
        return;
    }
    if (ablated) projectWrite(t, c, L, true);
    t.t(8, L * hc * c.dim * f32b);
    t.t(1, L * c.dim * f32b);
    t.t(1, L * hc * c.dim * act);
    t.t(16, L * hc * f32b);
    t.t(1, L * hc);
    t.t(4, 4);
}

/// `hcExpandOps`'s planes beside the stream it makes, where the fused expand does not serve (`WideArms.expand_fused`):
/// the stream's f32 copy, the product, the matmul and their sum `[L,hc,D]`, and the output's f32 row `[L,D]`.
fn expandChain(t: *Tally, c: anytype, L: u64) void {
    if (armsOf(c).expand_fused) return;
    expandOps(t, c, L);
}

fn expandOps(t: *Tally, c: anytype, L: u64) void {
    t.t(4, L * c.hc_mult * c.dim * f32b);
    t.t(1, L * c.dim * f32b);
}

// project: cast, dot, scaled dot, delta, subtraction and cast back. The Engram value is already f32.
fn projectWrite(t: *Tally, c: anytype, L: u64, input_f32: bool) void {
    t.t(1, c.dim * @as(u64, f32b));
    t.t(1, f32b);
    t.t(2, L * f32b);
    t.t(if (input_f32) 2 else 3, L * c.dim * f32b);
    if (!input_f32) t.t(1, L * c.dim * act);
}

/// A joined projection allocates per span, then concatenates the outputs. Price each span at its own size class.
pub fn joinedProjectionBytes(c: anytype, rows: u64) u64 {
    var t: Tally = .{};
    projectWrite(&t, c, rows, false);
    t.t(1, rows * c.dim * act);
    return t.bytes;
}

/// Upper bound on `sum_i joinedProjectionBytes(c, w_i)` over EVERY split `(w_1, ..., w_k)` with
/// `1 <= k <= n`, `1 <= w_i <= max_w`, and `sum_i w_i == total`.
/// Fits an exact affine envelope `joinedProjectionBytes(c, r) <= base + slope * r` over `1 <= r <= max_w`
/// (`base = poolBytes(c.dim * 4) + 6 * page_bytes`, `131,072 B` on release `dim = 5120`), so every split
/// is bounded by `min(n * joinedProjectionBytes(c, max_w), n * base + total * slope)`
/// (Lean: `PoolClass.sum_joinedProjectionBytes_linear_bound`).
pub fn joinedProjectionSpanBound(c: anytype, n: u64, total: u64, max_w: u64) u64 {
    if (n == 0 or total == 0 or max_w == 0) return 0;
    const naive = n *| joinedProjectionBytes(c, max_w);
    const base = pool_class.poolBytes(@intCast(@as(u64, c.dim) * f32b)) +| 6 * pool_class.page_bytes;
    var slope: u64 = 0;
    for (1..max_w + 1) |r| {
        const b = joinedProjectionBytes(c, r);
        if (b > base) {
            const s = (b - base - 1) / r + 1;
            if (s > slope) slope = s;
        }
    }
    return @min(naive, n *| base +| total *| slope);
}

/// Whether `hcPreNax` / `hcPreExNax` serve wide forwards on this GPU (freeing `z`, `fns`, `col`, `rss` in a child
/// scope before attention/MoE run).
fn hcPreNaxActive(c: anytype) bool {
    return armsOf(c).grouped_heads and c.hc_mult == 4 and c.dim > 0 and c.dim <= 8192 and c.dim % 32 == 0 and (4 * c.dim) % 64 == 0 and sushi_trellis.device.current().has(.matrix_g17);
}

/// Whether `gateLogitsNax` serves wide router logits directly from BF16 without casting `[L, D]` / `[E, D]` to f32.
fn gateNaxActive(c: anytype) bool {
    return armsOf(c).grouped_heads and c.experts <= 1024 and c.dim > 0 and c.dim % 8 == 0 and
        sushi_trellis.device.current().has(.matrix_g17) and router_pf_nax.enabled();
}

/// A stage's hyper-connection mixes on a wide block: `[L, (2 + hc) hc]` mixes (freed inside `hcPreNax`/`hcPreExNax`
/// when NAX wide HC serves), the split, the normed input, its eps; with `expand`, the stream expanded by the
/// attention's output first, with the expand's chain (`expandChain`), which the layer's scope holds to its end.
fn hcPre(t: *Tally, c: anytype, L: u64, expand: bool) void {
    const hc: u64 = c.hc_mult;
    if (expand) {
        t.t(1, L * hc * c.dim * act);
        expandChain(t, c, L);
    }
    if (!hcPreNaxActive(c)) t.t(1, L * (2 + hc) * hc * f32b);
    t.t(2, L * hc * f32b);
    t.t(1, L * hc * hc * f32b);
    t.t(1, L * c.dim * act);
    t.t(1, 8);
}

/// The router: `gateLogitsNax` emits `[L, E]` f32 directly from BF16; otherwise `gateLogitsWide` casts `[L, D]` and
/// `[E, D]` to f32 and concats `gate_tile_rows` tiles, plus the picks and their weights.
fn router(t: *Tally, c: anytype, L: u64) void {
    const E: u64 = c.experts;
    if (gateNaxActive(c)) {
        t.t(1, L * E * f32b);
    } else {
        t.t(1, L * c.dim * f32b);
        t.t(1, E * c.dim * f32b);
        const T = gate_tile_rows;
        var lo: u64 = 0;
        while (lo < L) : (lo += T) t.t(1, @min(T, L - lo) * E * f32b);
        if (L > T) t.t(1, L * E * f32b);
    }
    t.t(2, L * c.top_k * 4);
    t.t(1, 4);
}

/// The attention's own scope at its fullest: the end of its last span's heads, or of its output projections.
pub fn attention(c: anytype, li: usize, L: u64, p0: u64) u64 {
    const H: u64 = c.heads;
    const hd: u64 = c.head_dim;
    var t: Tally = .{};
    // `wq_a` and `q_norm`, `wkv` and the rotated window rows, `wq_b` (rotated in-place when `ropeTailInPlace` serves),
    // the rotation's eps, plus `ropeTailInPlace`'s 2-u32 metadata scalar when in-place.
    const q_in_place = c.rope_dim > 0 and c.rope_dim % 2 == 0 and hd % 32 == 0 and hd <= 4096;
    t.t(2, L * c.q_lora * act);
    t.t(2, L * hd * act);
    t.t(if (q_in_place) 1 else 2, L * H * hd * act);
    t.t(if (q_in_place) 2 else 1, 8);
    compress(&t, c, li, L);
    const n_spans = (L + attn_span - 1) / attn_span;
    const last = (n_spans - 1) * attn_span;
    const grouped = armsOf(c).grouped_heads and fusedHeads(c) and c.rope_dim > 0;
    // Every span's heads stay to the output projections.
    var heads: Tally = .{};
    var span: u64 = 0;
    var span_hoisted: u64 = 0;
    if (grouped) {
        heads.t(1, L * H * hd * act);
        var start: u64 = 0;
        while (start < L) : (start += attn_span) {
            span = @max(span, spanBytesWith(c, li, L, p0, start, true, false));
            span_hoisted = @max(span_hoisted, spanBytesWith(c, li, L, p0, start, true, true));
        }
    } else {
        var a: u64 = 0;
        while (a < last) : (a += attn_span) heads.t(1, attn_span * H * hd * act);
        span = spanBytesWith(c, li, L, p0, last, false, false);
        span_hoisted = spanBytesWith(c, li, L, p0, last, false, true);
    }
    var out: Tally = .{};
    if (!grouped) out.t(1, L * H * hd * act);
    if (!fusedHeads(c)) {
        // The composed arm: the tail rotated back and the fp8 round trip (`qatIf`).
        out.t(2, L * H * hd * act);
    }
    const oa_bytes = pool_class.poolBytes(@intCast(L * c.o_groups * c.o_lora * act));
    const mid_bytes = if (c.o_groups > 1) oa_bytes else 0;
    const wo_b_out = pool_class.poolBytes(@intCast(L * c.dim * act));
    const mxfp8_int8 = c.trunk_dec == null and !fp8_block.shared().reference_route and fp8_int8_nax.takesMxfp8(@intCast(L));
    const wq_a_wkv_scratch: u64 = if (mxfp8_int8 and c.dim % 64 == 0 and
        (fp8_int8_nax.takesMxfp8Dims(L, c.dim, c.q_lora) or fp8_int8_nax.takesMxfp8Dims(L, c.dim, hd)))
        fp8_int8_nax.scratchBytes(L, c.dim)
    else
        0;
    const wq_b_scratch: u64 = if (mxfp8_int8 and c.q_lora % 64 == 0 and
        fp8_int8_nax.takesMxfp8Dims(L, c.q_lora, H * hd))
        fp8_int8_nax.scratchBytes(L, c.q_lora)
    else
        0;
    const q_lora_bytes = pool_class.poolBytes(@intCast(L * c.q_lora * act));
    const hd_bytes = pool_class.poolBytes(@intCast(L * hd * act));
    const head_bytes = pool_class.poolBytes(@intCast(L * H * hd * act));
    const wq_a_peak: u64 = if (c.trunk_dec != null) blk: {
        const wq_a_i8 = trunkProjInt8Active(c, c.dim, c.q_lora);
        const wq_a_dec = decodedTrunkWeight(c, L, c.dim, c.q_lora, 1);
        const wq_a_only = stqProjPeak(prepPeakBytes(wq_a_i8, L, c.dim), wq_a_dec, q_lora_bytes, wq_a_i8 and wq_a_dec > 0);
        const wkv_i8 = trunkProjInt8Active(c, c.dim, hd);
        const wkv_dec = decodedTrunkWeight(c, L, c.dim, hd, 1);
        const wkv_only = q_lora_bytes + stqProjPeak(prepPeakBytes(wkv_i8, L, c.dim), wkv_dec, hd_bytes, wkv_i8 and wkv_dec > 0);
        break :blk @max(wq_a_only, wkv_only);
    } else q_lora_bytes + hd_bytes + wq_a_wkv_scratch;
    const wq_b_peak: u64 = if (c.trunk_dec != null) blk: {
        const wq_b_i8 = trunkProjInt8Active(c, c.q_lora, H * hd);
        const wq_b_dec = decodedTrunkWeight(c, L, c.q_lora, H * hd, 1);
        break :blk 2 * q_lora_bytes + hd_bytes + stqProjPeak(prepPeakBytes(wq_b_i8, L, c.q_lora), wq_b_dec, head_bytes, wq_b_i8 and wq_b_dec > 0);
    } else 2 * q_lora_bytes + hd_bytes + head_bytes + wq_b_scratch;

    if (c.trunk_dec != null) {
        // `exl3.linear.run` / `linearGroupedRows`: fused decode-once INT8 holds `prepared` + decoded `int8` weight `w` +
        // output (no separate `inner`), while unfused arms hold `prepared` + `inner` + `max(decoded f16 weight, output)`.
        // On the composed arm, `linearGroupedWith` also flattens transposed `obg` (`flat`).
        const flat_bytes = if (!fusedHeads(c)) head_bytes else 0;
        const wo_a_in: u64 = H * hd / c.o_groups;
        const wo_b_in: u64 = @as(u64, c.o_groups) * c.o_lora;
        const wo_a_i8 = trunkProjInt8Active(c, wo_a_in, c.o_lora);
        const wo_b_i8 = trunkProjInt8Active(c, wo_b_in, c.dim);
        const wo_a_dec = decodedTrunkWeight(c, L, wo_a_in, c.o_lora, c.o_groups);
        const wo_b_dec = decodedTrunkWeight(c, L, wo_b_in, c.dim, 1);
        const wo_a_prep = prepPeakBytes(wo_a_i8, L, H * hd);
        const wo_b_prep = prepPeakBytes(wo_b_i8, L, wo_b_in);
        const wo_a_fused_i8 = wo_a_i8 and wo_a_dec > 0;
        const wo_a_peak = flat_bytes + stqProjPeak(wo_a_prep, wo_a_dec, oa_bytes, wo_a_fused_i8);
        // `linearGroupedRows` (`denseNaxI8FastFused(..., row_major = true)`) writes `mid` directly without a separate `oa`.
        const wo_b_peak = oa_bytes + (if (wo_a_fused_i8) @as(u64, 0) else mid_bytes) + stqProjPeak(wo_b_prep, wo_b_dec, wo_b_out, wo_b_i8 and wo_b_dec > 0);
        out.bytes += @max(wo_a_peak, wo_b_peak);
    } else {
        const wo_b_in: u64 = c.o_groups * c.o_lora;
        const wo_b_scratch = if (mxfp8_int8 and wo_b_in % 64 == 0 and fp8_int8_nax.takesMxfp8Dims(L, wo_b_in, c.dim)) fp8_int8_nax.scratchBytes(L, wo_b_in) else 0;
        const wo_a_in: u64 = H * hd / c.o_groups;
        const wo_a_scratch = if (mxfp8_int8 and wo_a_in >= 1024 and wo_a_in % 64 == 0 and fp8_int8_nax.takesMxfp8BatchedDims(L, wo_a_in, c.o_lora)) fp8_int8_nax.scratchBytesBatched(c.o_groups, L, wo_a_in) else 0;
        out.bytes += @max(oa_bytes + wo_a_scratch, oa_bytes + mid_bytes + wo_b_out + wo_b_scratch);
    }
    const last_heads = if (grouped) 0 else pool_class.poolBytes(@intCast((L - last) * H * hd * act));
    // Fused NAX attention hoists FP4 compressed KV dequant (`dequantCompFp4`) whenever `L * K >= 4 * nc` and
    // `nc <= default_hoist_fp4_max_nc` (in `hoist_sc`, released before `attnOut`), and `fullSpanHeads` joins
    // multi-span picks into `[L, K]` i32 alongside `hoisted_comp`.
    // Clamp `nc` monotonically to `min(default_hoist_fp4_max_nc, L * index_topk / 4)` so request-level upper bounds
    // (`requestBillWith`, `ablationWorkspace`, `chunkCap`) never drop past the hoist cutoff and cover every earlier
    // chunk `seq' <= seq` (Lean: `JoinedVerifyAndMonotonicity.repairedHoistRawBytes_mono_and_covers`).
    const hoist_bytes: u64, const full_span_bytes: u64 = blk: {
        const r: u64 = c.ratios[li];
        if (!fusedHeads(c) or r == 0) break :blk .{ 0, 0 };
        const nc = (p0 + L) / r;
        const K_max = @min(@as(u64, c.index_topk), nc);
        const nc_eff = @min(nc, @min(default_hoist_fp4_max_nc, (L * @as(u64, c.index_topk)) / 4));
        // `sym_i8` attends directly on stored int8 KV with zero hoisting allocation.
        const hb: u64 = if (!c.comp_i8 and L > 16 and c.index_topk > 0 and nc_eff > 0)
            pool_class.poolBytes(@intCast(nc_eff * hd * act))
        else
            0;
        var fs: Tally = .{};
        if (n_spans > 1 and K_max > 0) {
            const lo = if (p0 >= c.window - 1) p0 - (c.window - 1) else 0;
            const wk = p0 + L - lo;
            if (lo < p0) {
                fs.t(1, (p0 - lo) * hd * act);
                fs.t(1, (p0 - lo) * i32b);
                fs.t(1, wk * hd * act);
            }
            fs.t(1, L * K_max * i32b);
        }
        break :blk .{ hb, fs.bytes };
    };
    // `fullSpanHeads` hoists indexer `iw.wq_b` + `ropeQ` (in child `q_sc` so `raw_q` frees before spans) and `wts_all`
    // across all `n_spans > 1` spans inside `pre_sc`, then releases `pre_sc` before `fsc` runs `tryHoistFp4Comp`.
    const pre_q_peak: u64, const pre_span_peak: u64 = blk: {
        const r: u64 = c.ratios[li];
        if (!fusedHeads(c) or n_spans <= 1 or !c.isIndexSource(li) or r == 0 or (p0 + L) / r == 0) break :blk .{ 0, 0 };
        const ih: u64 = c.index_heads;
        const ihd: u64 = c.index_head_dim;
        const idx_out: u64 = ih * ihd;
        const raw_q_bytes = pool_class.poolBytes(@intCast(L * idx_out * act));
        const q_all_bytes = pool_class.poolBytes(@intCast(L * idx_out * f32b));
        const wts_all_bytes = pool_class.poolBytes(@intCast(L * ih * act));
        const iw_proj_peak: u64 = if (c.trunk_dec != null) blk_iw: {
            const idx_i8 = trunkProjInt8Active(c, c.q_lora, idx_out);
            const idx_dec = decodedTrunkWeight(c, L, c.q_lora, idx_out, 1);
            break :blk_iw stqProjPeak(prepPeakBytes(idx_i8, L, c.q_lora), idx_dec, raw_q_bytes, idx_i8 and idx_dec > 0);
        } else blk_fp8: {
            const idx_scratch = if (mxfp8_int8 and c.q_lora % 64 == 0 and fp8_int8_nax.takesMxfp8Dims(L, c.q_lora, idx_out))
                fp8_int8_nax.scratchBytes(L, c.q_lora)
            else
                0;
            break :blk_fp8 raw_q_bytes + idx_scratch;
        };
        break :blk .{ @max(iw_proj_peak, raw_q_bytes + q_all_bytes), q_all_bytes + wts_all_bytes + span_hoisted };
    };
    const span_peak = @max(@max(pre_q_peak, pre_span_peak), hoist_bytes + @max(span, full_span_bytes));
    return @max(@max(wq_a_peak, wq_b_peak), t.bytes + heads.bytes + @max(span_peak, last_heads + out.bytes));
}

/// Peak transient bytes inside `exl3.linear.run` / `linearGroupedRows` for one STQ projection:
/// fused decode-once INT8 (`denseNaxI8FastFused`) holds `prepared` + `w` (`dec`) + output (no separate `inner`),
/// while unfused paths hold `prepared` + `inner` + `max(dec, output)`.
pub fn stqProjPeak(prep: u64, dec: u64, out_bytes: u64, fused_i8: bool) u64 {
    return if (fused_i8)
        prep + dec + out_bytes
    else
        prep + out_bytes + @max(dec, out_bytes);
}

/// Transient decoded bank allocated once for `Stq.apply` / `Stq.applyGrouped` / `linearGroupedRows`:
/// 1-byte `int8` via `decodeDenseI8` when dense INT8 fast is active (`L >= DENSE_I8_FAST_MIN_ROWS`, up to `2 * trunk_decoded_max_weights`),
/// or 2-byte `f16` via `trunk_gemm.decodeDense` on the FP16 path (`L >= DECODED_MIN_ROWS`, up to `trunk_decoded_max_weights`).
pub fn decodedTrunkWeight(c: anytype, L: u64, in_dim: u64, out_dim: u64, groups: u64) u64 {
    const weights = groups * in_dim * out_dim;
    if (trunkProjInt8Active(c, in_dim, out_dim)) return decodedI8Weight(c, L, weights, trunk_decoded_max_weights);
    return decodedWeight(c, L, weights, trunk_decoded_max_weights);
}

/// Transient decoded bank allocated once for `rate_groups.sharedGemm`:
/// 1-byte `int8` via `decodeDenseI8` when dense INT8 fast is active (`L >= DENSE_I8_FAST_MIN_ROWS`, up to `2 * DECODED_MAX_WEIGHTS`),
/// or 2-byte `f16` via `trunk_gemm.decodeDense` on the FP16 path (`L >= DECODED_MIN_ROWS`, up to `DECODED_MAX_WEIGHTS`).
pub fn decodedSharedWeight(c: anytype, L: u64, weights: u64) u64 {
    if (sharedInt8Active(c)) return decodedI8Weight(c, L, weights, sushi_trellis.trunk_gemm.DECODED_MAX_WEIGHTS);
    return decodedWeight(c, L, weights, sushi_trellis.trunk_gemm.DECODED_MAX_WEIGHTS);
}

fn decodedI8Weight(c: anytype, L: u64, weights: u64, max_weights: u64) u64 {
    if (c.trunk_dec == null or !sushi_trellis.kernels.denseI8FastEnabled()) return 0;
    if (L < @as(u64, @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS)) or weights > 2 * max_weights) return 0;
    return pool_class.poolBytes(@intCast(weights));
}

fn decodedWeight(c: anytype, L: u64, weights: u64, max_weights: u64) u64 {
    if (c.trunk_dec == null or L < @as(u64, @intCast(sushi_trellis.trunk_gemm.DECODED_MIN_ROWS)) or weights > max_weights) return 0;
    return pool_class.poolBytes(@intCast(weights * 2));
}

/// Whether the wide heads come from the one-pass kernel with its store's epilogue (`attnFusedFits`, `attnEpilogueFits`).
pub fn fusedHeads(c: anytype) bool {
    return c.heads % 16 == 0 and c.head_dim % 256 == 0 and (c.heads * c.head_dim / c.o_groups) % 32 == 0;
}

/// The groups a ratio-`r` compressor closes over `L` rows at the worst phase of its cycle: `r - 1` rows pending.
fn groupsOf(L: u64, r: u64) u64 {
    return (L + r - 1) / r;
}

/// The compressor of a KV source over `L` rows at the worst phase of its cycle: the projections joined to the pending
/// rows and the new pending rows copied out, the pooled latents, the index keys an owner publishes, the roped rows, and
/// their FP4 codes.
fn compress(t: *Tally, c: anytype, li: usize, L: u64) void {
    const r: u64 = c.ratios[li];
    if (r == 0 or !c.isKvSource(li)) return;
    const hd: u64 = c.head_dim;
    const g = groupsOf(L, r);
    if (r == 1) {
        t.t(2, L * hd * act);
    } else {
        t.t(1, L * c.dim * f32b);
        t.t(2, L * hd * f32b);
        t.t(2, (L + r - 1) * hd * f32b);
        openGroup(t, c, li);
        t.t(2, g * r * hd * f32b);
        t.t(1, g * hd * f32b);
        t.t(2, g * hd * act);
    }
    if (c.isOwner(li)) {
        t.t(3, g * c.index_head_dim * act);
        packedRows(t, g, c.index_head_dim, 32);
    }
    t.t(1, g * hd * act);
    compRows(t, c, g);
}

/// One span's scope at its heads' end: the window band, the indexer's scores against every key (or one tile of a
/// streamed scan), the picks, and the head kernel's or the composed core's intermediates.
fn spanBytesWith(c: anytype, li: usize, L: u64, p0: u64, a: u64, grouped: bool, hoisted_pre: bool) u64 {
    const H: u64 = c.heads;
    const hd: u64 = c.head_dim;
    const w: u64 = c.window;
    const b = @min(L, a + attn_span);
    const ls = b - a;
    const lo = if (p0 + a >= w - 1) p0 + a - (w - 1) else 0;
    const wk = p0 + b - lo;
    var t: Tally = .{};
    if (lo < p0) {
        t.t(1, (p0 - lo) * hd * act);
        t.t(1, (p0 - lo) * i32b);
        t.t(1, wk * hd * act);
    }
    t.t(2, wk * i32b);
    t.t(2, ls * i32b);
    t.t(3, ls * wk);
    t.t(1, ls * i32b);
    t.t(3, 4);
    var K: u64 = 0;
    const r: u64 = c.ratios[li];
    if (r > 0) {
        const nb = (p0 + b) / r;
        K = @min(c.index_topk, nb);
        if (c.isIndexSource(li) and nb > 0) {
            const ih: u64 = c.index_heads;
            const ihd: u64 = c.index_head_dim;
            const keys = @min(nb, index_stream_tile);
            if (!hoisted_pre) {
                t.t(1, ls * ih * ihd * act);
                t.t(1, ls * ih * ihd * f32b);
                t.t(1, ls * ih * act);
            }
            t.t(1, 4);
            t.t(1, keys * ihd * act);
            t.t(1, ls * ih * ihd * act);
            t.t(2, 12);
            t.t(1, ls * keys * f32b);
            t.t(1, 4);
            if (nb > index_stream_tile) {
                // The streamed scan's running top-k and its fold: the tile's picks and values, both lists twice as long.
                t.t(4, ls * K * 4);
                t.t(2, ls * 2 * K * 4);
                t.t(2, ls * K * 4);
            }
        }
        if (!fusedHeads(c)) {
            t.t(1, ls * K * hd * act);
            t.t(1, ls * K * i32b);
        }
    }
    if (fusedHeads(c)) {
        t.t(1, 28);
        t.t(2, 4);
        if (!grouped) t.t(1, ls * H * hd * act);
        return t.bytes;
    }
    // `attnCore`: f32 queries and keys, the logits over the window and the picks, the softmax, both products.
    t.t(1, ls * H * hd * f32b);
    t.t(1, wk * hd * f32b);
    t.t(1, ls * H * wk * f32b);
    if (K > 0) {
        t.t(1, ls * K * i32b);
        t.t(2, 4);
        t.t(1, ls * K * hd * act);
        t.t(1, ls * K * hd * f32b);
        t.t(1, ls * H * K * f32b);
        t.t(1, ls * H * (wk + K) * f32b);
        t.t(1, ls * K);
        t.t(1, ls * (wk + K));
    }
    t.t(2, 4);
    t.t(4, ls * H * (wk + K) * f32b);
    t.t(6, ls * H * f32b);
    t.t(if (K > 0) 4 else 2, ls * H * hd * f32b);
    t.t(1, ls * H * hd * act);
    return t.bytes;
}

/// The FFN stage's own scope at its routed chain's fullest.
pub fn routed(c: anytype, L: u64, pools: u64) u64 {
    if (c.expert_dec == null) return fp4Routed(c, L);
    const fused = fusedChainWith(c, L, @min(pools, direct_planes), pools);
    return if (pools > direct_planes) @max(fused, combinedChain(c, L, pools)) else fused;
}

/// `rate_groups.moePrefillSharedFusedFrom` with `p` planes (and `win_pools` window pools): the sort and windows stay live across the call, while each
/// stage frees its inputs as soon as the next begins (`sprep_g`/`sprep_u`, `prep_g`/`prep_u`, `planes`/`sg`/`su`,
/// `smid`, `mid`). On a streamed load (`c.spill_pools`), `gateUpStaged` holds both `prep` buffers until all `2 * p`
/// gate/up planes are queued; on a resident load, `gateUp` frees `prep_g` before the `up` planes allocate.
pub fn fusedChain(c: anytype, L: u64, p: u64) u64 {
    return fusedChainWith(c, L, p, p);
}

fn fusedChainWith(c: anytype, L: u64, p: u64, win_pools: u64) u64 {
    const D: u64 = c.dim;
    const I: u64 = c.moe_inter;
    const n = L * c.top_k;
    const routed_i8 = fusedChainInt8Active(c, L);
    const shared_i8 = sharedInt8Active(c);
    const shared_dec = decodedSharedWeight(c, L, D * I);
    var base: Tally = .{};
    base.t(1, n * i32b);
    base.t(2, n * 4);
    base.t(1, L * 4);
    windows(&base, c, n, win_pools);

    // 1. `prep` + `sharedGemm`: `sprep_g` freed right after `sg`, `sprep_u` right after `su`.
    var prep_sg: Tally = .{};
    prep_sg.prepIf(routed_i8, 2, n, D);
    prep_sg.prepIf(shared_i8, 2, L, D);
    prep_sg.t(1, L * I * act);
    prep_sg.bytes += shared_dec;
    var prep_su: Tally = .{};
    prep_su.prepIf(routed_i8, 2, n, D);
    prep_su.prepIf(shared_i8, 1, L, D);
    prep_su.t(2, L * I * act);
    prep_su.bytes += shared_dec;

    // 2. `gateUp`: staged keeps both `prep`s alongside all `2 * p` planes; filled frees `prep_g` before `up`.
    const gate_up: u64 = if (c.spill_pools) blk: {
        var t: Tally = .{};
        t.prepIf(routed_i8, 2, n, D);
        t.t(2, L * I * act);
        t.t(2 * p, n * I * act);
        break :blk t.bytes;
    } else blk: {
        var gate: Tally = .{};
        gate.prepIf(routed_i8, 2, n, D);
        gate.t(2, L * I * act);
        gate.t(p, n * I * act);
        var up: Tally = .{};
        up.prepIf(routed_i8, 1, n, D);
        up.t(2, L * I * act);
        up.t(2 * p, n * I * act);
        break :blk @max(gate.bytes, up.bytes);
    };

    // 3. `mid_ov`: `2 * p` gate/up planes, `sg`, `su`, `mid`, `smid` (planes and `sg`/`su` freed right after).
    var mid_phase: Tally = .{};
    mid_phase.t(2 * p, n * I * act);
    mid_phase.prepIf(routed_i8, 1, n, I);
    mid_phase.t(2, L * I * act);
    mid_phase.prepIf(shared_i8, 1, L, I);

    // 4a. `sd = sharedGemm(smid)`: `mid`, `smid`, `sd`, plus `shared_dec` (`[D, I]` f16) inside `innerDense`
    // (`smid` freed right after).
    var shared_down: Tally = .{};
    shared_down.prepIf(routed_i8, 1, n, I);
    shared_down.prepIf(shared_i8, 1, L, I);
    shared_down.t(1, L * D * act);
    shared_down.bytes += shared_dec;

    // 4b. `dp = gemmPlanes(mid)`: `mid`, `sd`, `p` down planes (`mid` freed right after).
    var down_phase: Tally = .{};
    down_phase.prepIf(routed_i8, 1, n, I);
    down_phase.t(1, L * D * act);
    down_phase.t(p, n * D * act);

    // 5. `prefillReduce`: `sd`, `p` down planes, f32 output, and scalar.
    var reduce_phase: Tally = .{};
    reduce_phase.t(1, L * D * act);
    reduce_phase.t(p, n * D * act);
    reduce_phase.t(1, L * D * f32b);
    reduce_phase.t(1, 4);

    return base.bytes + @max(
        @max(prep_sg.bytes, prep_su.bytes),
        @max(gate_up, @max(mid_phase.bytes, @max(@max(shared_down.bytes, down_phase.bytes), reduce_phase.bytes))),
    );
}

/// `rate_groups.moePrefillFrom` with `p` pools (fallback when the fused chain declines, e.g. staged fills or
/// `early != null` past `direct_planes`), after the shared expert's op chain (whose scope stays live): each stage frees
/// its inputs as soon as the next begins (`prep0`/`prep1`, `gu_gate`/`gu_up`, `mid`, `d`), and on Cooler `groupedGemm`
/// writes each group in-place into one plane (`gemmPlaneOn`).
pub fn combinedChain(c: anytype, L: u64, p: u64) u64 {
    const D: u64 = c.dim;
    const I: u64 = c.moe_inter;
    const n = L * c.top_k;
    const use_i8 = expertInt8Active(c, L) and @rem(D, 128) == 0 and @rem(I, 128) == 0;
    // When `shared_fold` declines (e.g. staged or multi-plane past `direct_planes`), `applyScored` + `stqRouted*`
    // already hold `local` (`n * i32b`) and `flat` (`n * 4`) in `sc` when `shared.value` runs `sharedExpert`.
    var shared: Tally = .{};
    shared.t(1, n * i32b);
    shared.t(1, n * 4);
    const shared_prefix = shared.bytes;
    sharedOps(&shared, c, L);
    const shared_peak = sharedOpsPeak(c, L, shared_prefix, shared.bytes);
    var base = shared;
    base.t(1, n * 4);
    windows(&base, c, n, p);

    // 1. `gateUpCombined`: staged builds `2 * p` planes then combines into `g`/`u`; filled writes `g` then frees `prep0` before `u`.
    const gate_up: u64 = if (c.spill_pools) blk: {
        var staged_gemm: Tally = .{};
        staged_gemm.prepIf(use_i8, 2, n, D);
        staged_gemm.t(2 * p, n * I * act);
        var combine_gu: Tally = .{};
        combine_gu.t(2 * p + 2, n * I * act);
        break :blk @max(staged_gemm.bytes, combine_gu.bytes);
    } else blk: {
        var gate: Tally = .{};
        gate.prepIf(use_i8, 2, n, D);
        gate.t(1, n * I * act);
        var up: Tally = .{};
        up.prepIf(use_i8, 1, n, D);
        up.t(2, n * I * act);
        break :blk @max(gate.bytes, up.bytes);
    };

    // 2. `midSwigluPrepWithLimit`: `gu_gate`, `gu_up`, `mid`.
    var mid_phase: Tally = .{};
    mid_phase.t(2, n * I * act);
    mid_phase.prepIf(use_i8, 1, n, I);

    // 3. `d = groupedGemm(mid)`: `mid` + one combined down plane on Cooler (`gemmPlaneOn`).
    var down_phase: Tally = .{};
    down_phase.prepIf(use_i8, 1, n, I);
    down_phase.t(1, n * D * act);

    // 4. `finishSortedInverse(d)`: `d` + bf16 output (and after `d` is freed, `y` + f32 casts + sum).
    var finish_d: Tally = .{};
    finish_d.t(1, n * D * act);
    finish_d.t(1, L * D * act);
    var finish_add: Tally = .{};
    finish_add.t(1, L * D * act);
    finish_add.t(3, L * D * f32b);

    const routed_peak = base.bytes + @max(gate_up, @max(mid_phase.bytes, @max(down_phase.bytes, @max(finish_d.bytes, finish_add.bytes))));
    return @max(shared_peak, routed_peak);
}

/// The window table of `p` pools over `n` sorted rows, and each row's inverse and local slot.
fn windows(t: *Tally, c: anytype, n: u64, p: u64) void {
    t.t(2, (p * ((n + gemm_win - 1) / gemm_win) + c.experts) * 4);
    t.t(2, n * 4);
}

/// The shared expert as ops: gate and up, eight f32 rows of the clamped SwiGLU, its bf16 rows, the down projection.
pub fn sharedOps(t: *Tally, c: anytype, L: u64) void {
    const I: u64 = c.moe_inter;
    t.t(2, L * I * act);
    t.t(8, L * I * f32b);
    t.t(1, L * I * act);
    t.t(1, L * c.dim * act);
    t.t(3, 4);
}

/// Peak during `sharedExpert`:
/// - With `c.trunk_dec`: `ly.shared[2]` (`I -> D`) routes through `exl3.linear.run`, keeping `prepared` (`[L, I]`)
///   and `inner` (`[L, D]`) live alongside the decoded f16 weight (`decodedTrunkWeight`) or `finishIndexedAs`'s output.
/// - Without `c.trunk_dec` (MXFP8 trunk): `ly.shared[0..1]` (`D -> I`) and `ly.shared[2]` (`I -> D`) hold their
///   `fp8_int8_nax` activation scratch (`xq` + `xs`) whenever `takesMxfp8Dims` applies at width `L`.
pub fn sharedOpsPeak(c: anytype, L: u64, prefix_bytes: u64, shared_bytes: u64) u64 {
    const D: u64 = c.dim;
    const I: u64 = c.moe_inter;
    if (c.trunk_dec == null) {
        if (fp8_block.shared().reference_route or !fp8_int8_nax.takesMxfp8(@intCast(L))) return shared_bytes;
        const gu_scratch: u64 = if (D % 64 == 0 and fp8_int8_nax.takesMxfp8Dims(L, D, I))
            fp8_int8_nax.scratchBytes(L, D)
        else
            0;
        const down_scratch: u64 = if (I % 64 == 0 and fp8_int8_nax.takesMxfp8Dims(L, I, D))
            fp8_int8_nax.scratchBytes(L, I)
        else
            0;
        const gu_peak = prefix_bytes + 2 * pool_class.poolBytes(@intCast(L * I * act)) + gu_scratch;
        return @max(gu_peak, shared_bytes + down_scratch);
    }
    const down_i8 = trunkProjInt8Active(c, I, D);
    const down_dec = decodedTrunkWeight(c, L, I, D, 1);
    const down_prep = prepPeakBytes(down_i8, L, I);
    return if (down_i8 and down_dec > 0)
        shared_bytes + down_prep + down_dec
    else
        shared_bytes + down_prep + @max(down_dec, pool_class.poolBytes(@intCast(L * D * act)));
}

/// `moeWide` over FP4 experts beside the shared expert's ops: the slots, the sort and its inverse, the gathered rows,
/// the gate, up, SwiGLU and down rows over every sorted row, and the combined sum.
fn fp4Routed(c: anytype, L: u64) u64 {
    const D: u64 = c.dim;
    const I: u64 = c.moe_inter;
    const n = L * c.top_k;
    var shared: Tally = .{};
    sharedOps(&shared, c, L);
    const shared_peak = sharedOpsPeak(c, L, 0, shared.bytes);
    var t = shared;
    t.t(6, n * 4);
    t.t(1, n * D * act);
    t.t(3, n * I * act);
    t.t(1, n * D * act);
    t.t(1, L * D * act);
    return @max(shared_peak, t.bytes);
}
