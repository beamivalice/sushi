//! The bytes a wide forward (more rows than a verify block) holds in the engine's pool at its fullest, tensor by tensor
//! from the shapes the forward makes, each at its pool size class. A layer's intermediates live in its scope to the
//! layer's end, and its attention's and its routed sum's in child scopes of their own, so the fullest point is the end
//! of one layer's attention or of its routed chain, at the layer that holds the most. `Config.forwardCap` bills it.
const sushi_trellis = @import("sushi_trellis");
const fp8_block = @import("../fp8_block.zig");
const fp8_int8_nax = @import("../fp8_int8_nax.zig");
const pool_class = @import("../tensor/pool_class.zig");
const cfg_mod = @import("dsv41_config.zig");
const Config = cfg_mod.Config;

/// The arms `c` bills: a config no parse or load gave them is a bug, never this GPU's guess.
fn armsOf(c: *const Config) cfg_mod.WideArms {
    return c.wide_arms orelse @panic("dsv41: a wide forward priced on a config with no arms (Config.wide_arms)");
}

/// The activation dtype's bytes: the streams, the projections and the routed chain's planes are bf16 or f16.
const act: u64 = 2;
const f32b: u64 = 4;
const i32b: u64 = 4;
/// Rows a window of the routed chain's sorted GEMM covers.
const gemm_win: u64 = @intCast(sushi_trellis.kernels.GEMM_WINDOW_ROWS);
/// The pools the fused routed chain binds; a route over more takes the combined chain.
const direct_planes: u64 = sushi_trellis.rate_groups.DIRECT_PLANES;

/// Sums tensors at their pool size class.
const Tally = struct {
    bytes: u64 = 0,

    fn t(self: *Tally, count: u64, len: u64) void {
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

fn trunkInt8Active(c: *const Config) bool {
    return c.trunk_dec != null and sushi_trellis.kernels.int8PrefillActive();
}

fn trunkProjInt8Active(c: *const Config, in_dim: u64, out_dim: u64) bool {
    return trunkInt8Active(c) and @rem(in_dim, 128) == 0 and @rem(out_dim, 128) == 0;
}

fn expertInt8Active(c: *const Config) bool {
    return c.expert_dec != null and sushi_trellis.kernels.int8MoeActive();
}

fn sharedInt8Active(c: *const Config) bool {
    return trunkProjInt8Active(c, c.dim, c.moe_inter);
}

fn fusedChainInt8Active(c: *const Config) bool {
    return sharedInt8Active(c) and expertInt8Active(c);
}

fn prepPeakBytes(active: bool, rows: u64, cols: u64) u64 {
    var pt: Tally = .{};
    pt.prepIf(active, 1, rows, cols);
    return pt.bytes;
}

/// The most the pool holds in use over one wide forward of `rows` rows ending at position `seq`, past what was in
/// use when it began: the widest layer's peak.
pub fn bytes(c: *const Config, rows: u64, seq: u64) u64 {
    // A streamed route reads each rate group from its cache pool and its spill pool: the routing worst case. A resident
    // plan's route reads the cache pools alone.
    return bytesAt(c, rows, seq, (if (c.spill_pools) @as(u64, 2) else 1) * @as(u64, c.rate_groups));
}

/// `bytes` with the routed chain of STQ experts over `pools` pools.
pub fn bytesAt(c: *const Config, rows: u64, seq: u64, pools: u64) u64 {
    return bytesFor(c, rows, seq, pools, false);
}

pub fn ablatedBytes(c: *const Config, rows: u64, seq: u64) u64 {
    const pools: u64 = if (c.spill_pools) 2 else 1;
    return bytesFor(c, rows, seq, pools * c.rate_groups, true);
}

fn bytesFor(c: *const Config, rows: u64, seq: u64, pools: u64, ablated: bool) u64 {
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
fn layerPeak(c: *const Config, li: usize, rows: u64, p0: u64, pools: u64, ablated: bool) u64 {
    // CED: a chunk wider than the window runs the decoder over its last `window` rows.
    const split = c.cedSplit();
    const L = if (split != null and li >= split.? and rows > c.window) c.window else rows;
    var base: Tally = .{};
    passHeld(&base, c, li, rows, p0);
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
    return base.bytes + @max(attn, ffn.bytes + @max(bias.bytes, routed(c, L, pools), last.bytes));
}

/// The split layer's compressor over every row of a CED chunk, before the decoder keeps its last rows.
fn cedCompressPeak(c: *const Config, split: usize, rows: u64, p0: u64) u64 {
    var t: Tally = .{};
    passHeld(&t, c, split, rows, p0);
    hcPre(&t, c, rows, false);
    compress(&t, c, split, rows);
    return t.bytes;
}

/// What the pass holds while layer `li` runs: the streams the pipeline keeps in flight, the collapse weights, each
/// Engram layer's rows read so far, the positions and picks the layers share, the state rows the layers so far
/// appended, and the trellis GEMM's row tables.
fn passHeld(t: *Tally, c: *const Config, li: usize, rows: u64, p0: u64) void {
    const hc: u64 = c.hc_mult;
    if (rows > 1 and c.non_bos_mask.has_any) t.t(1, rows);
    t.t(@max(1, @min(li, cfg_mod.prefill_pipe_depth)), rows * hc * c.dim * act);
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
        while (a < rows) : (a += cfg_mod.attn_span) {
            const ls = @min(cfg_mod.attn_span, rows - a);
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
        if (c.isKvSource(l)) packedRows(t, groups, c.head_dim, 16);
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
            const ls = @min(rows, cfg_mod.attn_span);
            const swins = (ls + gemm_win - 1) / gemm_win;
            t.t(1, ls * i32b);
            t.t(2, swins * i32b);
        }
    }
}

/// A ratio > 1 compressor's open group, which a wide forward copies out of its projections: `[r - 1, hd]` f32 twice,
/// at the worst phase.
fn openGroup(t: *Tally, c: *const Config, l: usize) void {
    const r: u64 = c.ratios[l];
    if (r > 1 and c.isKvSource(l)) t.t(2, (r - 1) * c.head_dim * f32b);
}

/// FP4 codes `[n, w/2]` and one scale byte per `group`.
fn packedRows(t: *Tally, n: u64, w: u64, group: u64) void {
    t.t(1, n * w / 2);
    t.t(1, n * w / group);
}

/// The gated write of the n-gram rows (`engramApply`): `wkv`'s keys and value (over the bf16 rows `passHeld`
/// already dequantized) and the new stream; the gate kernel's three constants, or the op chain's eight f32 copies
/// of the stream, the f32 value, sixteen per-copy f32 scalars, the sign mask and four constants.
fn engramWrite(t: *Tally, c: *const Config, L: u64, ablated: bool) void {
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
fn expandChain(t: *Tally, c: *const Config, L: u64) void {
    if (armsOf(c).expand_fused) return;
    expandOps(t, c, L);
}

fn expandOps(t: *Tally, c: *const Config, L: u64) void {
    t.t(4, L * c.hc_mult * c.dim * f32b);
    t.t(1, L * c.dim * f32b);
}

// project: cast, dot, scaled dot, delta, subtraction and cast back. The Engram value is already f32.
fn projectWrite(t: *Tally, c: *const Config, L: u64, input_f32: bool) void {
    t.t(1, c.dim * @as(u64, f32b));
    t.t(1, f32b);
    t.t(2, L * f32b);
    t.t(if (input_f32) 2 else 3, L * c.dim * f32b);
    if (!input_f32) t.t(1, L * c.dim * act);
}

/// A joined projection allocates per span, then concatenates the outputs. Price each span at its own size class.
pub fn joinedProjectionBytes(c: *const Config, rows: u64) u64 {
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
pub fn joinedProjectionSpanBound(c: *const Config, n: u64, total: u64, max_w: u64) u64 {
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
fn hcPreNaxActive(c: *const Config) bool {
    return armsOf(c).grouped_heads and c.hc_mult == 4 and c.dim > 0 and c.dim <= 8192 and c.dim % 32 == 0 and (4 * c.dim) % 64 == 0 and sushi_trellis.device.current().has(.matrix_g17);
}

/// Whether `gateLogitsNax` serves wide router logits directly from BF16 without casting `[L, D]` / `[E, D]` to f32.
fn gateNaxActive(c: *const Config) bool {
    return armsOf(c).grouped_heads and c.experts <= 1024 and c.dim > 0 and c.dim % 8 == 0 and sushi_trellis.device.current().has(.matrix_g17);
}

/// A stage's hyper-connection mixes on a wide block: `[L, (2 + hc) hc]` mixes (freed inside `hcPreNax`/`hcPreExNax`
/// when NAX wide HC serves), the split, the normed input, its eps; with `expand`, the stream expanded by the
/// attention's output first, with the expand's chain (`expandChain`), which the layer's scope holds to its end.
fn hcPre(t: *Tally, c: *const Config, L: u64, expand: bool) void {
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
fn router(t: *Tally, c: *const Config, L: u64) void {
    const E: u64 = c.experts;
    if (gateNaxActive(c)) {
        t.t(1, L * E * f32b);
    } else {
        t.t(1, L * c.dim * f32b);
        t.t(1, E * c.dim * f32b);
        const T = cfg_mod.gate_tile_rows;
        var lo: u64 = 0;
        while (lo < L) : (lo += T) t.t(1, @min(T, L - lo) * E * f32b);
        if (L > T) t.t(1, L * E * f32b);
    }
    t.t(2, L * c.top_k * 4);
    t.t(1, 4);
}

/// The attention's own scope at its fullest: the end of its last span's heads, or of its output projections.
fn attention(c: *const Config, li: usize, L: u64, p0: u64) u64 {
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
    const n_spans = (L + cfg_mod.attn_span - 1) / cfg_mod.attn_span;
    const last = (n_spans - 1) * cfg_mod.attn_span;
    const grouped = armsOf(c).grouped_heads and fusedHeads(c) and c.rope_dim > 0;
    // Every span's heads stay to the output projections.
    var heads: Tally = .{};
    var span: u64 = 0;
    if (grouped) {
        heads.t(1, L * H * hd * act);
        var start: u64 = 0;
        while (start < L) : (start += cfg_mod.attn_span) {
            span = @max(span, spanBytes(c, li, L, p0, start, true));
        }
    } else {
        var a: u64 = 0;
        while (a < last) : (a += cfg_mod.attn_span) heads.t(1, cfg_mod.attn_span * H * hd * act);
        span = spanBytes(c, li, L, p0, last, false);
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
        const nc_eff = @min(nc, @min(cfg_mod.default_hoist_fp4_max_nc, (L * @as(u64, c.index_topk)) / 4));
        const hb: u64 = if (L > 16 and c.index_topk > 0 and nc_eff > 0)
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
    const span_peak = hoist_bytes + @max(span, full_span_bytes);
    return @max(@max(wq_a_peak, wq_b_peak), t.bytes + heads.bytes + @max(span_peak, last_heads + out.bytes));
}

/// Peak transient bytes inside `exl3.linear.run` / `linearGroupedRows` for one STQ projection:
/// fused decode-once INT8 (`denseNaxI8FastFused`) holds `prepared` + `w` (`dec`) + output (no separate `inner`),
/// while unfused paths hold `prepared` + `inner` + `max(dec, output)`.
fn stqProjPeak(prep: u64, dec: u64, out_bytes: u64, fused_i8: bool) u64 {
    return if (fused_i8)
        prep + dec + out_bytes
    else
        prep + out_bytes + @max(dec, out_bytes);
}

/// Transient decoded bank allocated once for `Stq.apply` / `Stq.applyGrouped` / `linearGroupedRows`:
/// 1-byte `int8` via `decodeDenseI8` when dense INT8 fast is active (`L >= DENSE_I8_FAST_MIN_ROWS`, up to `2 * (1 << 26)` weights),
/// or 2-byte `f16` via `trunk_gemm.decodeDense` on the FP16 path (`L >= DECODED_MIN_ROWS`, up to `1 << 26` weights).
fn decodedTrunkWeight(c: *const Config, L: u64, in_dim: u64, out_dim: u64, groups: u64) u64 {
    const weights = groups * in_dim * out_dim;
    if (trunkProjInt8Active(c, in_dim, out_dim)) return decodedI8Weight(c, L, weights, 1 << 26);
    return decodedWeight(c, L, weights, 1 << 26);
}

/// Transient decoded bank allocated once for `rate_groups.sharedGemm`:
/// 1-byte `int8` via `decodeDenseI8` when dense INT8 fast is active (`L >= DENSE_I8_FAST_MIN_ROWS`, up to `2 * DECODED_MAX_WEIGHTS`),
/// or 2-byte `f16` via `trunk_gemm.decodeDense` on the FP16 path (`L >= DECODED_MIN_ROWS`, up to `DECODED_MAX_WEIGHTS`).
fn decodedSharedWeight(c: *const Config, L: u64, weights: u64) u64 {
    if (sharedInt8Active(c)) return decodedI8Weight(c, L, weights, sushi_trellis.trunk_gemm.DECODED_MAX_WEIGHTS);
    return decodedWeight(c, L, weights, sushi_trellis.trunk_gemm.DECODED_MAX_WEIGHTS);
}

fn decodedI8Weight(c: *const Config, L: u64, weights: u64, max_weights: u64) u64 {
    if (c.trunk_dec == null or !sushi_trellis.kernels.denseI8FastEnabled()) return 0;
    if (L < @as(u64, @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS)) or weights > 2 * max_weights) return 0;
    return pool_class.poolBytes(@intCast(weights));
}

fn decodedWeight(c: *const Config, L: u64, weights: u64, max_weights: u64) u64 {
    if (c.trunk_dec == null or L < @as(u64, @intCast(sushi_trellis.trunk_gemm.DECODED_MIN_ROWS)) or weights > max_weights) return 0;
    return pool_class.poolBytes(@intCast(weights * 2));
}

/// Whether the wide heads come from the one-pass kernel with its store's epilogue (`attnFusedFits`, `attnEpilogueFits`).
fn fusedHeads(c: *const Config) bool {
    return c.heads % 16 == 0 and c.head_dim % 256 == 0 and (c.heads * c.head_dim / c.o_groups) % 32 == 0;
}

/// The groups a ratio-`r` compressor closes over `L` rows at the worst phase of its cycle: `r - 1` rows pending.
fn groupsOf(L: u64, r: u64) u64 {
    return (L + r - 1) / r;
}

/// The compressor of a KV source over `L` rows at the worst phase of its cycle: the projections joined to the pending
/// rows and the new pending rows copied out, the pooled latents, the index keys an owner publishes, the roped rows, and
/// their FP4 codes.
fn compress(t: *Tally, c: *const Config, li: usize, L: u64) void {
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
    packedRows(t, g, hd, 16);
}

/// One span's scope at its heads' end: the window band, the indexer's scores against every key (or one tile of a
/// streamed scan), the picks, and the head kernel's or the composed core's intermediates.
fn spanBytes(c: *const Config, li: usize, L: u64, p0: u64, a: u64, grouped: bool) u64 {
    const H: u64 = c.heads;
    const hd: u64 = c.head_dim;
    const w: u64 = c.window;
    const b = @min(L, a + cfg_mod.attn_span);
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
            const keys = @min(nb, cfg_mod.index_stream_tile);
            t.t(1, ls * ih * ihd * act);
            t.t(1, ls * ih * ihd * f32b);
            t.t(1, ls * ih * act);
            t.t(1, 4);
            t.t(1, keys * ihd * act);
            t.t(1, ls * ih * ihd * act);
            t.t(2, 12);
            t.t(1, ls * keys * f32b);
            t.t(1, 4);
            if (nb > cfg_mod.index_stream_tile) {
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
fn routed(c: *const Config, L: u64, pools: u64) u64 {
    if (c.expert_dec == null) return fp4Routed(c, L);
    const fused = fusedChain(c, L, @min(pools, direct_planes));
    return if (pools > direct_planes) @max(fused, combinedChain(c, L, pools)) else fused;
}

/// `rate_groups.moePrefillSharedFusedFrom` with `p` pools: the sort and windows stay live across the call, while each
/// stage frees its inputs as soon as the next begins (`sprep_g`/`sprep_u`, `prep_g`/`prep_u`, `planes`/`sg`/`su`,
/// `smid`, `mid`). On a streamed load (`c.spill_pools`), `gateUpStaged` holds both `prep` buffers until all `2 * p`
/// gate/up planes are queued; on a resident load, `gateUp` frees `prep_g` before the `up` planes allocate.
fn fusedChain(c: *const Config, L: u64, p: u64) u64 {
    const D: u64 = c.dim;
    const I: u64 = c.moe_inter;
    const n = L * c.top_k;
    const routed_i8 = fusedChainInt8Active(c);
    const shared_i8 = sharedInt8Active(c);
    const shared_dec = decodedSharedWeight(c, L, D * I);
    var base: Tally = .{};
    base.t(1, n * i32b);
    base.t(2, n * 4);
    base.t(1, L * 4);
    windows(&base, c, n, p);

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

/// `rate_groups.moePrefillFrom` with `p` pools (more than the fused chain binds), after the shared expert's op chain
/// (whose scope stays live): each stage frees its inputs as soon as the next begins (`prep0`/`prep1`, `gu_gate`/`gu_up`,
/// `mid`, `d`), and on Cooler `groupedGemm` writes each group in-place into one plane (`gemmPlaneOn`).
fn combinedChain(c: *const Config, L: u64, p: u64) u64 {
    const D: u64 = c.dim;
    const I: u64 = c.moe_inter;
    const n = L * c.top_k;
    const use_i8 = expertInt8Active(c) and @rem(D, 128) == 0 and @rem(I, 128) == 0;
    // When `shared_fold` declines at `p > direct_planes`, `applyScored` + `stqRouted*` already hold `local` (`n * i32b`)
    // and `flat` (`n * 4`) in `sc` when `shared.value` runs `sharedExpert`.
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
fn windows(t: *Tally, c: *const Config, n: u64, p: u64) void {
    t.t(2, (p * ((n + gemm_win - 1) / gemm_win) + c.experts) * 4);
    t.t(2, n * 4);
}

/// The shared expert as ops: gate and up, eight f32 rows of the clamped SwiGLU, its bf16 rows, the down projection.
fn sharedOps(t: *Tally, c: *const Config, L: u64) void {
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
fn sharedOpsPeak(c: *const Config, L: u64, prefix_bytes: u64, shared_bytes: u64) u64 {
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
fn fp4Routed(c: *const Config, L: u64) u64 {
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

test "dsv41 wide attention prices one grouped head buffer across prefill spans" {
    const std = @import("std");
    const c = try cfg_mod.releaseStqForTest();
    const rows = 8192;
    const input_bytes = rows * (2 * 1280 + 2 * 512 + 64 * 512) * 2 + 2 * pool_class.page_bytes;
    const head_bytes = rows * 64 * 512 * 2;
    const oa_bytes = pool_class.poolBytes(@intCast(rows * 8 * 1024 * 2));
    const wo_b_out = pool_class.poolBytes(@intCast(rows * 5120 * 2));
    const wo_a_i8 = trunkInt8Active(&c);
    const wo_a_dec = decodedTrunkWeight(&c, rows, 4096, 1024, 8);
    const wo_b_dec = decodedTrunkWeight(&c, rows, 8 * 1024, 5120, 1);
    const wo_a_fused_i8 = wo_a_i8 and wo_a_dec > 0;
    const wo_a_peak = stqProjPeak(prepPeakBytes(wo_a_i8, rows, 64 * 512), wo_a_dec, oa_bytes, wo_a_fused_i8);
    const wo_b_peak = (if (wo_a_fused_i8) oa_bytes else 2 * oa_bytes) + stqProjPeak(prepPeakBytes(wo_a_i8, rows, 8 * 1024), wo_b_dec, wo_b_out, wo_a_i8 and wo_b_dec > 0);
    try std.testing.expectEqual(@as(u64, input_bytes + head_bytes + @max(wo_a_peak, wo_b_peak)), attention(&c, 0, rows, 0));
    // Below DENSE_I8_FAST_MIN_ROWS (32), decoded dense does not run; on release STQ with INT8 fast active,
    // L >= 32 bills 1-byte decoded int8 weight while routed still dominates attention for L >= 1024.
    try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&c, @as(u64, @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS)) - 1, 8 * 1024, 5120, 1));
    if (trunkInt8Active(&c) and sushi_trellis.kernels.denseI8FastEnabled()) {
        try std.testing.expectEqual(pool_class.poolBytes(8 * 1024 * 5120), decodedTrunkWeight(&c, 512, 8 * 1024, 5120, 1));
    } else {
        try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&c, 512, 8 * 1024, 5120, 1));
    }
    for ([_]u64{ 1024, 2048, 8192 }) |L| {
        try std.testing.expect(attention(&c, 0, L, 0) < routed(&c, L, c.rate_groups));
    }
    // At small wide prefill widths (L = 33..128) under dense INT8 fast, attention bills the 40 MiB decoded int8 weight
    // scratch of `wq_b` (`1280 * 32768`) and `wo_b` (`8192 * 5120`), so `bytes(&c, L, L)` never under-bills `decodeDenseI8`.
    if (trunkInt8Active(&c) and sushi_trellis.kernels.denseI8FastEnabled()) {
        const dec_40m = pool_class.poolBytes(8 * 1024 * 5120);
        for ([_]u64{ 33, 64, 96, 128 }) |L| {
            try std.testing.expect(attention(&c, 0, L, 0) > dec_40m);
            try std.testing.expect(bytes(&c, L, L) >= attention(&c, 0, L, 0));
        }
    }
}

test "dsv41 wide routed prices trunk_dec sharedGemm decoded f16 weight in fusedChain and combinedChain" {
    const std = @import("std");
    const L: u64 = @intCast(sushi_trellis.trunk_gemm.DECODED_MIN_ROWS);

    var fused_cfg = try cfg_mod.releaseStqForTest();
    fused_cfg.top_k = 1;
    fused_cfg.spill_pools = false;
    fused_cfg.rate_groups = 1;
    const D: u64 = fused_cfg.dim;
    const I: u64 = fused_cfg.moe_inter;
    const was_i8 = sushi_trellis.kernels.int8_prefill_force;
    defer sushi_trellis.kernels.int8_prefill_force = was_i8;
    const was_moe = sushi_trellis.kernels.int8_moe_force;
    defer sushi_trellis.kernels.int8_moe_force = was_moe;
    const was_fast = sushi_trellis.kernels.dense_i8_fast_force;
    defer sushi_trellis.kernels.dense_i8_fast_force = was_fast;
    const expected_dec = pool_class.poolBytes(@intCast(D * I * 2));
    const expected_i8_dec = pool_class.poolBytes(@intCast(D * I));
    const min_i8: u64 = @intCast(sushi_trellis.kernels.DENSE_I8_FAST_MIN_ROWS);
    // With NAX + dense INT8 fast active (default), both trunk and shared expert bill 1-byte decoded int8 scratch from
    // L >= DENSE_I8_FAST_MIN_ROWS (32); disabling dense_i8_fast drops both to zero-scratch on-the-fly INT8, and
    // without NAX or with INT8 disabled, both keep 2-byte FP16 decoded scratch from L >= DECODED_MIN_ROWS (1024).
    {
        const nax = sushi_trellis.device.forceMatrix(true);
        defer nax.end();
        sushi_trellis.kernels.int8_prefill_force = true;
        sushi_trellis.kernels.dense_i8_fast_force = true;
        sushi_trellis.kernels.int8_moe_force = false;
        try std.testing.expectEqual(expected_i8_dec, decodedSharedWeight(&fused_cfg, L, D * I));
        try std.testing.expectEqual(expected_i8_dec, decodedTrunkWeight(&fused_cfg, L, I, D, 1));
        try std.testing.expectEqual(expected_i8_dec, decodedSharedWeight(&fused_cfg, min_i8, D * I));
        try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, min_i8 - 1, D * I));
        try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, L, 2 * sushi_trellis.trunk_gemm.DECODED_MAX_WEIGHTS + 1));
        sushi_trellis.kernels.int8_moe_force = true;
        try std.testing.expectEqual(expected_i8_dec, decodedSharedWeight(&fused_cfg, L, D * I));
        try std.testing.expectEqual(expected_i8_dec, decodedTrunkWeight(&fused_cfg, L, I, D, 1));
        sushi_trellis.kernels.dense_i8_fast_force = false;
        try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, L, D * I));
        try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&fused_cfg, L, I, D, 1));
        sushi_trellis.kernels.dense_i8_fast_force = true;
        const no_nax = sushi_trellis.device.forceMatrix(false);
        defer no_nax.end();
        try std.testing.expectEqual(expected_dec, decodedSharedWeight(&fused_cfg, L, D * I));
        try std.testing.expectEqual(expected_dec, decodedTrunkWeight(&fused_cfg, L, I, D, 1));
    }
    sushi_trellis.kernels.int8_prefill_force = false;
    sushi_trellis.kernels.int8_moe_force = false;
    try std.testing.expectEqual(expected_dec, decodedSharedWeight(&fused_cfg, L, D * I));
    try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, L - 1, D * I));
    try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&fused_cfg, L, sushi_trellis.trunk_gemm.DECODED_MAX_WEIGHTS + 1));

    var no_trunk = fused_cfg;
    no_trunk.trunk_dec = null;
    try std.testing.expectEqual(@as(u64, 0), decodedSharedWeight(&no_trunk, L, D * I));
    const fused_with = fusedChain(&fused_cfg, L, 1);
    const fused_without = fusedChain(&no_trunk, L, 1);
    // Without `trunk_dec`, `prep_sg` (`4 * L * D * 2 + L * I * 2`) already exceeds `gate_up`/`mid`/`down`/`reduce`
    // at p = 1, top_k = 1, so enabling `trunk_dec` raises the peak by the exact decoded f16 weight size.
    try std.testing.expectEqual(fused_without + expected_dec, fused_with);
    try std.testing.expectEqual(fusedChain(&no_trunk, L - 1, 1), fusedChain(&fused_cfg, L - 1, 1));

    // 2. `combinedChain` (`p > direct_planes`, resident, top_k = 1, wide shared intermediate D = 4096, I = 16384):
    // `sharedExpert` routes `shared[2]` (`I -> D`) through `Stq.apply` (`decoded_max_weights = 1 << 26`), so its
    // `prepared` (`[L, I]`) + decoded f16 `[D, I]` weight peak exceeds `routed_peak` at L = DECODED_MIN_ROWS.
    var comb_cfg = fused_cfg;
    comb_cfg.dim = 4096;
    comb_cfg.moe_inter = 16384;
    comb_cfg.rate_groups = @intCast(direct_planes + 1);
    var comb_no_trunk = comb_cfg;
    comb_no_trunk.trunk_dec = null;
    var shared_t: Tally = .{};
    const comb_n = L * comb_cfg.top_k;
    shared_t.t(1, comb_n * i32b);
    shared_t.t(1, comb_n * 4);
    sharedOps(&shared_t, &comb_cfg, L);
    const expected_comb_shared_peak = shared_t.bytes +
        pool_class.poolBytes(@intCast(L * comb_cfg.moe_inter * act)) +
        pool_class.poolBytes(@intCast(@as(u64, comb_cfg.dim) * comb_cfg.moe_inter * 2));
    try std.testing.expectEqual(expected_comb_shared_peak, combinedChain(&comb_cfg, L, direct_planes + 1));
    try std.testing.expect(combinedChain(&comb_cfg, L, direct_planes + 1) > combinedChain(&comb_no_trunk, L, direct_planes + 1));
}

test "dsv41 wide bytes prices mxfp8 INT8 scratch for wq_a/wkv, wq_b, and sharedExpert when trunk_dec is null" {
    const std = @import("std");
    const prev_ref = fp8_block.shared().reference_route;
    const prev_ov = fp8_int8_nax.shared().mxfp8_override;
    const prev_max = fp8_int8_nax.shared().mxfp8_max_m;
    const prev_wmax = fp8_int8_nax.shared().mxfp8_wide_n_max_m;
    defer {
        fp8_block.shared().reference_route = prev_ref;
        fp8_int8_nax.shared().mxfp8_override = prev_ov;
        fp8_int8_nax.shared().mxfp8_max_m = prev_max;
        fp8_int8_nax.shared().mxfp8_wide_n_max_m = prev_wmax;
    }
    fp8_block.shared().reference_route = false;
    fp8_int8_nax.shared().mxfp8_override = null;
    fp8_int8_nax.shared().mxfp8_max_m = std.math.maxInt(usize);
    fp8_int8_nax.shared().mxfp8_wide_n_max_m = std.math.maxInt(usize);

    var c = try cfg_mod.releaseStqForTest();
    c.trunk_dec = null;
    c.expert_dec = null;
    const L: u64 = 256;
    if (!fp8_int8_nax.takesMxfp8(@intCast(L))) return;

    // 1. `sharedOpsPeak` adds `scratchBytes(L, moe_inter)` to `shared_bytes` when `shared[2]` takes INT8.
    var shared_t: Tally = .{};
    sharedOps(&shared_t, &c, L);
    const down_scratch = fp8_int8_nax.scratchBytes(L, c.moe_inter);
    try std.testing.expect(down_scratch > 0);
    try std.testing.expectEqual(shared_t.bytes + down_scratch, sharedOpsPeak(&c, L, 0, shared_t.bytes));
    // With `reference_route = true`, INT8 scratch drops back to 0.
    fp8_block.shared().reference_route = true;
    try std.testing.expectEqual(shared_t.bytes, sharedOpsPeak(&c, L, 0, shared_t.bytes));
    fp8_block.shared().reference_route = false;

    // 2. Narrow-head config where `wq_a/wkv` INT8 scratch dominates attention peak.
    var narrow = c;
    narrow.heads = 2;
    narrow.head_dim = 64;
    narrow.q_lora = 128;
    narrow.o_groups = 1;
    narrow.o_lora = 64;
    narrow.dim = 4096;
    narrow.ratios = @splat(0);
    const attn_int8 = attention(&narrow, 0, L, 0);
    fp8_block.shared().reference_route = true;
    const attn_ref = attention(&narrow, 0, L, 0);
    try std.testing.expect(attn_int8 >= attn_ref);
    const wq_a_peak = pool_class.poolBytes(@intCast(L * narrow.q_lora * act)) +
        pool_class.poolBytes(@intCast(L * narrow.head_dim * act)) +
        fp8_int8_nax.scratchBytes(L, narrow.dim);
    try std.testing.expect(attn_int8 >= wq_a_peak);
}

test "dsv41 wide bytes bills decodedTrunkWeight when a trunk projection is not 128-aligned" {
    const std = @import("std");
    const L: u64 = @intCast(sushi_trellis.trunk_gemm.DECODED_MIN_ROWS);
    const was_i8 = sushi_trellis.kernels.int8_prefill_force;
    defer sushi_trellis.kernels.int8_prefill_force = was_i8;
    const nax = sushi_trellis.device.forceMatrix(true);
    defer nax.end();

    const base = try cfg_mod.releaseStqForTest();

    // 1. Non-128-aligned `o_lora` (960) with `o_groups = 1`: both `wo_a` (`out = 960`) and `wo_b` (`in = 960`)
    // decline INT8 and bill FP16 `prepared` + `decodedTrunkWeight`, matching `int8_prefill_force = false`.
    var unaligned_o = base;
    unaligned_o.o_groups = 1;
    unaligned_o.o_lora = 960;
    const wo_a_in: u64 = @as(u64, unaligned_o.heads) * unaligned_o.head_dim / unaligned_o.o_groups;
    sushi_trellis.kernels.int8_prefill_force = true;
    try std.testing.expectEqual(
        pool_class.poolBytes(@intCast(wo_a_in * unaligned_o.o_lora * 2)),
        decodedTrunkWeight(&unaligned_o, L, wo_a_in, unaligned_o.o_lora, unaligned_o.o_groups),
    );
    try std.testing.expectEqual(
        pool_class.poolBytes(@intCast(@as(u64, unaligned_o.o_lora) * unaligned_o.dim * 2)),
        decodedTrunkWeight(&unaligned_o, L, unaligned_o.o_lora, unaligned_o.dim, 1),
    );
    const attn_i8 = attention(&unaligned_o, 0, L, 0);
    sushi_trellis.kernels.int8_prefill_force = false;
    try std.testing.expectEqual(attention(&unaligned_o, 0, L, 0), attn_i8);

    // 2. Non-128-aligned `o_lora` (960) with `o_groups = 8`: `wo_a` (`out = 960`) bills 2-byte FP16 decoded weight while
    // `wo_b` (`in = 7680`, `out = 5120`, both 128-aligned) stays on INT8 and bills 1-byte decoded int8 weight (0 when dense_i8_fast is off).
    var split_o = base;
    split_o.o_lora = 960;
    const was_fast = sushi_trellis.kernels.dense_i8_fast_force;
    defer sushi_trellis.kernels.dense_i8_fast_force = was_fast;
    sushi_trellis.kernels.int8_prefill_force = true;
    sushi_trellis.kernels.dense_i8_fast_force = true;
    const split_wo_a_in: u64 = @as(u64, split_o.heads) * split_o.head_dim / split_o.o_groups;
    try std.testing.expectEqual(
        pool_class.poolBytes(@intCast(@as(u64, split_o.heads) * split_o.head_dim * split_o.o_lora * 2)),
        decodedTrunkWeight(&split_o, L, split_wo_a_in, split_o.o_lora, split_o.o_groups),
    );
    try std.testing.expectEqual(
        pool_class.poolBytes(@intCast(@as(u64, split_o.o_groups) * split_o.o_lora * split_o.dim)),
        decodedTrunkWeight(&split_o, L, @as(u64, split_o.o_groups) * split_o.o_lora, split_o.dim, 1),
    );
    sushi_trellis.kernels.dense_i8_fast_force = false;
    try std.testing.expectEqual(@as(u64, 0), decodedTrunkWeight(&split_o, L, @as(u64, split_o.o_groups) * split_o.o_lora, split_o.dim, 1));
    sushi_trellis.kernels.dense_i8_fast_force = was_fast;

    // 3. Non-128-aligned `moe_inter` (2240) or `dim` (5056): `sharedOpsPeak` bills FP16 `prepared` + `down_dec`.
    for ([_][2]u32{ .{ 5120, 2240 }, .{ 5056, 2304 } }) |pair| {
        var unaligned_s = base;
        unaligned_s.dim = pair[0];
        unaligned_s.moe_inter = pair[1];
        const D: u64 = unaligned_s.dim;
        const I: u64 = unaligned_s.moe_inter;
        var st: Tally = .{};
        sharedOps(&st, &unaligned_s, L);
        sushi_trellis.kernels.int8_prefill_force = true;
        const want = st.bytes + pool_class.poolBytes(@intCast(L * I * act)) + @max(
            pool_class.poolBytes(@intCast(D * I * 2)),
            pool_class.poolBytes(@intCast(L * D * act)),
        );
        try std.testing.expectEqual(want, sharedOpsPeak(&unaligned_s, L, 0, st.bytes));
        sushi_trellis.kernels.int8_prefill_force = false;
        try std.testing.expectEqual(sharedOpsPeak(&unaligned_s, L, 0, st.bytes), want);
    }
}

test "dsv41 wide bytes covers hoisted FP4 dequantCompFp4 (128 MiB) and full-span joined picks at long context" {
    const std = @import("std");
    const c = try cfg_mod.releaseStqForTest();
    // Find a ratio=2 encoder layer with fusedHeads active (e.g. layer 2 on release config: index_topk=512).
    var r2_layer: ?usize = null;
    for (0..c.layers) |li| {
        if (c.ratios[li] == 2) {
            r2_layer = li;
            break;
        }
    }
    const li = r2_layer orelse return error.SkipZigTest;
    try std.testing.expect(fusedHeads(&c));

    // At L=1024, seq=262144 (p0=261120), ratio=2: nc=131072 <= default_hoist_fp4_max_nc and
    // L * K = 1024 * 512 = 524288 == 4 * nc -> dequantCompFp4 allocates [131072, 512] bf16 = 128 MiB
    // live alongside q + heads + fullSpanHeads joined picks ([1024, 512] i32 = 2 MiB)!
    const L: u64 = 1024;
    const seq: u64 = 262144;
    const p0: u64 = seq - L;
    const nc: u64 = seq / c.ratios[li];
    const hoist_bytes = pool_class.poolBytes(@intCast(nc * c.head_dim * act));
    const joined_bytes = pool_class.poolBytes(@intCast(L * c.index_topk * i32b));
    const q_bytes = pool_class.poolBytes(@intCast(L * c.heads * c.head_dim * act));
    const attn_peak = attention(&c, li, L, p0);
    // Past `default_hoist_fp4_max_nc`, `hoist_bytes` stays monotonically capped at `nc_eff` so request-level
    // upper bounds never drop below earlier chunks (Lean: `JoinedVerifyAndMonotonicity.repairedHoistRawBytes_mono_and_covers`).
    const attn_past = attention(&c, li, L, seq + 2 - L);
    try std.testing.expect(attn_peak >= 2 * q_bytes + hoist_bytes + joined_bytes);
    try std.testing.expect(attn_past >= attn_peak);
}

test "dsv41 wide bytes: hoist_bytes stays monotone across L=18, 256, 512, 1024 cutoffs (CE-2)" {
    // Anchor witnesses for `JoinedVerifyAndMonotonicity.repairedHoistRawBytes_mono_and_covers`.
    const std = @import("std");
    const c = try cfg_mod.releaseStqForTest();
    const cases = [_]struct { rows: u64, cliff_seq: u64, past_seq: u64 }{
        .{ .rows = 18, .cliff_seq = 4608, .past_seq = 4610 },
        .{ .rows = 256, .cliff_seq = 65536, .past_seq = 66048 },
        .{ .rows = 512, .cliff_seq = 131072, .past_seq = 132096 },
        .{ .rows = 1024, .cliff_seq = 262144, .past_seq = 262146 },
    };
    for (cases) |tc| {
        try std.testing.expect(bytes(&c, tc.rows, tc.past_seq) >= bytes(&c, tc.rows, tc.cliff_seq));
        try std.testing.expect(ablatedBytes(&c, tc.rows, tc.past_seq) >= ablatedBytes(&c, tc.rows, tc.cliff_seq));
    }
}

test "dsv41 wide bytes: joinedProjectionSpanBound covers unbalanced splits and saves >35.875 MiB at 32x16" {
    // Anchor witnesses for `PoolClass.sum_joinedProjectionBytes_linear_bound` and `spans_overcount_savings_32`.
    const std = @import("std");
    const c = try cfg_mod.releaseStqForTest();
    // Unbalanced witnesses from `PoolClass.joinedProjectionBytes_unbalanced_exceeds_balanced`:
    try std.testing.expect(joinedProjectionSpanBound(&c, 2, 6, 5) >= joinedProjectionBytes(&c, 5) + joinedProjectionBytes(&c, 1));
    try std.testing.expect(joinedProjectionSpanBound(&c, 4, 16, 15) >= joinedProjectionBytes(&c, 13) + 3 * joinedProjectionBytes(&c, 1));
    try std.testing.expect(joinedProjectionSpanBound(&c, 4, 32, 16) >= joinedProjectionBytes(&c, 16) + joinedProjectionBytes(&c, 14) + 2 * joinedProjectionBytes(&c, 1));
    // Release 32-slot x 32-row savings vs naive `32 * joinedProjectionBytes(c, 16)`:
    const naive_32 = 32 * joinedProjectionBytes(&c, 16);
    const tight_32 = joinedProjectionSpanBound(&c, 32, 32, 16);
    try std.testing.expect(tight_32 <= 32 * 131072 + 32 * 86016);
    try std.testing.expect(naive_32 - tight_32 >= 37_617_664);
    // Non-5120 dim fallback (`dim = 256`) still strictly covers `[16, 1]`.
    var narrow = c;
    narrow.dim = 256;
    try std.testing.expect(joinedProjectionSpanBound(&narrow, 2, 17, 16) >= joinedProjectionBytes(&narrow, 16) + joinedProjectionBytes(&narrow, 1));
}
