//! Layer-major macro-streamed prefill for single-GPU streamed DeepSeek-V4.1 STQ loads.
//! Splits `N > region_rows` (up to `macroMax()`) into `K` sub-batches of `<= region_rows` inside the existing D97
//! wide arena, reading each CED encoder layer's split bank once from SSD while overlapping with Attention/embeddings.
const std = @import("std");
const mlx = @import("../tensor.zig");
const mlx_pages = @import("../tensor_pages.zig");
const core = @import("../tensor/core.zig");
const plan = @import("../tensor/plan/plan_api.zig");
const log = @import("../log.zig");
const tp = @import("../tp_types.zig");
const trunk = @import("../trunk.zig");
const bills_machine = @import("../billing/machine.zig");
const bills_policy = @import("../billing/policy.zig");
const transient_peak = @import("../transient_peak.zig");
const expert_stream = @import("../expert_stream_types.zig");
const exl3 = @import("sushi_trellis");
const GemmScope = exl3.linear.GemmScope;

const cfg_mod = @import("dsv41_config.zig");
const dsv41_model = @import("dsv41_forward_call.zig");
const types = @import("dsv41_types.zig");
const w_mod = @import("dsv41_forward_call.zig");
const sc_mod = @import("dsv41_scope.zig");
const qat_mod = @import("dsv41_qat.zig");
const mla = @import("dsv41_forward_call.zig");
const moe_mod = @import("dsv41_forward_call.zig");
const store_mod = @import("dsv41_store.zig");
const engram = @import("dsv41_engram.zig");
const projection = @import("dsv41_forward_call.zig");

const Model = dsv41_model.Model;
const Want = w_mod.Want;
const A = sc_mod.A;
const none = sc_mod.none;

fn ci(v: usize) c_int {
    return @intCast(v);
}

pub fn enabled() bool {
    const v = std.c.getenv("SUSHI_DSV41_MACRO_PREFILL") orelse return true;
    const sl = std.mem.span(v);
    return !std.mem.eql(u8, sl, "0") and !std.mem.eql(u8, sl, "false") and !std.mem.eql(u8, sl, "off");
}

pub fn macroMaxRows() usize {
    if (std.c.getenv("SUSHI_DSV41_MACRO_MAX")) |v| {
        const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return 16384;
        if (n >= 4096 and n <= 32768) return n;
    }
    return 16384;
}

/// Conservative per-row wide GPU scratch estimate for merged `stqRoutedEarly` (`moePrefillSharedFusedFromWith`
/// under BF16 + `prefillFastOn()`): accounts for `h_cat`, `prep_g`/`prep_u`, shared `sprep`/`sg`/`su`,
/// routed gate+up planes, `mid`/`smid`/`sd`/`down`, `y_raw`/`y`, and sorting metadata with 25% headroom.
fn moeMergedBytesPerRow(dim: usize, moe_inter: usize, top_k: usize, act_bytes: usize) u64 {
    const routed: u64 = @as(u64, top_k) * (@as(u64, dim) * 2 + @as(u64, moe_inter) * 2) * act_bytes;
    const shared_io: u64 = (@as(u64, dim) * 4 + @as(u64, moe_inter) * 3) * act_bytes;
    const meta: u64 = @as(u64, top_k) * 16 * 4;
    const raw = routed + shared_io + meta;
    return raw + raw / 4;
}

pub fn macroMoeMaxRows(
    sub_max: usize,
    dim: usize,
    moe_inter: usize,
    top_k: usize,
    act: mlx.mlx_dtype,
    wide_scratch_bytes: u64,
    wide_host_bytes: u64,
) usize {
    if (sub_max == 0 or act != .bfloat16 or !exl3.kernels.prefillFastOn()) return sub_max;
    const per_row = moeMergedBytesPerRow(dim, moe_inter, top_k, 2);
    const host_per_row: u64 = @as(u64, top_k) * 4;
    if (per_row == 0 or host_per_row == 0) return sub_max;
    const cap_g: usize = if (wide_scratch_bytes > 0)
        @intCast(@min(wide_scratch_bytes / per_row, 8192))
    else
        8192;
    const cap_h: usize = if (wide_host_bytes > 0)
        @intCast(@min((wide_host_bytes / 2) / host_per_row, 8192))
    else
        8192;
    const raw_cap = @min(cap_g, cap_h);
    var p2: usize = sub_max;
    while (p2 * 2 <= raw_cap and p2 * 2 <= 8192) p2 *= 2;
    if (std.c.getenv("SUSHI_DSV41_MACRO_MOE_ROWS")) |v| {
        const n = std.fmt.parseInt(usize, std.mem.span(v), 10) catch return p2;
        return std.math.clamp(n, sub_max, @max(sub_max, @min(raw_cap, 8192)));
    }
    return p2;
}

pub const ScratchSpec = struct {
    dim: usize,
    hc: usize,
    moe_inter: usize,
    top_k: usize,
    index_topk: usize,
    window: usize = 0,
    bos_guard: bool = false,
    act: mlx.mlx_dtype = .bfloat16,
    engram_layers: usize = 0,
    engram_cols: usize = 0,
    sub_max: usize,
    wide_scratch_bytes: u64,
    wide_host_bytes: u64,
};

/// Estimates external Metal ring-buffer and UMA staging bytes held simultaneously by `run` for `k_subs` sub-batches of `sub_max` rows.
pub fn macroScratchBytes(spec: ScratchSpec, k_subs: usize) u64 {
    if (k_subs == 0 or spec.sub_max == 0) return 0;
    const act_bytes: u64 = if (spec.act == .float32) 4 else 2;
    const sub_x: u64 = @as(u64, spec.sub_max) * spec.hc * spec.dim * act_bytes;
    const sub_cpre: u64 = @as(u64, spec.sub_max) * spec.hc * 4;
    const sub_h: u64 = @as(u64, spec.sub_max) * spec.dim * act_bytes;
    const sub_meta: u64 = @as(u64, spec.sub_max) * (spec.hc * 4 + spec.hc * spec.hc * 4 + spec.top_k * 8);
    const sub_topk: u64 = if (spec.index_topk > 0) @as(u64, spec.sub_max) * spec.index_topk * 4 else 0;
    const per_sub: u64 = sub_x + sub_cpre + sub_h + sub_meta + sub_topk;
    const moe_max = macroMoeMaxRows(spec.sub_max, spec.dim, spec.moe_inter, spec.top_k, spec.act, spec.wide_scratch_bytes, spec.wide_host_bytes);
    const moe_y: u64 = if (k_subs >= 2 and moe_max > spec.sub_max)
        @as(u64, @min(k_subs * spec.sub_max, moe_max)) * spec.dim * act_bytes
    else
        0;
    // Engram background prefetch staging (~264 B/col: row payloads + scales + ID grids) held on UMA alongside `subs`.
    const engram_pf_bytes: u64 = @as(u64, k_subs) * spec.sub_max * spec.engram_layers * spec.engram_cols * 264;
    // Tail extraction buffers (`tail_x_buf`, `tail_cpre_buf`) allocated before `subs` are reclaimed.
    const tail_bytes: u64 = @as(u64, spec.window) * (spec.hc * spec.dim * act_bytes + spec.hc * 4);
    // Image and mixed BOS masks can coexist on every sub-batch and the tail.
    const mask_rows = @as(u64, k_subs) * spec.sub_max + spec.window;
    const mask_bytes = mask_rows + if (spec.bos_guard) mask_rows else 0;
    return @as(u64, k_subs) * per_sub + sub_x + sub_cpre + moe_y + engram_pf_bytes + tail_bytes + mask_bytes;
}

/// Minimum free headroom cushion kept above macro prefill external ring buffers.
const macro_headroom_margin: u64 = 512 * 1024 * 1024;

/// Caps macro sub-batch count `cap_k` against live headroom `avail` whenever a real GPU memory `ceiling > 0`
/// exists (including `avail == 0`, which safely disables macro expansion rather than spilling into swap).
pub fn capSubBatchesForHeadroom(
    cap_k: usize,
    spec: ScratchSpec,
    ceiling: u64,
    avail: u64,
) usize {
    if (cap_k < 2) return 1;
    if (ceiling == 0) return cap_k;
    var k = cap_k;
    while (k >= 2) : (k -= 1) {
        const need = macroScratchBytes(spec, k);
        if (need +| macro_headroom_margin <= avail) return k;
    }
    return 1;
}

/// Live Engram host RAM (`RowCache` + packed resident `ScaleBuf`) omitted from `static_ledger`.
pub fn engramHostBytes(m: *const Model) u64 {
    var total: u64 = 0;
    for (m.engrams) |*e| {
        if (e.table.cache) |cache| {
            total +|= engram.RowCache.bytesFor(cache.keys.len, cache.wl, cache.sl);
        }
        total +|= e.table.residentScaleBytes();
    }
    return total;
}

/// Deducts unbilled Engram host RAM from `static_ledger` headroom only; `headroomNow` already
/// reflects faulted `RowCache` and `ScaleBuf` pages via `os_free`.
pub fn macroAvailFor(live_avail: u64, ledger_room: ?u64, engram_host_bytes: u64) u64 {
    return if (ledger_room) |r| @min(live_avail, r -| engram_host_bytes) else live_avail;
}

/// Returns the widened macro prefill chunk size for `xfm` when layer-major macro-streamed prefill is eligible,
/// else returns `base_step` unchanged.
pub fn chunkMaxFor(xfm: *const trunk.Trunk, ctx: *const trunk.ForwardCtx, base_step: usize) usize {
    if (!enabled() or base_step < 512 or tp.on()) return base_step;
    const eng = xfm.expert_stream orelse return base_step;
    const m = types.upper.modelOf(xfm) orelse return base_step;
    const p = types.forwardPlans(m) orelse return base_step;
    if (p.region_rows == 0 or base_step != p.region_rows or base_step < m.cfg.window) return base_step;
    if (!staticEligible(m, eng)) return base_step;
    const vision: ?dsv41_model.VisionRows = if (ctx.vision_embeddings) |ve| .{ .rows = ve, .offset = ctx.vision_splice_offset } else null;
    if (!visionReady(m, vision)) return base_step;
    // DSpark drafting is allowed in both branches below: the DSpark rings (`st.ds`) are committed
    // by the trailing `window`-row `dec_pass` in `run`, so `m.drafting(st)` is not a disqualifier.
    if (types.upper.requestOf(ctx)) |req| {
        if (req.ablation != null) return base_step;
        if (req.state) |*st| {
            if (st.verify != null or st.ablation != null) return base_step;
        }
    } else if (dsv41_model.currentState(m) catch null) |st| {
        if (st.verify != null or st.ablation != null) return base_step;
    }
    const cap = macroMaxRows();
    if (cap <= base_step) return base_step;
    var ceiling = bills_machine.ceilingNow().working_set;
    const live_avail = bills_policy.headroomNow(&xfm.config, 0).bound();
    var ledger_room: ?u64 = null;
    if (xfm.config.static_ledger) |l| {
        const snap = l.snapshot();
        if (snap.budget > 0) {
            ledger_room = snap.budget -| snap.committed;
            if (ceiling == 0) ceiling = snap.budget;
        }
    }
    const avail = macroAvailFor(live_avail, ledger_room, engramHostBytes(m));
    const spec: ScratchSpec = .{
        .dim = m.cfg.dim,
        .hc = m.cfg.hc_mult,
        .moe_inter = m.cfg.moe_inter,
        .top_k = m.layers[0].top_k,
        .index_topk = m.cfg.index_topk,
        .window = m.cfg.window,
        .bos_guard = m.cfg.non_bos_mask.has_any,
        .act = m.act,
        .engram_layers = if (m.hash != null) m.engrams.len else 0,
        .engram_cols = if (m.hash) |*hs| hs.cols() else 0,
        .sub_max = base_step,
        .wide_scratch_bytes = p.layout().g,
        .wide_host_bytes = p.layout().h,
    };
    const k = capSubBatchesForHeadroom(cap / base_step, spec, ceiling, avail);
    return if (k < 2) base_step else k * base_step;
}

pub fn staticEligible(m: *const Model, eng: *const expert_stream.Engine) bool {
    const split = m.ced_split orelse return false;
    if (split == 0 or split >= m.cfg.layers) return false;
    // DSpark is compatible with macro prefill when every target layer lies in the CED decoder
    // (`split..layers`), where `run`'s trailing `window`-row `dec_pass` captures `p.targets` and
    // `advancePass`/`commitMain` writes the exact same trailing window rows into `st.ds` as a
    // normal CED tail. Interior state-only sub-batches leave `st.ds` untouched, matching
    // `dsv41_forward.extendState`'s contract. `Config.cedSplit` already enforces `targets >= split`;
    // keep the guard explicit here so `staticEligible` holds even for a manually set `m.ced_split`.
    if (m.dspark != null) {
        for (m.cfg.dspark.targets[0..m.cfg.dspark.n_targets]) |tl| {
            if (tl < split) return false;
        }
    }
    if (tp.on() or m.kv_offload != null or m.loop != null or m.tap != null or m.trace != null or types.weightsShared().width_probe != null or m.profile != null) return false;
    if (m.experts != .hook or eng.plan.resident or eng.grouped_union.len != expert_stream.quant.component_count) return false;
    if (eng.geometry.drop != null or eng.warm_cache_only) return false;
    if (m.cfg.expert_dec == null or projection.projectionHasSpans()) return false;
    if (m.cfg.index_topk > 0 and !m.cfg.isIndexSource(split)) return false;
    if (m.cfg.cand_source >= 0 and @as(usize, @intCast(m.cfg.cand_source)) < split) return false;
    if (m.cfg.engram.n > 0 and (m.hash == null or m.engrams.len < m.cfg.engram.n)) return false;
    for (m.cfg.engram.layers[0..m.cfg.engram.n]) |el| {
        if (el >= split) return false;
    }
    const top_k0 = m.layers[0].top_k;
    if (top_k0 == 0) return false;
    for (0..split) |li| {
        if (li >= eng.layers.len) return false;
        if (!eng.layers[li].active or eng.layers[li].borrowed or eng.layers[li].aliased or eng.layers[li].grouped == null) return false;
        if (m.layers[li].top_k != top_k0) return false;
    }
    return true;
}

/// Whether every layer can route the image rows of `vision` by its image bias. Without rows left, an image id is a
/// plain token (`dsv41_model.splicesRows`) and no bias is read.
fn visionReady(m: *const Model, vision: ?dsv41_model.VisionRows) bool {
    const vr = vision orelse return true;
    if (vr.offset * m.cfg.dim >= mlx.mlx_array_size(vr.rows)) return true;
    for (m.layers[0..m.cfg.layers]) |*ly| if (ly.gate_bias_vl.ctx == null) return false;
    return true;
}

/// Whether `forwardDsv41Host` should execute `ids` through `run`.
pub fn canRun(m: *const Model, n: usize, vision: ?dsv41_model.VisionRows, engine: ?*expert_stream.Engine) bool {
    if (!enabled() or !visionReady(m, vision)) return false;
    const eng = engine orelse return false;
    const p = types.forwardPlans(m) orelse return false;
    const sub_max = p.region_rows;
    if (sub_max < 512 or sub_max < m.cfg.window or n <= sub_max or n <= m.cfg.window) return false;
    if (!staticEligible(m, eng)) return false;
    const rem = n % sub_max;
    if (rem != 0 and rem <= exl3.kernels.DECODE_ROWS_MAX) return false;
    const st = (dsv41_model.currentState(m) catch null) orelse return false;
    // `m.drafting(st)` is intentionally allowed: `dec_pass` in `run` refreshes the DSpark window rings.
    if (st.verify != null or st.ablation != null) return false;
    return true;
}

const MacroSub = struct {
    off: usize,
    len: usize,
    sh: w_mod.Shared,
    x_buf: ?A = null,
    cpre_buf: ?A = null,
    h_buf: ?A = null,
    post_buf: ?A = null,
    comb_buf: ?A = null,
    idx_buf: ?A = null,
    wts_buf: ?A = null,
    topk_bufs: []?A = &.{},
    topk_caps: []c_int = &.{},
    topk_rows: []usize = &.{},
    topk_cols: []usize = &.{},
    /// The request's image rows this sub-batch splices (`dsv41_model.splicesRows`): its offset is the rows the earlier
    /// sub-batches consumed. Null: its image ids, if any, are plain tokens.
    vision: ?dsv41_model.VisionRows = null,
    /// `[len]` bool image mask of a sub-batch that splices, kept as a fixed buffer because a wide band's arrays end with it.
    img_buf: ?A = null,

    fn freeBufs(self: *MacroSub) void {
        for ([_]*?A{ &self.x_buf, &self.cpre_buf, &self.h_buf, &self.post_buf, &self.comb_buf, &self.idx_buf, &self.wts_buf, &self.img_buf }) |slot| {
            if (slot.*) |a| {
                _ = mlx.mlx_array_free(a);
                slot.* = null;
            }
        }
        for (self.topk_bufs) |*slot| {
            if (slot.*) |a| {
                _ = mlx.mlx_array_free(a);
                slot.* = null;
            }
        }
    }

    fn clearSharedHandles(self: *MacroSub) void {
        for (self.sh.topk) |*slot| types.freeHandle(slot);
        for (self.sh.cand) |*slot| types.freeHandle(slot);
        self.sh.clearUnpackedAll();
    }

    fn deinit(self: *MacroSub, gpa: std.mem.Allocator) void {
        self.freeBufs();
        if (self.topk_bufs.len > 0) gpa.free(self.topk_bufs);
        if (self.topk_caps.len > 0) gpa.free(self.topk_caps);
        if (self.topk_rows.len > 0) gpa.free(self.topk_rows);
        if (self.topk_cols.len > 0) gpa.free(self.topk_cols);
        self.sh.deinit(gpa);
    }
};

fn allocRing1D(cap: c_int, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !A {
    return (try mlx_pages.ringBuffer(&.{ cap, 1 }, dt, s)).array;
}

/// Vision slice for one sub-batch (`null` when it splices none), advancing `consumed` by its image tokens.
fn subBatchVision(m: *const Model, sub_ids: []const u32, vision: ?dsv41_model.VisionRows, consumed: *usize) ?dsv41_model.VisionRows {
    const v = vision orelse return null;
    const sub_vr: dsv41_model.VisionRows = .{ .rows = v.rows, .offset = v.offset + consumed.* };
    consumed.* += dsv41_model.imageRows(m, sub_ids);
    return if (dsv41_model.splicesRows(m, sub_ids, sub_vr)) sub_vr else null;
}

/// Rows `lo..hi` of a sub-batch's image mask: all false when it has none (its image ids are plain tokens).
fn imgSlice(sc: *sc_mod.Scope, sb: *const MacroSub, lo: usize, hi: usize) !A {
    const buf = sb.img_buf orelse return sc.zeros(&.{ci(hi - lo)}, .bool_);
    return sc.slice(try sc.keep(try store_mod.viewFixed(buf, &.{ci(sb.len)}, sc.s)), 0, lo, hi);
}

fn freeOpt(slot: *?A) void {
    if (slot.*) |a| {
        _ = mlx.mlx_array_free(a);
        slot.* = null;
    }
}

fn startAheadMacroEngram(m: *Model, st: *const store_mod.State, ahead: []const u32, sub_max: usize) !void {
    if (ahead.len == 0 or m.engrams.len == 0) return;
    const hs = &(m.hash orelse return);
    const gpa = m.gpa;
    const comp = try gpa.alloc(u32, ahead.len);
    defer gpa.free(comp);
    for (ahead, comp) |t, *o| o.* = m.compressedId(t);
    const rows = try gpa.alloc(u32, comp.len * hs.n_layers * hs.cols());
    defer gpa.free(rows);
    hs.rows(st.hist.items, comp, rows);
    var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
    for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
    m.dropAhead();
    m.engram_ahead = try engram.Prefetch.startLayerMajor(
        m.engram_pool,
        gpa,
        tables[0..m.engrams.len],
        &.{.{ .at = st.hist.items.len, .len = comp.len, .ids = rows }},
        hs.cols(),
        @min(comp.len, sub_max),
        false,
    );
}

/// Executes a macro prompt span `ids` (`N > region_rows`) layer-major across encoder layers `0..ced_split`,
/// reusing each layer's single streamed split bank across all `K` sub-batches of `<= region_rows` tokens.
/// `vision`: the request's image rows, spliced into each sub-batch as the chunked pass does.
pub fn run(m: *Model, ids: []const u32, vision: ?dsv41_model.VisionRows, want_opt: ?Want, engine: *expert_stream.Engine) !A {
    return runWithAhead(m, ids, vision, want_opt, engine, &.{});
}

/// Like `run`, adopting any matching cross-chunk `m.engram_ahead` prefetch and scheduling layer-major
/// Engram lookahead for `ahead` once the final Engram layer finishes consuming this macro chunk.
pub fn runWithAhead(m: *Model, ids: []const u32, vision: ?dsv41_model.VisionRows, want_opt: ?Want, engine: *expert_stream.Engine, ahead: []const u32) !A {
    const gpa = m.gpa;
    const c = &m.cfg;
    const split = m.ced_split orelse return error.Dsv41NoCedSplit;
    const p = types.forwardPlans(m) orelse return error.Dsv41NoCedSplit;
    const sub_max = p.region_rows;
    const N = ids.len;
    if (sub_max == 0 or N <= sub_max or N <= c.window) return error.Dsv41NoCedSplit;
    const rem = N % sub_max;
    if (rem != 0 and rem <= exl3.kernels.DECODE_ROWS_MAX) return error.Dsv41NoCedSplit;
    const K = (N + sub_max - 1) / sub_max;
    const s = m.s;
    const io = std.Io.Threaded.global_single_threaded.io();
    const t_all = std.Io.Timestamp.now(io, .boot);
    var attn_ns: u64 = 0;
    var ssd_wait_ns: u64 = 0;
    var moe_ns: u64 = 0;
    var dec_ns: u64 = 0;

    const carried = m.engram_ahead;
    m.engram_ahead = null;
    var carried_handled = false;
    defer if (carried) |pf| if (!carried_handled) pf.finish();
    m.dropDraftEngramWarm();
    defer m.dropDraftEngramWarm();

    transient_peak.begin();
    defer transient_peak.end(.prefill_chunk, N, null);

    const spec_was = m.route_spec;
    defer m.route_spec = spec_was;
    m.route_spec = false;

    const st = try dsv41_model.ensureState(m);
    const p0 = st.n;

    // Hash all N tokens for Engram and adopt or launch a layer-major multi-span prefetch (span = sub_max).
    const hist0 = st.hist.items.len;
    errdefer st.hist.shrinkRetainingCapacity(hist0);
    errdefer m.dropAhead();
    var all_engram_rows: []u32 = &.{};
    defer if (all_engram_rows.len > 0) gpa.free(all_engram_rows);
    var engram_pf: ?*engram.Prefetch = null;
    defer if (engram_pf) |pf| pf.finish();
    if (m.hash) |*hs| {
        const comp = try gpa.alloc(u32, N);
        defer gpa.free(comp);
        for (ids, comp) |t, *o| o.* = m.compressedId(t);
        all_engram_rows = try gpa.alloc(u32, N * hs.n_layers * hs.cols());
        hs.rows(st.hist.items, comp, all_engram_rows);
        try st.hist.appendSlice(gpa, comp);
        if (m.engrams.len > 0) {
            if (carried) |pf| {
                carried_handled = true;
                if (!pf.isSharded() and pf.matchesSpan(p0, all_engram_rows, sub_max)) {
                    engram_pf = pf;
                    m.engram_ahead_used += 1;
                } else {
                    pf.finish();
                }
            }
            if (engram_pf == null) {
                var tables: [cfg_mod.max_engram]*const engram.Table = undefined;
                for (m.engrams, 0..) |*e, i| tables[i] = &e.table;
                engram_pf = try engram.Prefetch.startLayerMajor(
                    m.engram_pool,
                    gpa,
                    tables[0..m.engrams.len],
                    &.{.{ .at = p0, .len = N, .ids = all_engram_rows }},
                    hs.cols(),
                    sub_max,
                    true,
                );
            }
        }
    }

    const D = c.dim;
    const hc = c.hc_mult;
    const top_k = m.layers[0].top_k;
    const cap_x: c_int = @intCast(sub_max * hc * D);
    const cap_cpre: c_int = @intCast(sub_max * hc);

    // Registered before allocating external macro buffers so LIFO cleanup frees all buffers before trimming Cooler's pool.
    defer core.trim();
    const subs = try gpa.alloc(MacroSub, K);
    var subs_init: usize = 0;
    defer {
        for (subs[0..subs_init]) |*sb| sb.deinit(gpa);
        gpa.free(subs);
    }
    const moe_batch_max = @min(N, macroMoeMaxRows(sub_max, D, c.moe_inter, top_k, m.act, p.layout().g, p.layout().h));
    const use_merged_moe = K >= 2 and moe_batch_max > sub_max;
    const cap_moe_y: c_int = @intCast(moe_batch_max * D);
    var tmp_x: ?A = null;
    var tmp_cpre: ?A = null;
    var moe_y_buf: ?A = null;
    defer freeOpt(&tmp_x);
    defer freeOpt(&tmp_cpre);
    defer freeOpt(&moe_y_buf);

    // Allocate fixed external macro buffers inside `widePhase` (outside any wide scratch band).
    var img_before: usize = 0;
    {
        const pool = core.widePhase();
        defer pool.end();
        tmp_x = try allocRing1D(cap_x, m.act, s);
        tmp_cpre = try allocRing1D(cap_cpre, .float32, s);
        if (use_merged_moe) moe_y_buf = try allocRing1D(cap_moe_y, m.act, s);
        for (0..K) |k| {
            const off = k * sub_max;
            const len = @min(sub_max, N - off);
            subs[k] = .{
                .off = off,
                .len = len,
                .sh = try w_mod.Shared.init(gpa, (len + w_mod.SPAN - 1) / w_mod.SPAN),
            };
            subs_init = k + 1;
            try subs[k].sh.setBos(gpa, s, c, ids[off..][0..len]);
            if (subBatchVision(m, ids[off..][0..len], vision, &img_before)) |sub_vr| {
                subs[k].vision = sub_vr;
                subs[k].img_buf = try allocRing1D(@intCast(len), .bool_, s);
            }
            subs[k].x_buf = try allocRing1D(cap_x, m.act, s);
            subs[k].cpre_buf = try allocRing1D(cap_cpre, .float32, s);
            subs[k].h_buf = try allocRing1D(@intCast(len * D), m.act, s);
            subs[k].post_buf = try allocRing1D(@intCast(len * hc), .float32, s);
            subs[k].comb_buf = try allocRing1D(@intCast(len * hc * hc), .float32, s);
            subs[k].idx_buf = try allocRing1D(@intCast(len * top_k), .int32, s);
            subs[k].wts_buf = try allocRing1D(@intCast(len * top_k), .float32, s);
            if (c.index_topk > 0) {
                const n_sp = subs[k].sh.topk.len;
                subs[k].topk_bufs = try gpa.alloc(?A, n_sp);
                @memset(subs[k].topk_bufs, null);
                subs[k].topk_caps = try gpa.alloc(c_int, n_sp);
                @memset(subs[k].topk_caps, 0);
                subs[k].topk_rows = try gpa.alloc(usize, n_sp);
                @memset(subs[k].topk_rows, 0);
                subs[k].topk_cols = try gpa.alloc(usize, n_sp);
                @memset(subs[k].topk_cols, 0);
                for (0..n_sp) |si| {
                    const slen = @min(w_mod.SPAN, len - si * w_mod.SPAN);
                    const cap_tk: c_int = @intCast(slen * c.index_topk);
                    subs[k].topk_caps[si] = cap_tk;
                    subs[k].topk_bufs[si] = try allocRing1D(cap_tk, .int32, s);
                }
            }
        }
    }

    const host_id_scratch = try gpa.alloc(i32, sub_max);
    defer gpa.free(host_id_scratch);
    const slot_scratch = try gpa.alloc(i32, @max(sub_max, moe_batch_max) * top_k);
    defer gpa.free(slot_scratch);
    const all_experts = try gpa.alloc(u16, engine.geometry.kept());
    defer gpa.free(all_experts);
    for (all_experts, 0..) |*d, i| d.* = @intCast(i);

    // Release any tail alias lease held across consecutive wide bands if an inter-band error occurs
    // (registered before `cancelPrefillSplit` so async FillPool I/O stops first in LIFO order).
    errdefer p.host.releaseAliasLease() catch {};
    // Overlap layer 0's SSD split read with Step 1 embeddings when layer 0 is streamed.
    var next_split_started = false;
    errdefer if (next_split_started) engine.cancelPrefillSplit();
    if (split > 0 and engine.residentRoute(0) == null) {
        if (engine.pendingReaders() > 0) _ = mlx.mlx_synchronize(s);
        engine.drainPendingReaders();
        try engine.startPrefillSplit(0);
        next_split_started = true;
    }

    // Step 1: Initial embeddings -> `subs[k].x_buf`, `subs[k].cpre_buf`.
    for (subs) |*sb| {
        var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
        defer wide_guard.deinit();
        {
            const gscope = try GemmScope.begin();
            defer gscope.end();
            var sc = m.scope();
            defer sc.deinit();
            for (ids[sb.off .. sb.off + sb.len], host_id_scratch[0..sb.len]) |t, *dst| dst.* = @intCast(t);
            const id_arr = try sc.ints(host_id_scratch[0..sb.len], &.{ci(sb.len)});
            var emb = try m.embed.rows(&sc, id_arr, m.act);
            var img: A = none;
            defer if (img.ctx != null) {
                _ = mlx.mlx_array_free(img);
            };
            if (sb.vision) |vr| img = try dsv41_model.spliceImage(&sc, m, ids[sb.off..][0..sb.len], id_arr, vr, &emb);
            const x0, const cpre0 = try dsv41_model.startStreams(&sc, m, emb, sb.len, null);
            defer _ = mlx.mlx_array_free(x0);
            defer _ = mlx.mlx_array_free(cpre0);
            const vx = try store_mod.storeFixed(&sb.x_buf, x0, cap_x, sc.s);
            defer _ = mlx.mlx_array_free(vx);
            const vc = try store_mod.storeFixed(&sb.cpre_buf, cpre0, cap_cpre, sc.s);
            defer _ = mlx.mlx_array_free(vc);
            const vi: A = if (img.ctx != null) try store_mod.storeFixed(&sb.img_buf, img, ci(sb.len), sc.s) else none;
            defer if (vi.ctx != null) {
                _ = mlx.mlx_array_free(vi);
            };
            try sc_mod.evalAll(if (vi.ctx != null) &.{ vx, vc, vi } else &.{ vx, vc });
        }
        wide_guard.finish() catch |e| {
            log.err("[dsv41-macro] wide_guard.finish failed step=embed off={d}: {s}\n", .{ sb.off, @errorName(e) });
            return e;
        };
    }

    // Step 2: Layer-major encoder loop `0..split`.
    const mctx = m.moeCtx();
    const actx = m.attnCtx();
    for (0..split) |li| {
        const ly = &m.layers[li];
        const resident_rr = engine.residentRoute(@intCast(li));
        var split_active = false;
        if (next_split_started) {
            split_active = true;
            next_split_started = false;
        } else if (resident_rr == null) {
            if (engine.pendingReaders() > 0) _ = mlx.mlx_synchronize(s);
            engine.drainPendingReaders();
            try engine.startPrefillSplit(@intCast(li));
            split_active = true;
        }
        errdefer if (split_active) engine.cancelPrefillSplit();

        // Sub-Phase A: Attention + hc_ffn + router for `k = 0..K-1` (hides SSD read behind K x Attention).
        const t_attn = std.Io.Timestamp.now(io, .boot);
        for (subs, 0..) |*sb, k| {
            var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
            defer wide_guard.deinit();
            {
                const gscope = try GemmScope.begin();
                defer gscope.end();
                var sc = m.scope();
                defer sc.deinit();
                defer sb.clearSharedHandles();
                const is_idx_src = c.isIndexSource(li);
                if (!is_idx_src and c.index_topk > 0) {
                    for (0..sb.sh.topk.len) |si| {
                        if (sb.topk_cols[si] > 0) {
                            sb.sh.topk[si] = try store_mod.viewFixed(sb.topk_bufs[si].?, &.{ ci(sb.topk_rows[si]), ci(sb.topk_cols[si]) }, sc.s);
                        }
                    }
                }
                var x_in = try sc.keep(try store_mod.viewFixed(sb.x_buf.?, &.{ ci(sb.len), ci(hc), ci(D) }, sc.s));
                const cpre_in = try sc.keep(try store_mod.viewFixed(sb.cpre_buf.?, &.{ ci(sb.len), ci(hc) }, sc.s));
                const img_in: A = if (sb.img_buf) |b| try sc.keep(try store_mod.viewFixed(b, &.{ci(sb.len)}, sc.s)) else none;
                if (c.engram.layerAt(li)) |ei| {
                    const hs = &m.hash.?;
                    const nc = hs.cols();
                    const e = &m.engrams[ei];
                    const raw_eng = if (engram_pf) |pf| blk: {
                        const raw = try pf.take(p0, ei, k);
                        defer raw.deinit(gpa);
                        break :blk try e.table.dequantAs(raw, sb.len * nc, m.act, sc.s);
                    } else blk: {
                        const mine = try gpa.alloc(u32, sb.len * nc);
                        defer gpa.free(mine);
                        for (0..sb.len) |ti| @memcpy(mine[ti * nc ..][0..nc], all_engram_rows[((sb.off + ti) * hs.n_layers + ei) * nc ..][0..nc]);
                        break :blk try e.table.gatherAs(gpa, mine, m.act, sc.s);
                    };
                    const table_rows = try sc.keep(raw_eng);
                    x_in = try moe_mod.engramWrite(&sc, mctx, e, x_in, table_rows, img_in);
                    if (ei + 1 == m.engrams.len and k + 1 == K and ahead.len > 0) {
                        startAheadMacroEngram(m, st, ahead, sub_max) catch {};
                    }
                }
                var pa = try w_mod.hcPre(&sc, c, m.fused, m.hc_mix_nax, x_in, null, cpre_in, &ly.hc_attn, ly.attn_norm);
                const x_attn = pa.x1;
                var expanded = false;
                const a = blk: {
                    var asc = sc.child();
                    defer asc.deinit();
                    var rode: ?qat_mod.Split = null;
                    const ride: ?mla.RideSplit = if (pa.mix.sp == null) .{ .z = pa.mix.z, .out = &rode, .x = x_attn, .expanded = &expanded } else null;
                    const o = try mla.attention(&asc, actx, st, li, pa.h, p0 + sb.off, &sb.sh, w_mod.SPAN, ride);
                    if (rode) |rd| pa.mix.sp = .{ .pre = try sc.keep(asc.out(rd.pre)), .post = try sc.keep(asc.out(rd.post)), .comb = try sc.keep(asc.out(rd.comb)) };
                    break :blk try sc.keep(asc.out(o));
                };
                const pf_ffn = if (expanded)
                    try w_mod.hcPre(&sc, c, m.fused, m.hc_mix_nax, a, null, pa.mix.sp.?.pre, &ly.hc_ffn, ly.ffn_norm)
                else
                    try w_mod.hcPre(&sc, c, m.fused, m.hc_mix_nax, x_attn, .{ .y = a, .prev = pa.mix }, none, &ly.hc_ffn, ly.ffn_norm);
                var mix = pf_ffn.mix;
                const r = try moe_mod.router(&sc, mctx, li, pf_ffn.h, img_in, sb.sh.bos, &mix, false);
                const sf = try mix.splitOnce(&sc, c);
                const idx32 = try sc.astype(r.idx, .int32);
                const wts32 = try sc.astype(r.wts, .float32);

                const vx = try store_mod.storeFixed(&tmp_x, pf_ffn.x1, cap_x, sc.s);
                defer _ = mlx.mlx_array_free(vx);
                const vc = try store_mod.storeFixed(&tmp_cpre, sf.pre, cap_cpre, sc.s);
                defer _ = mlx.mlx_array_free(vc);
                const vh = try store_mod.storeFixed(&sb.h_buf, pf_ffn.h, @intCast(sb.len * D), sc.s);
                defer _ = mlx.mlx_array_free(vh);
                const vpost = try store_mod.storeFixed(&sb.post_buf, sf.post, @intCast(sb.len * hc), sc.s);
                defer _ = mlx.mlx_array_free(vpost);
                const vcomb = try store_mod.storeFixed(&sb.comb_buf, sf.comb, @intCast(sb.len * hc * hc), sc.s);
                defer _ = mlx.mlx_array_free(vcomb);
                const vidx = try store_mod.storeFixed(&sb.idx_buf, idx32, @intCast(sb.len * top_k), sc.s);
                defer _ = mlx.mlx_array_free(vidx);
                const vwts = try store_mod.storeFixed(&sb.wts_buf, wts32, @intCast(sb.len * top_k), sc.s);
                defer _ = mlx.mlx_array_free(vwts);

                var ev: std.ArrayList(A) = .empty;
                defer ev.deinit(gpa);
                try ev.appendSlice(gpa, &.{ vx, vc, vh, vpost, vcomb, vidx, vwts });
                var parked_topk = try gpa.alloc(A, if (is_idx_src and c.index_topk > 0) sb.sh.topk.len else 0);
                @memset(parked_topk, none);
                defer {
                    for (parked_topk) |*v| types.freeHandle(v);
                    if (parked_topk.len > 0) gpa.free(parked_topk);
                }
                if (is_idx_src and c.index_topk > 0) {
                    for (0..sb.sh.topk.len) |si| {
                        if (sb.sh.topk[si].ctx != null) {
                            const tsh = mlx.getShape(sb.sh.topk[si]);
                            if (tsh.len != 2 or tsh[0] <= 0 or tsh[1] <= 0) return error.Dsv41CheckpointMismatch;
                            const src_tk = if (mlx.mlx_array_dtype(sb.sh.topk[si]) == .int32)
                                sb.sh.topk[si]
                            else
                                try sc.astype(sb.sh.topk[si], .int32);
                            parked_topk[si] = try store_mod.storeFixed(&sb.topk_bufs[si], src_tk, sb.topk_caps[si], sc.s);
                            try ev.append(gpa, parked_topk[si]);
                            sb.topk_rows[si] = @intCast(tsh[0]);
                            sb.topk_cols[si] = @intCast(tsh[1]);
                        } else {
                            sb.topk_rows[si] = 0;
                            sb.topk_cols[si] = 0;
                        }
                    }
                }
                try w_mod.appendStateArrays(gpa, &ev, &st.layers[li]);
                try sc_mod.evalAll(ev.items);
            }
            wide_guard.finish() catch |e| {
                log.err("[dsv41-macro] wide_guard.finish failed step=attn li={d} k={d}: {s}\n", .{ li, k, @errorName(e) });
                return e;
            };
            std.mem.swap(?A, &sb.x_buf, &tmp_x);
            std.mem.swap(?A, &sb.cpre_buf, &tmp_cpre);
        }
        attn_ns += @intCast(@max(@as(i96, 0), t_attn.untilNow(io, .boot).nanoseconds));

        // Sub-Phase B: Join background SSD split bank ONCE for layer `li` (outside wide scratch band).
        const t_ssd = std.Io.Timestamp.now(io, .boot);
        var prepared_opt: ?expert_stream.Prepared = null;
        defer if (prepared_opt) |*pr| pr.deinit();
        const rb: *const exl3.Ragged = if (resident_rr) |rr| rr.bank else blk: {
            const pool = core.widePhase();
            defer pool.end();
            split_active = false;
            prepared_opt = try engine.finishPrefillSplitOn(all_experts, s);
            break :blk prepared_opt.?.ragged orelse return error.Dsv41StqLayerNotGrouped;
        };
        const expert_to_slot: ?[]const u16 = if (prepared_opt) |*pr| pr.remapped else null;
        ssd_wait_ns += @intCast(@max(@as(i96, 0), t_ssd.untilNow(io, .boot).nanoseconds));

        // Sub-Phase C: Routed MoE + hcExpand across `k = 0..K-1` against the pinned bank (no extra SSD I/O).
        // When `moe_batch_max > sub_max`, merges consecutive sub-batches into one `stqRoutedEarly` call.
        const t_moe = std.Io.Timestamp.now(io, .boot);
        var k0: usize = 0;
        while (k0 < K) {
            var k1: usize = k0 + 1;
            var batch_rows: usize = subs[k0].len;
            if (use_merged_moe) {
                while (k1 < K and (k1 - k0) < 16 and batch_rows + subs[k1].len <= moe_batch_max) : (k1 += 1) {
                    batch_rows += subs[k1].len;
                }
            }
            if (k1 - k0 == 1) {
                const sb = &subs[k0];
                const n_picks = sb.len * top_k;
                if (expert_to_slot) |map| {
                    const raw_ids = try sc_mod.hostResultI32(sb.idx_buf.?, @intCast(c.experts));
                    for (raw_ids[0..n_picks], slot_scratch[0..n_picks]) |eid, *dst| {
                        if (eid < 0 or eid >= c.experts) return error.ExpertOutOfRange;
                        dst.* = map[@intCast(eid)];
                    }
                }
                var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
                defer wide_guard.deinit();
                {
                    const gscope = try GemmScope.begin();
                    defer gscope.end();
                    var sc = m.scope();
                    defer sc.deinit();
                    const h2 = try sc.keep(try store_mod.viewFixed(sb.h_buf.?, &.{ ci(sb.len), ci(D) }, sc.s));
                    const wts = try sc.keep(try store_mod.viewFixed(sb.wts_buf.?, &.{ ci(sb.len), ci(top_k) }, sc.s));
                    const x1 = try sc.keep(try store_mod.viewFixed(sb.x_buf.?, &.{ ci(sb.len), ci(hc), ci(D) }, sc.s));
                    const post = try sc.keep(try store_mod.viewFixed(sb.post_buf.?, &.{ ci(sb.len), ci(hc) }, sc.s));
                    const comb = try sc.keep(try store_mod.viewFixed(sb.comb_buf.?, &.{ ci(sb.len), ci(hc), ci(hc) }, sc.s));
                    const local = if (expert_to_slot != null)
                        try sc.ints(slot_scratch[0..n_picks], &.{ ci(sb.len), ci(top_k) })
                    else
                        try sc.take(resident_rr.?.map, try sc.keep(try store_mod.viewFixed(sb.idx_buf.?, &.{ ci(sb.len), ci(top_k) }, sc.s)), 0);
                    const y_raw = try moe_mod.stqRoutedEarly(&sc, c.expert_dec.?, @intFromFloat(c.swiglu_limit), rb, h2, local, wts, .{ .layer = m.sharedLayer(li, null) }, null, null);
                    const y = try sc.astype(y_raw, m.act);
                    const x_next = try w_mod.hcExpand(&sc, m.fused, x1, y, post, comb);
                    const vx = try store_mod.storeFixed(&tmp_x, x_next, cap_x, sc.s);
                    defer _ = mlx.mlx_array_free(vx);
                    try sc_mod.evalAll(&.{vx});
                }
                wide_guard.finish() catch |e| {
                    log.err("[dsv41-macro] wide_guard.finish failed step=moe li={d} off={d}: {s}\n", .{ li, sb.off, @errorName(e) });
                    return e;
                };
                std.mem.swap(?A, &sb.x_buf, &tmp_x);
            } else {
                const grp = subs[k0..k1];
                const batch_picks = batch_rows * top_k;
                if (expert_to_slot) |map| {
                    var pick_off: usize = 0;
                    for (grp) |*sb| {
                        const np = sb.len * top_k;
                        const raw_ids = try sc_mod.hostResultI32(sb.idx_buf.?, @intCast(c.experts));
                        for (raw_ids[0..np], slot_scratch[pick_off .. pick_off + np]) |eid, *dst| {
                            if (eid < 0 or eid >= c.experts) return error.ExpertOutOfRange;
                            dst.* = map[@intCast(eid)];
                        }
                        pick_off += np;
                    }
                }
                // Band 1: merged `stqRoutedEarly` over all `batch_rows` rows -> `moe_y_buf`.
                {
                    var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
                    defer wide_guard.deinit();
                    {
                        const gscope = try GemmScope.begin();
                        defer gscope.end();
                        var sc = m.scope();
                        defer sc.deinit();
                        var h_list: [16]A = undefined;
                        var w_list: [16]A = undefined;
                        var i_list: [16]A = undefined;
                        for (grp, 0..) |*sb, gi| {
                            h_list[gi] = try sc.keep(try store_mod.viewFixed(sb.h_buf.?, &.{ ci(sb.len), ci(D) }, sc.s));
                            w_list[gi] = try sc.keep(try store_mod.viewFixed(sb.wts_buf.?, &.{ ci(sb.len), ci(top_k) }, sc.s));
                            if (expert_to_slot == null) {
                                i_list[gi] = try sc.keep(try store_mod.viewFixed(sb.idx_buf.?, &.{ ci(sb.len), ci(top_k) }, sc.s));
                            }
                        }
                        const h_cat = try sc.concat(h_list[0..grp.len], 0);
                        const w_cat = try sc.concat(w_list[0..grp.len], 0);
                        const local_cat = if (expert_to_slot != null)
                            try sc.ints(slot_scratch[0..batch_picks], &.{ ci(batch_rows), ci(top_k) })
                        else
                            try sc.take(resident_rr.?.map, try sc.concat(i_list[0..grp.len], 0), 0);
                        const y_raw = try moe_mod.stqRoutedEarly(&sc, c.expert_dec.?, @intFromFloat(c.swiglu_limit), rb, h_cat, local_cat, w_cat, .{ .layer = m.sharedLayer(li, null) }, null, null);
                        const y = try sc.astype(y_raw, m.act);
                        const vy = try store_mod.storeFixed(&moe_y_buf, y, cap_moe_y, sc.s);
                        defer _ = mlx.mlx_array_free(vy);
                        try sc_mod.evalAll(&.{vy});
                    }
                    wide_guard.finish() catch |e| {
                        log.err("[dsv41-macro] wide_guard.finish failed step=moe_merged li={d} k0={d} rows={d}: {s}\n", .{ li, k0, batch_rows, @errorName(e) });
                        return e;
                    };
                }
                // Once the final merged MoE batch finishes evaluating into `moe_y_buf`, `grouped_union` is no longer
                // read by layer `li`: release its prepared split bank and immediately launch layer `li + 1`'s SSD split
                // read so Band 2 `hcExpand` overlaps with NVMe I/O.
                if (k1 == K) {
                    if (prepared_opt) |*pr| {
                        pr.deinit();
                        prepared_opt = null;
                    }
                    if (li + 1 < split and engine.residentRoute(@intCast(li + 1)) == null) {
                        if (engine.pendingReaders() > 0) _ = mlx.mlx_synchronize(s);
                        engine.drainPendingReaders();
                        try engine.startPrefillSplit(@intCast(li + 1));
                        next_split_started = true;
                    }
                }
                // Band 2: scatter-expand `moe_y_buf` back into each sub-batch's `x_buf`.
                var row_off: usize = 0;
                for (grp) |*sb| {
                    var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
                    defer wide_guard.deinit();
                    {
                        const gscope = try GemmScope.begin();
                        defer gscope.end();
                        var sc = m.scope();
                        defer sc.deinit();
                        const y_all = try sc.keep(try store_mod.viewFixed(moe_y_buf.?, &.{ ci(batch_rows), ci(D) }, sc.s));
                        const y_sub = try sc.slice(y_all, 0, row_off, row_off + sb.len);
                        const x1 = try sc.keep(try store_mod.viewFixed(sb.x_buf.?, &.{ ci(sb.len), ci(hc), ci(D) }, sc.s));
                        const post = try sc.keep(try store_mod.viewFixed(sb.post_buf.?, &.{ ci(sb.len), ci(hc) }, sc.s));
                        const comb = try sc.keep(try store_mod.viewFixed(sb.comb_buf.?, &.{ ci(sb.len), ci(hc), ci(hc) }, sc.s));
                        const x_next = try w_mod.hcExpand(&sc, m.fused, x1, y_sub, post, comb);
                        const vx = try store_mod.storeFixed(&tmp_x, x_next, cap_x, sc.s);
                        defer _ = mlx.mlx_array_free(vx);
                        try sc_mod.evalAll(&.{vx});
                    }
                    wide_guard.finish() catch |e| {
                        log.err("[dsv41-macro] wide_guard.finish failed step=moe_expand li={d} off={d}: {s}\n", .{ li, sb.off, @errorName(e) });
                        return e;
                    };
                    std.mem.swap(?A, &sb.x_buf, &tmp_x);
                    row_off += sb.len;
                }
            }
            k0 = k1;
        }
        moe_ns += @intCast(@max(@as(i96, 0), t_moe.untilNow(io, .boot).nanoseconds));
    }

    // Step 3: CED split compressor at layer `split` across `k = 0..K-1`.
    const t_dec = std.Io.Timestamp.now(io, .boot);
    for (subs) |*sb| {
        var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
        defer wide_guard.deinit();
        {
            const gscope = try GemmScope.begin();
            defer gscope.end();
            var sc = m.scope();
            defer sc.deinit();
            defer sb.clearSharedHandles();
            const x_in = try sc.keep(try store_mod.viewFixed(sb.x_buf.?, &.{ ci(sb.len), ci(hc), ci(D) }, sc.s));
            const cpre_in = try sc.keep(try store_mod.viewFixed(sb.cpre_buf.?, &.{ ci(sb.len), ci(hc) }, sc.s));
            const ly = &m.layers[split];
            const pa = try w_mod.hcPre(&sc, c, m.fused, m.hc_mix_nax, x_in, null, cpre_in, &ly.hc_attn, ly.attn_norm);
            try mla.compress(&sc, actx, st, split, pa.h, p0 + sb.off, none, &sb.sh, null);
            var ev: std.ArrayList(A) = .empty;
            defer ev.deinit(gpa);
            try w_mod.appendStateArrays(gpa, &ev, &st.layers[split]);
            try sc_mod.evalAll(ev.items);
        }
        wide_guard.finish() catch |e| {
            log.err("[dsv41-macro] wide_guard.finish failed step=compress off={d}: {s}\n", .{ sb.off, @errorName(e) });
            return e;
        };
    }

    if (want_opt == null) {
        for (subs[0..subs_init]) |*sb| sb.freeBufs();
        freeOpt(&tmp_x);
        freeOpt(&tmp_cpre);
        freeOpt(&moe_y_buf);
        core.trim();
        dsv41_model.reportChunk(m, N);
        st.n = p0 + N;
        m.state_only_used += 1;
        dec_ns = @intCast(@max(@as(i96, 0), t_dec.untilNow(io, .boot).nanoseconds));
        const tot_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), t_all.untilNow(io, .boot).nanoseconds))) / 1e6;
        log.info("[dsv41-macro] state-only N={d} K={d} layers=0..{d} total={d:.1}ms (attn={d:.1}ms ssd_wait={d:.1}ms moe={d:.1}ms comp={d:.1}ms)\n", .{
            N, K, split, tot_ms, @as(f64, @floatFromInt(attn_ns)) / 1e6, @as(f64, @floatFromInt(ssd_wait_ns)) / 1e6, @as(f64, @floatFromInt(moe_ns)) / 1e6, @as(f64, @floatFromInt(dec_ns)) / 1e6,
        });
        return none;
    }

    // Extract last `window` rows into tiny fixed tail buffers, then free all K macro buffers before decoder layers `split..layers`.
    const t: usize = c.window;
    const cap_tx: c_int = @intCast(t * hc * D);
    const cap_tc: c_int = @intCast(t * hc);
    var tail_x_buf: ?A = null;
    var tail_cpre_buf: ?A = null;
    var tail_img_buf: ?A = null;
    defer freeOpt(&tail_x_buf);
    defer freeOpt(&tail_cpre_buf);
    defer freeOpt(&tail_img_buf);
    // A tail row is an image row only inside a sub-batch that splices; elsewhere its image id is a plain token.
    const tail_img = for (N - t..N) |g| {
        if (subs[g / sub_max].img_buf != null and ids[g] == c.image_token_id) break true;
    } else false;
    {
        const pool = core.widePhase();
        defer pool.end();
        tail_x_buf = try allocRing1D(cap_tx, m.act, s);
        tail_cpre_buf = try allocRing1D(cap_tc, .float32, s);
        if (tail_img) tail_img_buf = try allocRing1D(ci(t), .bool_, s);
    }
    {
        var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
        defer wide_guard.deinit();
        {
            var sc = m.scope();
            defer sc.deinit();
            const last_sb = &subs[K - 1];
            const tx, const tc = if (last_sb.len >= t) blk: {
                const xv = try sc.keep(try store_mod.viewFixed(last_sb.x_buf.?, &.{ ci(last_sb.len), ci(hc), ci(D) }, sc.s));
                const cv = try sc.keep(try store_mod.viewFixed(last_sb.cpre_buf.?, &.{ ci(last_sb.len), ci(hc) }, sc.s));
                break :blk .{ try sc.slice(xv, 0, last_sb.len - t, last_sb.len), try sc.slice(cv, 0, last_sb.len - t, last_sb.len) };
            } else blk: {
                const prev_sb = &subs[K - 2];
                const need_prev = t - last_sb.len;
                const pxv = try sc.keep(try store_mod.viewFixed(prev_sb.x_buf.?, &.{ ci(prev_sb.len), ci(hc), ci(D) }, sc.s));
                const pcv = try sc.keep(try store_mod.viewFixed(prev_sb.cpre_buf.?, &.{ ci(prev_sb.len), ci(hc) }, sc.s));
                const lxv = try sc.keep(try store_mod.viewFixed(last_sb.x_buf.?, &.{ ci(last_sb.len), ci(hc), ci(D) }, sc.s));
                const lcv = try sc.keep(try store_mod.viewFixed(last_sb.cpre_buf.?, &.{ ci(last_sb.len), ci(hc) }, sc.s));
                const xs = try sc.concat(&.{ try sc.slice(pxv, 0, prev_sb.len - need_prev, prev_sb.len), lxv }, 0);
                const cs = try sc.concat(&.{ try sc.slice(pcv, 0, prev_sb.len - need_prev, prev_sb.len), lcv }, 0);
                break :blk .{ xs, cs };
            };
            const vtx = try store_mod.storeFixed(&tail_x_buf, tx, cap_tx, sc.s);
            defer _ = mlx.mlx_array_free(vtx);
            const vtc = try store_mod.storeFixed(&tail_cpre_buf, tc, cap_tc, sc.s);
            defer _ = mlx.mlx_array_free(vtc);
            const timg: A = if (!tail_img)
                none
            else if (last_sb.len >= t)
                try imgSlice(&sc, last_sb, last_sb.len - t, last_sb.len)
            else
                try sc.concat(&.{
                    try imgSlice(&sc, &subs[K - 2], subs[K - 2].len - (t - last_sb.len), subs[K - 2].len),
                    try imgSlice(&sc, last_sb, 0, last_sb.len),
                }, 0);
            const vti: A = if (timg.ctx != null) try store_mod.storeFixed(&tail_img_buf, timg, ci(t), sc.s) else none;
            defer if (vti.ctx != null) {
                _ = mlx.mlx_array_free(vti);
            };
            try sc_mod.evalAll(if (vti.ctx != null) &.{ vtx, vtc, vti } else &.{ vtx, vtc });
        }
        try wide_guard.finish();
    }

    // Reclaim all K macro sub-batch buffers before decoder replay.
    for (subs[0..subs_init]) |*sb| sb.freeBufs();
    freeOpt(&tmp_x);
    freeOpt(&tmp_cpre);
    freeOpt(&moe_y_buf);
    core.trim();

    // Run CED decoder layers `split..c.layers` + `finishPass` on the `t`-row tail inside one wide band.
    var logits: A = none;
    {
        var wide_guard = try p.host.beginWideBand(plan.region.wide_band_limit);
        defer wide_guard.deinit();
        {
            const gscope = try GemmScope.begin();
            defer gscope.end();
            var dec_sh = try w_mod.Shared.init(gpa, (t + w_mod.SPAN - 1) / w_mod.SPAN);
            var dec_sh_owned = true;
            errdefer if (dec_sh_owned) dec_sh.deinit(gpa);
            try dec_sh.setBos(gpa, s, c, ids[N - t ..]);
            dec_sh.floor = p0 + N - t;
            const dx, const dc, const di = blk: {
                var sc = m.scope();
                defer sc.deinit();
                const xv = try sc.keep(try store_mod.viewFixed(tail_x_buf.?, &.{ ci(t), ci(hc), ci(D) }, sc.s));
                const cv = try sc.keep(try store_mod.viewFixed(tail_cpre_buf.?, &.{ ci(t), ci(hc) }, sc.s));
                const xc = try sc.contiguous(xv);
                const cc = try sc.contiguous(cv);
                const ic: ?A = if (tail_img_buf) |b|
                    try sc.contiguous(try sc.keep(try store_mod.viewFixed(b, &.{ci(t)}, sc.s)))
                else
                    null;
                break :blk .{
                    sc.out(xc),
                    sc.out(cc),
                    if (ic) |v| sc.out(v) else none,
                };
            };
            var dec_img_owned = true;
            errdefer if (dec_img_owned and di.ctx != null) {
                _ = mlx.mlx_array_free(di);
            };
            var dec_pass = dsv41_model.Pass{
                .st = st,
                .ids = ids[N - t ..],
                .p0 = p0 + N - t,
                .span = w_mod.SPAN,
                .rows = try gpa.alloc(u32, 0),
                .x = dx,
                .cpre = dc,
                .sh = dec_sh,
                .report_rows = N,
                .img = di,
            };
            dec_sh_owned = false;
            dec_img_owned = false;
            defer dec_pass.deinit(gpa);
            errdefer moe_mod.pipeDrain(m.pipeCtx()) catch {};
            try dsv41_model.runLayers(m, &dec_pass, split, c.layers);
            logits = try dsv41_model.finishPass(m, &dec_pass, want_opt.?);
            try moe_mod.pipeDrain(m.pipeCtx());
        }
        errdefer if (logits.ctx != null) {
            _ = mlx.mlx_array_free(logits);
        };
        wide_guard.finish() catch |e| {
            log.err("[dsv41-macro] wide_guard.finish failed step=decode: {s}\n", .{@errorName(e)});
            return e;
        };
    }
    dec_ns = @intCast(@max(@as(i96, 0), t_dec.untilNow(io, .boot).nanoseconds));
    const tot_ms = @as(f64, @floatFromInt(@max(@as(i96, 0), t_all.untilNow(io, .boot).nanoseconds))) / 1e6;
    log.info("[dsv41-macro] final N={d} K={d} layers=0..{d}+{d} total={d:.1}ms (attn={d:.1}ms ssd_wait={d:.1}ms moe={d:.1}ms dec={d:.1}ms)\n", .{
        N, K, split, c.layers - split, tot_ms, @as(f64, @floatFromInt(attn_ns)) / 1e6, @as(f64, @floatFromInt(ssd_wait_ns)) / 1e6, @as(f64, @floatFromInt(moe_ns)) / 1e6, @as(f64, @floatFromInt(dec_ns)) / 1e6,
    });
    return logits;
}

test "dsv41 macro: macroMoeMaxRows bounds against geometry, wide host ring, and bf16" {
    const t = std.testing;
    // Flash geometry (dim=5120, moe_inter=2048, top_k=6): 2.5 GB scratch + 4 MiB host ring fits 8192 rows.
    try t.expectEqual(@as(usize, 8192), macroMoeMaxRows(2048, 5120, 2048, 6, .bfloat16, 2_500_000_000, 4 * 1024 * 1024));
    // Non-Engram small host ring (64 KiB -> 32 KiB half budget / 24 B/row = 1365 < 4096): disables merge to sub_max.
    try t.expectEqual(@as(usize, 2048), macroMoeMaxRows(2048, 5120, 2048, 6, .bfloat16, 2_500_000_000, 64 * 1024));
    // 256 KiB host ring -> 128 KiB half budget / 24 B/row = 5461 -> caps merge at 4096 (not 8192).
    try t.expectEqual(@as(usize, 4096), macroMoeMaxRows(2048, 5120, 2048, 6, .bfloat16, 2_500_000_000, 256 * 1024));
    // Float32 activations disable merged MoE cleanly.
    try t.expectEqual(@as(usize, 2048), macroMoeMaxRows(2048, 5120, 2048, 6, .float32, 2_500_000_000, 4 * 1024 * 1024));
    // Tiny geometry (dim=256, moe_inter=128, top_k=2, sub_max=24) merges cleanly within small arena.
    try t.expect(macroMoeMaxRows(24, 256, 128, 2, .bfloat16, 4 * 1024 * 1024, 16 * 1024) >= 48);
}

test "dsv41 macro: macroScratchBytes scales linearly with sub-batches and accounts for engram_pf and tail" {
    const base_spec: ScratchSpec = .{
        .dim = 5120,
        .hc = 4,
        .moe_inter = 2048,
        .top_k = 6,
        .index_topk = 2048,
        .window = 128,
        .act = .bfloat16,
        .sub_max = 2048,
        .wide_scratch_bytes = 2_500_000_000,
        .wide_host_bytes = 4 * 1024 * 1024,
    };
    const k2 = macroScratchBytes(base_spec, 2);
    const k8 = macroScratchBytes(base_spec, 8);
    try std.testing.expect(k2 > 300 * 1024 * 1024 and k2 < 520 * 1024 * 1024);
    try std.testing.expect(k8 > 950 * 1024 * 1024 and k8 < 1350 * 1024 * 1024);
    try std.testing.expect(k8 > k2);
    var eng_spec = base_spec;
    eng_spec.engram_layers = 2;
    eng_spec.engram_cols = 24;
    const k8_eng = macroScratchBytes(eng_spec, 8);
    // 16384 * 2 * 24 * 264 ~= 198 MiB additional UMA Engram prefetch staging.
    try std.testing.expectEqual(@as(u64, 8 * 2048 * 2 * 24 * 264), k8_eng - k8);
}

test "dsv41 macro: capSubBatchesForHeadroom disables macro when ceiling > 0 and avail == 0" {
    const t = std.testing;
    const ceiling: u64 = 59_000 * 1024 * 1024;
    const spec: ScratchSpec = .{
        .dim = 5120,
        .hc = 4,
        .moe_inter = 2048,
        .top_k = 6,
        .index_topk = 2048,
        .window = 128,
        .act = .bfloat16,
        .engram_layers = 2,
        .engram_cols = 24,
        .sub_max = 2048,
        .wide_scratch_bytes = 2_500_000_000,
        .wide_host_bytes = 4 * 1024 * 1024,
    };
    // Exhausted memory (avail == 0) under a real GPU ceiling MUST fall back to 1 (base_step), never K=8.
    try t.expectEqual(@as(usize, 1), capSubBatchesForHeadroom(8, spec, ceiling, 0));
    // Plenty of headroom (4 GiB) keeps full K=8.
    try t.expectEqual(@as(usize, 8), capSubBatchesForHeadroom(8, spec, ceiling, 4 * 1024 * 1024 * 1024));
    // Tight headroom (1.05 GiB) scales down below K=8 while still fitting K=2..3 safely with 512 MiB cushion.
    const mid = capSubBatchesForHeadroom(8, spec, ceiling, 1050 * 1024 * 1024);
    try t.expect(mid >= 2 and mid < 8);
}

test "dsv41 macro: visionReady, splicesRows, and sub-batch vision offset progression" {
    const t = std.testing;
    const dim: usize = 4;
    const total_rows: usize = 5;
    const img_id: u32 = 99;

    const row_data: [total_rows * dim]f32 = @splat(0);
    const rows = mlx.mlx_array_new_data(&row_data, &[_]c_int{ @intCast(total_rows), @intCast(dim) }, 2, .float32);
    defer _ = mlx.mlx_array_free(rows);
    const bias = mlx.mlx_array_new_float(0);
    defer _ = mlx.mlx_array_free(bias);

    var layers: [3]w_mod.Layer = undefined;
    for (&layers) |*ly| ly.gate_bias_vl = none;
    var m: Model = undefined;
    m.cfg = std.mem.zeroes(@TypeOf(m.cfg));
    m.cfg.dim = dim;
    m.cfg.layers = layers.len;
    m.cfg.image_token_id = img_id;
    m.layers = &layers;

    // Without vision or once all rows are consumed, missing gate_bias_vl never blocks macro.
    try t.expect(visionReady(&m, null));
    try t.expect(visionReady(&m, .{ .rows = rows, .offset = total_rows }));
    try t.expect(visionReady(&m, .{ .rows = rows, .offset = total_rows + 2 }));

    // With rows left, every layer must carry gate_bias_vl.
    try t.expect(!visionReady(&m, .{ .rows = rows, .offset = 0 }));
    for (&layers) |*ly| ly.gate_bias_vl = bias;
    try t.expect(visionReady(&m, .{ .rows = rows, .offset = 0 }));
    try t.expect(visionReady(&m, .{ .rows = rows, .offset = total_rows - 1 }));
    layers[1].gate_bias_vl = none;
    try t.expect(!visionReady(&m, .{ .rows = rows, .offset = 0 }));
    layers[1].gate_bias_vl = bias;
    layers[2].gate_bias_vl = none;
    try t.expect(!visionReady(&m, .{ .rows = rows, .offset = total_rows - 1 }));

    // splicesRows and subBatchVision offset progression across text, boundary-crossing image, and exhausted literal.
    try t.expect(!dsv41_model.splicesRows(&m, &.{ 1, img_id }, null));
    try t.expect(!dsv41_model.splicesRows(&m, &.{ 1, 2 }, .{ .rows = rows, .offset = 0 }));
    try t.expect(dsv41_model.splicesRows(&m, &.{ 1, img_id }, .{ .rows = rows, .offset = total_rows - 1 }));
    try t.expect(!dsv41_model.splicesRows(&m, &.{ 1, img_id }, .{ .rows = rows, .offset = total_rows }));

    const base_v: dsv41_model.VisionRows = .{ .rows = rows, .offset = 1 };
    var consumed: usize = 0;
    try t.expect(subBatchVision(&m, &.{ 1, 2, 3 }, null, &consumed) == null);
    try t.expectEqual(@as(usize, 0), consumed);
    try t.expect(subBatchVision(&m, &.{ 1, 2, 3 }, base_v, &consumed) == null);
    try t.expectEqual(@as(usize, 0), consumed);
    const sb1 = subBatchVision(&m, &.{ 1, img_id, img_id }, base_v, &consumed) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 1), sb1.offset);
    try t.expectEqual(@as(usize, 2), consumed);
    const sb2 = subBatchVision(&m, &.{ img_id, 4, img_id }, base_v, &consumed) orelse return error.TestUnexpectedResult;
    try t.expectEqual(@as(usize, 3), sb2.offset);
    try t.expectEqual(@as(usize, 4), consumed);
    try t.expect(subBatchVision(&m, &.{ 5, img_id, 6 }, base_v, &consumed) == null);
    try t.expectEqual(@as(usize, 5), consumed);

    m.cfg.image_token_id = 0;
    consumed = 0;
    try t.expect(!dsv41_model.splicesRows(&m, &.{ 0, img_id }, base_v));
    try t.expect(subBatchVision(&m, &.{ 0, img_id }, base_v, &consumed) == null);
    try t.expectEqual(@as(usize, 0), consumed);
}

test "dsv41 macro: macroAvailFor deducts Engram host RAM only from static_ledger headroom" {
    const t = std.testing;
    const mib: u64 = 1024 * 1024;
    const ceiling: u64 = 42 * 1024 * mib;
    const spec: ScratchSpec = .{
        .dim = 5120,
        .hc = 4,
        .moe_inter = 2304,
        .top_k = 6,
        .index_topk = 512,
        .window = 128,
        .act = .bfloat16,
        .engram_layers = 2,
        .engram_cols = 24,
        .sub_max = 2048,
        .wide_scratch_bytes = 900 * mib,
        .wide_host_bytes = 4 * mib,
    };
    try t.expectEqual(@as(u64, 2560 * mib), macroAvailFor(2560 * mib, null, 1995 * mib));
    for ([_]u64{ 545 * mib, 1090 * mib, 1995 * mib }) |engram_bytes| {
        const avail = macroAvailFor(4096 * mib, 128 * mib + engram_bytes, engram_bytes);
        try t.expectEqual(@as(u64, 128 * mib), avail);
        try t.expectEqual(@as(usize, 1), capSubBatchesForHeadroom(8, spec, ceiling, avail));
    }
    const live_bound = macroAvailFor(2560 * mib, 5120 * mib, 1995 * mib);
    try t.expectEqual(@as(u64, 2560 * mib), live_bound);
    try t.expect(capSubBatchesForHeadroom(8, spec, ceiling, live_bound) >= 4);
    try t.expectEqual(@as(u64, 0), macroAvailFor(4096 * mib, 256 * mib, 545 * mib));
}
