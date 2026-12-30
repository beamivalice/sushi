//! DeepSeek-V4.1's own terms of the bill: the compressed state, the restore points and the forward cap.
const std = @import("std");
const model_mod = @import("../model.zig");
const bills_policy = @import("../billing/policy.zig");
const bills_ledger = @import("../billing/ledger_plan.zig");
const bills_server_state = @import("../runtime_state.zig");
const dsv41_config = @import("dsv41_config.zig");
const prefix_controller = @import("../arch/prefix_controller.zig");
const kv_disk_cache = @import("../kv_disk_client.zig");
const prefix_cache_mod = @import("../prefix_cache_client.zig");
const ledger = @import("../billing/ledger.zig");
const engram = @import("../engram_store_types.zig");
const pool_class = @import("../tensor/pool_class.zig");
const sched = @import("../arch/sched_types.zig");
const Room = @import("../kv_cache.zig").Room;
const kv_offload_types = @import("../kv_offload/types.zig");
const dsv41_slab_layout = @import("dsv41_slab_layout.zig");

pub const Terms = ledger.RequestTerms;

/// Pinned tail slabs kept in-pool per offloaded `(req_slot, kv_source)` layer.
pub const offload_pinned_tail_slabs: u8 = 3;
/// Resolution windows pinned per offloaded layer (`PageGeometry.max_pinned_windows`).
pub const offload_max_pinned_windows: u16 = 2;
/// Maximum `isKvSource` layers supported by the DS4.1 SSD KV-offload runtime (`dsv41_offload.max_kv_sources`).
pub const max_kv_sources: u16 = 16;

/// Number of `isKvSource` compressed stores (`ls.comp`) offloaded to the slab pool.
pub fn kvSourceCount(c: *const dsv41_config.Config) u16 {
    var n: u16 = 0;
    for (0..c.layers) |l| {
        if (c.isKvSource(l)) n += 1;
    }
    return n;
}

/// RAM-resident index-key bytes/token: only `isOwner` layers grow `idx_k` in RAM under offload
/// (dense-scanned every decode step, never offloaded). Mirrors `Config.stateBytesPerToken`'s
/// index term (`indexRowBytes = width/2 + width/32` per `ratio` tokens).
pub fn indexBytesPerToken(c: *const dsv41_config.Config) u64 {
    var raw: u64 = 0;
    for (0..c.layers) |l| {
        if (!c.isOwner(l)) continue;
        const r: u64 = @max(c.ratios[l], 1);
        raw +|= std.math.divCeil(u64, @as(u64, c.index_head_dim) / 2 + @as(u64, c.index_head_dim) / 32, r) catch unreachable;
    }
    return raw;
}

/// Per-token RAM rate while SSD offload is active: resident `idx_k` + the 4 B/page-index term.
pub fn offloadedBytesPerToken(c: *const dsv41_config.Config) u64 {
    const g = pageGeometryFor(c);
    if (g.offloaded_layers == 0) return c.stateBytesPerToken();
    return indexBytesPerToken(c) + g.page_index_bytes_per_token;
}

/// Active-tail pool bytes one request pins per offloaded layer (billed in `fixed`, not per-token).
fn activeTailBytes(c: *const dsv41_config.Config) u64 {
    const g = pageGeometryFor(c);
    return @as(u64, g.offloaded_layers) * g.pinned_tail_slabs_per_layer * g.page_bytes;
}

/// `indexRowBytes` twin for the offloaded reserved/growth math below (pool-classed on engine).
fn offloadPackedStoreBytes(rows: u64, width: u32) u64 {
    return pool_class.poolBytes(@intCast(rows * (width / 2))) + pool_class.poolBytes(@intCast(rows * (width / 32)));
}

/// Row-store bytes a request ending at `end` reserves in RAM while offload is active: only the
/// `isOwner` `idx_k` stores (the `ls.comp` stores live in the slab pool, billed on `kv_slab`).
fn offloadStateReservedBytes(c: *const dsv41_config.Config, end: u64) u64 {
    var bytes: u64 = 0;
    for (0..c.layers) |l| {
        if (!c.isOwner(l)) continue;
        const rows = c.storeRows(l, end);
        bytes += offloadPackedStoreBytes(rows, c.index_head_dim);
    }
    return bytes;
}

fn offloadActive(config: *const model_mod.ModelConfig, c: *const dsv41_config.Config) bool {
    return config.kv_offload_active and pageGeometryFor(c).offloaded_layers > 0;
}

/// DS4.1 slab page geometry for the SSD offload core: 16 KiB pages of 56 compressed rows
/// (`head_dim=512, group=16`), one window = `index_topk` unique pages per offloaded layer.
pub fn pageGeometryFor(c: *const dsv41_config.Config) kv_offload_types.PageGeometry {
    if (c.comp_i8) return .{};
    const n_src = kvSourceCount(c);
    if (n_src == 0 or c.index_topk == 0) return .{};
    const layout = dsv41_slab_layout.SlabLayout.init(c.head_dim, 16) catch return .{};
    const offloaded: u32 = n_src;
    const idx_per_tok = indexBytesPerToken(c);
    const page_idx = std.math.divCeil(u64, @as(u64, offloaded) * @sizeOf(u32), layout.rows_per_slab) catch unreachable;
    if (layout.rows_per_slab > std.math.maxInt(u16) or offloaded > max_kv_sources or
        idx_per_tok > std.math.maxInt(u32) or page_idx > std.math.maxInt(u32)) return .{};
    return .{
        .page_bytes = layout.page_bytes,
        .page_tokens = @intCast(layout.rows_per_slab),
        .offloaded_layers = @intCast(offloaded),
        .pinned_tail_slabs_per_layer = offload_pinned_tail_slabs,
        .max_unique_pages_per_window = c.index_topk,
        .max_pinned_windows = offload_max_pinned_windows,
        .page_index_bytes_per_token = @intCast(page_idx),
        .summary_bytes_per_token = @intCast(idx_per_tok),
    };
}

/// Minimum `slab_pool` bytes to statically admit `conc` requests without evictor deadlock.
pub fn offloadRequiredPoolBytes(c: *const dsv41_config.Config, conc: u32, lru_headroom_slabs: u32) u64 {
    const g = pageGeometryFor(c);
    if (g.offloaded_layers == 0) return 0;
    return g.requiredSlabs(@max(conc, 1), lru_headroom_slabs) *| g.page_bytes;
}

/// Largest concurrency statically admitted by `pool_bytes` of slab pool.
pub fn offloadAdmittedConcurrency(c: *const dsv41_config.Config, pool_bytes: u64, max_conc: u32, lru_headroom_slabs: u32) u32 {
    const g = pageGeometryFor(c);
    if (g.offloaded_layers == 0) return 0;
    return kv_offload_types.HostPlan.compute(g, pool_bytes, max_conc, lru_headroom_slabs).admitted_c;
}

/// Host-tier MLX-free KV-offload hook re-exported by `src/dsv41/arch.zig` for `src/arch/kv_offload.zig`.
pub const kv_offload = struct {
    pub const policy: kv_offload_types.Policy = .host_predictive_exact;

    pub fn pageGeometry(config: *const model_mod.ModelConfig, kv_bits: u8) kv_offload_types.PageGeometry {
        _ = kv_bits;
        const c = dsv41_config.ofPtr(config) orelse return .{};
        return pageGeometryFor(c);
    }

    /// Exact worst-case `.kvp` bytes for one DeepSeek-V4.1 slot at `ctx_tokens`: sums every `isKvSource`
    /// layer using its actual `ratios[li]` compression ratio and `56 rows / 16 KiB` slab layout.
    pub fn spillBytesPerRequest(config: *const model_mod.ModelConfig, kv_bits: u8, ctx_tokens: u64) u64 {
        _ = kv_bits;
        if (ctx_tokens == 0) return 0;
        const c = dsv41_config.ofPtr(config) orelse return 0;
        if (c.comp_i8 or c.index_topk == 0) return 0;
        const layout = dsv41_slab_layout.SlabLayout.init(c.head_dim, 16) catch return 0;
        const rps: u64 = layout.rows_per_slab;
        if (rps == 0) return 0;
        var total_pages: u64 = 0;
        var n_src: u32 = 0;
        for (0..c.layers) |li| {
            if (!c.isKvSource(li)) continue;
            n_src += 1;
            const r: u64 = c.ratios[li];
            if (r == 0) continue;
            const rows: u64 = ctx_tokens / r;
            if (rows > 0) total_pages +|= (rows +| (rps - 1)) / rps;
        }
        if (n_src == 0 or n_src > max_kv_sources) return 0;
        return kv_offload_types.kvp_header_bytes +| (total_pages *| @as(u64, layout.page_bytes));
    }
};

comptime {
    std.debug.assert(dsv41_config.max_layers == @import("../kv_cache.zig").store_layers_max);
}

/// Resident GPU weight bytes held by a loaded loop export (entry matrices + core/coda LoRAs).
/// Returns 0 when loop is OFF (`meta_resident_bytes == 0`).
pub fn loopResidentBytes(meta_resident_bytes: u64) u64 {
    return meta_resident_bytes;
}

/// Effective RAM headroom above DeepSeek's conservative model bill, honoring `--memory-budget-gb` overrides.
pub fn engramHeadroomBytes(config: *const model_mod.ModelConfig) u64 {
    const total = config.host_total_mem_bytes orelse @import("../status.zig").getTotalMemBytes();
    const tenths: u32 = if (config.expert_memory_budget_tenths > 0)
        config.expert_memory_budget_tenths
    else
        config.overrides.memory_budget_tenths;
    const budget: u64 = if (tenths > 0) (@as(u64, tenths) * (1 << 30)) / 10 else 0;
    return engram.headroomBytesForBudget(total, budget);
}

pub fn engramPolicy(config: *const model_mod.ModelConfig) engram.HostPolicy {
    return .{ .headroom = engramHeadroomBytes(config), .options = config.engramOptions(), .total_mem = config.host_total_mem_bytes };
}

/// Host memory plan for DeepSeek Engram honoring `--memory-budget-gb` overrides on `config`.
pub fn engramHostPlanForConfig(config: *const model_mod.ModelConfig) engram.HostPlan {
    const c = dsv41_config.ofPtr(config) orelse return .{};
    return engramPolicy(config).forLoad(c.engram, 0);
}

/// True when tensor parallelism is active via initialized runtime state, CLI overrides, or TP env vars.
pub fn tpActiveForConfig(config: *const model_mod.ModelConfig) bool {
    if (@import("../tp_types.zig").on()) return true;
    const rs = @import("../tp/slice_plan.zig").resolveRankSize(config.tp.rank, config.tp.size, config.tp.ibv_devices) catch {
        return (config.tp.size orelse 1) > 1 or config.tp.ibv_devices != null;
    };
    return rs.size > 1;
}

/// Active DSv4.1 verify rollback slack for `config` (`64` on resident single-node NAX GPU; `16` otherwise).
pub fn verifySlackForConfig(config: *const model_mod.ModelConfig) u32 {
    return dsv41_config.verifySlackFor(config.expert_resident, tpActiveForConfig(config), @import("sushi_trellis").kernels.gemmNaxOn());
}

/// Extra SWA window-ring bytes held by one active request slot for `(depth - 1) * core_len`
/// looped core passes with opt-in `ring_window` (`0` = full `c.window`), sized at Cooler's pool
/// class (`pool_class.poolBytes`) including explicit verify rollback slack when `dspark` is true.
/// Returns 0 when loop is OFF (`extra_layers == 0`).
pub fn loopExtraRingBytesWithWindowSlack(c: *const dsv41_config.Config, extra_layers: usize, dspark: bool, ring_window: u32, vslack: u32) u64 {
    if (extra_layers == 0) return 0;
    const slack: u64 = if (dspark) @max(vslack, dsv41_config.ring_slack) else 0;
    const win: u64 = @import("dsv41_loop.zig").extraRingWindow(c.window, ring_window);
    const one_ring = pooledBufferBytes(win +| slack, c.head_dim, dsv41_config.act_bytes);
    return @as(u64, extra_layers) *| one_ring;
}

/// Extra SWA window-ring bytes held by one active request slot for `(depth - 1) * core_len`
/// looped core passes with opt-in `ring_window` (`0` = full `c.window`), sized at Cooler's pool
/// class (`pool_class.poolBytes`) including DSpark verify slack when `dspark` is true.
/// Returns 0 when loop is OFF (`extra_layers == 0`).
pub fn loopExtraRingBytesWithWindow(c: *const dsv41_config.Config, extra_layers: usize, dspark: bool, ring_window: u32) u64 {
    return loopExtraRingBytesWithWindowSlack(c, extra_layers, dspark, ring_window, dsv41_config.ring_slack);
}

/// Extra SWA window-ring bytes held by one active request slot for `(depth - 1) * core_len`
/// looped core passes, sized at Cooler's pool class (`pool_class.poolBytes`) including DSpark
/// verify slack when `dspark` is true. Returns 0 when loop is OFF (`extra_layers == 0`).
pub fn loopExtraRingBytesWith(c: *const dsv41_config.Config, extra_layers: usize, dspark: bool) u64 {
    return loopExtraRingBytesWithWindow(c, extra_layers, dspark, @import("dsv41_loop.zig").ringWindow());
}

/// Extra SWA window-ring bytes held per active request slot for `extra_layers` looped passes
/// (`(depth - 1) * core_len` 128-token SWA window rings, with verify slack when `c.dspark.block > 0`).
/// Returns 0 when loop is OFF (`extra_layers == 0`).
pub fn loopExtraRingBytes(c: *const dsv41_config.Config, extra_layers: usize) u64 {
    return loopExtraRingBytesWith(c, extra_layers, c.dspark.block > 0);
}

/// Pool-classed GPU bytes held by one `PassFixed.urows[slot]` unpacked compressed-KV cache buffer
/// (`slot_row_cap * index_topk * head_dim * act_bytes` rounded up to Cooler's pool size class).
/// Returns 0 when compressed-KV indexing is disabled (`c.index_topk == 0`).
pub fn passFixedUrowsSlotBytes(c: *const dsv41_config.Config) u64 {
    const elems: u64 = @import("dsv41_store.zig").PassFixed.urowsSlotElems(c);
    if (elems == 0) return 0;
    return pool_class.poolBytes(@intCast(elems *| dsv41_config.act_bytes));
}

/// Total pool-classed GPU bytes held by `PassFixed.urows[0..n_slots]` for `slot_cap` active slots
/// (clamped to `[1, joinedSlotsCap()]`).
pub fn passFixedUrowsBytesForSlots(c: *const dsv41_config.Config, slot_cap: usize) u64 {
    const n_slots: u64 = std.math.clamp(slot_cap, 1, @import("dsv41_store.zig").joinedSlotsCap());
    return n_slots *| passFixedUrowsSlotBytes(c);
}

/// Total pool-classed GPU bytes held by `PassFixed.urows[0..n_slots]` (`joinedSlotsCap()` when
/// `serves_rows` is true — 64 on NAX, 16 on SIMD — else 1).
pub fn passFixedUrowsBytes(c: *const dsv41_config.Config, serves_rows: bool) u64 {
    const n_slots: usize = if (serves_rows) @import("dsv41_store.zig").joinedSlotsCap() else 1;
    return passFixedUrowsBytesForSlots(c, n_slots);
}

/// Exact pool-classed GPU byte delta of sizing `PassFixed.urows[1..n_slots]` for full `slot_row_cap`
/// rows instead of 1 row per secondary slot, for `slot_cap` active slots (clamped to `[1, joinedSlotsCap()]`).
pub fn passFixedUrowsDeltaBytesForSlots(c: *const dsv41_config.Config, slot_cap: usize) u64 {
    if (c.index_topk == 0 or c.head_dim == 0) return 0;
    const store = @import("dsv41_store.zig");
    const n_slots: usize = std.math.clamp(slot_cap, 1, store.joinedSlotsCap());
    if (n_slots <= 1) return 0;
    const full_slot = passFixedUrowsSlotBytes(c);
    const one_row_slot = pool_class.poolBytes(@intCast(@as(u64, c.index_topk) *| @as(u64, c.head_dim) *| dsv41_config.act_bytes));
    return (@as(u64, n_slots) - 1) *| (full_slot -| one_row_slot);
}

/// Exact pool-classed GPU byte delta of sizing `PassFixed.urows[1..n_slots]` for full `slot_row_cap`
/// rows instead of 1 row per secondary slot (0 when `!serves_rows` or `c.index_topk == 0`).
pub fn passFixedUrowsDeltaBytes(c: *const dsv41_config.Config, serves_rows: bool) u64 {
    if (!serves_rows) return 0;
    return passFixedUrowsDeltaBytesForSlots(c, @import("dsv41_store.zig").joinedSlotsCap());
}

fn activeExtraLayers(config: *const model_mod.ModelConfig, c: *const dsv41_config.Config) usize {
    if (!config.loop.billedActive()) return 0;
    const stamped = c.loopExtraLayers();
    if (stamped > 0) return stamped;
    if (config.loop.core_end > config.loop.core_start and config.loop.billedDepth() > 1) {
        return @as(usize, config.loop.billedDepth() - 1) * @as(usize, config.loop.core_end - config.loop.core_start);
    }
    return 0;
}

fn fixedWithLoop(config: *const model_mod.ModelConfig, c: *const dsv41_config.Config) u64 {
    const has_dspark = config.drafterOn();
    const has_slack = has_dspark or c.lookupSpecOn(has_dspark);
    const vslack = verifySlackForConfig(config);
    return c.stateFixedBytesWithSlack(has_dspark, has_slack, vslack) +|
        loopExtraRingBytesWithWindowSlack(c, activeExtraLayers(config, c), has_slack, @import("dsv41_loop.zig").ringWindow(), vslack);
}

/// The restore points a DeepSeek prefill holds in RAM while it runs: with a RAM tier the capped list plus the copy
/// taken before a thin, each a full copy of the state at most `seq` tokens deep; SSD-first only what is in flight to
/// the tier. Zero with no prefix cache at all.
pub fn checkpointReserve(config: *const model_mod.ModelConfig, seq: u64, chunk: u64) u64 {
    const c = dsv41_config.ofPtr(config) orelse return 0;
    const base = bills_policy.launchCheckpointStride(config);
    const stride = bills_ledger.walkStride(config, base, chunk);
    if (stride == 0) return 0;
    const fixed = fixedWithLoop(config, c);
    const per_tok = if (offloadActive(config, c)) offloadedBytesPerToken(c) else c.stateBytesPerToken();
    const one = fixed +| seq *| per_tok;
    // SSD-first, a point the tier takes shares the request's rows and leaves RAM as the writer copies it: what is in
    // flight is the writer's bounded host buffer, and the fixed rings each point copies; the deepest few of those
    // stay in RAM as the next turn's rollback points (`dsv41_prefix.Live`).
    if (seq >= kv_disk_cache.MIN_PERSIST_TOKENS and bills_policy.ssdFirstActive(config, bills_policy.diskTierOn(config), bills_policy.ramTierOn(config)))
        return @min(bills_server_state.shared().disk_writer_permit_bytes, one) +| (1 + @as(u64, prefix_controller.default_live_point_cap)) *| fixed;
    const held = @min(@as(u64, prefix_controller.checkpointMax(bills_server_state.shared().ssm_checkpoint_max)), seq / stride + 1) + 1;
    return held *| one;
}

// Hooks: bills.zig reaches these through the arch's `bill` declaration; a hook returns null where it has no say.

pub fn requestBill(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) ?u64 {
    return requestBillWith(config, seq, max_tokens, kv_bits, chunk, warm, warm.ablated);
}

fn requestForwardCapWith(c: *const dsv41_config.Config, rows: u64, seq: u64, ablated: bool) u64 {
    const base = forwardCapWith(c, rows, seq, ablated);
    const below = c.routedGateBelow(rows);
    return if (below > 0) @max(base, forwardCapWith(c, below, seq, ablated)) else base;
}

pub fn requestBillWith(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix, ablated: bool) ?u64 {
    _ = kv_bits;
    const c = dsv41_config.ofPtr(config) orelse return null;
    // The row stores are made at the request's last row, so it holds them whole from its first chunk on.
    const held = (if (offloadActive(config, c)) offloadStateReservedBytes(c, @as(u64, seq) +| max_tokens) else c.stateReservedBytes(true, @as(u64, seq) +| max_tokens)) +| fixedWithLoop(config, c) +| (if (offloadActive(config, c)) activeTailBytes(c) else 0);
    // The cap a forward runs under (`Config.forwardCap`) is its bill. The prefill's comes out of the decoder pools it
    // may release or already holds lent (`bills_policy.lendableBytes`, `dsv41_borrow`); a decode forward's never does, and the
    // last runs at the reply's end, its verify block past it. On a Cooler load the engine's pool is the cap itself (its free
    // buffers are inside it).
    const has_slack = config.drafterOn() or c.lookupSpecOn(config.drafterOn());
    const vslack = if (has_slack) verifySlackForConfig(config) else dsv41_config.ring_slack;
    const verify_peak: u64 = @max(@as(u64, dsv41_config.verify_rows), vslack);
    const decode_end = seq +| max_tokens +| verify_peak;
    const capped = @max(forwardCapWith(c, verify_peak, decode_end, ablated), requestForwardCapWith(c, bills_ledger.requestForwardRows(config, seq, chunk, warm.matched_tokens), seq, ablated) -| bills_policy.lendableBytes(config));
    // A Cooler cap carries the bill's one margin, which `bills_policy.billMargin` adds to the bill: the bill takes the cost.
    const work = capped -| bills_policy.BILL_MARGIN_BYTES;
    const stored = held +| checkpointReserve(config, seq, chunk);
    return stored +| work +| (if (config.expert_streaming) config.expert_fill_peak_bytes else 0);
}

/// An active request runs in the pool beside the static ledger's still-mounted plain arena.
pub fn ablationWorkspace(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32) u64 {
    const c = dsv41_config.ofPtr(config) orelse return std.math.maxInt(u64);
    const chunk = bills_ledger.widestServedRung(config);
    const rows = bills_ledger.requestForwardRows(config, prompt_len, chunk, 0);
    const has_slack = config.drafterOn() or c.lookupSpecOn(config.drafterOn());
    const vslack = if (has_slack) verifySlackForConfig(config) else dsv41_config.ring_slack;
    const verify: u64 = @max(@as(u64, dsv41_config.verify_rows), vslack);
    const end = @as(u64, prompt_len) +| max_tokens +| verify;
    const prefill = requestForwardCapWith(c, rows, prompt_len, true);
    var peak = @max(prefill, forwardCapWith(c, verify, end, true));

    const row_cap = coolerJoinedMax(config);
    const slots = @min(config.max_concurrent, @import("dsv41_store.zig").joinedSlotsCap(), row_cap);
    if (slots < 2) return peak;
    // Plain peers bring no extra pool reservation and may already be near the load's context limit.
    const context = if (config.static_ledger) |l| l.servedContext() else 0;
    const peer_end = @as(u64, if (context == 0) c.max_pos else context) + verify;
    var seqs: [@import("dsv41_store.zig").max_joined_slots]u64 = @splat(peer_end);
    seqs[0] = end;
    const eff_block: u32 = if (!config.drafterOn())
        0
    else if (config.loop.folded_dspark_block_size > 0)
        @min(config.loop.folded_dspark_block_size, dsv41_config.max_block)
    else
        @min(c.dspark.block, dsv41_config.max_block);
    // When the drafter is on, grouped prompt-lookup copy-draft / copy-extend (`dsv41_sched.slotCopyVerifyMax`)
    // can verify up to `ring_slack` (16) rows per slot even on stock `dspark.block = 5`.
    const copy_per_slot: u64 = if (config.drafterOn())
        (if (vslack > dsv41_config.ring_slack)
            @as(u64, vslack)
        else
            @min(@as(u64, dsv41_config.ring_slack), @as(u64, dsv41_config.max_block) + 1))
    else
        1;
    const per_slot: u64 = @max(@as(u64, eff_block) + 1, copy_per_slot);
    const max_rows = @min(slots * per_slot, row_cap);
    // Check every reachable width: 17 joined rows already use the wide MoE bill, while scalar verify is narrow.
    for (2..max_rows + 1) |total| {
        const n = @min(slots, total);
        var widths: [seqs.len]u64 = undefined;
        @memset(widths[0..n], total / n);
        @memset(widths[0 .. total % n], total / n + 1);
        // Each slot is narrow (`per_slot <= verify_rows`), so its plain score term depends only on its position.
        // Bound the independently rounded projections across every reachable split via the tight O(1) affine envelope.
        const plain = c.joinedGroupsCap(widths[0..n], seqs[0..n]);
        const spans = @import("dsv41_wide_bytes.zig").joinedProjectionSpanBound(c, n, total, @min(total - 1, per_slot));
        peak = @max(peak, joinedAblatedCap(c, total, seqs[0..n], spans, plain));
    }
    return peak;
}

/// A fully resident load joins rows (`dsv41_sched.coolerRows`): a request's decode state is its own, made at its first
/// forward, so all of it grows after admission. At one row the model's parked state is resident already.
pub fn commitBytes(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32, kv_bits: u64, chunk: u64, mtp_on: bool, get_ctx: *const fn (*const model_mod.ModelConfig) u32) ?u64 {
    _ = kv_bits;
    _ = chunk;
    _ = mtp_on;
    _ = get_ctx;
    const c = dsv41_config.ofPtr(config) orelse return null;
    // Every Cooler load that joins rows (resident or cache-generous streamed, exact layout only) gives each concurrent
    // request its own decode state, which admission must bill. Matches `dsv41_sched.coolerRows`.
    if (!c.widthExactLayout()) return null;
    const single_streamed = config.expert_streaming and !config.expert_resident and config.max_concurrent <= 1;
    const joins = config.expert_resident or (!single_streamed and sched.streamedRowsCap(c.experts, c.top_k, config.expert_cache_slots, 2) > 1);
    if (!joins) return null;
    const reserved = if (offloadActive(config, c)) offloadStateReservedBytes(c, @as(u64, prompt_len) +| max_tokens) else c.stateReservedBytes(true, @as(u64, prompt_len) +| max_tokens);
    return reserved +| fixedWithLoop(config, c) +| (if (offloadActive(config, c)) activeTailBytes(c) else 0);
}

pub fn transientReserve(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, seq: u64) ?u64 {
    _ = kv_bits;
    const c = dsv41_config.ofPtr(config) orelse return null;
    // `chunk` is one forward's rows at `seq` (the warm and the adaptive width price a tail the loop absorbs).
    return requestForwardCapWith(c, @min(chunk, @max(seq, 1)), seq, false) +| (if (config.expert_streaming) config.expert_fill_peak_bytes else 0);
}

/// A forward's live price at `kv_len` (the width hook, the served warm), at the position it ends at: `width` is its rows,
/// a tail the loop absorbs included (`prefill_plan.ForwardWalk`, `adaptiveForwardRows`).
pub fn chunkTransientAt(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64) ?u64 {
    _ = kv_bits;
    const c = dsv41_config.ofPtr(config) orelse return null;
    return c.forwardCap(width, kv_len +| width) +| (if (config.expert_streaming) config.expert_fill_peak_bytes else 0);
}

/// The request's last row the stores are bound to, null while none is (`Room`'s default).
fn boundEnd(room: Room) ?u64 {
    return if (room.hold.end == Room.unbound_end) null else room.hold.end;
}

/// What a prefill chunk of `width` rows from `kv_len` adds to the cache on a Cooler load: the row stores its rows overflow,
/// regrown from the rows each holds (`room.rows`) by the rule `Rows.append` grows them by. Not the KV cache's policy.
/// Index-only twin of `Config.growRowStores` while offload is active: `ls.comp` growth lands in
/// the slab pool (billed on `kv_slab`), only the resident `idx_k` stores regrow in RAM.
fn offloadGrowRowStores(c: *const dsv41_config.Config, caps: *[dsv41_config.max_layers]u32, kv_len: u64, rows: u64, end: ?u64) u64 {
    var bytes: u64 = 0;
    for (0..c.layers) |l| {
        if (!c.isOwner(l)) continue;
        const r: u64 = @max(c.ratios[l], 1);
        const used = kv_len / r;
        const n = (kv_len +| rows) / r - used;
        if (used + n <= caps[l]) continue;
        const grown = dsv41_config.grownRows(caps[l], used, n, if (end) |e| c.storeRows(l, e) else 0);
        caps[l] = @intCast(grown);
        bytes += offloadPackedStoreBytes(grown, c.index_head_dim);
    }
    return bytes;
}

pub fn chunkGrowthBytes(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: Room) ?u64 {
    _ = kv_bits; // DeepSeek's row stores keep their own formats.
    const c = dsv41_config.ofPtr(config) orelse return null;
    var caps = room.rows;
    if (offloadActive(config, c)) return offloadGrowRowStores(c, &caps, kv_len, width, boundEnd(room));
    return c.growRowStores(&caps, kv_len, width, boundEnd(room));
}

/// The room the next chunk finds once the one of `width` rows from `kv_len` has grown the stores.
pub fn roomAfter(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: Room) ?Room {
    const c = dsv41_config.ofPtr(config) orelse return null;
    var after = room;
    if (offloadActive(config, c)) {
        _ = offloadGrowRowStores(c, &after.rows, kv_len, width, boundEnd(room));
    } else {
        _ = c.growRowStores(&after.rows, kv_len, width, boundEnd(room));
    }
    return after;
}

pub fn sessionBytes(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    _ = kv_bits;
    const c = dsv41_config.ofPtr(config) orelse return null;
    if (offloadActive(config, c)) return offloadedBytesPerToken(c);
    return c.stateBytesPerToken();
}

pub fn slotRing(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    _ = kv_bits;
    const c = dsv41_config.ofPtr(config) orelse return null;
    return fixedWithLoop(config, c);
}

pub fn neutralChunkWidth(config: *const model_mod.ModelConfig) ?u32 {
    const sr = @import("../settings_resolve.zig");
    return switch (sr.chunkBounds(config)) {
        .bounds => |b| if (b.max_given) @min(b.max, dsv41_config.widest_chunk) else config.prefillStartWidth(),
        .refused => config.prefillStartWidth(),
    };
}

pub fn neutralChunkWidthEnv(config: *const model_mod.ModelConfig, chunk_max: ?u32, chunk_min: ?u32) ?u32 {
    const sr = @import("../settings_resolve.zig");
    return switch (sr.chunkBoundsWith(config, .{ .prefill_chunk_max = chunk_max, .prefill_chunk_min = chunk_min })) {
        .bounds => |b| if (b.max_given) @min(b.max, dsv41_config.widest_chunk) else config.prefillStartWidth(),
        .refused => config.prefillStartWidth(),
    };
}

/// `diskBytesPerTokenWithExtra` splitting DSpark stage rings (`has_dspark`) from verify rollback slack (`has_verify_slack`).
pub fn diskBytesPerTokenWithExtraSlackCap(c: *const dsv41_config.Config, has_dspark: bool, has_verify_slack: bool, extra_layers: usize, vslack: u32) u64 {
    const slack: u64 = if (has_dspark or has_verify_slack) @max(vslack, dsv41_config.ring_slack) else 0;
    const extra_win: u64 = @import("dsv41_loop.zig").extraRingWindow(c.window, @import("dsv41_loop.zig").ringWindow());
    const extra_fixed: u64 = @as(u64, extra_layers) *| (extra_win +| slack) *| @as(u64, c.head_dim) *| 2;
    const row_span: u32 = prefix_controller.default_row_span;
    return c.stateBytesPerToken() +| (c.stateFixedBytesWithSlack(has_dspark, has_verify_slack, vslack) +| extra_fixed +| row_span - 1) / row_span;
}

pub fn diskBytesPerTokenWithExtraSlack(c: *const dsv41_config.Config, has_dspark: bool, has_verify_slack: bool, extra_layers: usize) u64 {
    return diskBytesPerTokenWithExtraSlackCap(c, has_dspark, has_verify_slack, extra_layers, dsv41_config.ring_slack);
}

pub fn coolerRows(config: *const model_mod.ModelConfig) sched.CoolerRows {
    const c = dsv41_config.ofPtr(config);
    var r = sched.joinedCoolerRows(.{
        .expert_resident = config.expert_resident,
        .experts = if (c) |d| d.experts else 0,
        .top_k = if (c) |d| d.top_k else 0,
        .cache_slots = config.expert_cache_slots,
        .on_engine = true,
        .width_exact = if (c) |d| d.widthExactLayout() else true,
        .width_exact_why = "its FP8 trunk or FP4 experts give a row other bytes beside other rows",
        .resident_note = "steps run the exact arm (+~0.6 ms a step on NAX); a conversation's state stays live for its next turn",
        .streamed_note = "streamed expert cache holds working-set headroom for >= 2 rows; joined rows amortize dense trunk and coalesce SSD fills",
        .streamed_why = "its routed experts stream from SSD (the expert cache is one request's working set)",
        .mlx_why = "its decode runs on MLX",
    });
    const exl3 = @import("sushi_trellis");
    const w_mod = @import("dsv41_types.zig");
    if (config.expert_resident and r.rows > 1 and !w_mod.weightsShared().exact_matmul and exl3.kernels.gemmNaxOn()) {
        r.rows = w_mod.JOINED_NARROW_ROWS;
    }
    return r;
}

pub fn diskTokenBytes(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    _ = kv_bits;
    const c = dsv41_config.ofPtr(config) orelse return null;
    const has_dspark = config.drafterOn();
    const has_slack = has_dspark or c.lookupSpecOn(has_dspark);
    return diskBytesPerTokenWithExtraSlackCap(c, has_dspark, has_slack, activeExtraLayers(config, c), verifySlackForConfig(config));
}

/// DeepSeek's request bill grows with the prompt (the indexer's scores), so off-ledger auto-context searches its
/// request bill up to the memory a margined default needs (the margin is judged against memory).
pub fn requestBillContextUpper(config: *const model_mod.ModelConfig) ?u32 {
    return @max(config.contextCap(), bills_policy.memoryContextForMargined(config.defaultContext()));
}

/// The width line of the load log: DeepSeek starts at its own prefill width and says when memory sized it down.
pub fn prefillChunkLoadLine(config: *const model_mod.ModelConfig, buf: []u8, pinned: u32, launch: usize) ?[]const u8 {
    const start = config.prefillStartWidth();
    if (launch <= start) return null;
    if (pinned == start)
        return std.fmt.bufPrint(buf, "Prefill chunk: {d} tokens (DeepSeek's default width; --prefill-chunk-max sets the most)\n", .{pinned}) catch null;
    return std.fmt.bufPrint(buf, "Prefill chunk: {d} tokens (memory-sized down from DeepSeek's {d}; --prefill-chunk-max sets the most)\n", .{ pinned, start }) catch null;
}

/// `dsv41_borrow.headroom_fn`: the live headroom of the lessee of the pools it releases (`bills_policy.leaseHolderHeadroomNow`).
pub fn dsv41Headroom(config: *const model_mod.ModelConfig) bills_policy.Headroom {
    return bills_policy.leaseHolderHeadroomNow(config);
}

/// PURE: `dsv41Headroom` over the readings. `active` is `gpu_mem.activeBytes`, MLX's and the engine's bytes in use.
pub fn dsv41HeadroomFrom(ceiling: u64, active: u64, engine_free: u64, config: *const model_mod.ModelConfig) u64 {
    return bills_policy.liveHeadroomFrom(config, ceiling, active, 0, engine_free);
}

/// On a Cooler load the engine's free buffers are parked (`parkedBytes`) and a forward or an encode under its own cap
/// reuses them (`bills.Headroom.reusable`).
pub fn reusableUnderCap(_: *const model_mod.ModelConfig, engine_free: u64) ?u64 {
    return engine_free;
}

/// On a Cooler load the decode pool is the engine's free buffers, which the live headroom already leaves out.
pub fn billedParkedBytes(_: *const model_mod.ModelConfig) u64 {
    return 0;
}

/// Off every live headroom of a DeepSeek forward (`bills.liveHeadroomFrom`): the parked pool IS the engine's free
/// buffers under its cap: off once, at the larger of the two.
pub fn parkedBytes(config: *const model_mod.ModelConfig, engine_free: u64) u64 {
    return @max(engine_free, config.expertPoolBytes());
}

fn coolerJoinedMax(config: *const model_mod.ModelConfig) u64 {
    const c = dsv41_config.ofPtr(config) orelse return 1;
    if (!c.widthExactLayout()) return 1;
    const hw_max = sched.hwJoinedRowsMax();
    if (config.expert_resident) {
        const exl3 = @import("sushi_trellis");
        const w_mod = @import("dsv41_types.zig");
        if (hw_max > 1 and !w_mod.weightsShared().exact_matmul and exl3.kernels.gemmNaxOn()) return w_mod.JOINED_NARROW_ROWS;
        return hw_max;
    }
    return sched.streamedRowsCap(c.experts, c.top_k, config.expert_cache_slots, hw_max);
}

/// Full-state `SSMCheckpoint` copies a DeepSeek-V4.1 request holds in GPU RAM while its prefill runs and may park
/// in `HotPrefixCache.entries` when the RAM prefix tier is active.
/// DeepSeek-V4.1 has `ssdFirstCapable() == false`, so enabling the RAM tier disables SSD-first write-through
/// (`ssdFirstActive == false`): prefill captures full-state copies (`dsv41_prefix.captureCheckpoint(..., false)`)
/// up to `dsv41_prefix.checkpointMax(ssm_checkpoint_max)` (clamping both `0` and `16` to `4`). In both RAM-only
/// mode and default RAM+SSD mode (`lazy_disk_persist == true` -> `pending_disk == null` -> `hot_keeps_newest == false`),
/// `commitImpl` retains up to `checkpointMax` copies on the hot entry; under explicit eager write-through
/// (`SUSHI_PREFIX_DISK_WRITE_THROUGH=1`), prefill still holds `checkpointMax` copies before `commitImpl` trims the
/// hot entry to `CHECKPOINT_HOT_KEPT` (`2`).
pub fn ramCheckpointCount(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    const c = dsv41_config.ofPtr(config) orelse return 0;
    if (!bills_policy.ramTierOn(config)) return 0;
    if (offloadActive(config, c) and bills_policy.diskTierOn(config)) return 0;
    const base = bills_policy.launchCheckpointStride(config);
    if (bills_ledger.walkStride(config, base, chunk) == 0) return 0;
    return prefix_controller.checkpointMax(bills_server_state.shared().ssm_checkpoint_max);
}

/// Full-state `SSMCheckpoint` copies retained on a committed hot-cache entry after `commitImpl`:
/// `checkpointMax` (`4`) in both RAM-only and default lazy-disk-persist RAM+SSD modes (`hot_keeps_newest == false`),
/// or `@min(checkpointMax, CHECKPOINT_HOT_KEPT)` (`2`) when eager write-through (`SUSHI_PREFIX_DISK_WRITE_THROUGH=1`)
/// arms `pending_disk` on a RAM+SSD load. Always `<= ramCheckpointCount(config, chunk)`.
pub fn hotEntryCheckpointsKept(config: *const model_mod.ModelConfig, chunk: u64) u64 {
    const cap = ramCheckpointCount(config, chunk);
    if (cap == 0) return 0;
    if (bills_policy.diskTierOn(config) and !prefix_cache_mod.lazyDiskPersistActive(true, true, false)) {
        return @min(cap, prefix_cache_mod.CHECKPOINT_HOT_KEPT);
    }
    return cap;
}

fn pooledBufferBytes(rows: u64, width: u64, element_bytes: u64) u64 {
    const bytes = rows *| width *| element_bytes;
    return pool_class.poolBytes(@intCast(@min(bytes, std.math.maxInt(usize))));
}

/// Request terms on the static ledger for DeepSeek-V4.1 (`bills.ledgerArch`).
pub fn ledgerTerms(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?Terms {
    return ledgerTermsImpl(config, kv_bits, chunk, null);
}

/// Pure `TermsEnv` variant of `ledgerTerms` (honors `TermsEnv.disk_writer_permit_bytes`).
pub fn ledgerTermsEnv(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, tenv: ledger.TermsEnv) ?Terms {
    return ledgerTermsImpl(config, kv_bits, chunk, tenv);
}

fn ledgerTermsImpl(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, tenv: ?ledger.TermsEnv) ?Terms {
    _ = kv_bits;
    const c = dsv41_config.ofPtr(config) orelse return null;
    const offloaded = offloadActive(config, c);
    const g = pageGeometryFor(c);
    const raw_rate = if (offloaded) indexBytesPerToken(c) + g.page_index_bytes_per_token else c.stateBytesPerToken();
    const rate = raw_rate +| (std.math.divCeil(u64, raw_rate, pool_class.steps) catch unreachable);
    var store_bufs: u64 = 0;
    for (0..c.layers) |l| {
        if (!offloaded and c.isKvSource(l)) store_bufs += 2;
        if (c.isOwner(l)) store_bufs += 2;
    }
    const floors = store_bufs * pool_class.page_bytes +| rate *| dsv41_config.verify_rows;
    const has_dspark = config.drafterOn();
    const has_slack = has_dspark or c.lookupSpecOn(has_dspark);
    const vslack_u32 = verifySlackForConfig(config);
    const vslack: u64 = vslack_u32;
    const slack: u64 = if (has_slack) vslack else 0;
    const win_ring_bytes = pooledBufferBytes(@as(u64, c.window) +| slack, c.head_dim, dsv41_config.act_bytes);
    const ds_ring_bytes = pooledBufferBytes(c.window, c.head_dim, dsv41_config.act_bytes);
    const ring_win = @import("dsv41_loop.zig").ringWindow();
    const extra_layers_n = activeExtraLayers(config, c);
    const live_rings = @as(u64, c.layers) *| win_ring_bytes +| (if (has_dspark) @as(u64, c.n_mtp) *| ds_ring_bytes else 0) +|
        loopExtraRingBytesWithWindowSlack(c, extra_layers_n, has_slack, ring_win, vslack_u32);
    var pend_slot_bytes: u64 = 0;
    var owners_fixed: u64 = 0;
    var max_r: u64 = 1;
    for (0..c.layers) |l| {
        if (!c.isKvSource(l)) continue;
        const r: u64 = @max(c.ratios[l], 1);
        max_r = @max(max_r, r);
        if (r > 1) {
            const pend_pair = 2 *| pooledBufferBytes(r - 1, c.head_dim, 4);
            pend_slot_bytes +|= pend_pair;
            owners_fixed +|= pend_pair;
            if (has_slack) owners_fixed +|= 2 *| pooledBufferBytes(r - 1 +| vslack, c.head_dim, 4);
        }
    }
    if (has_dspark) {
        owners_fixed +|= pooledBufferBytes(vslack *| c.dspark.n_targets, c.dim, dsv41_config.act_bytes);
    }
    if (has_slack) {
        owners_fixed +|= loopExtraRingBytesWithWindowSlack(c, extra_layers_n, true, ring_win, vslack_u32);
    }
    owners_fixed +|= win_ring_bytes;
    if (extra_layers_n > 0 and @import("dsv41_loop.zig").extraRingWindow(c.window, ring_win) < c.window) {
        owners_fixed +|= loopExtraRingBytesWithWindowSlack(c, 1, has_slack, ring_win, vslack_u32);
    }
    if (max_r > 1) {
        owners_fixed +|= 2 *| pooledBufferBytes(max_r - 1, c.head_dim, 4);
        if (has_slack) owners_fixed +|= 2 *| pooledBufferBytes(max_r - 1 +| vslack, c.head_dim, 4);
    }
    const joined = coolerJoinedMax(config);
    // Per-request `logits_fixed` stays at `ring_slack` (`16`) on streamed/TP/non-NAX loads, or widens to
    // `vslack` (`64`) when `has_slack` on resident single-node NAX GPU loads (matching `dsv41_serving.zig`).
    const logits_rows: u64 = if (has_slack and vslack > dsv41_config.ring_slack)
        @max(@as(u64, dsv41_config.verify_rows), vslack)
    else
        @max(@as(u64, dsv41_config.verify_rows), @min(joined, dsv41_config.ring_slack));
    const logits_fixed: u64 = 2 *| pooledBufferBytes(logits_rows, c.vocab, 4);
    // `dsv41_store.ensureFixedOwners` pre-allocates `point_slots` fixed point slots, plus per-layer `pend_*_buf`,
    // `verify_pend_*`, `verify_mh`, and `spec_undo` scratch owners.
    const point_slots: u64 = @import("dsv41_store.zig").point_slots;
    const point_slot_bytes = live_rings +| pend_slot_bytes;
    // When the RAM tier is active, reserve the `ram_cps` full-state `SSMCheckpoint` copies directly on the ledger so
    // `held <= r.state() + was` and `l.committed <= l.budget()` stay invariant across `admit` and `requestEnded`
    // even as `HotPrefixCache` retains up to `max_entries` entries beside parked seats.
    const ram_cps = ramCheckpointCount(config, chunk);
    const cp_fixed = point_slot_bytes +| store_bufs *| pool_class.page_bytes;
    const points = point_slots *| point_slot_bytes +| ram_cps *| cp_fixed;
    const base = bills_policy.launchCheckpointStride(config);
    const stride: u64 = bills_ledger.walkStride(config, base, chunk);
    const ssd_first = bills_policy.ssdFirstActive(config, bills_policy.diskTierOn(config), bills_policy.ramTierOn(config));
    const copy_cap: u64 = if (stride == 0 or !ssd_first or bills_policy.diskBytesFor(config) == 0)
        0
    else if (tenv) |e|
        e.disk_writer_permit_bytes orelse bills_server_state.shared().disk_writer_permit_bytes
    else
        bills_server_state.shared().disk_writer_permit_bytes;
    const active_tail: u64 = if (offloaded) @as(u64, g.offloaded_layers) * g.pinned_tail_slabs_per_layer * g.page_bytes else 0;
    return .{
        .per_token = (1 +| ram_cps) *| rate,
        .fixed = live_rings +| floors +| logits_fixed +| owners_fixed +| active_tail,
        .points = points,
        .copy_cap = copy_cap,
    };
}

/// Widest default prefill chunk for Cooler static-bill loads when memory budget permits:
/// allows `chooseLedgerPrefillChunk` to pick 8,192 on high-memory hosts while stepping down cleanly
/// (`8192 -> 4096 -> 2048 -> 1024 -> 512`) on tighter hosts.
pub fn ledgerWideChunkMax(config: *const model_mod.ModelConfig) ?u32 {
    _ = config;
    return dsv41_config.default_wide_chunk;
}

/// Interior SSM checkpoint capture stride for DeepSeek-V4.1 CED prefills (`SUSHI_DSV41_CED_CP_STRIDE`,
/// default `32768`). Returns null when CED is inactive or the env disables the lift (`0`).
pub fn cedCaptureStride(config: *const model_mod.ModelConfig) ?usize {
    const c = dsv41_config.ofPtr(config) orelse return null;
    const stride = dsv41_config.cedCheckpointStride(c);
    return if (stride > 0) stride else null;
}

pub fn forwardCapWith(c: *const dsv41_config.Config, rows: u64, seq: u64, ablated: bool) u64 {
    const plain = c.forwardCap(rows, seq);
    if (!ablated or rows == 0) return plain;
    const wide = @import("dsv41_wide_bytes.zig");
    const active = wide.ablatedBytes(c, rows, @max(seq, 1));
    if (rows > dsv41_config.verify_rows) return active +| bills_policy.BILL_MARGIN_BYTES;
    const extra = active -| wide.bytes(c, rows, @max(seq, 1));
    return @max(plain +| extra, active +| bills_policy.BILL_MARGIN_BYTES);
}

pub fn joinedCapWith(c: *const dsv41_config.Config, seqs: []const u64, ablated: bool) u64 {
    const plain = c.joinedCap(seqs);
    if (!ablated or seqs.len == 0) return plain;
    const spans = @as(u64, seqs.len) *| @import("dsv41_wide_bytes.zig").joinedProjectionBytes(c, 1);
    return joinedAblatedCap(c, seqs.len, seqs, spans, plain);
}

pub fn joinedGroupsCapWith(c: *const dsv41_config.Config, rows: []const u64, seqs: []const u64, ablated: bool) u64 {
    const plain = c.joinedGroupsCap(rows, seqs);
    if (!ablated or rows.len == 0) return plain;
    var total: u64 = 0;
    var spans: u64 = 0;
    for (rows) |r| {
        total += r;
        spans +|= @import("dsv41_wide_bytes.zig").joinedProjectionBytes(c, r);
    }
    return joinedAblatedCap(c, total, seqs, spans, plain);
}

fn joinedAblatedCap(c: *const dsv41_config.Config, rows: u64, seqs: []const u64, spans: u64, plain: u64) u64 {
    const end = std.mem.max(u64, seqs);
    const scalar = c.forwardCap(rows, end);
    const active = forwardCapWith(c, rows, end, true);
    return @max(active, plain +| (active -| scalar)) +| spans;
}
