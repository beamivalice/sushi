//! DeepSeek-V4.1's own terms of the bill: the compressed state, the restore points and the forward cap.
const std = @import("std");
const model_mod = @import("../model.zig");
const bills_policy = @import("../bills_policy.zig");
const bills_ledger = @import("../bills_ledger.zig");
const bills_server_state = @import("../server_state.zig");
const dsv41_borrow = @import("dsv41_borrow.zig");
const dsv41_config = @import("dsv41_config.zig");
const dsv41_prefix = @import("dsv41_prefix.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const prefix_cache_mod = @import("../prefix_cache.zig");
const ledger = @import("../ledger.zig");
const engram = @import("../engram_store.zig");
const pool_class = @import("../tensor/pool_class.zig");
const sched = @import("../arch/sched.zig");
const Room = @import("../kv_cache.zig").Room;

pub const Terms = ledger.RequestTerms;

comptime {
    std.debug.assert(dsv41_config.max_layers == @import("../kv_cache.zig").store_layers_max);
}

/// Resident GPU weight bytes held by a loaded loop export (entry matrices + core/coda LoRAs).
/// Returns 0 when loop is OFF (`meta_resident_bytes == 0`).
pub fn loopResidentBytes(meta_resident_bytes: u64) u64 {
    return meta_resident_bytes;
}

/// Minimum RAM headroom above the model bill required to keep DeepSeek Engram `e8m0` scale tables resident in RAM.
pub const engram_resident_scales_min_headroom: u64 = engram.resident_scales_min_headroom;
/// Minimum RAM headroom above the model bill required to expand DeepSeek Engram `RowCache` from `1M` to `4M` rows/table.
pub const engram_expanded_cache_min_headroom: u64 = engram.expanded_cache_min_headroom;
/// Minimum RAM headroom above the model bill required to expand DeepSeek Engram `RowCache` to `8M` rows/table (36–47 GiB headroom).
pub const engram_large_cache_min_headroom: u64 = engram.large_cache_min_headroom;
/// Minimum RAM headroom above the model bill required to expand DeepSeek Engram `RowCache` to `16M` rows/table (256/512 GiB Macs).
pub const engram_max_cache_min_headroom: u64 = engram.max_cache_min_headroom;

/// Effective RAM headroom above DeepSeek's conservative model bill, honoring `--memory-budget-gb` overrides.
pub fn engramHeadroomBytes(config: *const model_mod.ModelConfig) u64 {
    const total = @import("../status.zig").getTotalMemBytes();
    const tenths: u32 = if (config.expert_memory_budget_tenths > 0)
        config.expert_memory_budget_tenths
    else
        config.overrides.memory_budget_tenths;
    const budget: u64 = if (tenths > 0) (@as(u64, tenths) * (1 << 30)) / 10 else 0;
    return engram.headroomBytesForBudget(total, budget);
}

/// Pure headroom-gated host memory plan (RowCaches + optional RAM-resident e8m0 scale tables) for DeepSeek Engram.
pub fn engramHostPlan(e: dsv41_config.Engram, free_above_bill: u64) engram.HostPlan {
    return engram.hostPlanForHeadroom(e, free_above_bill);
}

/// Host memory plan for DeepSeek Engram honoring `--memory-budget-gb` overrides on `config`.
pub fn engramHostPlanForConfig(config: *const model_mod.ModelConfig) engram.HostPlan {
    const c = config.dsv41 orelse return .{};
    return engram.hostPlanForHeadroom(c.engram, engramHeadroomBytes(config));
}

/// Total host bytes billed for DeepSeek Engram (RowCaches + optional RAM-resident e8m0 scales) given `free_above_bill`.
pub fn engramResidentBytes(e: dsv41_config.Engram, free_above_bill: u64) u64 {
    return engramHostPlan(e, free_above_bill).totalBytes();
}

/// Total host bytes currently billed by `arch.residentExtra` for `e` on this machine.
pub fn engramBilledBytes(e: dsv41_config.Engram) u64 {
    return engram.cacheBytes(e);
}

/// Extra SWA window-ring bytes held by one active request slot for `(depth - 1) * core_len`
/// looped core passes with opt-in `ring_window` (`0` = full `c.window`), sized at Cooler's pool
/// class (`pool_class.poolBytes`) including DSpark verify slack when `dspark` is true.
/// Returns 0 when loop is OFF (`extra_layers == 0`).
pub fn loopExtraRingBytesWithWindow(c: *const dsv41_config.Config, extra_layers: usize, dspark: bool, ring_window: u32) u64 {
    if (extra_layers == 0) return 0;
    const slack: u64 = if (dspark) dsv41_config.ring_slack else 0;
    const win: u64 = @import("dsv41_loop.zig").extraRingWindow(c.window, ring_window);
    const one_ring = pool_class.poolBytes(@intCast((win + slack) * @as(u64, c.head_dim) * dsv41_config.act_bytes));
    return @as(u64, extra_layers) *| one_ring;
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

/// Total pool-classed GPU bytes held by `PassFixed.urows[0..n_slots]` (`max_joined_slots` when
/// `serves_rows` is true, else 1).
pub fn passFixedUrowsBytes(c: *const dsv41_config.Config, serves_rows: bool) u64 {
    const n_slots: u64 = if (serves_rows) @import("dsv41_store.zig").max_joined_slots else 1;
    return n_slots *| passFixedUrowsSlotBytes(c);
}

/// Exact pool-classed GPU byte delta of sizing `PassFixed.urows[1..n_slots]` for full `slot_row_cap`
/// rows instead of 1 row per secondary slot (0 when `!serves_rows` or `c.index_topk == 0`).
pub fn passFixedUrowsDeltaBytes(c: *const dsv41_config.Config, serves_rows: bool) u64 {
    if (!serves_rows or c.index_topk == 0 or c.head_dim == 0) return 0;
    const store = @import("dsv41_store.zig");
    if (store.max_joined_slots <= 1) return 0;
    const full_slot = passFixedUrowsSlotBytes(c);
    const one_row_slot = pool_class.poolBytes(@intCast(@as(u64, c.index_topk) *| @as(u64, c.head_dim) *| dsv41_config.act_bytes));
    return (@as(u64, store.max_joined_slots) - 1) *| (full_slot -| one_row_slot);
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
    const drafts = config.drafterOn();
    return c.stateFixedBytes(drafts) +| loopExtraRingBytesWith(c, activeExtraLayers(config, c), drafts);
}

/// The restore points a DeepSeek prefill holds in RAM while it runs: with a RAM tier the capped list plus the copy
/// taken before a thin, each a full copy of the state at most `seq` tokens deep; SSD-first only what is in flight to
/// the tier. Zero with no prefix cache at all.
pub fn checkpointReserve(config: *const model_mod.ModelConfig, seq: u64, chunk: u64) u64 {
    const c = config.dsv41 orelse return 0;
    const base = bills_policy.launchCheckpointStride(config);
    const stride = bills_ledger.walkStride(config, base, chunk);
    if (stride == 0) return 0;
    const fixed = fixedWithLoop(config, &c);
    const one = fixed +| seq *| c.stateBytesPerToken();
    // SSD-first, a point the tier takes shares the request's rows and leaves RAM as the writer copies it: what is in
    // flight is the writer's bounded host buffer, and the fixed rings each point copies; the deepest few of those
    // stay in RAM as the next turn's rollback points (`dsv41_prefix.Live`).
    if (seq >= kv_disk_cache.MIN_PERSIST_TOKENS and prefix_cache_mod.ssdFirstActive(config, bills_policy.diskTierOn(config), bills_policy.ramTierOn(config)))
        return @min(bills_server_state.disk_writer_permit_bytes, one) +| (1 + @as(u64, dsv41_prefix.live_point_cap)) *| fixed;
    const held = @min(@as(u64, dsv41_prefix.checkpointMax(bills_server_state.ssm_checkpoint_max)), seq / stride + 1) + 1;
    return held *| one;
}

// Hooks: bills.zig reaches these through the arch's `bill` declaration; a hook returns null where it has no say.

pub fn requestBill(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix) ?u64 {
    return requestBillWith(config, seq, max_tokens, kv_bits, chunk, warm, warm.ablated);
}

pub fn requestBillWith(config: *const model_mod.ModelConfig, seq: u64, max_tokens: u32, kv_bits: u64, chunk: u64, warm: bills_policy.WarmPrefix, ablated: bool) ?u64 {
    _ = kv_bits;
    const c = config.dsv41 orelse return null;
    // The row stores are made at the request's last row, so it holds them whole from its first chunk on.
    const engine = @import("../cooler_side.zig").onEngine(config);
    const held = c.stateReservedBytes(engine, @as(u64, seq) +| max_tokens) +| fixedWithLoop(config, &c);
    // The cap a forward runs under (`Config.forwardCap`) is its bill. The prefill's comes out of the decoder pools it
    // may release or already holds lent (`bills_policy.lendableBytes`, `dsv41_borrow`); a decode forward's never does, and the
    // last runs at the reply's end, its verify block past it. On MLX the decode pool is parked beside either. On a
    // Cooler load the engine's pool is the cap itself (its free buffers are inside it) and MLX holds nothing.
    const decode_end = seq +| max_tokens +| dsv41_borrow.verify_rows;
    const capped = @max(forwardCapOnWith(&c, true, dsv41_borrow.verify_rows, decode_end, ablated), forwardCapOnWith(&c, engine, bills_ledger.requestForwardRows(config, seq, chunk, warm.matched_tokens), seq, ablated) -| bills_policy.lendableBytes(config));
    // A Cooler cap carries the bill's one margin, which `bills_policy.billMargin` adds to the bill: the bill takes the cost.
    const forward = if (engine) capped -| bills_policy.BILL_MARGIN_BYTES else capped;
    const work = forward +| (if (engine) 0 else config.expertPoolBytes());
    const stored = held +| checkpointReserve(config, seq, chunk);
    // On Sushi Cooler the bill is exact (`bills_policy.billMargin` adds the one margin); MLX keeps its calibrated quarter.
    return (if (engine) stored else stored *| 5 / 4) +| work +| (if (config.expert_streaming) config.expert_fill_peak_bytes else 0);
}

/// An active request runs in the pool beside the static ledger's still-mounted plain arena.
pub fn ablationWorkspace(config: *const model_mod.ModelConfig, prompt_len: usize, max_tokens: u32) u64 {
    const c = &(config.dsv41 orelse return std.math.maxInt(u64));
    const chunk = bills_ledger.widestServedRung(config);
    const rows = bills_ledger.requestForwardRows(config, prompt_len, chunk, 0);
    const verify = dsv41_config.verify_rows;
    const end = @as(u64, prompt_len) +| max_tokens +| verify;
    const prefill = forwardCapOnWith(c, true, rows, prompt_len, true);
    var peak = @max(prefill, forwardCapOnWith(c, true, verify, end, true));

    const row_cap = coolerJoinedMax(config);
    const slots = @min(config.max_concurrent, @import("dsv41_store.zig").max_joined_slots, row_cap);
    if (slots < 2) return peak;
    // Plain peers bring no extra pool reservation and may already be near the load's context limit.
    const context = if (config.static_ledger) |l| l.served_context.load(.acquire) else 0;
    const peer_end = @as(u64, if (context == 0) c.max_pos else context) + verify;
    var seqs: [@import("dsv41_store.zig").max_joined_slots]u64 = @splat(peer_end);
    seqs[0] = end;
    const eff_block: u32 = if (config.drafterOn() and config.loop.folded_dspark_block_size > 0)
        config.loop.folded_dspark_block_size
    else
        c.dspark.block;
    const per_slot: u64 = @as(u64, eff_block) + 1;
    const max_rows = @min(slots * per_slot, row_cap);
    // Check every reachable width: 17 joined rows already use the wide MoE bill, while scalar verify is narrow.
    for (2..max_rows + 1) |total| {
        const n = @min(slots, total);
        var widths: [seqs.len]u64 = undefined;
        @memset(widths[0..n], total / n);
        @memset(widths[0 .. total % n], total / n + 1);
        // Each slot is narrow, so its plain score term depends only on its position. Bound the independently
        // rounded projections for any split, including a shorter batch with one long verify span.
        const plain = c.joinedGroupsCapOn(true, widths[0..n], seqs[0..n]);
        const spans = n * @import("dsv41_wide_bytes.zig").joinedProjectionBytes(c, @min(total - 1, per_slot));
        peak = @max(peak, joinedAblatedCap(c, true, total, seqs[0..n], spans, plain));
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
    const c = config.dsv41 orelse return null;
    // Every Cooler load that joins rows (resident or cache-generous streamed, exact layout only) gives each concurrent
    // request its own decode state, which admission must bill. Matches `dsv41_sched.coolerRows`.
    if (!@import("../cooler_side.zig").onEngine(config) or !c.widthExactLayout()) return null;
    const joins = config.expert_resident or (!sched.singleRequestStreamedOneRow(config) and sched.streamedRowsCap(c.experts, c.top_k, config.expert_cache_slots, 2) > 1);
    if (!joins) return null;
    return c.stateReservedBytes(true, @as(u64, prompt_len) +| max_tokens) +| fixedWithLoop(config, &c);
}

pub fn transientReserve(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64, seq: u64) ?u64 {
    _ = kv_bits;
    const c = config.dsv41 orelse return null;
    // `chunk` is one forward's rows at `seq` (the warm and the adaptive width price a tail the loop absorbs).
    return c.forwardCapOn(@import("../cooler_side.zig").onEngine(config), @min(chunk, @max(seq, 1)), seq) +| (if (config.expert_streaming) config.expert_fill_peak_bytes else 0);
}

/// A forward's live price at `kv_len` (the width hook, the served warm), at the position it ends at: `width` is its rows,
/// a tail the loop absorbs included (`prefill_plan.ForwardWalk`, `adaptiveForwardRows`).
pub fn chunkTransientAt(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64) ?u64 {
    _ = kv_bits;
    const c = config.dsv41 orelse return null;
    return c.forwardCapOn(@import("../cooler_side.zig").onEngine(config), width, kv_len +| width) +| (if (config.expert_streaming) config.expert_fill_peak_bytes else 0);
}

/// The request's last row the stores are bound to, null while none is (`Room`'s default).
fn boundEnd(room: Room) ?u64 {
    return if (room.hold.end == Room.unbound_end) null else room.hold.end;
}

/// What a prefill chunk of `width` rows from `kv_len` adds to the cache on a Cooler load: the row stores its rows overflow,
/// regrown from the rows each holds (`room.rows`) by the rule `Rows.append` grows them by. Not the KV cache's policy.
pub fn chunkGrowthBytes(config: *const model_mod.ModelConfig, kv_bits: u64, width: u64, kv_len: u64, room: Room) ?u64 {
    _ = kv_bits; // DeepSeek's row stores keep their own formats.
    const c = config.dsv41 orelse return null;
    if (!@import("../cooler_side.zig").onEngine(config)) return null;
    var caps = room.rows;
    return c.growRowStores(&caps, kv_len, width, boundEnd(room));
}

/// The room the next chunk finds once the one of `width` rows from `kv_len` has grown the stores.
pub fn roomAfter(config: *const model_mod.ModelConfig, width: u64, kv_len: u64, room: Room) ?Room {
    const c = config.dsv41 orelse return null;
    if (!@import("../cooler_side.zig").onEngine(config)) return null;
    var after = room;
    _ = c.growRowStores(&after.rows, kv_len, width, boundEnd(room));
    return after;
}

pub fn sessionBytes(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    _ = kv_bits;
    const c = config.dsv41 orelse return null;
    return c.stateBytesPerToken();
}

pub fn slotRing(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    _ = kv_bits;
    const c = config.dsv41 orelse return null;
    return fixedWithLoop(config, &c);
}

pub fn neutralChunkWidth(config: *const model_mod.ModelConfig) ?u32 {
    return config.prefillStartWidth();
}

pub fn diskTokenBytes(config: *const model_mod.ModelConfig, kv_bits: u64) ?u64 {
    _ = kv_bits;
    const c = config.dsv41 orelse return null;
    return dsv41_prefix.diskBytesPerTokenWithExtra(&c, config.drafterOn(), activeExtraLayers(config, &c));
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
pub fn reusableUnderCap(config: *const model_mod.ModelConfig, engine_free: u64) ?u64 {
    return if (@import("../cooler_side.zig").onEngine(config)) engine_free else 0;
}

/// The decode pool a request's bill holds itself (`requestBill`): MLX's parked pool; on a Cooler load none, the pool being
/// the engine's free buffers, which the live headroom already leaves out.
pub fn billedParkedBytes(config: *const model_mod.ModelConfig) u64 {
    return if (@import("../cooler_side.zig").onEngine(config)) 0 else config.expertPoolBytes();
}

/// Off every live headroom of a DeepSeek forward (`bills.liveHeadroomFrom`): the decode pool the ledger parks, no part
/// of the active bytes, and the engine's free pool buffers, which nothing on MLX's side can reclaim. On a Cooler load
/// the parked pool IS the engine's free buffers under its cap: off once, at the larger of the two.
pub fn parkedBytes(config: *const model_mod.ModelConfig, engine_free: u64) u64 {
    if (@import("../cooler_side.zig").onEngine(config)) return @max(engine_free, config.expertPoolBytes());
    return engine_free +| config.expertPoolBytes();
}

fn coolerJoinedMax(config: *const model_mod.ModelConfig) u64 {
    const c = config.dsv41 orelse return 1;
    if (!@import("../cooler_side.zig").onEngine(config) or !c.widthExactLayout()) return 1;
    const hw_max = sched.hwJoinedRowsMax();
    if (config.expert_resident) return hw_max;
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
    if (config.dsv41 == null) return 0;
    if (!bills_policy.ramTierOn(config)) return 0;
    const base = bills_policy.launchCheckpointStride(config);
    if (bills_ledger.walkStride(config, base, chunk) == 0) return 0;
    return dsv41_prefix.checkpointMax(bills_server_state.ssm_checkpoint_max);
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

/// Request terms on the static ledger for DeepSeek-V4.1 (`bills.ledgerArch`).
pub fn ledgerTerms(config: *const model_mod.ModelConfig, kv_bits: u64, chunk: u64) ?Terms {
    _ = kv_bits;
    const c = config.dsv41 orelse return null;
    const raw_rate = c.stateBytesPerToken();
    const rate = raw_rate +| (std.math.divCeil(u64, raw_rate, pool_class.steps) catch unreachable);
    var store_bufs: u64 = 0;
    for (0..c.layers) |l| {
        if (c.isKvSource(l)) store_bufs += 2;
        if (c.isOwner(l)) store_bufs += 2;
    }
    const floors = store_bufs * pool_class.page_bytes +| rate *| dsv41_config.verify_rows;
    const drafts = config.drafterOn();
    const slack: u64 = if (drafts) dsv41_config.ring_slack else 0;
    const win_ring_bytes = pool_class.poolBytes(@intCast((@as(u64, c.window) + slack) * @as(u64, c.head_dim) * dsv41_config.act_bytes));
    const ds_ring_bytes = pool_class.poolBytes(@intCast(@as(u64, c.window) * @as(u64, c.head_dim) * dsv41_config.act_bytes));
    const live_rings = @as(u64, c.layers) *| win_ring_bytes +| (if (drafts) @as(u64, c.n_mtp) *| ds_ring_bytes else 0) +|
        loopExtraRingBytesWith(&c, activeExtraLayers(config, &c), drafts);
    var pend_slot_bytes: u64 = 0;
    var owners_fixed: u64 = 0;
    var max_r: u64 = 1;
    for (0..c.layers) |l| {
        if (!c.isKvSource(l)) continue;
        const r: u64 = @max(c.ratios[l], 1);
        max_r = @max(max_r, r);
        if (r > 1) {
            const pend_pair = 2 *| pool_class.poolBytes(@intCast((r - 1) * @as(u64, c.head_dim) * 4));
            pend_slot_bytes +|= pend_pair;
            owners_fixed +|= pend_pair;
            if (drafts) owners_fixed +|= 2 *| pool_class.poolBytes(@intCast((r - 1 + dsv41_config.ring_slack) * @as(u64, c.head_dim) * 4));
        }
    }
    if (drafts) {
        owners_fixed +|= pool_class.poolBytes(@intCast(@as(u64, dsv41_config.ring_slack) * @as(u64, c.dspark.n_targets) * @as(u64, c.dim) * dsv41_config.act_bytes));
        owners_fixed +|= loopExtraRingBytesWith(&c, activeExtraLayers(config, &c), true);
    }
    owners_fixed +|= win_ring_bytes;
    const extra_layers_n = activeExtraLayers(config, &c);
    const ring_win = @import("dsv41_loop.zig").ringWindow();
    if (extra_layers_n > 0 and @import("dsv41_loop.zig").extraRingWindow(c.window, ring_win) < c.window) {
        owners_fixed +|= loopExtraRingBytesWithWindow(&c, 1, drafts, ring_win);
    }
    if (max_r > 1) {
        owners_fixed +|= 2 *| pool_class.poolBytes(@intCast((max_r - 1) * @as(u64, c.head_dim) * 4));
        if (drafts) owners_fixed +|= 2 *| pool_class.poolBytes(@intCast((max_r - 1 + dsv41_config.ring_slack) * @as(u64, c.head_dim) * 4));
    }
    const joined = coolerJoinedMax(config);
    // Per-request `logits_fixed` stays capped at `ring_slack` (`m.logits_rows = 16`): `runJoined` copies only each
    // request's own slice (`<= ring_slack`), even when joined ticks span up to 32 total rows across slots.
    const logits_rows: u64 = @max(@as(u64, dsv41_config.verify_rows), @min(joined, dsv41_config.ring_slack));
    const logits_fixed: u64 = 2 *| pool_class.poolBytes(@intCast(logits_rows * @as(u64, c.vocab) * 4));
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
    const copy_cap: u64 = if (stride == 0 or bills_policy.ramTierOn(config) or bills_policy.diskBytesFor(config) == 0) 0 else bills_server_state.disk_writer_permit_bytes;
    return .{
        .per_token = (1 +| ram_cps) *| rate,
        .fixed = live_rings +| floors +| logits_fixed +| owners_fixed,
        .points = points,
        .copy_cap = copy_cap,
    };
}

/// Widest default prefill chunk for Cooler static-bill loads when memory budget permits:
/// allows `chooseLedgerPrefillChunk` to pick 8,192 on high-memory hosts while stepping down cleanly
/// (`8192 -> 4096 -> 2048 -> 1024 -> 512`) on tighter hosts.
pub fn ledgerWideChunkMax(config: *const model_mod.ModelConfig) ?u32 {
    _ = config;
    return dsv41_config.widest_chunk;
}

/// Interior SSM checkpoint capture stride for DeepSeek-V4.1 CED prefills (`SUSHI_DSV41_CED_CP_STRIDE`,
/// default `32768`). Returns null when CED is inactive or the env disables the lift (`0`).
pub fn cedCaptureStride(config: *const model_mod.ModelConfig) ?usize {
    const c = config.dsv41 orelse return null;
    const stride = dsv41_config.cedCheckpointStride(&c);
    return if (stride > 0) stride else null;
}

pub fn forwardCapOnWith(c: *const dsv41_config.Config, engine: bool, rows: u64, seq: u64, ablated: bool) u64 {
    const plain = c.forwardCapOn(engine, rows, seq);
    if (!ablated or rows == 0) return plain;
    const wide = @import("dsv41_wide_bytes.zig");
    const active = wide.ablatedBytes(c, rows, @max(seq, 1));
    if (engine and rows > dsv41_config.verify_rows) return active +| bills_policy.BILL_MARGIN_BYTES;
    const extra = active -| wide.bytes(c, rows, @max(seq, 1));
    return @max(plain +| extra, active +| bills_policy.BILL_MARGIN_BYTES);
}

pub fn joinedCapOnWith(c: *const dsv41_config.Config, engine: bool, seqs: []const u64, ablated: bool) u64 {
    const plain = c.joinedCapOn(engine, seqs);
    if (!ablated or seqs.len == 0) return plain;
    const spans = @as(u64, seqs.len) *| @import("dsv41_wide_bytes.zig").joinedProjectionBytes(c, 1);
    return joinedAblatedCap(c, engine, seqs.len, seqs, spans, plain);
}

pub fn joinedGroupsCapOnWith(c: *const dsv41_config.Config, engine: bool, rows: []const u64, seqs: []const u64, ablated: bool) u64 {
    const plain = c.joinedGroupsCapOn(engine, rows, seqs);
    if (!ablated or rows.len == 0) return plain;
    var total: u64 = 0;
    var spans: u64 = 0;
    for (rows) |r| {
        total += r;
        spans +|= @import("dsv41_wide_bytes.zig").joinedProjectionBytes(c, r);
    }
    return joinedAblatedCap(c, engine, total, seqs, spans, plain);
}

fn joinedAblatedCap(c: *const dsv41_config.Config, engine: bool, rows: u64, seqs: []const u64, spans: u64, plain: u64) u64 {
    const end = std.mem.max(u64, seqs);
    const scalar = c.forwardCapOn(engine, rows, end);
    const active = forwardCapOnWith(c, engine, rows, end, true);
    return @max(active, plain +| (active -| scalar)) +| spans;
}
