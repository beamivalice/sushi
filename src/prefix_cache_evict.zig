//! Hot prefix cache size estimation, restore-by-move checkout, budget trimming, and LRU eviction.
//!
//! Strictly acyclic leaf (Rank 2): depends only on `prefix_cache_types.zig` and `kv_disk_cache.zig`.
//! Never imports `prefix_cache.zig`, `prefix_cache_index.zig`, `prefix_cache_commit.zig`, or `prefix_cache_admin.zig`.

const std = @import("std");
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const kv_quant = @import("kv_quant.zig");
const prefix_arch = @import("arch/prefix_vtable.zig");
const prefix_policy = @import("prefix_policy.zig");
const disk_format = @import("disk_format.zig");
const kv_disk_cache = @import("kv_disk_cache.zig");
const cache_stats = @import("cache_stats.zig");
const log = @import("log.zig");
const types = @import("prefix_cache_types.zig");

const trunk_mod = struct {
    pub const ThinPolicy = ssm_cache.ThinPolicy;
    pub const ssmCheckpointDropIndex = ssm_cache.ssmCheckpointDropIndex;
};
const KVCache = kv_cache.KVCache;
const KVCacheSnapshot = kv_cache.KVCacheSnapshot;
const SSMCheckpoint = ssm_cache.SSMCheckpoint;
const ssmCheckpointBytes = ssm_cache.ssmCheckpointBytes;
const checkpointHasQsaPooled = prefix_arch.aux.checkpointHasQsaPooled;
const sliceQsaHistoryOntoCheckpoint = prefix_arch.aux.sliceQsaHistoryOntoCheckpoint;

const Entry = types.Entry;
const Checkout = types.Checkout;
const SpecSnap = types.SpecSnap;
const EvictionReport = types.EvictionReport;
const unlimited_entries = types.unlimited_entries;
const MIN_CANCELLED_COMMIT_TOKENS = types.MIN_CANCELLED_COMMIT_TOKENS;
const MIN_TRIMMED_VICTIM_TOKENS = types.MIN_TRIMMED_VICTIM_TOKENS;
const RING_CHECKPOINT_MAX = types.RING_CHECKPOINT_MAX;
const freeEntryOwnedState = types.freeEntryOwnedState;
const ringCpsBytes = types.ringCpsBytes;
const thinRingCps = types.thinRingCps;

pub const snapshotBytes = types.snapshotBytes;

/// Overflow-free RAM admission excess over `cap` (`CacheEvictionLedger.room_test`):
/// `base + incoming > cap` iff `base > cap or incoming > cap - base`.
/// Returns the saturated byte deficit when over `cap`, or `null` when it fits.
pub fn admissionExcessBytes(base: u64, incoming: u64, cap: u64) ?u64 {
    if (base > cap) return (base - cap) +| incoming;
    const room = cap - base;
    if (incoming > room) return incoming - room;
    return null;
}

/// What `snapshotBytes` will bill of `cache` once a commit snapshots it.
pub fn liveCacheBytes(cache: *const KVCache) u64 {
    return snapshotBytes(&.{ .entries = cache.entries, .step = cache.step, .allocator = cache.allocator, .config = cache.config });
}

/// Resident bytes of a speculative-side snap: the KV plus an in-checkpoint head's QSA aux half.
pub fn specSnapBytes(snap: *const SpecSnap) u64 {
    var total = snapshotBytes(&snap.snapshot);
    if (snap.head_aux) |a| {
        // Only the two the head owns: its `conv_state`/`ssm_state` are empty handles.
        inline for (.{ a.aux_state, a.qsa_pooled }) |arr| {
            if (arr.ctx != null) total += @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
        }
        total += snap.head_marks.bytes();
    }
    return total;
}

/// Issue #330: per-token bytes of a snapshot — what one retained token
/// costs after a `trimmedCopy` materializes exactly `len` rows. Derived
/// from each array's own shape (bytes / capacity rows), so it prices
/// quantized triples correctly too. A ringed layer holds a window at any
/// length (`ringedBytes`), so it has no per-token price.
pub fn snapshotRowBytes(snap: *const KVCacheSnapshot) u64 {
    var total: u64 = 0;
    for (snap.entries) |e| {
        if (!e.initialized or e.ringed) continue;
        inline for (.{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array }) |arr| {
            // A dense snapshot leaves the quant handles as empty 0-dim arrays; the ndim check makes axis 2 a fact.
            if (arr.ctx != null and mlx.mlx_array_ndim(arr) > 2) {
                const rows: u64 = @intCast(mlx.mlx_array_shape(arr)[2]);
                if (rows > 0) {
                    total += (@as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr))) / rows;
                }
            }
        }
    }
    return total;
}

/// Per-token row bytes of a `points_hold_state` checkpoint list whose newest row-holding
/// checkpoint carries 2-D `uint8` attention row arrays (`[rows, width]`, e.g. Mistral-5 DSA KV + index).
/// Derived directly from each 2-D `uint8` row array's width (`shape[1]`), returning 0 when no
/// row-holding checkpoint carries 2-D `uint8` row arrays.
pub fn checkpointRowBytes(cps: ?[]const SSMCheckpoint) u64 {
    const list = cps orelse return 0;
    var i = list.len;
    while (i > 0) {
        i -= 1;
        const cp = &list[i];
        if (cp.isReleased() or cp.lean or cp.layers.len == 0) continue;
        var total: u64 = 0;
        for (cp.layers) |l| {
            inline for (.{ l.conv_state, l.ssm_state }) |arr| {
                if (arr.ctx != null and mlx.mlx_array_dtype(arr) == .uint8 and mlx.mlx_array_ndim(arr) == 2) {
                    const shape = mlx.mlx_array_shape(arr);
                    if (shape[0] > 0 and shape[1] > 0) {
                        total +|= @as(u64, @intCast(shape[1])) * @as(u64, mlx.mlx_array_itemsize(arr));
                    }
                }
            }
        }
        return total;
    }
    return 0;
}

fn isRowArray2dU8(arr: mlx.mlx_array) bool {
    if (arr.ctx == null or mlx.mlx_array_dtype(arr) != .uint8 or mlx.mlx_array_ndim(arr) != 2) return false;
    const shape = mlx.mlx_array_shape(arr);
    return shape[0] > 0 and shape[1] > 0;
}

fn slicedRowCount(src_rows: usize, holder_pos: usize, dst_pos: usize) usize {
    if (src_rows == holder_pos) return dst_pos;
    if (holder_pos > 0 and src_rows == holder_pos - 1) return dst_pos -| 1;
    return @min(src_rows, dst_pos);
}

fn slicedRowHolderBytes(holder: *const SSMCheckpoint, dst: *const SSMCheckpoint) u64 {
    if (!dst.lean) return ssmCheckpointBytes(dst);
    if (dst.layers.len != holder.layers.len) return std.math.maxInt(u64);
    var bytes = ssmCheckpointBytes(dst);
    for (holder.layers) |hl| {
        if (!isRowArray2dU8(hl.ssm_state)) continue;
        inline for (.{ hl.conv_state, hl.ssm_state }) |arr| {
            if (isRowArray2dU8(arr)) {
                const shape = mlx.mlx_array_shape(arr);
                const rows = slicedRowCount(@intCast(shape[0]), holder.pos, dst.pos);
                bytes +|= @as(u64, rows) *| @as(u64, @intCast(shape[1])) *| @as(u64, mlx.mlx_array_itemsize(arr));
            }
        }
    }
    return bytes;
}

fn pickRowHoldingVictimTrimIdx(allow: u64, limit: usize, list: []const SSMCheckpoint, holder_idx: usize) ?usize {
    const holder = &list[holder_idx];
    var k: usize = holder_idx + 1;
    while (k > 0) {
        k -= 1;
        const cp = &list[k];
        if (cp.isReleased() or cp.pos > limit) continue;
        if (cp.pos < MIN_TRIMMED_VICTIM_TOKENS) return null;
        var total = slicedRowHolderBytes(holder, cp);
        for (list[0..k]) |*prev| total +|= ssmCheckpointBytes(prev);
        if (total <= allow) return k;
    }
    return null;
}

/// Budget trim selector for `points_hold_state` entries (e.g. Mistral-5) whose growing 2-D `uint8`
/// attention rows live on the newest row-holding checkpoint rather than `KVCacheSnapshot`: prices
/// lean checkpoints at their post-slice byte size (`slicedRowHolderBytes`) so oversized commits can
/// trim back to an earlier lean restore point (such as prompt-end) and materialize its rows via
/// `truncateCheckpointsCap -> sliceRowHolderOntoLean`.
pub fn trimLenForRowHoldingBudget(budget: u64, limit: usize, list: []const SSMCheckpoint, shed_allowed: bool) ?usize {
    var holder_idx: ?usize = null;
    var hi = list.len;
    while (hi > 0) {
        hi -= 1;
        if (!list[hi].isReleased() and !list[hi].lean and list[hi].layers.len > 0 and checkpointRowBytes(list[hi .. hi + 1]) > 0) {
            holder_idx = hi;
            break;
        }
    }
    const h_idx = holder_idx orelse return null;
    const holder = &list[h_idx];
    var k = list.len;
    while (k > 0) {
        k -= 1;
        const cp = &list[k];
        if (cp.isReleased() or cp.pos > limit or cp.pos < MIN_CANCELLED_COMMIT_TOKENS or cp.pos > holder.pos) continue;
        var total = if (cp.lean) slicedRowHolderBytes(holder, cp) else ssmCheckpointBytes(cp);
        if (!shed_allowed) {
            for (list[0..k]) |*prev| {
                if (!prev.isReleased()) total +|= ssmCheckpointBytes(prev);
            }
        }
        if (total <= budget) return cp.pos;
    }
    return null;
}

pub fn sliceRowHolderOntoLean(dst: *SSMCheckpoint, holder: *const SSMCheckpoint, stream: mlx.mlx_stream) !void {
    if (!dst.lean) return;
    if (dst.pos == 0 or dst.pos > holder.pos or dst.layers.len != holder.layers.len) return error.InvalidShape;
    const StagedLayer = struct {
        touched: bool = false,
        has_conv: bool = false,
        conv: mlx.mlx_array = .{ .ctx = null },
        has_ssm: bool = false,
        ssm: mlx.mlx_array = .{ .ctx = null },

        fn deinitUnused(self: *@This()) void {
            if (self.conv.ctx != null) {
                _ = mlx.mlx_array_free(self.conv);
                self.conv = .{ .ctx = null };
            }
            if (self.ssm.ctx != null) {
                _ = mlx.mlx_array_free(self.ssm);
                self.ssm = .{ .ctx = null };
            }
        }
    };
    var stack_buf: [128]StagedLayer = undefined;
    const heap_staged: ?[]StagedLayer = if (dst.layers.len > stack_buf.len)
        try std.heap.c_allocator.alloc(StagedLayer, dst.layers.len)
    else
        null;
    defer if (heap_staged) |buf| std.heap.c_allocator.free(buf);
    const staged: []StagedLayer = if (heap_staged) |buf| buf else stack_buf[0..dst.layers.len];
    @memset(staged, .{});
    errdefer {
        for (staged) |*st| st.deinitUnused();
    }

    for (dst.layers, holder.layers, staged) |_, hl, *st| {
        if (!isRowArray2dU8(hl.ssm_state)) continue;
        st.touched = true;
        inline for (.{
            .{ &st.has_conv, &st.conv, hl.conv_state },
            .{ &st.has_ssm, &st.ssm, hl.ssm_state },
        }) |spec| {
            const has_flag = spec[0];
            const dst_arr = spec[1];
            const src_arr = spec[2];
            if (isRowArray2dU8(src_arr)) {
                const shape = mlx.mlx_array_shape(src_arr);
                const rows = slicedRowCount(@intCast(shape[0]), holder.pos, dst.pos);
                if (rows > @as(usize, @intCast(shape[0]))) return error.InvalidShape;
                if (rows > 0) {
                    var view = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(view);
                    try mlx.check(mlx.mlx_slice(&view, src_arr, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ @intCast(rows), shape[1] }, 2, &[_]c_int{ 1, 1 }, 2, stream));
                    dst_arr.* = try ssm_cache.materializedOwnedCopy(stream, view);
                    has_flag.* = true;
                }
            }
        }
    }

    for (dst.layers, staged) |*dl, *st| {
        if (!st.touched) continue;
        if (st.has_conv) {
            if (dl.conv_state.ctx != null) _ = mlx.mlx_array_free(dl.conv_state);
            dl.conv_state = st.conv;
            st.conv = .{ .ctx = null };
        }
        if (st.has_ssm) {
            if (dl.ssm_state.ctx != null) _ = mlx.mlx_array_free(dl.ssm_state);
            dl.ssm_state = st.ssm;
            st.ssm = .{ .ctx = null };
        }
        dl.initialized = dl.ssm_state.ctx != null;
    }
    dst.lean = false;
}

/// Bytes of a snapshot's ringed layers: the window they keep whatever the length.
pub fn ringedBytes(snap: *const KVCacheSnapshot) u64 {
    var total: u64 = 0;
    for (snap.entries) |e| {
        if (!e.initialized or !e.ringed) continue;
        inline for (.{ e.keys.array, e.values.array, e.keys_scales.array, e.keys_biases.array, e.values_scales.array, e.values_biases.array }) |arr| {
            if (arr.ctx != null) total += @as(u64, mlx.mlx_array_size(arr)) * @as(u64, mlx.mlx_array_itemsize(arr));
        }
    }
    return total;
}

/// Where a ringed candidate trims to: its end, or ring checkpoint `cp`, whose rows become its ring.
pub const RingTrim = struct { len: usize, cp: ?usize = null };

/// A ringed candidate restores only where its sliding layers hold the window: at its `end`, or
/// at one of its ring checkpoints (ascending). The longest that fits `budget`: the rows below it
/// at `row_bytes`, the ring it keeps and the checkpoints below it. Null = none above the floor.
pub fn ringTrimLen(budget: u64, limit: usize, row_bytes: u64, end: usize, ring_bytes: u64, cps: []const KVCacheSnapshot) ?RingTrim {
    var below: u64 = 0;
    for (cps) |*c| below += snapshotBytes(c);
    if (end <= limit and end >= MIN_CANCELLED_COMMIT_TOKENS and
        (@as(u64, end) *| row_bytes) +| ring_bytes +| below <= budget) return .{ .len = end };
    var k = cps.len;
    while (k > 0) {
        k -= 1;
        const cp_bytes = snapshotBytes(&cps[k]);
        below -|= cp_bytes;
        const p = cps[k].step;
        if (p > limit or p >= end) continue;
        if (p < MIN_CANCELLED_COMMIT_TOKENS) return null;
        if ((@as(u64, p) *| row_bytes) +| cp_bytes +| below <= budget) return .{ .len = p, .cp = k };
    }
    return null;
}

/// Positions printed by the trim-inputs line before it elides; the count is always exact.
pub const TRIM_LOG_MAX_POS: usize = 32;

pub fn appendTrimFmt(buf: []u8, n: *usize, comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.bufPrint(buf[n.*..], fmt, args) catch return;
    n.* += s.len;
}

/// The trim decision's inputs as one line (the price, the positions, the chosen bill).
pub fn formatTrimInputs(
    buf: []u8,
    tokens_len: usize,
    row_bytes: u64,
    budget: u64,
    positions: []const usize,
    cp_bytes: []const u64,
    total: usize,
    chosen: ?usize,
    gated: bool,
) []const u8 {
    var n: usize = 0;
    appendTrimFmt(buf, &n, "  [hot-cache] trim inputs: tokens={d} row_bytes={d} budget={d:.2} MB list_len={d} arm={s} survivors=[", .{
        tokens_len,
        row_bytes,
        @as(f64, @floatFromInt(budget)) / (1024.0 * 1024.0),
        total,
        trimBillArm(total, gated),
    });
    const shown = @min(positions.len, TRIM_LOG_MAX_POS);
    for (positions[0..shown], 0..) |p, i| {
        if (i > 0) appendTrimFmt(buf, &n, ",", .{});
        appendTrimFmt(buf, &n, "{d}", .{p});
    }
    if (shown < total) appendTrimFmt(buf, &n, ",...", .{});
    appendTrimFmt(buf, &n, "] ({d} of {d})", .{ shown, total });
    if (chosen) |tl| {
        appendTrimFmt(buf, &n, " chosen={d}", .{tl});
        var chosen_cp: u64 = 0;
        for (positions, 0..) |p, i| {
            if (p == tl and i < cp_bytes.len) {
                chosen_cp = cp_bytes[i];
                break;
            }
        }
        appendTrimFmt(buf, &n, " chosen_cp_bytes={d}", .{chosen_cp});
    } else {
        appendTrimFmt(buf, &n, " chosen=none", .{});
    }
    appendTrimFmt(buf, &n, "\n", .{});
    return buf[0..n];
}

/// Fires once per oversized commit.
pub fn logTrimInputs(
    tokens_len: usize,
    row_bytes: u64,
    budget: u64,
    cps: ?[]const SSMCheckpoint,
    chosen: ?usize,
    gated: bool,
) void {
    var pos_buf: [SHED_SIM_MAX]usize = undefined;
    var byte_buf: [SHED_SIM_MAX]u64 = undefined;
    var k: usize = 0;
    if (cps) |list| {
        while (k < list.len and k < SHED_SIM_MAX) : (k += 1) {
            pos_buf[k] = list[k].pos;
            byte_buf[k] = trimmedCheckpointBytes(list, k);
        }
    }
    const total = if (cps) |list| list.len else 0;
    var line: [768]u8 = undefined;
    log.info("{s}", .{formatTrimInputs(&line, tokens_len, row_bytes, budget, pos_buf[0..k], byte_buf[0..k], total, chosen, gated)});
}

/// Stack bound for the shed simulation; a longer list falls back to billing every lower checkpoint.
pub const SHED_SIM_MAX = prefix_policy.SHED_SIM_MAX;

/// The last retained checkpoint inherits the latest checkpoint's pooled bank.
/// Price its sliced shape before allocating/copying any multi-GB KV prefix.
/// Captured aux state already contains the destination's pos % ratio leftover.
pub fn trimmedCheckpointBytes(list: []const SSMCheckpoint, index: usize) u64 {
    if (list.len == 0 or index >= list.len) return 0;
    const dst = &list[index];
    const src = &list[list.len - 1];
    var bytes = ssmCheckpointBytes(dst);
    if (index == list.len - 1 or !checkpointHasQsaPooled(src)) return bytes;
    if (dst.layers.len != src.layers.len) return bytes;
    for (dst.layers, src.layers) |d, from| {
        if (prefix_arch.aux.snapshotHasQsaHistory(&from) and
            !(d.initialized and d.conv_state.ctx != null and mlx.mlx_array_size(d.conv_state) > 0) and
            from.qsa_pooled.ctx != null)
        {
            if (d.qsa_pooled.ctx != null)
                bytes -|= @as(u64, mlx.mlx_array_size(d.qsa_pooled)) * @as(u64, mlx.mlx_array_itemsize(d.qsa_pooled));
            const shape = mlx.getShape(from.qsa_pooled);
            if (shape.len >= 2 and shape[1] > 0) {
                const blocks: u64 = @intCast(shape[1]);
                const retained = @min(blocks, dst.pos / @as(usize, @intCast(@max(from.qsa_ratio, 1))));
                bytes +|= (@as(u64, mlx.mlx_array_size(from.qsa_pooled)) / blocks) *
                    @as(u64, mlx.mlx_array_itemsize(from.qsa_pooled)) * retained;
            }
        }
        // `sliceQsaHistoryOntoCheckpoint` also re-slices packed loop extra-pass QSA K/V from `src`
        // onto `dst` (which `keepOnlyLatestQsaHistory` thinned off older checkpoints).
        if (prefix_arch.aux.snapshotHasLoopExtraKv(&from) and !d.initialized) {
            if (d.conv_state.ctx != null)
                bytes -|= @as(u64, mlx.mlx_array_size(d.conv_state)) * @as(u64, mlx.mlx_array_itemsize(d.conv_state));
            if (d.ssm_state.ctx != null)
                bytes -|= @as(u64, mlx.mlx_array_size(d.ssm_state)) * @as(u64, mlx.mlx_array_itemsize(d.ssm_state));
            bytes +|= prefix_arch.aux.slicedLoopExtraKvBytes(&from, src.pos, dst.pos);
        }
    }
    return bytes;
}

pub const shedSurvivorBytes = prefix_policy.shedSurvivorBytes;

/// Shared hybrid selector; checkpoints optionally supply the transferred QSA bank's bill.
pub fn trimLenForBudgetPure(
    budget: u64,
    limit: usize,
    row_bytes: u64,
    positions: []const usize,
    cp_bytes: []const u64,
    policy: trunk_mod.ThinPolicy,
    cps: ?[]const SSMCheckpoint,
) ?usize {
    _ = policy;
    if (positions.len != cp_bytes.len or positions.len > SHED_SIM_MAX) return null;
    if (cps) |list| if (list.len != positions.len) return null;
    var k = positions.len;
    while (k > 0) {
        k -= 1;
        const p = positions[k];
        if (p > limit) continue;
        // A released state restores from the SSD, not from this entry; a lean point
        // borrows its rows from a newer holder that trimming to `p` would discard.
        if (cps) |list| if (list[k].isReleased() or list[k].lean) continue;
        if (p < MIN_CANCELLED_COMMIT_TOKENS) return null;
        const rows = @as(u64, p) *| row_bytes;
        if (rows > budget) continue;
        // `shedSurvivorBytes` with `protect = null` never drops the newest checkpoint `k`
        // under any `ThinPolicy` and all checkpoint byte counts are non-negative, so its minimum
        // achievable byte total (at `n == 1`) is `last_bytes`: `!= null` iff `last_bytes <= budget - rows`.
        const last_bytes = if (cps) |list| trimmedCheckpointBytes(list, k) else cp_bytes[k];
        if (last_bytes <= budget - rows) return p;
    }
    return null;
}

/// Which arm `trimLenForBudget` bills a list of this length with (for the log).
pub fn trimBillArm(list_len: usize, gated: bool) []const u8 {
    if (!gated) return "all_lower";
    return if (list_len > SHED_SIM_MAX) "all_lower" else "shed";
}

fn trimLenBillingAllLowerMin(budget: u64, limit: usize, row_bytes: u64, list: []const SSMCheckpoint, min_tokens: usize) ?usize {
    var cp_bytes_cache: [512]u64 = undefined;
    var lower_sum: u64 = 0;
    var lower_at: usize = 0;
    var lower_ready = false;
    var lower_saturated = false;
    var k = list.len;
    while (k > 0) {
        k -= 1;
        const p = list[k].pos;
        if (p > limit or list[k].isReleased() or list[k].lean) continue;
        if (p < min_tokens) return null;
        if (!lower_ready) {
            for (list[0..k], 0..) |*cp, j| {
                const b = ssmCheckpointBytes(cp);
                if (j < cp_bytes_cache.len) cp_bytes_cache[j] = b;
                const sum, const ov = @addWithOverflow(lower_sum, b);
                if (ov != 0) {
                    lower_saturated = true;
                    break;
                }
                lower_sum = sum;
            }
            lower_at = k;
            lower_ready = true;
        } else if (!lower_saturated) {
            while (lower_at > k) {
                lower_at -= 1;
                const b = if (lower_at < cp_bytes_cache.len) cp_bytes_cache[lower_at] else ssmCheckpointBytes(&list[lower_at]);
                lower_sum -= b;
            }
        }
        var cps_cost: u64 = trimmedCheckpointBytes(list, k);
        if (!lower_saturated) {
            cps_cost +|= lower_sum;
        } else {
            for (list[0..k]) |*cp| cps_cost +|= ssmCheckpointBytes(cp);
        }
        if ((@as(u64, p) *| row_bytes) +| cps_cost <= budget) return p;
    }
    return null;
}

/// The pre-shed bill (every lower checkpoint), for a list past `SHED_SIM_MAX` or the ungated arm.
pub fn trimLenBillingAllLower(budget: u64, limit: usize, row_bytes: u64, list: []const SSMCheckpoint) ?usize {
    return trimLenBillingAllLowerMin(budget, limit, row_bytes, list, MIN_CANCELLED_COMMIT_TOKENS);
}

/// Restore by move, a whole take: a full-prefix hit, whose commit (prompt and reply) replaces this same entry. A
/// prompt that is exactly the entry qualifies: its slot re-forwards the last token from below the share.
pub fn wholeTakeEligible(entry_tokens: usize, shared: usize) bool {
    return entry_tokens > 0 and shared == entry_tokens;
}

/// A partial take keeps only the shared prefix at donation and its slot appends from a restore point at or below
/// the share, so it needs only a share, whatever the prompt's length. A ringed entry's restore points are
/// snapshots past any prefix cut: it is taken whole only.
pub fn partialTakeEligible(entry_tokens: usize, shared: usize, ringed: bool) bool {
    return shared > 0 and shared < entry_tokens and !ringed;
}

/// Can a slot take any entry over? A pending disk record shares the buffers, so its append could not donate.
pub fn movable(move_enabled: bool, pending_disk: bool) bool {
    return move_enabled and !pending_disk;
}

/// The SSD-first lookup's take, made up front: a whole take, for a slot.
pub fn upFrontTakeEligible(ssd_first: bool, has_slot: bool, move_enabled: bool, pending_disk: bool, entry_tokens: usize, shared: usize) bool {
    return ssd_first and has_slot and movable(move_enabled, pending_disk) and wholeTakeEligible(entry_tokens, shared);
}

pub fn beginCheckout(e: *Entry, slot_id: usize, kind: Checkout.Kind) void {
    std.debug.assert(e.checkout == null);
    e.checkout = .{ .slot = slot_id, .kind = kind };
}

pub fn endCheckout(e: *Entry) void {
    e.checkout = null;
}

pub const TruncateCheckpointsError = error{ QsaHistorySliceFailed, CheckpointListCopyFailed };

/// The checkpoints at or below `tl`, the rest freed. The pooled indexer bank lives only on the latest
/// checkpoint, so it is sliced onto the last KEPT one first; a history-less hybrid entry would make
/// every later restore a silent miss. On error `cps` stays owned by the caller (and unmutated on OOM).
pub fn truncateCheckpoints(allocator: std.mem.Allocator, cps: []SSMCheckpoint, tl: usize, s: mlx.mlx_stream) TruncateCheckpointsError![]SSMCheckpoint {
    return truncateCheckpointsCap(allocator, cps, 0, tl, s);
}

pub fn truncateCheckpointsCap(allocator: std.mem.Allocator, cps: []SSMCheckpoint, cps_cap: usize, tl: usize, s: mlx.mlx_stream) TruncateCheckpointsError![]SSMCheckpoint {
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    var kept: usize = 0;
    while (kept < cps.len and cps[kept].pos <= tl) kept += 1;
    if (kept == cps.len and cps_cap == 0) return cps;
    // Allocate the replacement slice BEFORE slicing QSA history so OOM leaves caller's `cps` completely unmutated.
    const shrunk = allocator.dupe(SSMCheckpoint, cps[0..kept]) catch return error.CheckpointListCopyFailed;
    errdefer allocator.free(shrunk);
    if (kept > 0 and kept < cps.len) {
        var target_idx: ?usize = null;
        var ti = kept;
        while (ti > 0) {
            ti -= 1;
            if (!shrunk[ti].isReleased()) {
                target_idx = ti;
                break;
            }
        }
        if (target_idx) |idx| {
            if (checkpointHasQsaPooled(&cps[cps.len - 1])) {
                sliceQsaHistoryOntoCheckpoint(&shrunk[idx], &cps[cps.len - 1], shrunk[idx].pos, s) catch
                    return error.QsaHistorySliceFailed;
            } else if (shrunk[idx].lean) {
                var hi = cps.len;
                while (hi > kept) {
                    hi -= 1;
                    if (!cps[hi].isReleased() and !cps[hi].lean and cps[hi].layers.len > 0 and checkpointRowBytes(cps[hi .. hi + 1]) > 0) {
                        sliceRowHolderOntoLean(&shrunk[idx], &cps[hi], s) catch
                            return error.QsaHistorySliceFailed;
                        break;
                    }
                }
            }
        }
    }
    for (cps[kept..]) |*cp| cp.deinit(allocator);
    const full = disk_format.fullSlice(SSMCheckpoint, cps, cps_cap);
    if (full.len > 0) allocator.free(full);
    return shrunk;
}

pub fn checkpointListBytes(cps: []const SSMCheckpoint) u64 {
    var bytes: u64 = 0;
    for (cps) |*cp| bytes += ssmCheckpointBytes(cp);
    return bytes;
}

/// Shares an owned ascending list's growing rows between its checkpoints (`lean`), then frees any trailing
/// lean or released points left above every row holder: nothing can restore them.
pub fn leanPointsCapAlloc(allocator: std.mem.Allocator, lean: ?prefix_arch.LeanPoints, list: *?[]SSMCheckpoint, cap: *usize) void {
    const f = lean orelse return;
    const cps = list.* orelse return;
    if (cps.len == 0) {
        const full = disk_format.fullSlice(SSMCheckpoint, cps, cap.*);
        if (full.len > 0) allocator.free(full);
        list.* = null;
        cap.* = 0;
        return;
    }
    f(cps);
    var n = cps.len;
    while (n > 0 and (cps[n - 1].lean or cps[n - 1].isReleased())) n -= 1;
    if (n == cps.len) return;
    for (cps[n..]) |*cp| cp.deinit(allocator);
    if (cap.* == 0) cap.* = cps.len;
    if (n > 0) {
        list.* = cps[0..n];
        return;
    }
    allocator.free(disk_format.fullSlice(SSMCheckpoint, cps, cap.*));
    list.* = null;
    cap.* = 0;
}

/// The longest restore point of `list` (ascending) at or under `limit` and over the useful minimum
/// whose prefix, with the checkpoints at or below it, bills at most `allow`. No checkpoint is shed or added.
pub fn victimTrimLen(allow: u64, limit: usize, row_bytes: u64, list: []const SSMCheckpoint) ?usize {
    return trimLenBillingAllLowerMin(allow, limit, row_bytes, list, MIN_TRIMMED_VICTIM_TOKENS);
}

/// Evict least-recently-used entries until `fits()` says the request fits (#353): a cached
/// prefix is an optimization, the request is the work. Never evicts the entry this request
/// restored from; `fits` is re-asked after every eviction.
pub const SHARED_RATIO_MIN_BYTES = prefix_policy.SHARED_RATIO_MIN_BYTES;
pub const SHARED_RETURN_DIVISOR = prefix_policy.SHARED_RETURN_DIVISOR;
pub const RESTORE_PIN_MIN_BYTES = prefix_policy.RESTORE_PIN_MIN_BYTES;
pub const RESTORE_PIN_RATIO = prefix_policy.RESTORE_PIN_RATIO;
pub const restoreWouldPinEntry = prefix_policy.restoreWouldPinEntry;

// SLRU: new entries enter probationary and are a cold scan's first victims; a reused entry is
// promoted into the protected segment, which holds at most half the byte budget. A hit on an entry
// larger than that share — the oversized restore, or an in-place continuation that grew past it —
// demotes it back to probationary, so one long session cannot monopolize the segment. SLRU governs
// RAM LRU victim selection only: SSD-first idle spill keeps its durability-first contract.

/// The protected segment's byte share: half the byte budget; none when bytes are uncapped.
fn protectedByteCap(max_kv_bytes: u64) ?u64 {
    if (max_kv_bytes == 0) return null;
    return max_kv_bytes / 2;
}

/// A hit may protect an entry only when it fits the share: an entry larger than half the budget
/// would monopolize the segment and be a lien on the request that restores it.
fn promoteEligible(e: *const Entry, max_kv_bytes: u64) bool {
    if (protectedByteCap(max_kv_bytes)) |cap| if (e.kv_bytes > cap) return false;
    return true;
}

/// Demote protected entries until the segment is within its share. An entry that alone exceeds the
/// share goes first (it can never fit, so it must not push healthy small members out ahead of it);
/// the rest demote least recently used first. Demotion only returns them to probationary: they stay
/// cached until the budget evicts them. A checked-out entry demotes too (it only flips the flag);
/// eviction still skips it.
fn demoteProtectedOver(entries: []Entry, max_kv_bytes: u64) void {
    const cap = protectedByteCap(max_kv_bytes) orelse return;
    var bytes: u128 = 0;
    for (entries) |*e| {
        if (!e.protected) continue;
        if (e.kv_bytes > cap) {
            e.protected = false;
            continue;
        }
        bytes += e.kv_bytes;
    }
    while (bytes > cap) {
        var victim: ?usize = null;
        var victim_used: u64 = 0;
        for (entries, 0..) |*e, i| {
            if (!e.protected) continue;
            if (victim == null or e.last_used < victim_used) {
                victim = i;
                victim_used = e.last_used;
            }
        }
        const idx = victim orelse break;
        const e = &entries[idx];
        e.protected = false;
        bytes -= e.kv_bytes;
    }
}

/// Record a hit on `entries[idx]`: it promotes into the protected segment when it fits the share,
/// demoting the segment's least recently used members if it does not, and demoting itself when it
/// grew past the share (an in-place continuation that would otherwise keep the protection).
fn noteHit(entries: []Entry, idx: usize, max_kv_bytes: u64) void {
    const e = &entries[idx];
    e.hit_count +|= 1;
    if (!promoteEligible(e, max_kv_bytes)) {
        e.protected = false;
        return;
    }
    e.protected = true;
    demoteProtectedOver(entries, max_kv_bytes);
}

/// Result of a best-effort lazy spill/flush of one RAM entry to the SSD tier.
pub const LazyPersistResult = enum { persisted, skipped, failed };

/// Persist one RAM entry to `d` (used by lazy on-eviction spill, pre-trim spill, declined-incoming spill,
/// and idle/unload/shutdown flush). Safe to call right before `freeEntryOwnedState`: `DiskTier` stages all
/// tensor bytes into host-owned VFS tickets (or writes synchronously) before returning, and clears any local
/// MLX error latch so a best-effort spill failure never breaks eviction or poisons a subsequent request.
pub fn persistEntryToDisk(
    d: *kv_disk_cache.DiskTier,
    e: *Entry,
    s: mlx.mlx_stream,
    whole: bool,
) LazyPersistResult {
    if (e.checkout != null) return .skipped;
    const text_len = types.diskTextLen(e.tokens.len, e.vision_key, e.media_start);
    if (text_len < kv_disk_cache.MIN_PERSIST_TOKENS) return .skipped;
    const had_latch = mlx.errorPending();
    defer mlx.dropLatchedErrorUnless(had_latch);
    const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
    defer if (owned_wide) |w| w.end();
    defer if (mlx.engine.isStream(s)) mlx.engine.trim();
    const tokens = e.tokens[0..text_len];
    const media = types.MediaStamp.of(e.vision_key, e.media_start);
    const mtp_spec: ?kv_disk_cache.SpecCommit = if (e.mtp) |*mm| .{
        .entries = mm.snapshot.entries,
        .step = mm.snapshot.step,
        .config = mm.snapshot.config,
        .base_pos = mm.base_pos,
        .head_aux = if (mm.head_aux) |*a| a else null,
        .head_pos_base = mm.head_pos_base,
        .head_marks = mm.head_marks.slice(),
    } else null;
    const ring_commit: ?kv_disk_cache.RingCommit = if (e.snapshot.swa_ring_window == 0)
        null
    else
        .{ .window = e.snapshot.swa_ring_window, .cps = e.ring_cps orelse &.{} };
    const outcome = d.appendCommitWith(.{
        .kv_entries = e.snapshot.entries,
        .step = e.snapshot.step,
        .config = e.snapshot.config,
        .tokens = tokens,
        .has_tools = e.has_tools,
        .ssm_checkpoints = e.ssm_checkpoints,
        .mtp_snap = mtp_spec,
        .ring = ring_commit,
        .vision_key = media.key,
        .media_start = media.start,
        .restored = e.diskRestored(),
    }, s, .{ .whole = whole }) catch |err| {
        log.warn("  [disk-cache] lazy persist failed: {s}\n", .{@errorName(err)});
        return .failed;
    };
    return switch (outcome) {
        .persisted => .persisted,
        .skipped => .skipped,
        .partial => .failed,
    };
}

fn entryNeedsLazySpill(lazy_active: bool, e: *const Entry) bool {
    return prefix_policy.shouldSpillDirtyOnEvict(
        lazy_active,
        e.isDiskDirty(),
        e.checkout != null,
        types.diskTextLen(e.tokens.len, e.vision_key, e.media_start),
        kv_disk_cache.MIN_PERSIST_TOKENS,
    );
}

pub fn Ops(comptime HotPrefixCache: type, comptime restoreMoveEnabled: fn () bool) type {
    return struct {
        /// Issue #330: the longest retainable prefix length under `budget`, or
        /// null when nothing at or above the commit floor fits. With checkpoints
        /// (hybrid entry) the trim point must be a RESTORABLE position — a
        /// checkpoint's own `pos`, and its cost includes the checkpoints that survive the commit's
        /// shed. Plain attention restores at any length. `limit` caps the answer.
        pub fn trimLenForBudget(
            self: *const HotPrefixCache,
            budget: u64,
            limit: usize,
            row_bytes: u64,
            cps: ?[]const SSMCheckpoint,
        ) ?usize {
            if (cps) |list| {
                if (list.len > 0) {
                    // Arch gate: the ungated arm prices every lower checkpoint, as before.
                    if (self.cp_thin == .min_span) return trimLenBillingAllLower(budget, limit, row_bytes, list);
                    if (list.len > SHED_SIM_MAX) return trimLenBillingAllLower(budget, limit, row_bytes, list);
                    var pos_buf: [SHED_SIM_MAX]usize = undefined;
                    var byte_buf: [SHED_SIM_MAX]u64 = undefined;
                    for (list, 0..) |*cp, i| {
                        pos_buf[i] = cp.pos;
                        byte_buf[i] = ssmCheckpointBytes(cp);
                    }
                    return trimLenForBudgetPure(budget, limit, row_bytes, pos_buf[0..list.len], byte_buf[0..list.len], self.cp_thin, list);
                }
            }
            if (row_bytes == 0) return null;
            const fit: usize = @intCast(budget / row_bytes);
            const len = @min(fit, limit);
            if (len < MIN_CANCELLED_COMMIT_TOKENS) return null;
            return len;
        }

        /// Take the checkout: mark the entry as this slot's; `donateCheckout` releases the handles
        /// at the last moment before the slot's first write. Declines whenever another live slot still
        /// holds shared views of this entry (`live_shared_ids`), since donation requires sole ownership.
        /// Returns whether it was taken (the admission bill's input).
        pub fn checkoutIfEligible(self: *HotPrefixCache, idx: usize, shared: usize, slot_id: ?usize, live_shared_ids: []const u64) bool {
            const e = &self.entries.items[idx];
            if (!upFrontTakeEligible(self.ssd_first, slot_id != null, restoreMoveEnabled(), self.pending_disk != null, e.tokens.len, shared)) return false;
            // An unnumbered entry is a synchronous loan, never a source of donated buffers.
            if (e.id == 0 or std.mem.indexOfScalar(u64, live_shared_ids, e.id) != null) return false;
            beginCheckout(e, slot_id.?, .whole);
            log.info("  [hot-cache] checked out {d}-token entry to the slot (restore by move; the append donates in place)\n", .{e.tokens.len});
            return true;
        }

        /// Restore by move on demand: the admission pass found this slot's share does not fit (its first
        /// append copies the prefix). Takes, on the entry the slot just restored, the checkout
        /// `checkoutIfEligible` takes up front in SSD-first mode. Declines if any sibling slot still
        /// shares this entry's buffers (`live_shared_ids`) or if the entry's snapshot was replaced/trimmed.
        /// With `partial_ok` a partial share qualifies too, keeping only the shared prefix at donation (#109): the caller
        /// asks for it only once evicting the other entries left no room, since it drops what the entry held past the share.
        pub fn checkoutRestored(self: *HotPrefixCache, slot_id: usize, partial_ok: bool, live_shared_ids: []const u64) bool {
            const entry_id = self.last_restored_entry_id;
            if (entry_id == 0) return false;
            if (std.mem.indexOfScalar(u64, live_shared_ids, entry_id) != null) return false;
            if (!movable(restoreMoveEnabled(), self.pending_disk != null)) return false;
            for (self.entries.items) |*e| {
                if (e.id != entry_id) continue;
                if (e.checkout != null) return false;
                if (e.snapshot_gen != self.last_restored_snapshot_gen) return false;
                const shared = @min(self.last_restored_shared, e.tokens.len);
                const kind: Checkout.Kind = if (wholeTakeEligible(e.tokens.len, shared))
                    .whole
                else if (partial_ok and partialTakeEligible(e.tokens.len, shared, e.ring_cps != null))
                    .{ .partial = shared }
                else
                    return false;
                beginCheckout(e, slot_id, kind);
                log.info("  [hot-cache] checked out {d}-token entry to the slot (the share of {d} does not fit; the append donates in place)\n", .{ e.tokens.len, shared });
                return true;
            }
            return false;
        }

        /// Restore by move, the transfer: give up the entry's own handles so the slot is the sole
        /// owner and its first `writeAtOffset` donates in place. Called right before
        /// `Generator.initWithOptions`, after the admission pass that can still refuse: releasing at
        /// restore time threw away a 364k session for a request that never ran. Idempotent.
        pub fn donateCheckout(self: *HotPrefixCache, slot_id: usize) void {
            for (self.entries.items) |*e| {
                const c = if (e.checkout) |*taken| taken else continue;
                if (c.slot != slot_id or c.donated != null) continue;
                c.donated = snapshotBytes(&e.snapshot);
                e.snapshot.releaseHandles();
                // The slot restored its draft-side history already; nothing reads a checked-out record's copy.
                const draft = e.mtp_bytes;
                if (e.mtp) |*m| m.deinit();
                e.mtp = null;
                e.mtp_bytes = 0;
                e.kv_bytes -|= draft;
                self.current_kv_bytes -|= draft;
                switch (c.kind) {
                    .whole => {},
                    .partial => |keep| keepTakenPrefix(self, e, keep),
                }
            }
        }

        /// A partial takeover's record keeps only the prefix its prompt shares, and the checkpoints inside it: the rest
        /// describes a text the slot is overwriting. Where that cut fails the record stays whole, and the turn's commit
        /// lands beside it as a new entry until the slot's release drops the record.
        pub fn keepTakenPrefix(self: *HotPrefixCache, e: *Entry, keep: usize) void {
            if (keep >= e.tokens.len) return;
            const tokens = self.allocator.dupe(u32, e.tokens[0..keep]) catch return;
            if (e.ssm_checkpoints) |cps| {
                const had_err = mlx.errorPending();
                const kept = truncateCheckpointsCap(self.allocator, cps, e.ssm_checkpoints_cap, keep, types.arraysStream(self.arrays_on)) catch {
                    mlx.dropLatchedErrorUnless(had_err);
                    self.allocator.free(tokens);
                    // The slice may already have moved the QSA bank onto a kept checkpoint.
                    rebillCheckpoints(self, e, checkpointListBytes(cps));
                    return;
                };
                var kept_opt: ?[]SSMCheckpoint = kept;
                var kept_cap: usize = 0;
                leanPointsCapAlloc(self.allocator, self.lean_points, &kept_opt, &kept_cap);
                e.ssm_checkpoints = kept_opt;
                e.ssm_checkpoints_cap = kept_cap;
                rebillCheckpoints(self, e, if (kept_opt) |k| checkpointListBytes(k) else 0);
            }
            self.allocator.free(e.tokens);
            e.tokens = tokens;
            e.stampHead();
            e.tokens_hash = disk_format.hashTokens(tokens);
            if (e.media_start) |ms| if (ms >= keep) {
                e.media_start = null;
                e.vision_key = 0;
            };
        }

        /// Bytes this cache still bills that `slot_id` now owns (its donated checkout). Inference thread only.
        pub fn donatedBytes(self: *const HotPrefixCache, slot_id: usize) u64 {
            var total: u64 = 0;
            for (self.entries.items) |*e| {
                const c = e.checkout orelse continue;
                if (c.slot == slot_id) total += c.donated orelse 0;
            }
            return total;
        }

        /// End of a slot's life. Not donated: the entry never gave its handles up, hand it back
        /// unchanged. Donated: the bytes die with the slot, drop the record. Reaching here with a
        /// mark set means the slot ended without committing. Idempotent.
        pub fn releaseCheckout(self: *HotPrefixCache, slot_id: usize, reason: []const u8) void {
            _ = releaseCheckoutMoved(self, slot_id, reason);
        }

        /// Like `releaseCheckout`, returning whether any entry checked out by `slot_id` was returned or dropped.
        pub fn releaseCheckoutMoved(self: *HotPrefixCache, slot_id: usize, reason: []const u8) bool {
            var moved = false;
            var i: usize = self.entries.items.len;
            while (i > 0) {
                i -= 1;
                const e = &self.entries.items[i];
                const c = e.checkout orelse continue;
                if (c.slot != slot_id) continue;
                moved = true;
                const tokens_len = e.tokens.len;
                endCheckout(e);
                if (c.donated == null) {
                    // Nothing was handed over; only the mark is undone (no LRU bump for a request that never ran).
                    log.info("  [hot-cache] checked-out entry returned intact: {s} ({d} tokens; the append never ran)\n", .{ reason, tokens_len });
                    continue;
                }
                // The snapshot is already empty.
                evictAtNoSpill(self, i, "checked-out entry dropped");
                log.info("  [hot-cache] checked-out entry dropped: {s} ({d} tokens; its KV died with the slot)\n", .{ reason, tokens_len });
            }
            return moved;
        }

        /// Bills `e`'s checkpoints at `bytes`, moving its bill and the cache's by the change.
        pub fn rebillCheckpoints(self: *HotPrefixCache, e: *Entry, bytes: u64) void {
            e.kv_bytes = (e.kv_bytes -| e.ssm_bytes) + bytes;
            self.current_kv_bytes = (self.current_kv_bytes -| e.ssm_bytes) + bytes;
            e.ssm_bytes = bytes;
        }

        /// Upper bound on bytes `shedCheckpointsToFit` can reclaim from `e` (all ring checkpoints plus
        /// all SSM checkpoints except the newest sole survivor, which `shedCheckpointsToFit` never drops).
        pub fn sheddableCheckpointBytes(e: *const Entry) u64 {
            const ring_shed = ringCpsBytes(e.ring_cps);
            const ssm_shed: u64 = if (e.ssm_checkpoints) |cps| blk: {
                if (cps.len <= 1) break :blk 0;
                break :blk e.ssm_bytes -| ssmCheckpointBytes(&cps[cps.len - 1]);
            } else 0;
            return ring_shed +| ssm_shed;
        }

        pub fn retainNewEntry(self: *HotPrefixCache, entry: Entry) !bool {
            var incoming = entry;
            errdefer freeEntryOwnedState(self.allocator, &incoming);
            while (self.max_entries != unlimited_entries and self.entries.items.len >= self.max_entries) {
                if (!evictOneLruProgress(self, "count cap", incoming.cache_key)) break;
            }
            if (self.max_kv_bytes > 0) {
                while (self.entries.items.len > 0) {
                    const need = admissionExcessBytes(self.current_kv_bytes, incoming.kv_bytes, self.max_kv_bytes) orelse break;
                    if (!reclaimFromLru(self, "byte budget", incoming.cache_key, need)) break;
                }
            }
            if (self.max_entries != unlimited_entries and self.entries.items.len >= self.max_entries) return declineIncoming(self, &incoming, "count cap");
            if (incoming.ssm_checkpoints) |cps| {
                if (types.takeCpsIfQsaBankCap(self.allocator, self.qsa_history_required, cps, incoming.ssm_checkpoints_cap)) |kept| {
                    incoming.ssm_checkpoints = kept;
                } else {
                    incoming.kv_bytes -= incoming.ssm_bytes;
                    incoming.ssm_bytes = 0;
                    incoming.ssm_checkpoints = null;
                    incoming.ssm_checkpoints_cap = 0;
                }
            }
            // A trim is priced against the checkpoints that survive the shed, so shed before judging —
            // but skip destructive shedding (and avoid u64 addition overflow) when shedding `incoming`
            // cannot possibly bring the cache under budget, so `declineIncoming` lazy-spills intact checkpoints.
            if (self.max_kv_bytes > 0) {
                if (admissionExcessBytes(self.current_kv_bytes, incoming.kv_bytes, self.max_kv_bytes)) |excess| {
                    if (excess > sheddableCheckpointBytes(&incoming)) {
                        return declineIncoming(self, &incoming, "byte budget");
                    }
                }
            }
            const next_bytes, const overflow = @addWithOverflow(self.current_kv_bytes, incoming.kv_bytes);
            if (overflow != 0) return declineIncoming(self, &incoming, "byte budget");
            try self.entries.append(self.allocator, incoming);
            self.current_kv_bytes = next_bytes;
            if (self.max_kv_bytes > 0 and self.current_kv_bytes > self.max_kv_bytes) {
                shedCheckpointsToFit(self);
                if (self.current_kv_bytes > self.max_kv_bytes) {
                    var last = self.entries.pop().?;
                    self.current_kv_bytes -|= last.kv_bytes;
                    return declineIncoming(self, &last, "byte budget");
                }
            }
            return true;
        }

        pub fn declineIncoming(self: *HotPrefixCache, incoming: *Entry, cap: []const u8) bool {
            if (entryNeedsLazySpill(self.lazyDiskPersist(), incoming)) {
                if (self.disk) |*d| {
                    if (self.qsa_history_required) d.qsa_history_required = true;
                    d.last_store_id = null;
                    if (persistEntryToDisk(d, incoming, types.arraysStream(self.arrays_on), true) == .persisted) {
                        self.lazy_eviction_spills += 1;
                        if (d.last_store_id) |sid| {
                            self.disk_only_written_id = sid;
                            self.disk_only_written_seq = types.bumpCounter(&self.counter);
                        }
                    }
                }
            }
            freeEntryOwnedState(self.allocator, incoming);
            log.info("  [hot-cache] skipped incoming snapshot: {s} full; checked-out entries prevent eviction\n", .{cap});
            return false;
        }

        pub fn shedCheckpointsToFit(self: *HotPrefixCache) void {
            demoteProtectedOver(self.entries.items, self.max_kv_bytes);
            if (self.max_kv_bytes == 0 or self.current_kv_bytes <= self.max_kv_bytes) return;
            // Never mutate a checked-out entry (its slot owns its buffers/checkpoints); shed oldest idle entries first
            // so the hottest active conversations keep their fine-grained restore points under RAM pressure.
            var total_shed: usize = 0;
            while (self.current_kv_bytes > self.max_kv_bytes) {
                const bytes_before = self.current_kv_bytes;
                var victim_idx: ?usize = null;
                var victim_used: u64 = std.math.maxInt(u64);
                var victim_prot: bool = true;
                for (self.entries.items, 0..) |*e, i| {
                    if (e.checkout != null) continue;
                    const has_ring = e.ring_cps != null and e.ring_cps.?.len > 0;
                    const has_ssm = e.ssm_checkpoints != null and e.ssm_checkpoints.?.len > 1;
                    if (!has_ring and !has_ssm) continue;
                    const prot = e.protected;
                    const better = if (victim_idx == null)
                        true
                    else if (prot != victim_prot)
                        !prot
                    else
                        e.last_used < victim_used;
                    if (better) {
                        victim_prot = prot;
                        victim_used = e.last_used;
                        victim_idx = i;
                    }
                }
                const target = &self.entries.items[victim_idx orelse break];
                shedRingCheckpoints(self, target);
                if (target.ssm_checkpoints) |cps_in| {
                    var cps = cps_in;
                    var n = cps.len;
                    var shed: usize = 0;
                    while (n > 1 and self.current_kv_bytes > self.max_kv_bytes) {
                        const drop = trunk_mod.ssmCheckpointDropIndex(cps[0..n], self.cp_thin, null);
                        if (checkpointHasQsaPooled(&cps[drop])) {
                            if (drop > 0) {
                                const had_err = mlx.errorPending();
                                sliceQsaHistoryOntoCheckpoint(&cps[drop - 1], &cps[drop], cps[drop - 1].pos, types.arraysStream(self.arrays_on)) catch |err| {
                                    mlx.dropLatchedErrorUnless(had_err);
                                    log.warn("  [hot-cache] shed dropped the QSA indexer history: {s}\n", .{@errorName(err)});
                                };
                            }
                        }
                        cps[drop].deinit(self.allocator);
                        var k = drop;
                        while (k + 1 < n) : (k += 1) cps[k] = cps[k + 1];
                        // Zero the vacated slot so no live checkpoint alias can survive past `n - 1`.
                        cps[n - 1] = .{ .pos = 0, .layers = &.{} };
                        n -= 1;
                        shed += 1;
                        // What the kept checkpoints hold, the bank a slice moved onto the one below included.
                        rebillCheckpoints(self, target, checkpointListBytes(cps[0..n]));
                    }
                    if (shed > 0) {
                        disk_format.shrinkOwned(SSMCheckpoint, self.allocator, &cps, &target.ssm_checkpoints_cap, n);
                        target.ssm_checkpoints = if (cps.len > 0) cps else null;
                        if (target.ssm_checkpoints) |kept_in| {
                            if (types.takeCpsIfQsaBankCap(self.allocator, self.qsa_history_required, kept_in, target.ssm_checkpoints_cap)) |kept| {
                                target.ssm_checkpoints = kept;
                                n = kept.len;
                            } else {
                                const leftover = target.ssm_bytes;
                                target.ssm_checkpoints = null;
                                target.ssm_checkpoints_cap = 0;
                                target.ssm_bytes = 0;
                                target.kv_bytes -|= leftover;
                                self.current_kv_bytes -|= leftover;
                                n = 0;
                            }
                        }
                        total_shed += shed;
                    }
                }
                if (self.current_kv_bytes >= bytes_before) break;
            }
            if (total_shed > 0) {
                log.info("  [hot-cache] shed {d} checkpoints to fit the byte budget\n", .{total_shed});
            }
        }

        /// While the cache is over its budget, the way `thinRingCps` drops them.
        pub fn shedRingCheckpoints(self: *HotPrefixCache, e: *Entry) void {
            const cps = e.ring_cps orelse return;
            const over = self.current_kv_bytes -| self.max_kv_bytes;
            if (over == 0) return;
            const before_n = cps.len;
            const before = ringCpsBytes(cps);
            e.ring_cps = null;
            e.ring_cps = thinRingCps(self.allocator, cps, RING_CHECKPOINT_MAX, over) catch null;
            const freed = before - ringCpsBytes(e.ring_cps);
            e.kv_bytes -|= freed;
            self.current_kv_bytes -|= freed;
            const kept = if (e.ring_cps) |r| r.len else 0;
            log.info("  [hot-cache] shed {d} ring checkpoints to fit the byte budget ({d} kept)\n", .{ before_n - kept, kept });
        }

        /// Re-clamp the byte budget after the machine's residency changed (a model loaded
        /// or unloaded beside this one). Shrinking evicts LRU down to the new cap; 0 = uncapped.
        pub fn setBudget(self: *HotPrefixCache, max_kv_bytes: u64) void {
            if (max_kv_bytes == self.max_kv_bytes) return;
            if (max_kv_bytes >> 20 != self.max_kv_bytes >> 20)
                log.info("  [hot-cache] budget revised {d} -> {d} MB\n", .{ self.max_kv_bytes >> 20, max_kv_bytes >> 20 });
            const shrank = max_kv_bytes != 0 and (self.max_kv_bytes == 0 or max_kv_bytes < self.max_kv_bytes);
            self.max_kv_bytes = max_kv_bytes;
            demoteProtectedOver(self.entries.items, self.max_kv_bytes);
            if (!shrank) return;
            while (self.current_kv_bytes > max_kv_bytes and self.entries.items.len > 0) {
                if (!reclaimFromLru(self, "budget revised", null, self.current_kv_bytes - max_kv_bytes)) break;
            }
            shedCheckpointsToFit(self);
            types.logResident(self.current_kv_bytes, self.max_kv_bytes, self.entries.items.len, self.max_entries);
        }

        /// A shrink evicts now, not at the next retention; a live slot's checkout or restore keeps its entry until release.
        pub fn setMaxEntries(self: *HotPrefixCache, max_entries: u32) void {
            const protect: []const u64 = if (self.last_restored_entry_id != 0) &.{self.last_restored_entry_id} else &.{};
            setMaxEntriesProtecting(self, max_entries, protect);
        }

        pub fn setMaxEntriesProtecting(self: *HotPrefixCache, max_entries: u32, protect_ids: []const u64) void {
            self.max_entries = max_entries;
            if (max_entries == unlimited_entries or self.entries.items.len <= max_entries) return;
            while (self.entries.items.len > max_entries) {
                const idx = lruIndexExcludingIds(self, protect_ids, null) orelse break;
                evictForSpace(self, idx, "count cap revised");
            }
            types.logResident(self.current_kv_bytes, self.max_kv_bytes, self.entries.items.len, self.max_entries);
        }

        pub fn evictOneLru(self: *HotPrefixCache, reason: []const u8, incoming_key: ?u64) void {
            const idx = lruIndexExcluding(self, null, incoming_key) orelse return;
            evictForSpace(self, idx, reason);
        }

        /// Frees at least `need` bytes from the LRU victim: trimmed to the last restore point that leaves it
        /// small enough, else evicted whole. False when nothing was evictable (the budget loops' exit).
        pub fn reclaimFromLru(self: *HotPrefixCache, reason: []const u8, incoming_key: ?u64, need: u64) bool {
            return reclaimFromLruProtecting(self, reason, incoming_key, null, need);
        }

        /// `reclaimFromLru`, skipping the entry whose `last_used` equals `protect` (e.g. a just-replaced entry).
        pub fn reclaimFromLruProtecting(self: *HotPrefixCache, reason: []const u8, incoming_key: ?u64, protect: ?u64, need: u64) bool {
            const idx = lruIndexExcluding(self, protect, incoming_key) orelse return false;
            const before = self.current_kv_bytes;
            const why = trimVictim(self, idx, reason, need) orelse {
                if (self.current_kv_bytes < before) return true;
                var buf: [160]u8 = undefined;
                evictForSpace(self, idx, std.fmt.bufPrint(&buf, "{s}; trim freed no bytes", .{reason}) catch reason);
                return true;
            };
            var buf: [160]u8 = undefined;
            evictForSpace(self, idx, std.fmt.bufPrint(&buf, "{s}; not trimmed: {s}", .{ reason, why }) catch reason);
            return true;
        }

        /// Shrinks idle entry `idx` to a real copy of its prefix so that it frees `need` bytes, dropping its
        /// spec payloads. Null when trimmed; otherwise why not, with the entry untouched.
        pub fn trimVictim(self: *HotPrefixCache, idx: usize, reason: []const u8, need: u64) ?[]const u8 {
            const owned_wide = if (mlx.engine.isStream(types.arraysStream(self.arrays_on))) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            const e = &self.entries.items[idx];
            const old_snap_bytes = snapshotBytes(&e.snapshot);
            // Only an entry whose whole bill is rows, checkpoints and spec payloads is re-billed here.
            if (e.ring_cps != null or ringedBytes(&e.snapshot) > 0 or
                e.kv_bytes != old_snap_bytes + e.ssm_bytes + e.mtp_bytes) return "state this trim does not bill";
            if (need >= e.kv_bytes) return "needs more than the entry holds";
            const allow = e.kv_bytes - need;
            const row_bytes = snapshotRowBytes(&e.snapshot);
            if (row_bytes == 0) {
                if (old_snap_bytes == 0 and checkpointRowBytes(e.ssm_checkpoints) > 0) {
                    return trimRowHoldingVictim(self, idx, reason, allow);
                }
                return "no per-row price";
            }
            // A trim never keeps media rows, as the incoming candidate's does not.
            if (e.vision_key != 0 and e.media_start == null) return "media boundary unknown";
            const limit = @min(e.tokens.len -| 1, e.media_start orelse e.tokens.len);
            var tl: usize = undefined;
            if (e.ssm_checkpoints) |list| {
                if (list.len == 0) return "no restore point fits";
                if (self.qsa_history_required and !checkpointHasQsaPooled(&list[list.len - 1])) return "no QSA bank on the newest checkpoint";
                tl = victimTrimLen(allow, limit, row_bytes, list) orelse return "no restore point fits";
            } else {
                tl = @min(allow / row_bytes, limit);
                if (tl < MIN_TRIMMED_VICTIM_TOKENS) return "no prefix fits";
            }
            const stream = types.arraysStream(self.arrays_on);
            // Under lazy SSD persistence, spill the full untrimmed entry BEFORE `trimmedCopy` and
            // `truncateCheckpointsCap` mutate/free `e.ssm_checkpoints` (preventing UAF & checkpoint loss).
            if (entryNeedsLazySpill(self.lazyDiskPersist(), e)) {
                if (self.disk) |*d| {
                    if (self.qsa_history_required) d.qsa_history_required = true;
                    switch (persistEntryToDisk(d, e, stream, true)) {
                        .persisted => {
                            e.disk_sync.markClean(d.last_store_id);
                            self.lazy_eviction_spills += 1;
                        },
                        .skipped, .failed => {},
                    }
                }
            }
            const tokens = self.allocator.dupe(u32, e.tokens[0..tl]) catch return "token copy failed";
            const had_trim_err = mlx.errorPending();
            var snap = e.snapshot.trimmedCopy(tl, null, stream) catch {
                mlx.dropLatchedErrorUnless(had_trim_err);
                self.allocator.free(tokens);
                return "snapshot copy failed";
            };
            var new_cps: ?[]SSMCheckpoint = null;
            var new_cps_cap: usize = 0;
            if (e.ssm_checkpoints) |cps| {
                new_cps = truncateCheckpointsCap(self.allocator, cps, e.ssm_checkpoints_cap, tl, types.arraysStream(self.arrays_on)) catch |err| {
                    mlx.dropLatchedErrorUnless(had_trim_err);
                    self.allocator.free(tokens);
                    snap.deinit();
                    // The slice may already have moved the QSA bank onto a kept checkpoint.
                    rebillCheckpoints(self, e, checkpointListBytes(cps));
                    return @errorName(err);
                };
                leanPointsCapAlloc(self.allocator, self.lean_points, &new_cps, &new_cps_cap);
            }
            var ssm: u64 = 0;
            if (new_cps) |cps| for (cps) |*cp| {
                ssm += ssmCheckpointBytes(cp);
            };
            const old_len = e.tokens.len;
            const old_bytes = e.kv_bytes;
            const new_bytes = snapshotBytes(&snap) + ssm;
            self.allocator.free(e.tokens);
            e.tokens = tokens;
            e.stampHead();
            e.tokens_hash = disk_format.hashTokens(tokens);
            e.snapshot.deinit();
            e.snapshot = snap;
            e.snapshot_gen = types.bumpCounter(&self.counter);
            e.ssm_checkpoints = new_cps;
            e.ssm_checkpoints_cap = new_cps_cap;
            e.ssm_bytes = ssm;
            if (e.mtp) |*m| m.deinit();
            e.mtp = null;
            e.mtp_bytes = 0;
            if (e.media_start != null) {
                e.media_start = null;
                e.vision_key = 0;
            }
            e.disk_sync.dropRestoredPast(tl);
            e.kv_bytes = new_bytes;
            self.current_kv_bytes = (self.current_kv_bytes -| old_bytes) + new_bytes;
            log.info("  [hot-cache] trimmed idle entry ({s}; key={x}): {d} -> {d} tokens, freed {d:.2} MB\n", .{
                reason, e.cache_key, old_len, tl, @as(f64, @floatFromInt(old_bytes -| new_bytes)) / (1024.0 * 1024.0),
            });
            return null;
        }

        /// Trims a `points_hold_state` idle entry (e.g. Mistral-5) whose growing 2-D `uint8` attention rows
        /// live on its newest row-holding checkpoint rather than `e.snapshot.entries`.
        fn trimRowHoldingVictim(self: *HotPrefixCache, idx: usize, reason: []const u8, allow: u64) ?[]const u8 {
            const e = &self.entries.items[idx];
            const list = e.ssm_checkpoints orelse return "no restore point fits";
            var holder_idx: ?usize = null;
            var hi = list.len;
            while (hi > 0) {
                hi -= 1;
                if (!list[hi].isReleased() and !list[hi].lean and list[hi].layers.len > 0) {
                    holder_idx = hi;
                    break;
                }
            }
            const h_idx = holder_idx orelse return "no restore point fits";
            if (e.vision_key != 0 and e.media_start == null) return "media boundary unknown";
            const limit = @min(e.tokens.len -| 1, e.media_start orelse e.tokens.len);
            const keep_idx = pickRowHoldingVictimTrimIdx(allow, limit, list, h_idx) orelse return "no restore point fits";
            const tl = list[keep_idx].pos;
            const stream = types.arraysStream(self.arrays_on);
            if (entryNeedsLazySpill(self.lazyDiskPersist(), e)) {
                if (self.disk) |*d| {
                    if (self.qsa_history_required) d.qsa_history_required = true;
                    switch (persistEntryToDisk(d, e, stream, true)) {
                        .persisted => {
                            e.disk_sync.markClean(d.last_store_id);
                            self.lazy_eviction_spills += 1;
                        },
                        .skipped, .failed => {},
                    }
                }
            }
            const tokens = self.allocator.dupe(u32, e.tokens[0..tl]) catch return "token copy failed";
            const shrunk = self.allocator.dupe(SSMCheckpoint, list[0 .. keep_idx + 1]) catch {
                self.allocator.free(tokens);
                return "CheckpointListCopyFailed";
            };
            const had_trim_err = mlx.errorPending();
            if (shrunk[keep_idx].lean) {
                sliceRowHolderOntoLean(&shrunk[keep_idx], &list[h_idx], stream) catch {
                    mlx.dropLatchedErrorUnless(had_trim_err);
                    self.allocator.free(shrunk);
                    self.allocator.free(tokens);
                    return "checkpoint row slice failed";
                };
            }
            for (list[keep_idx + 1 ..]) |*cp| cp.deinit(self.allocator);
            const full = disk_format.fullSlice(SSMCheckpoint, list, e.ssm_checkpoints_cap);
            if (full.len > 0) self.allocator.free(full);

            const ssm = checkpointListBytes(shrunk);
            const old_len = e.tokens.len;
            const old_bytes = e.kv_bytes;
            self.allocator.free(e.tokens);
            e.tokens = tokens;
            e.snapshot.step = tl;
            e.stampHead();
            e.tokens_hash = disk_format.hashTokens(tokens);
            e.snapshot_gen = types.bumpCounter(&self.counter);
            e.ssm_checkpoints = shrunk;
            e.ssm_checkpoints_cap = 0;
            e.ssm_bytes = ssm;
            if (e.mtp) |*m| m.deinit();
            e.mtp = null;
            e.mtp_bytes = 0;
            if (e.media_start != null) {
                e.media_start = null;
                e.vision_key = 0;
            }
            e.disk_sync.dropRestoredPast(tl);
            e.kv_bytes = ssm;
            self.current_kv_bytes = (self.current_kv_bytes -| old_bytes) + ssm;
            log.info("  [hot-cache] trimmed idle entry ({s}; key={x}): {d} -> {d} tokens, freed {d:.2} MB\n", .{
                reason, e.cache_key, old_len, tl, @as(f64, @floatFromInt(old_bytes -| ssm)) / (1024.0 * 1024.0),
            });
            return null;
        }

        /// An entry dropped for room (a budget, the entry cap, a prefill): a tier-counter eviction, which an SSD-first spill is not.
        pub fn evictForSpace(self: *HotPrefixCache, idx: usize, reason: []const u8) void {
            cache_stats.shared().process.recordEviction(.hot, self.entries.items[idx].kv_bytes);
            evictAt(self, idx, reason);
        }

        /// Gives up idle sessions until `want` bytes went or none is left: in eviction order (`lruIndexExcludingIds`),
        /// skipping live-protected immutable `id`s (`protect_ids`), and evicting the session `prompt` shares the most
        /// restorable tokens with last (matching `has_tools`, `kv`, and `media_limits`). The bytes released.
        pub fn releaseSessions(
            self: *HotPrefixCache,
            want: u64,
            prompt: []const u32,
            has_tools: bool,
            media_limits: kv_disk_cache.MediaLimits,
            kv: ?kv_quant.KVQuantConfig,
            protect_ids: []const u64,
            reason: []const u8,
        ) u64 {
            _ = has_tools;
            var own_id: ?u64 = null;
            var reach: usize = 0;
            for (self.entries.items) |*e| {
                if (e.checkout != null) continue;
                if (kv) |k| if (!std.meta.eql(e.quant_config, k)) continue;
                if (e.id == 0 or std.mem.indexOfScalar(u64, protect_ids, e.id) != null) continue;
                const entry_start: ?u32 = if (e.media_start) |v| @intCast(@min(v, kv_disk_cache.MediaLimits.UNBOUNDED)) else null;
                const cap = media_limits.ceilingFor(e.vision_key, entry_start);
                if (cap == 0) continue;
                const max_shared = @min(cap, @min(e.tokens.len, prompt.len));
                const shared = prefix_policy.commonPrefixLen(e.tokens, prompt, max_shared);
                if (shared > reach) {
                    reach = shared;
                    own_id = e.id;
                }
            }
            var with_own_buf: [64]u64 = undefined;
            var with_own_heap: ?[]u64 = null;
            defer if (with_own_heap) |buf| self.allocator.free(buf);
            const pass1_protect: []const u64 = if (own_id) |oid| blk: {
                if (protect_ids.len < with_own_buf.len) {
                    @memcpy(with_own_buf[0..protect_ids.len], protect_ids);
                    with_own_buf[protect_ids.len] = oid;
                    break :blk with_own_buf[0 .. protect_ids.len + 1];
                }
                const buf = self.allocator.alloc(u64, protect_ids.len + 1) catch break :blk protect_ids;
                @memcpy(buf[0..protect_ids.len], protect_ids);
                buf[protect_ids.len] = oid;
                with_own_heap = buf;
                break :blk buf;
            } else protect_ids;
            var got: u64 = 0;
            for ([_][]const u64{ pass1_protect, protect_ids }) |protect| {
                while (got < want) {
                    const idx = lruIndexExcludingIds(self, protect, null) orelse break;
                    got +|= self.entries.items[idx].kv_bytes;
                    evictForSpace(self, idx, reason);
                }
                if (own_id == null) break;
            }
            return got;
        }

        /// False when nothing was evictable (every survivor is checked out) — the termination
        /// condition every budget loop needs, since `evictOneLru` is then a no-op.
        pub fn evictOneLruProgress(self: *HotPrefixCache, reason: []const u8, incoming_key: ?u64) bool {
            const before = self.entries.items.len;
            evictOneLru(self, reason, incoming_key);
            return self.entries.items.len != before;
        }

        pub fn dropLastRestored(self: *HotPrefixCache) bool {
            var dropped = false;
            if (self.last_restored_disk_id) |id| {
                self.last_restored_disk_id = null;
                self.last_restored_held = false;
                if (self.disk) |*d| {
                    if (d.poisonId(id, "QSA history check")) dropped = true;
                }
            }
            const entry_id = self.last_restored_entry_id;
            const snap_gen = self.last_restored_snapshot_gen;
            if (entry_id == 0) return dropped;
            self.last_restored_entry_id = 0;
            self.last_restored_snapshot_gen = 0;
            for (self.entries.items, 0..) |*e, i| {
                if (e.id != entry_id) continue;
                // Never evict an entry currently checked out by another slot or superseded by a newer snapshot.
                if (e.checkout != null or e.snapshot_gen != snap_gen) return dropped;
                evictAtNoSpill(self, i, "QSA history check");
                return true;
            }
            return dropped;
        }

        pub fn dropQsaGapEntry(slot_cache: ?*HotPrefixCache) bool {
            if (slot_cache) |hc| return hc.dropLastRestored();
            return false;
        }

        pub fn evictAt(self: *HotPrefixCache, lru_idx: usize, reason: []const u8) void {
            evictAtImpl(self, lru_idx, reason, true);
        }

        /// Evict without spilling to SSD (used for donated/empty, poisoned, error-recovery, or already-spilled entries).
        pub fn evictAtNoSpill(self: *HotPrefixCache, lru_idx: usize, reason: []const u8) void {
            evictAtImpl(self, lru_idx, reason, false);
        }

        fn evictAtImpl(self: *HotPrefixCache, lru_idx: usize, reason: []const u8, spill: bool) void {
            var evicted = self.entries.swapRemove(lru_idx);
            const tokens_len = evicted.tokens.len;
            const kv_mb = @as(f64, @floatFromInt(evicted.kv_bytes)) / (1024.0 * 1024.0);
            const had_ssm = evicted.ssm_checkpoints != null;
            const ssm_mb = @as(f64, @floatFromInt(evicted.ssm_bytes)) / (1024.0 * 1024.0);
            const key = evicted.cache_key;
            self.current_kv_bytes -|= evicted.kv_bytes;
            if (spill and entryNeedsLazySpill(self.lazyDiskPersist(), &evicted)) {
                if (self.disk) |*d| {
                    if (self.qsa_history_required) d.qsa_history_required = true;
                    if (persistEntryToDisk(d, &evicted, types.arraysStream(self.arrays_on), true) == .persisted) {
                        self.lazy_eviction_spills += 1;
                        log.info("  [hot-cache] lazy-spilled evicted entry to SSD ({s}; key={x}; {d} tokens)\n", .{ reason, key, tokens_len });
                    }
                }
            }
            freeEntryOwnedState(self.allocator, &evicted);
            if (had_ssm) {
                log.info("  [hot-cache] evicted LRU entry ({s}; key={x}; was {d} tokens, {d:.2} MB; ssm {d:.2} MB)\n", .{
                    reason, key, tokens_len, kv_mb, ssm_mb,
                });
            } else {
                log.info("  [hot-cache] evicted LRU entry ({s}; key={x}; was {d} tokens, {d:.2} MB)\n", .{
                    reason, key, tokens_len, kv_mb,
                });
            }
        }

        /// Evicts whole retained entries in SLRU order (`lruIndexExcludingIds`) until `tokens` are freed. `protect`
        /// names the entries a live slot uses and the candidate's own restore match; nothing else is protected.
        /// Returns the tokens freed.
        pub fn evictOldestForTokens(self: *HotPrefixCache, tokens: u64, protect: []const u64) u64 {
            return evictOldestForTokensImpl(self, tokens, protect, false);
        }

        /// Like `evictOldestForTokens`, but when running under `sch.queue_mu` (and outside `arch_handle.turnFor`),
        /// parks lazy-dirty victims in `self.deferred_evicts` instead of running GPU/disk spill under the lock.
        /// Caller drains them via `flushDeferredEvicts` once `queue_mu` is released inside `turnFor`.
        pub fn evictOldestForTokensDeferringSpill(self: *HotPrefixCache, tokens: u64, protect: []const u64) u64 {
            return evictOldestForTokensImpl(self, tokens, protect, true);
        }

        fn evictOldestForTokensImpl(self: *HotPrefixCache, tokens: u64, protect: []const u64, defer_spill: bool) u64 {
            var freed: u64 = 0;
            while (freed < tokens) {
                const i = lruIndexExcludingIds(self, protect, null) orelse break;
                const held: u64 = self.entries.items[i].tokens.len;
                if (defer_spill) {
                    cache_stats.shared().process.recordEviction(.hot, self.entries.items[i].kv_bytes);
                    var evicted = self.entries.swapRemove(i);
                    const tokens_len = evicted.tokens.len;
                    const kv_mb = @as(f64, @floatFromInt(evicted.kv_bytes)) / (1024.0 * 1024.0);
                    const had_ssm = evicted.ssm_checkpoints != null;
                    const ssm_mb = @as(f64, @floatFromInt(evicted.ssm_bytes)) / (1024.0 * 1024.0);
                    const key = evicted.cache_key;
                    self.current_kv_bytes -|= evicted.kv_bytes;
                    if (entryNeedsLazySpill(self.lazyDiskPersist(), &evicted)) {
                        self.deferred_evicts.pushBack(self.allocator, evicted) catch {
                            freeEntryOwnedState(self.allocator, &evicted);
                        };
                    } else {
                        freeEntryOwnedState(self.allocator, &evicted);
                    }
                    if (had_ssm) {
                        log.info("  [hot-cache] evicted LRU entry (max_kv_tokens; key={x}; was {d} tokens, {d:.2} MB; ssm {d:.2} MB)\n", .{
                            key, tokens_len, kv_mb, ssm_mb,
                        });
                    } else {
                        log.info("  [hot-cache] evicted LRU entry (max_kv_tokens; key={x}; was {d} tokens, {d:.2} MB)\n", .{
                            key, tokens_len, kv_mb,
                        });
                    }
                } else {
                    evictForSpace(self, i, "max_kv_tokens");
                }
                freed +|= held;
            }
            return freed;
        }

        /// Spill and free any lazy-dirty entries parked by `evictOldestForTokensDeferringSpill`.
        /// Must run outside `queue_mu` and inside the model's `arch_handle.turnFor`.
        pub fn flushDeferredEvicts(self: *HotPrefixCache, caller_stream: mlx.mlx_stream) void {
            if (self.deferred_evicts.len == 0) return;
            const s = self.arrays_on orelse caller_stream;
            const owned_wide = if (mlx.engine.isStream(s)) mlx.engine.widePhase() else null;
            defer if (owned_wide) |w| w.end();
            // LIFO: free all evicted entry handles before trimming buffers back to Metal.
            defer if (mlx.engine.isStream(s)) mlx.engine.trim();
            while (self.deferred_evicts.popFront()) |ev| {
                var evicted = ev;
                if (entryNeedsLazySpill(self.lazyDiskPersist(), &evicted)) {
                    if (self.disk) |*d| {
                        if (self.qsa_history_required) d.qsa_history_required = true;
                        if (persistEntryToDisk(d, &evicted, s, true) == .persisted) {
                            self.lazy_eviction_spills += 1;
                            log.info("  [hot-cache] lazy-spilled evicted entry to SSD (max_kv_tokens; key={x}; {d} tokens)\n", .{ evicted.cache_key, evicted.tokens.len });
                        }
                    }
                }
                freeEntryOwnedState(self.allocator, &evicted);
            }
        }

        pub fn evictLruToAdmit(
            self: *HotPrefixCache,
            seq_tokens: u64,
            ctx: ?*anyopaque,
            fits: *const fn (?*anyopaque) callconv(.c) bool,
            protect_restored: bool,
        ) EvictionReport {
            const protect: []const u64 = if (protect_restored and self.last_restored_entry_id != 0) &.{self.last_restored_entry_id} else &.{};
            return evictLruToAdmitProtecting(self, seq_tokens, ctx, fits, protect);
        }

        /// Evict least-recently-used entries until `fits()` says the request fits, skipping every entry whose
        /// immutable `id` appears in `protect_ids` (this request's own restored entry and all live siblings').
        pub fn evictLruToAdmitProtecting(
            self: *HotPrefixCache,
            seq_tokens: u64,
            ctx: ?*anyopaque,
            fits: *const fn (?*anyopaque) callconv(.c) bool,
            protect_ids: []const u64,
        ) EvictionReport {
            var report = EvictionReport{};
            // A command buffer in flight keeps its inputs' buffers until it completes: drain the
            // stream so `fits` and every live delta below read settled memory.
            _ = mlx.mlx_synchronize(types.arraysStream(self.arrays_on));
            while (!fits(ctx)) {
                const idx = lruIndexExcludingIds(self, protect_ids, null) orelse break;
                // Accounting bytes are what the entry was billed; live bytes are what the allocator got back.
                var live_before: usize = 0;
                _ = mlx.mlx_get_active_memory(&live_before);
                const acct_before = self.current_kv_bytes;
                evictForSpace(self, idx, "admitting a long prefill");
                var live_after: usize = 0;
                _ = mlx.mlx_get_active_memory(&live_after);
                const freed_live: u64 = @as(u64, live_before) -| @as(u64, live_after);
                report.entries += 1;
                report.bytes += freed_live;
                const acct_delta = acct_before -| self.current_kv_bytes;
                report.accounted_bytes += acct_delta;
                // Judge only entries big enough for the ratio to mean something.
                if (prefix_policy.evictionWasShared(acct_delta, freed_live)) {
                    report.shared_stop = true;
                    break;
                }
            }
            report.admitted = fits(ctx);
            if (report.entries > 0) {
                log.info("  [hot-cache] evicted {d} entries ({d} MB live, {d} MB billed) to admit a {d}-token prefill{s}\n", .{
                    report.entries,
                    report.bytes / (1024 * 1024),
                    report.accounted_bytes / (1024 * 1024),
                    seq_tokens,
                    if (report.shared_stop) " — stopped: the next entry is shared with a live request" else "",
                });
            }
            return report;
        }

        /// The SLRU victim: an over-share protected segment demotes its LRU members first (an entry
        /// that grew past the byte share included), then the probationary segment pays.
        pub fn lruIndexExcluding(self: *HotPrefixCache, protect: ?u64, incoming_key: ?u64) ?usize {
            demoteProtectedOver(self.entries.items, self.max_kv_bytes);
            return prefix_policy.lruIndexExcluding(Entry, self.entries.items, protect, incoming_key);
        }

        /// `lruIndexExcluding`, skipping every entry whose immutable `id` is in `protect_ids`.
        pub fn lruIndexExcludingIds(self: *HotPrefixCache, protect_ids: []const u64, incoming_key: ?u64) ?usize {
            demoteProtectedOver(self.entries.items, self.max_kv_bytes);
            return prefix_policy.lruIndexExcludingIds(Entry, self.entries.items, protect_ids, incoming_key);
        }

        /// A successful restore or in-place continuation is this entry's hit; it promotes into the
        /// protected segment when it fits the byte share, demoting an oversized segment if it does not.
        pub fn recordHit(self: *HotPrefixCache, idx: usize) void {
            noteHit(self.entries.items, idx, self.max_kv_bytes);
        }
    };
}
