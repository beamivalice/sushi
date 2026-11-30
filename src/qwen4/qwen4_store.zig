//! Pre-allocated fixed owners and in-place writes for Qwen4 Cooler static-bill execution.
//! All persistent recurrent/KV/QSA capacity buffers are allocated under `widePhase()` via `reserveFor`
//! so narrow and wide forwards write strictly into fixed slots or pre-sized `InPlace` buffers.
const mlx = @import("../mlx.zig");
const mlx_pages = @import("../mlx_pages.zig");
const kv_cache = @import("../kv_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const trunk_mod = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const mtp_mod = @import("../mtp.zig");
const qwen4_forward = @import("qwen4_forward.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");

const KVCache = kv_cache.KVCache;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const Trunk = trunk_mod.Trunk;

fn ci(v: anytype) c_int {
    return @intCast(v);
}

pub const writeFixed = ssm_cache.writeFixed;
pub const storeFixed = ssm_cache.storeFixed;
pub const pickSolePair = ssm_cache.pickSolePair;
pub const storeFixedPair = ssm_cache.storeFixedPair;

fn ensureRingPair(blocks: *[2]?mlx.mlx_array, turn_ptr: *u1, cap_elems: c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    for (blocks) |*slot| try ensureRingSlot(slot, cap_elems, dtype, s);
    _ = turn_ptr;
}

fn ensureRingSlot(slot: *?mlx.mlx_array, cap_elems: c_int, dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    if (cap_elems <= 0) return;
    if (slot.*) |b| {
        const sh = mlx.getShape(b);
        if (mlx.mlx_array_dtype(b) == dtype and sh.len == 2 and sh[1] == 1 and sh[0] >= cap_elems) return;
        _ = mlx.mlx_array_free(b);
        slot.* = null;
    }
    slot.* = (try mlx_pages.ringBuffer(&.{ cap_elems, 1 }, dtype, s)).array;
}

pub fn ensureQsaLayerFixed(
    entry: *SSMCacheEntry,
    batch: c_int,
    idx_hd: c_int,
    idx_nh: c_int,
    ratio: usize,
    reach: usize,
    cfg: *const model_mod.ModelConfig,
    has_mtp: bool,
    s: mlx.mlx_stream,
) !void {
    const ring_rows = trunk_mod.QSA_RING_ROWS;
    // 1. Raw key ring [batch, QSA_RING_ROWS, idx_hd]
    const ring_shape_bad = if (entry.qsa_key_buf.array.ctx != null) blk: {
        const arr = entry.qsa_key_buf.array;
        const sh = mlx.getShape(arr);
        break :blk mlx.mlx_array_dtype(arr) != .bfloat16 or sh.len != 3 or sh[0] != batch or sh[1] < ring_rows or sh[2] != idx_hd;
    } else true;
    const need_ring_sync = ring_shape_bad or (entry.aux_state.ctx != null and blk: {
        const ash = mlx.getShape(entry.aux_state);
        const keep: c_int = @min(ash[1], ring_rows);
        break :blk !mlx.engine.isOurs(entry.aux_state) or entry.qsa_key_rows != keep;
    });
    if (need_ring_sync) {
        var new_ring = try mlx_pages.ringBuffer(&.{ batch, ring_rows, idx_hd }, .bfloat16, s);
        errdefer new_ring.deinit();
        var new_view: mlx.mlx_array = .{ .ctx = null };
        errdefer if (new_view.ctx != null) {
            _ = mlx.mlx_array_free(new_view);
        };
        var keep_rows: c_int = 0;
        if (entry.aux_state.ctx != null) {
            const ash = mlx.getShape(entry.aux_state);
            const keep: c_int = @min(ash[1], ring_rows);
            if (keep > 0) {
                var tail = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(tail);
                var src_view = entry.aux_state;
                if (ash[1] > keep) {
                    try mlx.check(mlx.mlx_slice(&tail, entry.aux_state, &[_]c_int{ 0, ash[1] - keep, 0 }, 3, &[_]c_int{ ash[0], ash[1], ash[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                    src_view = tail;
                }
                var updated = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(updated);
                const next = try new_ring.write(&updated, src_view, &.{ 0, 0, 0 }, &.{ batch, keep, idx_hd }, s);
                new_ring.deinit();
                new_ring = next;
                new_view = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&new_view, new_ring.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, keep, idx_hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                keep_rows = keep;
            }
        }
        try mlx.check(mlx.mlx_array_eval(new_ring.array));
        if (new_view.ctx != null) try mlx.check(mlx.mlx_array_eval(new_view));
        if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
        entry.aux_state = new_view;
        new_view = .{ .ctx = null };
        entry.qsa_key_rows = keep_rows;
        entry.qsa_key_buf.deinit();
        entry.qsa_key_buf = new_ring;
        new_ring = .none;
    } else if (entry.aux_state.ctx == null) {
        entry.qsa_key_rows = 0;
    }
    _ = has_mtp;
    {
        const need_key_alt = if (entry.qsa_key_alt.array.ctx != null) blk: {
            const arr = entry.qsa_key_alt.array;
            const sh = mlx.getShape(arr);
            break :blk mlx.mlx_array_dtype(arr) != .bfloat16 or sh.len != 3 or sh[0] != batch or sh[1] < ring_rows or sh[2] != idx_hd;
        } else true;
        if (need_key_alt) {
            var alt = try mlx_pages.ringBuffer(&.{ batch, ring_rows, idx_hd }, .bfloat16, s);
            errdefer alt.deinit();
            try mlx.check(mlx.mlx_array_eval(alt.array));
            entry.qsa_key_alt.deinit();
            entry.qsa_key_alt = alt;
            alt = .none;
        }
    }

    // 2. Pooled block-key capacity [batch, blocks_cap, idx_hd]
    const hold = qwen4_qsa_state.qsaHold(entry) orelse kv_cache.Hold{ .reserve = reach, .end = reach };
    const h_per = hold.per(ratio);
    const nb_cur: usize = if (entry.qsa_pooled.ctx != null) @intCast(mlx.getShape(entry.qsa_pooled)[1]) else 0;
    const blocks_cap_u64 = KVCache.heldRows(0, @max(h_per.reserve, @max(h_per.end, nb_cur + 1)), h_per, &.{});
    const blocks_cap: c_int = @max(@as(c_int, @intCast(blocks_cap_u64)), 1);

    const cur_pooled_cap: c_int = if (entry.qsa_pooled_buf.array.ctx != null) blk: {
        const arr = entry.qsa_pooled_buf.array;
        const sh = mlx.getShape(arr);
        if (mlx.mlx_array_dtype(arr) != .bfloat16 or sh.len != 3 or sh[0] != batch or sh[2] != idx_hd) break :blk 0;
        break :blk sh[1];
    } else 0;
    var need_pooled_sync = cur_pooled_cap < blocks_cap or (entry.qsa_pooled.ctx != null and nb_cur > 0 and (!mlx.engine.isOurs(entry.qsa_pooled) or entry.qsa_pooled_blocks != ci(nb_cur)));
    // Detach externally-shared `qsa_pooled_buf` (e.g. from a RAM prefix-cache snapshot) upfront under `widePhase()`,
    // so in-place appends always own a sole buffer without pre-allocating a second full-reach `qsa_pooled_alt`.
    if (!need_pooled_sync and entry.qsa_pooled_buf.array.ctx != null and mlx.engine.isStream(s) and mlx.engine.isOurs(entry.qsa_pooled_buf.array)) {
        if (entry.qsa_pooled.ctx != null and nb_cur > 0) {
            _ = mlx.mlx_array_free(entry.qsa_pooled);
            entry.qsa_pooled = .{ .ctx = null };
            entry.qsa_pooled_blocks = 0;
            const is_sole = try mlx.engine.sole(entry.qsa_pooled_buf.array);
            var restored = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(restored);
            try mlx.check(mlx.mlx_slice(&restored, entry.qsa_pooled_buf.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, ci(nb_cur), idx_hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            entry.qsa_pooled = restored;
            entry.qsa_pooled_blocks = ci(nb_cur);
            if (!is_sole) need_pooled_sync = true;
        } else if (!(try mlx.engine.sole(entry.qsa_pooled_buf.array))) {
            need_pooled_sync = true;
        }
    }
    if (need_pooled_sync) {
        const target_pooled_cap = @max(cur_pooled_cap, blocks_cap);
        var new_pooled = try mlx_pages.inPlaceBuffer(&.{ batch, target_pooled_cap, idx_hd }, .bfloat16, s);
        errdefer new_pooled.deinit();
        var new_view: mlx.mlx_array = .{ .ctx = null };
        errdefer if (new_view.ctx != null) {
            _ = mlx.mlx_array_free(new_view);
        };
        var keep_blocks: c_int = 0;
        if (entry.qsa_pooled.ctx != null and nb_cur > 0) {
            var updated = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(updated);
            const next = try new_pooled.write(&updated, entry.qsa_pooled, &.{ 0, 0, 0 }, &.{ batch, ci(nb_cur), idx_hd }, s);
            new_pooled.deinit();
            new_pooled = next;
            new_view = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&new_view, new_pooled.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, ci(nb_cur), idx_hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            keep_blocks = ci(nb_cur);
        }
        try mlx.check(mlx.mlx_array_eval(new_pooled.array));
        if (new_view.ctx != null) try mlx.check(mlx.mlx_array_eval(new_view));
        if (entry.qsa_pooled.ctx != null) _ = mlx.mlx_array_free(entry.qsa_pooled);
        entry.qsa_pooled = new_view;
        new_view = .{ .ctx = null };
        entry.qsa_pooled_blocks = keep_blocks;
        entry.qsa_pooled_buf.deinit();
        entry.qsa_pooled_buf = new_pooled;
        new_pooled = .none;
    } else if (entry.qsa_pooled.ctx == null) {
        entry.qsa_pooled_blocks = 0;
    }
    if (entry.qsa_pooled_alt.array.ctx != null) entry.qsa_pooled_alt.deinit();

    // 3. Score bank [batch, 1, idx_hd, blocks_cap] float32 (only when composed score arm runs)
    _ = cfg;
    if (!qwen4_qsa_select.qsaScoreFusedActiveFor(batch, idx_nh, idx_hd)) {
        const cur_score_cap: c_int = if (entry.qsa_score_buf.array.ctx != null) blk: {
            const arr = entry.qsa_score_buf.array;
            const sh = mlx.getShape(arr);
            if (mlx.mlx_array_dtype(arr) != .float32 or sh.len != 4 or sh[0] != batch or sh[1] != 1 or sh[2] != idx_hd) break :blk 0;
            break :blk sh[3];
        } else 0;
        if (cur_score_cap < blocks_cap) {
            var sb = try mlx_pages.inPlaceBuffer(&.{ batch, 1, idx_hd, blocks_cap }, .float32, s);
            errdefer sb.deinit();
            try mlx.check(mlx.mlx_array_eval(sb.array));
            if (entry.qsa_score_bank.ctx != null) _ = mlx.mlx_array_free(entry.qsa_score_bank);
            entry.qsa_score_bank = .{ .ctx = null };
            entry.qsa_score_blocks = 0;
            entry.qsa_score_buf.deinit();
            entry.qsa_score_buf = sb;
            sb = .none;
        }
    }
}

/// Pre-allocates all persistent global KV, QSA, GDN, PLE, and spec-capture buffers up to `reach`
/// under `widePhase()`, so Cooler static-bill forwards write in-place with pool closed.
pub fn reserveFor(
    xfm: *Trunk,
    cache: *KVCache,
    entries: ?[]SSMCacheEntry,
    reach: usize,
    mtp_live: ?*qwen4_forward.Qwen4MtpLive,
) !void {
    const owned = mlx.engine.widePhase();
    defer owned.end();

    const cfg = &xfm.config;
    const s = xfm.s;
    const target_reach = @max(reach, 1);
    cache.reserve_tokens = @max(cache.reserve_tokens, target_reach);
    cache.bound(@max(cache.end_tokens, target_reach));
    try cache.growToReservation(s);

    const ml = xfm.moe_layers orelse return;
    const n_layers: usize = @min(@as(usize, cfg.num_hidden_layers), ml.len);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);

    if (entries) |es| {
        qwen4_qsa_state.reserveQsaHistoryWithHead(es, if (mtp_live) |mlv| mlv.entry else null, .{
            .reserve = cache.reserve_tokens,
            .end = cache.end_tokens,
        });
    } else if (mtp_live) |mlv| {
        qwen4_qsa_state.reserveQsaHistory(mlv.entry[0..1], .{
            .reserve = cache.reserve_tokens,
            .end = cache.end_tokens,
        });
    }

    const dk: usize = cfg.linear_key_head_dim;
    const dv: usize = cfg.linear_value_head_dim;
    const hk: usize = cfg.linear_num_key_heads;
    const hv: usize = cfg.linear_num_value_heads;
    const kernel: usize = @max(cfg.linear_conv_kernel_dim, 1);
    const conv_dim: usize = dk * hk * 2 + dv * hv;
    const conv_elems: c_int = ci((kernel - 1) * conv_dim);
    const ssm_elems: c_int = ci(hv * dv * dk);
    const state_dtype = cfg.gdnStateDtype();
    const max_verify: usize = @intCast(mtp_mod.MAX_DEPTH + 1);
    const spec_state_slots: usize = @intCast(qwen4_gdn.specStateSlotsFor(cfg));
    const has_mtp = xfm.arch_state.qwen4.mtp != null;

    const idx_hd: c_int = @intCast(cfg.indexer_head_dim);
    const idx_nh: c_int = @intCast(cfg.indexer_n_heads);
    const qsa_ratio: usize = @max(@as(usize, cfg.indexer_compress_ratio), 1);

    for (ml[0..n_layers], 0..) |*lw, li| {
        switch (lw.attn) {
            .full => |*fa| {
                try cache.preallocateGlobalLayer(@intCast(li), 1, kv_heads, hd, hd, .bfloat16, s);
                if (entries) |es| if (fa.idx_qk_w.ctx != null and idx_hd > 0) {
                    try ensureQsaLayerFixed(&es[li], 1, idx_hd, idx_nh, qsa_ratio, cache.end_tokens, cfg, has_mtp, s);
                };
            },
            .linear => {
                if (entries) |es| {
                    var e = &es[li];
                    if (e.ssm_state.ctx != null and mlx.mlx_array_dtype(e.ssm_state) != state_dtype) {
                        var cast = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(cast);
                        try mlx.check(mlx.mlx_astype(&cast, e.ssm_state, state_dtype, s));
                        try mlx.check(mlx.mlx_array_eval(cast));
                        _ = mlx.mlx_array_free(e.ssm_state);
                        e.ssm_state = cast;
                    }
                    try ensureRingPair(&e.conv_fixed, &e.conv_turn, conv_elems, .bfloat16, s);
                    try ensureRingPair(&e.ssm_fixed, &e.ssm_turn, ssm_elems, state_dtype, s);
                    if (has_mtp) {
                        if (spec_state_slots > 0) {
                            try ensureRingSlot(&e.spec_state_fixed, ci(spec_state_slots) * ssm_elems, state_dtype, s);
                        } else if (e.spec_state_fixed) |old| {
                            _ = mlx.mlx_array_free(old);
                            e.spec_state_fixed = null;
                        }
                        try ensureRingSlot(&e.spec_conv_fixed, ci((kernel - 1 + max_verify) * conv_dim), .bfloat16, s);
                        if (lw.attn.linear.ab != .absent) {
                            if (e.spec_a_fixed) |old| {
                                _ = mlx.mlx_array_free(old);
                                e.spec_a_fixed = null;
                            }
                            try ensureRingSlot(&e.spec_ab_fixed, ci(2 * max_verify * hv), .bfloat16, s);
                            try ensureRingSlot(&e.spec_b_fixed, ci(max_verify * hv), .bfloat16, s);
                        } else {
                            if (e.spec_ab_fixed) |old| {
                                _ = mlx.mlx_array_free(old);
                                e.spec_ab_fixed = null;
                            }
                            try ensureRingSlot(&e.spec_a_fixed, ci(max_verify * hv), .bfloat16, s);
                            try ensureRingSlot(&e.spec_b_fixed, ci(max_verify * hv), .bfloat16, s);
                        }
                    }
                    if (lw.ple != null) {
                        const ple_state_len = (cfg.ple_conv_kernel -| 1) * cfg.ngram_size;
                        const ple_width = cfg.hc_count * cfg.hidden_size;
                        const ple_elems: c_int = ci(ple_state_len * ple_width);
                        try ensureRingPair(&e.ple_fixed, &e.ple_turn, ple_elems, .bfloat16, s);
                        if (has_mtp) {
                            try ensureRingSlot(&e.spec_ple_fixed, ci((ple_state_len + max_verify) * ple_width), .bfloat16, s);
                        }
                    }
                }
            },
        }
    }

    if (mtp_live) |mlv| {
        try reserveMtpLive(xfm, mlv, target_reach);
    }
}

/// Pre-allocates `[batch_n]` ping-pong fixed ring pairs for a merged GDN/PLE group under `widePhase()`,
/// so padded batched decode writes updated group states in-place with pool closed.
pub fn reserveGroupFor(xfm: *Trunk, merged: []SSMCacheEntry, batch_n: usize) !void {
    const owned = mlx.engine.widePhase();
    defer owned.end();

    const ml = xfm.moe_layers orelse return;
    const cfg = &xfm.config;
    const s = xfm.s;
    const n_layers: usize = @min(@as(usize, cfg.num_hidden_layers), @min(ml.len, merged.len));
    const dk: usize = cfg.linear_key_head_dim;
    const dv: usize = cfg.linear_value_head_dim;
    const hk: usize = cfg.linear_num_key_heads;
    const hv: usize = cfg.linear_num_value_heads;
    const kernel: usize = @max(cfg.linear_conv_kernel_dim, 1);
    const conv_dim: usize = dk * hk * 2 + dv * hv;
    const conv_elems: c_int = ci(batch_n * (kernel - 1) * conv_dim);
    const ssm_elems: c_int = ci(batch_n * hv * dv * dk);
    const state_dtype = cfg.gdnStateDtype();

    for (ml[0..n_layers], 0..) |*lw, li| {
        if (lw.attn != .linear) continue;
        var e = &merged[li];
        try ensureRingPair(&e.conv_fixed, &e.conv_turn, conv_elems, .bfloat16, s);
        try ensureRingPair(&e.ssm_fixed, &e.ssm_turn, ssm_elems, state_dtype, s);
        if (lw.ple != null) {
            const ple_state_len = (cfg.ple_conv_kernel -| 1) * cfg.ngram_size;
            const ple_width = cfg.hc_count * cfg.hidden_size;
            const ple_elems: c_int = ci(batch_n * ple_state_len * ple_width);
            try ensureRingPair(&e.ple_fixed, &e.ple_turn, ple_elems, .bfloat16, s);
        }
    }
}

/// Pre-allocates the MTP head's KV layer (`num_hidden_layers`) and QSA capacity buffers up to `reach`.
pub fn reserveMtpLive(xfm: *Trunk, live: *qwen4_forward.Qwen4MtpLive, reach: usize) !void {
    const owned = mlx.engine.widePhase();
    defer owned.end();

    const cfg = &xfm.config;
    const m = &(xfm.arch_state.qwen4.mtp orelse return);
    const target = @max(reach, 1);
    live.cache.reserve_tokens = @max(live.cache.reserve_tokens, target);
    live.cache.bound(@max(live.cache.end_tokens, target));
    try live.cache.growToReservation(xfm.s);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);
    try live.cache.preallocateGlobalLayer(cfg.num_hidden_layers, 1, kv_heads, hd, hd, .bfloat16, xfm.s);

    const idx_hd: c_int = @intCast(cfg.indexer_head_dim);
    const idx_nh: c_int = @intCast(cfg.indexer_n_heads);
    const qsa_ratio: usize = @max(@as(usize, cfg.indexer_compress_ratio), 1);
    qwen4_qsa_state.reserveQsaHistory(live.entry[0..1], .{
        .reserve = live.cache.reserve_tokens,
        .end = live.cache.end_tokens,
    });
    switch (m.layer.attn) {
        .full => |*fa| if (fa.idx_qk_w.ctx != null and idx_hd > 0) {
            try ensureQsaLayerFixed(live.entry, 1, idx_hd, idx_nh, qsa_ratio, live.cache.end_tokens, cfg, true, xfm.s);
        },
        .linear => {},
    }
}
