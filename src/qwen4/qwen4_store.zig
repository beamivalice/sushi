//! Pre-allocated fixed owners and in-place writes for Qwen4 Cooler static-bill execution.
//! All persistent recurrent/KV/QSA capacity buffers are allocated under `widePhase()` via `reserveFor`
//! so narrow and wide forwards write strictly into fixed slots or pre-sized `InPlace` buffers.
const mlx = @import("../mlx.zig");
const mlx_pages = @import("../mlx_pages.zig");
const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
const kv_cache = @import("../kv_cache.zig");
const ssm_cache = @import("../ssm_cache.zig");
const trunk_mod = @import("../trunk.zig");
const model_mod = @import("../model.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_qsa_state = @import("qwen4_qsa_state.zig");
const qwen4_qsa_select = @import("qwen4_qsa_select.zig");

const KVCache = kv_cache.KVCache;
const SSMCacheEntry = ssm_cache.SSMCacheEntry;
const Trunk = trunk_mod.Trunk;

fn ci(v: anytype) c_int {
    return @intCast(v);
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
    const qa = qwen4_qsa_state.qsaAccel(entry);
    // 1. Raw key ring [batch, QSA_RING_ROWS, idx_hd]
    const ring_shape_bad = if (qa.key_buf.array.ctx != null) blk: {
        const arr = qa.key_buf.array;
        const sh = mlx.getShape(arr);
        break :blk (mlx.engine.isStream(s) and !mlx.engine.isOurs(arr)) or mlx.mlx_array_dtype(arr) != .bfloat16 or sh.len != 3 or sh[0] != batch or sh[1] < ring_rows or sh[2] != idx_hd;
    } else true;
    var need_ring_sync = ring_shape_bad or (entry.aux_state.ctx != null and blk: {
        const ash = mlx.getShape(entry.aux_state);
        const keep: c_int = @min(ash[1], ring_rows);
        break :blk (mlx.engine.isStream(s) and !mlx.engine.isOurs(entry.aux_state)) or qa.key_rows != keep;
    });
    if (!need_ring_sync and qa.key_buf.array.ctx != null and mlx.engine.isStream(s) and mlx.engine.isOurs(qa.key_buf.array)) {
        if (!(try mlx.engine.soleWithView(qa.key_buf.array, entry.aux_state))) {
            need_ring_sync = true;
        }
    }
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
                errdefer if (updated.ctx != null) {
                    _ = mlx.mlx_array_free(updated);
                };
                const next = try new_ring.write(&updated, src_view, &.{ 0, 0, 0 }, &.{ batch, keep, idx_hd }, s);
                updated = .{ .ctx = null };
                new_ring.deinit();
                new_ring = next;
                new_view = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&new_view, new_ring.array, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ batch, keep, idx_hd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                keep_rows = keep;
            }
        }
        const had_old_ring = entry.aux_state.ctx != null or qa.key_buf.array.ctx != null;
        try mlx.check(mlx.mlx_array_eval(new_ring.array));
        if (new_view.ctx != null) try mlx.check(mlx.mlx_array_eval(new_view));
        if (entry.aux_state.ctx != null) _ = mlx.mlx_array_free(entry.aux_state);
        entry.aux_state = new_view;
        new_view = .{ .ctx = null };
        qa.key_rows = keep_rows;
        qa.key_buf.deinit();
        qa.key_buf = new_ring;
        new_ring = .none;
        if (had_old_ring) try mlx_pages.settleGrown(s);
    } else if (entry.aux_state.ctx == null) {
        qa.key_rows = 0;
    }
    _ = has_mtp;
    {
        var need_key_alt = if (qa.key_alt.array.ctx != null) blk: {
            const arr = qa.key_alt.array;
            const sh = mlx.getShape(arr);
            break :blk (mlx.engine.isStream(s) and !mlx.engine.isOurs(arr)) or mlx.mlx_array_dtype(arr) != .bfloat16 or sh.len != 3 or sh[0] != batch or sh[1] < ring_rows or sh[2] != idx_hd;
        } else true;
        if (!need_key_alt and qa.key_alt.array.ctx != null and mlx.engine.isStream(s) and mlx.engine.isOurs(qa.key_alt.array)) {
            if (!(try mlx.engine.sole(qa.key_alt.array))) {
                need_key_alt = true;
            }
        }
        if (need_key_alt) {
            const had_old_alt = qa.key_alt.array.ctx != null;
            qa.key_alt.deinit();
            if (had_old_alt) try mlx_pages.settleGrown(s);
            var alt = try mlx_pages.ringBuffer(&.{ batch, ring_rows, idx_hd }, .bfloat16, s);
            errdefer alt.deinit();
            try mlx.check(mlx.mlx_array_eval(alt.array));
            qa.key_alt = alt;
            alt = .none;
        }
    }

    // 2. Pooled block-key capacity [batch, blocks_cap, idx_hd]
    const hold = qwen4_qsa_state.qsaHold(entry) orelse kv_cache.Hold{ .reserve = reach, .end = reach };
    const h_per = hold.per(ratio);
    const nb_cur: usize = if (entry.qsa_pooled.ctx != null) @intCast(mlx.getShape(entry.qsa_pooled)[1]) else 0;
    const blocks_cap_u64 = KVCache.heldRows(0, @max(h_per.reserve, @max(h_per.end, nb_cur + 1)), h_per, &.{});
    const blocks_cap: c_int = @max(@as(c_int, @intCast(blocks_cap_u64)), 1);

    const cur_pooled_cap: c_int = if (qa.pooled_buf.array.ctx != null) blk: {
        const arr = qa.pooled_buf.array;
        const sh = mlx.getShape(arr);
        if ((mlx.engine.isStream(s) and !mlx.engine.isOurs(arr)) or mlx.mlx_array_dtype(arr) != .bfloat16 or sh.len != 3 or sh[0] != batch or sh[2] != idx_hd) break :blk 0;
        break :blk sh[1];
    } else 0;
    var need_pooled_sync = cur_pooled_cap < blocks_cap or (entry.qsa_pooled.ctx != null and nb_cur > 0 and ((mlx.engine.isStream(s) and !mlx.engine.isOurs(entry.qsa_pooled)) or qa.pooled_blocks != ci(nb_cur)));
    // Detach externally-shared `pooled_buf` (e.g. from a RAM prefix-cache snapshot) upfront under `widePhase()`,
    // so in-place appends always own a sole buffer without pre-allocating a second full-reach `pooled_alt`,
    // and without freeing live `entry.qsa_pooled` or zeroing `qa.pooled_blocks` before a replacement succeeds.
    if (!need_pooled_sync and qa.pooled_buf.array.ctx != null and mlx.engine.isStream(s) and mlx.engine.isOurs(qa.pooled_buf.array)) {
        if (!(try mlx.engine.soleWithView(qa.pooled_buf.array, entry.qsa_pooled))) {
            need_pooled_sync = true;
        }
    }
    if (qa.pooled_alt.array.ctx != null) {
        qa.pooled_alt.deinit();
        try mlx_pages.settleGrown(s);
    }
    if (need_pooled_sync) {
        const had_old_pooled = entry.qsa_pooled.ctx != null or qa.pooled_buf.array.ctx != null;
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
            errdefer if (updated.ctx != null) {
                _ = mlx.mlx_array_free(updated);
            };
            const next = try new_pooled.write(&updated, entry.qsa_pooled, &.{ 0, 0, 0 }, &.{ batch, ci(nb_cur), idx_hd }, s);
            updated = .{ .ctx = null };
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
        qa.pooled_blocks = keep_blocks;
        qa.pooled_buf.deinit();
        qa.pooled_buf = new_pooled;
        new_pooled = .none;
        if (had_old_pooled) try mlx_pages.settleGrown(s);
    } else if (entry.qsa_pooled.ctx == null) {
        qa.pooled_blocks = 0;
    }

    // 3. Score bank [batch, 1, idx_hd, blocks_cap] float32 (only when composed score arm runs)
    _ = cfg;
    if (!qwen4_qsa_select.qsaScoreFusedActiveFor(batch, idx_nh, idx_hd)) {
        const cur_score_cap: c_int = if (qa.score_buf.array.ctx != null) blk: {
            const arr = qa.score_buf.array;
            const sh = mlx.getShape(arr);
            if ((mlx.engine.isStream(s) and !mlx.engine.isOurs(arr)) or mlx.mlx_array_dtype(arr) != .float32 or sh.len != 4 or sh[0] != batch or sh[1] != 1 or sh[2] != idx_hd) break :blk 0;
            break :blk sh[3];
        } else 0;
        var need_score_sync = cur_score_cap < blocks_cap;
        if (!need_score_sync and qa.score_buf.array.ctx != null and mlx.engine.isStream(s) and mlx.engine.isOurs(qa.score_buf.array)) {
            if (!(try mlx.engine.soleWithView(qa.score_buf.array, qa.score_bank))) {
                need_score_sync = true;
            }
        }
        if (need_score_sync) {
            // Release old score buffer before allocating the replacement (rebuilt from `qsa_pooled`, never copied).
            const had_old_score = qa.score_bank.ctx != null or qa.score_buf.array.ctx != null;
            if (qa.score_bank.ctx != null) _ = mlx.mlx_array_free(qa.score_bank);
            qa.score_bank = .{ .ctx = null };
            qa.score_blocks = 0;
            qa.score_buf.deinit();
            if (had_old_score) try mlx_pages.settleGrown(s);
            var sb = try mlx_pages.inPlaceBuffer(&.{ batch, 1, idx_hd, blocks_cap }, .float32, s);
            errdefer sb.deinit();
            try mlx.check(mlx.mlx_array_eval(sb.array));
            qa.score_buf = sb;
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
    mtp_live: ?*qwen4_common.Qwen4MtpLive,
) !void {
    const owned = mlx.engine.widePhase();
    defer owned.end();
    defer if (mlx.engine.isStream(xfm.s)) mlx.engine.trim();

    const cfg = &xfm.config;
    const s = xfm.s;
    const target_reach = @max(reach, 1);
    const offload_rt = xfm.arch_state.qwen4.kv_offload;
    const offload_on = offload_rt != null;
    var prev_qsa_res: usize = cache.reserve_tokens;
    var prev_qsa_end: usize = cache.end_tokens;
    if (offload_on) {
        if (entries) |es| {
            for (es) |*e| {
                if (qwen4_qsa_state.qsaHold(e)) |h| {
                    prev_qsa_res = @max(prev_qsa_res, @as(usize, @intCast(h.reserve)));
                    prev_qsa_end = @max(prev_qsa_end, @as(usize, @intCast(h.end)));
                }
            }
        }
    }
    const qsa_res = @max(prev_qsa_res, target_reach);
    const qsa_end = @max(prev_qsa_end, target_reach);
    const dense_limit: usize = if (offload_on and cfg.indexer_budget > 0)
        @as(usize, cfg.indexer_budget) + @as(usize, @max(cfg.indexer_compress_ratio, 1))
    else
        0;
    const dense_cap: usize = if (dense_limit > 0) @min(qsa_end, dense_limit) else qsa_end;
    const cur_pos: usize = @max(cache.step, cache.kvLenForBatching());
    const need_dense_kv = dense_limit == 0 or cur_pos < dense_limit;
    if (offload_on) {
        cache.reserve_tokens = dense_cap;
        cache.bound(dense_cap);
        if (need_dense_kv) try cache.growToReservation(s);
    } else {
        cache.reserve_tokens = qsa_res;
        cache.bound(qsa_end);
        try cache.growToReservation(s);
    }

    const ml = xfm.moe_layers orelse return;
    const n_layers: usize = @min(@as(usize, cfg.num_hidden_layers), ml.len);
    const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
    const hd: c_int = @intCast(cfg.head_dim);

    const mtp_local_only = if (offload_rt) |rt| rt.mtp_layer_ord == null else false;
    if (entries) |es| {
        qwen4_qsa_state.reserveQsaHistoryWithHead(es, if (!mtp_local_only) (if (mtp_live) |mlv| mlv.entry else null) else null, .{
            .reserve = qsa_res,
            .end = qsa_end,
        });
    } else if (mtp_live) |mlv| {
        if (!mtp_local_only) {
            qwen4_qsa_state.reserveQsaHistory(mlv.entry[0..1], .{
                .reserve = qsa_res,
                .end = qsa_end,
            });
        }
    }
    if (offload_rt) |rt| if (rt.mtp_layer_ord != null) if (mtp_live) |mlv| {
        const mtp_key = xfm.arch_state.qwen4.mtpCacheKey(mlv.cache);
        rt.pairMtpKey(@intFromPtr(cache), mtp_key);
    };

    const dk: usize = cfg.linear_key_head_dim;
    const dv: usize = cfg.linear_value_head_dim;
    const hk: usize = cfg.linear_num_key_heads;
    const hv: usize = cfg.linear_num_value_heads;
    const kernel: usize = @max(cfg.linear_conv_kernel_dim, 1);
    const conv_dim: usize = dk * hk * 2 + dv * hv;
    const conv_elems: c_int = ci((kernel - 1) * conv_dim);
    const ssm_elems: c_int = ci(hv * dv * dk);
    const state_dtype = cfg.gdnStateDtype();
    const max_verify: usize = qwen4_gdn.maxSpecVerifyRowsFor(cfg);
    const spec_state_slots: usize = @intCast(qwen4_gdn.specStateSlotsFor(cfg));
    const has_mtp = xfm.arch_state.qwen4.mtp != null;
    const has_spec = has_mtp or cfg.dflash.loaded;

    const idx_hd: c_int = @intCast(cfg.indexer_head_dim);
    const idx_nh: c_int = @intCast(cfg.indexer_n_heads);
    const qsa_ratio: usize = @max(@as(usize, cfg.indexer_compress_ratio), 1);

    // Cooler-native looped reasoning (`T >= 2`): unpack any restored extra-pass snapshots (including
    // axis-0 stacked `[1 + E, ...]` QSA `aux_state`/`qsa_pooled`) BEFORE pass-0 `ensureQsaLayerFixed`
    // copies pass-0 history into batch-1 fixed buffers, and pre-allocate extra-pass GDN + QSA slots
    // (`&.{}` = 0 B when off).
    if (entries) |es| {
        if (xfm.arch_state.qwen4.loop) |lp| if (lp.isActive()) {
            const extra_passes = lp.extraPassCount();
            const cs: usize = @min(@as(usize, lp.meta.core_start), n_layers);
            const ce: usize = @min(@as(usize, lp.meta.core_end), n_layers);
            var first_qsa: ?usize = null;
            for (ml[0..n_layers], 0..) |*lw, li| {
                if (lw.attn == .full and first_qsa == null) first_qsa = li;
            }
            if (first_qsa) |fq| qwen4_qsa_state.clearLoopRollbackPeers(es, fq);
            for (cs..ce) |li| {
                const lw = &ml[li];
                switch (lw.attn) {
                    .full => |*fa| {
                        const le = try qwen4_qsa_state.ensureLoopLayerExtra(&es[li], xfm.allocator, extra_passes, cache.config);
                        try qwen4_qsa_state.unpackPendingLoopExtra(&es[li], s);
                        if (le.extra_kv) |*ekv| {
                            ekv.reserve_tokens = @max(ekv.reserve_tokens, qsa_res);
                            ekv.bound(@max(ekv.end_tokens, qsa_end));
                            try ekv.growToReservation(s);
                            for (0..extra_passes) |pi| {
                                try ekv.preallocateGlobalLayer(@intCast(pi), 1, kv_heads, hd, hd, .bfloat16, s);
                            }
                        }
                        if (fa.idx_qk_w.ctx != null and idx_hd > 0) {
                            qwen4_qsa_state.reserveQsaHistory(le.extra_ssm, .{
                                .reserve = qsa_res,
                                .end = qsa_end,
                            });
                            for (le.extra_ssm) |*xe| {
                                try ensureQsaLayerFixed(xe, 1, idx_hd, idx_nh, qsa_ratio, qsa_end, cfg, has_spec, s);
                            }
                        }
                    },
                    .linear => {
                        const le = try qwen4_qsa_state.ensureLoopLayerExtra(&es[li], xfm.allocator, extra_passes, null);
                        try qwen4_qsa_state.unpackPendingLoopExtra(&es[li], s);
                        for (le.extra_ssm) |*xe| {
                            if (xe.ssm_state.ctx != null and mlx.mlx_array_dtype(xe.ssm_state) != state_dtype) {
                                var cast = mlx.mlx_array_new();
                                errdefer _ = mlx.mlx_array_free(cast);
                                try mlx.check(mlx.mlx_astype(&cast, xe.ssm_state, state_dtype, s));
                                try mlx.check(mlx.mlx_array_eval(cast));
                                _ = mlx.mlx_array_free(xe.ssm_state);
                                xe.ssm_state = cast;
                            }
                            try fixed_ring.ensureSlice(&xe.conv_fixed, conv_elems, .bfloat16, s);
                            try fixed_ring.ensureSlice(&xe.ssm_fixed, ssm_elems, state_dtype, s);
                            if (has_spec) {
                                if (spec_state_slots > 0) {
                                    try fixed_ring.ensureCap(&xe.spec_state_fixed, ci(spec_state_slots) * ssm_elems, state_dtype, s);
                                } else {
                                    fixed_ring.freeOne(&xe.spec_state_fixed);
                                }
                                try fixed_ring.ensureCap(&xe.spec_conv_fixed, ci((kernel - 1 + max_verify) * conv_dim), .bfloat16, s);
                                if (lw.attn.linear.ab != .absent) {
                                    fixed_ring.freeOne(&xe.spec_a_fixed);
                                    try fixed_ring.ensureCap(&xe.spec_ab_fixed, ci(2 * max_verify * hv), .bfloat16, s);
                                    try fixed_ring.ensureCap(&xe.spec_b_fixed, ci(max_verify * hv), .bfloat16, s);
                                } else {
                                    fixed_ring.freeOne(&xe.spec_ab_fixed);
                                    try fixed_ring.ensureCap(&xe.spec_a_fixed, ci(max_verify * hv), .bfloat16, s);
                                    try fixed_ring.ensureCap(&xe.spec_b_fixed, ci(max_verify * hv), .bfloat16, s);
                                }
                            }
                        }
                    },
                }
            }
            if (first_qsa) |fq| {
                try qwen4_qsa_state.linkLoopRollbackPeers(es, xfm.allocator, fq, cs, ce);
            }
        };
    }

    for (ml[0..n_layers], 0..) |*lw, li| {
        switch (lw.attn) {
            .full => |*fa| {
                if (need_dense_kv) try cache.preallocateGlobalLayer(@intCast(li), 1, kv_heads, hd, hd, .bfloat16, s);
                if (entries) |es| if (fa.idx_qk_w.ctx != null and idx_hd > 0) {
                    try ensureQsaLayerFixed(&es[li], 1, idx_hd, idx_nh, qsa_ratio, qsa_end, cfg, has_spec, s);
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
                    try fixed_ring.ensureSlice(&e.conv_fixed, conv_elems, .bfloat16, s);
                    try fixed_ring.ensureSlice(&e.ssm_fixed, ssm_elems, state_dtype, s);
                    if (has_spec) {
                        if (spec_state_slots > 0) {
                            try fixed_ring.ensureCap(&e.spec_state_fixed, ci(spec_state_slots) * ssm_elems, state_dtype, s);
                        } else {
                            fixed_ring.freeOne(&e.spec_state_fixed);
                        }
                        try fixed_ring.ensureCap(&e.spec_conv_fixed, ci((kernel - 1 + max_verify) * conv_dim), .bfloat16, s);
                        if (lw.attn.linear.ab != .absent) {
                            fixed_ring.freeOne(&e.spec_a_fixed);
                            try fixed_ring.ensureCap(&e.spec_ab_fixed, ci(2 * max_verify * hv), .bfloat16, s);
                            try fixed_ring.ensureCap(&e.spec_b_fixed, ci(max_verify * hv), .bfloat16, s);
                        } else {
                            fixed_ring.freeOne(&e.spec_ab_fixed);
                            try fixed_ring.ensureCap(&e.spec_a_fixed, ci(max_verify * hv), .bfloat16, s);
                            try fixed_ring.ensureCap(&e.spec_b_fixed, ci(max_verify * hv), .bfloat16, s);
                        }
                    }
                    if (lw.ple != null) {
                        const ple_state_len = (cfg.ple_conv_kernel -| 1) * cfg.ngram_size;
                        const ple_width = cfg.hc_count * cfg.hidden_size;
                        const ple_elems: c_int = ci(ple_state_len * ple_width);
                        try fixed_ring.ensureSlice(&e.ple_fixed, ple_elems, .bfloat16, s);
                        if (has_spec) {
                            try fixed_ring.ensureCap(&e.spec_ple_fixed, ci((ple_state_len + max_verify) * ple_width), .bfloat16, s);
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

/// Ensures heap-allocated extra-pass GDN & QSA slots exist and any restored snapshots are unpacked
/// before a looped forward (safe under both planned static-bill and unplanned direct forwards).
pub fn ensureLoopExtra(xfm: *Trunk, cache: *KVCache, entries: ?[]SSMCacheEntry) !void {
    const lp = xfm.arch_state.qwen4.loop orelse return;
    if (!lp.isActive()) return;
    const es = entries orelse return;
    const ml = xfm.moe_layers orelse return;
    const n_layers: usize = @min(@as(usize, xfm.config.num_hidden_layers), ml.len);
    const cs: usize = @min(@as(usize, lp.meta.core_start), n_layers);
    const ce: usize = @min(@as(usize, lp.meta.core_end), n_layers);
    const extra_passes = lp.extraPassCount();
    // Fast path: already sized with no pending unpack -> 0 allocations, 0 GPU ops.
    var needs_work = false;
    for (cs..ce) |li| {
        const le = qwen4_qsa_state.loopExtraOf(&es[li]) orelse {
            needs_work = true;
            break;
        };
        if (le.extra_ssm.len != extra_passes or le.pending_a.ctx != null) {
            needs_work = true;
            break;
        }
        if (ml[li].attn == .full and (le.extra_kv == null or qwen4_qsa_state.entryHasStackedLoopQsa(&es[li], extra_passes))) {
            needs_work = true;
            break;
        }
    }
    if (!needs_work) {
        bindLoopExtraRows(ml, es, cs, ce, cache, xfm.arch_state.qwen4.kv_offload != null);
        return;
    }
    const owned = if (mlx.engine.isStream(xfm.s)) mlx.engine.widePhase() else null;
    defer if (owned) |w| w.end();
    var first_qsa: ?usize = null;
    for (ml[0..n_layers], 0..) |*lw, li| {
        if (lw.attn == .full and first_qsa == null) first_qsa = li;
    }
    if (first_qsa) |fq| qwen4_qsa_state.clearLoopRollbackPeers(es, fq);
    for (cs..ce) |li| {
        const kv_opt: ?trunk_mod.KVQuantConfig = if (ml[li].attn == .full) cache.config else null;
        _ = try qwen4_qsa_state.ensureLoopLayerExtra(&es[li], xfm.allocator, extra_passes, kv_opt);
        try qwen4_qsa_state.unpackPendingLoopExtra(&es[li], xfm.s);
    }
    bindLoopExtraRows(ml, es, cs, ce, cache, xfm.arch_state.qwen4.kv_offload != null);
    if (first_qsa) |fq| {
        try qwen4_qsa_state.linkLoopRollbackPeers(es, xfm.allocator, fq, cs, ce);
    }
}

/// Propagates `cache`'s bound row horizon (`reserve_tokens`, `end_tokens`) onto each core full-attention
/// layer's extra-pass KV cache and QSA history entries when running without recorded plans (e.g. `kld`).
fn bindLoopExtraRows(ml: anytype, es: []SSMCacheEntry, cs: usize, ce: usize, cache: *const KVCache, offload: bool) void {
    if (cache.end_tokens == 0) return;
    const dense: trunk_mod.Hold = .{ .reserve = cache.reserve_tokens, .end = cache.end_tokens };
    for (cs..ce) |li| {
        if (ml[li].attn != .full) continue;
        if (qwen4_qsa_state.loopExtraOf(&es[li])) |le| {
            const hold = if (offload) qwen4_qsa_state.qsaHold(&es[li]) orelse dense else dense;
            if (le.extra_kv) |*ekv| {
                ekv.reserve_tokens = @max(ekv.reserve_tokens, hold.reserve);
                ekv.bound(@max(ekv.end_tokens, hold.end));
            }
            qwen4_qsa_state.reserveQsaHistory(le.extra_ssm, hold);
        }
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
        try fixed_ring.ensureSlice(&e.conv_fixed, conv_elems, .bfloat16, s);
        try fixed_ring.ensureSlice(&e.ssm_fixed, ssm_elems, state_dtype, s);
        if (lw.ple != null) {
            const ple_state_len = (cfg.ple_conv_kernel -| 1) * cfg.ngram_size;
            const ple_width = cfg.hc_count * cfg.hidden_size;
            const ple_elems: c_int = ci(batch_n * ple_state_len * ple_width);
            try fixed_ring.ensureSlice(&e.ple_fixed, ple_elems, .bfloat16, s);
        }
    }
}

/// Pre-allocates the MTP head's KV layer (`num_hidden_layers`) and QSA capacity buffers up to `reach`.
pub fn reserveMtpLive(xfm: *Trunk, live: *qwen4_common.Qwen4MtpLive, reach: usize) !void {
    const owned = mlx.engine.widePhase();
    defer owned.end();
    defer if (mlx.engine.isStream(xfm.s)) mlx.engine.trim();

    const cfg = &xfm.config;
    const m = &(xfm.arch_state.qwen4.mtp orelse return);
    const target = @max(reach, 1);
    const offload_rt = xfm.arch_state.qwen4.kv_offload;
    const offload_on = offload_rt != null;
    const local_only = if (offload_rt) |rt| rt.mtp_layer_ord == null else false;
    const local_cap: usize = if (local_only)
        @max(if (cfg.indexer_budget > 0) @as(usize, cfg.indexer_budget) else @as(usize, 2048), live.cache.step)
    else
        @import("std").math.maxInt(usize);
    var prev_qsa_res: usize = live.cache.reserve_tokens;
    var prev_qsa_end: usize = live.cache.end_tokens;
    if (offload_on and !local_only) {
        if (qwen4_qsa_state.qsaHold(live.entry)) |h| {
            prev_qsa_res = @max(prev_qsa_res, @as(usize, @intCast(h.reserve)));
            prev_qsa_end = @max(prev_qsa_end, @as(usize, @intCast(h.end)));
        }
    }
    const qsa_res = @min(@max(prev_qsa_res, target), local_cap);
    const qsa_end = @min(@max(prev_qsa_end, target), local_cap);
    const dense_limit: usize = if (!local_only and offload_on and cfg.indexer_budget > 0)
        @as(usize, cfg.indexer_budget) + @as(usize, @max(cfg.indexer_compress_ratio, 1))
    else
        0;
    const dense_cap: usize = if (local_only)
        qsa_end
    else if (dense_limit > 0)
        @min(qsa_end, dense_limit)
    else
        qsa_end;
    const cur_pos: usize = @max(live.cache.step, live.cache.kvLenForBatching());
    const need_dense_kv = dense_limit == 0 or cur_pos < dense_limit;
    if (offload_on and !local_only) {
        live.cache.reserve_tokens = dense_cap;
        live.cache.bound(dense_cap);
    } else {
        live.cache.reserve_tokens = qsa_res;
        live.cache.bound(qsa_end);
    }
    if (need_dense_kv) {
        try live.cache.growToReservation(xfm.s);
        const kv_heads: c_int = @intCast(cfg.num_key_value_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        try live.cache.preallocateGlobalLayer(cfg.num_hidden_layers, 1, kv_heads, hd, hd, .bfloat16, xfm.s);
    }

    const idx_hd: c_int = @intCast(cfg.indexer_head_dim);
    const idx_nh: c_int = @intCast(cfg.indexer_n_heads);
    const qsa_ratio: usize = @max(@as(usize, cfg.indexer_compress_ratio), 1);
    qwen4_qsa_state.reserveQsaHistory(live.entry[0..1], .{
        .reserve = qsa_res,
        .end = qsa_end,
    });
    switch (m.layer.attn) {
        .full => |*fa| if (fa.idx_qk_w.ctx != null and idx_hd > 0) {
            try ensureQsaLayerFixed(live.entry, 1, idx_hd, idx_nh, qsa_ratio, qsa_end, cfg, true, xfm.s);
        },
        .linear => {},
    }
}

/// Returns true when persistent KV/QSA state is already reserved up to `end` tokens,
/// suitable for checking inside an active D97 arena execution. Under `--kv-offload`, dense KV
/// is capped at `indexer_budget + ratio` while QSA history holds the request's full reach.
pub fn hasReservationFor(xfm: *const Trunk, cache: *const KVCache, entries: ?[]const SSMCacheEntry, end: usize) bool {
    const dense_held = @min(cache.end_tokens, cache.reserve_tokens);
    if (xfm.arch_state.qwen4.kv_offload == null or xfm.config.indexer_budget == 0) {
        return end <= dense_held;
    }
    const dense_limit: usize = @as(usize, xfm.config.indexer_budget) + @as(usize, @max(xfm.config.indexer_compress_ratio, 1));
    const cur_pos: usize = @max(cache.step, cache.kvLenForBatching());
    if (cur_pos < dense_limit and dense_held < @min(end, dense_limit)) return false;
    const ml = xfm.moe_layers orelse return end <= dense_held;
    const es = entries orelse return end <= dense_held;
    const n_layers: usize = @min(@as(usize, xfm.config.num_hidden_layers), @min(ml.len, es.len));
    var found = false;
    for (ml[0..n_layers], 0..) |*lw, li| {
        switch (lw.attn) {
            .full => |*fa| if (fa.idx_qk_w.ctx != null and xfm.config.indexer_head_dim > 0) {
                const h = qwen4_qsa_state.qsaHold(&es[li]) orelse return false;
                if (end > h.end or end > h.reserve) return false;
                found = true;
            },
            .linear => {},
        }
    }
    return if (found) true else end <= dense_held;
}

test "qwen4_store: bindLoopExtraRows propagates cache horizon onto extra-pass KV and QSA entries" {
    const t = @import("std").testing;
    const MockAttn = enum { linear, full };
    const MockLayer = struct { attn: MockAttn };
    const ml = [_]MockLayer{ .{ .attn = .linear }, .{ .attn = .full } };

    var es = [_]SSMCacheEntry{
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
        .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false },
    };
    defer for (&es) |*e| qwen4_qsa_state.ssmFreeQsaState(e);

    const le = try qwen4_qsa_state.ensureLoopLayerExtra(&es[1], t.allocator, 2, trunk_mod.KVQuantConfig.dense);
    try t.expect(qwen4_qsa_state.qsaHold(&le.extra_ssm[0]) == null);
    try t.expect(qwen4_qsa_state.qsaHold(&le.extra_ssm[1]) == null);
    try t.expectEqual(@as(usize, 0), le.extra_kv.?.end_tokens);

    var cache = try KVCache.initWithConfig(t.allocator, 2, trunk_mod.KVQuantConfig.dense);
    defer cache.deinit();
    cache.reserve_tokens = 256;
    cache.bound(384);

    bindLoopExtraRows(&ml, &es, 0, 2, &cache, false);
    try t.expectEqual(@as(usize, 256), le.extra_kv.?.reserve_tokens);
    try t.expectEqual(@as(usize, 384), le.extra_kv.?.end_tokens);
    for (le.extra_ssm) |*xe| {
        const h = qwen4_qsa_state.qsaHold(xe) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(usize, 256), h.reserve);
        try t.expectEqual(@as(usize, 384), h.end);
    }

    // Horizon growth updates extra-pass KV and QSA holds in place.
    cache.reserve_tokens = 512;
    cache.bound(640);
    bindLoopExtraRows(&ml, &es, 0, 2, &cache, false);
    try t.expectEqual(@as(usize, 512), le.extra_kv.?.reserve_tokens);
    try t.expectEqual(@as(usize, 640), le.extra_kv.?.end_tokens);
    for (le.extra_ssm) |*xe| {
        const h = qwen4_qsa_state.qsaHold(xe) orelse return error.TestUnexpectedResult;
        try t.expectEqual(@as(usize, 512), h.reserve);
        try t.expectEqual(@as(usize, 640), h.end);
    }

    // Offloading caps only the trunk's dense staging, never the extra passes.
    qwen4_qsa_state.reserveQsaHistory(&es, .{ .reserve = 4096, .end = 8192 });
    bindLoopExtraRows(&ml, &es, 0, 2, &cache, true);
    try t.expectEqual(@as(usize, 8192), le.extra_kv.?.end_tokens);
    for (le.extra_ssm) |*xe| try t.expectEqual(@as(usize, 8192), qwen4_qsa_state.qsaHold(xe).?.end);
}
