//! Unified Muse-Glimmer-1.5 forward pass (ZERO duplicated loops between BF16 and Meta QAD INT4!).
//!
//! Uses `src/dense_linear.zig` for 100% of text projections (`projectShared` for 4-way QKVG and
//! 2-way MLP GateUp, `Linear.project` for `o_proj`/`down_proj`/`lm_head`, and `Linear.embedGather`
//! for raw `embed_tokens`). Exposes clean hooks for Wave 2B (`VisionInput`) and Wave 2C (`TapSpec`
//! + `skip_softcap`).
const std = @import("std");
const api = @import("../tensor/api.zig");
const dense_linear = @import("../dense_linear.zig");
const qad_int4 = @import("../qad_int4.zig");
const cfg = @import("glimmer_config.zig");
const types = @import("glimmer_types.zig");
const state = @import("glimmer_state.zig");
const weights_mod = @import("glimmer_weights.zig");
const attn = @import("glimmer_attn.zig");

pub const Arr = api.Arr;
pub const Config = cfg.Config;
pub const GlimmerWeights = weights_mod.GlimmerWeights;
pub const Request = state.Request;
pub const Group = state.Group;
pub const ForwardOpts = types.ForwardOpts;
pub const VisionInput = types.VisionInput;
pub const TapSpec = types.TapSpec;

/// Raw un-normed BF16 embedding gather (`[T, hidden]`) — preserves raw embeddings for DFlash-2!
pub fn embedRaw(s: api.Stream, w: *const GlimmerWeights, ids: []const u32) !Arr {
    if (ids.len == 0) return error.InvalidGlimmerInput;
    const ids_arr = try api.newData(ids.ptr, &.{@intCast(ids.len)}, .uint32);
    defer api.free(ids_arr);
    var raw: Arr = api.none;
    try w.embed_tokens.embedGather(s, ids_arr, &raw);
    return raw;
}

/// Text embeddings with weightless `embed_norm` (`eps = 1e-5`), or Wave 2B `VisionInput` override/splice.
pub fn embedNormed(s: api.Stream, c: *const Config, w: *const GlimmerWeights, ids: []const u32, vision: ?VisionInput) !Arr {
    if (vision) |vis| {
        if (vis.full_embeds.ctx != null) {
            const sh = api.getShape(vis.full_embeds);
            if (sh.len == 2) {
                if (sh[0] <= 0 or sh[1] <= 0 or std.math.cast(u32, sh[1]) != c.hidden_size) return error.InvalidGlimmerInput;
                return if (api.dtype(vis.full_embeds) == .bfloat16) api.retain(vis.full_embeds) else api.astype(vis.full_embeds, .bfloat16);
            }
            if (sh.len == 3 and sh[0] == 1) {
                if (sh[1] <= 0 or sh[2] <= 0 or std.math.cast(u32, sh[2]) != c.hidden_size) return error.InvalidGlimmerInput;
                const flat = try api.reshape(vis.full_embeds, &.{ sh[1], sh[2] });
                defer api.free(flat);
                return if (api.dtype(flat) == .bfloat16) api.retain(flat) else api.astype(flat, .bfloat16);
            }
            return error.InvalidGlimmerInput;
        }
    }
    const raw = try embedRaw(s, w, ids);
    defer api.free(raw);
    const normed = try attn.rmsnorm(raw, null, c.rms_norm_eps, .weightless);
    var normed_owned = true;
    errdefer if (normed_owned) api.free(normed);

    if (vision) |vis| {
        if (vis.patch_rows.ctx != null and vis.positions.len > 0) {
            const psh = api.getShape(vis.patch_rows);
            if (psh.len != 2 or psh[0] <= 0 or psh[1] <= 0 or @as(usize, @intCast(psh[0])) != vis.positions.len or std.math.cast(u32, psh[1]) != c.hidden_size) {
                return error.InvalidGlimmerInput;
            }
            const patches_bf = if (api.dtype(vis.patch_rows) == .bfloat16) try api.retain(vis.patch_rows) else try api.astype(vis.patch_rows, .bfloat16);
            defer api.free(patches_bf);
            const idx_host = try std.heap.c_allocator.alloc(u32, ids.len);
            defer std.heap.c_allocator.free(idx_host);
            for (0..ids.len) |i| idx_host[i] = @intCast(i);
            for (vis.positions, 0..) |pos_idx, pi| {
                if (pos_idx >= ids.len) return error.InvalidGlimmerInput;
                idx_host[pos_idx] = @intCast(ids.len + pi);
            }
            const both = try api.concat(&.{ normed, patches_bf }, 0);
            defer api.free(both);
            const take_idx = try api.newData(idx_host.ptr, &.{@intCast(ids.len)}, .uint32);
            defer api.free(take_idx);
            var o: @import("../tensor_ops.zig").Ops = .{ .s = s };
            defer o.deinit();
            const spliced = try o.result(try o.take(both, take_idx, 0));
            normed_owned = false;
            api.free(normed);
            return spliced;
        }
    }
    return normed;
}

/// Final standard RMSNorm (`w`, NOT `1+w`, `eps = 1e-5`) + `lm_head` (`N = 202,048`) + FP32 softcap.
pub fn lmHead(
    s: api.Stream,
    c: *const Config,
    w: *const GlimmerWeights,
    hidden: Arr,
    skip_softcap: bool,
) !Arr {
    const sh = api.getShape(hidden);
    if (sh.len != 2 or sh[0] <= 0 or @as(u32, @intCast(sh[1])) != c.hidden_size) return error.TensorShape;
    const h_bf = if (api.dtype(hidden) == .bfloat16) try api.retain(hidden) else try api.astype(hidden, .bfloat16);
    defer api.free(h_bf);

    const h_norm = try attn.rmsnorm(h_bf, w.norm, c.rms_norm_eps, .standard);
    defer api.free(h_norm);

    var sc: dense_linear.Scratch = .{ .act_mode = .hybrid, .out_dtype = .float32 };
    var raw_logits: Arr = api.none;
    try w.lm_head.project(s, h_norm, &raw_logits, &sc);
    if (skip_softcap) return raw_logits;
    if (c.final_logit_softcapping <= 0.0) {
        if (c.output_multiplier == 1.0) return raw_logits;
        defer api.free(raw_logits);
        const mult_arr = try api.newData(&c.output_multiplier, &.{}, .float32);
        defer api.free(mult_arr);
        return api.binary(.multiply, raw_logits, mult_arr);
    }
    defer api.free(raw_logits);
    return attn.softcap(raw_logits, c.output_multiplier, c.final_logit_softcapping);
}

fn buildGroupPositions(allocator: std.mem.Allocator, groups: []const Group, total_rows: usize) !Arr {
    var pos_stack: [types.max_batch]i32 = undefined;
    const pos_host = if (total_rows <= pos_stack.len) pos_stack[0..total_rows] else try allocator.alloc(i32, total_rows);
    defer if (total_rows > pos_stack.len) allocator.free(pos_host);
    var row_off: usize = 0;
    for (groups) |g| {
        const base = g.req.cache.pos;
        for (0..g.rows) |ti| {
            const p = std.math.add(usize, base, ti) catch return error.GlimmerContextExceeded;
            pos_host[row_off + ti] = std.math.cast(i32, p) orelse return error.GlimmerContextExceeded;
        }
        row_off += g.rows;
    }
    return api.newData(pos_host.ptr, &.{@intCast(total_rows)}, .int32);
}

fn buildTreePositions2T(base: usize, tree: types.TreeMeta) !Arr {
    var pos_buf: [types.dflash2_max_block * 2]i32 = undefined;
    const n: usize = tree.len;
    for (0..n) |i| {
        const rp = std.math.add(usize, base, tree.depth[i]) catch return error.GlimmerContextExceeded;
        const sp = std.math.add(usize, base, i) catch return error.GlimmerContextExceeded;
        pos_buf[i] = std.math.cast(i32, rp) orelse return error.GlimmerContextExceeded;
        pos_buf[n + i] = std.math.cast(i32, sp) orelse return error.GlimmerContextExceeded;
    }
    return api.newData(&pos_buf, &.{@intCast(n * 2)}, .int32);
}

fn allQadSameK(linears: []const dense_linear.Linear, expected_k: usize) bool {
    if (expected_k == 0 or expected_k % qad_int4.GROUP_SIZE != 0) return false;
    for (linears) |lin| {
        if (lin != .qad_int4 or lin.qad_int4.k != expected_k) return false;
    }
    return true;
}

/// Runs all 52 layers on a packed batch of 1..N requests (`groups`) whose concatenated normed
/// input embeddings are `h_in [total_rows, hidden]` BF16. Advances no `req.cache.pos` itself
/// (caller advances after writing all layers cleanly).
pub fn forwardGroupsRaw(
    allocator: std.mem.Allocator,
    s: api.Stream,
    c: *const Config,
    w: *const GlimmerWeights,
    groups: []const Group,
    h_in: Arr,
    taps: ?TapSpec,
) !Arr {
    return forwardGroupsRawTree(allocator, s, c, w, groups, h_in, taps, null);
}

/// Runs all 52 layers on `groups`, with optional single-request speculative tree attention mask (`tree`).
pub fn forwardGroupsRawTree(
    allocator: std.mem.Allocator,
    s: api.Stream,
    c: *const Config,
    w: *const GlimmerWeights,
    groups: []const Group,
    h_in: Arr,
    taps: ?TapSpec,
    tree: ?types.TreeMeta,
) !Arr {
    if (groups.len == 0) return error.InvalidGlimmerInput;
    if (tree) |tr| {
        try tr.validate();
        if (groups.len != 1 or groups[0].rows != tr.len) return error.InvalidGlimmerTree;
    }
    var total_rows: usize = 0;
    for (groups, 0..) |g, gi| {
        if (g.rows == 0) return error.InvalidGlimmerInput;
        for (groups[gi + 1 ..]) |other| {
            if (other.req == g.req) return error.InvalidGlimmerInput;
        }
        const end_pos = std.math.add(usize, g.req.cache.pos, g.rows) catch return error.GlimmerContextExceeded;
        if (end_pos > g.req.limit) return error.GlimmerContextExceeded;
        if (c.num_sliding_layers > 0 and g.req.cache.swa[0].ctx == null) return error.GlimmerContextExceeded;
        if (c.num_full_layers > 0 and (g.req.cache.global[0].ctx == null or end_pos > g.req.cache.capacity)) {
            return error.GlimmerContextExceeded;
        }
        total_rows = std.math.add(usize, total_rows, g.rows) catch return error.GlimmerContextExceeded;
    }
    const hsh = api.getShape(h_in);
    if (hsh.len != 2 or hsh[0] <= 0 or hsh[1] <= 0 or @as(usize, @intCast(hsh[0])) != total_rows or std.math.cast(u32, hsh[1]) != c.hidden_size) {
        return error.TensorShape;
    }

    if (taps) |tp| {
        if (tp.outputs.len < tp.layers.len) return error.InvalidGlimmerInput;
        @memset(tp.outputs[0..tp.layers.len], api.none);
    }
    errdefer if (taps) |tp| {
        for (tp.outputs[0..tp.layers.len]) |*a| {
            api.free(a.*);
            a.* = api.none;
        }
    };

    const positions = try buildGroupPositions(allocator, groups, total_rows);
    defer api.free(positions);

    const tree_positions_2t: Arr = if (tree) |tr| try buildTreePositions2T(groups[0].req.cache.pos, tr) else api.none;
    defer api.free(tree_positions_2t);

    // Pre-slice per-group position views once outside the 52-layer loop (avoids 52*N slice calls).
    var p_stack: [types.max_batch]Arr = undefined;
    var p_groups: []Arr = &.{};
    var made_p: usize = 0;
    defer {
        for (p_groups[0..made_p]) |a| api.free(a);
        if (groups.len > p_stack.len and p_groups.len > 0) allocator.free(p_groups);
    }
    if (groups.len > 1) {
        p_groups = if (groups.len <= p_stack.len) p_stack[0..groups.len] else try allocator.alloc(Arr, groups.len);
        var row_off: usize = 0;
        for (groups, 0..) |g, gi| {
            const row_end = row_off + g.rows;
            p_groups[gi] = try api.slice(positions, &.{@intCast(row_off)}, &.{@intCast(row_end)}, &.{1});
            made_p += 1;
            row_off = row_end;
        }
    }

    var h = if (api.dtype(h_in) == .bfloat16) try api.contiguous(h_in) else blk: {
        const h_bf = try api.astype(h_in, .bfloat16);
        defer api.free(h_bf);
        break :blk try api.contiguous(h_bf);
    };
    errdefer api.free(h);

    var sc: dense_linear.Scratch = .{ .act_mode = .hybrid, .out_dtype = .bfloat16 };
    var outs_stack: [types.max_batch]Arr = undefined;
    var all_swa_fit_slack = true;
    for (groups) |g| {
        const slack: usize = @max(@as(usize, g.req.spec.ring_cap) -| @as(usize, c.sliding_window), 1);
        const step_cap: usize = @min(slack, @max(@as(usize, g.req.spec.ring_cap), 1));
        if (g.rows > step_cap) {
            all_swa_fit_slack = false;
            break;
        }
    }

    const rows_c: c_int = std.math.cast(c_int, total_rows) orelse return error.GlimmerContextExceeded;
    const h_dim_c: c_int = std.math.cast(c_int, c.hidden_size) orelse return error.GlimmerContextExceeded;
    const x_shape = [_]c_int{ rows_c, h_dim_c };
    const use_w4a8_prefill = qad_int4.usesW4A8(sc.act_mode, rows_c);

    var x_in: Arr = try attn.rmsnorm(h, w.layers[0].input_layernorm, c.rms_norm_eps, .centered);
    errdefer api.free(x_in);
    var x_in_qa: ?qad_int4.QuantizedAct = null;
    errdefer if (x_in_qa) |*qa| qa.deinit();

    for (0..c.num_hidden_layers) |li| {
        const l = &w.layers[li];
        const is_swa = c.isSliding(li);
        const slot_idx: usize = c.layer_slot[li];
        const theta = c.layer_rope_theta[li];

        // Attention sublayer in its own scope so all Q/K/V/gate/rotated/attn/o_proj buffers
        // free immediately before the MLP sublayer allocates.
        var x_ff: Arr = api.none;
        errdefer api.free(x_ff);
        var x_ff_qa: ?qad_int4.QuantizedAct = null;
        errdefer if (x_ff_qa) |*qa| qa.deinit();
        {
            // 1. Pre-attention centered RMSNorm (already computed by layer 0 entry or previous layer's fused post-FF norm).
            defer {
                api.free(x_in);
                x_in = api.none;
                if (x_in_qa) |*qa| {
                    qa.deinit();
                    x_in_qa = null;
                }
            }

            // 2. 4-way shared Q/Gate/K/V projection (W4A8 activation quantization runs ONCE, fused into previous post-FF norm on prefill!).
            var qkvg = [_]Arr{ api.none, api.none, api.none, api.none };
            defer for (qkvg) |a| api.free(a);
            if (x_in_qa) |qa| {
                const projs = [_]dense_linear.Linear{ l.q_proj, l.gate_proj, l.k_proj, l.v_proj };
                for (projs, 0..) |proj, pi| {
                    qkvg[pi] = try qad_int4.matmulPreQuant(s, qa, &x_shape, proj.qad_int4, .bfloat16);
                }
            } else {
                try dense_linear.projectShared(s, x_in, &.{ l.q_proj, l.gate_proj, l.k_proj, l.v_proj }, &qkvg, &sc);
            }

            // 3+4+5. Fused QK-norm/RoPE/KV-write + Attention with fused `* sigmoid(gate)` epilogue.
            const attn_gated: Arr = if (groups.len == 1) blk: {
                const g = groups[0];
                const cache_arr = if (is_swa) g.req.cache.swa[slot_idx] else g.req.cache.global[slot_idx];
                const slack: usize = @max(@as(usize, g.req.spec.ring_cap) -| @as(usize, c.sliding_window), 1);
                const step_cap: usize = @min(slack, @max(@as(usize, g.req.spec.ring_cap), 1));
                if (tree) |tr| {
                    if (is_swa and g.rows > step_cap) return error.InvalidGlimmerTree;
                    // Single fused in-place QK-norm + tree-depth RoPE + contiguous-slot KV write across all 52 layers!
                    try attn.qknormRopeKvWriteInPlaceTree(
                        qkvg[0],
                        qkvg[2],
                        qkvg[3],
                        tree_positions_2t,
                        cache_arr,
                        c.rms_norm_eps,
                        c.qk_scale_factor,
                        theta,
                        is_swa,
                        if (is_swa) g.req.spec.ring_cap else 0,
                        if (is_swa) .bf16 else g.req.spec.kv_mode,
                    );
                    break :blk try attn.attentionGatedTree(
                        qkvg[0],
                        qkvg[1],
                        cache_arr,
                        g.req.cache.pos,
                        c.num_key_value_heads,
                        is_swa,
                        if (is_swa) c.sliding_window else 0,
                        if (is_swa) g.req.spec.ring_cap else 0,
                        if (is_swa) .bf16 else g.req.spec.kv_mode,
                        tr,
                    );
                }
                if (!is_swa or g.rows <= step_cap) {
                    try attn.qknormRopeKvWriteInPlace(
                        qkvg[0],
                        qkvg[2],
                        qkvg[3],
                        positions,
                        cache_arr,
                        c.rms_norm_eps,
                        c.qk_scale_factor,
                        theta,
                        is_swa,
                        if (is_swa) g.req.spec.ring_cap else 0,
                        if (is_swa) .bf16 else g.req.spec.kv_mode,
                    );
                    break :blk try attn.attentionGated(
                        qkvg[0],
                        qkvg[1],
                        cache_arr,
                        g.req.cache.pos,
                        c.num_key_value_heads,
                        is_swa,
                        if (is_swa) c.sliding_window else 0,
                        if (is_swa) g.req.spec.ring_cap else 0,
                        if (is_swa) .bf16 else g.req.spec.kv_mode,
                    );
                }
                const qk_rot = try attn.qknormRope(qkvg[0], qkvg[2], positions, c.rms_norm_eps, c.qk_scale_factor, theta);
                defer {
                    api.free(qk_rot[0]);
                    api.free(qk_rot[1]);
                }
                break :blk try attn.swaWriteAndAttentionGated(
                    allocator,
                    qk_rot[0],
                    qkvg[1],
                    qk_rot[1],
                    qkvg[3],
                    positions,
                    cache_arr,
                    g.req.cache.pos,
                    c.num_key_value_heads,
                    c.sliding_window,
                    g.req.spec.ring_cap,
                );
            } else blk: {
                if (!is_swa or all_swa_fit_slack) {
                    // Phase-batch fused QK-norm/RoPE/KV-write into one contiguous q_rot (zero k_rot!)
                    // ahead of all attention reads across every slot.
                    var q_slot: attn.QSlot = .{ .total_rows = total_rows };
                    errdefer api.free(q_slot.buf);
                    var w_off: usize = 0;
                    for (groups, 0..) |g, gi| {
                        const row_end = w_off + g.rows;
                        const q_in_g = try types.rows(qkvg[0], w_off, row_end);
                        defer api.free(q_in_g);
                        const k_in_g = try types.rows(qkvg[2], w_off, row_end);
                        defer api.free(k_in_g);
                        const v_in_g = try types.rows(qkvg[3], w_off, row_end);
                        defer api.free(v_in_g);
                        const cache_arr = if (is_swa) g.req.cache.swa[slot_idx] else g.req.cache.global[slot_idx];
                        try attn.qknormRopeKvWriteInto(
                            q_in_g,
                            k_in_g,
                            v_in_g,
                            p_groups[gi],
                            cache_arr,
                            c.rms_norm_eps,
                            c.qk_scale_factor,
                            theta,
                            is_swa,
                            if (is_swa) g.req.spec.ring_cap else 0,
                            if (is_swa) .bf16 else g.req.spec.kv_mode,
                            &q_slot,
                            w_off,
                        );
                        w_off = row_end;
                    }
                    const q_rot = q_slot.take();
                    defer api.free(q_rot);
                    // Write all gated slots directly into one contiguous [total_rows, H_q*128] tensor (zero concat!).
                    var out_slot: attn.OutSlot = .{ .total_rows = total_rows };
                    defer out_slot.deinit();
                    errdefer api.free(out_slot.buf);
                    var q_off: usize = 0;
                    for (groups) |g| {
                        const row_end = q_off + g.rows;
                        const q_g = try types.rows(q_rot, q_off, row_end);
                        defer api.free(q_g);
                        const gate_g = try types.rows(qkvg[1], q_off, row_end);
                        defer api.free(gate_g);
                        const cache_arr = if (is_swa) g.req.cache.swa[slot_idx] else g.req.cache.global[slot_idx];
                        try attn.attentionIntoGated(
                            q_g,
                            gate_g,
                            cache_arr,
                            g.req.cache.pos,
                            c.num_key_value_heads,
                            is_swa,
                            if (is_swa) c.sliding_window else 0,
                            if (is_swa) g.req.spec.ring_cap else 0,
                            if (is_swa) .bf16 else g.req.spec.kv_mode,
                            &out_slot,
                            q_off,
                        );
                        q_off = row_end;
                    }
                    break :blk out_slot.take();
                } else {
                    const qk_rot = try attn.qknormRope(qkvg[0], qkvg[2], positions, c.rms_norm_eps, c.qk_scale_factor, theta);
                    defer {
                        api.free(qk_rot[0]);
                        api.free(qk_rot[1]);
                    }
                    const outs = if (groups.len <= outs_stack.len) outs_stack[0..groups.len] else try allocator.alloc(Arr, groups.len);
                    var made: usize = 0;
                    defer {
                        for (outs[0..made]) |a| api.free(a);
                        if (groups.len > outs_stack.len) allocator.free(outs);
                    }
                    var row_off: usize = 0;
                    for (groups, 0..) |g, gi| {
                        const row_end = row_off + g.rows;
                        const q_g = try types.rows(qk_rot[0], row_off, row_end);
                        defer api.free(q_g);
                        const gate_g = try types.rows(qkvg[1], row_off, row_end);
                        defer api.free(gate_g);
                        const k_g = try types.rows(qk_rot[1], row_off, row_end);
                        defer api.free(k_g);
                        const v_g = try types.rows(qkvg[3], row_off, row_end);
                        defer api.free(v_g);
                        const cache_arr = g.req.cache.swa[slot_idx];
                        outs[gi] = try attn.swaWriteAndAttentionGated(
                            allocator,
                            q_g,
                            gate_g,
                            k_g,
                            v_g,
                            p_groups[gi],
                            cache_arr,
                            g.req.cache.pos,
                            c.num_key_value_heads,
                            c.sliding_window,
                            g.req.spec.ring_cap,
                        );
                        made += 1;
                        row_off = row_end;
                    }
                    break :blk try api.concat(outs, 0);
                }
            };
            defer api.free(attn_gated);

            var o_out: Arr = api.none;
            defer api.free(o_out);
            try l.o_proj.project(s, attn_gated, &o_out, &sc);

            // 6+7. Fused post-attention norm add (1+w, eps=1e-8) + pre-feedforward norm (1+w, eps=1e-5) [+ W4A8 quant on prefill].
            if (use_w4a8_prefill and allQadSameK(&.{ l.mlp_gate_proj, l.mlp_up_proj }, c.hidden_size)) {
                const post_q = try attn.postNormAddRmsnormQuantA8(h, o_out, l.post_attention_layernorm, l.pre_feedforward_layernorm, c.post_norm_eps, c.rms_norm_eps);
                api.free(h);
                h = post_q.res_out;
                x_ff_qa = post_q.qa;
            } else {
                const post_pair = try attn.postNormAddRmsnorm(h, o_out, l.post_attention_layernorm, l.pre_feedforward_layernorm, c.post_norm_eps, c.rms_norm_eps);
                api.free(h);
                h = post_pair[0];
                x_ff = post_pair[1];
            }
        }

        // MLP sublayer in its own scope.
        {
            defer {
                api.free(x_ff);
                x_ff = api.none;
                if (x_ff_qa) |*qa| {
                    qa.deinit();
                    x_ff_qa = null;
                }
            }

            // 8+9+10(prefill). Fused W4A8 Gate+Up -> SwiGLU+QuantA8 -> down_proj on prefill,
            // fused W4A16 Gate+Up+SwiGLU on decode/verify (M<=32), or generic shared fallback.
            var mlp_out: Arr = api.none;
            defer api.free(mlp_out);
            const fuse_swiglu_qa = use_w4a8_prefill and l.mlp_down_proj == .qad_int4 and l.mlp_down_proj.qad_int4.k % qad_int4.GROUP_SIZE == 0;
            if (x_ff_qa != null or fuse_swiglu_qa) {
                var gu = [_]Arr{ api.none, api.none };
                defer for (gu) |a| api.free(a);
                if (x_ff_qa) |qa| {
                    gu[0] = try qad_int4.matmulPreQuant(s, qa, &x_shape, l.mlp_gate_proj.qad_int4, .bfloat16);
                    gu[1] = try qad_int4.matmulPreQuant(s, qa, &x_shape, l.mlp_up_proj.qad_int4, .bfloat16);
                } else {
                    try dense_linear.projectShared(s, x_ff, &.{ l.mlp_gate_proj, l.mlp_up_proj }, &gu, &sc);
                }
                if (fuse_swiglu_qa) {
                    const dw = l.mlp_down_proj.qad_int4;
                    var mlp_qa = try attn.swigluQuantA8(gu[0], gu[1]);
                    defer mlp_qa.deinit();
                    api.free(gu[0]);
                    api.free(gu[1]);
                    gu = .{ api.none, api.none };
                    mlp_out = try qad_int4.matmulPreQuant(s, mlp_qa, &.{ rows_c, @intCast(dw.k) }, dw, .bfloat16);
                } else {
                    const mlp_act = try attn.swiglu(gu[0], gu[1]);
                    defer api.free(mlp_act);
                    try l.mlp_down_proj.project(s, mlp_act, &mlp_out, &sc);
                }
            } else {
                const mlp_act = if (try dense_linear.tryProjectSwiglu(s, x_ff, l.mlp_gate_proj, l.mlp_up_proj, &sc)) |fused|
                    fused
                else blk: {
                    var gu = [_]Arr{ api.none, api.none };
                    defer for (gu) |a| api.free(a);
                    try dense_linear.projectShared(s, x_ff, &.{ l.mlp_gate_proj, l.mlp_up_proj }, &gu, &sc);
                    break :blk try attn.swiglu(gu[0], gu[1]);
                };
                defer api.free(mlp_act);
                try l.mlp_down_proj.project(s, mlp_act, &mlp_out, &sc);
            }

            // 10 (+ next layer's 1 [+ W4A8 quant on prefill]). Fused post-feedforward norm add + next layer's input norm.
            if (li + 1 < c.num_hidden_layers) {
                const nl = &w.layers[li + 1];
                if (use_w4a8_prefill and allQadSameK(&.{ nl.q_proj, nl.gate_proj, nl.k_proj, nl.v_proj }, c.hidden_size)) {
                    const next_q = try attn.postNormAddRmsnormQuantA8(h, mlp_out, l.post_feedforward_layernorm, nl.input_layernorm, c.post_norm_eps, c.rms_norm_eps);
                    api.free(h);
                    h = next_q.res_out;
                    x_in_qa = next_q.qa;
                } else {
                    const next_pair = try attn.postNormAddRmsnorm(h, mlp_out, l.post_feedforward_layernorm, nl.input_layernorm, c.post_norm_eps, c.rms_norm_eps);
                    api.free(h);
                    h = next_pair[0];
                    x_in = next_pair[1];
                }
            } else {
                const h_next = try attn.postNormAdd(h, mlp_out, l.post_feedforward_layernorm, c.post_norm_eps);
                api.free(h);
                h = h_next;
            }
        }

        // 11. Optional DFlash-2 tap hook (e.g. layers [1, 13, 25, 37, 49]).
        if (taps) |tp| {
            for (tp.layers, 0..) |target_li, ti| {
                if (target_li == li) {
                    tp.outputs[ti] = try api.retain(h);
                }
            }
        }
    }

    return h;
}
