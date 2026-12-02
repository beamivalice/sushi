//! Flash-Next (`qwen4_exp`) top-level forward coordinator: prefill, serial/batched decode,
//! and grouped verify rows over acyclic subsystem leaves (`qwen4_common`, `qwen4_attn_kernels`,
//! `qwen4_attn`, `qwen4_moe`, `qwen4_mtp`, `qwen4_hc`, `qwen4_gdn`, `qwen4_qsa*`).

const std = @import("std");
const builtin = @import("builtin");
const sushi_exl3 = @import("sushi_exl3");
const mlx = @import("../mlx.zig");
const trunk_mod = @import("../trunk.zig");
const trunk_ops = @import("../trunk_ops.zig");
const linear_mod = @import("../linear.zig");
const forward_diag = @import("../forward_diag.zig");
const arch_state_mod = @import("../arch/arch_state.zig");
const mtp_mod = @import("../mtp.zig");
const verify_moe = @import("../verify_moe.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const qwen4_common = @import("qwen4_common.zig");
const qwen4_attn = @import("qwen4_attn.zig");
const qwen4_moe = @import("qwen4_moe.zig");
const qwen4_config = @import("qwen4_config.zig");
const qwen4_gdn = @import("qwen4_gdn.zig");
const qwen4_hc = @import("qwen4_hc.zig");
const qwen4_ssm_group = @import("qwen4_ssm_group.zig");
const qwen4_plan = @import("qwen4_plan_exec.zig");
const qwen4_loop = @import("qwen4_loop.zig");
const qwen4_store = @import("qwen4_store.zig");

const Trunk = trunk_mod.Trunk;
const ForwardCtx = trunk_mod.ForwardCtx;
const HcPending = qwen4_hc.HcPending;
const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const SsmMergeKind = trunk_mod.SsmMergeKind;

const capturePrefillHidden = trunk_mod.capturePrefillHidden;
const capturePrefillHiddenLast = trunk_mod.capturePrefillHiddenLast;
const decodeProfileEnabled = trunk_mod.decodeProfileEnabled;
const decodeRowsProjection = trunk_mod.decodeRowsProjection;
const diagEnvOnCached = trunk_mod.diagEnvOnCached;
const layerCap = trunk_mod.layerCap;
const log = trunk_mod.log;
const materializedOwnedCopy = trunk_mod.materializedOwnedCopy;
const moeDumpBeginForward = trunk_mod.moeDumpBeginForward;
const moeDumpForwardDone = trunk_mod.moeDumpForwardDone;
const moeRouterFusedEnabled = trunk_mod.moeRouterFusedEnabled;
const sliceBatchRows = Trunk.sliceBatchRows;
const splitSpecCaptures = trunk_mod.splitSpecCaptures;
const ssmBindSlotRefs = qwen4_ssm_group.ssmBindSlotRefs;
const ssmBindTickState = qwen4_ssm_group.ssmBindTickState;
const ssmFreeMergedLayer = trunk_mod.ssmFreeMergedLayer;
const ssmFreeSpecCapture = trunk_mod.ssmFreeSpecCapture;
const ssmSplitAll = qwen4_ssm_group.ssmSplitAll;
const standinRef = trunk_mod.standinRef;

const Qwen4AttnProf = qwen4_common.Qwen4AttnProf;
const Qwen4FwdProf = qwen4_common.Qwen4FwdProf;
const Qwen4Trace = qwen4_common.Qwen4Trace;
const beginMropeChunk = qwen4_common.beginMropeChunk;
const endMropeChunk = qwen4_common.endMropeChunk;
const hcStreamMean = qwen4_common.hcStreamMean;
const qwen4Standin = qwen4_common.qwen4Standin;
const verifyLmHeadProjection = qwen4_common.verifyLmHeadProjection;

const attnDecodeRows = qwen4_attn.attnDecodeRows;
const attnVerifyRows = qwen4_attn.attnVerifyRows;
const gatedDeltaNet = qwen4_attn.gatedDeltaNet;
const gdnDecodeRows = qwen4_attn.gdnDecodeRows;
const gdnVerifyRows = qwen4_attn.gdnVerifyRows;
const qwen4AttnWith = qwen4_attn.qwen4AttnWith;

const DeferredQwenMoe = qwen4_moe.DeferredQwenMoe;
const StreamGdnUndo = qwen4_moe.StreamGdnUndo;
const forwardDenseMlpRows = qwen4_moe.forwardDenseMlpRows;
const streamedSuccessorSafe = qwen4_moe.streamedSuccessorSafe;
const verifyQwenMoe = qwen4_moe.verifyQwenMoe;

/// Plain decode rows of one forward, each byte-identical to its solo tick (`forwardQwen4DecodeRows`).
pub fn supportsBatchedQwen4Rows(self: *const Trunk) bool {
    return self.arch_state.qwen4.model != null and self.moe_layers != null and self.expert_stream == null and qwen4_config.supportsBatchedRows(&self.config);
}

pub fn qwen4VerifyRowsEligible(self: *Trunk, token_rows: []const mlx.mlx_array, ctxs: []const *ForwardCtx) bool {
    if (self.arch_state.qwen4.model == null or !mlx.streamIsGpu(self.s) or !moeRouterFusedEnabled() or
        token_rows.len < 2 or token_rows.len > 16 or token_rows.len != ctxs.len or
        self.config.hidden_size < 32 or self.config.num_experts_per_tok >= 32)
    {
        return false;
    }
    if (qwen4_common.qwen4_trace != null or diagEnvOnCached(&qwen4_common.qwen4_profile_fwd_env, "QWEN4_PROFILE_FWD")) return false;
    // The grouped verify reads resident expert banks; a streamed trunk has none.
    if (self.expert_stream != null) return false;
    const si = qwen4Standin();
    if (si.gdn or si.attn or si.mlp or si.gdn_recur or si.gdn_proj or si.attn_qsa or si.attn_sdpa or si.hc or si.moe_shared or si.moe_router or si.moe_gateup or si.moe_down) return false;
    for (self.moe_layers.?) |lw| switch (lw.mlp) {
        .moe => |*mw| if (mw.expert_bias != null) return false,
        else => return false,
    };
    var total_tokens: u64 = 0;
    for (token_rows, ctxs) |tokens, ctx| {
        const shape = mlx.getShape(tokens);
        if (shape.len != 2 or shape[0] != 1 or shape[1] < 1 or ctx.ssm_entries == null or ctx.arch_ctx.qwen4.mrope_pos != null or ctx.vision_embeddings != null or
            ctx.capture_hidden != null or ctx.capture_hidden_all != null or ctx.arch_ctx.qwen4.capture_stream_all != null or ctx.capture_layers != null or ctx.batch_slots != null)
        {
            return false;
        }
        total_tokens += @intCast(shape[1]);
    }
    if (self.config.num_experts == 0 or self.config.num_experts_per_tok == 0) return false;
    return (total_tokens * self.config.num_experts_per_tok) / self.config.num_experts < 4;
}

/// The state entry a verify visit uses: pass 0 reads the backbone's layer entry; extra passes read the loop block.
fn rowEntry(row: anytype, lp: anytype, looping: bool, pass: u32, layer_idx: usize) *SSMCacheEntry {
    if (!looping or pass == 0) return &row.entries[layer_idx];
    const core_len: usize = lp.core_end - lp.core_start;
    const base = row.entries.len - (lp.num_passes - 1) * core_len;
    return &row.entries[base + (pass - 1) * core_len + (layer_idx - lp.core_start)];
}

pub fn forwardQwen4VerifyRows(
    self: *Trunk,
    token_rows: []const mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    out_logits: []mlx.mlx_array,
    out_last: []mlx.mlx_array,
    out_all: []mlx.mlx_array,
) !void {
    if (self.arch_state.qwen4.plans != null) {
        for (token_rows, ctxs) |tokens, ctx| {
            const seq: usize = @intCast(mlx.getShape(tokens)[1]);
            try qwen4_store.reserveFor(self, ctx.cache, ctx.ssm_entries, @max(ctx.cache.end_tokens, ctx.moe_seq_offset.* + seq), null);
        }
    }
    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var generation = self.fwd_gen;
    var completed: usize = 0;
    errdefer for (0..completed) |i| {
        _ = mlx.mlx_array_free(out_logits[i]);
        _ = mlx.mlx_array_free(out_last[i]);
        _ = mlx.mlx_array_free(out_all[i]);
    };
    const op_start = mlx.op_count.load(.monotonic);
    {
        const previous_hc_prepared = qwen4_common.mtp_verify_hc_prepared_active;
        qwen4_common.mtp_verify_hc_prepared_active = true;
        defer qwen4_common.mtp_verify_hc_prepared_active = previous_hc_prepared;
        const cfg = &self.config;
        const layers = self.moe_layers.?;
        const hc: c_int = @intCast(cfg.hc_count);
        const Row = struct {
            ctx: *ForwardCtx,
            tokens: mlx.mlx_array,
            entries: []SSMCacheEntry,
            offset: usize,
            seq: c_int,
            generation: u64,
            h: mlx.mlx_array,
            /// The looped verify's anchors: the prelude's exit, pass 0's exit and the previous pass's exit.
            anchor: mlx.mlx_array = .{},
            s0: mlx.mlx_array = .{},
            prev: mlx.mlx_array = .{},
            pending: ?HcPending = null,
        };
        var rows: [MAX_BATCH_ROWS]Row = undefined;
        var initialized: usize = 0;
        defer for (rows[0..initialized]) |*row| {
            if (row.pending) |*pending| pending.deinit();
            if (row.h.ctx != null) _ = mlx.mlx_array_free(row.h);
            if (row.anchor.ctx != null) _ = mlx.mlx_array_free(row.anchor);
            if (row.s0.ctx != null) _ = mlx.mlx_array_free(row.s0);
            if (row.prev.ctx != null) _ = mlx.mlx_array_free(row.prev);
        };
        for (token_rows, ctxs, 0..) |tokens, ctx, i| {
            generation +%= 1;
            self.fwd_gen = generation;
            const seq = mlx.getShape(tokens)[1];
            const emb = try self.embedding(tokens);
            defer _ = mlx.mlx_array_free(emb);
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_tile(&h, emb, &.{ 1, 1, hc }, 3, self.s));
            errdefer _ = mlx.mlx_array_free(h);
            if (self.arch_state.qwen4.stream_f32 or diagEnvOnCached(&qwen4_common.qwen4_stream_f32_env, "QWEN4_STREAM_F32")) {
                var h32 = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&h32, h, .float32, self.s));
                _ = mlx.mlx_array_free(h);
                h = h32;
            }
            rows[i] = .{
                .ctx = ctx,
                .tokens = tokens,
                .entries = ctx.ssm_entries.?,
                .offset = ctx.moe_seq_offset.*,
                .seq = seq,
                .generation = generation,
                .h = h,
            };
            initialized += 1;
        }

        self.spec_capture_ssm = true;
        defer self.spec_capture_ssm = false;
        const loop = self.arch_state.qwen4.loop;
        const looping = loop != null and loop.?.num_passes >= 2 and cfg.loop_extra_layers > 0;
        const lp = if (looping) loop.? else undefined;
        const plan = qwen4_loop.Plan.build(if (looping) loop else null, layerCap(cfg.num_hidden_layers));
        for (0..plan.len) |vi| {
            const layer_idx: usize = plan.items[vi].layer;
            const pass: u32 = plan.items[vi].pass;
            self.loop_pass = pass;
            self.loop_layer = @intCast(layer_idx);
            self.loop_coda = pass == 0 and looping and layer_idx >= lp.core_end and layer_idx < lp.core_end + lp.coda_lora_layers;
            if (looping) for (rows[0..initialized]) |*row| {
                self.fwd_gen = row.generation;
                if (pass == 0 and layer_idx == lp.core_start) {
                    try qwen4_hc.hcFlush(self, &row.h, 1, row.seq, &row.pending);
                    _ = mlx.mlx_array_set(&row.anchor, row.h);
                }
                if (pass == 1 and layer_idx == lp.core_start) {
                    try qwen4_hc.hcFlush(self, &row.h, 1, row.seq, &row.pending);
                    _ = mlx.mlx_array_set(&row.s0, row.h);
                    _ = mlx.mlx_array_set(&row.prev, row.h);
                    const entered = try lp.applyWorkspaceEntry(self.s, pass, row.anchor, row.prev);
                    _ = mlx.mlx_array_free(row.h);
                    row.h = entered;
                    row.ctx.cache_layer_offset = cfg.num_hidden_layers - lp.core_start;
                }
                if (pass > 0) {
                    const mixed = try lp.applyMixer(self.s, pass, @intCast(layer_idx), row.h, row.prev);
                    if (mixed.ctx != row.h.ctx) {
                        _ = mlx.mlx_array_free(row.h);
                        row.h = mixed;
                    }
                }
                if (pass == 0 and layer_idx == lp.core_end) {
                    try qwen4_hc.hcFlush(self, &row.h, 1, row.seq, &row.pending);
                    _ = mlx.mlx_array_set(&row.prev, row.h);
                    if (lp.loop_cd_omega != 0) {
                        const ext = try lp.applyLoopCd(self.s, row.h, row.s0);
                        _ = mlx.mlx_array_free(row.h);
                        row.h = ext;
                    }
                    row.ctx.cache_layer_offset = 0;
                }
            };
            const layer = &layers[layer_idx];
            var group_projection = true;
            if (looping) group_projection = false;
            if (group_projection) {
                var total: c_int = 0;
                for (rows[0..initialized]) |row| {
                    group_projection = group_projection and row.seq >= 2 and row.seq <= 6;
                    total += row.seq;
                }
                group_projection = group_projection and total <= qwen4_common.joinedMaxRows(self.s);
            }
            var attn_reads: [MAX_BATCH_ROWS]qwen4_hc.HcRead = undefined;
            var attn_count: usize = 0;
            defer for (attn_reads[0..attn_count]) |*read| read.deinit();
            var attn_inputs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            var attn_entries: [MAX_BATCH_ROWS]*SSMCacheEntry = undefined;
            var generations: [MAX_BATCH_ROWS]u64 = undefined;
            for (rows[0..initialized], 0..) |*row, i| {
                self.fwd_gen = row.generation;
                if (layer.ple) |*pw| try qwen4_hc.addVerifyPle(self, row, pw, layer_idx, i);
            }
            const joined_attn = try qwen4_hc.hcReadVerifyRows(self, rows[0..initialized], &layer.hc_attn.?);
            defer if (joined_attn) |values| {
                for (values) |*value| if (value.mixed.ctx != null) value.deinit();
                self.allocator.free(values);
            };
            for (rows[0..initialized], 0..) |*row, i| {
                self.fwd_gen = row.generation;
                var read = if (joined_attn) |values| blk: {
                    const value = values[i];
                    values[i] = .{ .mixed = .{}, .inj = .{} };
                    break :blk value;
                } else try qwen4_hc.hcReadPending(self, &row.h, &layer.hc_attn.?, 1, row.seq, &row.pending);
                if (group_projection) {
                    attn_reads[i] = read;
                    attn_count += 1;
                    attn_inputs[i] = read.mixed;
                    attn_entries[i] = rowEntry(row, lp, looping, pass, layer_idx);
                    generations[i] = row.generation;
                } else {
                    defer read.deinit();
                    const attn = switch (layer.attn) {
                        .linear => |*la| try gatedDeltaNet(self, read.mixed, la, rowEntry(row, lp, looping, pass, layer_idx), layer_idx, 1, row.seq, true),
                        .full => |*fa| try qwen4AttnWith(self, row.ctx, read.mixed, fa, rowEntry(row, lp, looping, pass, layer_idx), @intCast(layer_idx), @intCast(row.offset), 0, 1, row.seq, true),
                    };
                    defer _ = mlx.mlx_array_free(attn);
                    try qwen4_hc.hcWriteOrDefer(self, &row.h, attn, read.inj, 1, row.seq, .{ .ctx = null }, &row.pending);
                }
            }
            if (group_projection) {
                const projected = switch (layer.attn) {
                    .linear => |*la| try gdnVerifyRows(self, attn_inputs[0..initialized], attn_entries[0..initialized], generations[0..initialized], layer_idx, la),
                    .full => |*fa| try attnVerifyRows(self, attn_inputs[0..initialized], attn_entries[0..initialized], ctxs, generations[0..initialized], layer_idx, fa),
                };
                defer if (projected) |values| {
                    for (values) |value| _ = mlx.mlx_array_free(value);
                    self.allocator.free(values);
                };
                for (rows[0..initialized], attn_reads[0..initialized], 0..) |*row, read, i| {
                    self.fwd_gen = row.generation;
                    const attn = if (projected) |values| try standinRef(values[i]) else switch (layer.attn) {
                        .linear => |*la| try gatedDeltaNet(self, read.mixed, la, rowEntry(row, lp, looping, pass, layer_idx), layer_idx, 1, row.seq, true),
                        .full => |*fa| try qwen4AttnWith(self, row.ctx, read.mixed, fa, rowEntry(row, lp, looping, pass, layer_idx), @intCast(layer_idx), @intCast(row.offset), 0, 1, row.seq, true),
                    };
                    defer _ = mlx.mlx_array_free(attn);
                    try qwen4_hc.hcWriteOrDefer(self, &row.h, attn, read.inj, 1, row.seq, .{ .ctx = null }, &row.pending);
                }
            }

            var reads: [MAX_BATCH_ROWS]qwen4_hc.HcRead = undefined;
            var read_count: usize = 0;
            defer for (reads[0..read_count]) |*read| read.deinit();
            var inputs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            const joined_mlp = try qwen4_hc.hcReadVerifyRows(self, rows[0..initialized], &layer.hc_mlp.?);
            defer if (joined_mlp) |values| {
                for (values) |*value| if (value.mixed.ctx != null) value.deinit();
                self.allocator.free(values);
            };
            for (rows[0..initialized], 0..) |*row, i| {
                self.fwd_gen = row.generation;
                reads[i] = if (joined_mlp) |values| blk: {
                    const value = values[i];
                    values[i] = .{ .mixed = .{}, .inj = .{} };
                    break :blk value;
                } else try qwen4_hc.hcReadPending(self, &row.h, &layer.hc_mlp.?, 1, row.seq, &row.pending);
                read_count += 1;
                inputs[i] = reads[i].mixed;
            }
            const mw = switch (layer.mlp) {
                .moe => |*weights| weights,
                else => unreachable,
            };
            if (looping) {
                // The adapter's router/shared-expert LoRA is per row and per pass; the grouped verify kernel runs the base
                // pass only, so looped rows take the single-row MLP.
                for (rows[0..initialized], reads[0..initialized]) |*row, read| {
                    self.fwd_gen = row.generation;
                    const value = try self.moeMLP(read.mixed, mw);
                    defer _ = mlx.mlx_array_free(value);
                    try qwen4_hc.hcWriteOrDefer(self, &row.h, value, read.inj, 1, row.seq, .{ .ctx = null }, &row.pending);
                }
            } else {
                const mlp = try self.moeVerifyRows(inputs[0..initialized], mw);
                defer {
                    for (mlp) |value| _ = mlx.mlx_array_free(value);
                    self.allocator.free(mlp);
                }
                for (rows[0..initialized], mlp, reads[0..initialized]) |*row, value, read| {
                    self.fwd_gen = row.generation;
                    try qwen4_hc.hcWriteOrDefer(self, &row.h, value, read.inj, 1, row.seq, .{ .ctx = null }, &row.pending);
                }
            }
        }

        for (rows[0..initialized]) |*row| row.ctx.cache_layer_offset = 0;
        self.loop_pass = 0;
        self.loop_coda = false;
        var join_lmhead = true;
        var lmhead_total: c_int = 0;
        var lmhead_widths: [MAX_BATCH_ROWS]c_int = undefined;
        if (join_lmhead) {
            for (rows[0..initialized], 0..) |row, i| {
                join_lmhead = join_lmhead and !row.ctx.skip_lm_head and row.seq >= 2 and row.seq <= 6;
                lmhead_widths[i] = row.seq;
                lmhead_total += row.seq;
            }
            join_lmhead = join_lmhead and lmhead_total <= qwen4_common.joinedMaxRows(self.s);
        }
        var lmhead_inputs: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{});
        defer for (lmhead_inputs[0..initialized]) |value| {
            if (value.ctx != null) _ = mlx.mlx_array_free(value);
        };
        for (rows[0..initialized], 0..) |*row, i| {
            self.fwd_gen = row.generation;
            try qwen4_hc.hcFlush(self, &row.h, 1, row.seq, &row.pending);
            row.ctx.moe_seq_offset.* += @intCast(row.seq);
            var all = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&all, row.h));
            errdefer _ = mlx.mlx_array_free(all);
            const shape = mlx.getShape(row.h);
            var last = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&last, row.h, &.{ 0, shape[1] - 1, 0 }, 3, &.{ 1, shape[1], shape[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
            errdefer _ = mlx.mlx_array_free(last);
            const mix = try qwen4_hc.hcReadPending(self, &row.h, &self.arch_state.qwen4.mixer.?, 1, row.seq, &row.pending);
            _ = mlx.mlx_array_free(row.h);
            row.h = .{ .ctx = null };
            if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
            const logits: mlx.mlx_array = if (join_lmhead) blk: {
                lmhead_inputs[i] = mix.mixed;
                break :blk .{};
            } else if (row.ctx.skip_lm_head)
                mix.mixed
            else blk: {
                defer _ = mlx.mlx_array_free(mix.mixed);
                break :blk try self.lmHeadProject(mix.mixed, row.ctx.argmax_only);
            };
            out_logits[i] = logits;
            out_last[i] = last;
            out_all[i] = all;
            completed += 1;
        }
        if (join_lmhead) {
            const vec = mlx.mlx_vector_array_new_data(&lmhead_inputs, initialized);
            defer _ = mlx.mlx_vector_array_free(vec);
            var joined = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(joined);
            try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, self.s));
            const joined_logits_opt: ?mlx.mlx_array = if (self.head.linear == .trellis and self.head.s.ctx != null) blk: {
                if (sushi_exl3.trunk.gemmRows(@intCast(lmhead_total), self.wideRows())) break :blk null;
                if (comptime builtin.is_test) trunk_mod.head_rows_for_test +%= @intCast(lmhead_total);
                const joined_was = sushi_exl3.trunk.joinedRows(true);
                defer _ = sushi_exl3.trunk.joinedRows(joined_was);
                break :blk try self.qmatmulJoinedTrellis(joined, &self.head.linear);
            } else try verifyLmHeadProjection(self.s, joined, self.head.w, self.head.s, self.head.b, lmhead_widths[0..initialized]);
            if (joined_logits_opt) |logits_raw| {
                var logits = logits_raw;
                if (ex.plans) |p| {
                    errdefer _ = mlx.mlx_array_free(logits);
                    try qwen4_plan.keepInFixed(&p.verify_joined_fixed, &p.verify_joined_turn, &logits, 1, self.s);
                }
                // The block stays published for the accept side; `out_logits`
                // are views of it either way.
                self.spec.verify_joined_logits = logits;
                var offset: c_int = 0;
                for (rows[0..initialized], 0..) |row, i| {
                    try mlx.check(mlx.mlx_slice(&out_logits[i], logits, &.{ 0, offset, 0 }, 3, &.{ 1, offset + row.seq, mlx.getShape(logits)[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                    offset += row.seq;
                }
                qwen4_common.mtp_verify_lmhead_rows_calls +%= 1;
                const Once = struct {
                    var logged = false;
                };
                if (!Once.logged) {
                    Once.logged = true;
                    log.info("[batched] vocabulary verify projection engaged (slots={d})\n", .{initialized});
                }
            } else {
                for (rows[0..initialized], 0..) |row, i| {
                    out_logits[i] = try self.lmHeadProject(lmhead_inputs[i], row.ctx.argmax_only);
                    if (ex.plans) |p| {
                        if (mlx.mlx_array_dtype(out_logits[i]) != .bfloat16) {
                            try qwen4_plan.keepGlue(self, &out_logits[i]);
                        } else {
                            try qwen4_plan.keepInFixedSlice(&p.verify_logits_fixed, &p.verify_logits_turn, &out_logits[i], 1, self.s);
                        }
                    }
                }
            }
        } else if (ex.plans) |p| {
            for (0..initialized) |i| {
                if (mlx.mlx_array_dtype(out_logits[i]) != .bfloat16) {
                    try qwen4_plan.keepGlue(self, &out_logits[i]);
                } else {
                    try qwen4_plan.keepInFixedSlice(&p.verify_logits_fixed, &p.verify_logits_turn, &out_logits[i], 1, self.s);
                }
            }
        }
        if (ex.plans) |p| {
            for (0..initialized) |i| {
                try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, &out_last[i], 1, self.s);
                try qwen4_plan.keepInFixedSlice(&p.hidden_all_fixed, &p.hidden_all_turn, &out_all[i], 1, self.s);
            }
        }
    }
    try qwen4_plan.endExec(&ex);
    self.fwd_gen = generation;
    const group_ops = mlx.op_count.load(.monotonic) - op_start;
    qwen4_common.mtp_verify_moe_group_graphs +%= 1;
    qwen4_common.mtp_verify_moe_group_last_ops = group_ops;
}

/// Plain batched decode on qwen4_exp: row i is slot i's decode tick. A row's recurrence, attention, PLE and
/// KV append run as the slot's solo tick runs them, on its own state at its own position. The ops that read
/// the same weights for every row (hyper-connection reads, projections, routed experts, lm_head) take one
/// pass through kernels whose per-row arithmetic is the single-row one. Returns N logits `[1, 1, V]`; the
/// caller owns each and the slice. `hidden_rows`, when given, receives every row's pre-mixer stream.
pub fn forwardQwen4DecodeRows(
    self: *Trunk,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    const n = ctxs.len;
    std.debug.assert(n == next_tokens.len and n >= 1 and n <= MAX_BATCH_ROWS);
    if (self.arch_state.qwen4.plans != null) {
        for (ctxs) |ctx| try qwen4_store.reserveFor(self, ctx.cache, ctx.ssm_entries, @max(ctx.cache.end_tokens, ctx.moe_seq_offset.* + 1), null);
    }
    for (ctxs) |ctx| try qwen4_ssm_group.ssmGroupRelease(self, ctx);
    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var hidden_out: ?[]mlx.mlx_array = null;
    errdefer if (hidden_out) |values| {
        for (values) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(values);
    };
    const logits = exec_blk: {
        if (!qwen4_common.qwen4_rows_logged) {
            qwen4_common.qwen4_rows_logged = true;
            log.info("[batched] qwen4 per-row decode engaged (slots={d})\n", .{n});
        }
        verify_moe.group_rows = n;
        defer verify_moe.group_rows = 1;
        const cfg = &self.config;
        const layers = self.moe_layers.?;
        const hc: c_int = @intCast(cfg.hc_count);
        const Row = struct {
            ctx: *ForwardCtx,
            tokens: mlx.mlx_array,
            entries: []SSMCacheEntry,
            offset: usize,
            seq: c_int,
            generation: u64,
            h: mlx.mlx_array,
            pending: ?HcPending = null,
        };
        var rows: [MAX_BATCH_ROWS]Row = undefined;
        var initialized: usize = 0;
        defer for (rows[0..initialized]) |*row| {
            if (row.pending) |*pending| pending.deinit();
            if (row.h.ctx != null) _ = mlx.mlx_array_free(row.h);
            _ = mlx.mlx_array_free(row.tokens);
        };
        for (ctxs) |ctx| ctx.lazy_ids = true;
        defer for (ctxs) |ctx| {
            ctx.lazy_ids = false;
        };
        errdefer for (ctxs) |ctx| qwen4_hc.discardDeferredPle(self, ctx);
        self.spec_capture_ssm = false;
        const wide_was = self.wide_rows;
        self.wide_rows = n > 1;
        defer self.wide_rows = wide_was;
        var generation = self.fwd_gen;
        for (ctxs, next_tokens) |ctx, token| {
            generation +%= 1;
            self.fwd_gen = generation;
            const id: i32 = @intCast(token);
            const tokens = try mlx.newData(&id, &[_]c_int{ 1, 1 }, .int32);
            errdefer _ = mlx.mlx_array_free(tokens);
            const emb = try self.embedding(tokens);
            defer _ = mlx.mlx_array_free(emb);
            var h = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_tile(&h, emb, &.{ 1, 1, hc }, 3, self.s));
            errdefer _ = mlx.mlx_array_free(h);
            if (self.arch_state.qwen4.stream_f32 or diagEnvOnCached(&qwen4_common.qwen4_stream_f32_env, "QWEN4_STREAM_F32")) {
                var h32 = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&h32, h, .float32, self.s));
                _ = mlx.mlx_array_free(h);
                h = h32;
            }
            rows[initialized] = .{
                .ctx = ctx,
                .tokens = tokens,
                .entries = ctx.ssm_entries orelse return error.MissingSsmEntries,
                .offset = ctx.moe_seq_offset.*,
                .seq = 1,
                .generation = generation,
                .h = h,
            };
            initialized += 1;
        }
        const live = rows[0..initialized];

        for (0..layerCap(cfg.num_hidden_layers)) |layer_idx| {
            const layer = &layers[layer_idx];
            const li: u32 = @intCast(layer_idx);
            if (layer.ple) |*pw| for (live, 0..) |*row, i| {
                self.fwd_gen = row.generation;
                try qwen4_hc.addVerifyPle(self, row, pw, layer_idx, i);
            };

            var attn_reads: [MAX_BATCH_ROWS]qwen4_hc.HcRead = undefined;
            try qwen4_hc.hcReadRows(self, live, &layer.hc_attn.?, &attn_reads);
            defer for (attn_reads[0..n]) |*read| read.deinit();
            var inputs: [MAX_BATCH_ROWS]mlx.mlx_array = undefined;
            var entries: [MAX_BATCH_ROWS]*SSMCacheEntry = undefined;
            var generations: [MAX_BATCH_ROWS]u64 = undefined;
            for (live, 0..) |*row, i| {
                inputs[i] = attn_reads[i].mixed;
                entries[i] = &row.entries[layer_idx];
                generations[i] = row.generation;
            }
            const projected = switch (layer.attn) {
                .linear => |*la| try gdnDecodeRows(self, inputs[0..n], entries[0..n], generations[0..n], layer_idx, la),
                .full => |*fa| try attnDecodeRows(self, inputs[0..n], entries[0..n], ctxs, generations[0..n], layer_idx, fa),
            };
            defer if (projected) |values| {
                for (values) |value| _ = mlx.mlx_array_free(value);
                self.allocator.free(values);
            };
            for (live, attn_reads[0..n], 0..) |*row, read, i| {
                self.fwd_gen = row.generation;
                const attn = if (projected) |values| try standinRef(values[i]) else switch (layer.attn) {
                    .linear => |*la| try gatedDeltaNet(self, read.mixed, la, entries[i], layer_idx, 1, 1, false),
                    .full => |*fa| try qwen4AttnWith(self, row.ctx, read.mixed, fa, entries[i], li, @intCast(row.offset), 0, 1, 1, false),
                };
                defer _ = mlx.mlx_array_free(attn);
                try qwen4_hc.hcWriteOrDefer(self, &row.h, attn, read.inj, 1, 1, layer.hc_mlp.?.inject_flat, &row.pending);
            }

            var mlp_reads: [MAX_BATCH_ROWS]qwen4_hc.HcRead = undefined;
            try qwen4_hc.hcReadRows(self, live, &layer.hc_mlp.?, &mlp_reads);
            defer for (mlp_reads[0..n]) |*read| read.deinit();
            for (live, 0..) |_, i| inputs[i] = mlp_reads[i].mixed;
            const mlp: []mlx.mlx_array = switch (layer.mlp) {
                .moe => |*mw| try self.moeVerifyRows(inputs[0..n], mw),
                .dense => |*dw| try forwardDenseMlpRows(self, inputs[0..n], dw),
            };
            defer {
                for (mlp) |value| _ = mlx.mlx_array_free(value);
                self.allocator.free(mlp);
            }
            const next_inject: mlx.mlx_array = if (layer_idx + 1 < layerCap(cfg.num_hidden_layers)) layers[layer_idx + 1].hc_attn.?.inject_flat else .{ .ctx = null };
            for (live, mlp, mlp_reads[0..n]) |*row, value, read| {
                self.fwd_gen = row.generation;
                try qwen4_hc.hcWriteOrDefer(self, &row.h, value, read.inj, 1, 1, next_inject, &row.pending);
            }
        }

        if (hidden_rows != null) {
            hidden_out = try self.allocator.alloc(mlx.mlx_array, n);
            @memset(hidden_out.?, .{ .ctx = null });
        }
        var mixed: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (mixed[0..n]) |value| {
            if (value.ctx != null) _ = mlx.mlx_array_free(value);
        };
        for (live, 0..) |*row, i| {
            self.fwd_gen = row.generation;
            try qwen4_hc.hcFlush(self, &row.h, 1, 1, &row.pending);
            row.ctx.moe_seq_offset.* += 1;
            if (hidden_out) |values| values[i] = try materializedOwnedCopy(self.s, row.h);
            const mix = try qwen4_hc.hcReadPending(self, &row.h, &self.arch_state.qwen4.mixer.?, 1, 1, &row.pending);
            _ = mlx.mlx_array_free(row.h);
            row.h = .{ .ctx = null };
            if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
            mixed[i] = mix.mixed;
        }

        const lgs = try self.allocator.alloc(mlx.mlx_array, n);
        var made: usize = 0;
        errdefer {
            for (lgs[0..made]) |value| _ = mlx.mlx_array_free(value);
            self.allocator.free(lgs);
        }
        var joined_logits: ?mlx.mlx_array = null;
        defer if (joined_logits) |value| {
            _ = mlx.mlx_array_free(value);
        };
        if (n >= 2 and n <= @as(usize, @intCast(qwen4_common.joinedMaxRows(self.s)))) {
            const vec = mlx.mlx_vector_array_new_data(&mixed, n);
            defer _ = mlx.mlx_vector_array_free(vec);
            var joined = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(joined);
            try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, self.s));
            if (self.head.linear == .trellis and self.head.s.ctx != null) {
                if (!sushi_exl3.trunk.gemmRows(@intCast(n), self.wideRows())) {
                    if (comptime builtin.is_test) trunk_mod.head_rows_for_test +%= n;
                    const joined_was = sushi_exl3.trunk.joinedRows(true);
                    defer _ = sushi_exl3.trunk.joinedRows(joined_was);
                    joined_logits = try self.qmatmulJoinedTrellis(joined, &self.head.linear);
                }
            } else {
                const widths: [MAX_BATCH_ROWS]c_int = @splat(1);
                joined_logits = try decodeRowsProjection(self.s, joined, self.head.w, self.head.s, self.head.b, widths[0..n]);
            }
        }
        for (live, 0..) |row, i| {
            lgs[i] = if (joined_logits) |value| slice_blk: {
                var slice = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(slice);
                try mlx.check(mlx.mlx_slice(&slice, value, &.{ 0, @intCast(i), 0 }, 3, &.{ 1, @as(c_int, @intCast(i)) + 1, mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
                break :slice_blk slice;
            } else try self.lmHeadProject(mixed[i], row.ctx.argmax_only);
            made += 1;
        }
        self.fwd_gen = generation;
        try qwen4_hc.flushDeferredPleGroup(self, ctxs);
        if (ex.plans) |p| {
            for (0..n) |i| {
                if (mlx.mlx_array_dtype(lgs[i]) != .bfloat16) {
                    try qwen4_plan.keepGlue(self, &lgs[i]);
                } else {
                    try qwen4_plan.keepInFixedSlice(&p.decode_logits_fixed, &p.decode_logits_turn, &lgs[i], 1, self.s);
                }
                if (hidden_out) |hs| try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, &hs[i], 1, self.s);
            }
        }
        break :exec_blk lgs;
    };
    errdefer {
        for (logits) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(logits);
    }
    try qwen4_plan.endExec(&ex);
    if (hidden_rows) |dst| dst.* = hidden_out;
    hidden_out = null;
    return logits;
}

/// Qwen3.8-Flash-Next forward: embeddings tiled into `hc` residual
/// streams; every block reads a gated mix of the streams and writes back
/// through per-stream scalar gates; the n-gram PLE adds to the streams
/// before its layer; the final mixer replaces model.norm.
pub fn forwardQwen4With(self: *Trunk, ctx: *ForwardCtx, token_ids: mlx.mlx_array) !mlx.mlx_array {
    Qwen4AttnProf.reset();
    errdefer Qwen4AttnProf.reset();
    const dumping = moeDumpBeginForward();
    defer if (dumping) moeDumpForwardDone();
    self.fwd_gen +%= 1; // per-forward QSA scratch key
    const ml = self.moe_layers.?;
    const cfg = &self.config;
    const offset = ctx.moe_seq_offset.*;
    const entries = ctx.ssm_entries orelse return error.MissingSsmEntries;
    const hc: c_int = @intCast(cfg.hc_count);
    try qwen4_hc.handOverIdsWriter(self.s, token_ids);

    const tok_seq: c_int = if (mlx.getShape(token_ids).len >= 2) mlx.getShape(token_ids)[1] else 1;
    if (self.arch_state.qwen4.plans != null and ctx.batch_slots == null) {
        try qwen4_store.reserveFor(self, ctx.cache, entries, @max(ctx.cache.end_tokens, offset + @as(usize, @intCast(tok_seq))), null);
    }
    const verify_max: c_int = @intCast(@min(mtp_mod.MAX_DEPTH + 1, 17));
    var ex = try qwen4_plan.beginExec(self, tok_seq > verify_max or ctx.vision_embeddings != null);
    errdefer qwen4_plan.abortExec(&ex);
    const out = blk: {
        if (self.expert_stream) |engine| engine.beginForward();

        self.spec_capture_ssm = ctx.capture_ssm_seq;
        defer self.spec_capture_ssm = false;

        // Vision rows splice into the `hidden`-wide embeddings BEFORE the
        // hyper-connection tile (the reference masked_scatters, then repeats).
        const x_dims = blk_h: {
            var emb = if (ctx.arch_ctx.qwen4.stream_in == null) try self.embedding(token_ids) else mlx.mlx_array_new();
            if (ctx.arch_ctx.qwen4.stream_in == null) emb = try self.applyVisionEmbeddingsWith(ctx, emb, token_ids);
            defer _ = mlx.mlx_array_free(emb);
            const x_shape = if (ctx.arch_ctx.qwen4.stream_in == null) mlx.getShape(emb) else mlx.getShape(token_ids);
            const reps = [_]c_int{ 1, 1, hc };
            var h_init = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(h_init);
            if (ctx.arch_ctx.qwen4.stream_in) |stream| {
                try mlx.check(mlx.mlx_array_set(&h_init, stream));
            } else {
                try mlx.check(mlx.mlx_tile(&h_init, emb, &reps, 3, self.s));
            }
            break :blk_h .{ .batch = x_shape[0], .seq_len = x_shape[1], .h = h_init };
        };
        const batch: c_int = x_dims.batch;
        const seq_len: c_int = x_dims.seq_len;
        const is_prefill = seq_len > 1;
        var h = x_dims.h;
        errdefer _ = mlx.mlx_array_free(h);
        if (self.arch_state.qwen4.stream_f32 or diagEnvOnCached(&qwen4_common.qwen4_stream_f32_env, "QWEN4_STREAM_F32")) {
            var h32 = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_astype(&h32, h, .float32, self.s));
            _ = mlx.mlx_array_free(h);
            h = h32;
        }
        // Boundary zero includes all HC streams, matching the layer outputs.
        if (ctx.capture_layers) |cl| if (cl.input) |slot| {
            _ = mlx.mlx_array_set(slot, h);
        };
        // M-RoPE chunk tables: read by every full-attn layer AND the QSA
        // indexer's queries (its pooled block keys take a strided build).
        try beginMropeChunk(self, ctx, @intCast(offset), @intCast(seq_len), mlx.mlx_array_dtype(h));
        defer endMropeChunk(ctx);
        var dt = mlx.DtypeTrace.begin("qwen4", h, switch (ml[0].attn) {
            .full => |f| f.q_w,
            .linear => |la| la.qkv_w,
        });

        const eval_cadence = Trunk.prefillEvalCadence(
            Trunk.PREFILL_EVAL_CADENCE_DEFAULT,
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            @intCast(seq_len),
            @as(u64, @intCast(offset)) + @as(u64, @intCast(seq_len)),
            ctx.cache.config.scheme != .off,
        );

        var prof = try Qwen4FwdProf.init(seq_len, h);
        var pending: ?HcPending = null;
        defer if (pending) |*pd| pd.deinit();

        const ladder = if (ctx.batch_slots != null) self.arch_state.qwen4.decode_async_ladder else self.decode_async_ladder;
        var ladder_blocked = false;

        // Recurrent-depth visits: the prelude once, the core `num_passes` times, the coda once. A plain pack is one
        // visit per layer, so the fast path keeps its shape.
        const loop = self.arch_state.qwen4.loop;
        const looping = loop != null and loop.?.num_passes >= 2 and cfg.loop_extra_layers > 0;
        const lp = if (looping) loop.? else undefined;
        const loop_entries: ?[]SSMCacheEntry = if (looping) entries[cfg.num_hidden_layers..] else null;
        const layer_cap = layerCap(cfg.num_hidden_layers);
        const plan = qwen4_loop.Plan.build(if (looping) loop else null, layer_cap);
        const visits = plan.items;
        var loop_anchor: mlx.mlx_array = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(loop_anchor);
        var loop_s0: mlx.mlx_array = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(loop_s0);
        var loop_prev: mlx.mlx_array = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(loop_prev);

        const defer_moe = !looping and self.expert_stream != null and self.imatrix == null and batch == 1 and seq_len == 1 and
            !prof.timing and !prof.ops and !dt.on and !dumping and qwen4_common.qwen4_trace == null and ctx.capture_layers == null and
            @as(u16, @bitCast(qwen4Standin())) == 0 and !decodeProfileEnabled() and
            !diagEnvOnCached(&qwen4_common.expert_defer_sync_env, "SUSHI_EXPERT_DEFER_SYNC");
        var deferred: ?DeferredQwenMoe = null;
        defer if (deferred) |*d| d.deinit();
        var vi: usize = 0;
        while (vi < plan.len) : (vi += 1) {
            const layer_idx: usize = visits[vi].layer;
            const pass: u32 = visits[vi].pass;
            if (looping and pass == 0 and layer_idx == lp.core_start) {
                // The prelude's exit, after its last layer: every extra pass's workspace entry reads it.
                try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                _ = mlx.mlx_array_set(&loop_anchor, h);
            }
            if (looping and pass == 1 and layer_idx == lp.core_start) {
                try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                _ = mlx.mlx_array_set(&loop_s0, h);
                _ = mlx.mlx_array_set(&loop_prev, h);
                const entered = try lp.applyWorkspaceEntry(self.s, pass, loop_anchor, loop_prev);
                _ = mlx.mlx_array_free(h);
                h = entered;
                ctx.cache_layer_offset = cfg.num_hidden_layers - lp.core_start;
            }
            if (looping and pass > 0) {
                const mixed = try lp.applyMixer(self.s, pass, @intCast(layer_idx), h, loop_prev);
                if (mixed.ctx != h.ctx) {
                    _ = mlx.mlx_array_free(h);
                    h = mixed;
                }
            }
            if (looping and pass == 0 and layer_idx == lp.core_end) {
                // The last core pass's exit, right before the coda: LoopCD-Hidden extrapolates from `s_0`.
                try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                _ = mlx.mlx_array_set(&loop_prev, h);
                if (lp.loop_cd_omega != 0) {
                    const ext = try lp.applyLoopCd(self.s, h, loop_s0);
                    _ = mlx.mlx_array_free(h);
                    h = ext;
                }
                ctx.cache_layer_offset = 0;
            }
            self.loop_pass = pass;
            self.loop_layer = @intCast(layer_idx);
            self.loop_coda = pass == 0 and looping and layer_idx >= lp.core_end and layer_idx < lp.core_end + lp.coda_lora_layers;
            const li: u32 = @intCast(layer_idx);
            if (dumping) forward_diag.moe_dump_layer = li;
            const lw = &ml[layer_idx];
            const entry = if (pass == 0) &entries[layer_idx] else &loop_entries.?[(pass - 1) * (lp.core_end - lp.core_start) + (layer_idx - lp.core_start)];
            const next_safe = defer_moe and vi + 1 < plan.len and streamedSuccessorSafe(&ml[visits[vi + 1].layer]);
            if (deferred != null and !streamedSuccessorSafe(lw))
                _ = try verifyQwenMoe(self, &deferred, &h, &pending, batch, seq_len);
            var undo: ?StreamGdnUndo = if (deferred != null) try StreamGdnUndo.init(entry) else null;
            defer if (undo) |*u| u.deinit();
            var submitted: ?Trunk.StreamMoe = null;
            defer if (submitted) |*work| work.deinit();

            if (lw.ple != null and !ctx.arch_ctx.qwen4.skip_ple) {
                const pw = &lw.ple.?;
                try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                const add = try qwen4_hc.pleForward(self, ctx, h, token_ids, pw, entry, layer_idx, batch, seq_len);
                defer _ = mlx.mlx_array_free(add);
                var h_ple = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_add(&h_ple, h, add, self.s));
                _ = mlx.mlx_array_free(h);
                h = h_ple;
                if (prof.timing) try qwen4_hc.plePreEval(self, ctx);
                try prof.lap(h, .ple);
            }

            const si = qwen4Standin();
            {
                const pq_ok = self.loop_pass == 0 and !self.loop_coda and !si.hc and trunk_mod.linear_tap == null and qwen4_common.qwen4_trace == null;
                const attn_plan: linear_mod.PreQuantPlan = if (pq_ok) switch (lw.attn) {
                    .linear => |*la| if (!si.gdn) qwen4_gdn.gdnInputPreQuantPlan(self, la, batch, seq_len, mlx.mlx_array_dtype(h)) else .none,
                    .full => |*fa| if (!si.attn) qwen4_attn.attnInputPreQuantPlan(self, fa, batch, seq_len, mlx.mlx_array_dtype(h)) else .none,
                } else .none;
                var did_attn_pq = false;
                if (attn_plan != .none) blk_pq_attn: {
                    var pre_pq = (try qwen4_hc.hcReadPendingPreQuant(self, &h, &lw.hc_attn.?, batch, seq_len, &pending, attn_plan)) orelse break :blk_pq_attn;
                    defer pre_pq.deinit();
                    try prof.lap(pre_pq.xqArray(), .hc_read);
                    const attn_out = switch (lw.attn) {
                        .linear => |*la| try qwen4_gdn.gatedDeltaNetPreQuant(self, &pre_pq.qa, la, entry, layer_idx, batch, seq_len, is_prefill),
                        .full => |*fa| try qwen4_attn.qwen4AttnPreQuant(self, ctx, &pre_pq.qa, fa, entry, li, @intCast(offset), 0, batch, seq_len, is_prefill),
                    };
                    defer _ = mlx.mlx_array_free(attn_out);
                    try prof.lap(attn_out, if (lw.attn == .linear) .gdn else .attn);
                    try qwen4_hc.hcWriteOrDefer(self, &h, attn_out, pre_pq.inj, batch, seq_len, lw.hc_mlp.?.inject_flat, &pending);
                    if (prof.timing) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                    try prof.lap(h, .hc_write);
                    did_attn_pq = true;
                }
                if (!did_attn_pq) {
                    var pre: qwen4_hc.HcRead = if (si.hc) try qwen4_hc.hcReadStandin(self, h, batch, seq_len) else try qwen4_hc.hcReadPending(self, &h, &lw.hc_attn.?, batch, seq_len, &pending);
                    defer pre.deinit();
                    try prof.lap(pre.mixed, .hc_read);
                    const attn_out = switch (lw.attn) {
                        .linear => |*la| if (si.gdn) try standinRef(pre.mixed) else try gatedDeltaNet(self, pre.mixed, la, entry, layer_idx, batch, seq_len, is_prefill),
                        .full => |*fa| if (si.attn) try standinRef(pre.mixed) else try qwen4AttnWith(self, ctx, pre.mixed, fa, entry, li, @intCast(offset), 0, batch, seq_len, is_prefill),
                    };
                    defer _ = mlx.mlx_array_free(attn_out);
                    try prof.lap(attn_out, if (lw.attn == .linear) .gdn else .attn);
                    if (layer_idx == 3) if (qwen4_common.qwen4_trace) |tr| {
                        Qwen4Trace.set(&tr.attn3_input, pre.mixed);
                        Qwen4Trace.set(&tr.attn3_out, attn_out);
                    };
                    if (layer_idx == 0) if (qwen4_common.qwen4_trace) |tr| {
                        Qwen4Trace.set(&tr.mixed_attn, pre.mixed);
                        Qwen4Trace.set(&tr.inj_attn, pre.inj);
                        Qwen4Trace.set(&tr.attn_out, attn_out);
                    };
                    if (si.hc) h = try qwen4_hc.hcWrite(self, h, attn_out, pre.inj, batch, seq_len) else try qwen4_hc.hcWriteOrDefer(self, &h, attn_out, pre.inj, batch, seq_len, lw.hc_mlp.?.inject_flat, &pending);
                    if (prof.timing) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                    try prof.lap(h, .hc_write);
                }
            }

            const dense_plan: linear_mod.PreQuantPlan = if (!si.hc and !si.mlp and lw.mlp == .dense and deferred == null and
                trunk_mod.linear_tap == null and qwen4_common.qwen4_trace == null and batch > 0 and seq_len > 0)
                linear_mod.Linear.sharedPreQuantPlan(self.linearCtx(), &.{ &lw.mlp.dense.gate, &lw.mlp.dense.up }, @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len)), @intCast(cfg.hidden_size), mlx.mlx_array_dtype(h))
            else
                .none;
            const next_inject = if (vi + 1 < plan.len) ml[visits[vi + 1].layer].hc_attn.?.inject_flat else mlx.mlx_array{ .ctx = null };
            var mlp_out: mlx.mlx_array = .{};
            defer if (mlp_out.ctx != null) {
                _ = mlx.mlx_array_free(mlp_out);
            };
            var did_dense_pq = false;
            if (dense_plan != .none) blk_pq_dense: {
                var pre2_pq = (try qwen4_hc.hcReadPendingPreQuant(self, &h, &lw.hc_mlp.?, batch, seq_len, &pending, dense_plan)) orelse break :blk_pq_dense;
                defer pre2_pq.deinit();
                try prof.lap(pre2_pq.xqArray(), .hc_read);
                const mixed_shape = [_]c_int{ batch, seq_len, @intCast(cfg.hidden_size) };
                mlp_out = try trunk_ops.denseMLPPreQuant(self, pre2_pq.qa.?, &mixed_shape, &lw.mlp.dense);
                pre2_pq.qa.?.deinit();
                pre2_pq.qa = null;
                try prof.lap(mlp_out, .mlp);
                try qwen4_hc.hcWriteOrDefer(self, &h, mlp_out, pre2_pq.inj, batch, seq_len, next_inject, &pending);
                if (prof.timing) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                try prof.lap(h, .hc_write);
                did_dense_pq = true;
            }
            if (!did_dense_pq) {
                var pre2: qwen4_hc.HcRead = if (si.hc) try qwen4_hc.hcReadStandin(self, h, batch, seq_len) else try qwen4_hc.hcReadPending(self, &h, &lw.hc_mlp.?, batch, seq_len, &pending);
                defer pre2.deinit();
                try prof.lap(pre2.mixed, .hc_read);
                mlp_out = if (si.mlp) try standinRef(pre2.mixed) else switch (lw.mlp) {
                    .moe => |*mw| if (self.expert_stream != null)
                        try self.moeMLP2WithRouter(pre2.mixed, pre2.mixed, mw, null, false, .{
                            .ctx = ctx,
                            .layer = @intCast(layer_idx),
                            .deferred = if (next_safe or deferred != null) &submitted else null,
                        }, null)
                    else
                        try self.moeMLP(pre2.mixed, mw),
                    .dense => |*dw| try self.denseMLP(pre2.mixed, dw),
                };
                if (deferred != null) {
                    if (!try verifyQwenMoe(self, &deferred, &h, &pending, batch, seq_len)) {
                        undo.?.restore(entry);
                        continue;
                    }
                }
                if (submitted) |*work| {
                    if (next_safe) {
                        const saved_h = try standinRef(h);
                        errdefer _ = mlx.mlx_array_free(saved_h);
                        const saved_inj = try standinRef(pre2.inj);
                        deferred = .{ .moe = work.*, .h = saved_h, .inj = saved_inj };
                        submitted = null;
                    } else {
                        const exact = try self.finishStreamedMoe(work, &lw.mlp.moe, null);
                        _ = mlx.mlx_array_free(mlp_out);
                        mlp_out = exact;
                    }
                }
                try prof.lap(mlp_out, .mlp);
                if (layer_idx == 0) if (qwen4_common.qwen4_trace) |tr| {
                    Qwen4Trace.set(&tr.mixed_mlp, pre2.mixed);
                    Qwen4Trace.set(&tr.inj_mlp, pre2.inj);
                    Qwen4Trace.set(&tr.mlp_out, mlp_out);
                };
                if (si.hc) h = try qwen4_hc.hcWrite(self, h, mlp_out, pre2.inj, batch, seq_len) else try qwen4_hc.hcWriteOrDefer(self, &h, mlp_out, pre2.inj, batch, seq_len, next_inject, &pending);
                if (prof.timing) try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                try prof.lap(h, .hc_write);
            }
            prof.endLayer(if (lw.ple != null) .ple else if (lw.attn == .linear) .gdn else .attn);
            if (ladder != 0 and seq_len == 1 and (layer_idx + 1) % ladder == 0 and !ladder_blocked) {
                // The host-filled PLE leaf must be ready before early evaluation.
                // A lazy token stays unresolved until the previous forward's draw finishes.
                if (ctx.arch_ctx.qwen4.ple_pending) |pp| {
                    var ids_available = false;
                    if (mlx._mlx_array_is_available(&ids_available, pp.token_ids) == 0 and ids_available)
                        try qwen4_hc.flushDeferredPle(self, ctx)
                    else
                        ladder_blocked = true;
                }
                if (!ladder_blocked) {
                    // The HC write of mlp_out is deferred to the next read.
                    Trunk.ladderStepMulti(&.{ h, mlp_out }, ladder, layer_idx, seq_len);
                    if (ctx.batch_slots != null and !qwen4_common.qwen4_batched_ladder_engaged) {
                        qwen4_common.qwen4_batched_ladder_engaged = true;
                        log.info("[qwen4] batched decode ladder engaged: slots={d} stride={d}\n", .{ batch, ladder });
                    }
                }
            }

            if (ctx.capture_layers) |cl| {
                for (cl.ids, cl.out) |cid, *slot| {
                    if (cid == li) {
                        try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                        if (cl.hc_mean == 0) {
                            _ = mlx.mlx_array_set(slot, h);
                        } else {
                            const tap = try hcStreamMean(self.s, h, cl.hc_mean);
                            _ = mlx.mlx_array_free(slot.*);
                            slot.* = tap;
                        }
                    }
                }
            }
            if (is_prefill and Trunk.prefillEvalCadenceApplies(seq_len) and ((layer_idx + 1) % eval_cadence == 0 or layer_idx + 1 == layerCap(cfg.num_hidden_layers))) {
                try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
                try qwen4_hc.plePreEval(self, ctx);
                try Trunk.evalCadencePoint(h, ctx.ssm_entries);
            }
            dt.layer(h, layer_idx);
        }
        ctx.cache_layer_offset = 0;
        self.loop_pass = 0;
        self.loop_coda = false;
        std.debug.assert(deferred == null);

        if (ctx.arch_ctx.qwen4.capture_stream_all != null or ctx.capture_hidden != null or ctx.capture_hidden_all != null) {
            try qwen4_hc.hcFlush(self, &h, batch, seq_len, &pending);
            try qwen4_hc.plePreEval(self, ctx);
        }
        ctx.moe_seq_offset.* += @intCast(seq_len);
        dt.end(h);
        prof.report(seq_len, @as(usize, @intCast(offset)) + @as(usize, @intCast(seq_len)), ctx.capture_ssm_seq, cfg.num_hidden_layers - cfg.attnCacheLayerCount(), cfg.attnCacheLayerCount());
        Qwen4AttnProf.flush(seq_len, @as(usize, @intCast(offset)) + @as(usize, @intCast(seq_len)));
        if (ctx.arch_ctx.qwen4.capture_stream_all) |target| try capturePrefillHidden(self.s, target, h, true);
        // On this arch the spec "hidden" IS the pre-mixer stream: the MTP head
        // consumes `[B, L, hc*hidden]`, never the mixed 2560 (vLLM/SGLang).
        // Settle only chunked prefill so its large chunk releases before `lm_head`;
        // 1-row capture and verify rows skip the mid-forward GPU drain.
        const settle = is_prefill and !ctx.arch_ctx.qwen4.verify_rows;
        if (ctx.capture_hidden) |target| {
            try capturePrefillHiddenLast(self.s, target, h, settle);
        }
        if (ctx.capture_hidden_all) |target_all| try capturePrefillHidden(self.s, target_all, h, settle);

        var logits: mlx.mlx_array = blk_head: {
            if (!ctx.skip_lm_head and self.head.s.ctx != null and !ctx.argmax_only and
                trunk_mod.linear_tap == null and qwen4_common.qwen4_trace == null and batch > 0 and seq_len > 0)
            {
                const rows: usize = @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len));
                const hidden: c_int = @intCast(cfg.hidden_size);
                const lctx = self.linearCtx();
                const head_plan = self.head.linear.preQuantPlan(lctx, rows, hidden, mlx.mlx_array_dtype(h), false);
                if (head_plan != .none) {
                    if (try qwen4_hc.hcReadPendingPreQuant(self, &h, &self.arch_state.qwen4.mixer.?, batch, seq_len, &pending, head_plan)) |mix_pq_val| {
                        var mix_pq = mix_pq_val;
                        defer mix_pq.deinit();
                        _ = mlx.mlx_array_free(h);
                        h = .{ .ctx = null };
                        if (comptime builtin.is_test) trunk_mod.head_rows_for_test +%= rows;
                        const mixed_shape = [_]c_int{ batch, seq_len, hidden };
                        break :blk_head (try self.head.linear.applyPreQuant(lctx, mix_pq.qa.?, &mixed_shape)) orelse return error.PreQuantApplyFailed;
                    }
                }
            }
            const mix = try qwen4_hc.hcReadPending(self, &h, &self.arch_state.qwen4.mixer.?, batch, seq_len, &pending);
            // The function-scope errdefer reads `h` at unwind time, so surrender the handle where it is released.
            _ = mlx.mlx_array_free(h);
            h = .{ .ctx = null };
            if (mix.inj.ctx != null) _ = mlx.mlx_array_free(mix.inj);
            var final = mix.mixed;
            if (ctx.skip_lm_head) {
                if (self.expert_stream) |engine| engine.finishForward(@intCast(batch * seq_len));
                errdefer _ = mlx.mlx_array_free(final);
                if (ex.plans) |p| {
                    try qwen4_plan.keepInFixedOne(&p.wide_final_fixed, &final, 1, self.s);
                    if (ctx.capture_hidden) |t| try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, t, 1, self.s);
                    if (ctx.capture_hidden_all) |t| {
                        if (seq_len > verify_max and p.wide_hidden_all_fixed != null) {
                            try qwen4_plan.keepInFixedOne(&p.wide_hidden_all_fixed, t, 1, self.s);
                        } else {
                            try qwen4_plan.keepInFixedSlice(&p.hidden_all_fixed, &p.hidden_all_turn, t, 1, self.s);
                        }
                    }
                    if (ctx.arch_ctx.qwen4.capture_stream_all) |t| {
                        try qwen4_plan.keepInFixedSlice(&p.stream_fixed, &p.stream_turn, t, 1, self.s);
                    }
                }
                break :blk final;
            }
            const lgs = blk_lm: {
                errdefer _ = mlx.mlx_array_free(final);
                break :blk_lm try self.lmHeadProject(final, ctx.argmax_only);
            };
            _ = mlx.mlx_array_free(final);
            break :blk_head lgs;
        };
        if (self.expert_stream) |engine| engine.finishForward(@intCast(batch * seq_len));
        errdefer _ = mlx.mlx_array_free(logits);
        if (ex.plans) |p| {
            if (mlx.mlx_array_dtype(logits) != .bfloat16) {
                try qwen4_plan.keepGlue(self, &logits);
            } else if (mlx.mlx_array_size(logits) <= self.config.vocab_size) {
                try qwen4_plan.keepInFixedSlice(&p.decode_logits_fixed, &p.decode_logits_turn, &logits, 1, self.s);
            } else if (seq_len > verify_max and p.final_span_logits_fixed != null) {
                try qwen4_plan.keepInFixedOne(&p.final_span_logits_fixed, &logits, 1, self.s);
            } else {
                try qwen4_plan.keepInFixedSlice(&p.verify_logits_fixed, &p.verify_logits_turn, &logits, 1, self.s);
            }
            if (ctx.capture_hidden) |t| try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, t, 1, self.s);
            if (ctx.capture_hidden_all) |t| {
                if (seq_len > verify_max and p.wide_hidden_all_fixed != null) {
                    try qwen4_plan.keepInFixedOne(&p.wide_hidden_all_fixed, t, 1, self.s);
                } else {
                    try qwen4_plan.keepInFixedSlice(&p.hidden_all_fixed, &p.hidden_all_turn, t, 1, self.s);
                }
            }
            if (ctx.arch_ctx.qwen4.capture_stream_all) |t| {
                try qwen4_plan.keepInFixedSlice(&p.stream_fixed, &p.stream_turn, t, 1, self.s);
            }
        }
        break :blk logits;
    };
    errdefer _ = mlx.mlx_array_free(out);
    try qwen4_plan.endExec(&ex);
    return out;
}

// ── Batched-decode forward pass ──

/// Batched decode for a GatedDeltaNet trunk: merges per-slot GDN recurrent state
/// into one `[N, ...]` entry per layer and routes full-attention KV caches via
/// `ctx.batch_slots`, returning N logits `[1,1,V]` (caller owns each and the slice).
/// `hidden_rows`, when given, receives every slot's pre-mixer stream `[1,1,hc*H]`.
pub fn forwardMoeBatchedDecode(
    self: *Trunk,
    next_tokens: []const u32,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    hidden_rows: ?*?[]mlx.mlx_array,
) ![]mlx.mlx_array {
    const N: c_int = @intCast(next_tokens.len);
    std.debug.assert(next_tokens.len == ctxs.len);
    std.debug.assert(ctxs.len == rope_offsets.len);
    std.debug.assert(N >= 1);
    const ml = self.moe_layers orelse return error.BatchedGdnRequiresMoeLayers;
    if (self.arch_state.qwen4.model == null) return error.BatchedRowsNeedQwen4State;

    if (self.arch_state.qwen4.plans != null) {
        for (ctxs, rope_offsets) |ctx, off| {
            try qwen4_store.reserveFor(self, ctx.cache, ctx.ssm_entries, @max(ctx.cache.end_tokens, @as(usize, off) + 1), null);
        }
    }

    const persist = self.arch_state.qwen4.persistent_group_state_override orelse true;
    self.arch_state.qwen4.ssm_group.allocator = self.allocator;
    const stable = persist and self.arch_state.qwen4.ssm_group.live and self.arch_state.qwen4.ssm_group.matches(ctxs);
    var kinds_buf: []SsmMergeKind = &.{};
    defer if (kinds_buf.len != 0) self.allocator.free(kinds_buf);
    const kinds: []const SsmMergeKind = if (stable) self.arch_state.qwen4.ssm_group.kinds else blk: {
        kinds_buf = try self.allocator.alloc(SsmMergeKind, ml.len);
        for (ml, 0..) |*lw, l| kinds_buf[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
        break :blk kinds_buf;
    };
    const bind = try ssmBindTickState(self.allocator, self.s, &self.arch_state.qwen4.ssm_group, ctxs, kinds, persist);
    const merged = bind.merged;
    defer if (bind.owned) {
        for (merged) |*m| ssmFreeMergedLayer(m);
        self.allocator.free(merged);
    };
    if (self.arch_state.qwen4.plans != null) {
        try qwen4_store.reserveGroupFor(self, merged, ctxs.len);
    }

    var ex = try qwen4_plan.beginExec(self, false);
    errdefer qwen4_plan.abortExec(&ex);
    var hs_out: ?[]mlx.mlx_array = null;
    errdefer if (hs_out) |hs| {
        for (hs) |a| _ = mlx.mlx_array_free(a);
        self.allocator.free(hs);
    };
    const lgs = blk: {
        if (!qwen4_gdn.gdn_batched_logged) {
            qwen4_gdn.gdn_batched_logged = true;
            log.info("[batched] gdn batched decode engaged (slots={d})\n", .{next_tokens.len});
        }
        // [N,1] tokens.
        var token_buf = try self.allocator.alloc(i32, next_tokens.len);
        defer self.allocator.free(token_buf);
        for (next_tokens, 0..) |t, i| token_buf[i] = @intCast(t);
        const tok_shape = [_]c_int{ N, 1 };
        const token_arr = try mlx.newData(token_buf.ptr, &tok_shape, .int32);
        defer _ = mlx.mlx_array_free(token_arr);

        var hidden = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(hidden);
        const logits = try forwardMoeBatchedBound(self, token_arr, ctxs, rope_offsets, false, if (hidden_rows != null) &hidden else null, null, merged);
        defer _ = mlx.mlx_array_free(logits);
        if (hidden_rows != null) {
            const hs = try sliceBatchRows(self.allocator, self.s, hidden, next_tokens.len);
            errdefer {
                for (hs) |a| _ = mlx.mlx_array_free(a);
                self.allocator.free(hs);
            }
            if (ex.plans) |p| for (hs) |*a| try qwen4_plan.keepInFixedSlice(&p.hidden_fixed, &p.hidden_turn, a, 1, self.s);
            hs_out = hs;
        }
        const out_lgs = try sliceBatchRows(self.allocator, self.s, logits, next_tokens.len);
        errdefer {
            for (out_lgs) |a| _ = mlx.mlx_array_free(a);
            self.allocator.free(out_lgs);
        }
        if (ex.plans) |p| for (out_lgs) |*a| {
            if (mlx.mlx_array_dtype(a.*) != .bfloat16) {
                try qwen4_plan.keepGlue(self, a);
            } else {
                try qwen4_plan.keepInFixedSlice(&p.decode_logits_fixed, &p.decode_logits_turn, a, 1, self.s);
            }
        };
        break :blk out_lgs;
    };
    errdefer {
        for (lgs) |a| _ = mlx.mlx_array_free(a);
        self.allocator.free(lgs);
    }
    try qwen4_plan.endExec(&ex);
    if (persist) {
        if (!stable) ssmBindSlotRefs(&self.arch_state.qwen4.ssm_group, ctxs);
    } else {
        try ssmSplitAll(self.s, merged, ctxs, kinds);
    }
    if (hidden_rows) |out| out.* = hs_out;
    hs_out = null;
    return lgs;
}

pub fn forwardMoeBatchedRows(
    self: *Trunk,
    token_arr: mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    capture_ssm: bool,
    hidden_last: ?*mlx.mlx_array,
    hidden_all: ?*mlx.mlx_array,
) !mlx.mlx_array {
    const N: c_int = @intCast(ctxs.len);
    std.debug.assert(ctxs.len == rope_offsets.len);
    std.debug.assert(N >= 1);
    const ml = self.moe_layers orelse return error.BatchedGdnRequiresMoeLayers;
    if (self.arch_state.qwen4.model == null) return error.BatchedRowsNeedQwen4State;

    const persist = self.arch_state.qwen4.persistent_group_state_override orelse true;
    self.arch_state.qwen4.ssm_group.allocator = self.allocator;
    const stable = persist and self.arch_state.qwen4.ssm_group.live and self.arch_state.qwen4.ssm_group.matches(ctxs);
    var kinds_buf: []SsmMergeKind = &.{};
    defer if (kinds_buf.len != 0) self.allocator.free(kinds_buf);
    const kinds: []const SsmMergeKind = if (stable) self.arch_state.qwen4.ssm_group.kinds else blk: {
        kinds_buf = try self.allocator.alloc(SsmMergeKind, ml.len);
        for (ml, 0..) |*lw, l| kinds_buf[l] = .{ .linear = lw.is_linear, .ple = lw.ple != null };
        break :blk kinds_buf;
    };
    const bind = try ssmBindTickState(self.allocator, self.s, &self.arch_state.qwen4.ssm_group, ctxs, kinds, persist);
    const merged = bind.merged;
    defer if (bind.owned) {
        for (merged) |*m| ssmFreeMergedLayer(m);
        self.allocator.free(merged);
    };
    if (self.arch_state.qwen4.plans != null and plan_api.session.mode == .off) {
        try qwen4_store.reserveGroupFor(self, merged, ctxs.len);
    }

    const logits = try forwardMoeBatchedBound(self, token_arr, ctxs, rope_offsets, capture_ssm, hidden_last, hidden_all, merged);
    errdefer _ = mlx.mlx_array_free(logits);

    if (persist) {
        if (capture_ssm) {
            for (merged, 0..) |*m, li| {
                if (!kinds[li].linear and !kinds[li].ple) continue;
                for (ctxs, 0..) |c, i| try splitSpecCaptures(self.s, m, &c.ssm_entries.?[li], i);
            }
        }
        if (!stable) ssmBindSlotRefs(&self.arch_state.qwen4.ssm_group, ctxs);
    } else {
        try ssmSplitAll(self.s, merged, ctxs, kinds);
    }
    return logits;
}

fn forwardMoeBatchedBound(
    self: *Trunk,
    token_arr: mlx.mlx_array,
    ctxs: []const *ForwardCtx,
    rope_offsets: []const u32,
    capture_ssm: bool,
    hidden_last: ?*mlx.mlx_array,
    hidden_all: ?*mlx.mlx_array,
    merged: []SSMCacheEntry,
) !mlx.mlx_array {
    self.fwd_gen +%= 1; // per-forward QSA scratch key

    // Per-slot RoPE offsets, each already carrying its own M-RoPE delta.
    var off_buf = try self.allocator.alloc(i32, rope_offsets.len);
    defer self.allocator.free(off_buf);
    for (rope_offsets, 0..) |o, i| {
        const d: i32 = if (ctxs[i].arch_ctx.qwen4.mrope_pos != null) ctxs[i].arch_ctx.qwen4.mrope_delta else 0;
        off_buf[i] = @as(i32, @intCast(o)) + d;
    }
    const off_shape = [_]c_int{@intCast(ctxs.len)};
    const rope_offset_arr = try mlx.newData(off_buf.ptr, &off_shape, .int32);
    defer _ = mlx.mlx_array_free(rope_offset_arr);

    // Scratch ctx. `cache` is never read on this path — the batched branch
    // in `gatedFullAttnProjected` goes to the slot caches — but the field is
    // non-optional, so slot 0's stands in. `moe_seq_offset` likewise only
    // feeds the scalar-RoPE path the batched branch replaces.
    var scratch_offset: usize = rope_offsets[0];
    var bctx: ForwardCtx = .{
        .cache = ctxs[0].cache,
        .moe_seq_offset = &scratch_offset,
        .ssm_entries = merged,
        .capture_hidden = hidden_last,
        .capture_hidden_all = hidden_all,
        .capture_ssm_seq = capture_ssm,
        .vision_embeddings = null,
        .batch_slots = ctxs,
        .batch_rope_offsets = rope_offset_arr,
        .lazy_ids = self.arch_state.qwen4.model != null,
    };
    // A verify's captures live on the merged entries until split below.
    defer if (capture_ssm) {
        for (merged) |*m| ssmFreeSpecCapture(m);
    };

    // GDN + PLE window merged here, QSA key histories reached per slot through `batch_slots` (kv differs).
    const logits = forwardQwen4With(self, &bctx, token_arr) catch |e| {
        qwen4_hc.discardDeferredPle(self, &bctx);
        return e;
    };
    errdefer {
        qwen4_hc.discardDeferredPle(self, &bctx);
        _ = mlx.mlx_array_free(logits);
    }
    try qwen4_hc.flushDeferredPle(self, &bctx);
    return logits;
}

/// Can these slots take ONE batched GDN decode tick? Every slot must
/// already carry initialized state for every linear layer — that is true
/// after any prefill, and false for a slot that has not run one, whose
/// zero-state would otherwise be merged at the wrong width.
pub fn batchedGdnReady(self: *const Trunk, ctxs: []const *ForwardCtx) bool {
    const ml = self.moe_layers orelse return false;
    for (ctxs) |c| {
        const entries = c.ssm_entries orelse return false;
        if (entries.len != ml.len) return false;
        for (ml, 0..) |*lw, i| {
            // The PLE layer merges its conv window too and reads the
            // slot's token history — both exist after any prefill.
            if (lw.ple != null and (entries[i].aux_state.ctx == null or !entries[i].ple_prev_valid)) return false;
            if (!lw.is_linear) continue;
            if (!entries[i].initialized) return false;
            if (entries[i].conv_state.ctx == null or entries[i].ssm_state.ctx == null) return false;
        }
    }
    return true;
}

pub fn supportsBatchedGdnDecode(self: *const Trunk) bool {
    // Share the architecture gate with the server's concurrency clamp.
    if (!qwen4_config.supportsBatchedGdnDecode(&self.config)) return false;
    // The loaded trunk must supply MoE layers and per-slot GDN state.
    if (self.moe_layers == null) return false;
    if (arch_state_mod.runsOwnModel(&self.arch_state)) return false;
    return true;
}

pub const ProducerInt8WarmPlans = struct {
    hc_mix: u4 = 0,
    gdn_normgate: u4 = 0,
    attn_gate: u4 = 0,

    pub fn bit(plan: linear_mod.PreQuantPlan) u4 {
        return switch (plan) {
            .none => 0,
            .affine_g64 => 1 << 0,
            .affine_g128 => 1 << 1,
            .fp8_block_g128 => 1 << 2,
            .mxfp8_g32 => 1 << 3,
        };
    }

    pub fn hasAny(self: @This()) bool {
        return (self.hc_mix | self.gdn_normgate | self.attn_gate) != 0;
    }
};

fn recordLayerProducerInt8Plans(
    self: *const Trunk,
    lw: *const trunk_mod.MoeLayerWeights,
    probe_rows: usize,
    probe_seq: c_int,
    hidden: c_int,
    value_dim: c_int,
    attn_k: c_int,
    plans: *ProducerInt8WarmPlans,
) void {
    const lctx = self.linearCtx();
    switch (lw.attn) {
        .linear => |*la| {
            plans.hc_mix |= ProducerInt8WarmPlans.bit(qwen4_gdn.gdnInputPreQuantPlan(self, la, 1, probe_seq, .bfloat16));
            if (self.config.linear_value_head_dim == 128 and value_dim > 0 and la.norm_w.ctx != null and mlx.mlx_array_dtype(la.norm_w) == .bfloat16) {
                plans.gdn_normgate |= ProducerInt8WarmPlans.bit(la.out.preQuantPlan(lctx, probe_rows, value_dim, .bfloat16, false));
            }
        },
        .full => |*fa| {
            plans.hc_mix |= ProducerInt8WarmPlans.bit(qwen4_attn.attnInputPreQuantPlan(self, fa, 1, probe_seq, .bfloat16));
            if (attn_k > 0) {
                plans.attn_gate |= ProducerInt8WarmPlans.bit(fa.o.preQuantPlan(lctx, probe_rows, attn_k, .bfloat16, false));
            }
        },
    }
    if (lw.mlp == .dense and hidden > 0) {
        const dw = &lw.mlp.dense;
        plans.hc_mix |= ProducerInt8WarmPlans.bit(linear_mod.Linear.sharedPreQuantPlan(lctx, &.{ &dw.gate, &dw.up }, probe_rows, hidden, .bfloat16));
    }
}

/// Inspects loaded Qwen4 trunk/MTP weights to find the exact `PreQuantPlan` specializations
/// active for Qwen4's fused producer -> `int8` kernels (`hc_mix`, `gdn_normgate`, `attn_gate`).
pub fn collectMlxProducerInt8Plans(self: *const Trunk) ProducerInt8WarmPlans {
    const affine_int8 = @import("../affine_int8_nax.zig");
    const fp8_int8 = @import("../fp8_int8_nax.zig");
    const cfg = &self.config;
    var plans: ProducerInt8WarmPlans = .{};
    const probe_rows: usize = @max(affine_int8.MIN_M, @max(fp8_int8.block_min_m, fp8_int8.mxfp8_min_m));
    const probe_seq: c_int = @intCast(probe_rows);
    const hidden: c_int = @intCast(cfg.hidden_size);
    const value_dim: c_int = @intCast(cfg.linear_num_value_heads * cfg.linear_value_head_dim);
    const attn_k: c_int = @intCast(cfg.num_attention_heads * cfg.head_dim);
    if (self.moe_layers) |layers| {
        for (layers) |*lw| {
            recordLayerProducerInt8Plans(self, lw, probe_rows, probe_seq, hidden, value_dim, attn_k, &plans);
        }
    }
    if (self.arch_state.qwen4.mtp) |*mtp| {
        recordLayerProducerInt8Plans(self, &mtp.layer, probe_rows, probe_seq, hidden, value_dim, attn_k, &plans);
    }
    if (self.head.s.ctx != null and hidden > 0) {
        plans.hc_mix |= ProducerInt8WarmPlans.bit(self.head.linear.preQuantPlan(self.linearCtx(), probe_rows, hidden, .bfloat16, false));
    }
    return plans;
}

/// Pre-compiles legacy MLX Metal JIT pipelines for active Qwen4 producer -> `int8` kernels
/// (`sushi_qwen4_hc_mix_int8`, `sushi_gdn_normgate_int8`, `sushi_qwen4_attn_gate_int8`) on tiny
/// synthetic tensors so cold wide prefills avoid first-touch JIT stalls.
/// Strictly skipped on Sushi Cooler (`mlx.engine.isStream`), non-GPU streams, and non-NAX hardware.
pub fn warmMlxProducerInt8Kernels(self: *Trunk) !void {
    const nax_gate = @import("../nax_gate.zig");
    const qwen4_attn_kernels = @import("qwen4_attn_kernels.zig");
    const s = self.s;
    if (mlx.engine.isStream(s) or !mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return;
    const plans = collectMlxProducerInt8Plans(self);
    if (!plans.hasAny()) return;

    const saved_hc = qwen4_hc.hc_mix_int8_calls;
    const saved_gdn = qwen4_gdn.gdn_normgate_int8_calls;
    const saved_attn = qwen4_attn_kernels.attn_gate_int8_calls;
    defer {
        qwen4_hc.hc_mix_int8_calls = saved_hc;
        qwen4_gdn.gdn_normgate_int8_calls = saved_gdn;
        qwen4_attn_kernels.attn_gate_int8_calls = saved_attn;
    }

    const eval_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(eval_vec);
    var outs_buf: [24]mlx.mlx_array = undefined;
    var n_outs: usize = 0;
    defer for (outs_buf[0..n_outs]) |a| {
        _ = mlx.mlx_array_free(a);
    };

    const appendQa = struct {
        fn push(qa: linear_mod.PreQuantActivation, buf: *[24]mlx.mlx_array, n: *usize, vec: mlx.mlx_vector_array) !void {
            const xq = switch (qa) {
                .affine => |a| a.xq,
                .fp8 => |f| f.xq,
            };
            const xs = switch (qa) {
                .affine => |a| a.xs,
                .fp8 => |f| f.xs,
            };
            buf[n.*] = xq;
            n.* += 1;
            buf[n.*] = xs;
            n.* += 1;
            try mlx.check(mlx.mlx_vector_array_append_value(vec, xq));
            try mlx.check(mlx.mlx_vector_array_append_value(vec, xs));
        }
    }.push;

    const cfg = &self.config;
    const all_plans = [_]linear_mod.PreQuantPlan{ .affine_g64, .affine_g128, .fp8_block_g128, .mxfp8_g32 };

    if (plans.hc_mix != 0 and cfg.hc_count >= 1 and cfg.hc_count <= 8 and
        cfg.hidden_size >= 128 and cfg.hidden_size <= 4096 and cfg.hidden_size % 128 == 0)
    {
        var z_hc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_hc);
        try mlx.check(mlx.mlx_zeros(&z_hc, &[_]c_int{ 1, 1, @intCast(cfg.hc_count), @intCast(cfg.hidden_size) }, 4, .bfloat16, s));
        for (all_plans) |plan| {
            if ((plans.hc_mix & ProducerInt8WarmPlans.bit(plan)) == 0) continue;
            if (try qwen4_hc.hcMixPreQuant(s, z_hc, z_hc, 1, 1, plan)) |qa| {
                try appendQa(qa, &outs_buf, &n_outs, eval_vec);
            }
        }
    }

    if (plans.gdn_normgate != 0 and cfg.linear_num_value_heads > 0 and cfg.linear_value_head_dim == 128) {
        const hv: c_int = @intCast(cfg.linear_num_value_heads);
        const dv: c_int = 128;
        const vdim: c_int = hv * dv;
        const warm_seq: c_int = 17; // hits TAB=1 wide-prefill specialization
        var z_y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_y);
        try mlx.check(mlx.mlx_zeros(&z_y, &[_]c_int{ 1, warm_seq, hv, dv }, 4, .bfloat16, s));
        var z_z = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_z);
        try mlx.check(mlx.mlx_zeros(&z_z, &[_]c_int{ 1, warm_seq, vdim }, 3, .bfloat16, s));
        var z_nw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_nw);
        try mlx.check(mlx.mlx_ones(&z_nw, &[_]c_int{dv}, 1, .bfloat16, s));
        const eps = try mlx.newFloat(cfg.rms_norm_eps);
        defer _ = mlx.mlx_array_free(eps);
        for (all_plans) |plan| {
            if ((plans.gdn_normgate & ProducerInt8WarmPlans.bit(plan)) == 0) continue;
            if (try qwen4_gdn.gdnNormGatePreQuant(s, z_y, z_z, 0, vdim, z_nw, eps, !cfg.kda_sigmoid_out_gate, hv, dv, 1, warm_seq, plan)) |qa| {
                try appendQa(qa, &outs_buf, &n_outs, eval_vec);
            }
        }
    }

    if (plans.attn_gate != 0 and cfg.num_attention_heads > 0 and cfg.head_dim >= 8 and cfg.head_dim % 8 == 0) {
        const heads: c_int = @intCast(cfg.num_attention_heads);
        const hd: c_int = @intCast(cfg.head_dim);
        var z_attn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_attn);
        try mlx.check(mlx.mlx_zeros(&z_attn, &[_]c_int{ 1, heads, 1, hd }, 4, .bfloat16, s));
        var z_qgate = mlx.mlx_array_new();
        defer if (z_qgate.ctx != null) {
            _ = mlx.mlx_array_free(z_qgate);
        };
        if (cfg.attn_output_gate) {
            try mlx.check(mlx.mlx_zeros(&z_qgate, &[_]c_int{ 1, 1, heads, hd * 2 }, 4, .bfloat16, s));
        }
        const qg_opt: ?mlx.mlx_array = if (cfg.attn_output_gate) z_qgate else null;
        for (all_plans) |plan| {
            if ((plans.attn_gate & ProducerInt8WarmPlans.bit(plan)) == 0) continue;
            if (try qwen4_attn_kernels.attnGatePreQuant(s, z_attn, .{}, qg_opt, cfg.attn_output_gate, plan)) |qa| {
                try appendQa(qa, &outs_buf, &n_outs, eval_vec);
            }
        }
    }

    if (n_outs > 0) {
        try mlx.check(mlx.mlx_eval(eval_vec));
        _ = mlx.mlx_clear_cache();
    }
}
